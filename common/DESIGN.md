# tfm：通用的小型 transformer（PyTorch 训练，JS / C 推理，C 和 JS 逐位相同）——设计 v1

状态：**设计 v1.10（2026-12-03；库 1.7.0：2026-12-03 审查的修正：转换器只在明写 `trust_js` 时运行 .js 网络（§3.2），Node 扩展先拷贝 MLP 的 rows、写明底层接口的信任边界（§6.4），`write_model` 拒绝时不写任何文件（§6.1），Metal block 在投影或类型嵌入要训时选训练算子（DESIGN-metal.md §2.4），fit 1.3.0；格式和输出不变；库 1.6.0（2026-11-26）：MLP 的激活加 tanh（`common/rtanh/` 的有理函数 RTanh，按 double 算，不是 libm 的 tanh；§2.7）；库 1.5.1（2026-11-25）：在新进程里反序列化的整个模型（TfmModel、MlpModel）载入门的库，公开的两个精确门自己载入，门的库第一次载入加了锁，几个线程同时载入也安全（§6.1）；库 1.5.0：归一化加 RMSNorm（格式、Python、C、JS 三边的读法），MPS 上 PyTorch 训练默认用 Metal 的 block（DESIGN-metal.md），fit 1.2.0；库 1.4.0：MLP 的激活加 qsilu（QSiLU 的 double 版）；库 1.3.0：JS 的 MLP 跳过 0 输入、多行的 MLP 调用、C 的 dh = 8 两行注意力；库 1.2.0：加 qswiglu，并把默认的 FFN 改成 qswiglu；库 1.1.0：rswiglu 改成 float32 门；转换器（2026-11-05，库版本不变）：收有理门 A/B 的 RT02（→ qswiglu）和 RT25（→ rswiglu）；C 的速度（2026-11-05，库版本不变）：多行 MLP 调用的窄层规则和向量化的并集扫描、注意力的 V 每层转一次、K 的补位不再调 bzero；门的库载入的边角（2026-11-26，库版本不变，仍是 1.5.1）：执行门的库的线程自己再载入时报 E_STATE，fork 的子进程重新执行别的线程执行了一半的库，reload 保留门的状态（§6.1）；见下面的“变更记录”）。** 设计 v1.3（2026-11-03）： 第 1 步写设计，第 2 步设计审查（13 条，F1–F13），第 3 步按审查改了设计（见下面“审查意见的处理”），并实现了 Python 和 JS 两边（`python/`、`js/`、`tests/`）。第 4 步实现了 C 库（`c/`）和 Node 扩展（`node/`），以及 C 这边的测试（T1 三边、T2、T4 b / d / f、T5、T6、T8）；实现时定下的事见“第 4 步实现时定下的”。第 5 步审查实现（11 条，R1–R11），第 6 步按审查修改并重跑全部测试，见“审查意见的处理（第 6 步）”。

来由：作者 2026-11-03 决定做这个通用 transformer 框架，默认的 FFN 用 rswiglu。1.2.0：作者 2026-11-04 决定放进 qswiglu，并把 tfm 默认的 FFN 改成 qswiglu。1.4.0：作者 2026-11-04 决定给 MLP 的激活加 qsilu（原来只有 relu 和 rsilu）。1.5.0：Metal block 第 2b 步的范围定为 RMSNorm 带偏置开关、LayerNorm 不动，规范和部署的读法（C、JS）并入第 4 步打包；2026-11-22 定下 Metal block 第 4 步按原决定全做，MPS 上所有配置默认用 Metal。1.6.0：作者 2026-11-26 决定做 tanh 激活的推理和训练实现（只有 MLP 用 tanh），方案是 B1 有理式。
本文是后面各步（PyTorch、JS、C 和 Node 扩展、Wizard 转换和核对、测试、审查）的依据。要改设计，先改这里。文中 `src/…`、`runs/…`、`nets/…` 开头的路径是 Wizard 项目（作者的另一个项目，不公开）里的，见 §8。

### 变更记录

| 库版本 | 日期 | 改了什么 |
|---|---|---|
| 1.0.0 | 2026-11-03 | 第一版（第 1–6 步）。rswiglu 的门是 double 版：hid = f32(rsilu(a) ⊗ c) |
| 1.1.0 | 2026-11-04 | **rswiglu 重新定义成 float32 门**：a、c 先各舍入一次成 float32，门 rsilu(a′) ⊗ c′ 整个按 float32 算（§2.7、§5.2 (4)）。格式 version 不变（仍是 1），因为测试以外还没有这个格式的文件。MLP 的 rsilu 激活不变（仍是 double 版）。写文件时记 `meta.producer`；能认出的旧 rswiglu 文件（producer < 1.1.0，或 fit.py 的旧导出）三边都拒绝（E_UNSUPPORTED）；认不出的旧文件，以及反方向（1.0.0 的读法读 1.1.0 的文件）都会悄悄按另一个门算，见 §2.7。trace 加种类 43（a′、c′），种类 12 在 rswiglu 里记 float32 的 hid（附录 A）。新测试 T10（§8） |
| 1.2.0 | 2026-11-04 | **加 FFN `qswiglu`，并把 `ffn.kind` 的默认值从 `rswiglu` 改成 `qswiglu`**（当时除了测试，还没有东西依赖这个默认值，所以直接改了默认值，§2.7）。qswiglu 的门是 rsilu 库的 QSiLU（`qsilu.json`：QSiLU(x) = max(x, 0) − t / (2 + a t²)，t = \|x\|，a = 1.7064976694215805）的 float32 版，形式同 1.1.0 的 rswiglu：a′、c′ 从 double 的 ff1 输出各舍入一次，hid = qsiluF(a′) ⊗f c′（§2.7、§5.2 (4)）。门控的 A/B（rsilu/README.md）里 QSiLU 和 SwiGLU 一样好（RT02 的验证 NLL 和精确 SwiGLU 相同，比 ReLU 好约 0.004），而且便宜。**格式 version 不变（仍是 1）**：qswiglu 是新加的值（旧读法报 E_VALUE，干净地失败）；改默认值只影响**没写 `ffn.kind` 的手写文件**，见 §2.7 的“1.2.0 改默认值”。默认值只写在 `spec/schema.json` 一处，JS 的内嵌副本、C 的 `c/nnx_schema.h` 由它生成，Python、JS、C 都从表里读，T11 核对各边的默认值一样（不会一边默认 qswiglu、另一边默认别的）。MLP 的激活没改（relu 默认，可选 rsilu）。trace：qswiglu 用 rswiglu 的种类 14、43、12；内核探针加 QSILU 组；`NNX_TEST_BREAK=11`（double 的 QSwiGLU 门）。JS：tfm.js 新依赖 `../../rsilu/js/qsilu.js`（全局 `QSiLU`；浏览器要在 tfm.js 之前载入 qsilu.js，或用 bundle，bundle 已含它）；自检失败时的报错写出第一个失败的部分（如哪个金标准模型、什么错）。新测试 T11（§8） |
| 1.3.0 | 2026-11-04 | **MLP：JS 也跳过 0 输入；多行一起算的 MLP 调用**。(a) `js/tfm.js` 的 MLP 和 C 一样跳过 ±0 输入（每一层都跳；稀疏循环只在非零输入 ≤ 75% 时走，否则稠密循环，结果一样），规则见 §5.4 c：只在这一层的权重全是有限数时跳（载入时总是这样；0·Inf = NaN），和停在 ±0 的和按完整顺序重算（由 §5.4 c 的引理，只有偏置是 −0 的输出要重算，C 和 JS 都只重算这些）；证明见 §5.4 c。输出、trace、金标准都不变。(b) 新调用：C `nnx_mlp_batch`、JS `m.forwardBatch(X, K, { stride, offset, out, rows })`、Node 的 `forwardBatch` 和底层 `mlpBatch`：K 行输入一次算，每行和单算逐位相同（§5.4 c、f，§6.2–6.4）；C 4 行一块，每块按“并集路径”（各行非零输入的并集，每个权重一块只读、转换一次）或“行路径”（每行自己的非零输入，输出块在外层，权重从 L1 读）算，按乘加次数自动选。C 的 MLP 工作区变大（4 行的缓冲区）。`nnx_mlp_batch` 的 X 和 Y 重叠、长度溢出：E_ARG。trace：批量调用每行一个，等于单算那一行的（附录 A）。新的反面对照 `NNX_TEST_BREAK=12`、`13`，测试构建 `mb_*`（强制一种路径），内核探针多了块内核（同样的 MLP 用例，4 行和 3 行；生产的选法 mode 0、强制并集、强制行路径）。新测试 T12（§8）。(c) 收尾阶段测速时加的（结果逐位不变）：C 找非零输入（`mlp_nz`）和并集时不用分支（j 总是写进 idx[nz]，非零才让 nz 加 1；稀疏的 0/1 行上 `if (x[j] != 0)` 的分支经常猜错），一行的块（mode 0）不再求并集（反正走行路径）：C 的单行 MLP 在 Wizard 网络上快 1.18–1.62 倍，`nnx_mlp_batch` 的 K = 1 和单算一样快。实测（2026-11-05，§8 T12 的测速）：JS 的 0 输入跳过让 211 个 Wizard MLP 网络快 3.5 倍（几何平均，1.75–7.9 倍）；forwardBatch 在 JS 里 K ≥ 8 时快 1.15–1.50 倍，在 C / Node 里真局面上 0.87–1.11 倍（基本没有好处），稠密的高斯行上 1.25 倍 |
| 1.3.0 | 2026-11-04 | **C：head dim 8 的注意力两行一起算**。`runs/native-fwd` 的 `attn2_dh8`（只读，照它的做法重写）搬进 `c/nnx_fwd.c`：`scores2_dh8`、`att_exp2`、`att_out2_dh8`，由新的 `att_head`（一个头、一块查询行；上下文和候选的前向都走它）在 NEON 构建、dh = 8 时把查询行两两一起算（K、V 的读取两行共用，两条独立的依赖链），单出来的最后一行和别的 dh 照旧一行一行算。每条 lane 的运算序列和一行的内核一样（§5.4 f），所以 C = JS 逐位不变：输出、K/V、u、trace、金标准都不变，格式不变，JS、Python 不变；可移植构建不变（没有这个核）。工作区的注意力缓冲区从 2(C + 4) + 4·dhp 个 double 变成 2(C + 4) + 6·dhp 个（两行的 q、k、v）。trace 的调试列表（附录 A）里两行的项交错（“计算顺序”），比较时本来就排序。新的反面对照 `NNX_TEST_BREAK=14`（两行核的分数按 e 倒序求和）、`15`（两行核的输出先加候选自己的项）；内核探针在每个 dh = 8 的用例上也跑两行核（两行同一个用例、和一行 NaN 并排），加了 4 个 dh = 8 的用例（自己的种子，原来的用例不变）和 1 个“积全是 −0、分数是 +0”的用例；累加器的 +0 开头加屏障（-fno-signed-zeros 构建原来会给出 −0 分数，§5.4 f）；测试入口 `nnx__attn_test`（`nnx_test attn`，scale 须是有限正数）。新测试 T13（§8）。目的：补上 T8 里 C 比 native-fwd 慢的 5–11%。实测（2026-11-05，§8 T13 的测速）：上下文快 4.5–6%（对 native-fwd 的时间比 N-C1F 1.126 → 1.059，bid4-kv-L3 1.057 → 1.009），批量候选快 1.6–2.7%（1.087 → 1.070、1.095 → 1.065），单个候选不变（一行，没有可配对的，1.11）；别的 dh 不变（0.99–1.00 倍），所以差距只补上了一部分 |
| 1.4.0 | 2026-11-05 | **MLP 的激活加 `qsilu`**：`act` 的可选值从 relu、rsilu 变成 relu、rsilu、qsilu，**默认仍是 relu**（`spec/schema.json` 一处，JS 的内嵌副本、C 的 `c/nnx_schema.h` 由它生成）。qsilu 和 MLP 的 rsilu 一样是 **double 版**：z_i = f32(qsilu(s_i))，qsilu 是 rsilu 库 QSiLU 的规范 double 顺序（C `qsilu_d` / NEON 两路 `qsilu_d2`，JS `QSiLU.qsilu`，PyTorch `qsilu.py` 在 float64 上的 eager / naive，§2.7、§5.2 (6)）；不是 qswiglu 门的 float32 版。格式 version 不变（仍是 1）：1.3.0 的读法读 act qsilu 的文件三边都报 E_VALUE（位置 `act`），干净地失败（T14 c 实测，1.3.0 的 JS、Python、C）；1.3.0 的读法读 1.4.0 写的 relu、rsilu MLP 照常，算出来逐位相同。C、JS、Python 载入 qsilu MLP 时核对 qsilu 的常数（同 qswiglu），JS 另拿 `QSiLU.qsilu` 和自己的 double QSiLU 在 `qProbeD()`（8,242 个输入）上逐位比；内核探针加 QSILUD 组（位 10：`qsilu_d`、`qsilu_d2` 和生产的 `mlp_act`，§6.3），金标准加 `golden-mlp-qsilu`（原来 6 个不变；JS 的自检从 1.4.0 起也依赖 `QSiLU.qsilu`（golden-mlp-qsilu），`QSiLU.qsilu` 坏了时每个模型的默认载入都被拒绝，1.3.0 的 tfm.js 不用它）；trace 不加种类（48、50 照旧）；`NNX_TEST_BREAK=16`（MLP 的 qsilu 按 float32 算）；测试入口 `nnx__mlp_act_test`（`nnx_test act`），`nnx_test schemadefault` 另报 MLP act 的默认值和可选值。Python 加 `spec.MLP_ACTS` / `DEFAULT_MLP_ACT`（也在 `nnx_tfm` 下），`MlpModel.activation(s)`；`tools/gen-random.js` 的 `genMlp(.., { acts })`（默认仍是 1.3.0 的 relu、rsilu，固定种子的模型不变）。relu、rsilu 的 MLP、transformer：输出、trace、金标准都不变。新测试 T14（§8） |
| 1.4.0（只改转换器） | 2026-11-05 | **转换器收有理门 A/B 的导出 `tfm-exp-ratglu`**：`runs/v5-tfm-full/ratglu02` 的 RT02（门 0/2，a = 1.7064976694215805）→ `ffn.kind: "qswiglu"`；`ratglu` 的 RT25（门 2/5）→ `"rswiglu"`；RT13（门 1/3）没有对应的 FFN，报 Unsupported（§3.2）。只在 `rat` 对象的形式、系数（十进制和 hex，和 io.py 的 qswiglu / rswiglu 定义逐位相同）、guard 1e6、运算顺序都对上时才收；两个训练门在 100 万对输入上和 tfm 的 float32 门逐位相同（T4g a）（CPU 上 float32 的训练门；MPS 上 float32 次正规数除外，同 §2.7）。checkpoint 路径（§3.2）：checkpoint 旁边记着训练的 act 时（results.json 的 `config.act`、log.txt 第一行的 `TFM_ACT=…`），它必须是结构导出的门（否则 RT02 的 checkpoint 配 SG-play 的导出会悄悄变成 swiglu），核对的结果记进 `meta.converted.gateCheck`；所有键都带 `_orig_mod.`（torch.compile 过的模块）时去掉这个前缀。**库版本不变（仍是 1.4.0）**：格式、三边的读法和前向、已有的转换结果都没变（T4 的 281 个网络、T4c 的 4 对、T4f 的 modelId 照旧），只是转换器多收一种输入；照转换器以前的做法（swiglu 路线随 1.0.0 一起加，没有单独的版本；fit.py 有自己的版本号，加它没动库版本），转出文件的 `meta.converted.by` 仍是 “nnx_tfm.wizard 1.4.0”。T4 的网络清单加 RT02、RT25（C = JS 在 T4b 的 b、f 里），新测试 T4g（§8） |
| 1.4.0（只改 C 的速度） | 2026-11-05 | **C：多行 MLP 调用在测过的 11 个 Wizard 网络上是单算速度的 0.99–1.13 倍（定主网络从 0.87 倍变成持平，只有 462-32-21 慢约 1%）；单个候选的时间是这次改动之前的 1.4.0 的 0.952–0.965，对 native-fwd 的差距（输出数组预先分配时）从 8–9% 降到约 4%（安静机器上测）**（作者 11-05 定的两件事：很小的 MLP 层强制逐行算；查清楚候选打分为什么比 native-fwd 慢 6–11%）。只改 `c/nnx_fwd.c`、`c/nnx_internal.h`，每个值的运算序列和舍入都没变（§5.4 f），输出、K/V、u、trace、金标准、格式、API、JS、Python、Node 扩展的 JS 部分都不变。(a) `nnx_mlp_batch`（§5.4 f）：输出不超过 32 个（`os`，补到 8 的倍数后；`NNX_MB_OS_NARROW`）的窄层一行一行走单算的 `mlp_lin`，所有层输入都不超过 128 个（`NNX_MB_NIN_SMALL`）的网络（Wizard 的 95-128-128-1 定主网络）每行直接走单算的前向（`mlp_fwd_row`，`nnx__mlp` 也调它）；别的层先用 NEON 数并集的大小 U（4 个输入一组，每组一个 4 位掩码，掩码暂存在 xu），只在走并集路径时才从掩码写出并集的下标表；选路的式子从 U·(R + 1) ≤ 2·Σnz 改成按实测重定的 2·U·(4R + 1) ≤ 13·Σnz（R = 4 时 U·R ≤ 1.53·Σnz）。构建阶段先用的是“输入不超过 128 个的层逐行”，独立审查（M1、M2；本文里 M1、C2-1、Y1 这样的编号是开发记录里的条目号，开发记录不在本仓库）测出它让 462-128-128-126 比改动之前的 1.4.0 慢 1.4%，窄网络（462-8 / 16 / 32-21、153-16-16-21）的批量仍比单算慢 6–12%，所以改成现在的窄层规则（两种规则结果逐位相同，只差速度）。安静机器上测（计时阶段，`tests/t12_bench.js` b 跑两次，见 README）：K = 8 时单算时间 / 批量时间在 11 个 Wizard 网络上是 0.99–1.13 倍（定主网络从 0.87 变成 1.00，462-32-21 0.99），C 批量比改动之前的 1.4.0 的批量快 1.5–68%（窄网络最多）。(b) 注意力：上下文和候选的前向每层把所有头的 V 一次转成 double（`v_all`，连续读），每个头只转 K（`k_cols`）；K 的补位列原来是一个循环，clang 把它编成每行一次 `bzero` 调用（每个头 8 次），改成一两次直接写（每个调用方都是 ldk = (n + 2) & ~1）。工作区的 Vh 从 (C + 1)·dhp 个 double 变成 C·HD 个；`att_head` 的 q / k / v 暂存按 dhp 排（原来借用 ldv）。安静机器上测（计时阶段，`tests/t13_bench.js` a 跑三次，各 41 轮，输出数组预先分配）：单个候选的时间是改动之前的 1.4.0 的 0.952–0.965，批量候选 0.973–0.985，上下文 0.988–0.998（不变）；对 native-fwd 的时间比：单个候选 1.078–1.095 → 1.037–1.046，批量候选 1.066–1.074 → 1.044–1.051，上下文 1.006–1.058（之前构建、审查时的暂定数：一次性的临时脚本，没有收进仓库，1.08 → 1.03）。剩下的差别的分解见 §8 T13 的测速。**库版本不变（仍是 1.4.0）**：版本号写进每个导出文件的 `meta.producer`，读的时候用它判断语义（§2.7），fit.py 也拿它核对续跑的设置（版本不同就不续）；这次格式、语义、Python 都没变，升版本只会让 1.4.0 的检查点续不了、让 T1 的 700 多个用例文件改一行，没有别的作用。构建的身份由 `build/BUILD.json` 和 `tests/out/summary.json` 里的源码 sha256 记下。另：T9 的 torch.compile 检查补上 qsilu 的 MlpModel（CPU 和 MPS，§8 T9）；内核探针加了几行不同的块（§6.3）；T12 c 加了一个宽的构造用例，k = 13 在生产的选法下也要查出（§8 T12）；新的测速脚本 `tests/t13_prof.js`（单个候选的分解），`tests/t12_bench.js` 可以同时测旧树的 C 批量、b 部分多了 6 个窄或小层的网络，`tests/t13_bench.js` 的单个候选也传 `out` |
| 1.5.0 | 2026-11-24 | **归一化加 RMSNorm（格式和 Python、C、JS 三边）；MPS 上 PyTorch 训练默认用 Metal 的 block；fit 1.2.0**（Metal block 第 2b 步定的范围：RMSNorm 带偏置开关，LayerNorm 不动，读法并入第 4 步打包；2026-11-22 定下按原决定全做，MPS 上所有配置默认用 Metal）。(a) **RMSNorm**：`norm.kind` 加可选值 `"rmsnorm"`（以前是保留值），`norm` 加键 `bias`（默认看 kind：layernorm true、rmsnorm false；layernorm 写 false 报 E_UNSUPPORTED；只在非默认时写出，§2.2、§2.5 第 15 步）；张量表看归一化有没有 bias（§2.6）；规范的 double 顺序 §5.2 (3b)；trace 种类 1、9、32 在 rmsnorm 里记均方 ms（附录 A）。**格式 version 不变（仍是 1）**：LayerNorm 模型的规范配置、身份文本、modelId 和 1.4.0 一样，金标准的前 7 个用例逐字节不变，1.4.0 的读法读 rmsnorm 文件三边都干净地失败（§2.7）。C：`rms_rows`（NEON 和标量尾巴，同样的屏障），每种构建；`nnx_info` 末尾加 `norm_kind`、`norm_bias`（前面的成员偏移不变，§6.3）。JS：`rmsNorm`，`m.info.norm`；Node 扩展的 info 同样（§6.2、§6.4）。金标准加 `golden-kv-rmsnorm`、`golden-ctx-rmsnorm-bias`（共 9 个）；内核探针加 RMS 组（`rms_rows`：ms、r、舍入前后的输出，bias 关和开）；`NNX_TEST_BREAK=17`–`28`（RMSNorm）；测试入口 `nnx__norm_test`（`nnx_test norm`）。Python：`RMSNorm`，配置的 `norm` 块决定结构，关键字 `norm`、`norm_bias` 留着（1.4.0 的关键字路线照旧，§6.1），导出、读入 RMS 模型，fit.py 的结束导出不再跳过 RMS 模型；转换器没有自己的张量表，不用改。新测试 T18；T1 加 377 个用例（原来报 E_UNSUPPORTED 的 3 个 rmsnorm 用例改成合法），T2、T3 加 RMS 模型（§8）。(b) **Metal block 默认**：`TfmModel` 不给 `block_backend` 时取 `DEFAULT_BLOCK_BACKEND`（layernorm、rmsnorm 都是 `"auto"`）：参数全在 MPS 上时用 Metal 的 block（DESIGN-metal.md），用不了就不出声地退回 PyTorch，原因在 `block_backend_info()`；不在 MPS 上时和 1.4.0 一样（CPU 上输出、梯度和 `"torch"` 逐位相同）。依据是 Metal block 第 3 步的速度闸门和第 4 步的训练 A/B（DESIGN-metal.md §9.2、§9.4），实测覆盖的范围见 §6.1。`metal/` 只改了 plan.py 的一处（默认的退回不发警告）。新测试 T19（含构造处的 lint，§8）。(c) **fit 1.2.0**（DESIGN-fit.md）：`FitConfig.metal_shape`；设置记录加 `block_backend_used`、`tuning_sha256`（A/B 和续跑都比）；调优缓存放 `run_dir/metal-tune.json`。(d) **修正**：第 2b 步写的 `RMSNorm.set_extra_state`（Metal block 开发时的树，那时库版本是 1.4.0；发布的 1.4.0 里还没有 RMSNorm）用一步的 `.to("cpu", torch.float64)` 转换状态；torch 2.13 在 MPS 上对 int64 张量这样转，返回的是把整数的位当成 float64 读出来的值（[1, 0] → [5e-324, 0.0]），所以放在 MPS 上的 RMS 状态（`{k: v.to("mps")}` 移过去的状态字典，或 `torch.load(map_location="mps")` 读的）被拒绝，虽然值是对的。现在先挪到 CPU 再转换（`state.detach().to("cpu").to(torch.float64)`，§6.1）。Metal block 第 4 步的 MPS 测试查出来的；测试：T19 的 extra 部分（CPU）、T19M 的 state_mps 部分（MPS）。**版本 1.4.0 → 1.5.0**（Python、JS、C、Node 扩展；写的文件 `meta.producer` 是 “nnx-tfm 1.5.0”，所以 LayerNorm 文件只有这一行和 1.4.0 写的不同，T1 用例文件的 producer 跟着变；T14 e 的两处版本字面量改成 1.5.0）；1.4.0 时存的 fit 检查点在 1.5.0 里不能续跑（设置记录里有 nnx_tfm 和 fit 的版本） |
| 1.5.1 | 2026-11-25 | **反序列化的模型载入门的库**（修的是 1.5.0 的已知限制，范围比当时写的大）。缺陷：门的库（`qsilu_module()`、`rsilu_module()`，设模块的全局变量 `_QS`、`_RS`）只在 `TfmModel`、`MlpModel` 构造时载入，前向只读这两个全局变量（不在前向里载入：fit 用 fullgraph 编译）；整个模型的反序列化（`torch.load` 带不带 `weights_only`、pickle、`copy.deepcopy` / `copy.copy`、multiprocessing 的 spawn）走 `__setstate__`，不走构造。所以在没建过这种模型的进程里：qswiglu、rswiglu 的 TfmModel 在 CPU 上、MPS 上明写 `"torch"` 时、默认的 Metal block 退回 PyTorch 时（训练时 dropout > 0、`NNX_METAL_DISABLE`、functorch、规划不了的形状）跑不了（AttributeError；torch.compile 下是 dynamo 的 Unsupported），存储点模式也一样；rsilu、qsilu 的 MlpModel 在任何设备上都跑不了；直接调用公开的 `qswiglu_f32_exact` / `rswiglu_f32_exact` 也不行。默认的 Metal block 真走 Metal 时没事（Metal 规划时自己载入门的库，metal/gen.py），所以 1.5.0 的 MPS 测试没查出来。修法（§6.1）：`_load_gate(kind)`（rswiglu / rsilu → `rsilu_module()`，qswiglu / qsilu → `qsilu_module()`，relu、swiglu 不载入）由两个构造、`TfmModel.__setstate__`（`super().__setstate__` 之后、默认后端重新注册之前）和新的 `MlpModel.__setstate__` 调用；公开的两个精确门先载入自己的库再调私有的 `_qswiglu_f32_exact` / `_rswiglu_f32_exact`（原来的函数体），前向调私有的。前向除了改调私有的门以外不变，里面没有载入的调用（fullgraph 编译 1 张图、0 断图，T20）。代码只改 `model.py`（另有版本号，见下）：格式、金标准、输出一位都不变（构造的模型和两个精确门和 1.5.0 逐位相同；T20 之外单独核对过，核对的记录不在本仓库）；pickle 的内容不变，1.5.0 写的整个模型的 pickle 在 1.5.1 里直接能用。行为的变化：门的库坏了或找不到时，反序列化当场报错（和构造一样），以前要到第一次前向。门的库第一次载入加了锁（`_GATE_LOCK`）：几个线程同时构造或反序列化门模型也安全（构造从 1.0.0 起就有这个竞争；T20 的 threads 部分）。明写 `"auto"` / `"metal"` 的模型在新进程里前向照旧报 E_STATE（1.4.0 起的规矩，DESIGN-metal.md §2.1，不改）。**版本 1.5.0 → 1.5.1**（Python、JS、C、Node 扩展；写的文件 `meta.producer` 是 “nnx-tfm 1.5.1”，T1 用例文件的 producer 跟着变；T14 e 的两处版本字面量改成 1.5.1）；FIT_VERSION 仍是 1.2.0，fit 的代码没改，但设置记录里有 nnx_tfm 的版本，所以 1.5.0 时存的 fit 检查点在 1.5.1 里不能续跑；Metal 调优缓存的键里有库的版本，1.5.0 存的条目在 1.5.1 里查不到（DESIGN-metal.md §3.8）。新测试 T20（§8） |
| 1.5.1（库版本不变：门的库载入的边角） | 2026-11-26 | **门的库载入的三个边角：同一个线程的重入报 E_STATE；fork 的子进程重新执行执行了一半的库；reload 保留门的状态**（1.5.1 最后核对时记下的 C2-1、C2-3、C2-4，开发记录，不在本仓库；2026-11-26 定下两处都改（重入的检查和 fork 的修复），版本号不升，仍是 1.5.1）。只改 `train/python/nnx_tfm/model.py`（和测试 T20）；格式、输出、pickle 的内容都不变，`nnx_tfm.__version__` 仍是 1.5.1，所以版本号看不出下面这些行为的变化：(a) **新的 E_STATE**：门的库执行的那几毫秒里，执行它的线程自己又来载入同一个库（信号处理函数、trace / profile 函数、终结器）时报 NnxError E_STATE（“loaded again by the thread that is executing it”），以前它拿到执行了一半的模块，常数设好时还把它发布给所有线程；这个错抛出去时外面那次载入也失败，下一次载入从头来。(b) **fork 的修复**：别的线程正在执行门的库时 fork，子进程把那个执行了一半的库从 `sys.modules` 里去掉，第一次载入时重新执行，`sys.dont_write_bytecode` 回到执行之前的值；以前子进程里的库只执行了一半，多半用不了（读模型或第一次前向时报错），标志一直是 True。fork 的线程自己正在执行的不去掉。(c) **reload 保留状态**：门的状态放在包上的持有者 `nnx_tfm._model_gate_state` 里，`importlib.reload(nnx_tfm.model)` 和 IPython 的 %autoreload（superreload，先清空模块的命名空间）都保留 `_QS`、`_RS`、锁和 at-fork 钩子（每个模块的命名空间一个）：reload 以前建的门模型照常能跑，以前 reload 把 `_QS`、`_RS` 设回 None（这些模型的前向 AttributeError，直到下一次载入），1.5.1 的第一版还每次换锁、多注册一个钩子；再 import 一份 `nnx_tfm.model` 时两份共用状态，fork 的子进程里都在同一把新锁上。不管的：包 `nnx_tfm` 自己被清空命名空间时持有者丢了（`_load_gate` 的 Not covered、§6.1）。测试：T20 的 threads 部分多 4 个子进程（reload、reentry、forkmid、forkself，§8） |
| 1.5.1（库版本不变：载入的清理） | 2026-11-26 | **`_import_by_path` 的清理里，恢复 `sys.dont_write_bytecode` 放进内层的 finally**（最后核对记下的 Y1，开发记录，不在本仓库；2026-11-26 定下先单独做成一个小改动）。上一行的改动让清理先去掉 `_LOADING` 的记录、再恢复标志：去掉记录之后马上来一个异步异常（KeyboardInterrupt）时，以前恢复会被跳过，这个进程的标志就一直是 True（只是不再写字节码）。现在恢复在内层的 finally 里，这样来的异步异常不会再跳过它（有 Python 写的 trace 函数或 sys.monitoring 回调逐行跟着这一帧时除外，§6.1）；顺序不变。还不管的：另一个线程正好在这两步之间 fork 时，子进程的标志一直是 True（§6.1）。代码只改 `train/python/nnx_tfm/model.py` 的这几行，另外改了几处文字（`model.py` 的注释和 docstring、上一行变更记录、§6.1、§8 的 T20 一句、`common/README.md`、`train/README.md`、T20 和 `summary_t9.js` 的注释）；格式、输出、pickle 的内容都不变，`nnx_tfm.__version__` 仍是 1.5.1。没有新的固定测试，做过一次性的核对（开发记录，不在本仓库） |
| 1.6.0 | 2026-11-26 | **MLP 的激活加 `tanh`**（方案 B1：有理式）：`act` 的可选值从 relu、rsilu、qsilu 变成 relu、rsilu、qsilu、tanh，**默认仍是 relu**（`spec/schema.json` 一处，JS 的内嵌副本、C 的 `infer/c/nnx_schema.h` 由它生成）。`"tanh"` 指新库 `common/rtanh/` 的有理函数 RTanh：x·P(x²)/Q(x²)（P 是 x² 的 9 次多项式，Q 是 10 次），\|x\| > 19.0625 时是 ±1，结果夹到 [−1, 1]，按 double 的规范顺序算，存储 z_i = f32(RTanh(s_i))（和 MLP 的 rsilu、qsilu 一样是 double 版）；不是 libm 的 `tanh`、`Math.tanh` 或 `torch.tanh`。定义、常数的记录 `rtanh.json` 和它的 sha256、证明的和实测的精度、不承诺的：§2.7。C：`mlp_act` 调 rtanh.h 的 `rtanh_d2`（NEON 两两）和 `rtanh_d`（标量尾巴；可移植构建全走它），`NNX_ACT_TANH = 3`。JS：`RTanh.rtanh`（tfm.js 新依赖 `../../common/rtanh/js/rtanh.js`；浏览器要在 tfm.js 之前载入它（全局 `RTanh`），bundle 已含它）。PyTorch：float32 训练用 `torch.tanh`，float64（`model.double()`、存储点模式）用库的 `rtanh_torch`（§5.6）；库按文件路径载入（`model.rtanh_module()`，和 rsilu、qsilu 一样在构造和反序列化时载入，同一把锁）。C、JS、Python 载入 tanh MLP 时逐位核对常数，不等报 E_UNSUPPORTED，JS 另拿 `RTanh.rtanh` 和自己的 RTanh 在 `tProbe()`（4,160 个输入）上逐位比；内核探针加 TANH 组（`NNX_PG_TANH`，位 13，排在 ALLOC 后面：已有的组的位、用例和期望值都不变）；金标准加 `golden-mlp-tanh`（原来 9 个逐字节不变；JS 的自检从此也依赖 `RTanh.rtanh`）；trace 不加种类（48、50 照旧）；`NNX_TEST_BREAK=29`（tanh 用 y ⊗ (1 ⊘ Q) 代替 y ⊘ Q）；`nnx_test act` 收 tanh。原来不出声地当成别的激活的地方改成报错（schema 的校验在它们之前就挡住了未知的值，所以已有的文件不受影响）：C 的 act 解析逐个按名字认，认不出报 E_VALUE（位置 `act`；以前当成 relu）；`mlp_act` 遇到不认识的代码 abort（以前 relu、rsilu 以外都按 qsilu 算）；JS 的 `MlpModel` 认不出的 act 报 E_VALUE（以前按 qsilu 算）；Node 扩展的 `info.act` 遇到不认识的代码报 E_STATE（以前报成 relu）。relu、rsilu、qsilu 的 MLP 和 transformer：输出、trace、金标准都不变（T21 c 比 relu、rsilu、qsilu 的 MLP 和金标准；集成时另把 T2 原有的 777 项在 1.5.1 和 1.6.0 的 JS 和 C（NEON、可移植、两种 trace 构建）上各算一遍：输出和 trace 0 个不同）。**版本 1.5.1 → 1.6.0**（Python、JS、C、Node 扩展；写的文件 `meta.producer` 是 “nnx-tfm 1.6.0”，T1 用例文件的 producer 跟着变；T14 e 不再写死版本和可选值，改从 tfm.js 的 `VERSION` 和 schema 取）；FIT_VERSION 仍是 1.2.0，fit 的代码没改，但设置记录里有 nnx_tfm 的版本，所以 1.5.1 时存的 fit 检查点在 1.6.0 里不能续跑；Metal 调优缓存的键里有库的版本，1.5.1 存的条目在 1.6.0 里查不到（DESIGN-metal.md §3.8）。新测试 T21（§8） |
| 1.7.0 | 2026-12-03 | **2026-12-03 审查的修正**（一次外部代码审查提的十条，复核都属实；2026-12-03 定下直接改，底层接口的句柄那一条只写明、代码不变，见 (c)；下面的“第 N 行”“第 N 条”是那次审查的编号，审查记录不在本仓库）。格式、金标准、推理的输出一位都不变。(a) **转换器的 .js 网络**（审查第 1 行）：.js 网络文件是程序（node 的 require 会运行它和它导出的函数），所以只在明写 `trust_js=True`（命令行 `--trust-js`；`train/tools/dump-wizard-net.js` 自己也要 `--trust-js`）时读；只收 `.json`（当数据读）和 `.js` 两种名字，别的（`.JSON`、没有扩展名、`.mjs`、`.cjs`、`.node` 等）和实际文件不是 .js 的 .js 名字（符号链接）都拒绝、不运行，报告里 `refused: true`（§3.2）。以前不明写也运行 .js，`.JSON` 和没有扩展名的文件也当 JS 运行。仓库里转换 Wizard 网络的测试（T4、T4b、T4c、T8）明写，T4、T4b 有被拒绝的网络时失败；新测试 T4h（§8）。(b) **Node 扩展的 rows**（第 2 行）：`mlp`、`mlpBatch` 先把 rows 拷进扩展自己的内存，C 检查和使用的都是这份拷贝（rows 在 SharedArrayBuffer 里、被别的线程改时，以前会写到输出数组外面）；`nnx_mlp_batch` 的并集路径用它实际写出的列表长度；`nnx_tfm.h` 写明直接用 C 库时调用期间别的线程不许改 rows（§6.4，T5 f）。(c) **Node 扩展的底层句柄**（第 3 行）：代码不变；§6.4 和 `infer/README.md` 写明底层接口的信任边界（handle 是放着原生指针的可写内存，在原地改过的 handle 扩展照样收下；同一个进程里运行的代码都是被信任的；公开的 API 不交出 handle，只有 `_addon()` 的 `pack` 给出）。(d) **`io.write_model`**（第 5 条）：`overwrite=False` 时先查全部目标再写，拒绝时目录不变（以前先写出新的 .bin 再拒绝 .json，§6.1）；新测试 T22。(e) **Metal block 的算子选择**（Metal 那一条）：投影和类型嵌入的参数要梯度时也选训练算子（block 全冻结、只训投影或类型嵌入时以前选了推理算子，第一次 backward 报错；DESIGN-metal.md §2.4，T17d）；no_grad 下不多算。(f) **fit 1.3.0**（第 1–4 条，DESIGN-fit.md §10）：`export="best"` 只导出属于这次运行的 `best.pt`；检查点记架构，续跑拒绝别的架构（只改 dropout 时记日志）；`cand_softmax_ce` 改成 `-log_softmax`（分数平移很大时以前损失和梯度都错；普通输入上差一个 ulp 左右，训练的轨迹因此不逐位相同）；验证可以按 `n_terms` 加权（`cross_entropy(..., return_terms=True)`）。(g) **测试的运行脚本**（第 6 条）：`infer/exp/tests/run_all.sh`、`common/rsilu/tests/run_all.sh` 的退出码跟着汇总，这次该写却没写（或比这次运行早、或读不了）的结果算失败；两处的每个测试单独跑时也是没通过就返回 1（以前只写结果、总是返回 0；`fastexpf_js_all.js` 也是）；`run_all.sh` 容下测试的非 0 退出码，照样往下跑、照样写汇总，返回非 0 的测试算失败（写完结果才出错的也算）；`infer/exp` 的脚本被测试以外的步骤停下时也先写汇总。**版本 1.6.0 → 1.7.0**（Python、JS、C、Node 扩展；写的文件 `meta.producer` 是 “nnx-tfm 1.7.0”，T1 用例文件的 producer 跟着变；转换出的文件 `meta.converted.by` 也跟着变）：转换器的缺省变了（不明写就不运行 .js），照 1.2.0 改默认值的先例升小版本；fit 1.2.0 → 1.3.0。1.6.0 时存的 fit 检查点在 1.7.0 里不能续跑（设置记录里有 nnx_tfm 和 fit 的版本）；Metal 调优缓存的键里有库的版本，1.6.0 存的条目在 1.7.0 里查不到（DESIGN-metal.md §3.8）。新测试 T4h、T22；T5 加 f；T9 CPU 加 export、arch、loss、valterms，T9 MPS 加 loss、valterms；T17 加 T17d（§8，DESIGN-metal.md §8.3） |

### 审查意见的处理（第 3 步）

13 条全部接受；F12 的第二半（“不改 ai.js 源码文本”）只接受了一部分，原因写在表里。各节里改过的地方标了【F编号】。

| 编号 | 问题 | 怎么改的 | 位置 |
|---|---|---|---|
| F1 | trace 只在测试构建里，生产构建的 double 层面没被核对 | C 内核里只许用 `NNX_TRACE(...)` 宏，生产构建展开成空，除宏定义外不许有 `#ifdef NNX_TRACE`，grep 测试强制；trace 构建的编译选项和生产构建完全相同，只多 `-DNNX_TRACE`；T2 另比 trace 构建和生产构建的全部输出；JS 不另写带 trace 的函数，在同一组前向函数里放 `if (TR !== null)` 钩子，T8 报钩子的开销 | §5.5、§6.3、§8 T2、T8 |
| F2 | T3 容差太松、默认初始化看不出导出错误 | T3 导出前把全部参数重抽（LN gain 1+N(0,0.3²)，偏置和类型向量 N(0,0.5²)）；PyTorch 加“float64 + 在每个 float32 存储点舍入”的参照模式，门槛收到 1e-6·(1+\|y\|)（实测最大差 0：全部逐位相同，见 README）；加语义反面对照（ln1/ln2 对调、eps 写成 float32、两个头的权重对调、类型向量打乱、eps 缩 10 倍），每种都必须被 T3 查出 | §5.6、§6.1、§8 T3 |
| F3 | 随机结构的 d 全是 4 的倍数 | d 加 1、2、3、5、7、9、33，至少 1/3 是奇数；输出个数、MLP 宽度含奇数和 1；投影的 in 含 1 | §8 T2 |
| F4 | ±0、NaN 的路径测不到；NEON 的 max、relu 指令没规定 | §5.4 写明：softmax 的最大值只许 FMAXNM 或比较加选择，禁止 FMAX；relu 只许比较加选择；跳过 0 项的重算是为“偏置是 −0”这种情形。随机结构加压力组：偏置 −0、整段输入 ±0、部分权重 −0、d = 1；C 加反面对照 k = 7、8、9 | §5.4、§8 T2 |
| F5 | 三边的错误码有歧义、默认解析行为不同 | §2.5 改成“遍历顺序 + 错误码判定表”；JSON 的数一律先读成 double；Python 用 parse_constant 拒绝 NaN/Infinity、先排除 bool；base64 三边都按严格规则自己解；深度 ≤ 64、文本 ≤ 512 MiB、非法 UTF-8、BOM 三边都报 E_FORMAT；重复键三边都报 E_FORMAT（JS 自己扫一遍文本，§11 Q9 改了）；T1 按值比规范形式（数比位模式）；字段表写成 `spec/schema.json`，Python、JS 按表校验，T1 的非法用例按表自动生成 | §2.1、§2.5、§4.3、§8 T1 |
| F6 | “写出全部字段”和“加可选键不升版本”冲突 | 规范形式 = 1.0 的全部字段 + 以后新加的字段只在取非默认值时写出；§7 改称“库的 v2”，格式 version 仍是 1 | §2.1、§2.7、§7 |
| F7 | rswiglu 的系数个数写错、漏了钳位 | 改成 n0..n2、d0..d5 共 9 个 hex，加 guard_tmax = 1e6 和 Horner 顺序；载入时核对 C 的宏、JS 的 `RSiLU.COEFFS`（含 TMAX） | §2.7 |
| F8 | 常数的精度没写；JS 的 sqrt 依赖引擎 | §5.1 写明 ε 是 JSON 读出的 double，scale = 1 ⊘ sqrt(dh)，d、C 按 double 参与；JS 用自己的正确舍入 sqrt（`crsqrt`：先 Math.sqrt，再用精确乘积核对，必要时改 1 ulp），另有内置金标准自检 `selfTest()`；README 写明浏览器只在 V8 上测过 | §5.1、§5.5 |
| F9 | C 的 strtod 受 locale 影响 | 先按 RFC 8259 的数字语法检查，再用 strtod_l + C locale；T1 加一个 de_DE locale 下的 C 用例 | §6.3、§8 T1 |
| F10 | 缓存头的 uid 没定义；sha256 只覆盖二进制 | 定义 modelId（§4.4），Python、JS、C 的 info 里都有；缓存头存它的前 8 字节；nnx_context 开头先把缓存标成无效，成功才写 len；cand 核对 len == C | §4.4、§6.3 |
| F11 | 几处小的不一致 | (a) cols 上限放到 4096 个区间，删掉“任意列下标表也能写”；(b) base64 内嵌只给 bin ≤ 256 MiB，三边都报 E_VALUE；(c) MLP 的 rows：没列出的行不写，测试只比列出的行；(d) Node 扩展用 NAPI_MODULE_INIT | §2.2、§2.5、§3.1、§5.2、§6.4 |
| F12 | 转换器收得太多；ai.js 参照靠改源码 | 转换器只收 type 'tfm'、MLP（f32、f16）和 'tfm-exp-swiglu'（SG-play、SG-bid），别的 'tfm-exp' 先用现有的 make-net-js 转。参照的 exp 改成测试进程里 `patchMathExp()` 全局替换，不再按函数名改 exp。**没全接受的部分：** ai.js 不导出 tfmKVContext 这些内部函数，不改源码文本就拿不到；所以仍在内存里加一处导出（锚点 `return { LEVELS, mulberry32,` 必须唯一，不唯一就报错），这一处不碰任何数值代码 | §3.2、§8 T4、§9 |
| F13 | trace 没收注意力的 s_j、p_j | 加 s_j、p_j，另加 ff1 的输出、投影输出、各部分的投影输出等检查点；id 的编排改了（下标放宽到 28 位）；加调试模式，按 (id, 位模式) 逐项列出 | 附录 A |

第 3 步实现时另外定下的（不是审查意见）：

- 转换器写在 Python 里（`python/nnx_tfm/wizard.py`），这样写 nnx 文件的只有一份代码（PyTorch 导出器和转换器共用 `io.write_model`）。.js 网络文件由 `tools/dump-wizard-net.js` 用 node 读出来（require 会运行文件，所以要明写 `--trust-js`）。
- 去掉“打包后的内存 ≤ 2^32 字节”这条上限：它依赖 C 的打包方式，三边很难算得一样。C 自己分配不出来就报 E_NOMEM。
- 转换器另有 checkpoint 路径（`torch.load(…, weights_only=True)`，结构取自同架构的导出），给训练中途、还没导出的 checkpoint 用（§3.2，T4c）。
- 金标准（`spec/golden/`）和字段表一样嵌进 `js/tfm.js`，由工具生成、测试核对一致。
- 名字、`app`、`meta` 不进模型身份（§4.4）：只差这些的两个模型 modelId 相同。

第 4 步实现时定下的（C 库、Node 扩展；§6.3、§6.4 已按实现改写）：

- **C 也保留 `meta`、`app`**（原来写“只查语法、不保留”）：配置里留着解析出来的整棵 JSON，规范形式（`nnx_config_canonical`）因此和 Python、JS 的一样完整，T1 三边按值比整份配置（含 meta、app）。
- **防融合屏障**：除了 `-ffp-contract=off`，每个不精确的积（注意力的 p·v、LayerNorm 的 q·q 和 ((x−μ)·r)·γ、分数乘 scale）后面都放一个空 asm 屏障（`NNX_KEEP`，和 rsilu.h、crexp.h 一样），所以 `-ffp-contract=on`、`fast` 编出来的结果也逐位相同（T2 实测）。默认编译选项照旧是 `off`。
- **trace 宏**：编译开关 `-DNNX_TRACE` 在唯一的那处 `#ifdef` 里被 `#undef` 成函数式宏 `NNX_TRACE(kind, l, t, i, v)`（宏要用到作用域里的 `ws`）；别处只有宏调用和 `if (NNX_TRACE_ON)` 语句，不另写预处理分支（`tests/t2_lint.sh` 查，含反面用例）。一块候选（最多 8 个）里第 r 个候选的检查点用 token 号 2²⁰ + r 记到它自己的累加器，写进 id 时仍是 2²⁰ − 1（附录 A 不变）。
- **打包**：transformer 的权重转置成 double（输入维在外、输出维补到 8 的倍数；Q、K、V 三段和门控 FFN 的 a、c 两段各自补齐），MLP 的权重转置后留 float32（§5.4 e）。调用方给的 bin 地址不是 4 字节对齐时先拷一份再打包。
- **工作区**：上下文按 32 行一块做 LN、线性层和 FFN（临时缓冲区的大小和 C 无关，只有 tok、Q、注意力输出、K/V 跟 C 成正比）；候选 8 个一块。
- **跳过 0 输入**只用在 MLP（Wizard 的 transformer 里输入投影只占很小一部分时间）。
- **head dim 的快路径**：NEON 的分数按 8 个 key 一组算（任何 dh 都是；每条 lane 照旧 e 从 0 依次 fma），注意力输出按 8 个 e 一组（4 条独立的链），dh 是 8 的倍数时输出全走这条路，别的 dh 剩下的部分两个一组、再加标量尾巴；1.2.0 时没有另写 dh = 8 两行一起的核（当时实测在 native-fwd 的 1.05–1.11 倍）；1.3.0 加了（见变更记录、§5.4 f；实测见 §8 T13 的测速）。
- **ASan 构建**（`__has_feature(address_sanitizer)`）在打包内存和工作区的每块后面留 64 字节、标成不可访问（`NNX_GAP`），越界到相邻数组也能被 ASan 查出；别的构建没有这个间隙。
- **错误码**多一个 `E_IO`（`nnx_load_file` 读不了文件；JS、Python 报它们自己的 I/O 错误）。`nnx_load*` 失败时 `*out = NULL`。
- **Node**：配置是对象时先用 `js/tfm.js` 校验（错误和 JS 一样），再 `JSON.stringify` 交给 C；是 JS 字符串时按 UTF-8 编码（单独的代理项会变成 U+FFFD，这种文本作为字节本来就不是合法 UTF-8）。纯上下文模型（没有候选头）的原生 Context **没有 K、V**（C 的缓存大小按设计是 0）；有候选头的模型 K、V、u 是缓存的零拷贝视图。`verify: false` 对应 C 的 `NNX_PACK_NOVERIFY`（只跳过 sha256）。`trace: true` 用 trace 构建的扩展 `build/nnx_tfm_trace.node`。

### 审查意见的处理（第 6 步）

第 5 步的实现审查提了 11 条（R1–R3 中等，R4–R11 轻微），全部接受。R10 选了“改文档”那一半（理由在表里）。各节里改过的地方标了【R编号】。

| 编号 | 问题 | 怎么改的 | 位置 |
|---|---|---|---|
| R1 | 原生 MLP 的 `forward(x, out, [])` 写了全部行（零长度的 Int32Array 没有数据指针，扩展当成了“没给 rows”） | 扩展分开“给了 rows”和“没给”：给了但长度为 0 时传一个非 NULL 的指针，C 一行不写。T6c 比 JS、原生、trace 构建的整个输出数组（预先填哨兵值）和 trace；T2 加 50 个 rows = [] 的 MLP 用例（比隐藏层的 trace） | §6.4、§8 T2、T6 |
| R2 | 不安全的浮点选项（-ffp-model=fast、-funsafe-math-optimizations、-fassociative-math、-freciprocal-math）能编过，自检也过，但 double 中间值大面积偏离 | 四件事：(1) `__ARM_FP_FAST` 也 `#error`；(2) `c/nnx_internal.h` 在全部代码之前放 `#pragma clang fp reassociate(off)`、`reciprocal(off)`，实测能编过的禁用选项编出来全部逐位相同、trace 相等，允许的选项编出来的机器码和不放时完全一样；(3) `nnx_selftest` 加内核探针：生产内核在构造好的输入上，double 中间值逐位比，去掉 pragma 的测试构建自检失败；(4) 文档列出禁用的选项，“不依赖编译选项”改成“在允许的编译选项下” | §5.4、§5.7、§6.3、§8 T2 |
| R3 | 扩展底层函数 `cand()` 的长度检查在 size_t 里溢出，可以越界读写 | 用 `__builtin_mul_overflow` / `add_overflow` 算 K·nCand 和 offset + (K−1)·stride + candDim。另外按同一个标准查了别的底层函数：要写的数组和模型内存重叠、Y 和缓存重叠、rows 和 y 或模型内存重叠，都报 E_ARG。T5 在 ASan 构建的扩展里核对（含审查的复现） | §6.4、§8 T5 |
| R4 | Python 读超过 4300 位的整数字面量报 E_FORMAT，JS、C 读成 +∞ | `json.loads` 加 `parse_int`：超过 4000 个字符的用 `float()`（没有位数上限，舍入正确），其余照样是 int | §2.1、§8 T1 |
| R5 | meta / app 里的 `-0`（Python 读成整数 0）和键 `"__proto__"`（JS 丢掉）三边不一致 | Python 的 `parse_int` 把 `-0` 读成 −0.0；JS 的 `copyJSON` 用 `Object.defineProperty` 写键 | §2.1、§8 T1 |
| R6 | 合法的极小 eps（1e-300、5e-324）在 PyTorch float32 里是 0，常数行的 LayerNorm 得 NaN | 选了“校验时要求”那一半：eps ≥ 2^-126（float32 最小的正规数），字段表加 `min`，三边都查。这样任何合法的模型都能用 float32 训练（MPS 会把次正规数冲成 0，所以下限取正规数）。T3 核对 2^-126 在 CPU、MPS 的 float32 下有限 | §2.2、§2.5、§8 T1、T3 |
| R7 | 导入 rsilu 时往只读的 `../rsilu/python/` 写 `__pycache__` | `rsilu_module()` 在 `exec_module` 前后临时设 `sys.dont_write_bytecode = True`。T3 在新进程里核对（另有对照：普通导入会写） | §6.1、§8 T3 |
| R8 | JS 的 MLP 在 out 和 x 是同一块内存时算错（原生是对的） | JS 和 Node 包装层：输入和输出重叠时先拷输入，结果和不重叠时一样（C 先算完整层再写，本来就是这个结果）；输出和 Context 的 K、V、u 重叠报 E_ARG（候选边算边读它们，JS 一个一个算、C 8 个一块算，结果会不一样）。修改时另查出同一类的一处：原生 `context(x, reuse)` 的 x 落在复用的缓存里时，C 先写缓存头再读 x，和 JS 不同（直接调扩展实测 37 个模型里 26 个结果不同），NativeModel 现在先拷 x | §6.2、§6.4、§8 T6 |
| R9 | 测试在 `tmp/` 留下 21 GB（`tmp/t4b/in` 18 GB） | T4b 改成按小任务跑、比完马上删；T2 每个构建比完就删它的输出；T2、T4b、T5 通过后删掉自己的目录；`run_all.sh` 最后再清一遍，只留缓存（转换好的网络、局面） | §8、README |
| R10 | §7 说内部函数要写成 `run_block` 的形状，实现没做 | 改 §7：v1 的两条路（C 的 `nnx__context` / `cand_chunk`，JS 的 `context` / `_cand`）是按形状调过的性能代码，现在合并没有可见的好处，却有改坏的风险；v2 加块内因果掩码和追加时再合成一个，到时候用现有的 trace 测试保证 v1 的结果不变。格式和 API 的预留不变 | §7 |
| R11 | 几处文档不一致 | (a) 删掉 `nnx_tfm_node.c` 开头说有 traceList 的那句；(b) README 的 T8 数字换成最后一次测量；(c) 注明 exp 已经定稿，本组件测试用的 crexp.h、crexp.js 和定稿版逐字节相同 | README、`node/nnx_tfm_node.c` |

---

## 0. 总览

**是什么。** nn-accel 的第二个组件（第一个是 `rsilu/`）。一类通用的小型 transformer，外加普通 MLP：

- 训练：PyTorch 模块（能直接训练）和导出器；MPS 上训练时 transformer 的 block 默认走融合的 Metal 实现（1.5.0，DESIGN-metal.md），它只是训练的路径，不进模型文件，推理（JS、C）不用它；
- 推理：纯 JS（浏览器、Node），以及 C 库（NEON 和可移植 C 两条路）加 Node-API 扩展；
- **C 和 JS 的结果逐位相同**，不依赖 JS 引擎、libm 或 CPU 型号；
- 模型文件：一个 JSON（结构、张量表、校验和）加一个 float32 二进制（权重）。

**为什么。** `runs/native-fwd` 的原生前向只认 Wizard 自己的 KV transformer 和 MLP：和 `src/ai.js` 的网络对象绑在一起，head dim 8 写死，d、ff 要是 8 的倍数。v1 把它做成和应用无关的库。Wizard 的网络用转换器转成新格式，结果和 ai.js 逐位相同（前提：ai.js 注意力里的 exp 换成 crexp，见 §5.3）。

**v1 不做：**

- 因果掩码和增长的 KV 缓存（逐 token 生成）、GPU 推理、量化、CUDA。§7 写了 v2 怎么加因果掩码和增量缓存，v1 的格式和 API 给它留了位置。
- 不改 `src/ai.js`，也不接进 Wizard 的对局和采数据。那是以后另外的决定（§11 Q12）。

**依赖。** 都在 nn-accel 里，按相对路径用，只读：

- `common/rsilu/`：RSiLU（C `c/rsilu.h`、JS `js/rsilu.js`、PyTorch `python/rsilu.py`），rswiglu 门用它；QSiLU（C `c/qsilu.h`、JS `js/qsilu.js`、PyTorch `python/qsilu.py`，同一个库，1.2.0），qswiglu 门用它；
- `common/rtanh/`（1.6.0）：RTanh（C `c/rtanh.h`、JS `js/rtanh.js`、PyTorch `python/rtanh.py`；常数 `rtanh.json`），MLP 的激活 tanh 用它；
- `infer/exp/`：正确舍入的 exp（C `c/crexp.h`、JS `js/crexp.js`），注意力的 softmax 和 swiglu 的 SiLU 用它。

**关键决定**（理由在各节）：

| # | 决定 | 理由 |
|---|---|---|
| 1 | 模型 = 上下文 token + 可选的候选 token（每个候选一个 token）。注意力规则固定：上下文 token 互相看，候选看全部上下文和自己 | 这就是“从几个选项里挑一个”的一般形状。上下文的 K、V 每个局面只算一次，候选单算、批量算都行 |
| 2 | 没有候选 token 的模型，就是普通的全注意力 transformer 加平均池化头 | Wizard 的平均池化网络、以后的局面估值都用得上 |
| 3 | token 由“部分”组成：每部分是一个有名字的投影，作用在输入的若干列区间上；投影可以共用 | 一套写法盖住 Wizard 的分段、拼起来的段（773 维）、共用组（tie）、fz 推导特征和记事本 |
| 4 | FFN 四种：relu、swiglu、rswiglu、qswiglu（1.2.0 加），**默认 qswiglu**（1.2.0 起；1.0.0、1.1.0 是 rswiglu） | 作者定的 |
| 5 | 权重和激活存 float32，累加用 double，运算顺序写死，并且照 ai.js 现在的顺序；exp 用 crexp，RSiLU 用 rsilu 库（rswiglu 门用它的 float32 版，MLP 的 rsilu 用 double 版）；MLP 的 tanh 用 rtanh 库的 double 函数（1.6.0） | C = JS 逐位相同；Wizard 网络转过来以后和“注意力用 crexp 的 ai.js”逐位相同 |
| 6 | 权重文件的布局由配置唯一决定（规范顺序、64 字节对齐） | 同样的权重导出两次逐字节相同，sha256 可以直接比 |
| 7 | 校验规则只有一份（§2.5、§4.3），Python、JS、C 各实现一遍，用同一套用例核对 | 三边对“什么是合法模型”不会各说各的 |
| 8 | C 库自己读 JSON，不依赖 Node。Node 扩展是薄包装，模型内存放在 JS ArrayBuffer 里由 GC 管 | C 库能单独用。native-fwd 的经验：Node-API 的 finalizer 在同步长循环里不跑，会漏内存 |
| 9 | 应用专有的东西（Wizard 的推导特征怎么算、输出怎么解释、放哪个槽位）不进运行时，写在 `app` 里，由应用的适配层处理 | 运行时保持通用 |

---

## 1. 模型族

### 1.1 数据流

```
上下文输入 xc：float32 向量，ctxDim 维            候选输入 xk：float32 向量，candDim 维（每个候选一行）
  │ 每个上下文 token = 若干部分（投影 × 列区间）+ 类型向量     │ 候选 token：同样，读 xk 的列
  ▼                                                     ▼
上下文 token t_0 … t_{C−1}（各 d 维）                   候选 token t_*（d 维）
  │ L 个 pre-norm block；只在上下文 token 之间注意         │ 同样的 L 个 block；看全部上下文 token（缓存的 K、V）和自己
  ▼                                                     ▼
最后状态 → lnf → 平均 → m（d 维）                        最后状态 → lnf → h_*
  └─ 上下文头（可选）：y_ctx = W_x·m + b_x                └─ 候选头：y_* = W_c·h_* + b_c（pooled 时再加 W_p·m）
```

### 1.2 token

- **投影**（projection）：有名字的线性映射 in → d，矩阵 W（d × in），偏置 b（d）可选。一个投影可以被多个 token 的部分共用，训练时就是同一组参数。
- **部分**（part）：`{proj, cols}`。
  - cols 是若干半开区间 [a, b)，按顺序拼成 in 维的输入；W 的列按拼接顺序排。
  - 上下文 token 的部分读 xc，候选 token 的部分读 xk。
  - 同一列可以被多个 token 读，也可以没人读。
- **token** = 第 0 部分 + 类型向量 + 第 1 部分 + 第 2 部分 + …（在哪里舍入见 §5.2）。
  - 没有部分的 token 只有类型向量，就是一个可学习的常数 token（= Wizard 研究版的“记事本” registers）。
  - 类型向量：每个 token 一个 d 维向量（`typeEmbedding: true`，默认）。没有位置编码，token 的身份靠类型向量；共用投影的几个 token 也靠它区分。
- 上下文 token 有 C ≥ 1 个。它们的顺序是模型的一部分：注意力和池化都按这个顺序求和。
- 候选 token 只有一种（`tokens.cand`），每个候选用它算出自己的那一个 token。

### 1.3 注意力规则（`mask: "ctx-full"`，v1 唯一的规则）

- 上下文 token 看全部上下文 token 0 … C−1，看不见任何候选。
- 候选 token 看全部上下文 token 0 … C−1，再看自己；看不见别的候选。

所以上下文 token 的各层状态和候选无关：每个上下文只算一次，存下每层的 K、V。每个候选只算它自己的那一个 token，候选之间互不影响，一个一个算和成批算结果逐位一样。这正是 Wizard 现在 kv 网络（`kv: true`）的规则。

### 1.4 block（L 个，pre-norm：归一化在子层之前，种类见下）

```
x ← x + Proj(Attn(LN1(x)))
x ← x + FFN(LN2(x))
```

- **注意力：**
  - `qkv = Linear(d → 3·H·dh)`：先 H·dh 个 q，再 H·dh 个 k，再 H·dh 个 v；第 h 个头在每一段里占 [h·dh, (h+1)·dh)。
  - `proj = Linear(H·dh → d)`，缩放 1/√dh。H·dh 可以不等于 d。
- **FFN**（`ffn.kind`）：
  - `relu`：`ff2(relu(ff1(x)))`，ff1：d → h，ff2：h → d；
  - `swiglu`：ff1：d → 2h，前 h 行是 a、后 h 行是 c，输出 `ff2(silu(a) · c)`；
  - `rswiglu`：同 swiglu，只是门换成 `rsilu(a) · c`，而且门按 float32 算（1.1.0 起）：a、c 先舍入成 float32，再用 rsilu 库的 float32 版（§2.7、§5.2）。RSiLU 是 SiLU 的 C¹ 有理逼近，不用 exp（rsilu 库）。1.0.0、1.1.0 的默认。
  - `qswiglu`（**默认**，1.2.0 起）：同 rswiglu，只是门换成 `qsilu(a) · c`（float32，同上）。QSiLU 是 rsilu 库里只有一个参数的有理 SiLU：max(x, 0) − t / (2 + a t²)（t = |x|），比 RSiLU 粗（和 SiLU 差 ≤ 0.08），但门控 A/B 里和 SwiGLU 一样好，算起来更便宜（一次除法）。
  - 这个 ff1 的行序和 rsilu 库的 `RSwiGLUFFN` / `QSwiGLUFFN`、项目里 SwiGLU A/B 和 RT02 的导出一致。
- 归一化（LN₁、LN₂ 和读出的 lnf 是同一种，由 `norm.kind` 定）：`layernorm`（默认）总带 gain 和 bias；`rmsnorm`（1.5.0）带
  gain，bias 由 `norm.bias` 开关（默认关）。eps 可配。

### 1.5 读出

- 最后一个归一化 `lnf`（和 LN₁、LN₂ 同一种，§1.4），上下文和候选共用。
- **池化** m：全部上下文 token 的 lnf(最后状态) 取平均。只在需要时算：有上下文头，或者候选头 pooled。
- **上下文头**（`outputs.ctx`，可选）：y_ctx = W_x·m + b_x，每个上下文算一份。
- **候选头**（`outputs.cand`，有候选 token 时必需）：y = W_c·lnf(h_*) + b_c。
  - `pooled: true` 时再加 W_p·m（= Wizard 的 readout ctxmean）。
  - W_p·m + b_c 和候选无关，在上下文里算一次存起来（§5.2）。

### 1.6 MLP

`kind: "mlp"`：x → [Linear → 激活] × 隐藏层数 → Linear。隐藏层激活是 relu（默认）、rsilu、qsilu（1.4.0）或 tanh（1.6.0，rtanh 库的有理函数，§2.7），最后一层线性。可以只算最后一层的部分输出行（`rows`，就是 ai.js 的 condForward）。

### 1.7 为什么 v1 一个候选只能是一个 token

Wizard 研究过“候选块”：停顿 token、把候选切成 2 个或 5 个 token、混合 token。这些都没部署。一个候选多个 token，就要在候选块里再做一层注意力，缓存、批量和 API 都更复杂。v1 先做一个 token；以后要的话，按 §7 的“查询块”推广（v2 的生成也要用它）。

---

## 2. 配置（JSON）

### 2.1 总则

- 一个 JSON 对象，UTF-8（不许 BOM），键名区分大小写。
- **不认识的键一律报错（E_SCHEMA）。** 只有 `meta` 和 `app` 里面随便写：运行时不看，原样保留。
- **字段表的唯一来源是 `spec/schema.json`**（下面 §2.2、§2.3 的表是它的说明）。Python 直接读它，JS 里嵌了一份（`infer/tools/embed-schema.js` 生成，测试核对和文件一样）。【F5】
- JSON 里的数一律先读成 IEEE double（就近舍入，溢出成 ±∞；`1e400` 和 400 位、5000 位的整数字面量都是 +∞；`-0` 是 −0）。整数字段要求读出来是有限的整数值（`64` 和 `64.0` 都行，`true` 不行）。布尔只能是 true 或 false。【F5】
  - Python 的 json 默认把整数字面量读成任意精度的 int：超过 4300 位报错，`-0` 成了整数 0。所以 `spec.py` 给 `json.loads` 一个 `parse_int`：`-0` 读成 −0.0，超过 4000 个字符的用 `float()` 读（没有位数上限，舍入正确，这里就是 ±∞），其余照样是 int（比较时按 double）。meta、app 里的数因此三边按值一样。【R4、R5】
  - JS 复制 meta、app 时用 `Object.defineProperty` 写键：`o[k] = …` 遇到键 `"__proto__"` 改的是原型，键就丢了。【R5】
- 名字（投影、token）：`^[A-Za-z][A-Za-z0-9_]{0,63}$`（整串匹配）。投影名不重复；token 名不重复，上下文和候选之间也不重复。
- 导出器写出“规范形式”：**1.0 的全部字段都写出来**，包括取默认值的；以后的 1.x 新加的字段只在取非默认值时写出（这样旧读法还能读不用新特性的新文件）。默认值只是给手写的配置用。【F6】
- 重复的键：三边都报 E_FORMAT。JS 的 JSON.parse 查不出来，所以 JS 在解析前自己扫一遍文本（同时查嵌套深度）。导出器从不写重复键。【F5】

### 2.2 transformer 的字段

| 键 | 类型 | 默认 | 约束和含义 |
|---|---|---|---|
| `format` | 字符串 | 必需 | `"nnx-tfm"` |
| `version` | 整数 | 必需 | `1`（§2.7） |
| `kind` | 字符串 | 必需 | `"tfm"` |
| `name` | 字符串 | 不写 | 给人看 |
| `d` | 整数 | 必需 | token 宽度，1..4096 |
| `layers` | 整数 | 必需 | block 数 L，1..256 |
| `attention.heads` | 整数 | 必需 | 头数 H，1..256 |
| `attention.headDim` | 整数 | d / H | dh，1..1024。d 不能被 H 整除时必须写；H·dh ≤ 16384 |
| `attention.bias` | 布尔 | true | qkv 和 proj 有没有偏置 |
| `attention.mask` | 字符串 | `"ctx-full"` | v1 只认 `"ctx-full"`；`"causal"` 报 E_UNSUPPORTED（v2） |
| `ffn.kind` | 字符串 | **`"qswiglu"`**（1.2.0 起；以前是 `"rswiglu"`） | `"relu"`、`"swiglu"`、`"rswiglu"`、`"qswiglu"`。`"reglu"`、`"relu2"`、`"gelu"`、`"geglu"` 报 E_UNSUPPORTED；别的报 E_VALUE |
| `ffn.hidden` | 整数 | relu 是 2d；swiglu、rswiglu、qswiglu 是 round(4d/3) | h，1..65536。两个默认值的参数量相同，是本项目的约定（d = 64 时 ReLU 128、门控 85） |
| `ffn.bias` | 布尔 | true | ff1、ff2 有没有偏置 |
| `norm.kind` | 字符串 | `"layernorm"` | `"layernorm"`（带 gain、bias 的 LayerNorm）或 `"rmsnorm"`（1.5.0，§5.2 (3b)）；别的报 E_VALUE |
| `norm.eps` | 数 | 1e-5 | 有限，≥ 2^-126（float32 最小的正规数，约 1.18e-38）。再小的 eps 在 PyTorch 的 float32 里是 0 或次正规数（MPS 把次正规数冲成 0），常数行的 LayerNorm 得 NaN；这条下限保证任何合法的模型都能用 float32 训练。C 和 JS 里 eps 照旧是 JSON 读出的 double【R6】 |
| `norm.bias` | 布尔 | 看 `norm.kind`：layernorm 是 true，rmsnorm 是 false | 归一化有没有 bias（1.5.0）。layernorm 写 false 报 E_UNSUPPORTED（不带 bias 的 LayerNorm 没有实现）。和这一种的默认值相同时，规范形式里没有这个键（§2.1 新键的规矩），所以 LayerNorm 模型的规范配置、身份文本和 modelId 和 1.4.0 一样 |
| `typeEmbedding` | 布尔 | true | 每个 token 一个类型向量 |
| `inputs.ctx` | 整数 | 必需 | ctxDim：上下文输入至少要这么多维，1..2^24 |
| `inputs.cand` | 整数 | 有候选 token 时必需 | candDim，1..2^24；没有候选 token 时不许写 |
| `projections` | 数组 | 必需 | 1..4096 个 `{name, in, bias}`；in 是 1..2^24；bias 默认 true |
| `tokens.ctx` | 数组 | 必需 | 1..4096 个上下文 token，每个 `{name, parts}` |
| `tokens.cand` | 对象 | 不写 | 候选 token `{name, parts}`；不写就是纯上下文模型 |
| `…parts` | 数组 | 必需 | 0..16 个 `{proj, cols}`。上下文 token 可以是 0 个（这时要 typeEmbedding）；候选 token 至少 1 个 |
| `…cols` | 数组 | 必需 | 1..4096 个 `[a, b]`，整数，0 ≤ a < b ≤ 所在输入流的维数；各区间宽度之和等于投影的 in【F11a】 |
| `outputs.cand` | 对象 | 有候选 token 时必需 | `{n, pooled}`：n 是 1..2^20；pooled 默认 false |
| `outputs.ctx` | 对象 | 不写 | `{n}`：n 是 1..2^20。纯上下文模型必需 |
| `weights` | 对象 | 必需 | 见 §4 |
| `meta` | 任意 | 不写 | 来源、训练信息等，运行时不看 |
| `app` | 对象 | 不写 | 应用专有的东西（如 `app.wizard`），运行时不看 |

保留的键（v1 遇到报 E_UNSUPPORTED，而不是 E_SCHEMA）：`positions`、`cache`、`tokens.step`（见 §7）。

### 2.3 MLP 的字段

| 键 | 类型 | 默认 | 约束 |
|---|---|---|---|
| `format`、`version`、`name`、`weights`、`meta`、`app` | | | 同上 |
| `kind` | 字符串 | 必需 | `"mlp"` |
| `inputs.x` | 整数 | 必需 | 输入维数，1..2^24 |
| `hidden` | 数组 | 必需 | 各隐藏层的宽度，0..64 个，每个 1..65536。空数组表示只有一个线性层 |
| `act` | 字符串 | `"relu"` | 隐藏层激活：`"relu"`、`"rsilu"`、`"qsilu"`（1.4.0）或 `"tanh"`（1.6.0；RSiLU、QSiLU、RTanh 都是 double 版，§2.7） |
| `bias` | 布尔 | true | 每层有没有偏置 |
| `outputs.n` | 整数 | 必需 | 1..2^20 |

### 2.4 例子

bid4-kv-L3（Wizard 的叫牌 KV 网络）转换后的规范形式，权重表从略：

```json
{
  "format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "bid4-kv-L3",
  "d": 64, "layers": 3,
  "attention": {"heads": 8, "headDim": 8, "bias": true, "mask": "ctx-full"},
  "ffn": {"kind": "relu", "hidden": 128, "bias": true},
  "norm": {"kind": "layernorm", "eps": 1e-05},
  "typeEmbedding": true,
  "inputs": {"ctx": 129, "cand": 24},
  "projections": [
    {"name": "hand0", "in": 13, "bias": true},
    {"name": "wj", "in": 10, "bias": true},
    {"name": "trump", "in": 17, "bias": true},
    {"name": "table", "in": 26, "bias": true},
    {"name": "pos", "in": 6, "bias": true},
    {"name": "seat1", "in": 3, "bias": true},
    {"name": "candb", "in": 24, "bias": true}
  ],
  "tokens": {
    "ctx": [
      {"name": "hand0", "parts": [{"proj": "hand0", "cols": [[0, 13]]}]},
      {"name": "hand1", "parts": [{"proj": "hand0", "cols": [[13, 26]]}]},
      {"name": "hand2", "parts": [{"proj": "hand0", "cols": [[26, 39]]}]},
      {"name": "hand3", "parts": [{"proj": "hand0", "cols": [[39, 52]]}]},
      {"name": "wj",    "parts": [{"proj": "wj",    "cols": [[52, 62]]}]},
      {"name": "trump", "parts": [{"proj": "trump", "cols": [[62, 79]]}]},
      {"name": "table", "parts": [{"proj": "table", "cols": [[79, 105]]}]},
      {"name": "pos",   "parts": [{"proj": "pos",   "cols": [[105, 111]]}]},
      {"name": "seat1", "parts": [{"proj": "seat1", "cols": [[111, 114]]}]},
      {"name": "seat2", "parts": [{"proj": "seat1", "cols": [[114, 117]]}]},
      {"name": "seat3", "parts": [{"proj": "seat1", "cols": [[117, 120]]}]},
      {"name": "seat4", "parts": [{"proj": "seat1", "cols": [[120, 123]]}]},
      {"name": "seat5", "parts": [{"proj": "seat1", "cols": [[123, 126]]}]},
      {"name": "seat6", "parts": [{"proj": "seat1", "cols": [[126, 129]]}]}
    ],
    "cand": {"name": "candb", "parts": [{"proj": "candb", "cols": [[0, 24]]}]}
  },
  "outputs": {"cand": {"n": 21, "pooled": false}},
  "weights": {"dtype": "f32", "endian": "little", "align": 64, "file": "bid4-kv-L3.bin",
              "bytes": 438656, "sha256": "…", "tensors": ["…"]},
  "meta": {"converted": {"from": "runs/v5-tfm-full/nextjs/nets/bid4-kv-L3.js", "sha256": "…",
                         "by": "nnx_tfm.wizard 1.0.0", "at": "…"}, "source": {"…": "原网络文件的 meta"}},
  "app": {"wizard": {"net": "tfm", "slot": "bid", "dims": [153, 21], "kv": true, "readout": "cand", "loader": "loadNet",
                     "ctxInput": {"from": "x", "cols": [0, 129]},
                     "candPack": [{"from": "x", "cols": [129, 153]}],
                     "segmentNames": ["hand0", "…"], "tieGroups": [["hand0", "hand1", "hand2", "hand3"], ["seat1", "…"]]}}
}
```

（`sha256` 和 `tensors`（这个网络 56 项）在真文件里由导出器填好，这里从略。`bytes` 是按 §2.6、§4.1 的规则算出来的。`app.wizard` 是转换器实际写的样子：ctxInput 是上下文流取 x 的哪几列，candPack 是候选流按顺序从哪里拼（x 的列、fz 的 F）。）

N-C1F（出牌 KV 网络，readout ctxmean 加 fz）和它的差别：

- `inputs` 是 `{"ctx": 396, "cand": 74}`。
- 22 个上下文 token。hand0..3 共用投影 `hand0`，played0..3 共用 `played0`，trick0..3 共用 `trick0`，opp1..5 共用 `opp1`；连同候选的投影一共 11 个投影。
- 候选 token 有两个部分；投影 `fz` 是 `{"name": "fz", "in": 8, "bias": false}`：
  ```json
  "cand": {"name": "cand", "parts": [{"proj": "cand", "cols": [[0, 66]]}, {"proj": "fz", "cols": [[66, 74]]}]}
  ```
- `outputs` 是 `{"cand": {"n": 126, "pooled": true}}`。
- `app.wizard.candPack`：x[396:462] 后面接 F（FEAT.derive(x) 里 deriveIndex 那几列）。`app.wizard.fz` 原样记下 ids、deriveIndex、deriveVersion、deriveSha1。

核对过：按 §2.6 的张量表去重以后，参数个数正好等于训练时记的 `meta.params_unique`（N-C1F 137918 个，bid4-kv-L3 109653 个）；二进制按 §4.1 排好分别是 551680 和 438656 字节。

### 2.5 校验规则（Python、JS、C 都照这个实现）【F5 重写】

一个文件可能同时错好几处。为了三边报的错误码一样，检查**按下面的固定顺序**做，报第一处错。

**第 0 层：文本**（读的是文件或文本时；直接给对象时跳过，只查深度）

1. 超过 512 MiB；开头是 BOM（EF BB BF）；不是合法的 UTF-8；嵌套深度（数组和对象，最外层算 1）超过 64；重复的键；不是合法的 JSON（含 `NaN`、`Infinity` 字面量、尾随的垃圾）：E_FORMAT。
   - Python：先查长度、BOM、严格 UTF-8 解码，再 `json.loads(…, object_pairs_hook=查重复, parse_constant=抛错)`；解析以后用迭代（不递归）查深度；深到 json 模块自己递归出错（RecursionError）的也报 E_FORMAT。
   - JS：字节先用 `TextDecoder('utf-8', {fatal: true})`；文本自己扫一遍查深度和重复键（键名有转义时用 JSON.parse 解出来再比），然后 JSON.parse。
   - 字符串里单独的代理项转义（如 `"\ud800"`）是合法的 JSON，照收（名字的正则会拒绝它）。

**第 1 层：头**

2. 不是对象；`format` 缺或不等于 `"nnx-tfm"`：E_FORMAT。
3. `version` 缺、不是整数（含布尔、非整数的数）：E_SCHEMA；是整数但不等于 1：E_VERSION。
4. `kind` 缺、不是字符串、不是 `"tfm"` 或 `"mlp"`：E_SCHEMA。

**第 2 层：按字段表遍历**（`spec/schema.json`；对象内的顺序如下，数组按下标顺序）

5. 对象：先查保留的键（表里的顺序），有就 E_UNSUPPORTED；再查不认识的键，有就 E_SCHEMA；然后按表的顺序逐个字段：缺必需的 E_SCHEMA；在的就按下表查类型和值，再往里走。
6. 判定表：

| 字段的类型 | 类型不对（E_SCHEMA） | 值不对 |
|---|---|---|
| 整数 | 不是数；布尔；读成 double 后不是有限的整数（`64.5`、`1e400`、`"64"`、`true`） | 超出范围：E_VALUE。`weights.align` 不等于 64：E_UNSUPPORTED |
| 数（只有 `norm.eps`） | 不是数；布尔 | 不是有限的正数，或小于字段表的 `min`（eps 是 2^-126）：E_VALUE【R6】 |
| 布尔 | 不是 true / false | — |
| 字符串 | 不是字符串；名字、文件名、sha256 不合正则 | 不在可选值里：E_VALUE；在“保留值”里（`causal`、`reglu` 等；`rmsnorm` 在 1.5.0 以前也是）：E_UNSUPPORTED；`weights.dtype`、`weights.endian` 不对：E_UNSUPPORTED |
| 数组 | 不是数组 | 元素个数超出范围：E_VALUE（先查个数，再查元素） |
| 区间 `[a, b]` | 不是正好两个元素的数组；元素不是整数 | 数值关系在第 3 层查 |
| 对象 | 不是对象（null、数组都不算） | — |

**第 3 层：字段之间的规则**（按这个顺序）

7. 投影名重复；token 名重复（上下文和候选一起算）；部分引用了不存在的投影：E_SCHEMA。
8. `attention.headDim` 没写而 d 不能被 H 整除：E_SCHEMA（缺必需的键）。
9. `tokens.cand`、`outputs.cand`、`inputs.cand` 三个不是同有同无；纯上下文模型没有 `outputs.ctx`：E_SCHEMA。
10. `weights` 里 `file` 和 `base64` 不是正好有一个：E_SCHEMA。
11. H·dh > 16384：E_VALUE。
12. cols：a < 0、a ≥ b、b 超过所在输入流的维数（上下文 token 是 `inputs.ctx`，候选 token 是 `inputs.cand`）、各区间宽度之和不等于投影的 in：E_VALUE。
13. 有投影一次都没被用到：E_VALUE（不许带死权重）。
14. 没有部分的上下文 token 却是 `typeEmbedding: false`；候选 token 没有部分：E_VALUE。
15. `norm.bias`（1.5.0）：写了 false 而 `norm.kind` 是 layernorm：E_UNSUPPORTED（位置 `norm.bias`）。然后，`norm.bias` 等于这一种的
    默认值（layernorm true，rmsnorm false）时从规范形式里删掉。
16. 上限（全部用整数算）：总参数 ≤ 2^28 个；KV 缓存（§6.3 的缓存大小：有候选时 32 + 8·n_cand（pooled 时）+ L·2·C·H·dh·4 字节，没有候选时 0）≤ 2^30 字节；`weights.base64` 内嵌时二进制 ≤ 2^28 字节（256 MiB）【F11b】。超过报 E_VALUE。

**第 4 层：权重**（§4.3 的顺序：E_SHAPE、E_FORMAT、E_CHECKSUM、E_FORMAT、E_NONFINITE、E_UNSUPPORTED）。

三边一致的要求：对同一个文件，三种读法的“接受还是拒绝”和错误码都一样（§8 T1）。错误位置（path，如 `tokens.ctx[3].parts[0].cols[1]`）尽量一样，不强求。默认值的补法也写在 `spec/schema.json` 里：常数默认值直接写；`attention.headDim`（= d / H）和 `ffn.hidden`（relu 2d，门控 ⌊(4d + 1) / 3⌋，即 4d/3 四舍五入，没有正好 .5 的情形）在第 3 层补。`norm.bias` 没有常数默认值：它的默认值看 `norm.kind`（schema 的 `defaultByKind`），第 2 层不补，第 3 层第 15 步把等于默认值的删掉，所以规范形式里只有 rmsnorm 的 `"bias": true`。

### 2.6 规范的张量表（由配置推出）

形状一律是“行 = 输出、行优先”，同 PyTorch 的 nn.Linear 和 ai.js。顺序就是下表的顺序：

| 张量 | 形状 | 什么时候有 |
|---|---|---|
| `proj.<p>.weight`、`proj.<p>.bias` | [d, in]、[d] | 每个投影，按 projections 数组的顺序；bias 看投影自己的 `bias` |
| `type_emb.ctx` | [C, d] | typeEmbedding |
| `type_emb.cand` | [1, d] | typeEmbedding，且有候选 token |
| `blocks.<l>.ln1.weight`、`blocks.<l>.ln1.bias` | [d] | 每层（l = 0..L−1，下同）；bias 只在归一化有 bias 时有（layernorm 总有；rmsnorm 看 `norm.bias`） |
| `blocks.<l>.attn.qkv.weight`、`blocks.<l>.attn.qkv.bias` | [3·H·dh, d]、[3·H·dh] | bias 看 attention.bias |
| `blocks.<l>.attn.proj.weight`、`blocks.<l>.attn.proj.bias` | [d, H·dh]、[d] | 同上 |
| `blocks.<l>.ln2.weight`、`blocks.<l>.ln2.bias` | [d] | 同 ln1 |
| `blocks.<l>.ffn.ff1.weight`、`blocks.<l>.ffn.ff1.bias` | [g·h, d]、[g·h] | relu 时 g = 1，门控时 g = 2（前 h 行是 a、后 h 行是 c）；bias 看 ffn.bias |
| `blocks.<l>.ffn.ff2.weight`、`blocks.<l>.ffn.ff2.bias` | [d, h]、[d] | |
| `lnf.weight`、`lnf.bias` | [d] | 同 ln1 |
| `head.cand.weight` | [n, d] | 有候选头：乘 lnf(候选 token) |
| `head.cand.pool_weight` | [n, d] | pooled：乘池化 m |
| `head.cand.bias` | [n] | 有候选头 |
| `head.ctx.weight`、`head.ctx.bias` | [n, d]、[n] | 有上下文头 |
| MLP：`mlp.<l>.weight`、`mlp.<l>.bias` | [out, in]、[out] | l = 0..len(hidden)；bias 看 `bias` |

rmsnorm 带 bias 的模型和 LayerNorm 模型的张量表完全一样（名字、形状、顺序）；不带 bias 的，就是把这 2L + 1 个 bias 去掉，别的
顺序不变。名字 `ln1`、`ln2`、`lnf` 两种归一化共用。

PyTorch 模块的 state_dict 键不必等于这些名字，导出器负责对应（§6.1）。

### 2.7 版本

- `version` 是格式的大版本。v1 的读法只认 1。
- 小改动（加可选的键或值）不升版本。新加的键只在取非默认值时写出（§2.1），所以不用新特性的新文件旧读法照样能读；用了新特性的，旧读法报错（E_SCHEMA 或 E_UNSUPPORTED），不会悄悄算错。【F6】
- 改变已有字段的含义或运算顺序，才升 `version`（格式的 v2）。注意：§7 说的“库的 v2”（因果掩码、增量缓存）只是加键和值，格式 version 仍是 1。
- **激活函数的定义属于格式。**【F7】`rswiglu`（和 MLP 的 `rsilu`）指 rsilu 库 `coeffs.json`（sha256 `fa9509ef…`）里的这些常数，加上它的规范运算顺序：
  - n0..n2 的 hex：`3ff0000000000000`、`bfc47f1ede3bd217`、`3f796ea31d8d831e`；
  - d0..d5 的 hex：`4000000000000000`、`3fe61507b57965ae`、`3fd3fe9027e534a2`、`3fc27461670e749e`、`bf83aed4ec8ee0f6`、`3f82003460bda4e7`（共 9 个；n0 = 1、d0 = 2 是常数，非平凡的 7 个）；
  - guard_tmax = 1e6（`coeffs.json` 里叫 guard_tmax）：t = |x|，t > 1e6 时 t = 1e6；
  - double 顺序（rsilu_d、JS rsilu）：N = n2; N = N·t + n1; N = N·t + 1; D = d5; D = D·t + d4; …; D = D·t + 2（每步先乘、舍入、再加）；R = (−t·N) ⊘ D；y = (x < 0 ? 0 : x) ⊕ R。**MLP 的 `rsilu` 激活用的就是这个 double 版（1.1.0 没有改它）。**
  - **`rswiglu` 的门（1.1.0 起）是 float32 版**：系数是上面 9 个 double 各舍入成 float32，hex 是 n0..n2：`3f800000`、`be23f8f7`、`3bcb7519`；d0..d5：`40000000`、`3f30a83e`、`3e9ff481`、`3e13a30b`、`bc1d76a7`、`3c1001a3`（和 `coeffs.json` 的 `n_f32_hex`、`d_f32_hex` 一样）；guard 是 float32 的 1e6（正好可表示）。运算顺序和 double 版一样，只是每一步都舍入成 float32（⊕f、⊗f、⊘f 记 float32 的加、乘、除）：t = |x|，t > 1e6 时 t = 1e6；N = n2; N = (N ⊗f t) ⊕f n1; N = (N ⊗f t) ⊕f 1; D = d5; D = (D ⊗f t) ⊕f d4; …; D = (D ⊗f t) ⊕f 2；R = ((−t) ⊗f N) ⊘f D；y = (x < 0 ? 0 : x) ⊕f R。这就是 C 的 `rsilu_f` / `rsilu_f4` 和 JS 的 `RSiLU.rsiluF32`（rsilu 库测过两边逐位相同）。门本身见 §5.2 (4)：hid = rsiluF(f32(a)) ⊗f f32(c)。

  载入用到 rsilu 的模型时核对系数，不等报 E_UNSUPPORTED：C 核对编进来的 double 宏、float32 宏（`RSILU_N1F` 等，加上 rsilu_f 里的 1.0f、2.0f）和 TMAX、TMAXF；JS 核对 `RSiLU.COEFFS`（n、d 逐位，TMAX）、它们舍入成 float32 以后的 hex，并且拿 `RSiLU.rsiluF32` 和 tfm.js 自己按上面 9 个 float32 hex 算的 float32 RSiLU 逐位比（`rsiluF32` 的 float32 系数不导出，所以拿结果比）。比的输入（`rsProbe()`）：22 个特殊值，加 4,096 个 float32（固定的 xorshift32 序列，量级 2^e，e 在 [−3, 3] 均匀 2,048 个、[−12, 20] 1,536 个、[−30, 25] 512 个；某个系数的最后一位只在少数输入上起作用，大多落在 |x| 约 0.1–8）；每个进程只比一次，约 0.3 ms。T10 c 核对：`rsiluF32` 的每一种单处错误（9 个系数各 ±1 ulp 或留成 double、18 处 fround 各少一处、没有 guard、用 max 代替选择、double 的 RSiLU 舍入一次），只要在 100 万个参照输入上改了任何一个结果，这组输入就至少有一个结果不同（实测：max 代替选择只在 −0 上不同，1 个；其余每种至少 5 个），载入就报错。查不出的只有在 float32 输入上本来就等价的改法（如去掉输入的 fround：门只传 float32）。这是抽查，不是证明：在所有 float32 输入上逐位相同只由 T0 的 20 万个随机位模式和 T10 a 的 100 万对在测试时核对；Python 核对 `coeffs.json` 的 double 和 float32 hex、rsilu 模块的系数和它们的 float32 舍入。以后 rsilu 要是换系数，就起新名字（如 `rswiglu2`），不改 `rswiglu` 的含义。
- **1.1.0 改了 `rswiglu` 的含义，格式 version 却没升**：照上一条的规矩本该起新名字。没有这样做，是因为这时除了测试，没有任何用这个格式的文件（作者 2026-11-04 定的）。为了不让旧文件悄悄算出另一个结果：
  - 库从 1.1.0 起，Python 的 `io.write_model`（导出器、转换器、fit.py 都经过它）在 `meta` 里写 `"producer": "nnx-tfm <库版本>"`（`meta` 不写或是对象时；别的类型的 `meta` 不动）。JS 的 `buildModel`（测试和工具用）不写。
  - 三边的读法（Python `read_model`、JS `load`、C `nnx_pack`）在 §4.3 第 7 步拒绝这样的 rswiglu 模型，报 E_UNSUPPORTED，消息说“rswiglu 在 1.1.0 改成了 float32 门，请用 ≥ 1.1.0 重新导出”：(a) `meta.producer` 是字符串 `"nnx-tfm X.Y.Z…"`（三段各 1–9 位数字，Z 后面不能紧跟数字）且 X.Y.Z < 1.1.0（错误位置 `meta.producer`）；(b) `meta` 里没有 `producer`、却有对象 `fit`（fit.py 在 1.1.0 以前的导出就是这样，位置 `meta.fit`）。别的情形（没有 meta、别的 producer、写法不合的 producer）不查。relu、swiglu 和 MLP（含 rsilu）不受影响。
  - **它挡不住的**（两个方向）：
    - 新读法读旧文件：1.0.0 写的文件本来没有 `meta.producer`（1.0.0 没写），所以只有 (b) 能认出 fit.py 的旧导出；1.0.0 的 `export()`、JS `buildModel` 写的、手写的 rswiglu 文件认不出来，会按新的门算。1.0.0 存在的那一天里（2026-11-03—04）只有测试和审查用过这个格式：2026-11-04 在 Wizard 项目里放网络、代码和备份的几个目录（本库自己除外）里搜了全部 ≤ 64 MiB 的 .json（约 4 万个），一个 nnx-tfm 文件都没有。producer 的写法不合规则（如 `"NNX-TFM 1.0.0"`、`"nnx-tfm 1.0"`、`"nnx-tfm v1.0.0"`、前面有空格）的也不查。
    - 旧读法读新文件：格式 version 没升，1.0.0 的读法（1.0.0 的检出、扩展或 bundle）不认识 `meta.producer`，读 1.1.0 写的 rswiglu 文件时不报错，悄悄按 double 门算。所以 1.1.0 写的 rswiglu 文件只能用 ≥ 1.1.0 的库读。2026-11-04 搜过：项目里 tfm 以外没有 1.0.0 的 tfm.js、bundle 或 nnx_tfm*.node 的副本。
  - 重新导出：`c, t, _ = nt.read_model(p, allow_old_rswiglu=True)`，再 `nt.write_model(c, t, 新路径)`（写的时候换成当前的 producer）。旧文件的权重照样能用：训练（float32，rsilu 库的 metal / eager 后端）算的本来就是 float32 门。
- **`qswiglu` 的门（1.2.0）**：rsilu 库 `qsilu.json` 的 QSiLU，常数 a 的 double hex `3ffb4dd0800ddac2`（= 1.7064976694215805），float32 舍入 `3fda6e84`（= 1.7064976692199707，门用的就是它），guard 1e6；N = 1，D = 2 + 0·t + a t²。float32 的规范顺序（⊕f、⊗f、⊘f 同上）：x′ = f32(x)；t = |x′|，t > 1e6 时 t = 1e6；D = a′ ⊗f t；D = D ⊗f t；D = D ⊕f 2；R = (−t) ⊘f D；y = (x′ < 0 ? 0 : x′) ⊕f R（先算 a′·t，乘和加分开，不许融合；不用 fmax，保留 −0）。这就是 C 的 `qsilu_f` / `qsilu_f4` 和 JS 的 `QSiLU.qsiluF32`（rsilu 库测过逐位相同）；门是 hid = qsiluF(f32(a)) ⊗f f32(c)（§5.2 (4)）。RT02 的训练代码（Wizard 的 runs/v5-tfm-full/ratglu02/lib/rq_gate.py，`S_EAGER['0/2']`）写的是 D = t·a + 0.0、D = D·t + 2，同样的位（t·a ≥ +0，加 0.0 精确），T11 a 在 100 万对上核对了它和这里的门逐位相同。
  载入 qswiglu 模型时核对常数，不等报 E_UNSUPPORTED：C 核对编进来的 `QSILU_A`（double 位）、`QSILU_AF`（float32 位，且 = (float)QSILU_A）、`QSILU_TMAX`、`QSILU_TMAXF`（qsilu_f 里的 2.0f 由内核探针核对）；`nnx_selftest` 也查这些。JS 核对 `QSiLU.COEFFS`（a、aF32 的位，n = [1]，d = [2, 0, a]，TMAX），并且拿 `QSiLU.qsiluF32` 和 tfm.js 自己按 float32 hex `3fda6e84` 算的 float32 QSiLU 逐位比，输入 `qProbe()`：22 个特殊值（取 float32）、10 个只有“a′ 留成 double”才会改结果的输入（在 400 万个随机 float32 里搜出来的，约 2,800 个里有 1 个，全是负数）、4,096 个 float32（同 rsProbe 的 xorshift32 方案，另一个种子），每个进程只比一次，远小于 1 ms。T11 c 核对：`qsiluF32` 的每一种单处错误（a′ ±1 ulp、a′ 留成 double、常数 2 ±1 ulp、6 处 fround 各少一处、没有 guard、max 代替选择、double 的 QSiLU 舍入一次；共 14 种），只要在 100 万个参照输入上改了任何一个结果，载入就报错（实测查不出的只有“去掉输入的 fround”，门只传 float32，本来就等价）。Python 核对 `qsilu.json` 的 a、a 的 hex、float32 hex、n、d 和 qsilu 模块的 `A`、`A_F32`、`TMAX`（`io.check_qsilu_consts`）。以后 QSiLU 要是换常数，就起新名字，不改 `qswiglu` 的含义。
- **MLP 的 `qsilu`（1.4.0）**：同一个 QSiLU（上一条的常数 a = `3ffb4dd0800ddac2`、guard 1e6），但**按 double 算**（和 MLP 的 rsilu 一样，不是门的 float32 版）。规范顺序：t = |s|，t > 1e6 时 t = 1e6；D = a ⊗ t；D = D ⊗ t；D = D ⊕ 2；R = (−t) ⊘ D；y = (s < 0 ? 0 : s) ⊕ R（double 的运算，每步舍入一次；先算 a·t，乘和加分开，不许融合；不用 fmax，QSiLU(−0) = −0；NaN 进 NaN 出，+Inf → +Inf，−Inf → R(1e6)）；存储 z = f32(y)。这就是 C 的 `qsilu_d` / NEON 的 `qsilu_d2`（qsilu.h；逐 lane 相同）、JS 的 `QSiLU.qsilu`、qsilu.py 的 `qsilu_ref` 和 float64 上的 eager / naive 后端（rsilu 库测过逐位相同，T14 a 在 105 万个 double 上再核对）。
  载入 qsilu MLP 时核对常数，不等报 E_UNSUPPORTED：C 同 qswiglu（`qsilu_consts_ok`：`QSILU_A` 的 double 位、`QSILU_AF`、两个 TMAX；`qsilu_d` 里的 2.0 由内核探针的 QSILUD 组核对）；JS 先核对 `QSiLU.COEFFS`（同 qswiglu），再拿 `QSiLU.qsilu` 和 tfm.js 自己按 double hex 算的 QSiLU（`_qsiluDOwn`）在 `qProbeD()` 上逐位比：`qProbe()` 的 4,128 个值、18 个 double 特殊值（次正规数、1e6 两边各差 1 ulp、1e300 等）和 4,096 个 53 位有效数字的 double（xorshift32，量级 2^e，e 在 [−3, 3]、[−12, 20]、[−30, 25]），每个进程只比一次。T14 d 核对：`qsilu` 的每一种单处错误（a ±1 ulp、a 舍入成 float32、常数 2 ±1 ulp、D·t + 2 融合、a·(t·t) 的乘法顺序、乘倒数、没有 guard、guard 换成 1e7、max 代替选择、换成 float32 的 QSiLU、换成 RSiLU；共 13 种），只要在 100 万个参照输入上改了任何一个结果，载入就报错（实测查不出的只有两种本来就等价的写法：规范顺序本身、−(t ⊘ D)）。Python 同 qswiglu（`io.check_qsilu_consts`，`read_model` 和 `qsilu_module()` 都查）。
  **1.3.0 的读法读 act qsilu 的文件**：`"qsilu"` 不在 1.3.0 的可选值里，三边都报 E_VALUE（位置 `act`）。1.3.0 的 T1 用例 q10 正是“MLP 的 act 是 qsilu：E_VALUE”，1.4.0 把它改成合法。反方向：1.4.0 写的 relu、rsilu MLP，1.3.0 的读法照常读，结果逐位相同（T14 c）。
- **MLP 的 `tanh`（1.6.0）**：rtanh 库（`common/rtanh/`）的有理函数 RTanh，**按 double 算**，存储 z = f32(y)（同 MLP 的 rsilu、qsilu）。
  常数的权威记录是 `common/rtanh/rtanh.json`（sha256 `052044aec4e80bbe17eeb30d9f8b701486b6234edf267b4322ab5c144e1cd859`）：
  阈值 c = 19.0625（hex `4033100000000000`）和 21 个 double 系数 p0..p9、q0..q10（p0 = q0 = 1，全部是正数；位串是 `rtanh.json` 的
  `p_hex`、`q_hex`）。规范顺序（每一步是一次 IEEE double 运算，⊕ ⊗ ⊘ 同 §5.1）：a = |x|，a > c 时结果是 ±1（x 的符号；NaN > c 为假，
  NaN 接着算，结果还是 NaN）；s = x ⊗ x；P = p9 ⊗ s，P = P ⊕ p8，P = P ⊗ s，P = P ⊕ p7，…，P = P ⊗ s，P = P ⊕ p0（Horner：先乘、舍入、
  再加，不许融合）；Q 一样，从 q10 到 q0；y = x ⊗ P；y = y ⊘ Q（一次除法，不是乘 1 ⊘ Q）；y = (y > 1 ? 1 : y)；y = (y < −1 ? −1 : y)
  （比较加选择，NaN 留着）。所以 RTanh(±0) = ±0，±Inf 得 ±1；|x| ≤ 2⁻³⁰（次正规数也是）时结果就是 x（库的证明第 2 条；次正规数照
  IEEE 算，不许冲成 0，§5.4）。这就是 C 的 `rtanh_d` / NEON 的 `rtanh_d2`（rtanh.h；逐 lane 相同）、JS 的 `RTanh.rtanh`、rtanh.py 的
  `rtanh_ref` 和 float64 张量上的 `rtanh_torch`（eager）：库的测试核对它们逐位相同，T21 a 在 13,421,308 个 double 上再核对 C、JS、PyTorch。
  **精度**（`common/rtanh/README.md` 和 `proof/`；都是对冻结的这组常数）。证明的（脚本在 `common/rtanh/proof/`；模型：binary64、就近
  舍入到偶数、没有融合运算、不冲零、规范顺序；另依赖 MPFR 在定向舍入下正确舍入和 coth 的部分分式）：对每个不是 NaN 的 double x，
  |RTanh(x) − tanh x| ≤ B·|tanh x|，B = 2.917e-15 = 26.27 u（u = 2⁻⁵³；`p4_total.py`）；其中系数取这些 double 的精确有理函数在
  0 < |x| ≤ c 上的相对逼近误差 ≤ 8.369e-17（`p1_approx.py`；拟合给出的 3.44e-18 是系数舍入成 double 之前的误差，不是这个函数的）；
  |x| ≤ 17.0808 时夹住不起作用（`p4_total.py`）；**对全部 2³² 个 float32 位模式 x，f32(RTanh(x)) 就是正确舍入的 float32 tanh(x)**
  （穷举，`p5_f32.py`）。这一条只对 float32 输入成立：atanh(1 − 2⁻²⁵) ≈ 9.0109 附近的 double 输入，z 可能和正确舍入的 float32 tanh
  不同（库的 README 有这一段的实测）。实测（不是证明）：在 [2⁻²⁹, 32) 的全部 285,212,672 个 float32（当 double 输入）上对 MPFR，
  最大 8.839 ulp（相对 9.813e-16，在 x = 15.68677），平均 0.588 ulp，47.5 % 的结果不是正确舍入的 double。性质：逐位的奇函数，
  |RTanh(x)| ≤ 1。**在 double 上不单调**：|x| ≤ 2⁻³⁰ 和 |x| > c 上单调（证明），别处相邻两个 double 之间可能下降；证明任何一次下降
  都 < 52.55 ulp（`p6_mono.py`）；第一次下降在 |x| = 2.6178217030016602e-08（按库的论证枚举）；实测在 65 个窗口（各 2²⁴ 个连续的 double）里
  最多降 13 ulp（x = 17.0000000140），在全部 float32 输入上最多 12 ulp（x = 15.68677）；存成 float32 以后，z 在 float32 输入上单调（由 float32
  那一条推出）。**不承诺的**：它不是 libm 的 `tanh`、`Math.tanh` 或 `torch.tanh`，和它们只是接近；double 的结果不是正确舍入的；
  PyTorch 里的逐位相同只在 eager 下：`torch.compile` 时 inductor 可能把乘加融合成 fma（§5.6）。
  载入 tanh MLP 时核对常数，不等报 E_UNSUPPORTED：C 的 `nnx__rtanh_consts_ok` 拿编进来的 `RTANH_C`、`RTANH_P0`…`RTANH_P9`、
  `RTANH_Q0`…`RTANH_Q10` 和 `rtanh.json` 的位串逐位比（`nnx_selftest` 也查）；JS 先逐位核对 `RTanh.COEFFS`（c、p 的 10 个、q 的 11 个），
  再拿 `RTanh.rtanh` 和 tfm.js 自己按这些位串算的 RTanh（`_rtanhOwn`）在 `tProbe()` 上逐位比：34 个特殊值（±0、NaN、±Inf、次正规数、
  2⁻³⁰、c 和它的邻居、很大的数等）、26 个在某个系数差 1 ulp 时会改结果的输入（p7、p8、p9、q8、q9、q10 各 ±1 ulp 和 q1 + 1 ulp，
  13 种各 2 个；高次系数的这种输入很少，是在随机 double 里搜出来的）、4,096 个 53 位有效数字的 double（xorshift32，正负号随机；
  量级 2^e，e 在 [−3, 4] 2,048 个、在 [−30, 5] 1,024 个，另有绝对值在 [12, 17.8) 里均匀的 1,024 个），再加 ±(c − 10 ulp)、±(c + 17 ulp) 4 个（c 下面和上面离 c 最近的、商不是 ±1 的 double：阈值在代码里挪到 [c − 10 ulp, c + 16 ulp] 以外就会改其中一个的结果，挪在这个范围里对每个 double 结果都不变）。载入 tanh MLP 时比；另外 `load()` 在自检通过以前（不给 `_noSelfTest` 时）都跑 `selfTest()`，它的金标准模型 golden-mlp-tanh 也会触发这一比较，所以任何模型的第一次 `load()` 都会比；通过一次以后不再比；Python 的 `io.check_rtanh_consts` 拿
  io.py 里的位串核对 `rtanh.json`（位串、值和 hexfloat 写法）或给的常数，`read_model`、`write_model`（不管 verify）读写 tanh MLP 时都查，
  `rtanh_module()` 查库模块的常数，另跑库自己的 `check_consts()`，并要求 `rtanh_torch` 在 15 个探针值上逐位等于 `rtanh_ref`。少量探针值
  不一定查得出一个系数差 1 ulp（`common/rtanh/README.md`：q10 + 1 ulp 在 [2⁻²⁹, 32) 的全部 float32 上只改变 11 个输出），所以三边都按位
  比常数。反面对照见 §8 T21 d。
  **1.5.1 的读法读 act tanh 的文件**：`"tanh"` 不在 1.5.1 的可选值里，三边（1.5.1 的 JS、Python、C）都报 E_VALUE（位置 `act`）。
  反方向：1.6.0 写的 relu、rsilu、qsilu MLP，1.5.1 的读法照常读，结果逐位相同（T21 c）。以后要换函数就起新名字，不改 `"tanh"` 的含义。
- **RMSNorm（1.5.0）**：`norm.kind` 加可选值 `"rmsnorm"`（以前是保留值），`norm` 加键 `bias`（默认看 kind，只在非默认时写出）。
  格式 version 不变（仍是 1）：LayerNorm 文件的规范配置、身份文本和 modelId 都和 1.4.0 一样（Python 写的文件只有 `meta.producer`
  换成写它的库版本）；金标准的前 7 个用例和 1.4.0 的逐字节相同（解析后重新序列化来比）。1.4.0 的读法读 1.5.0 写的 rmsnorm 文件，
  三边（Metal block 开发时 1.4.0 的 Python、发布的 1.4.0 的 JS 和 C）都干净地失败，不会算出输出：不带 bias 的文件在 `norm.kind` 报
  E_UNSUPPORTED（"rmsnorm" 在 1.4.0 里是保留值）；带 bias 的文件在 `norm.bias` 报 E_SCHEMA（1.4.0 的 norm 里没有这个键，§2.5
  第 5 步先查不认识的键）（实测，开发记录，不在本仓库；2026-11-23：10 个 rmsnorm 文件（4 种结构 × bias 关 / 开，另有 2 个 base64 内嵌的），
  三边各自报上面的错误码和位置；版本升到 1.5.0 以后用同一个脚本重跑了一次：文件由 1.5.0 的 Python 写，1.5.0 的 Python 和 JS 读回都对，1.4.0 三边的结果一样，同一天）。反方向：1.4.0 写的 LayerNorm 文件，1.5.0 照常读，modelId 和输出逐位相同。
- **1.2.0 改默认值，格式 version 没升**。为什么可以：
  - 规范形式（§2.1）把 1.0 的全部字段都写出来，包括 `ffn.kind`。所以库写的文件（Python `io.write_model`：导出器、转换器、fit.py 都经过它；JS `buildModel`）**总是明写 `ffn.kind`**，它们的含义不受默认值影响（T11 d：没写 `ffn.kind` 或没写 `ffn` 的配置，write_model 和 buildModel 写出来的是 `"kind": "qswiglu"`）。只有手写、或者被人删掉了 `ffn.kind` 的文件才用默认值。
  - 2026-11-04 在 Wizard 项目里搜过（和 1.1.0 同样的搜法：放网络、代码和备份的几个目录里、本库以外的全部 ≤ 64 MiB 的 .json，约 4 万个）：tfm 的测试以外只有 3 个 nnx-tfm 文件，都在 runs/gate-bench/f32/work/models/（另一个实验的计时模型：relu、swiglu、rswiglu），三个都明写了 `ffn.kind`，不受影响（记录：`tests/out/find_nnx_files-1.2.0.json`，含搜索的统计和三个文件的 `ffn` 对象）。
  - **1.1.0 的读法读 qswiglu 文件**：`"qswiglu"` 不在 1.1.0 的可选值里，三边都报 E_VALUE（位置 `ffn.kind`），不会悄悄算错（T11 b 用 1.1.0 的 tfm.js、Python 和 C 测试驱动实测，结果记在 `tests/t11_before.json`）。
  - **1.2.0 读没写 `ffn.kind` 的文件**：按 qswiglu 算（三边加 Node 扩展，modelId 和输出都和明写 `"qswiglu"` 的同一个文件逐位相同，T11 d）。同一个文件 1.1.0（和 1.0.0）按 rswiglu 算，**不报错，结果不同**（T11 b：同一组输入 9,560 个值里 7,640 个不同）。这是改默认值唯一挡不住的情形：一个手写的、没写 `ffn.kind`、原本按 rswiglu 训练的文件，1.2.0 会悄悄按 qswiglu 算。按上一条，项目里没有这样的文件；以后手写配置请明写 `ffn.kind`。`meta.producer` 帮不上忙：写 producer 的 write_model 本来就明写 `ffn.kind`。
  - 反过来，1.1.0 的读法读 1.2.0 写的 relu、swiglu、rswiglu、MLP 文件照常（只是 producer 换成 1.2.0），算出来的和 1.2.0 逐位相同（T11 b：687 个模型，qswiglu 以外的 553 个段文件的 sha256 和 1.1.0 的一样，trace 也一样）。
- exp 不需要版本：正确舍入的 exp，结果是唯一的。
- 库自己的版本（JS `VERSION`、C `NNX_VERSION_STRING` / `nnx_version()`、Python `nnx_tfm.__version__`，现在是 1.7.0）另记；Python 写文件时写进 `meta.producer`（1.1.0 起，见上）。

---

## 3. Wizard 的网络怎么表达

### 3.1 对照表

| Wizard 里的东西（src/ai.js 和网络文件） | 通用配置里怎么写 | 说明 |
|---|---|---|
| 分段 `segments` 的一段 [a, b)：一个线性层 → token | 一个 token，一个部分：`{proj, cols: [[a, b]]}` | |
| 几个区间拼成的一段，即输入列的重排（773 维带历史的网络：table、opp1..5；ai.js 的 `seg.r`） | 同一个部分的 cols 写几个区间，W 的列按拼接顺序 | 和 ai.js 的 `col++` 一样（一个部分最多 4096 个区间）【F11a】 |
| 输入维数 `dims[0]` | `inputs.ctx` = 上下文 token 读到的最大列号 + 1（kv 出牌网络 396、带历史的 773、叫牌 129；平均池化网络就是 dims[0]）；`inputs.cand` = 候选段的宽度（带 fz 时再加 fz.n） | 输入可以比这长，多的不读（同 ai.js） |
| 类型向量 `weights.type`（T × d） | `typeEmbedding: true`；张量 `type_emb.ctx`（C × d）和 `type_emb.cand`（1 × d） | 加的位置和舍入同 ai.js |
| 共用组 tie（hand、played、trick、opp、seat；导出时各写一份一样的） | 几个 token 引用同一个投影 | 转换器按 (W, b) 逐位相同去重（§11 Q5） |
| `kv: true`、`pool: "cand"`（候选因果） | 最后一段变成 `tokens.cand`，其余是 `tokens.ctx`；`outputs.cand`（不带 readout ctxmean 时 `pooled: false`） | 注意力规则就是 ctx-full |
| 候选段：出牌 [396, 462)，叫牌 [129, 153) | 候选 token 的 cols 在候选流里重新编号：[[0, 66]] 或 [[0, 24]]；`inputs.cand` 是 66、74（带 fz）或 24 | 适配层把 x 的那一段拷进候选流 |
| `fz`：候选 token 再加 fzW·F，无偏置，先舍入再加 | 候选 token 的第 1 部分：`{proj: "fz", cols: [[66, 74]]}`，投影 `bias: false` | F 由应用（FEAT.derive）算好放进候选流；ids、deriveIndex、deriveVersion、deriveSha1 记进 `app.wizard` |
| `readout: "ctxmean"`：outW 是 n × 2d，前 d 列乘候选、后 d 列乘上下文 lnf 的平均 | `outputs.cand.pooled: true`；前 d 列 → `head.cand.weight`，后 d 列 → `head.cand.pool_weight` | 运算顺序：先上下文那半（存成 double 的 u），再候选那半，同 ai.js |
| `pool: "mean"`（不是 kv 的普通 transformer：全部 T 个 token 互看、取平均） | 没有 `tokens.cand`，全部段都是上下文 token，`outputs.ctx` | 每个候选整算一次，同 ai.js 的 netForward |
| 输出个数 21、26、126、446、191（gapNs、gapSeats、playGap） | 只是 `outputs.*.n`；含义写进 `app.wizard` | 运行时不解释输出 |
| 条件分布头：J3 的 `playCond3`（126 + 441 = 567 行；ai.js 的 loadJ3 先按 126 行读、再把输出层换成 567 行） | `outputs.cand.n = 567`，一个输出层；`playCond3` 记进 `app.wizard` | 每一行各算各的，前 126 行和只读 126 行时逐位相同 |
| 输出行的截取或重排（紧凑 K2：从 446 行截出前 21 + S·85 行） | 转换时直接是头的权重行；运行时没有这个概念 | |
| 头数不是 8（d64 h4 / h2 是 dh 16 / 32）、d 16 / 32 / 48 | `attention.heads`、`attention.headDim` | |
| `eps` | `norm.eps` | |
| `act: "relu"`、`norm: "pre"` | `ffn.kind: "relu"`，pre-LN 是唯一的结构 | |
| 有理门 A/B 的导出（`type: "tfm-exp-ratglu"`、`act: "ratglu"`、`rat` 对象：形式、系数、guard、运算顺序） | `ffn.kind`：形式 0/2 → `"qswiglu"`，2/5 → `"rswiglu"`；`rat` 的形式和 hex 记进 `app.wizard.rat` | 训练门和 tfm 的 float32 门逐位相同（T4g a）（CPU 上 float32 的训练门；MPS 上 float32 次正规数除外，同 §2.7）；ff1 的前 h 行是门的 a、后 h 行是 b，和 SwiGLU 同排法；形式 1/3 没有对应 |
| MLP（`dims` + base64 的 `data`，f32 或 f16） | `kind: "mlp"`；f16 由转换器精确展开成 f32 | |
| condForward（条件分布 MLP 只算用得到的格子） | MLP 的 `rows`（只算列出的输出行） | 格子列表由应用算 |
| `inputLayout`、`segmentNames` | token 的 name；`inputLayout` 记进 `app.wizard` | |

### 3.2 转换器（`train/python/nnx_tfm/wizard.py`）收什么、报什么【F12】

用法（在 `train/python` 里，或把它放进 `PYTHONPATH`）：`python3 -m nnx_tfm.wizard 源文件… --out 目录`（一次可以转很多个；每个源文件写 `目录/名字.json` + `.bin`，名字默认取源文件路径，已有的输出不覆盖，除非 `--force`）。
.js 网络文件（一个返回网络对象的函数，或 module.exports 一个对象）由 `train/tools/dump-wizard-net.js` 用 node 读出来：require 会以当前用户的权限运行文件，所以只在明写 `--trust-js`（`trust_js=True`；这个 node 工具自己也要 `--trust-js`）时读，只给自己的文件；.json 直接当数据读；别的文件名（`.JSON`、没有扩展名、`.mjs`、`.node` 等）和实际文件不是 .js 的 .js 名字（符号链接）都拒绝、不运行，报告里记 `refused: true`，原因里写怎么明写（2026-12-03 审查，T4h）。转换器本身不写源文件。

收：

- `type: "tfm"`：ai.js 的 tfmLoad 能读的全部，包括 kv 和平均池化、readout ctxmean、fz、拼起来的段、playGap、gapNs、gapSeats、J3 的 playCond3（567 行的输出层整个收下）。
- `type: "tfm-exp-swiglu"`（SwiGLU A/B 的 SG-bid、SG-play）：bid3 那种（`kv: true`、`pool: "cand"`）和 optC 那种（mask 是全部层、registers 0、pause 0、cand one、readout cand 或 ctxmean、fz 0 或 1）。转成 `ffn.kind: "swiglu"`。
- `type: "tfm-exp-ratglu"`（有理门 A/B，2026-11-05 加）：`act: "ratglu"`，optC 那种（同上；bid3 那种的有理门导出不存在，不收），另有 `rat` 对象。
  转成 `rat` 的形式对应的 FFN：**0/2（RT02，以及 gate-seeds 的 RQ-s1 / RQ-s2）→ `qswiglu`**，**2/5（RT25）→ `rswiglu`**。门 s(a)·b、ff1 的排法和 SwiGLU 一样，权重照 swiglu 的路线转。
  收的条件（`wizard.rat_ffn_kind`，有一条不对就报 Unsupported）：`rat` 的键正好是 form、n、d、nHex、dHex、tmax、opOrder、source；n、d 的每个 double 和 nHex、dHex 都和这个 FFN 的定义逐位相同
  （0/2：n = [1]、d = [2, 0, a]，a 的 hex `3ffb4dd0800ddac2`，§2.7；2/5：io.py 的 9 个 RSiLU 系数）；tmax = 1e6；opOrder 一字不差是训练代码写的那份（`rq_gate.OP_ORDER_02` / `rt_gate.OP_ORDER`，
  逐位相同是对这个顺序核对的）。为什么能这样转：两个训练门（`runs/v5-tfm-full/ratglu02/lib/rq_gate.py` 和 `runs/v5-tfm-full/ratglu/lib/rt_gate.py` 的 `GATE_EAGER`，float32，训练时的算术）和 tfm 的 float32 门
  （qswiglu：hid = qsiluF(f32(a)) ⊗f f32(c)；rswiglu 同形）在约 100 万对输入（含随机位模式、±0、guard 两边、次正规数、±Inf、NaN）上逐位相同（T4g a）（CPU 上 float32 的训练门；MPS 上 float32 次正规数除外，同 §2.7）。
  **1/3（RT13）没有对应的 FFN**：报 Unsupported，写明 “tfm has no FFN kind with this gate”。别的形式、系数差 1 ulp、a 写成 float32 舍入、n 多一项、d 多一项、−0、hex 和十进制不一致、
  tmax 不对、运算顺序不同、`rat` 多键或少键、form 不是字符串、act 不是 ratglu、没有 `rat`：都报 Unsupported（T4g b 的 26 种，含超出 double 范围的整数）。
- MLP：dims 加 base64 的 data，f32 或 f16。f16 精确展开成 f32：和 ai.js 的 halfToFloat 一样，半精度数都能精确放进 float32。网络文件里的 gapNs、gapSeats 记进 `app.wizard`。

另有 checkpoint 路径（用处：训练中途、还没导出的 checkpoint）：`--checkpoint x.pt 同架构的导出`，用 `torch.load(…, weights_only=True)` 读 runs/v5-tfm-full 这一族模型的 state_dict（typ、seg.*、blocks.*、lnf、out、fz），结构取自同架构的导出。T4c 核对：checkpoint 转出来的和它的导出转出来的 bin、modelId 逐位相同。
checkpoint 里没有门：FFN 的种类完全由结构导出决定。所以（2026-11-05）checkpoint 所在目录记着训练的 act 时，它必须是结构导出的门（`tfm` → relu、`tfm-exp-swiglu` → swiglu、`tfm-exp-ratglu` 的 0/2、2/5、1/3 → ratglu02、ratglu25、ratglu13），
不一致就报 Unsupported（例如 RT02 的 checkpoint 配 SG-play 的导出）。runs/v5-tfm-full 的训练脚本记两处，有哪处就核对哪处：`results.json` 的 `config.act`（一次训练结束时写）和 `log.txt` 第一行的 `TFM_ACT=…`
（训练一开始就写，所以训练中途的 checkpoint 也能核对；第一行写了两个不同的 act 也拒绝）。两处都没有（例如 SG-bid、N-C1F、自己拷出来的 .pt）时不核对。核对的结果写进报告的 `gateCheck` 和转出文件的 `meta.converted.gateCheck`。
请用同一次训练的导出做结构（gate-seeds 的 RQ-s1 / RQ-s2：`runs/v5-tfm-full/gate-seeds/nets/tfm-optB-RQ-sN.json`，训练结束时才有；中途可用 RT02 的导出，同架构、同门，log.txt 的 `TFM_ACT=ratglu02` 会核对）。
state_dict 的键全都以 `_orig_mod.` 开头（torch.compile 过的模块的 state_dict）时去掉这个前缀。gate-seeds 的 `gs_play.py` 只编译前向 + 损失函数，存的是原模块的 state_dict，文件名、键都和 RT02-play 一样（`tfm-best.pt`、`init.pt`；T4g b 用它演练的输出核对过）。

别的 `type: "tfm-exp"`（训练脚本的原始导出）v1 不收：先用现有的 `runs/v5-tfm-full/nextjs/make-net-js-next.js`（或 J3 的 make-j3-js.js）转成 'tfm'，再转过来。部署过的网络都已经有 'tfm' 的 .js。

报（退出码 2，写明是哪一条，不写任何输出文件）：

| 研究版的东西 | v1 为什么不收 |
|---|---|
| 停顿 pause、候选切成 2 / 5 个 token（cand split / split5）、pool block、混合 token mix、readout concat | 一个候选不止一个 token（§1.7） |
| 只在部分层加掩码（mask 不是全部层，也不是空） | 上下文会看候选，不能缓存；v1 只有 ctx-full |
| readout ctxmean2（另一个 LayerNorm lnc，用倒数第二层的状态池化） | v1 的池化只取最后状态的 lnf |
| sit（局面 token） | 只读上下文的那种能表达（一个读整段的 token），读候选的那种是多 token 候选；没部署，转换器不收 |
| oppev（oeW：对手 token 另加 45 格） | 能表达（对手 token 的第二个部分，共用投影、无偏置），但输入要应用先解码；没部署，转换器不收 |
| 记事本 registers | 能表达（没有部分的上下文 token），但只出现在 tfm-exp 研究版里；转换器不收 |
| 前馈 relu2、reglu | v1 只有三种 FFN；以后加一种很便宜（§11 Q6） |
| 有理门 1/3（RT13）以及 0/2、2/5 以外的形式、系数或运算顺序 | 没有门逐位相同的 FFN（tfm 的有理门只有 qswiglu = 0/2、rswiglu = 2/5，常数固定） |
| 权重里有 NaN 或 ±Inf | 新格式不许（E_NONFINITE） |
| cfg.netDropout、cfg.netAct | 这是 ai.js 运行时对 MLP 隐藏层的扰动，不是模型的一部分，不归转换器管 |

### 3.3 留在应用里的东西（适配层，不进 nn-accel 的运行时）

- 特征：playFeatures、bidFeatures、trumpFeatures，FEAT.derive（算 F），候选流怎么拼（`app.wizard.candPack`）。
- 输出怎么解释：headProbs（前 r+1 个 logits 的 softmax，用的是 Math.exp）、分差头、J3 的条件分布、名次目标。
- 槽位和输入维数的核对（loadNet 的 PLAY_DS、BID_D、TRUMP_D），fz 的 deriveVersion 和 sha1 核对。
- 每个决策的缓存管理（candFwd），批量预取的结果对上（native-fwd 的 lib/native.js）。

v1 只写转换器和核对测试，不接进 ai.js。接进去是 Wizard 项目自己的事（§11 Q12）。

---

## 4. 权重文件

### 4.1 二进制（`.bin`）

- 只有张量数据，没有文件头。每个张量是 little-endian float32，行优先。
- 按 §2.6 的规范顺序紧排。每个张量的起点是 64 的倍数，前一个张量后面补 0 字节；文件总长是最后一个张量的末尾向上补到 64 的倍数。
- 所以布局完全由配置决定：同样的配置和权重，导出两次逐字节相同。

### 4.2 JSON 里的 `weights`

```json
"weights": {
  "dtype": "f32", "endian": "little", "align": 64,
  "file": "N-C1F.bin",
  "bytes": 551680,
  "sha256": "（整个二进制的 sha256，64 个小写十六进制）",
  "tensors": [
    {"name": "proj.hand0.weight", "shape": [64, 13], "offset": 0},
    {"name": "proj.hand0.bias", "shape": [64], "offset": 3328}
  ]
}
```

- `file` 和 `base64` 二选一：
  - `file`：和 JSON 同目录的文件名：1..255 个字符，只能用 ASCII 字母、数字和 `._+=@,~-`，不许有 `..`（所以也没有 `/`、`\`；正则在 `spec/schema.json`。只收 ASCII 是为了三边按同样的方法数长度）；
  - `base64`：单文件形式，给网页和 Web Worker 用；只给 bin ≤ 256 MiB 的模型（§2.5 第 16 条；1.5.0 以前是第 15 条）。
- **base64 的严格规则**（三边都自己解，不用 Buffer、atob、b64decode 的宽松默认）【F5】：整串匹配 `^[A-Za-z0-9+/]*={0,2}$`，长度是 4 的倍数，末尾多出的位是 0（等价于：解出来再按标准编码编回去，和原串一样）。不合就 E_FORMAT。
- `bytes` 是二进制的总字节数；`sha256` 是整个二进制（含补的 0）的 sha256。
- `tensors` 是冗余的，能从配置推出来；写出来是方便人和别的工具看，读的时候逐项核对（名字、形状、offset、个数、顺序）。

### 4.3 读时的核对（按这个顺序）

1. dtype、endian、align 不是 f32、little、64：E_UNSUPPORTED。`file` 和 `base64` 不是正好一个，或文件名不合法：E_SCHEMA。（这几条在 §2.5 的第 2、3 层已经查过。）
2. tensors 的名字、形状、顺序、offset、个数和 §2.6 推出来的不一样，或者 bytes 不对：E_SHAPE。
3. 二进制的实际长度不等于 bytes，或 base64 不合严格规则：E_FORMAT。
4. sha256 不对：E_CHECKSUM。JS 可以用 `verify: false` 只跳过这一条（比如网页里），别的照查。
5. 补位字节不是 0：E_FORMAT。
6. 有 NaN 或 ±Inf：E_NONFINITE。ai.js 的 tfmLoad 本来就拒绝；它的 MLP 读法以前不拒绝，新格式一律拒绝。
7. 大端机器；1.1.0 以前写的 rswiglu 模型（`meta.producer`、`meta.fit` 的规则，§2.7）；模型用到 rsilu 而编进来的系数不对（double 或 float32 的，§2.7）；qswiglu 模型或 act 是 qsilu 的 MLP（1.4.0）而 qsilu 的常数不对（1.2.0，§2.7）；act 是 tanh 的 MLP 而 rtanh 的常数不对（1.6.0，§2.7）：E_UNSUPPORTED（v1 不做字节翻转）。

### 4.4 模型的身份：modelId【F10】

`sha256` 只覆盖二进制：只差 eps 或别的配置的两个模型 sha256 一样。所以另定一个身份：

- **身份文本**：规范配置去掉 `name`、`meta`、`app`、`weights` 以后，按 `spec/schema.json` 的字段顺序写成不带空白的 JSON：整数写十进制，布尔写 true / false，字符串按 JSON 转义（这些字符串都是 ASCII），**“数”类型的字段（只有 `norm.eps`）写成字符串 `"f64:" + 16 位小写十六进制的位模式`**（这样三边不用一样的浮点数格式化）。`norm.bias`（1.5.0）是布尔，照常写 true；它只在 rmsnorm 带 bias 时出现在规范形式里（§2.5 第 15 步），所以 LayerNorm 模型的身份文本和 1.4.0 一样，`norm.kind` 把两种归一化的身份分开。
- **modelId** = sha256（身份文本的 UTF-8 ‖ `"\n"` ‖ 二进制 sha256 的 64 位小写十六进制），写成 64 位小写十六进制。
- Python（`read_model`、`export` 的返回值）、JS（`m.info.modelId`）、C（`nnx_info.model_id`）都给出；T1 核对三边一样。名字、来源这些不影响计算的东西不进身份。

---

## 5. 数值约定（C = JS 逐位相同的契约）

### 5.1 记号

- 所有运算都是 IEEE-754 binary64，就近舍入、平局取偶。⊕、⊖、⊗、⊘ 是只舍入一次的加、减、乘、除；sqrt 正确舍入（JS 见 §5.5 的 crsqrt）。
- 常数【F8a】：ε 就是 JSON 读出来的那个 double（不许先舍成 float，C 里不许写 `float eps`）；scale = 1 ⊘ sqrt(dh)，在 double 里算；LayerNorm、RMSNorm 的除数 d、池化的除数 C 都是精确的 double（整数）。
- f32(v)：把 double 舍入成 float32（就近、平局取偶）。JS 里是存进 Float32Array（或 Math.fround），C 里是 `(float)v`。只在下面写明的地方发生。
- 存成 float32 的：权重、输入、tok、x̃（归一化的输出）、qkv、o（注意力输出）、rswiglu 和 qswiglu 的 a′、c′（ff1 输出舍入一次）、hid（FFN 隐藏层）、m（池化）、y（输出）。
- float32 运算（只在 rswiglu、qswiglu 的门里）：⊕f、⊖f、⊗f、⊘f 是结果舍入成 float32 的加、减、乘、除（就近、平局取偶），操作数都是 float32 的值。
- 是 double 的：所有累加器、注意力的分数 s 和权重 p、z、候选头的上下文部分 u。
- DOT(s₀; w; v; n)：s = s₀；对 j = 0, 1, …, n−1 依次做 s = s ⊕ (w_j · v_j)。w_j、v_j 都是 float32 的值，两个 float32 的积在 double 里是精确的，所以每一步只有加法舍入一次，等于 fma(w_j, v_j, s)。
- LIN(W, b, v)_i = DOT(b_i; W 的第 i 行; v)；没有偏置时起点是 +0。结果是 double，除非下文写了 f32，**不舍入成 float32**。
- 所有累加器都从 +0 开始（同 JS 的 `let s = 0`），不是 −0。
- 本节的 h 只指 FFN 的隐藏宽度 `ffn.hidden`；H 是头数，dh 是 head dim，C 是上下文 token 数。

### 5.2 规范算法

**(1) 收集。** 一个部分的输入 g：按 cols 的顺序把各区间的列接起来，长度等于投影的 in。

**(2) token**（第 t 个 token，i = 0..d−1）：

- 有部分时：s_i = LIN(W₀, b₀, g₀)_i。有类型向量时 tok_i = f32(s_i ⊕ type_{t,i})，否则 tok_i = f32(s_i)。
- 第 k ≥ 1 个部分：s_i = LIN(W_k, b_k, g_k)_i；tok_i = f32(tok_i ⊕ s_i)。
- 没有部分时：tok_i = type_{t,i}。

**(3) LayerNorm**（`norm.kind: "layernorm"`；一行 x，d 个数，gain γ、bias β、eps ε）：

```
μ = +0；对 i 依次 μ = μ ⊕ x_i；然后 μ = μ ⊘ d
v = +0；对 i 依次 q = x_i ⊖ μ，v = v ⊕ (q ⊗ q)
r = 1 ⊘ sqrt((v ⊘ d) ⊕ ε)
y_i = f32( (((x_i ⊖ μ) ⊗ r) ⊗ γ_i) ⊕ β_i )
```

**(3b) RMSNorm**（1.5.0，`norm.kind: "rmsnorm"`；一行 x，d 个数，gain w，bias b 只在 `norm.bias: true` 时有，eps ε）：

```
s = +0；对 i = 0..d−1 依次 s = s ⊕ (x_i ⊗ x_i)
ms = s ⊘ d
r = 1 ⊘ sqrt(ms ⊕ ε)
bias 关：y_i = f32( (x_i ⊗ r) ⊗ w_i )
bias 开：y_i = f32( ((x_i ⊗ r) ⊗ w_i) ⊕ b_i )
```

- 不减均值。x_i 是 float32 的值，x_i ⊗ x_i 在 double 里是精确的（同 §5.1 的 DOT），所以这一步融不融合结果都一样；求和按下标
  顺序，从 +0 开始。
- ms = s ⊘ d 是除法（不是乘 1/d），ε 在 sqrt 里面；sqrt 正确舍入（JS 用 crsqrt），1 ⊘ sqrt(…) 是两次各舍入一次的运算，不是 rsqrt。
- 先乘 r 再乘 w：(x_i ⊗ r) ⊗ w_i，不是 x_i ⊗ (r ⊗ w_i)；乘积和 b_i 的加法分开（不许融合）。
- bias 关时不加任何东西（不是加 +0：(x_i ⊗ r) ⊗ w_i 是 −0 时输出就是 −0）。
- PyTorch（`model.py` 的 `RMSNorm`，`F.rms_norm`）是同一个式子（均方加 ε 在 sqrt 里，先乘 r 再乘 weight，再加 bias），但它的
  求和顺序、rsqrt 和 float32 训练运算都不一样，只在 T3 的容差内一致（§5.6）。Metal 块（DESIGN-metal.md）在 float32 里按它自己的
  顺序求行和，也不是这里的顺序；这里的顺序只约束 C 和 JS（C = JS 逐位，§5.7）。

**(4) block**（每一层；上下文 token 和候选 token 用同一套）：

- x̃ = LN₁(tok)；qkv_i = f32(LIN(W_qkv, b_qkv, x̃)_i)，i = 0..3·H·dh−1。（LN₁、LN₂、LN_f 是归一化：`norm.kind` 是 layernorm 时按 (3)，rmsnorm 时按 (3b)。）
- 注意力（每个查询 token、每个头 h；q、k、v 都取 qkv 里这个头的那 dh 个数）：
  - key 的顺序 J：查询是上下文 token 时，J = 上下文 token 0..C−1；查询是候选时，J = 上下文 token 0..C−1，然后是它自己。
  - 分数：s_j = DOT(+0; q; k_j; dh) ⊗ scale，其中 scale = 1 ⊘ sqrt(dh)。
  - 最大值：M = −∞；按 J 的顺序，若 s_j > M 则 M = s_j。
  - p_j = crexp(s_j ⊖ M)；z = +0，按 J 的顺序 z = z ⊕ p_j。
  - 输出：o_{h·dh+e} = f32(A_e ⊘ z)，其中 A_e = +0，按 J 的顺序 A_e = A_e ⊕ (p_j ⊗ v_{j,e})。**p_j 是 double，这里的积不精确：必须先乘、舍入、再加，不能用 fma。**
- 残差：tok_i = f32(tok_i ⊕ LIN(W_proj, b_proj, o)_i)。投影的结果不先舍入。
- x̃ = LN₂(tok)。
- FFN（i = 0..h−1）：
  - relu：a = LIN(W₁, b₁, x̃)；若 a_i < 0 则 hid_i = +0，否则 hid_i = f32(a_i)。a_i = −0 时得到 −0，NaN 得到 NaN，同 JS 的 `s < 0 ? 0 : s`。
  - swiglu：LIN(W₁, b₁, x̃) 的前 h 行是 a、后 h 行是 c，都是 double、不先舍入；hid_i = f32(silu(a_i) ⊗ c_i)，其中 silu(a) = a ⊘ (1 ⊕ crexp(−a))。
  - rswiglu（1.1.0 起）：a、c 同上（double 的 LIN 输出）；先各舍入一次成 float32：a′_i = f32(a_i)，c′_i = f32(c_i)；然后整个按 float32 算：hid_i = rsiluF(a′_i) ⊗f c′_i，rsiluF 是 rsilu 库的 float32 版（§2.7 的 float32 系数和顺序）。C 的 `rswiglu_ff_gate(a′, c′, hid, h)`（= `rswiglu_f_gate(a, c, hid, h)`）和 tfm.js 的 `rswigluGateF32`（= rsilu 库的 `RSiLU.rswigluGateF32(a, c, hid, h)`；注意 rsilu 库的 `RSiLU.rswigluGate` 是 1.0.0 的 double 门，对应 C 的 `rswiglu_d_gate`）做的就是这一步。（1.0.0 是 double 门 hid_i = f32(rsilu(a_i) ⊗ c_i)，已废弃。）
  - qswiglu（1.2.0）：和 rswiglu 一样，只是 rsiluF 换成 qsiluF（§2.7 的 QSiLU float32 顺序）：hid_i = qsiluF(a′_i) ⊗f c′_i。C 的 `qswiglu_ff_gate(a′, c′, hid, h)`（qsilu.h；= `qswiglu_f_gate(a, c, hid, h)`）和 tfm.js 的 `qswigluGateF32`（= rsilu 库的 `QSiLU.qswigluGateF32`；`QSiLU.qswigluGate` 是 double 门，对应 C 的 `qswiglu_d_gate`，不用）。
  - 残差：tok_i = f32(tok_i ⊕ LIN(W₂, b₂, hid)_i)。

**(5) 读出：**

- 需要池化时（有上下文头，或候选头 pooled），上下文 token 的最后一层要算完。否则上下文 token 的最后一层只算 qkv 里 K、V 那 2·H·dh 行（Q 不算），算完就停。这一条属于规范：trace（§8 T2）按它定哪些值存在。
- hf_t = LN_f(tok_t)（归一化，同 (4)）。m_i = f32(S_i ⊘ C)，其中 S_i = +0，对上下文 token t = 0..C−1 依次 S_i = S_i ⊕ hf_{t,i}。
- 上下文头：y_i = f32(LIN(W_x, b_x, m)_i)。
- 候选头，pooled：u_i = DOT(b_i; W_p 的第 i 行; m)，是 double，存进缓存，不舍入；y_i = f32(DOT(u_i; W_c 的第 i 行; LN_f(候选 token)))。**先上下文那半，后候选那半。**
- 候选头，不 pooled：y_i = f32(LIN(W_c, b_c, LN_f(候选 token))_i)。

**(6) MLP：** h⁰ = x；第 l 层 s = LIN(W_l, b_l, hˡ)。隐藏层激活 relu 同上；rsilu 是 f32(rsilu(s_i))，rsilu 是 double 版（1.1.0 没有改它）；qsilu（1.4.0）是 f32(qsilu(s_i))，qsilu 也是 double 版（§2.7 的 double 顺序，不是 qswiglu 门的 float32 版）；tanh（1.6.0）是 f32(RTanh(s_i))，RTanh 是 rtanh 库的 double 函数（§2.7 的规范顺序）。最后一层 y_i = f32(s_i)。给了 rows 时，最后一层只算列出的行，**别的行不写**：调用方传进来的输出数组里原来是什么还是什么；JS 新建的输出数组是全 0（同 ai.js 的 condForward）。测试只比列出的行。【F11c】

### 5.3 和 src/ai.js 的对应

| 规范步骤 | ai.js 里的写法 | 说明 |
|---|---|---|
| DOT / LIN | `let s = b[i]; for (j …) s += W[row + j] * x[j]` | 所有线性层同一写法 |
| token | `tok[t*d + i] = s + net.type_[t*d + i]`，tok 是 Float32Array | |
| fz 部分 | `let s = 0; … s += fzW[i*n + k] * F[k]; tok[r + i] += s` | 就是候选 token 的第 1 部分（无偏置） |
| 拼起来的段 | `col++` 跨区间 | 就是一个部分里的几个区间 |
| LayerNorm | `ln` 和 `ln1` 两个闭包 | 运算顺序同 (3) |
| qkv | `qkv[t*3d + i] = s`，Float32Array | |
| 分数 | `s += q*k; s *= scale; att[j] = s`，att 是 Float64Array | |
| softmax | `att[j] = Math.exp(att[j] - mx); z += att[j]` | **Math.exp → crexp 是唯一的不同** |
| 注意力输出 | `s += att[j] * v; o[…] = s / z`，o 是 Float32Array | 候选：先上下文，再自己 |
| 残差 | `tok[t*d + i] += s` | |
| ReLU | `hid[i] = s < 0 ? 0 : s`，hid 是 Float32Array | |
| ctxmean | `m[i] = s / C`；`u[i] = outb + Σ outW[row + d + j]·m[j]`（Float64Array）；`y = u + Σ outW[row + j]·h[j]` | 就是 pooled |
| 平均池化的头 | `pool[i] = s / T`；`y = outb + Σ outW·pool` | 就是纯上下文模型的上下文头 |
| MLP | netForward、condForward | rows |

第 1 步先用一个照 §5.2 写的一次性原型核对过（原型没有收进仓库；两边都用 Math.exp）；第 3 步的实现 `infer/js/tfm.js` 在 T4 里对 279 个网络、302 万行输出核对（README）。7 个真网络是 N-C1F、N-A6、bid4-kv-L3、run2 3 人局 v42 的 J3（567）和紧凑 K2（191），以及 773 维的 optA-kv-h-wd05、平均池化的 bid d32 h4。它们的输出、上下文的 K / V 缓存（float32），以及三个 ctxmean 网络缓存里的 u（double），和 ai.js 全部逐位相同。

所以：

- Wizard 网络转过来以后，JS 版和“tfmKVContext、tfmKVCand、tfmForward 里注意力的 Math.exp 换成 crexp 的 ai.js”逐位相同。
- 和原样的 ai.js 只差在 exp。Node 26 的 Math.exp 是 fdlibm 的，在 [−50, 0] 上约 9.75% 的结果最后一位不是正确舍入（`infer/exp/README.md` 的 (h)），所以 kv 网络有一小部分输出的最后几位会不同。
- MLP 没有 exp，和原样的 ai.js 逐位相同。
- Wizard 的 `runs/native-fwd` 后来也换成了 crexp。新 C 库和它在同样的网络上逐位相同（§8 T4 的 d，由 T4b 核对）。

### 5.4 C 实现的规则

必须：

- 用 `-ffp-contract=off` 编译。源文件里另放 `#pragma STDC FP_CONTRACT OFF` 和 `#pragma clang fp contract(off)`，但只靠 pragma 不够：rsilu 的测试证明，`-ffp-contract=fast` 下 clang 照样会融合（后端的全局选项不看 pragma），所以每个不精确的积后面还有 asm 屏障（`NNX_KEEP`）。crexp.h、rsilu.h 也自带屏障。
- **禁用的编译选项**【R2】：`-ffast-math`、`-ffp-model=fast` 和 `aggressive`、`-funsafe-math-optimizations`、`-fassociative-math`、`-freciprocal-math`、`-fapprox-func`、`-ffinite-math-only`、`-fno-signed-zeros`（GCC 的同类选项也一样）。`-ffp-contract=on / fast` 不在其列（屏障管住了，T2 核对）。
  - 有宏的在头文件里 `#error`：`__FAST_MATH__`、`__FINITE_MATH_ONLY__`，以及 `__ARM_FP_FAST`。arm64 上 -ffp-model=fast、-funsafe-math-optimizations，以及 -fassociative-math、-freciprocal-math、-fapprox-func、-fno-signed-zeros、-fno-trapping-math 五个一起用时，都会定义它（T2 核对这些编不过）。
  - 没有宏的挡不住：-fassociative-math、-freciprocal-math、-fapprox-func、-fno-signed-zeros 单用，以及 x86_64 上的 -ffp-model=fast（它含 -funsafe-math-optimizations 的各项，x86_64 上没有宏）。对它们有两道防线。一是 `infer/c/nnx_internal.h` 在全部代码（含 crexp.h、rsilu.h 的内联代码）之前放 `#pragma clang fp reassociate(off)`、`#pragma clang fp reciprocal(off)`：实测这些选项编出来和 JS 逐位相同、trace 也相等（T2：arm64 上 -fassociative-math、-freciprocal-math、-fapprox-func 加 -fno-signed-zeros 和可移植 C 的 4 种，加 2 个 trace 构建；x86_64 上 -ffp-model=fast 的普通和 trace 构建）。用允许的选项编时，6 个源文件的机器码和不放这两个 pragma 时逐字节相同，所以它们不花任何代价。没用 `#pragma float_control(precise, on)`：它还会把 `sqrt()` 变成带 errno 语义的 libm 调用。二是 `nnx_selftest` 的内核探针（§6.3）：去掉这些 pragma 的测试构建（`-DNNX_TEST_NO_FP_PRAGMA`）在这些选项下自检失败。
  - 这些选项仍然禁用：pragma 只对 clang 有效，后端的全局选项不看它，以后的编译器也未必照办。所以 README 和这里说的“结果不依赖编译选项”，都指“在允许的编译选项下”。
- 默认舍入模式；没有 FTZ、DAZ（arm64 上 FPCR.FZ = 0）。`nnx_selftest` 会算一个次正规数，不对就报错。

不许：

- 改变任何求和的顺序：分块求和、树形求和、多个累加器最后合并，都不行；
- 用乘 1/z 代替除以 z；用 rsqrt 之类的近似；用 float 累加；
- 把 p_j·v、LayerNorm 和 RMSNorm 里的乘法、乘 scale，和后面的加法融合。

允许（结果不变）：

- a. 向量化、交错只发生在不同输出、不同 token、不同候选、不同 key（算分数时）、不同 e（算注意力输出时）之间，每条 lane 的运算序列和 §5.2 一样。这是 native-fwd 的做法。
- b. 积精确的地方（W·x、q·k）用 fma（vfmaq），结果和先乘后加一样。
- c. 跳过输入是 ±0 的项（MLP 的每一层；C 和 JS 都跳，JS 从 1.3.0 起）。规则（“±0 重算规则”）：**这一层的权重全是有限数时**，可以不加输入 x_j = ±0 的项；一个输出只要有项没加、而结果是 ±0（`s == 0`），就按完整顺序从头重算。由下面的引理，只有起点（偏置）是 −0 的输出才需要重算，代码只重算这些（起点是 +0 或非 0 时，两个结果都是 +0）。权重里有 NaN 或 ±Inf 时这一层一项也不跳（0·Inf = NaN，跳过就丢了 NaN）。载入时 E_NONFINITE 已经保证权重有限，所以对载入的模型这条永远成立；C 每层记一个 `finite` 标志（打包时算），JS 每层也记一个，测试用的入口可以给非有限的权重（T12）。【F4】
  - 证明。设完整顺序的累加值是 s_k，跳过以后的是 t_k（同样从偏置或 +0 开始）。归纳假设：s_k 和 t_k **作为数相等**（都是 NaN，或数值相等，只有 0 的正负号可能不同）。(1) 两边都加同一项 p = w·x（积精确，一次舍入 = fma）：若 s、t 都是 NaN，结果都是 NaN；若 s = t ≠ 0，位模式相同，结果相同；若 s、t 都是 ±0，s ⊕ p 和 t ⊕ p：p ≠ 0 时都等于 p（精确），p = ±0 时都是 ±0（正负号可能不同），p 是 NaN 时都是 NaN。(2) 只有完整顺序加了被跳过的项 p = w·(±0)：w 有限，所以 p = ±0；s ⊕ (±0)：s ≠ 0（含 ±Inf）时等于 s，s 是 NaN 时是 NaN，s = ±0 时是 ±0。假设都保持。所以最后 s_n 和 t_n 只可能在“两边都是 0”时位模式不同，而 t_n == 0 当且仅当 s_n == 0：对 t_n == 0 的输出重算，得到的正是 s_n，其余输出本来就相同。x_j 是 NaN、±Inf、次正规数时 x_j ≠ 0，不跳。
  - 推论（多行一起算，§6.3 的 `nnx_mlp_batch`）：任何“包含了全部非零输入、按 j 的顺序”的子集都行，证明不变（多加的 x_j = ±0 项本来就是完整顺序里的项）。所以一块里几行可以共用它们非零输入的**并集**；这时一行“有项没加”的条件是并集不是全部输入（不是这一行自己的非零个数）。反过来，按行自己的非零输入算的行路径，条件是这一行的非零个数 < nin。`NNX_TEST_BREAK=13` 故意把后者换成前者（并集满了、这一行却有 0 输入时就漏了重算），T12 查得出来。
  - 引理（代码用它把重算限于 −0 偏置）：起点 s_0（偏置，没有偏置时是 +0）不是 −0 时，完整的和跳过的累加，每一个部分和都不是 −0。理由：积 w·x 是 float32 × float32，在 double 里精确；就近舍入下 a ⊕ b = −0 只有一种情形：a、b 都是 −0（异号相加正好为 0 得 +0，+0 ⊕ −0 = +0）；精确和不为 0 时它是 2^−1074 的整数倍，舍入不会变成 0。所以归纳：s_{k−1} 不是 −0，s_k 就不是 −0。于是两个都停在 0 的和都是 +0，位模式相同，不用重算；偏置是 −0 时才可能一个 −0、一个 +0（实测：偏置 −0 加一个 +0 的积，不跳过得 +0，跳过得 −0）。前提：默认的就近舍入，没有 FTZ / DAZ（FTZ 会把很小的非 0 和冲成带号的 0）。这两条 `nnx_selftest` 都查（次正规数），JS 本来就是这样；上面的证明本身不需要它们，引理需要。测试的压力组专门放了 −0 偏置（§8 T2、T12），所以 `NNX_TEST_BREAK=8` 照样查得出。C 判断 −0 用位比较（`mlp_negz`），不受编译选项影响。
  - JS 只在非零输入 ≤ 75% 时走稀疏循环（下标表 + 值表），否则走原来的稠密循环（数到超过 75% 就停下改走稠密）；两条路结果一样，阈值只关乎快慢。
- d. rows 以外的行不算（§5.2 (5)、(6) 已经规定了哪些值要算：不池化时上下文最后一层只有 K、V）。
- e. 权重转置、输出补到 8 的倍数、转成 double 存（精确）；共用投影的几个 token 一起算。MLP 的权重可以存 float32（读内存是瓶颈），用时转 double，是精确的。
- f. 批量候选分块，块内每个候选的运算和单算一样。dh = 8 时两行查询一起算（native-fwd 的 attn2_dh8；1.3.0 起，只在 NEON 构建）：`att_head` 把一个头的查询行（上下文的 C 个 token，或一块里的 k 个候选）两两交给 `att_two`，单出来的最后一行交给 `att_one`（一行的内核，别的 dh 和可移植构建只走它）。`att_two` 里每条 lane 的序列和 `att_one` 一样：分数 = 对每个 key j，acc = +0，e = 0..7 依次 acc = fma(K[e][j], q[e], acc)（`vfmaq_laneq_f64`：q 的 8 个值放在寄存器里，按 lane 取），再乘 scale（屏障），8 个 key 一组和 key 对的分法也和 `scores` 一样（写到的 att 位置都一样）；候选自己的分数同 `self_score`；最大值每行用同一个 `att_max`；exp 两个一组用 `crexp_d2`、单个的用 `crexp`（正确舍入，lane 和标量一样），z 每行依次加（两条链交错）；输出 e 分 4 组 × 2 lane，每行 acc = +0，j 依次 acc = acc + KEEP(p_j·v_j[e])，候选再加 p_self·v_self[e]，最后 / z、舍入成 float。两行只共用读进来的 K、V（同一个值），彼此的运算互不相干，所以每行的结果和单算逐位相同（T13 a 另核对：每个记录一行一行算和按生产的选法算，连 NaN 的位模式都一样）。累加器开头的 +0 用屏障变成不透明的值（`NNX_KEEP`）：`scores2_dh8` 的 8 步 e 全展开，`att_two` 用常数 dh = 8 调 `self_score`，能编过的禁用选项 -fno-signed-zeros 下 clang 会把 fma(+0, k, q) 折成 k·q、把 +0 + p₀ 折成 p₀，乘积全是 −0 时分数就成了 −0（规范是 +0；`#pragma clang fp reassociate(off)` 管不到有符号零）。输出不受影响（exp(±0 − M) 一样），只有 trace 和调试值变，但 T2 承诺这些构建的 trace 也等于 JS（审查发现，定稿前修好）。一行的 `scores`、`att_out` 和 `att_out2_dh8` 的 +0 开头也加了同样的屏障（加固：它们的循环次数是运行时的，现在的 clang 不展开第一步，没出过错）。K、V 转成 double 是精确的（float → double），怎么转、什么时候转都不影响结果：上下文和候选的前向每层先把所有头的 V（C × HD 个 float，连续存放）一次转成 double（`v_all`，NEON 4 个一组；1.4.0 的速度改动，原来每个头转一次自己的列），每个头只转自己的 K 列（`k_cols`：dh × ldk，ldk = (n + 2) & ~1，补位的一两列直接写 +0；原来的补位循环被 clang 编成每行一次 `bzero` 调用）；`att_head` 读第 j 个 key 的 v 在 Vh + j·ldv（前向里 ldv = HD、Vh 指向这个头的列；`nnx__attn_test` 里 ldv = dh 补成偶数），两行的 q、k、v 暂存按 dh 补成偶数排。MLP 的多行调用（`nnx_mlp_batch`、`forwardBatch`）一块 4 行（C 的 `NNX_MB`，JS 的 `MLP_MB`），每行的每个和照 c 的规则只是项的子集不同，激活、舍入、trace 和单算完全一样。C（1.4.0 的速度改动以后）：mode 0（生产的选法）下，一行的块和输出不超过 32 个（`os`，`NNX_MB_OS_NARROW`）的窄层逐行走单算的 `mlp_lin`（窄层上并集路径省得少，数并集反而更贵：实测（审查后的配对测量，暂定）462-8 / 16 / 32-21、153-16-16-21 这样逐行比走块规则快 7–19%）；所有层输入都不超过 128 个（`NNX_MB_NIN_SMALL`）的网络每行直接走单算的前向 `mlp_fwd_row`（`nnx__mlp` 也调它；trace 照样每行一个；实测定主网络 95-128-128-1 的这些层上并集路径和块状的行路径都不比单算快。只有一部分层小的网络，比如 462-128-128-126，小层照样走块规则：那里块规则比逐行快约 10%）。别的层：先求每行的非零输入（不用分支：j 总是写进下一格，非零时才前进），再数并集的大小 U（`mlp_uscan`：NEON 4 个输入一组，各行的 `x == 0`（FCMEQ 对 0：±0 算 0、NaN 不算，和 `x != 0` 的标量判断一致）相与、取反，得一个 4 位掩码，存进 xu 的前 nin/4 个字节，U 加上掩码的位数；可移植构建逐个比；只在可能走并集路径时数：mode 0 下 R ≥ 2 且不是窄层，测试用的强制并集（mode 1、`-DNNX_TEST_MB=1`）和 `NNX_TEST_BREAK=13` 的构建也数。能不能走并集路径只判断一次）；当 2·U·(4R + 1) ≤ 13·Σnz（R 是块里的行数；R = 4 时 U·R ≤ 1.53·Σnz；按实测重定，§8 T12 的测速）时走并集路径：这时才从掩码写出升序的下标表 u（`mlp_ulist`：每组按掩码查表写 4 个下标、前进掩码的位数格，写到的格子不超出 u；不足 4 个的尾巴逐个比），再把各行在 u 上的输入值转成 double 存进 xu（覆盖掩码），8 个输出 × R 行的累加器，每个权重读一次、float → double 转一次，供 R 行用；否则走行路径（每行照单算的内核，输出 32 个一块放在外层，块里的权重被 R 行从 L1 重读）。权重有非有限数时并集是全部输入（不扫描、不跳）。三条路的每个和只是项的子集不同（c 的规则），结果逐位相同，所以怎么选只影响速度。JS 同样分两条路（并集路径只在整块 4 行时走）。测试构建 `-DNNX_TEST_MB=1 / 2` 强制每块走并集 / 行路径（T12 核对三种选法逐位相同）。
- exp 用 `crexp`（标量）或 `crexp_d2`（NEON 两路），两者逐位相同，随便用。MLP 的 RSiLU 用 `rsilu_d` 或 `rsilu_d2`，QSiLU（1.4.0）用 `qsilu_d` 或 `qsilu_d2`（qsilu.h；逐 lane 相同），RTanh（1.6.0）用 `rtanh_d` 或 `rtanh_d2`（rtanh.h；逐 lane 相同）。四种激活都在 `mlp_act` 里（1.6.0 起每种激活代码都明写，不认识的代码 abort），单行、`nnx_mlp_batch` 的两条路和无分支的非零输入扫描（1.3.0）都在线性层里，和激活无关，所以 qsilu、tanh 走的就是 relu、rsilu 那些路。
- rswiglu 的门（1.1.0）：a′、c′ 用 `(float)` 或 NEON 的 `vcvt_f32_f64` / `vcvt_high_f32_f64`（FCVTN，默认舍入模式就近取偶）从 double 舍入，存进一个 float32 缓冲区（工作区的 `gf`，一行 2·hp 个 float）；然后调 rsilu.h 的 `rswiglu_ff_gate`（NEON 一次 4 条 lane：`rsilu_f4`，8 个、4 个一块，加标量尾巴 `rsilu_f`），在算不出 float 缓冲区的地方可以用 `rswiglu_f_gate`（结果一样）。float32 的 Horner 每一步也不许融合：rsilu.h 在每个积后面有屏障（`RSILU_KEEP`）；去掉屏障（`-DRSILU_NO_BARRIER`）再加 `-ffp-contract=fast`，clang 会在 rsilu_f4 / rsilu_f 里融合（实测 45 条 float32 fmla / fmadd），自检的探针查得出来（§8 T10）。没有 FTZ（FPCR.FZ = 0），所以 float32 的次正规数照常算。qswiglu 的门（1.2.0）走同一段代码（同样的 a′、c′ 转换和 `gf`），只是调 qsilu.h 的 `qswiglu_ff_gate`（`qsilu_f4` / `qsilu_f`；D·t 之后有 `RSILU_KEEP` 屏障，去掉屏障再加 `-ffp-contract=fast` 时 D·t + 2 被融合，探针的 QSILU 组查得出来，T11 c）。

几条指令的规定【F4】（NEON 实现者最容易踩的）：

- softmax 的最大值 M：可以用 FMAXNM（`vmaxnmq_f64`、`vmaxnmvq_f64`）或“比较 + 选择”，归约顺序随意。理由：s_j 不会是 −0（从 +0 起的 DOT 再乘正的 scale），初值是 −∞，FMAXNM 跳过 NaN，和 §5.2 的“若 s_j > M 则 M = s_j”结果唯一相同。**禁止 FMAX**（`vmaxq_f64`、`vmaxvq_f64`）：它把 NaN 传下去，结果就不一样了。
- relu：只能用“比较 + 选择”（`vcltq_f64` + `vbslq_f64`），保持 a = −0 时得 −0、NaN 时得 NaN。**禁止 `vmaxq_f64(a, 0)`**（a = −0 时给 +0）和 `vmaxnmq_f64`（NaN 时给 0）。
- tanh（1.6.0）的夹住：同样用“比较 + 选择”（rtanh.h：`vcgtq_f64` / `vcltq_f64` + `vbslq_f64`），NaN 得 NaN。**禁止 `vminnmq_f64` / `vmaxnmq_f64`**（NaN 时给出 1 或 −1；内核探针的 TANH 组有 NaN 输入，查得出）。y ⊘ Q 是真的除法（`vdivq_f64`），不乘 1 ⊘ Q。
- 跳过 0 项（上面 c）必须带“结果是 ±0 就按完整顺序重算”，并且只在这一层的权重全是有限数时跳，见 c 的说明。

### 5.5 JS 实现的规则

- 只用 + − × /、比较、crsqrt（下面）、crexp、rsilu、rtanh（1.6.0）和 Math.fround。中间值存进 Float32Array（就是 f32）或 Float64Array、局部变量（double）。ECMAScript 规定每一步都舍入、不融合，所以照 §5.2 写就是规范结果。
- **rswiglu 的 float32 门**（1.1.0）：a′ = Math.fround(a)、c′ = Math.fround(c)，hid = fround(RSiLU.rsiluF32(a′) * c′)；`rsiluF32` 在每一步 double 运算后面都做 fround。这样模拟 float32 是精确的：两个 float32 的值做 + − × ÷，先按 double 算（舍入一次）再舍入成 float32，结果和直接按 float32 算（舍入一次）完全一样，因为 double 的 53 位 ≥ 2·24 + 2（Figueroa 的“双重舍入无害”条件；溢出、次正规数也一样）。所以结果不依赖引擎，所有浏览器一样，和 C 的 float32 运算逐位相同（T10 在 100 万对输入上核对）。qswiglu 的门（1.2.0）一样：hid = fround(QSiLU.qsiluF32(a′) * c′)（T11 a 核对）。
- 输入必须是 Float32Array，别的类型报 E_ARG，不悄悄转换：转换本身是一次舍入，而 C 那边拿到的已经是 float，两边会对不上。
- 不用 Math.exp，用 crexp。代价：crexp 在 JS 里比 Math.exp 慢约 3 倍（`infer/exp/README.md` 的速度表）。N-C1F 每个上下文约 1.2 万次 exp、每个候选约 550 次，估计整体慢 2–3%（§8 T8 实测）。
- **sqrt**【F8b】：ECMAScript 没有规定 Math.sqrt 必须正确舍入（实际的引擎都用硬件的 IEEE sqrt）。所以 JS 用自己的 `crsqrt(x)`：先 r = Math.sqrt(x)，再用 Dekker 精确乘积算出 x − r² 的近似，看 x 是否落在 r 上下两个舍入中点之间；明显在里面就返回 r（几乎总是这样），差 1 ulp 就改到邻居；离中点太近（概率约 2⁻⁵⁰）就用 BigInt 精确判断。每个 LayerNorm（1.5.0 的 RMSNorm 也一样）每行只调一次，代价可以忽略（T8 实测）。另有 `selfTest()`：内置几个小模型的金标准输出（位模式），第一次载入模型时跑一次，不对就报 E_UNSUPPORTED。`infer/README.md` 写明：浏览器只在 V8（Node 的 vm）里测过。
- **MLP 的激活**：relu 内联（s < 0 ? 0 : s），rsilu、qsilu（1.4.0）、tanh（1.6.0）调 `RSiLU.rsilu`、`QSiLU.qsilu`、`RTanh.rtanh`（double；模型里存成 `actF`），单算、forwardBatch 的两条路都一样。1.6.0 起 `MlpModel` 按名字认每一种激活，认不出的报 E_VALUE（以前 relu、rsilu 以外都按 qsilu 算；校验在它之前，所以已有的文件碰不到）。tanh 不用 `Math.tanh`。
- **MLP 的 0 输入跳过**（1.3.0）：同 §5.4 c（每层一个 `finite` 标志，±0 重算规则）。`forwardBatch` 一块 4 行，两条路同 §5.4 f；开了 trace 的模型 `forwardBatch` 逐行走单算的代码（trace 只是测试用的），`m.lastTraces` 是每行的 trace。
- **trace**【F1】：不另写带 trace 的函数。前向函数里在每个检查点放 `if (TR !== null) TR.add(…)`，TR 是模型的成员（`load(…, {trace: true})` 时是一个累加器，否则 null）。T8 报告 trace 关闭时这些钩子的开销。

### 5.6 PyTorch

- float32 训练，不追求逐位：数学定义同 §5.2（同样的 token、注意力、FFN、池化和头），求和顺序、融合、TF32 等随 PyTorch。
- `model.double()` 给 float64 的参照，测试用。
- **float32 存储点模式**【F2b】：`model.double()` 之后 `model.emulate_f32 = True`，前向在 §5.1 列的每个 float32 存储点（tok、x̃、qkv、o、hid、残差、lnf 的输出、m、y）做 `.float().double()`。这样它和 JS 的差别只来自 double 里的求和顺序（以及由此偶尔翻转的 float32 舍入），T3 的门槛收到 1e-6·(1 + |y|)。容差见 §8 T3。
- MLP（`MlpModel`）的激活由 `MlpModel.activation(s)` 算：relu 是 `torch.relu`，rsilu、qsilu（1.4.0）是 rsilu 库的 `rsilu.rsilu` / `qsilu.qsilu`（后端同下面的门，`rsilu_backend` 选）。float64 的 CPU 张量上（`model.double()`、存储点模式）eager、naive（和 auto）给的就是规范的 double 值（T14 a：105 万个值逐位相同），存储点模式再把隐藏层舍入成 float32，所以 MLP 的存储点模式和 JS 只差线性层里 double 的求和顺序（T14 b：按规范顺序求和、用 `MlpModel.activation` 的前向和 JS 逐位相同；model.py 自己的前向（torch 的矩阵乘）在 1e-6·(1 + |y|) 以内，少数 float32 输出差一位）。float32 训练用的是 float32 的 QSiLU（MPS 上 Metal 核，CPU 上 eager），和规范的 double 版舍入成 float32 不完全一样（T14 a 报差多少），这和 rsilu 一样，只是训练。
- MLP 的 tanh（1.6.0）：`MlpModel.activation` 按张量的 dtype 分。float64（`model.double()`、存储点模式）走 rtanh 库的 `rtanh_torch`：float64 的普通 torch 运算，eager 下和 C、JS 的 RTanh 逐位相同（T21 a），反向是显式的 grad·(1 − t·t)（t 是前向的结果，和 `torch.tanh` 的反向同一个公式），不是对 Horner 链求导。别的 dtype（float32 训练：CPU、MPS、torch.compile）走 `torch.tanh`，不用库，`rsilu_backend` 不起作用。float32 的 `torch.tanh` 和规范的 z = f32(RTanh(s)) 不完全一样：设计阶段在 [2⁻²⁹, 32) 的全部 float32 上量到 0.56 % 的值差一个 float32 步长（开发记录，不在本仓库），T21 a 报它在自己的输入上差多少（实测 13,421,308 个里 156,981 个），只是训练。存储点模式的 MLP 和 JS 只差线性层里 double 的求和顺序（T21 b：按规范顺序求和、用 `MlpModel.activation` 的 float64 前向和 JS 逐位相同）。torch.compile 时 inductor 可能把乘加融合成 fma，所以 float64 的 tanh 只保证 eager 下逐位（库的 README）；float32 的 MlpModel（tanh）在 CPU 上 fullgraph 编译成 1 张图、0 个断图（T9）。库按文件路径载入成模块 `rtanh`（`model.rtanh_module()`；同下面 QSwiGLU 那一条，构造时和反序列化时载入）：核对常数，再在 15 个探针值上跑一次 `rtanh_torch`、和库的 numpy 参照逐位比；这一次调用先建好它的 autograd.Function，fullgraph 编译的 float64 前向才过得去。float32 的 tanh 模型也载入它（以后可能改成 float64）。
- QSwiGLU（1.2.0，默认）用 rsilu 库的 `python/qsilu.py`（按文件路径载入成模块 `qsilu`，`model.qsilu_module()`，载入时核对常数；构造时载入，1.5.1 起反序列化时也载入，见下面“整个模型的 pickle”），后端和下一条的 RSwiGLU 一样；CPU 的 float32 训练路径（eager，也就是 torch.compile 里的普通 torch 运算）在 T11 a 的 100 万对上和 C、JS、RT02 的训练门逐位相同。
- RSwiGLU 用 rsilu 库：MPS 上用 metal 核，CPU 和 torch.compile 时用 eager。float32 训练时 ff1 的输出本来就是 float32，库的门 rsilu_f(a) · c 正是 §5.2 的 float32 门（1.1.0 起训练和推理用同一个门；CPU 的 eager 在 T10 的 100 万对上和 C、JS 逐位相同；Metal 把 float32 次正规数冲成 0，torch.compile 时 inductor 可能融合乘加，所以那两条路只按容差比）。PyTorch 和 C、JS 之间的差别来自求和顺序，照样只按容差比（T3）。
- 三种模式里 rswiglu 的门（qswiglu 一样，存储点模式用 qsilu.py 的 `qswiglu_f32_exact`，包成 `model.qswiglu_f32_exact(u, h)`）：float32 训练 = rsilu 库的 float32 后端（上一条）；`model.double()` 的 float64 参照 = double 的 rsilu(a) · c（整个模型都不舍入，是“实数”参照）；float32 存储点模式（`emulate_f32`）= **规范的 float32 门，逐位**：`model.rswiglu_f32_exact(u, h)` 先 a′ = f32(a)、c′ = f32(c)，再按 rsilu_f 的顺序在 float64 里算、每一步后面舍入成 float32（§5.5 的理由，结果不依赖 PyTorch 的 float32 核怎么算）。所以存储点模式和 JS 的差别仍然只来自 double 求和的顺序（PyTorch 的 float64 matmul / sum 按 BLAS 的分块和线程数求和，可能偶尔翻转一次 float32 舍入）。T3 报告不同的个数（实测 0），不当通过条件；门本身的逐位相同由 T10 a 保证。

### 5.7 为什么 C = JS

- IEEE 的基本运算和 sqrt 是确定的；
- crexp 是正确舍入的，结果唯一；
- rsilu 的 C 和 JS 按同一顺序算，库里测过逐位相同（double 版和 float32 版都是；JS 的 float32 版靠 fround 精确模拟，§5.5）；
- rtanh（1.6.0，MLP 的 tanh）的 C 和 JS 也按同一顺序算（只有绝对值、乘、加、除、比较和选择；乘、加、除各舍入一次），rtanh 库里测过逐位相同；
- double 转 float 两边都是就近舍入；
- 两边的运算序列一样，所以每个数都一样。

它不依赖 Node 或 V8 的版本、libm、CPU 型号（NEON 和可移植 C 一样），也不依赖 C 的编译选项，只要是允许的选项（§5.4）。前提：默认舍入模式，没有 FTZ、DAZ，没用禁用的编译选项。这些都由 C 的自检查（次正规数、内核探针）。【R2】

---

## 6. API

### 6.1 PyTorch（`train/python/nnx_tfm/`）【第 3 步按实现改写】

```python
import sys; sys.path.insert(0, "train/python")    # 从仓库根目录算；别处用它的绝对路径
import nnx_tfm as nt          # 不 import torch；用到 TfmModel 等时才 import（转换器、校验只要 numpy）

cfg = nt.load_config(obj_or_text_or_path)    # 架构配置（weights 可有可无）→ 规范形式（补了默认值，按 §2.5 校验）
model = nt.TfmModel(cfg, dropout=0.0, attn_dropout=0.0, rsilu_backend="auto", device=None, dtype=None,
                    block_backend=None, metal_tuning=None, norm=None, norm_bias=None)
#   nn.Module，float32；默认 FFN 是 qswiglu（1.2.0 起；rsilu_backend 也管 qsilu）；归一化由配置的 norm 块定（1.5.0；norm、norm_bias 见下）；
#   block_backend：None（不给）= nt.DEFAULT_BLOCK_BACKEND[归一化]，或者明写 "torch" | "metal" | "auto"（见下，DESIGN-metal.md §2.1）
nt.DEFAULT_FFN_KIND, nt.FFN_KINDS                    # "qswiglu"、("relu", "swiglu", "rswiglu", "qswiglu")：从 spec/schema.json 读的（= spec.DEFAULT_FFN_KIND）
nt.DEFAULT_MLP_ACT, nt.MLP_ACTS                      # "relu"、("relu", "rsilu", "qsilu", "tanh")（1.4.0；tanh 1.6.0；= spec.DEFAULT_MLP_ACT、spec.MLP_ACTS）
nt.DEFAULT_NORM_KIND, nt.NORM_KINDS, nt.NORM_BIAS_DEFAULT   # "layernorm"、("layernorm", "rmsnorm")、{"layernorm": True, "rmsnorm": False}（1.5.0；从 schema 读）
nt.DEFAULT_BLOCK_BACKEND                             # {"layernorm": "auto", "rmsnorm": "auto"}（1.5.0）
model.block_backend_info()            # block 的后端：最近一次规划的结果 {requested, used: "metal" | "torch", reason, …}（DESIGN-metal.md §2.1）
model.metal_prepare(B, C, K, train=True)   # 可选，eager：先规划 Metal（torch.compile 之前调；fit 的 metal_shape 就是调它）
m3 = nt.model_from_config(cfg, **kw)  # 按配置的 kind 建 TfmModel 或 MlpModel
mlp = nt.MlpModel(cfg_mlp, rsilu_backend="auto")     # act 是 relu、rsilu、qsilu 或 tanh（1.6.0）；mlp.activation(s) 是隐藏层的激活
out = model(x_ctx, x_cand)            # x_ctx [B, ≥ctxDim]；x_cand [B, K, ≥candDim] 或 None
out.cand, out.ctx                     # [B, K, nCand] / [B, nCtx]（没有的为 None）
cache = model.context_cache(x_ctx)    # dict(k=[L × [B, H, C, dh]], v=…, m, u, ctx)；forward 就是这两步
y = model.cand_from_cache(cache, x_cand)

info = nt.export(model, "dir/name.json", meta=None, app=None, name=None, embed=False, overwrite=False)
#   写 name.json + name.bin（embed=True 时 base64 内嵌）；写完读回来逐位核对；返回 {json, bin, sha256, modelId, params, bytes}
#   overwrite=False：写任何文件之前先查全部目标（.json，不内嵌时还有 .bin），有一个已存在就报 FileExistsError，目录不变（T22）；
#   每个文件各自原子地替换，两个文件合起来不是：覆盖时在 .bin 和 .json 之间中断，会留下旧 .json 配新 .bin，三边读时报 E_CHECKSUM（不核对时除外）
model2 = nt.load("dir/name.json")     # 不用 pickle：只读 JSON 和原始 float32；eval 模式
c, tensors, info = nt.read_model("dir/name.json")    # 不要 torch：规范配置 + {张量名: numpy float32} + {sha256, modelId, …}
#   allow_old_rswiglu=True：不查 1.1.0 的“旧 rswiglu 文件”规则（§2.7），只为重新导出
nt.write_model(config, tensors, "dir/name.json")     # 唯一写模型文件的函数（导出器和转换器都用它）；1.1.0 起写 meta.producer = "nnx-tfm <版本>"；总是明写 ffn.kind
nt.__version__                                       # "1.7.0"（= spec.VERSION）
groups = nt.param_groups(model, weight_decay=0.05)   # AdamW 参数组：二维以上衰减（含类型向量、pool_weight），一维不衰减
mlp = nt.MlpModel(cfg_mlp); y = mlp(x)

model.double(); model.emulate_f32 = True    # 测试用的“float32 存储点”参照（§5.6；rswiglu 的门是规范的 float32 门，逐位）
hid = nt.model.rswiglu_f32_exact(u, h)      # 那个门本身：u = [a | c]（最后一维 2h），float64 → float32 的值
hid = nt.model.qswiglu_f32_exact(u, h)      # qswiglu 的（1.2.0）
RT = nt.rtanh_module()                       # rtanh 库（1.6.0，MLP 的 tanh）：RT.rtanh_torch(x) 是 float64 张量的 RTanh（§5.6）
```

- 一批是 B 个上下文 × 每个 K 个候选。上下文 token 每个样本算一次，候选在 [B, K] 这一维上并行。候选之间互不影响，所以 K 不等长时，补齐的行只需在损失里屏蔽，forward 不用掩码。
- 投影：同一个投影的全部部分一次 gather + 一个 matmul，再按 (token, 部分) 放回去；token = 第 0 部分 + 类型向量，再逐个加后面的部分（float32 存储点模式下每步舍入，同 §5.2 (2)）。
- 初始化：线性层用 PyTorch 默认，类型向量 N(0, 0.02²)，pool_weight 均匀分布 ±1/√d，LayerNorm 的 gain 为 1、bias 为 0；RMSNorm（1.5.0）的 weight 为 1、bias（有的话）为 0，不抽随机数（所以同样的随机数下，其余参数和 LayerNorm 模型的一样）。随机种子由调用方设。
- PyTorch 的 block（`block_backend="torch"`）在 MPS 上（rswiglu、qswiglu 自动用 rsilu 库的 Metal 核）和 torch.compile(fullgraph=True) 下都测过（T3、T9：每种 FFN；1.5.0 起这些 MPS 测试明写 `"torch"`）。MPS 上默认的 Metal block 见下面“block 的后端”。dropout（残差和注意力权重）只在训练时用，格式里没有。
- 投影放在 ModuleList 里，所以 state_dict 的键不等于张量名。`model.tensor_dict()` 给出 §2.6 名字和顺序的张量字典，导出器只用它；`model.load_tensors(dict)` 反过来。
- 用到 RSiLU 的模型按路径载入 `common/rsilu/python/rsilu.py`（模块名 `rsilu`，已经导入过就用现成的），载入时临时关掉字节码写入：`common/rsilu` 是只读的依赖，不在那里留 `__pycache__`。【R7】act 是 tanh 的 MlpModel（1.6.0）同样按路径载入 `common/rtanh/python/rtanh.py`（模块名 `rtanh`），也临时关掉字节码写入。
- **归一化（1.5.0）：** 配置的 `norm` 块决定建 LayerNorm 还是 RMSNorm：`TfmModel(cfg)`、`model_from_config`、`load` 都照它（rmsnorm 的模块是 `nt.model.RMSNorm`，`F.rms_norm` 加可选的 bias；导出、读入 RMS 模型和 LayerNorm 的一样，张量名 `ln1`、`ln2`、`lnf` 共用，§2.6）。`model.config` 是规范形式，含 norm 块。关键字 `norm`、`norm_bias` 留着，要和配置一致，不一致抛 ValueError（`load` 时报 NnxError E_ARG；`load` 只认文件，没有下面的例外）。**1.4.0 的关键字路线照旧**（2026-11-22 定的：保留，行为和 1.4.0 完全一样）：配置的 norm 块里没有 `bias`、`kind` 没写或者是 `"layernorm"` 时（`eps` 写不写都一样，所以 LayerNorm 的规范配置也算），关键字 `norm="rmsnorm"`（可加 `norm_bias`）照 1.4.0 建 RMS 模型；这条路线上的 `model.config` 保留 1.4.0 的 norm 块写法（`kind`、`eps`、`bias` 都写出，bias 关时也写），不是规范形式，所以要算身份文本、modelId 时，用 `io.validate_arch(model.config)[0]` 或导出的文件的配置，不要直接拿 `model.config`。另一个照旧的地方：在 LayerNorm 配置上走旧关键字路线建的 RMS 模型，`model.load_tensors` 照 1.4.0 读 LayerNorm 的张量，不报错。
- **RMSNorm 的额外状态：** state_dict 里每个 RMSNorm 多一个 `_extra_state`（int64 的 [rmsnorm 的序号, bias 开没开]）；严格的 `load_state_dict` 拒绝别的归一化、别的 bias 设置的状态（消息 “RMSNorm.load_state_dict”），只比值，float32、float64 的副本照样能读。**在 MPS 上先挪到 CPU 再转换类型**（1.5.0 修正了第 2b 步的 `set_extra_state`，见变更记录）：torch 2.13 在 MPS 上，int64 张量 x 的 `x.to("cpu", torch.float64)` 返回的是把整数的位当成 float64 读出来的值（[1, 0] → [5e-324, 0.0]）；`x.to("cpu", torch.float32)` 值是对的，却把 float32 的位写进了 x 自己的 MPS 缓冲区；`x.to("cpu").to(…)`、`x.cpu().double()` 是对的，在 MPS 上就地转换没被这样碰过的 int64 张量也是对的；float32 的 MPS 张量 `x.to("cpu", torch.float64)` 抛 TypeError（MPS 没有 float64）。库里没有别的一步转换会碰到 MPS 上的 int64 张量。
- **block 的后端（1.5.0；DESIGN-metal.md）：** 明写的 `"torch"`（PyTorch 的 block，`forward` 和 1.4.0 一样）、`"metal"`（一定走 Metal，做不到时抛 E_UNSUPPORTED）、`"auto"`（能走 Metal 就走，不能就退回，每种原因警告一次）和 1.4.0 一样。**不给 `block_backend`（默认）** 时取 `DEFAULT_BLOCK_BACKEND[归一化]`，两种归一化都是 `"auto"`，和明写的 `"auto"` 有三点不同：(a) 参数全部落到 MPS 上时马上注册（用 `device="mps"` 构造时，或 `model.to("mps")` 这类整个模型的移动里），从不在 `forward` 里注册（fit 用 fullgraph 编译，注册在图里会断图）；(b) 退回 PyTorch 时不发警告，原因写在 `block_backend_info()` 里，它的 `requested` 是 `"default"`，另有键 `"default"`（这一种归一化的表项）；(c) 反序列化（`torch.load` 整个模型、`copy.deepcopy`）以后按存下的参数重新注册（本进程里注册过的副本沿用原来的注册）。`NNX_METAL_TUNING`、`NNX_METAL_DISABLE` 在注册时读。不在 MPS 上时默认模型就是 PyTorch 的 block（CPU 上输出、梯度和 `"torch"` 逐位相同，不发警告，不 import `nnx_tfm.metal`；T19）。**一部分一部分挪到 MPS 的模型要整个再移一次**（`model.to("mps")`）：子模块的移动、`load_state_dict(…, assign=True)` 默认看不到，这时 `block_backend_info()` 的原因是 “not registered: every parameter is on MPS but the model was not moved as a whole …”；注册本身抛了错（比如 `NNX_METAL_TUNING` 写错）时原因是 “not registered: the registration raised …”，改好以后再 `model.to("mps")` 一次。
- **整个模型的 pickle（1.5.1）：** 模型的门的库只由 `_load_gate(kind)` 载入（rswiglu / rsilu → `rsilu_module()`，qswiglu / qsilu → `qsilu_module()`，tanh（1.6.0，MLP 的激活）→ `rtanh_module()`，relu、swiglu 什么也不载入），调它的是两个构造和两个 `__setstate__`：反序列化（`torch.load` 带不带 `weights_only`、pickle、`copy.deepcopy` / `copy.copy`、spawn）走的是 `__setstate__`，不走构造。`TfmModel.__setstate__` 先 `super().__setstate__`，再载入门，再按上一条重新注册默认的后端；`MlpModel.__setstate__`（1.5.1 新加）先 `super().__setstate__` 再载入门。PyTorch 路径的前向只读全局变量 `_QS`、`_RS`、`_TS`（1.6.0），从不载入（Metal 路径第一次规划一种形状时 train/python/nnx_tfm/metal/gen.py 调 `qsilu_module()` / `rsilu_module()` 取门的源码，这时库已经载入，直接返回；载入在 fullgraph 编译的图里过不去：dynamo 进不了 `_GATE_LOCK`（RLock）的 `with`，没有锁的 1.5.0 停在 `importlib` 的 `spec_from_file_location`）。门的库坏了或找不到时反序列化当场报错，和构造一样。第一次载入持有一把锁（`_GATE_LOCK`，一把 RLock 管所有门的库：rsilu、qsilu，1.6.0 起还有 rtanh）：几个线程同时构造或反序列化门模型时，库文件只执行一次（执行抛了错时，下一次载入重新执行；别的线程正在执行时 fork 的子进程里也重新执行），别的线程等它执行完、核对完才拿到模块；到 1.5.0 为止没有这把锁，同时载入会拿到执行了一半的模块（载入或第一次前向时 AttributeError）、可能把库执行两次、弄乱 `sys.dont_write_bytecode`（T20 的 threads 部分）。同一个线程的重入（2026-11-26 起，库版本不变）：库执行的那几毫秒里，执行它的线程自己又来载入同一个库（信号处理函数、trace / profile 函数、终结器里构造或读门模型、调载入函数），RLock 让它进去，它报 NnxError E_STATE（“loaded again by the thread that is executing it”），不拿执行了一半的模块，`_QS` / `_RS` / `_TS` 不变；这个错从信号处理函数或 trace 函数里抛出去时，外面那次载入也失败，下一次载入从头来，被吞掉时外面那次载入照常做完。在那里载入另一个库是普通的第一次载入。2026-11-26 以前（1.5.1 的第一版和更早的版本）它拿到执行了一半的模块，库的常数已经设好时还把它发布出去（这时别的线程走快路径也会拿到；外面的执行随后抛错时它就一直留在 `_QS` / `_RS` 里），常数还没设好时报 AttributeError。换成普通的 Lock 会卡死。正在执行的载入记在 `_LOADING` 里（库名 → 模块、执行之前的 `sys.dont_write_bytecode`、执行它的线程；执行之前写，清理的 finally 一开头就去掉（在恢复标志之前），抛错时也一样），重入的检查和下面 fork 的修复都看它。fork 出来的子进程换一把新锁（`os.register_at_fork`，1.5.1），别的线程正拿着锁时 fork 也不会让子进程卡住。别的线程正在执行门的库时 fork（2026-11-26 起）：子进程把那个执行了一半的库从 `sys.modules` 里去掉，第一次载入时重新执行（自定义算子和 register_vmap 的规则在子进程里再定义一次，torch 2.13 上可以，T20 的 forkmid 在它们之后也按住、fork 一次），`sys.dont_write_bytecode` 回到最外面那次执行之前的值；fork 的线程自己正在执行的（从它自己的 trace 函数里 fork）在子进程里接着执行，不去掉。2026-11-26 以前（1.5.1 的第一版和更早的版本）子进程里的库只执行了一半，多半用不了（读模型或第一次前向时报错；fork 落在库的最后一个语句之前时可能能用，但模块缺最后的定义），标志一直是 True。
  reload（2026-11-26 起）：门的状态（`_QS`、`_RS`、`_TS`（1.6.0）、`_GATE_LOCK`、`_LOADING`、注册过 at-fork 钩子的模块命名空间）放在包上的持有者 `nnx_tfm._model_gate_state` 里。`importlib.reload(nnx_tfm.model)` 在同一个命名空间里重新执行 model.py，IPython 的 %autoreload（它的 superreload）先把这个命名空间清空再 reload，持有者在包上，两种都碰不到：reload 以前建的门模型前向照常，reload 时别的线程正在载入也还是同一把锁，每个模块的命名空间只注册一个 at-fork 钩子（注册的函数按名字找换锁的函数，reload 以后跑的是新的）。模块里的这几个名字只在命名空间里还没有时才从持有者取，普通的 reload 不写它们，不会把另一个线程刚发布的模块盖回 None。另外 import 一份新的 `nnx_tfm.model`（先去掉 `sys.modules` 里的那一项）时两份共用持有者，各注册自己的钩子；fork 的子进程里第一个跑的钩子换新锁（按子进程的 pid 记在持有者里），别的钩子用同一把，所以每一份都在同一把新锁上。2026-11-26 以前 reload 把 `_QS`、`_RS` 设回 None（以前建的门模型的前向 AttributeError，直到下一次载入），1.5.1 的第一版还每次换一把锁、多注册一个钩子。reload 以后类是新的，以前的实例 pickle 报 PicklingError（reload 本身的事，不管）。也不管的：包 `nnx_tfm` 自己被清空命名空间（superreload `nnx_tfm/__init__.py`）时持有者丢了：model 模块照常用它手上的状态；下一次执行 model.py（reload 它）另起一个持有者、多注册一个钩子，superreload 它时 `_QS`、`_RS`、`_TS` 回到 None、换一把锁，和 1.5.1 的第一版每次 reload 一样；另一个线程第一次执行门的库时 superreload `nnx_tfm.model`：那次载入可能报 NameError（模块的名字正被清空）、`sys.dont_write_bytecode` 可能留在 True，记录照样去掉，下一次载入照常；落在 `_import_by_path` 的清理（它的 except 和 finally）里的异步异常（KeyboardInterrupt），在几微秒内先后来两个时、在库自己的执行抛了错之后来一个时、在有 Python 写的 trace 函数、profile 函数或 sys.monitoring 回调跟着这一帧（调试器、覆盖率工具、profile 模块）而来一个时，可能留下执行了一半的模块，可能留下一条过时的 `_LOADING` 记录（这个进程以后每次载入这个库都报 E_STATE），也可能让 `sys.dont_write_bytecode` 一直是 True（哪一种看情况）；另一个线程在 `_import_by_path` 的清理里去掉记录之后、恢复标志之前 fork：子进程的 `sys.dont_write_bytecode` 一直是 True（只是不写字节码；没抛错时模块是完整的，抛了错时已经从 `sys.modules` 去掉）；执行门的库的线程自己（从它自己的 trace 函数里）fork 出来的子进程里，这次执行结束以前任何线程来载入这个库都报同样的 E_STATE；别的代码自己放进 `sys.modules` 的库模块。公开的 `qswiglu_f32_exact` / `rswiglu_f32_exact` 先载入自己的库（所以没建过模型的进程里也能直接调；torch.compile 里第一次调用在锁那里断图、在图外载入，fullgraph 编译前则要先在图外载入一次，例如调一次 `qsilu_module()` / `rsilu_module()`），存储点模式的前向调不载入的私有版本 `_qswiglu_f32_exact` / `_rswiglu_f32_exact`。`weights_only=True` 读整个模型要的 safe_globals：`TfmModel`、`_Block`、`RMSNorm`、`MlpModel` 和 torch 的 `ModuleList`、`Dropout`、`Linear`、`LayerNorm`（T20 用 `torch.serialization.get_unsafe_globals_in_checkpoint` 核对过它的文件只要这些；`metal_tuning` 给了 `Tuning` 对象的模型另要 `nnx_tfm.metal.config` 里的 `Tuning` 和它的子 dataclass；不确定时用 `get_unsafe_globals_in_checkpoint(f)` 查）。明写 `"auto"` / `"metal"` 的模型的注册只在构造的进程里有效，新进程里前向报 E_STATE（DESIGN-metal.md §2.1）。
- **默认值实测覆盖到哪里：** 实测的是配置 P（DESIGN-metal.md §9 的测速配置）的训练步：batch 1024 由速度闸门（最终的树上，编译的 PyTorch 一步的时间 ÷ Metal 一步的时间：LayerNorm 2.10，RMSNorm 1.74）和训练 A/B（两种归一化的训练曲线都和 PyTorch 的一致，另有每步时间的比），batch 64 到 2048 由批量扫描（每个 batch 都是 Metal 快；DESIGN-metal.md §9.2、§9.4）。没测过的：别的配置、推理、别的机器和电源模式、动态形状的 compile。和 PyTorch 的结果差舍入（不逐位相同）；进程里第一次遇到新的候选宽度（n_max = pad8(C + K)）时要编一个 Metal 库；二阶导不在 Metal 的范围内（要用就明写 `block_backend="torch"`）。

### 6.2 JS（`infer/js/tfm.js`）【第 3 步按实现改写】

```js
const NNX = require('…/infer/js/tfm.js');   // Node：自己 require ../exp/js/crexp.js、../../common/rsilu/js/rsilu.js、../../common/rsilu/js/qsilu.js、../../common/rtanh/js/rtanh.js（1.6.0）、./sha256.js
// 浏览器：先载 crexp.js、rsilu.js、qsilu.js、rtanh.js、sha256.js（或 infer/build/nnx-tfm.bundle.js，infer/tools/bundle.js 生成），然后用 globalThis.NNXTfm

const m = NNX.load(config, weights, { verify: true, trace: false });
//   config：对象、JSON 文本或 UTF-8 字节；weights：bin 的 ArrayBuffer / Uint8Array（weights.file 时必需；weights.base64 时不传）
//   同步；做完 §2.5、§4.3 的全部核对；verify: false 只跳过 sha256。模型持有权重的私有副本（载入后不可变）
NNX.loadFile(jsonPath, opts);   // 只在 Node：读 JSON 和同目录的 bin
m.info;     // { kind, d, layers, heads, headDim, ffn, typeEmbedding, eps, norm, ctxTokens, ctxDim, candDim, nCand, pooled, nCtx, cacheBytes,
            //   sha256, modelId, params, bytes }（MLP：kind, inputs, hidden, act, bias, nOut, …）；norm = { kind: 'layernorm' | 'rmsnorm', bias }（1.5.0）
m.config;   // 规范配置

// transformer
const c = m.context(x, reuse);   // x：Float32Array，长度 ≥ ctxDim（多的不读）；reuse：可选，传这个模型的旧 Context 复用内存
c.out;  c.u;  c.K[l];  c.V[l];   // 上下文头输出（或 null）、u（Float64Array，pooled 时）、每层的 K、V（Float32Array C·H·dh）
const y = m.cand(c, xk, out);    // xk：Float32Array，长度 ≥ candDim → Float32Array(nCand)
const Y = m.candBatch(c, X, K, { stride, offset, out });   // K 行，行距 stride（默认 candDim）→ Float32Array(K·nCand)；和逐个 cand 逐位相同

// MLP
const y2 = m.forward(x, out, rows);   // rows：只算这些输出行；没列出的行不写（新建的 out 是 0）；rows = [] 时一行不写
const Y2 = m.forwardBatch(X, K, { stride, offset, out, rows });   // K 行（第 k 行从 offset + k·stride 起，stride 默认 nIn）→ Float32Array(K·nOut)；
                                      // 每行和 forward 逐位相同；rows 同上（每行只写列出的输出）。transformer 调它：E_STATE

NNX.NnxError;            // .code（'E_SCHEMA' 等，§6.5）、.path、.message
NNX.validate(config);    // → 规范形式（补了默认值）；不对就抛 NnxError
NNX.selfTest();          // 0 = 通过：crexp 自检、crsqrt、内置金标准模型（第一次 load 时自动跑一次）
NNX.identityText(c), NNX.modelIdOf(c, binSha)   // §4.4
NNX.buildModel(config, tensors, { embed })      // 测试、工具用：张量（Map 或对象，名字 → Float32Array）→ { config, bin, json, modelId }

// 测试用：load(…, { trace: true | 'list' }) 的模型：c.trace（BigInt）；cand 之后 m.lastTrace；candBatch 之后 m.lastTraces（每个候选一个）；
// MLP forward 之后 m.lastTrace；forwardBatch 之后 m.lastTraces（每行一个）；'list' 时另有 c.traceList / m.lastTraceList（[id, bits] 的 BigInt 对，计算顺序）
// 测试用：NNX._stats().mlp（MLP 各条路走了几次：sparse、dense、fix0、union、rows）；load 的 `{ [NNX._allowNonFinite]: true }`（一个 Symbol，纯数据做的选项对象带不了它；字符串键 "_allowNonFinite" 不起作用）让 MLP 模型带 NaN / Inf 权重载入（T12）。只给测试，生产代码不许用：C、Node、Python 总是拒绝这种文件（§4.3 第 6 步）
```

- 模型载入以后不可变。每个模型自带临时缓冲区（同一线程里的调用是串行的）；Context 自己带 K、V、u、m、out。
- Context 不是这个模型的，报 E_STATE；transformer 调 forward、MLP 调 context / cand、没有候选头的模型调 cand：E_STATE。参数类型或长度不对：E_ARG。
- **数组重叠**【R8】：输出（`out`、`opts.out`）可以和输入（x、xk、X、rows）共用内存（forwardBatch 的 X 和 out 重叠时也先拷 X），比如单层 MLP 原地算 `m.forward(x, x)`。重叠时先把要用的输入拷一份，结果和不重叠时一样（C 先把整层算进 double 缓冲区再写出，本来就是这个结果）。输出和这个 Context 的 K、V、u 重叠报 E_ARG：候选边算边读它们，JS 一个一个算、C 8 个一块算，结果会不一样。context 的 x 和复用的 Context 重叠不用拷：JS 在写任何输出之前已经读完 x（原生 Context 的缓存开头有一个头，C 先写它，所以 NativeModel 这时先拷 x，§6.4）。“重叠”指两个 typed array 用同一个 ArrayBuffer（或 SharedArrayBuffer 对象），字节区间有交集。
- 依赖：Node 里 require 上面五个文件；浏览器里用全局的 CRExp、RSiLU、QSiLU、RTanh、NNXSha256（1.2.0 起 qsilu.js 是必需的，1.6.0 起 rtanh.js 也是，只用 relu 也一样；少了哪个，tfm.js 载入时就抛错）。字段表和金标准都嵌在 tfm.js 里（`infer/tools/embed-schema.js`、`tools/make-golden.js` 生成，测试核对和 `spec/` 里的一样）。

### 6.3 C（`infer/c/nnx_tfm.h`）【第 4 步按实现改写】

```c
typedef struct nnx_config nnx_config;   /* 解析、校验过的配置（堆上；留着整棵 JSON，含 meta、app） */
typedef struct nnx_model  nnx_model;    /* 打包好的模型：不可变，多线程只读共享 */
typedef struct nnx_ws     nnx_ws;       /* 工作区：每个线程一个 */
typedef struct { int code; char path[160]; char msg[256]; } nnx_error;   /* path 的写法同 JS、Python */
typedef struct {
  int kind;                                              /* NNX_KIND_TFM / NNX_KIND_MLP */
  int d, layers, heads, head_dim, ffn_kind, ffn_hidden, ffn_bias, attn_bias, type_embedding;
  int ctx_tokens, ctx_dim, cand_dim, n_cand, n_ctx, has_cand, pooled;  double eps;
  int mlp_in, mlp_out, mlp_layers, mlp_act, mlp_bias;    /* MLP；mlp_act：NNX_ACT_RELU 0、RSILU 1、QSILU 2（1.4.0）、TANH 3（1.6.0） */
  size_t params, bytes, cache_bytes, ws_bytes, packed_bytes;
  char sha256[65], model_id[65];                         /* model_id：§4.4【F10】 */
  int norm_kind, norm_bias;                              /* 1.5.0，加在最后（前面成员的偏移不变）：NNX_NORM_LAYERNORM 0、RMSNORM 1；bias 1 = 有（layernorm 总有） */
} nnx_info;

/* 载入：解析 → 打包。打包可以放进调用方给的内存（Node 扩展用 JS ArrayBuffer），也可以自己 malloc。失败时 *out = NULL */
int  nnx_parse(const char *json, size_t len, nnx_config **out, nnx_error *err);      /* §2.5 第 0–3 层，补默认值 */
void nnx_config_free(nnx_config *cfg);
int  nnx_packed_size(const nnx_config *cfg, unsigned flags, size_t *bytes);           /* flags：NNX_PACK_WS = 顺带放一个工作区；NNX_PACK_NOVERIFY = 只跳过 sha256 */
int  nnx_pack(const nnx_config *cfg, const void *bin, size_t bin_len, unsigned flags,
              void *mem, size_t mem_len, nnx_model **out, nnx_error *err);           /* mem 16 字节对齐；§4.3 的核对；之后 cfg、bin 都可以释放 */
int  nnx_load(const char *json, size_t json_len, const void *bin, size_t bin_len, nnx_model **out, nnx_error *err);
int  nnx_load_file(const char *json_path, nnx_model **out, nnx_error *err);          /* bin = 同目录的 weights.file，或内嵌的 base64 */
void nnx_model_free(nnx_model *m);                                                   /* 只给 nnx_load / nnx_load_file 得到的模型 */
const nnx_info *nnx_model_info(const nnx_model *m);
nnx_model *nnx_model_at(void *mem, size_t len);   /* mem 处打包的模型（核对 magic、自指针、长度），不是就 NULL（Node 扩展的句柄检查） */

/* 工作区 */
size_t  nnx_ws_size(const nnx_model *m);
nnx_ws *nnx_ws_init(const nnx_model *m, void *mem, size_t len);   /* mem 16 字节对齐；不合要求返回 NULL */
nnx_ws *nnx_ws_default(const nnx_model *m);                       /* NNX_PACK_WS 时打包进去的那个（单线程用） */

/* 运行：不分配内存、不开线程、没有全局可变状态。ws == NULL 用默认工作区；别的模型的工作区：NNX_E_STATE */
size_t nnx_cache_size(const nnx_model *m);    /* 字节；没有候选头的模型是 0 */
int nnx_context(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, void *cache, size_t cache_len, float *ctx_out /* 可以是 NULL */);
int nnx_cand(const nnx_model *m, nnx_ws *ws, const void *cache, size_t cache_len, const float *X, size_t K, size_t stride, float *Y);   /* Y：K × n_cand */
int nnx_mlp(const nnx_model *m, nnx_ws *ws, const float *x, size_t x_len, float *y, const int32_t *rows /* 可以是 NULL */, size_t n_rows);
int nnx_mlp_batch(const nnx_model *m, nnx_ws *ws, const float *X, size_t K, size_t stride, float *Y, const int32_t *rows, size_t n_rows);
    /* K 行 X[k·stride ..]（stride ≥ mlp_in）→ Y[k·mlp_out ..]（rows 同 nnx_mlp，每行只写列出的输出）；每行和 nnx_mlp 逐位相同。
       4 行一块（各行非零输入重合得够多时每个权重一块只读一次），§5.4 f。X（[X, X + (K−1)·stride + mlp_in)）不许和 Y（[Y, Y + K·mlp_out)）
       重叠（一块的输出在下一块的输入读之前写）：E_ARG；rows 不许和 Y 重叠。K < 1、stride < mlp_in、X 或 Y 是 NULL、长度在 size_t 里溢出：E_ARG */

int nnx_selftest(void);             /* 0 = 通过：crexp 自检、rsilu 系数（double 和 float32）、qsilu 常数、rtanh 常数（1.6.0）、sqrt、没有 FTZ / DAZ、内核探针（R2）、spec/golden 的 10 个金标准模型（1.6.0 起；输出按 sha256 比） */
const char *nnx_strerror(int code); /* "E_FORMAT" …（0 是 "OK"） */
const char *nnx_version(void);      /* "1.7.0" */
int nnx_build_flags(void);          /* 第 0 位 NEON，第 1 位 trace 构建，第 8–15 位 NNX_TEST_BREAK */

/* 测试用：规范形式 / 身份文本（紧凑 JSON，键序同字段表，数写成能读回同一个 double 的文本，非 ASCII 写 \u 转义）；返回需要的长度 */
size_t nnx_config_canonical(const nnx_config *cfg, char *buf, size_t len);
size_t nnx_config_identity(const nnx_config *cfg, char *buf, size_t len);
/* 测试用：读缓存。what = NNX_CACHE_HDR（4 个 uint64）、NNX_CACHE_U（n_cand 个 double）、NNX_CACHE_K / NNX_CACHE_V（第 layer 层，C·H·dh 个 float） */
int nnx_cache_read(const nnx_model *m, const void *cache, size_t cache_len, int what, int layer, void *out, size_t out_len);
/* 测试用，只在 -DNNX_TRACE 的构建里有效（别的构建返回 −1 / NNX_E_STATE）：上一次调用的 trace（context、MLP 一个，cand 每个候选一个），
   nnx_mlp_batch 每行一个；返回个数；trace_list 另把每一项 (id, bits) 按计算顺序记进 buf（最多 cap 对） */
long nnx_ws_trace(const nnx_ws *ws, uint64_t *out, size_t n);
int  nnx_ws_trace_list(nnx_ws *ws, uint64_t *buf, size_t cap);
long nnx_ws_trace_list_len(const nnx_ws *ws);
```

- **缓存：** 调用方给内存（`nnx_cache_size` 字节，8 字节对齐）。开头 32 字节是头：magic、modelId 的前 8 字节（§4.4）、len、cap；后面是 u（double，pooled 时 n_cand 个）和每层的 K、V（float32，各 C·H·dh 个，按 token 排）。拿别的模型的缓存来用会报 NNX_E_STATE，光是长度够还不行。【F10】`nnx_context` 一开始先把头标成无效（len = 0），全部算完才写 len = C；`nnx_cand` 核对 magic、modelId 和 len == C，不对报 NNX_E_STATE。所以 context 中途失败（E_ARG 等）留下的缓存不会被当成有效（T5 的 apitest 核对）。没有候选头的模型不用缓存（可以传 NULL）。
- **C 读 JSON：** 自己写的严格 JSON 解析器（RFC 8259，`infer/c/nnx_json.c`）。【F9】数字先按 RFC 8259 的数字语法检查（不收 inf、nan、十六进制、前导空白），再用 `strtod_l` 加 C locale 转换（macOS 用 xlocale 的 `strtod_l`，glibc 用 `newlocale(LC_NUMERIC_MASK, "C", 0)`），每次解析新建、用完释放，不受调用方 `setlocale` 的影响；写数时用 `uselocale`（线程局部）。嵌套深度 ≤ 64，文本 ≤ 512 MiB，非法 UTF-8、BOM 报 E_FORMAT；重复键报 E_FORMAT（解码以后比）。字符串解码成 WTF-8（`\u` 转义出来的单独代理项保留，同 JS、Python）。`meta`、`app` 照样保留（第 4 步改）。
- **校验：** 字段表由 `infer/tools/embed-schema-c.js` 从 `spec/schema.json` 生成 `infer/c/nnx_schema.h`（测试核对是最新的），`infer/c/nnx_spec.c` 按表遍历，顺序、错误码、错误位置都同 Python、JS（T1 三边用例 1.0.0 时 714 个、1.2.0 时 746 个，错误位置也 100% 一样）。
- **编译：** `-O3 -mcpu=native -ffp-contract=off -fno-fast-math -std=c11 -Iinfer/c -Icommon/rsilu/c -Iinfer/exp/c`。`-DNNX_NO_NEON` 是可移植 C，同时关掉 rsilu 和 crexp 的 NEON（qsilu.h、rtanh.h 跟着 rsilu.h 的开关）；结果一样。rtanh.h（1.6.0）不用另加 -I：`infer/c/nnx_internal.h` 先在 include 路径里找它，找不到就按相对路径 `../../common/rtanh/c/rtanh.h` 取。不精确的积后面都有屏障，所以 `-ffp-contract=on / fast`、`-O0`、`-mcpu=apple-m1` 编出来的结果也一样。禁用的选项见 §5.4：能编过的那几个，有 pragma 时结果照样一样。T2 共比 23 种编译：arm64 17 种，Rosetta 里的 x86_64 6 种。
- **自检的内核探针**【R2】：只比金标准模型的 float32 输出，看不出 double 层面的偏差（审查在 -freciprocal-math 下实测：输出 0 个不同，trace 70% 不同）。所以 `nnx_selftest` 另跑 `nnx__kprobe`：生产内核（`ln_rows`、`lin`、`mlp_lin`、`scores`、`self_score`、`att_max`、`att_exp`、`att_out`、`ffn_act`（含 rswiglu、qswiglu 的 float32 门）、`pool_finish`、`rsilu_d` / `rsilu_d2`、`rsilu_f` / `rsilu_f4`、`qsilu_f` / `qsilu_f4`、`qsilu_d` / `qsilu_d2` 和 `mlp_act`（1.4.0）、`rms_rows`（1.5.0）、`rtanh_d` / `rtanh_d2` 和 `mlp_act`（1.6.0））在专门构造的输入上算，它们的 double 中间值（μ、r、LayerNorm 舍入之前的输出、线性层的和、分数、M、p、z、A/z、门控值、S/C、RSiLU、RTanh）和 float 输出（含 rswiglu 的 a′、c′、hid）逐位比。期望值和输入由 `infer/tools/make-probe.js` 用严格的 JS 算出来，写成 `infer/c/nnx_probe.h`（有 `--check`，`infer/node/build.sh` 和 T1c、T2 都核对它是最新的）：13 组 77 个用例、4,713 个值（1.5.0、1.5.1 是 12 组 72 个、4,427 个；1.4.0 是 11 组 60 个、2,479 个；1.3.0 是 10 组 59 个、2,363 个；1.2.0 是 54 个、2,294 个；1.1.0 是 9 组 49 个、2,007 个），跑一次约 0.01 ms（整个 `nnx_selftest` 约 0.2 ms；这两个时间是 1.6.0 以前量的，1.6.0 没有重量）。
  - 1.1.0 的 rswiglu 探针（FFN 组的 5 个用例，h = 15、13、4、3、1：NEON 的 4 路转换、`rswiglu_ff_gate` 的 8 个和 4 个一块、标量尾巴都走到）：a、c 是 double（像真的 ff1 输出），含 ±0、NaN、±Inf、|a| > FLT_MAX（舍入成 ±Inf）、舍入成 ±0 的值、t > 1e6、结果是 float32 次正规数的积、0·Inf，以及正好在 float32 舍入中点上和紧挨着中点的值。生成器另外模拟 7 种错误，每种都必须改变 FFN 组的某个值：1.0.0 的 double 门、float32 Horner 里的融合乘加、乘倒数、max 代替“比较 + 选择”（−0 变 +0）、没有 1e6 的 guard、向 0 截断的 double → float 转换、FTZ。RSILU 组也比 `rsilu_f`、`rsilu_f4`（16 + 22 个输入，同样的 5 种 float32 错误）。
  - 1.2.0 的 qswiglu 探针：自己一组 QSILU（位 9）：FFN 表里 5 个 kind = 3 的用例（同样的 h 和特殊值），加 `qsilu_f`、`qsilu_f4` 在 RSILU 组那 38 个输入上的值。生成器要求这一组**单独**查出同样的 7 种错误（double 门、D·t + 2 融合、乘倒数、max 代替选择、没有 guard、截断转换、FTZ），rswiglu 的 5 个用例也要单独查出（实测每种 3–122 个值）。
  - 1.3.0：MLP 组另比 `nnx_mlp_batch` 的块内核 `mlp_lin_blk`：同样 3 个 MLP 用例，每个复制成 4 行和 3 行（整块和尾块），mode 0（生产的选法；几行相同，所以 1.3.0 时总走并集路径；1.4.0 的速度改动以后 12 个和 3 个输出的两个用例是窄层，mode 0 逐行走 `mlp_lin`，33 个输出的那个照样走块规则、走并集路径。并集扫描、下标表和并集内核另由强制并集那一遍探到）、强制并集路径、强制行路径各算一次，每行都要等于单行的期望值（多 1,008 个值；mode 0 是 1.3.0 的审查加的，原来只有后两种，生产的选法没被探到）。`NNX_TEST_BREAK=8`（不重算 ±0）现在也作用于块内核，探针查出 22 个值。几行相同，查不出并集求错（漏掉一条 lane、一行或尾巴），所以（2026-11-05 审查 L4）三个用例再各算一遍 4 行和 3 行互不相同的块：权重照旧，输入 4 个一组，第 G 组（跨用例连续编号，16 组正好用遍 16 种掩码）在掩码 (7G + 3) mod 16 的 lane 上非零，第 l 条 lane 只在第 (G + l) mod R 行非零；不足 4 个的尾巴第 0 个为 0、后面的非零，也只在一行；三种 mode 的每行都要等于 `mlp_lin` 在这一行上的结果（运行时算的，`mlp_lin` 本身由上面的用例探到）。审查的 8 个扫描、下标表变种（掩码的位、跳过第 1 行或第 0 行、`pop4` / `pos4` 表的一项、下标表尾巴、扫描尾巴只看第 0 行、下标表的起点）NEON 构建的自检现在都失败（10–817 个值），原来只查出 2 个。T12 c、d 照旧另查这类错误。
  - 1.3.0（两行注意力）：NEON 构建在每个 dh = 8 的分数、输出用例和每个 softmax 用例上也跑两行核 `scores2_dh8`、`att_exp2`、`att_out2_dh8`：两行都是这个用例，以及这个用例和一行 NaN 并排（两种位置），这个用例那一行必须等于期望值（另一行是什么都不能影响它）。生成器加了 4 个用例（分数：dh 8、21 个 key（ldk = 22：两个 8 个一组加三对，最后一对带补齐的 key）和 2 个 key；输出：dh 8 带候选自己的项，n = 11 和 3），用自己的种子生成，原来的用例（包括搜出来的那个）逐字不变。再加 1 个不用随机数的分数用例：dh 8、11 个 key，q 全是 +0、key（含候选自己的 key）全是负数，每个积都是 −0，分数必须是 +0（查 -fno-signed-zeros 把 +0 开头折掉，见 §5.4 f）；两行核那一段另用常数 dh = 8 调 `self_score`（同 `att_two`）比候选自己的分数。不加 `NNX_KEEP` 的 +0 屏障时，-fassociative-math -fno-signed-zeros -fno-trapping-math 和 -fapprox-func -fno-signed-zeros 的构建自检报 45 个值（SCORE 组），加了是 0。`NNX_TEST_BREAK=14`、`15` 分别让 SCORE 组 60 个值、ATTOUT 组 28 个值不对；k = 1（p·v 融合）现在也作用于两行核，探针报 28 个（原来 13 个）。
  - 1.4.0 的 QSILUD 组（位 10，MLP 的 qsilu）：RSILU 组的 38 个输入另加 8 个（搜出来的：D·t + 2 融合会改结果的 double，约 40 个里有 1 个）上的 `qsilu_d`、NEON 的 `qsilu_d2`，以及生产的 `mlp_act`（act = qsilu，把这些值当隐藏层的和：全部 n 个（NEON 两两一对）和前 n − 1 个（奇数个，标量尾巴也走到），比 double 的 y 和 float 的 z）。生成器要求这一组**单独**查出 6 种错误：D·t + 2 融合、乘倒数、max 代替选择、没有 guard、a 舍入成 float32、换成 float32 的 QSiLU（= `NNX_TEST_BREAK=16`）（实测每种 2–50 个值）。`NNX_TEST_BREAK=16`、qsilu.h 去掉屏障加 `-ffp-contract=fast`、qsilu.h 里把 D·t + 2 写成 fma 的构建：自检失败，QSILUD 组报了（T14 d）。
  - 1.5.0 的 RMS 组（`NNX_PG_RMS`）：`rms_rows` 在 bias 关和开的用例上，比 ms、r、舍入之前的输出和 float 输出。生成器要求这一组查出别的求和顺序和 float32 的平方和、乘倒数或少了除法、eps 放在 sqrt 外面、不是正确舍入的 sqrt、r = sqrt(1 / z)、r 差 1 ulp、x·(r·w) 和 (x·w)·r、x·r 按 float32 算、融合乘加、bias 关时加 +0、bias 开时没加 bias、减了均值（`infer/c/nnx_probe.h` 开头的说明）。这一组 12 个用例，bias 关和开各 6 个。测试用的入口 `nnx__norm_test`（`nnx_test norm`）：生产的归一化内核在给定的行上算，T18 用它。
  - 1.6.0 的 TANH 组（`NNX_PG_TANH`，位 13，MLP 的 tanh；排在 ALLOC 后面，所以别的组的位都不变，QSILUD 照旧是位 10，T14 核对它）：5 个用例共 143 个输入：34 个特殊值（±0、NaN、±Inf、次正规数、2⁻³⁰ 附近、平方下溢的值、第一次下降处 2.6178217030016602e-08、夹住开始起作用的 17.08–17.74 一带、c 和它的邻居、很大的数），tfm.js 的 `tProbe()` 里那 26 个搜出来的输入（正负交替），[−19.5, 19.5] 里均匀的 48 个，|x| 在 2⁻³⁰ 到 2^4.5 之间对数均匀的 31 个（随机数用生成器里自己的第三个流，原来的用例和数组都不变），以及 ±(c − 10 ulp)、±(c + 17 ulp) 4 个（c 下面和上面离 c 最近的、商（不经 |x| > c 那一支）不是 ±1 的 double，生成器核对这一点）。比 `rtanh_d`、NEON 的 `rtanh_d2`，以及生产的 `mlp_act`（act = tanh，把这些值当隐藏层的和：全部 n 个（NEON 两两一对）和前 n − 1 个（奇数个，标量尾巴也走到），比 double 的 y 和 float 的 z）。生成器要求这一组**单独**查出 59 种错误：P 或 Q 的 Horner 每一步都融合、P 或 Q 改用 Estrin 法、x·(P/Q)、(x·P)·(1/Q)（= `NNX_TEST_BREAK=29`）、没有夹住、丢掉 NaN 的 min / max 夹住、没有 |x| > c 那一支、冲零、系数舍入成 float32、21 个系数各 ±1 ulp、阈值在代码里挪到 19、19.5、c ∓ 2⁻³⁰、c − 11 ulp、c + 17 ulp（`RTANH_C` 不变）；阈值挪在 [c − 10 ulp, c + 16 ulp] 里时每个 double 的结果都不变，生成器核对这样的 4 个阈值不改任何探针值。实测（T21 d）：rtanh.h 的副本里 P 的每一步都融合、Q 的每一步都融合、阈值写成 19、q10 + 1 ulp 的构建，自检都失败（失败数 NEON / 可移植：137 / 102、186 / 139、7 / 5、10 / 8），都报了 TANH 组；`NNX_TEST_BREAK=29` 失败 63 个，只在 TANH 组；去掉屏障加 `-ffp-contract=fast` 的构建（`gate_nobarrier_fast`、`_port`：`-DRSILU_NO_BARRIER` 也去掉 rtanh.h 的屏障）也报了 TANH 组。
  - 测试用的入口 `nnx__mlp_act_test(act, x, n, h, y, z)`（1.4.0，`infer/c/nnx_internal.h`）：生产的 `mlp_act` 在给定的 n 个 double（当隐藏层的和）上按 h 个一行算激活，输出 double 的 y 和 float 的 z。T14 用它（`nnx_test act`）。1.6.0 起也收 tanh（`NNX_ACT_TANH`；别的代码报 NNX_E_ARG），T21 a 用它。
  - 测试用的入口 `nnx__attn_test(dh, n, R, self, Q, K, V, scale, mode, dbg, out)`（`infer/c/nnx_internal.h`）：生产的 `att_head` 在给定的一个头上算 R 行查询（任何值，含 NaN / Inf），mode 0 一行一行，mode 1 照前向的选法（dh = 8 时两行一起）；输出每行的分数、p、M、z、舍入之前的输出和 float 输出。T13 用它（`nnx_test attn`）。
  - 测试用的入口 `nnx__mlp_layer_test(W, b, nin, nout, X, K, mode, Y)`（`infer/c/nnx_internal.h`）：生产的 MLP 层内核（mode 0 单行，1 块内核自己选路，2 强制并集路径，3 强制行路径；4 行一块带尾块）在给定的一层上算 double 的和，权重可以是 NaN / Inf（跳不跳照 `finite` 标志，同载入的模型）。T12 用它（`nnx_test mlplayer`）。
  - 测试用的入口 `nnx__gate_test(kind, …)`（`infer/c/nnx_internal.h`，不是公开接口）：生产的 `ffn_act` 在给定的 (a, c) 对上算一个 rswiglu 或 qswiglu 门，T10、T11 用它（`nnx_test gate … [qswiglu]`）。
  - 输入是构造的：每个和都有“1 后面跟一串 2⁻⁵³”这样的项，按规范的顺序全被吸收，换任何顺序都留下一些；除法的操作数满足 a / b ≠ a · (1 / b)；乘积放在融合以后舍入会变的地方。生成器模拟每种禁止的变换：2、4、8、16 路交错求和，两两求和，倒序，偏置最后加，乘倒数，融合乘加，FMAX 和 max 代替“比较 + 选择”，跳过 0 输入但不重算。每种都必须让对应的探针组至少一个值变了，否则生成失败；结构化的输入漏掉的变换，生成器另外搜一个随机用例补上。
  - 为了看到 double 中间值，`ln_rows`、`att_out`、`pool_finish` 多一个可选的 double 输出参数，正常前向传 NULL（不是 trace，生产构建里也有）。
  - 实测（T2）：能编过的禁用选项在有 pragma 时自检通过、结果逐位相同；去掉 pragma 时 -fassociative-math 有 189 个值不同，-freciprocal-math 223 个，x86_64 的 -ffp-model=fast 356 个，自检都失败（1.1.0 重测：187、223、354 个）。10 种故意改错（`NNX_TEST_BREAK`）里，探针不靠 trace 就查出 7 种（含 1.1.0 加的 k = 10：37 个值不同），另有 1 种由金标准模型查出。1.2.0 加的 k = 11（double 的 QSwiGLU 门）：QSILU 组 35 个值不同。1.5.0 加的 k = 17–28（RMSNorm 的单处错误，都在 `rms_rows` 里）每一种都要让 `nnx_selftest` 在 RMS 组失败（T18 查）。1.6.0 加的 k = 29（tanh 用 y ⊗ (1 ⊘ Q) 代替 y ⊘ Q）：T2 的 tanh 模型上输出一个都没变、trace 变了，`nnx_selftest` 只在 TANH 组失败（63 个值；T2 要求两样都查出）。
- **trace 的写法**【F1】：内核里只许出现 `NNX_TRACE(kind, l, t, i, v)` 这个宏（和 `if (NNX_TRACE_ON)` 语句），生产构建里它展开成空（`((void)0)`，参数不求值）。除了宏定义那一处（`infer/c/nnx_internal.h`），源码里不许有对 `NNX_TRACE` 的预处理判断；`infer/tests/t2_lint.sh` 用 grep 强制，并有一个故意违规的副本做反面对照。trace 构建的编译选项和生产构建完全相同（NEON、`-DNNX_NO_NEON`、`-O0` 各一份），只多一个 `-DNNX_TRACE`。
- **工作区：** MLP 模型的工作区（1.3.0）放 4 行：Y（double）、h0、h1（float）各 4·m_maxo，下标表 5·m_maxi（4 行各自的非零输入 + 并集），并集的输入值 4·m_maxi 个 double（1.4.0 的速度改动：写并集下标表之前，这里先暂存并集扫描的掩码，nin/4 个字节）。transformer 的工作区（1.4.0 的速度改动）：Vh 放一层所有头的 V（C·HD 个 double，原来是一个头的 (C + 1)·dhp 个）。单行调用只用第 0 行。`nnx_ws_size` 因此变大（773-512-512-21 的网络从约 11 KB 到约 73 KB）。`NNX_PACK_WS` 打包进去的默认工作区也一样，所以每个打包的模型（Node 的每个 handle）大约多 62 KB：211 个 Wizard 网络合计约多 13 MB。JS 的 MlpModel 也有 4 行的临时缓冲区（773 宽的模型约 90 KB）。
- **文件：** `infer/c/nnx_tfm.h`（公开接口）、`nnx_internal.h`（内部结构、trace 宏、屏障）、`nnx_json.c`、`nnx_spec.c`（校验、规范形式、张量表、身份）、`nnx_load.c`（§4.3、打包、文件、缓存读）、`nnx_fwd.c`（前向）、`nnx_util.c`（sha256 等）、`nnx_selftest.c`；生成的 `nnx_schema.h`、`nnx_golden.h`（`infer/tools/embed-golden-c.js` 从 `spec/golden/golden.json` 生成）。

### 6.4 Node 扩展（`infer/node/`）【第 4 步按实现改写】

```js
const NN = require('…/infer/node');
// 第一次用时载入 infer/build/nnx_tfm.node：核对 infer/build/BUILD.json 记的 sha256、平台和 Node-API 版本，跑 nnx_selftest，
// 再拿 infer/js/tfm.js 的全部金标准模型（现在 10 个）逐位比（约 10 ms）；不对就 throw
const m = NN.load(config, weights, { verify: true, trace: false });   // 参数同 JS 的 load，返回 NativeModel
NN.loadFile(jsonPath, opts);
// m.info、m.config、m.context(x, reuse)、m.cand(c, xk, out)、m.candBatch(c, X, K, { stride, offset, out })、m.forward(x, out, rows)、
// m.forwardBatch(X, K, { stride, offset, out, rows })：
// 和 JS 的 Model 一样，结果逐位相同（m.info 也有 norm，1.5.0：扩展底层的 info 多了 normKind、normBias，取自 C 的 nnx_info）；错误是 NNX.NnxError（.code、.path）
NN.info;   // { addonSha256, file, node, napi, builtNode, neon, trace, built, selftestMs }
```

- 扩展导出的底层函数（handle 是 pack 返回的 ArrayBuffer）：`pack(json, bin, flags) → handle`（json 是字符串或 UTF-8 字节；flags 2 = 不核对 sha256）、`context(handle, x, cacheF64, out)`、`cand(handle, cacheF64, X, K, stride, offset, Y)`、`mlp(handle, x, y, rows: Int32Array | null)`、`mlpBatch(handle, X, K, stride, offset, Y, rows: Int32Array | null)`（Y 不许和 X 重叠：E_ARG）、`cacheSize(handle)`、`info(handle)`、`cacheRead(handle, cacheF64, what, layer)`（测试用）、`selftest()`、`version()`、`buildFlags()`、`trace(handle)`（trace 构建：上一次调用的 trace，BigUint64Array；别的构建报 E_STATE）。错误：抛 Error，`.code` 是 "E_ARG" 等，`.path` 是位置。
  - `mlp` 的 rows：给了（哪怕长度为 0）就只写列出的行，`null` 才是全部行。零长度的 Int32Array 可能没有数据指针，扩展这时传一个非 NULL 的指针给 `nnx_mlp`。【R1】
  - 这些底层函数对任何参数都是内存安全的【R3】：长度用不会回绕的算法查（`__builtin_mul_overflow` / `add_overflow`，如 K·nCand、offset + (K−1)·stride + candDim）；调用要写的数组（缓存、out、Y、y）不许和模型内存重叠，Y 不许和缓存重叠，rows 不许和 y 或模型内存重叠，否则 E_ARG（rows 在算的过程中会被重读，重叠的话越界检查就失效了）。`mlp`、`mlpBatch` 先把 rows 拷进扩展自己的内存，C 检查和使用的都是这份拷贝：rows 可以放在 SharedArrayBuffer 里，别的线程在调用期间改它也不会越界（审查 2026-12-03 第 2 行；以前 C 查过范围以后写输出时又读调用方的数组）。只读的输入可以和什么都重叠（结果是“边写边读”的，但不越界）；调用期间被别的线程改掉的输入只改变结果（`nnx_mlp_batch` 的并集路径用它实际写出的列表长度）。handle 的内容不在这个保证里，见下面的“底层接口的信任边界”。
  - NativeModel 的数组重叠规则同 JS（§6.2）【R8】：rows 和 out 重叠时先拷 rows；candBatch 的 out 和 X 重叠时先拷 X（C 一块读 8 行），forwardBatch 也一样（C 一块读 4 行）；context 的 x 和复用的 Context 的缓存重叠时先拷 x（C 先写缓存头再读 x）；out 和 Context 的缓存重叠报 E_ARG。MLP 的 x 和 out 重叠不用拷：C 先算完整层再写。
- 模型内存就是 pack 返回的那个 ArrayBuffer（打包大小 + 16，模型放在第一个 16 字节对齐的地址），生死由 GC 管，不用 finalizer。句柄核对 magic、自指针和长度（`nnx_model_at`），只存在 NativeModel 的私有字段里。
- 底层接口的信任边界（审查 2026-12-03 第 3 行；只写明，代码没改）：handle 是可写的内存，里面是打包的模型，带着原生指针（模型自己的地址 `self`、权重、工作区和各段的地址）和大小（如 `cache_bytes`）。核对 magic、自指针和长度只认得出拷贝（地址不对：拷贝出来的 handle、`postMessage` 拷给 worker 线程的那份都报 E_ARG；用 transfer 移走的不是拷贝，还是那块内存，移到哪里都照常能用，原来的变成长度 0、报 E_ARG），认不出在原地改过的 handle：扩展照样收下，再按里面的指针和大小读写，能碰到进程里的任意内存（复核时改 `cache_bytes`，`cacheSize` 跟着变）。所以和扩展在同一个进程里运行的代码都是被信任的；上面“对任何参数都是内存安全的”只对 pack 写好以后没被改过的 handle 成立，底层函数防的是用错的参数，不是恶意的调用方。公开的 API（`node/index.js`）不交出 handle：NativeModel 把它放在私有字段里，只有测试用的 `NN._addon()`（或直接 require `infer/build/nnx_tfm.node`）的 `pack` 给出 handle。
- 原生 Context：有候选头的模型带一个 Float64Array 缓存，`c.u`、`c.K[l]`、`c.V[l]` 是它的零拷贝视图；**纯上下文模型的 Context 没有 K、V**（`c.K = []`；C 的缓存大小是 0）。这是和 JS 的 Context 唯一的不同（输出逐位相同）。
- 一个进程里每个模型一份打包；worker 线程各自载入。共享只读权重以后再说（§11 Q10）。
- 编译：`infer/node/build.sh`（只在 macOS 的 Apple silicon 上；别处打一行、退出码 2），默认用 clang 直接编（不用 node-gyp、不联网；环境变量 `CC` 可以换编译器，换了时打一行；Node-API 的头文件取 `NODE_INC`，没设时取 PATH 上的 node 往上两级的 `include/node`），NAPI_VERSION 8；同时编 trace 构建 `infer/build/nnx_tfm_trace.node`（`NN.load(…, { trace: true })` 用它）。新编的两个都要 `selftest() == 0` 才换上。写 `infer/build/BUILD.json`：两个扩展和全部源码的 sha256、rsilu、qsilu、rtanh（1.6.0）和 crexp 头文件的 sha256、node 和 Node-API 版本、编译选项、时间。
- 扩展是 context-aware 的（`NAPI_MODULE_INIT`），能在 worker 线程里载入；没有全局可变状态。【F11d】T6 有两个 worker 线程同时算的核对。
- 数值不依赖 Node 版本（不再和 V8 的 Math.exp 比）。换 Node 只是因为 ABI 要重编。

### 6.5 错误码（三边一样；C 里是整数 `NNX_E_*`，JS 和 Python 里是字符串）

| 码 | 什么时候 |
|---|---|
| E_FORMAT | 不是 JSON；format 不对；bin 长度不对；base64 坏；补位不是 0；重复键（C、Python） |
| E_VERSION | version 不是 1 |
| E_SCHEMA | 缺键、多键、类型不对；名字不合法或重名；引用了不存在的投影；该一起出现的键缺了一个 |
| E_VALUE | 数值越界；cols 越界或宽度不符；死投影；超过上限 |
| E_SHAPE | 张量表和配置推出来的不一样 |
| E_CHECKSUM | sha256 不对 |
| E_NONFINITE | 权重里有 NaN 或 ±Inf |
| E_UNSUPPORTED | 保留的键或值（v2 特性、别的 FFN、dtype；norm 里 1.5.0 起只剩不带 bias 的 layernorm，位置 `norm.bias`）；大端机器；rsilu 系数、qsilu 常数、rtanh 常数（1.6.0）不符 |
| E_ARG | 调用参数不对：不是 Float32Array、长度不够、K < 1、stride < candDim、rows 越界、缓存太小 |
| E_STATE | Context 或缓存不是这个模型的；模型没有候选头却调 cand；transformer 调 forward，或 MLP 调 context、cand；Python：门的库执行时被执行它的同一个线程再载入（2026-11-26，§6.1）；Node 扩展：C 的模型信息里有它不认识的 MLP 激活代码（1.6.0；同一版本的 C 库载入的模型不会有） |
| E_NOMEM | 内存不够（C） |
| E_IO | `nnx_load_file` 读不了文件（C；第 4 步加。JS、Python 报它们自己的 I/O 错误） |

---

## 7. 库的 v2 预留：因果掩码 + 增量 KV 缓存（不实现）

【F6】这里说的 v2 是**库的**下一个大版本。它只加新的键和值（`attention.mask: "causal"`、`positions`、`tokens.step`），按 §2.7 格式的 `version` 仍是 1；只有改了已有字段的含义或运算顺序才升格式的 version。

目标：逐 token 生成，或者逐步追加的历史（比如一墩一墩追加的局面）。设想如下。

**配置：**

- `attention.mask: "causal"`：token i 只看 j ≤ i。
- `positions`：`{"kind": "learned", "max": N}`，或 `{"kind": "rope", …}`。RoPE 要 sin、cos，表预先算好、作为张量存进 bin，运行时不算三角函数，C 和 JS 仍然逐位相同。
- `tokens.step`：每一步追加的 token 怎么从输入算出来，形状同候选 token。以后可以再加“嵌入表”式的部分：按整数取一行。

**缓存：** v1 的缓存已经是“头 + u + 每层 K、V，长 cap”，头里有 len 和 cap；v1 里 cap = len = C。v2 只是让 cap > len，可以追加、可以截断（搜索时回退）。

**运算：** 把 v1 的两种前向看成同一种：“一块 M 个查询 token，对着缓存前缀和块内的 token 做注意力，算完决定追不追加”。

- v1 的上下文：M = C，块内全看，追加到空缓存；
- v1 的候选：M = 1，看缓存和自己，不追加；
- v2 的生成：M ≥ 1，块内因果，追加。

每个查询 token 的 key 顺序仍是“缓存 0..len−1，然后块内按位置”，所以 §5.2 的约定不用改，只是 J 变了。v2 的内部函数写成这个形状：`run_block(model, cache, tokens, M, mode, append)`。

【R10】v1 的实现**没有**写成这个形状：C 是 `nnx__context`（上下文 32 行一块）和 `cand_chunk`（候选 8 个一块）两条路，JS 是 `context` 和 `_cand`。这两条路是按各自的形状调过的性能代码，现在合并没有可见的好处，却有改坏的风险。v2 加块内因果掩码和追加时再合成一个 `run_block`，到时候用现有的 trace 测试（T2、T4、T6）保证 v1 的结果逐位不变。

**池化：** 因果模型里早先 token 的状态不再变。平均池化可以存一个按顺序累加的 double 和，追加时接着加，结果和从头算逐位一样（求和顺序同 §5.2）。

**API：**

- JS：`m.newCache(cap)`、`m.prefill(cache, x)`、`m.step(cache, xStep) → y`、`cache.truncate(len)`；`m.cand(cache, xk)` 照旧，不追加。
- C：`nnx_cache_init(m, mem, len, cap)`、`nnx_step(…)`。

**v1 做了的只有：** `attention.mask` 这个键（只认 ctx-full）；保留键 `positions`、`cache`、`tokens.step`；缓存头里的 len 和 cap。内部函数的合并留给 v2（上面）。

---

## 8. 测试计划和验收标准

- 全部测试由 `common/tests/run_all.sh` 跑（`PY=…` 指定 python，`SKIP_MPS=1` 跳过 MPS；只在 macOS 的 Apple silicon（Darwin arm64）上跑，别处一开始就停）。结果写 `tests/out/*.json`，汇总在 `tests/out/summary.json`；同时记下 rsilu、exp 各文件的 sha256（1.6.0 起也记 rtanh 库的 `common/rtanh/rtanh.json`、`common/rtanh/c/rtanh.h`、`common/rtanh/js/rtanh.js`、`common/rtanh/python/rtanh.py`；2026-12-04 起也记 `common/tests/ref/MANIFEST.tsv`）。`run_all.sh` 的退出码（2026-12-04 起）：0 = 没有失败（完整通过，或通过但有跳过），1 = 有失败（某一步、`summary.js`、`summary_t9.js` 或 T23），2 = 不能在这里跑（不是 Darwin arm64）；以前是每一步、`summary.js`（`summary.json` 的 pass）、`summary_t9.js` 都过才是 0，否则 1（2026-11-26 起；再以前不看 `summary.js`）。最后一行是结论：`VERDICT: PASSED (complete)`、`VERDICT: PASSED WITH SKIPS (<n> skipped: <原因>)` 或 `VERDICT: FAIL (...)`，`summary.json` 的 `pass`、`complete`、`verdict` 和 `skipped`（每个跳过的测试和部分，带原因）说的是同一件事。设了 `REQUIRE_COMPLETE=1` 时任何跳过都算失败（`VERDICT: FAIL (incomplete: ...)`，退出码 1）；发布前的完整运行这样跑。`summary.json` 比这次运行的开始时间（`tests/out/run.json` 的 `started`）旧时，`summary_t9.js` 标 `summaryStale`、pass 记 false。
- 每一步打一行：`ok`（退出码 0）、`SKIP`（退出码 77：测试写了跳过的记录）或 `FAIL`（别的退出码）。`summary.json` 里每个测试有一个状态：pass、partial（通过，但有的部分跳过了）、skipped、fail、missing。结果文件比这次运行的开始时间旧（测试没写完就死了，文件是上次的）或者没有、读不了，都算 missing，算失败（2026-12-04 起对每个测试；以前只对计时）；`SKIP_BENCH=1` 时没跑的三个计时（T8、T8c、T9 bench）显示成跳过（`SKIP_BENCH`），数是上次的。
- 跳过的记录（2026-12-04 起只有这一种格式）：整个测试跳过时，测试把 `tests/out/<名字>.json` 写成 `{"test", "skipped": true, "pass": null, "reason", "needs", "made"}`，打一行 `SKIP <名字>: <原因>`，退出码 77；跳过一部分时，那一部分记成 `{"skipped": "<原因>", "needs": [...], "pass": null}`，列进结果的 `skippedParts`，测试自己的 pass 只看跑了的部分。原因只有六种：`WIZARD_ROOT not set`、`SKIP_MPS`、`no MPS device`、`SKIP_BENCH`、`SKIP_COMPILE`、`not supported by this runtime`。跳过的测试或部分不算通过，也不算失败（`REQUIRE_COMPLETE=1` 时算失败）。写进结果的路径在写的时候换掉：仓库根换成相对路径，Wizard 项目的根换成 `$WIZARD_ROOT`，系统的临时目录换成 `<system-temp>`（macOS 每用户临时目录的上一级换成 `<system-temp>/..`），家目录换成 `~`，`torchinductor_<登录名>` 换成 `torchinductor_<user>`；测试要截短的文字（错误信息、stderr 的尾巴）先换掉路径再截（`common/tests/lib/portable.js`、`portable.py`）。
- Wizard 项目（作者的另一个项目，不公开）：本文里 `src/…`、`runs/…`、`nets/…` 开头的路径都是 Wizard 项目里的，即 `$WIZARD_ROOT/…`。用不用它只看环境变量 `WIZARD_ROOT`（Wizard 项目的绝对路径；设了而且不空才算用，2026-12-04 起）。设了：那里必须有 `src/ai.js`，测试要的每个 Wizard 输入都必须在，缺了就失败并写出路径；结果里有因为 “WIZARD_ROOT not set” 的跳过也算失败。没设：用到 Wizard 的测试和部分跳过并记下：整个跳过的是 T4、T4b、T4f、T4g、T4c、T8、T8c；跳过一部分的是 T5 的 Wizard 网络、T6 和 T6c 的真网络、T11 a 里 RT02 训练门的那一列、T12 f、T13 c（T11 要 `runs/v5-tfm-full/ratglu02/lib/rq_gate.py`，别的几处要 T4 转好的 `common/tmp/t4/nets`）。T4h 不要 Wizard 的文件。所以没设 `WIZARD_ROOT` 时结论最多是 `PASSED WITH SKIPS`。
- T23（`common/tests/t23_portable.js`，2026-12-04 加，在两个汇总之后跑，算进退出码）：仓库里没有文件写着跑测试的机器或人。仓库本身是 git 工作树的顶层时查 `git ls-files --cached --others --exclude-standard` 列出的文件，不然走整棵树（跳过 .git、tmp、build、node_modules 和 .gitignore 忽略的）。每个 UTF-8 文件逐行查：`/Users/` 下的目录、`/home/` 下的目录、`/var` 下 macOS 的每用户临时目录、当前登录名作为路径的一段、`torchinductor_<登录名>`、e-mail 地址、访问令牌和密钥；别的文件按字节只查前五种（路径）；`REQUIRE_COMPLETE=1` 时另查 UTF-8 的结果文件（`*/tests/out/`）里 `~/` 开头的路径（按字节查的文件不查这一种：随机的字节会碰上）。只报文件和行（或字节位置）和模式的名字，不写出匹配的文字；查到或有文件读不了就失败。
- 临时文件【R9】：T2 每个构建比完就删它的输出；T4b 按小任务跑，每个任务比完马上删输出和输入；T2、T4b、T5 通过后删掉自己的 `tmp/` 目录，`run_all.sh` 最后再清掉其余的，只留缓存（`tmp/t4` 转换好的网络、`tmp/positions` 局面；没设 `WIZARD_ROOT` 时不建这两个）和 T6、T8 每次重写的五个 tfm.js 变体副本（`infer/tmp/tfm-lnOrder.js`、`infer/tmp/tfm-uBiasLast.js`、`common/tmp/tfm-bench-{nohooks,mathsqrt,mathexp}.js`；T8 没跑时不写后三个）。1.6.0 的 T21 只清空 `common/tmp/t21/v151`（2026-12-04 起每次运行先清空它，再从参考文件 `common/tests/ref/1.5.1` 拷进去），`common/tmp/t21` 也留着（每次重写自己的文件，大的输出用完截成 0 字节）。峰值和剩下多少见 README。
- CPU 部分 `nice -n 10`，最多 8 个进程；MPS 只做几分钟的检查（开发时 GPU 上常有别的训练在跑）。
- 1.5.0 起 `run_all.sh` 多了 T18（`t18_rmsnorm.js`、`t18_rms_py.py`）、Metal block 只用 CPU 的检查（`t15_metal_lint.py`、`t15_reference.py`、`ts3_block_lint.py`，DESIGN-metal.md §8）和 T19（`t19_site_lint.py`、`t19_default.py`）；`SKIP_MPS=1 SKIP_BENCH=1` 时一共 30 步。1.5.1 在 T19 之后加 T20（`t20_unpickle.py`；MPS 部分只在没设 `SKIP_MPS`、有 MPS 时跑），`SKIP_MPS=1 SKIP_BENCH=1` 时 31 步，完整的 34 步。1.6.0 在 T14 之后加 T21（`t21_tanh.js`），`SKIP_MPS=1 SKIP_BENCH=1` 时 32 步，完整的 35 步。1.7.0 在 T4c 之后加 T4h（`t4h_trust_js.py`），在 T20 之后加 T22（`t22_write_model.py`），`SKIP_MPS=1 SKIP_BENCH=1` 时 34 步，完整的 37 步。2026-12-04 在两个汇总之后加 T23（`t23_portable.js`），`SKIP_MPS=1 SKIP_BENCH=1` 时 35 步，完整的 38 步（`SKIP_MPS=1` 不减步数：T9 MPS 那一步照跑，写跳过的记录）。Metal block 在 MPS 上的测试（T15–T17 的 MPS 部分、T19M `t19_default_mps.py` 等）不在 `run_all.sh` 里，在安静的 GPU 上单独跑。
- “逐位”比较：非 NaN 的比位模式（包括 0 的正负号），NaN 只比是不是 NaN。

**T0 依赖自检。** crexp 的 `crexp_selftest()` 和 JS 的 `selfTest()`、rsilu 的系数核对（double 的 9 个 hex；1.1.0 加：它们的 float32 hex，`RSiLU.rsiluF32` 和 tfm.js 自己按 float32 hex 算的在 20 万个随机 float32 上逐位相同；1.2.0 加：QSiLU 的常数 a 的 double、float32 hex，`QSiLU.qsiluF32` 和 tfm.js 自己算的在 20 万个随机 float32 上逐位相同；1.4.0 加：`QSiLU.qsilu`（double）和 tfm.js 自己的 double QSiLU 在 20 万个 double 上逐位相同；1.6.0 加：rtanh.js 的常数（`RTanh.COEFFS`）等于 `common/rtanh/rtanh.json` 的位串，`RTanh.rtanh` 和 tfm.js 自己的 RTanh 在 20 万个 double（随机位模式、量级 2^e（e 在 [−35, 5]）的值、绝对值在 [12, 17.8) 里的值，各约三分之一）和 tfm.js 的 4,160 个探针输入上逐位相同）：全对。

**T1 格式和校验**【F5】

- 用例由 `tests/t1_cases.py` 生成到 `tests/cases/`（固定，进 git），清单 `tests/cases/index.json` 记每个用例的期望（接受，或哪个错误码）：
  - 合法的 ≥ 40 个，覆盖边界：C = 1、d = 1、H·dh ≠ d、h 是奇数、没有类型向量、没有偏置、没有部分的 token、多区间、多部分、共用投影、两个头都有、纯上下文模型、MLP 的空 hidden、内嵌 base64、`64.0` 写法、只写必需键（默认值）等；
  - 非法的 ≥ 150 个，每个只错一处。一部分**按 `spec/schema.json` 自动生成**：每个字段的错类型、下越界、上越界、缺失、多一个不认识的键、不在可选值里、保留值；其余手写：§2.5 第 0、1、3 层的每一条（BOM、非法 UTF-8、NaN 字面量、重复键、深度 65、尾随垃圾……），§4.3 的每一条（张量表、bytes、bin 长度、base64 的三种不严格、sha256、补位、NaN 和 Inf 权重），覆盖每个错误码。
- 验收：
  - Python、JS（以后加 C）的“接受还是拒绝”和错误码 100% 一致，并且等于清单里的期望；
  - 合法用例读出来的规范形式**按值比**：每一边把规范形式写成“数一律写位模式”的值树再比，不比 JSON 文本（三边的浮点数格式化不一样）；modelId 三边一样；
  - JS 里嵌的字段表和 `spec/schema.json` 一样；
  - C 另有一个在 `setlocale(LC_NUMERIC, "de_DE.UTF-8")` 下跑的用例（eps 照样读对）【F9】；
  - 第 6 步加的用例：meta 里 5000 位的整数（三边都是 ±∞）、整数字面量 `-0`、键 `__proto__` 和 `constructor`，`d` 是 5000 位的整数或 `-0`；eps 恰好 2^-126（合法）、2^-127、1e-300、四舍五入成 5e-324 的数（非法），字段表驱动的部分对数字段也生成“低于 min”的用例【R4、R5、R6】。
  - 1.1.0 加的 19 个用例（g01–g19，§2.7 的旧 rswiglu 规则）：rswiglu 模型的 `meta.producer` 是 nnx-tfm 1.0.0、1.0.9（带后缀）、0.12.3、1.0.0-rc1，或者有 `meta.fit` 没有 producer：E_UNSUPPORTED；1.1.0、1.10.0、2.0.0、producer 加 fit、写法不合的 producer（`nnx-tfm 1.0`、10 位数字）、别的工具、producer 是数、fit 不是对象、meta 不是对象，以及 relu、swiglu、MLP rsilu 带旧 producer 或 fit：都接受。共 733 个用例（合法 57 个）。因为 `write_model` 现在写 `meta.producer`，经它写的用例文件都多了这个键。
  - 1.2.0 加的 15 个用例（v-q、v-d1q、v-kvq、q01–q10）：qswiglu 的规范文件（pooled 结构、d = 1 且 hidden 1、hidden 13 内嵌 base64）；没写 `ffn.kind`、没写 `ffn` 的 qswiglu 文件（合法，规范形式和 modelId 同明写的）；qswiglu 加 `meta.producer` nnx-tfm 1.0.0、加 `meta.fit`（合法：旧文件规则只管 rswiglu）；没写 `ffn.kind` 而 producer 是 1.1.0（合法，按 qswiglu 读，§2.7）；`QSwiGLU`、`qsilu`、`"qswiglu "`（E_VALUE）；hidden 和张量对不上（E_SHAPE）；MLP 的 act 是 qsilu（1.2.0、1.3.0 是 E_VALUE；1.4.0 起合法，同一个用例 q10 改成 ok）。原来的 pooled 基础配置从 1.2.0 起明写 `ffn.kind: rswiglu`（它在 1.1.0 是按默认值成为 rswiglu 的），所以它派生的用例文件除 producer 以外不变。
  - 1.4.0 加的 3 个用例（q11、q12、v-mq，排在最后，原来的编号和文件不变）：MLP 的 act 是 `QSiLU`（大小写不同）、`qswiglu`（FFN 的种类，不是激活）：E_VALUE；act qsilu 的规范 MLP 文件（hidden 5、3）：合法。
  - 1.5.0 加的 377 个用例（排在最后，原来的编号不变；原来的文件只有 s053、s226、s408 改了内容（见下），别的最多变 producer 一行）：RMSNorm 的合法文件（v-rms、v-rmsb、v-rms-ctx、v-rms-d1、v-rmsb-b64，n01、n03、n05、n15：bias 关和开、纯上下文、d = 1、内嵌 base64、明写默认值、eps 2^-126），按字段表生成的 rs001 起 354 个和手写的 n01–n18（不合法的报 E_SCHEMA 276 个、E_VALUE 66 个、E_UNSUPPORTED 24 个（如 layernorm 写 bias false）、E_SHAPE 2 个）。1.4.0 的 3 个用例 s053、s226、s408（“kind: unsupported rmsnorm”）改成合法的带 bias 的 RMS 用例；1.4.0 的其余用例按 “what” 对上，结论都不变（T18 a2）。共 1,126 个用例（合法 79 个）。1.5.0 的 `write_model` 写 producer nnx-tfm 1.5.0，经它写的用例文件跟着变了这一行。1.5.1 同样：1,090 个用例文件只有 producer 变成 nnx-tfm 1.5.1（1,089 个各变一处；h011.json 是两个模型的 JSON 接在一起的坏用例，两处都变；文件一样长，modelId 不变；另外 37 个 JSON（index.json 和 36 个不带当前 producer 的用例：手写的、故意改坏的、producer 写死成旧版本的）和 29 个 .bin 不变；2026-11-25 的完整运行之后逐字节核对过）。
  - 1.6.0 加的 4 个用例（v-mt、t01–t03，排在最后，原来的编号和文件不变）：act tanh 的规范 MLP 文件（合法；1.5.1 的读法报 E_VALUE）；MLP 的 act 是 `Tanh`、`TANH`（大小写不同），FFN 的 `kind` 是 `tanh`（它是 MLP 的激活，不是 FFN 的种类）：E_VALUE。共 1,130 个用例（合法 80 个）。1.6.0 的 `write_model` 写 producer nnx-tfm 1.6.0：1,090 个用例文件只有 producer 那一行变了（h011.json 那一行有两处），65 个文件不变，`index.json` 只在后面加了这 4 项。
- 可复现：同一个 PyTorch 模型导出两次、同一个 Wizard 网络转两次，bin 逐字节相同，JSON 除时间以外相同。

**T2 C = JS（随机结构）**

- `tools/gen-random.js`（固定种子）生成 300 个随机结构和随机权重：
  - d ∈ {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 33, 36, 48, 64, 96, 128}，**至少 1/3 是奇数**【F3】；H 是 1..8；dh ∈ {1, 2, 3, 4, 6, 8, 12, 16, 32}（含 H·dh ≠ d）；L 是 1..4；
  - 三种 FFN，h ∈ {1, 3, 7, 8, 33, 64, 85, 128, 170}；
  - C ∈ {1, 2, 3, 5, 8, 13, 22, 31, 40}；每个 token 0..3 个部分，每部分 1..3 个区间，有共用投影；投影的 in 含 1；
  - 输出个数 n ∈ {1, 2, 3, 5, 7, 21, 64, 126}（含奇数）；
  - 有没有候选、pooled、上下文头、类型向量、偏置，各种组合；eps ∈ {1e-5, 1e-6, 1e-3, 0.1}；
  - 另 40 个 MLP（relu、rsilu，带 rows），隐藏宽度含奇数和 1。
  - 1.4.0：qsilu 组 64 个 MLP（48 个随机、4 个 Wizard 大小（462-512-512-126、153-256-256-21、无偏置的 773-64-5、95-128-128-1）、12 个压力模型），各带 rows 和一个 rows = [] 的副本；`NNX_TEST_BREAK=16`（MLP 的 qsilu 按 float32 算）必须改变 trace。
  - 1.5.0：rmsnorm 组：80 个随机的 RMSNorm transformer（四种 FFN，bias 关或开）、2 个 N-C1F 大小的（qswiglu，2 层 bias 关、3 层 bias 开）、12 个压力模型，和构造的 `rms-negzero`（bias 关，归一化的输入里有 −0：bias 关时加了 +0 的实现会被看出来）；用自己的随机数流生成，原来的模型、权重和金标准不变。C = JS 逐位（trace 也相等），T2 的每种构建都比；T18 另在 ASan 构建和 Node 扩展上比这些模型。
  - 1.6.0：tanh 组 65 个 MLP（48 个随机、4 个 Wizard 大小（462-512-512-126、153-256-256-21、无偏置的 773-64-5、95-128-128-1）、12 个压力模型，和构造的 `tanh-wide`：第一层的权重和偏置抽完以后乘 16，为的是让第一层的和走到夹住起作用的区间和 |s| > c），各带 rows 和一个 rows = [] 的副本，排在所有组后面，用自己的随机数流（原来的模型、权重不变）；`NNX_TEST_BREAK=29`（tanh 用 y ⊗ (1 ⊘ Q)）必须改变 trace，并且让 `nnx_selftest` 在 TANH 组（位 13）失败。实测：907 项，23 种构建每种 0 个不同。
- 输入：一半像 Wizard 的 0/1 特征，一半高斯，夹一些 −0。每个结构 20 个上下文；每个上下文的候选数取 1、2、7、8、9、16、17（跨过批量分块的边界）。
- 另 30 个“压力”结构：大权重（注意力分数到 ±200，exp 下溢）、常数输入（方差为 0）、float32 次正规数的输入、1e30（溢出成 Inf、NaN）；以及【F4】偏置是 −0、整段输入是 ±0 而权重正负混合、一部分权重是 −0、d = 1（LayerNorm 方差为 0）。
- 比的东西：上下文头输出、u、K 和 V、候选输出（单算和批量）、MLP 输出（全部和 rows；给了 rows 时只比列出的行【F11c】），以及下面的 trace。
- 比的对象：JS 单算、JS 批量、C NEON（-O3）、C 可移植（`-DNNX_NO_NEON`）、C -O0，**以及 trace 构建和生产构建**（同样的编译选项，只差 `-DNNX_TRACE`）的全部输出、K/V、u，要逐位相同【F1】。第 4 步另加 `-O2 -mcpu=apple-m1`、`-ffp-contract=on`、`-ffp-contract=fast`（NEON 和可移植各一份），一共 11 种编译（`infer/tests/c/build.sh`）；装了 Rosetta 2 时再跑 x86_64 的 4 种（SSE2、AVX2 + FMA 加 `-ffp-contract=fast`、-O0、trace），核对 x86 的屏障（`"+x"`）和 crexp 的无 fma 路径。另核对 trace 的调试模式：排序后的 (id, 位模式) 列表 C = JS。
- 第 6 步加的【R1、R2】：
  - 能编过的禁用选项也当成构建来比（要求同上：0 个不同，trace 相等）：arm64 的 `-fassociative-math -fno-signed-zeros -fno-trapping-math`、`-freciprocal-math`、`-fapprox-func -fno-signed-zeros`、可移植 C 的 `-fassociative-math`，以及前两种的 trace 构建；x86_64 的 `-ffp-model=fast` 和它的 trace 构建。合计 23 种编译。
  - 去掉 pragma 的测试构建（`-DNNX_TEST_NO_FP_PRAGMA`：arm64 的 -fassociative-math、-freciprocal-math、可移植 C 的 -fassociative-math，x86_64 的 -ffp-model=fast）：`nnx_selftest` 必须失败。
  - `-ffast-math`、`-ffp-model=fast`、`-ffp-model=aggressive`、`-funsafe-math-optimizations`、五个不安全选项一起用：在 arm64 上必须编不过（我们的 `#error`）。
  - 10 种故意改错的构建另跑自检，报告探针查出了哪些（不设门槛）。
  - 40 个 MLP 各加一个 rows = [] 的用例：没有输出行，比隐藏层的 trace。
- **验收：全部 0 个不同，trace 全部相等；`infer/tests/t2_lint.sh` 通过（C 源码里除宏定义外没有 `#ifdef NNX_TRACE`）。**
- **trace（中间值核对）。** 只比输出不够：double 层面的差别（多一次舍入、换了乘法顺序）在最后舍成 float32 时几乎都被抹掉，一个值翻过来的概率约 2⁻²⁹。原型实测：把 u 里加偏置的位置挪到最后，u 20 / 20 都变了，输出 0 / 80 变；把 LayerNorm 的 ((x−μ)·r)·γ 改成 (x−μ)·(r·γ)，7 个网络 250 个输出也是 0 个不同。所以 C 和 JS 都有测试用的 trace（定义见附录 A）：把 §5.2 里所有舍入之前的 double 中间值混成一个 64 位数，和计算顺序无关。每次 context、cand 调用各得到一个 trace 值，C 和 JS 必须相等。JS 用 `load(…, { trace: true })` 打开（同一组前向函数里的钩子，§5.5），C 用 trace 构建 `-DNNX_TRACE`（同一份源码里的宏，§6.3）。对不上时用调试模式逐项列出 (id, 位模式)，直接找到第一处不同【F13】。
- 反面对照：编译宏 `NNX_TEST_BREAK=k` 故意改一处。每一种都必须被 trace 查出来；输出有没有变，只报告：
  - k = 1：注意力输出的累加改用 fma；
  - k = 2：LayerNorm 先乘 γ 再乘 r；
  - k = 3：softmax 的 z 两两求和；
  - k = 4：exp 换成 libm 的 exp（不是正确舍入）；
  - k = 5：残差前先把投影的结果舍入成 float；
  - k = 6：u 的偏置最后再加；
  - k = 7：relu 用 `vmaxq_f64(a, 0)`【F4】；
  - k = 8：跳过 0 项但结果是 ±0 时不重算【F4】；
  - k = 9：softmax 的最大值用 FMAX（配 NaN 的压力输入）【F4】；
  - k = 10（1.1.0）：rswiglu 用 1.0.0 的 double 门（`rswiglu_d_gate`）。
  - k = 11（1.2.0）：qswiglu 用 double 门（`qswiglu_d_gate`）。T2 的模型从 1.2.0 起多了 134 个 qswiglu 模型（120 个随机、2 个 N-C1F 大小、12 个压力模型；`infer/tests/lib/t2-models.js` 的 qswiglu 组，排在原来的模型后面，原来的模型、权重和输入不变）。
  - k = 17–28（1.5.0）：RMSNorm 的单处错误（`rms_rows`），每一种都必须让 `nnx_selftest` 在 RMS 组失败（T18）。

**T3 PyTorch 和 JS（容差）**【F2】

- 随机结构（gen-random 的 T3 子集，不含压力组）：PyTorch 建模型 → **导出前把全部参数重抽一遍**（LN 的 gain 取 1 + N(0, 0.3²)，各种 bias 和类型向量取 N(0, 0.5²)，矩阵按 N(0, 1/in)；每层、每个 token 都不一样）→ export → JS 读，比输出：
  - **float32 存储点模式**的 float64 PyTorch（CPU，§5.6）vs JS：max|Δ| ≤ 1e-6·(1 + |y|)；报告实测最大值和不逐位相同的输出个数（emuOutputsNotBitIdentical，只报不判，原因见 §5.6；实测 0）；
  - 普通 float64 PyTorch（CPU）vs JS：≤ 1e-4·(1 + |y|)（冒烟）；
  - float32 PyTorch（CPU）vs JS：≤ 1e-3·(1 + |y|)（冒烟；nextjs 一致性测试用的门槛）；
  - MPS float32（5 个结构）：≤ 2e-3·(1 + |y|)。
  每一项都报告实际的最大值。
- **语义反面对照**：模拟导出器的映射错误（写文件的是同一个 `io.write_model`，只是交给它的张量表或配置被改了）：ln1 和 ln2 对调、eps 写成 float32 舍入后的值、eps 缩小 10 倍（只在 eps ≥ 1e-3 的结构上）、`head.cand.weight` 和 `head.cand.pool_weight` 对调、上下文类型向量的行打乱。**每一种都必须被 T3 查出来**：要么输出超出门槛，要么“JS 读到的配置和模型的配置按值相等”这一条不成立（eps 写成 float32 只差约 1e-13，输出看不出来，只能靠这一条）。报告每种是被哪一条查出来的。
- PyTorch 自己：export 再 load，逐位相同；缓存版和整算一致（float64，≤ 1e-12）；torch.compile(fullgraph=True) 冒烟；一步 AdamW 能跑、损失下降（冒烟）。
- 第 6 步加的【R6、R7】：eps = 2^-126、d = 1（方差恒为 0）的模型，float32 前向在 CPU 和 MPS 上都是有限值；eps = 2^-127 的配置建模型时报 E_VALUE。新进程里（开着字节码写入）载入一份 rsilu.py 的副本，旁边不出现 `__pycache__`，`sys.dont_write_bytecode` 恢复原值；对照：普通导入会写。
- 1.5.0 加的：RMSNorm 结构（gen-random 的 rmsnorm；FFN 取 relu、swiglu、rswiglu，不加 qswiglu，这样 qswiglu 结构的个数不变；bias 关或开），用 `model_from_config` 不带关键字建（配置的 norm 块决定），同样的门槛；MPS 上另有 4 个 RMS 结构（每种 bias 2 个）。反面对照：RMS 模型的文件写成 LayerNorm（`rms_as_ln`）、LayerNorm 模型写成带 bias 的 rmsnorm（`ln_as_rms`），都必须由输出查出（JS 拒绝或出错的另记为 jsErrors，算测试失败）。

**T4 Wizard 网络**

- **网络清单：**
  - `runs/native-fwd/tests/regress-nets.js` 列出的那些（花册、tfm-gen 的设置、在线运行的设置、nets/、几个 transformer 目录、J3，约 260 个文件），用同样的找法，只读；
  - run2 各人数最新的快照和测试页用的那几个（3 人局 v42、4 人局 v27、5 人局 v26、run1 的 v19）；optB 的 h2、h4；swiglu 的 SG-play 和 SG-bid；有理门的 RT02（→ qswiglu）和 RT25（→ rswiglu）（2026-11-05）；773 维的 optA-kv-h-wd05。
  - 必须覆盖：N-C1F、N-A6、bid4-kv-L3、bid5-gap-c1（446 个输出）、run2 3 人局 v42 的 J3（567）和紧凑 K2（191）、dh 16 和 32（d64 h4 / h2）、d48 h6、平均池化的出牌和叫牌网络、f16 的 MLP（src/playnet.js）、条件分布 MLP、定主 MLP。
- **转换：** 每个文件要么转成功，要么按 §3.2 明确报不支持（报告里列出来）。数值核对全部在下面的比较里做。转换器带 `--trust-js` 跑（清单里的 .js 是自己的网络）；还是被拒绝（`refused`）的文件算 T4、T4b 失败，不会悄悄少测（2026-12-03）。
- **局面：** 3–6 人局自对弈（固定种子；同 regress-nets 的做法，只读 src/engine.js、src/ai.js 的公开函数）。每个人数 ≥ 500 个出牌决策（全部候选）、≥ 500 个叫牌决策（全部叫数），外加定主局面。存在 `tmp/positions/`。
- **ai.js 参照**【F12】：测试进程用 `CRExp.patchMathExp()` 把 Math.exp 全局换成 crexp（包一层计数，核对确实被调用过），不再按函数名改 exp；跑完参照再换回原来的 Math.exp 跑“原样”。ai.js 不导出内部的前向函数，所以仍在内存里给它加一处导出（`__t`，锚点必须唯一），不碰任何数值代码；ai.js 的 sha256 记进结果。
- **比（输出逐位）：**
  - a. JS-新 vs ai.js（Math.exp = crexp）：**0 个不同**。kv 网络比缓存路径（单算和批量），同时比缓存里的 K / V 和 u（ai.js 的 tfmKVContext 会返回它们）；平均池化网络比 netForward。
  - b. C-新 vs JS-新：**0 个不同，trace 相等**（第 4 步）。
  - c. MLP：JS-新（以后加 C-新）vs 原样 ai.js 的 netForward、condForward：**0 个不同**（只比列出的行）。
  - d. C-新 vs `runs/native-fwd`（换成 crexp 以后的版本）：0 个不同。只读地调用它的扩展（`runs/native-fwd/build/native_fwd.node`）；设了 `WIZARD_ROOT` 时这一项是必须的，扩展没有或载入不了时 T4b 失败（2026-12-04 起；第 4 步时那边还没完成就跳过并注明）。
  - e. JS-新 vs 原样 ai.js（Math.exp）：只报告，不设门槛：不同的输出占多少、logits 的最大绝对差和相对差、softmax（前 r+1 个）以后的最大差、候选里 argmax 变了的局面有几个。
  - f. swiglu 网络（ai.js 算不了）：C = JS，0 个不同（第 4 步）；JS 和本库的 PyTorch（float32 存储点模式，读同一个转换后的文件）≤ 1e-6·(1 + |y|)；和原训练代码（`runs/v5-tfm-full/swiglu/lib` 的读回函数，只读 import）的 float64 结果比，≤ 1e-4·(1 + |y|)。这个比较是必须的：原训练代码跑不了（或没写出结果）时 T4f 失败（没写出结果的情形 2026-12-04 起才算失败；跑不了的情形以前也失败，只是结果里记成 `skipped`）。
    有理门的 RT02、RT25（2026-11-05）一样：C = JS，0 个不同，trace 相等（T4b 的 b 经网络清单、f 用 SG-play 的输入）；和 PyTorch、原训练代码的比较在 T4g。

**T4g 有理门的网络**（2026-11-05，`tests/t4g_ratglu.py`，约 20 秒；原训练代码只读：`tests/lib/rat_import.py` 在 import 时把 gate 模块的临时目录探测改成只读环境变量，不编译，不写字节码；跑前跑后核对 runs/ 里相关目录的 mtime 不变）：
- a. 门：`ratglu/lib/rt_gate.py`、`ratglu02/lib/rq_gate.py` 的 `GATE_EAGER`（float32，CPU）vs tfm 的 float32 门（`model.qswiglu_f32_exact` / `rswiglu_f32_exact`，= C = JS，T10 / T11），约 100 万对 (a, c)：
  0/2 = qswiglu、2/5 = rswiglu **0 个不同**（两棵树）；1/3 和两个都不同；对照：0/2 ≠ rswiglu、2/5 ≠ qswiglu。训练用的 a 的 hex = tfm 的。gate-seeds 的 `lib/rq_gate.py`（RQ-s1 / RQ-s2）：门的代码和 ratglu02 一字不差（只比源码，不 import：import 会在 runs/ 里建目录）。
- b. 转换：RT02 → qswiglu、RT25 → rswiglu、RT13 报 Unsupported；RT02、RT25 的 tfm-best.pt + 导出 = 直接转导出（bin 和 modelId 逐位）；键带 `_orig_mod.` 的 state_dict 也一样；
  checkpoint 和导出的门不一致（results.json）的 5 种组合都拒绝；没有 results.json 时看 log.txt 第一行（RT02 的 checkpoint 拷到 tmp，配 RT02 的导出：`TFM_ACT=swiglu` 拒绝、`TFM_ACT=ratglu02` 收、两个不同的 act 拒绝、没有 act 收但写明不核对；
  收下的和导出逐位相同，`meta.converted.gateCheck` = 报告的 `gateCheck`）；26 种坏的 `rat` 或形状都拒绝（含 n、tmax 是 10^400 这种超出 double 范围的整数）；gate-seeds 演练的导出和 checkpoint 要转成功且逐位一致，正在训练的 checkpoint 只报告。
- c. 真局面（SG-play 的输入：`tests/lib/sg-inputs.js`，400 个出牌决策、1,116 行）：JS vs 本库 PyTorch 的存储点模式 ≤ 1e-6·(1 + |y|)，并报不逐位相同的输出个数；JS vs 原训练代码 float64 ≤ 1e-4·(1 + |y|)。
  反面对照：RT02 写成 rswiglu、RT25 写成 qswiglu（同样的权重换门），和各自原训练代码比必须 > 1e-4（查得出）。

**T4c checkpoint 路径。** 4 个 checkpoint（SG-play、SG-bid、N-C1F、N-A6 的 best）加同架构的导出：转出来的 bin 和 modelId 和直接转导出的逐位相同。（有理门的 checkpoint 在 T4g b。）

**T4h 转换器不运行没明写信任的程序**（2026-12-03 审查第 1 行，`train/tests/t4h_trust_js.py`，只用 CPU，不要 torch 和 Wizard 的文件，约 2 秒；`run_all.sh` 里在 T4c 之后；通过时删掉自己的 `train/tmp/t4h`）：在 `train/tmp/t4h` 里写一组文件，每个程序运行时往标记文件里加一行：evil.js（顶层加一行，导出的函数再加一行并返回一个合法的 MLP 网络）、upper.JSON、noext（没有扩展名）、payload.mjs（ESM）、other.cjs、fake.node（不是库）、alias.js（指向 noext 的符号链接）、data.json（合法的 MLP，当数据）。四条路：`convert_files`、命令行（退出码 2，stderr 每个拒绝的文件一行 `refused:`）、node 工具单独跑、`convert_checkpoint`（evil.js 做结构导出，在读 checkpoint 之前就拒绝）。不明写时：除 data.json 外全部拒绝（报告 `ok: false, refused: true`，.js 的原因里写着 `trust_js=True`），拒绝的不写输出，标记文件不出现。明写（`trust_js=True`、`--trust-js`、工具的 `--trust-js`）时：evil.js 转成功，标记文件正好是 evil.js 的两行；别的名字（含 alias.js）照样拒绝、不运行。对照（开发时单独核对的，不在测试里）：同样的文件给 2026-12-03 以前的转换器（默认参数）和 node 工具，evil.js、upper.JSON、noext、payload.mjs、other.cjs 都运行了。

**T5 健壮性**

- ASan + UBSan 编的 C 测试程序和扩展，跑：T2 的 60 个结构、T4 的 10 个网络、加载器 fuzz 2 万次（JSON 随机改字段、删键、换类型；bin 随机翻位后重算 sha256，让它走到形状和有限性的核对）。验收：0 条报告、不崩；fuzz 里每个输入，C 和 JS 的接受还是拒绝都一样。
- 第 6 步加的【R1、R3、R8】：ASan 构建的扩展里调底层函数的边界参数：审查的溢出复现（nCand = 4096，K = 2^52，stride = offset = 4096）、K、offset、stride 取 2^53 − 1，Y 和缓存重叠，Y、缓存、y、rows 和模型内存重叠，rows 和 y 重叠，都要报 E_ARG；空的 rows 一行不写；之后模型照常能用。0 条报告。
- 用 macOS 的 `leaks --atExit` 查 C 测试程序：0 个泄漏。Node 里反复载入、丢弃一个模型（转好了 N-C1F 就用它，否则用一个随机模型）max(1000, ⌈1000 MiB / 打包后的大小⌉) 次，这样分配的总量至少约 1000 MB（N-C1F 正好 1000 次）：ArrayBuffer 的内存每次取样都小于 64 MB，RSS 的增长不到分配总量的十分之一（2026-12-04 起次数跟着模型大小定；以前总是 1000 次）。
- 审查 2026-12-03 第 2 行（f 部分，`infer/tests/lib/rows-race.js`，约 1 秒）：MLP 的 rows 放在 SharedArrayBuffer 里，一个 worker 线程在 1 和 8（= nOut，越界一个）之间来回改它，主线程同时调 `mlp`、`mlpBatch`（K = 16）、`forward`、`forwardBatch`，各 250 ms。out 是一个更长的 Float32Array 的前段，越界的写只会落在测试自己的数组里正常的行不写的格子上（安全，不靠运气），每次调用前填哨兵、调用后查。验收：0 次越界写、除 E_ARG 以外没有错误，并且每种调用都既有被 E_ARG 拒绝的、也有通过的（说明竞争真的发生了）。修之前（1.6.0）每种调用都查出越界写（250 ms 里 6,700–32,000 次）。竞争测试可能漏掉：通过只说明这些调用没有越界，修好靠的是扩展里的拷贝。没有 SharedArrayBuffer 或 worker_threads 时这一部分（`rowsRace`）记成跳过的部分，原因 `not supported by this runtime`。

**T6 确定性。** 同一进程重复算、倒序算、几个模型穿插算、单算 vs 批量、Context 复用、开 trace、GC 以后重新载入、两个 worker 线程同时算：所有输出的 sha256 都一样。第 6 步在 T6c 加 API 边界【R1、R8】：JS、原生、原生 trace 构建三方比整个输出数组（预先填哨兵值）和 trace，覆盖 rows = []、空的 Int32Array、重复行、x 和 out 是同一个数组或错开重叠、rows 和 out 重叠、candBatch 的 out 和 X 重叠、cand 的 out 和 xk 重叠、context 的 x 落在复用的 Context 里（结果要等于不重叠时），以及 out 和 Context 重叠（两边都 E_ARG）；1.4.0 起 API 边界的模型多一个 act qsilu 的 MLP，1.6.0 起再多一个 act tanh 的（10-9-7-3，排在最后）。JS 的 trace 自己也测：重复算一样、批量和单算的 trace 一样、'list' 模式逐项混合的和等于 trace；两种故意的 double 层面改动（LayerNorm 改乘法顺序、u 的偏置最后加，在 tfm.js 的副本里）只要改变了任何一个中间值，trace 就必须变，同时报告 float32 输出变了多少（预期几乎不变）。另跑 25 个压力结构（F4 的那些：−0 偏置和权重、全 0 矩阵、大权重，±0、次正规数、溢出成 Inf / NaN 的输入）：不报错，重复算的输出和 trace 一样。

**T7 浏览器。** bundle 在 vm 里按浏览器的方式载入（没有 module、require），金标准（`spec/golden/`）全对。

**T8 速度**（单线程，单位 µs / 次）

机器上可能有别的负载（开发时有训练在跑），所以 A、B 两边交错跑 ≥ 5 轮、取几何平均（同 native-fwd 的办法）。

- JS-新 vs 原样 ai.js：N-C1F 的上下文和候选、bid4-kv-L3，时间 ≤ 1.10 倍。
- JS 的 trace 钩子（关着时）的开销：同一份 tfm.js，把钩子行删掉的副本 vs 原样，报告比值【F1】；crsqrt vs Math.sqrt 的开销，报告。
- C-新 vs JS-新：N-C1F、bid4-kv-L3 的上下文 ≥ 8 倍，候选（批量，每个）≥ 4 倍；鹦鹉 MLP ≥ 10 倍。
- C-新 vs native-fwd（同一批局面）：时间 ≤ 1.25 倍，报告实际值。
- 随机结构的速度表（d 32 / 64 / 128，L 2 / 4，C 8 / 32，dh 8 / 16 / 32，relu / rswiglu）：只报告。

**T10 float32 门**（1.1.0，`tests/t10_gate.js`，约 1.5 分钟）

- a. 门：1,052,672 对 double (a, c)：特殊值两两组合（±0、NaN、±Inf、4e38、FLT_MAX 和它到 2^128 的中点（舍入成 Inf）、float32 次正规数和最小次正规数的一半、1e6 前后、3e6、−2e7 等 50 个，2,500 对）；40 万对正好在 float32 舍入中点上、中点上下各差 1 ulp（double）的值（指数覆盖整个 float32 范围，含次正规数）；其余是几种尺度的高斯和 1e-46..1e39 的对数均匀值。比：C 的 `ffn_act`（`nnx_test gate`：NEON 构建按每行 85 个和 13 个、可移植构建按 85 个）、JS 的门（tfm.js 前向用的那个函数）、PyTorch 的存储点模式（`rswiglu_f32_exact`）：a′、c′、hid 逐位，**0 个不同**；JS 另和 rsilu 库的 `rswigluGateF32` 比。报告：1.0.0 的 double 门有多少 hid 不同（约 50%），PyTorch float32 训练路径（CPU 的 eager 后端）和规范门差多少（实测 0）。还核对输入真的覆盖了 NaN、Inf、次正规数、−0 的结果、|a| > FLT_MAX、t > 1e6。
- b. 前后对比：T2 的随机模型（420 个，同 `infer/tests/lib/t2-models.js`）加 T3 的 120 个结构（共 553 个），新的 tfm.js 算出的段文件（输出、K / V、u、trace）的 sha256 和 `tests/t10_before.json`（1.0.0 的 tfm.js 在同样的文件上算的，`--make-before` 生成）比：relu、swiglu、MLP（relu 和 rsilu）**全部逐位相同，trace 也相同**；rswiglu 的输出变了（报告个数）。同一批模型上 C（NEON、可移植）= JS，0 个不同。
- c. 反面对照：rsilu.h 去掉屏障再加 `-ffp-contract=fast`（NEON 和可移植两种；clang 在 float32 的 Horner 里融合）、`NNX_TEST_BREAK=10`（double 门）：`nnx_selftest` 必须失败，并且是 FFN 探针组查出的；对照：去掉屏障但 `-ffp-contract=off` 的构建自检通过。另报目标码里 float32 fmla / fmadd 的条数（生产构建 0）。JS：rsilu.js 的 `rsiluF32` 换成“double 的 RSiLU 舍入一次”或者没有，载入 rswiglu 模型必须报 E_UNSUPPORTED（relu 模型照常载入），`selfTest()` 失败。另有 `rsiluF32` 的 46 种单处错误（`tests/lib/rsilu-f32-mutants.js`：9 个系数各 +1 / −1 ulp、7 个非平凡系数留成 double、18 处 fround 各少一处、没有 guard、max 代替选择、double 的 RSiLU 舍入一次）：先在 100 万个参照输入（一半对数均匀的 2^−40..2^41、一半随机位模式，加特殊值）上看它改没改结果；改了的，载入 rswiglu 模型必须报 E_UNSUPPORTED；没改的（等价的改法）必须照常载入；relu 模型都照常载入。
- 速度（只报，不在 run_all.sh 里）：`infer/tests/t10_bench.js --old <1.0.0 的 tfm 目录>`，新旧门在 N-C1F 大小的模型上比，见 README（要一棵 1.0.0 的树：公开仓库没有 1.7.0 以前的历史，`common/tests/ref` 里也没有 1.0.0 的文件）。
- d. 旧文件规则和重新导出：`meta.producer` 是 nnx-tfm 1.0.0 的 rswiglu 文件，Python、JS、C（测试驱动）、Node 扩展都报 E_UNSUPPORTED；Python `read_model(…, allow_old_rswiglu=True)` 读进来、`write_model` 写回去（producer 换成当前版本，modelId 和张量不变），四边都正常载入。
- 1.2.0：T10 的门对生成搬进了 `tests/lib/gate-pairs.js`（T11 也用，同一批对）；b 部分用的模型不含 1.2.0 的 qswiglu 组（`makeModels` 的默认），所以 `t10_before.json` 照旧有效。

**T11 qswiglu 和默认的 FFN**（1.2.0，`tests/t11_qswiglu.js`，约 30 秒（实测 32 秒）；`tests/lib/t11_torch.py`、`tests/lib/qsilu-f32-mutants.js`、`tests/t11_before.json`）

- a. 门：T10 的那 1,052,672 对。C 的 `ffn_act`（`nnx_test gate … qswiglu`：NEON 按每行 85 个和 13 个、可移植按 85 个）、tfm.js 的 `qswigluGateF32`、rsilu 库的 `QSiLU.qswigluGateF32`、PyTorch 的存储点模式（`model.qswiglu_f32_exact`）、PyTorch 的 float32 训练路径（CPU 上 qsilu 的 eager 和 naive 后端）、RT02 的训练门（rq_gate.py 的 `S_EAGER['0/2']`：从那个文件的源码取出 `_load_02`、`_make_s`、`_make_gate` 和常数在这里跑，不 import 它，不碰它的临时目录；核对它的 a 和 qsilu 的 a 逐位相同）：a′、c′、hid 逐位，**全部 0 个不同**。报告：double 的 QSwiGLU 门有 479,274 个 hid 不同，rswiglu 的门 839,140 个；输入覆盖 NaN、Inf、次正规数、−0 的结果、t > 1e6。MPS 不在 T11 a 里（T3 只按容差核对）；1.2.0 的审查另外测过（306 万对，不入测试）：MPS 上 qsilu 的 Metal 核、eager、编译的 tfm 门、RT02 的 eager 和编译门彼此逐位相同，和规范只在涉及 float32 次正规数（操作数、中间值或结果）的 119,730 对上不同（GPU 把次正规数冲成 0），CPU 上的各路径（含 torch.compile）0 个不同。
- b. 和 1.1.0 前后对比：T2 的模型 + T3 的 120 个结构 + qswiglu 组（共 687 个），新的 tfm.js 的段文件 sha256 和 `tests/t11_before.json`（1.1.0 的 tfm.js 在同样的文件上算的，`--make-before <1.1.0 的 tfm 目录>` 用 1.1.0 的树生成；正常运行只读生成好的 `tests/t11_before.json`；公开仓库没有 1.7.0 以前的历史，`common/tests/ref` 里也没有 1.1.0 的文件）比：relu 157、swiglu 141、rswiglu 129、MLP（rsilu 64、relu 62）**全部逐位相同，trace 也相同**；134 个 qswiglu 模型 1.1.0 都报 E_VALUE（`ffn.kind`）。清单里还记着 1.1.0 的 JS、Python、C 测试驱动对一个 qswiglu 文件（三边 E_VALUE，`ffn.kind`）和同一文件去掉 `ffn.kind`、去掉 `ffn` 的结果（三边都载入，按 rswiglu，输出 9,560 个里 7,640 个和 1.2.0 的不同）。qswiglu 组上 C（NEON、可移植）= JS（T2 另在全部构建变体上比）。
- c. 反面对照：qsilu.h（用 rsilu.h 的屏障）去掉屏障再加 `-ffp-contract=fast`（NEON 和可移植）、`NNX_TEST_BREAK=11`：`nnx_selftest` 失败，**并且 QSILU 组（位 9）报了**；去掉屏障但 `-ffp-contract=off`、生产构建：自检通过。JS：qsilu.js 的 `qsiluF32` 换成“double 的 QSiLU 舍入一次”、没有 `qsiluF32`、`COEFFS.a` 差 1 ulp：载入 qswiglu 模型报 E_UNSUPPORTED；`selfTest()` 失败（内置金标准里有 golden-kv-qswiglu），所以正常使用时**每个模型的载入都被拒绝**（E_UNSUPPORTED，报错写出第一个失败的金标准模型和原因）；只有跳过自检（测试专用的 `_noSelfTest`，T11 c 就这样测）时 relu、rswiglu 才照常载入；`qsiluF32` 的 14 种单处错误（`tests/lib/qsilu-f32-mutants.js`）改了参照输入的都被载入查出，等价的只有“去掉输入的 fround”。Python：`io.check_qsilu_consts` 对 a ±1 ulp、a 取 float32、guard 1e5 报 E_UNSUPPORTED（d 部分）。
- d. 默认值只有一个来源：`spec/schema.json` 的默认值 = tfm.js 的内嵌副本 = `NNX.DEFAULT_FFN_KIND` = 编进 C 的字段表（`nnx_test schemadefault`，NEON 和可移植，附带 schema 的 sha256）= Python 的 `spec.DEFAULT_FFN_KIND`、`nnx_tfm.DEFAULT_FFN_KIND` = `"qswiglu"`；`infer/c/nnx_schema.h`、内嵌副本是最新的；`io.write_model` 和 `NNX.buildModel` 对没写 `ffn.kind`（或没写 `ffn`）的配置写出 `"kind": "qswiglu"`；gen-random.js 和 Python 的 FFN 种类 = schema 的 enum。没写 `ffn.kind` 的文件（13 个 qswiglu 模型，含 N-C1F 大小的 2 个，19 个变体，其中 6 个连 `ffn` 都没写）：JS、C（NEON、可移植）的段文件（输出、K / V、u、trace）、Node 扩展的输出、Python 的规范形式和 float32 / 存储点模式的输出，都和明写 `"qswiglu"` 的同一文件逐位相同，modelId 相同。

---

**T12 MLP 的 0 输入跳过（JS）和多行调用**（1.3.0，`infer/tests/t12_mlp.js`，约 45 秒，6 个进程）

- a. JS = JS 1.2.0（1.2.0 的 `js/tfm.js`，仓库里的参考文件，稠密循环）：70 个 MLP（44 个随机；8 个 Wizard 大小：462-512-512-126、153-256-256-21、773-512-512-21、95-128-128-1、462-16-21、rsilu 的 462-256-256-21、无隐藏层的 153-26、无偏置的 773-64-5；18 个压力模型：−0 偏置和三分之一 −0 权重、全 0 矩阵、大权重），每个 39 行输入：密度 2–95% 的稀疏 0/1 行（夹 −0）、高斯、全 +0、全 −0、±0 混合、float32 次正规数、1e30 / 3e38（隐藏层溢出成 Inf、NaN）、NaN / ±Inf / FLT_MAX 等特殊值，另有专为两条路造的块：4 行相同（并集路径）、3 行支撑互不相交而合起来覆盖全部输入再加 1 行全 0（并集满、走行路径：`NNX_TEST_BREAK=13` 的陷阱）、4 行稠密。比输出（全部行和 rows 列表）和 trace：**0 个不同**；另一份独立写的稠密参照（1.2.0 的循环）也和新 JS 相同。forwardBatch = forward：块大小 1–9、13、16、33、K（各种尾块），offset 和带 NaN 填充的 stride，rows（含重复；`[]` 一个也不写，哨兵不变），开 trace 时 lastTraces = 单算的 trace。JS 的五条路（sparse、dense、fix0、union、rows）都要走到（实测 30 万、22 万、54 万、4.9 万、13 万次；fix0 只算 −0 偏置的重算，§5.4 c 的引理之前是 129 万次）。
- b. NaN / Inf 权重（载入选项 `[NNX._allowNonFinite]`，一个 Symbol，只给测试）：24 个模型，在一些输入列放 NaN / ±Inf，输入在这些列上是 ±0：forward、forwardBatch = 稠密参照（528 行全部含 NaN 输出），没有标志时 JS、Node 都报 E_NONFINITE，用字符串键 `_allowNonFinite`（JSON 解析出来的选项）时 JS 也报 E_NONFINITE。
- c. C 的层内核（`nnx_test mlplayer` → `nnx__mlp_layer_test`）：72 个随机的单层用例（nin 1..462、nout 1..64、K 1..13，四分之三有 NaN / Inf 权重，偏置 −0，各种输入）加构造的用例（1.3.0 两个，共 74 个；第三个是 2026-11-05 审查加的，共 75 个：nin 132、nout 40，3 行支撑不相交、合起来是全部输入，再加一个全 0 行，偏置 −0）；四种 mode（单行、块内核自己选、强制并集、强制行路径）的 double 和 = JS 的稠密参照：NEON、可移植、-O0、-ffp-contract=fast、能编过的禁用选项、trace、`mb_*`、ASan，x86_64（Rosetta）都 **0 个不同**。反面对照各自必须查出：k = 8（不重算 ±0，255 个值）、k = 12（有 NaN / Inf 权重也跳过 0 输入，8,769 个）、k = 13（行路径拿并集的个数判断有没有跳过，39 个，构造用例里 mode 1、3 各 2 个；1.4.0 的速度改动以后 fix0 用例是窄层，mode 1（自己选）逐行走 `mlp_lin`，所以加了宽的构造用例：它在 mode 1 下走块规则的行路径，k = 13 让全 0 行留下 −0，通过条件要求它查出（40 个值）。审查后的这次运行：k = 8 380 个、k = 12 8,838 个、k = 13 102 个（mode 1 的 40 个全在宽的构造用例上，mode 3 62 个））。
- d. C = JS（T2 的段文件方式）：同 a 的 70 个模型（加 rows = [] 的副本，共 140 项），单算、rows、以及 `nnx_mlp_batch` 按 1、2、3、4、5、7、8、16、K 行一块（行距加 NaN 填充），每行一个 trace。T2 的全部 17 种 arm64 构建 + x86_64 的 6 种 + `mb_union`、`mb_rows`（NEON、可移植、trace）+ ASan 的 3 种：**0 个不同，trace 相等**（每种 356 万个值、trace 构建 7.1 万个 trace）。JS 不开 trace（块内核）的段文件 = 开 trace（逐行）的。k = 8、13 必须改变 trace；k = 12 在这些（权重有限的）模型上不变，只报告。
- e. Node 扩展：forward、forwardBatch（块 1、4、7、K）= JS；trace 构建的 lastTraces = JS；API 边界两边一样：X 和 out 错开重叠（结果同不重叠）、rows = [] 和空 Int32Array（哨兵不变）、K = 0 / 1.5、stride < nIn、X 太短、offset 越界、out 太短、rows 越界、X 不是 Float32Array：E_ARG；transformer 调 forwardBatch：E_STATE；底层 `mlpBatch` 的 Y 和 X 重叠、Y 和模型内存重叠、rows 和 Y 重叠：E_ARG。
- C 的 `nnx_mlp_batch` 自己的参数检查不经过 Node（Node 先查了）：`nnx_test apitest`（T5 跑）核对 transformer 模型、别的模型的工作区：E_STATE；K = 0、stride < mlp_in、X 或 Y 是 NULL、rows 越界、X 和 Y 重叠（同址、错开）、(K − 1)·stride 或 K·mlp_out 溢出：E_ARG；合法的 rows、rows = NULL：OK。T6c 的 C 线程（4 个 pthread、各自的工作区）除了 `nnx_mlp` 也跑 `nnx_mlp_batch`，每次和单算的结果逐位比，并计入线程间比较的 sha256。
- f. Wizard 的 MLP 网络（T4 转好的 `tmp/t4/nets`，211 个）在真局面上（`wizard/positions.js`，每个网络 160 行）：JS = JS 1.2.0，forwardBatch（块 4、7、全部）= forward，Node = JS；三分之一的网络再过 C（neon、port、mb_union、mb_rows）的 `run`（含 batch）：全部 0 个不同。全部局面上的 JS = ai.js 和 C = JS 由 T4、T4b 管（JS 现在跳 0 输入，T4 照旧要求和 ai.js 逐位相同）。
- g. JS 的反面对照（`infer/js/tfm.js` 的改动副本）：不重算 ±0、对 +0 而不是 −0 偏置重算、有 NaN / Inf 权重也跳、并集路径不重算、并集只取第一行的非零输入：每种都必须在 a / b 的数据上和参照不同（实测 122、123、167、4、775 处）。
- 参照的 1.2.0 `js/tfm.js` 是参考文件 `common/tests/ref/1.2.0/tfm/js/tfm.js`（2026-12-04 起；以前在运行时从 git 历史取），读时核对它的 sha256：`common/tests/ref/MANIFEST.tsv` 记的和测试里写死的（`REF_SHA256`）都要对上；文件不在、没列在清单里或内容不对时 T12 报错退出，写明是哪个文件。结果里的 `ref` 是 `"1.2.0"`。
- 测速不在 T12 里：`infer/tests/t12_bench.js --old <1.2.0 的 tfm 目录>`（只报，单进程，不 nice，轮换顺序，中位数和最小..最大）：a. JS 1.2.0（稠密循环）、现在的 JS、去掉路径计数器的 JS 在全部 211 个 Wizard MLP 网络（每个 160 行真局面）和随机的 773-512-512-21、462-512-512-126（各种密度）上；b. 11 个 Wizard 网络（1.3.0 的 5 个，加 2026-11-05 审查补的 462-128-128-126、462-128-128-21、462-8 / 16 / 32-21、153-16-16-21）的 640 行真局面和稠密高斯行上，单算对 K = 1、8、32、128 的批量（JS、Node、C 的 `nnx_test bench`，C 每种组合一个进程）；`--old` 的树有 `nnx_mlp_batch` 时（1.3.0 起）也测它的 C 批量（K = 8、32），给出“新批量 / 旧批量”（1.4.0 的速度改动：`--old` 指改动之前的 1.4.0 的树）。这个测速要一棵完整的旧树（公开仓库没有 1.7.0 以前的历史，`common/tests/ref/1.2.0` 只有 1.2.0 的 `js/tfm.js`）和 Wizard 项目（没设 `WIZARD_ROOT` 时写跳过的记录，退出码 77）。结果见 README。
- 1.6.0：稠密参照按 act 的名字取激活函数（relu、rsilu、qsilu、tanh；不认识的报错；以前只分 relu 和“别的一律当 rsilu”）。a、d、e 的模型最后多一个 tanh 的 462-256-256-21（a、e 71 个模型，d 142 项，每种构建 357 万个值）；1.2.0 的 JS 读不了 tanh，所以这个模型在 a 里只和稠密参照比。

**T14 MLP 的激活 qsilu**（1.4.0，`tests/t14_qsilu.js`，约 1 分钟，6 个进程）

- a. 激活本身：1,056,860 个 double（特殊值 ±0、±Inf、NaN、次正规数、1e6 两边、FLT_MAX 和它舍入成 Inf 的界、1e300 等 42 个；`qProbeD()`；26 万个 [−4, 4) 里的值（D·t + 2 融合约 40 个里改 1 个）；26 万个每种指数都有的 double；26 万个 [2^-30, 2^26) 的；26 万个 float32 值）。比：C 的 `mlp_act`（`nnx_test act`：NEON 按每行 85、64、13 个（两两一对和标量尾巴），可移植 85、13，-O0，`-ffp-contract=fast`（NEON、可移植），trace 构建；Rosetta 里的 x86_64、x86_64 + FMA + fast），tfm.js 的 qsilu MLP 调的函数（核对它就是 `QSiLU.qsilu`），tfm.js 自己的 double QSiLU，PyTorch（`tests/lib/t14_torch.py act`：`MlpModel.activation` 在 float64 上，后端 auto、eager、naive；qsilu.py 的 numpy 参照；存储点模式的 z）：y 和 z = f32(y) **全部 0 个不同**。relu、rsilu 经同一个 `nnx_test act`（NEON、可移植）也 = JS。float32 训练路径（`MlpModel.activation` 在 float32 上，eager、naive）= qsilu.py 的 `qsilu_ref_f32` = `QSiLU.qsiluF32`，逐位；它和规范的 z（double 版舍入）有 184,188 个不同（只报，训练本来就是 float32）。覆盖：y 有 NaN、Inf、次正规数、−0，t > 1e6，z 有次正规数、溢出成 Inf。
- b. 模型：66 个 qsilu MLP（40 个随机、8 个 Wizard 大小（462-512-512-126、153-256-256-21、773-512-512-21、95-128-128-1、462-16-21、无偏置的 773-64-5、无隐藏层的 153-26、9-7-5-3）、18 个压力模型：−0 偏置和权重、全 0、大权重），每个 39 行（同 T12 的行：密度 2–95% 的稀疏 0/1、高斯、±0 行、次正规数、1e30 / 3e38、NaN / Inf / FLT_MAX，并集路径和行路径的块）。JS = 独立写的稠密参照（完整顺序、tfm.js 自己的 QSiLU）；forwardBatch = forward（块 1–9、13、16、33、K，带填充的 stride，rows，rows = [] 不写，开 trace 时 lastTraces = 单算的）；JS 的五条路都走到。C = JS（T12 d 的方式，含 `nnx_mlp_batch` 按 1、2、3、4、5、7、8、16、K 行一块）：T12 d 的全部构建（arm64 17 种、`mb_union` / `mb_rows` 6 种、ASan 3 种、x86_64 6 种）**0 个不同，trace 相等**（每种 291 万个值，trace 构建 6.7 万个 trace）；`NNX_TEST_BREAK=16` 必须改变（实测 trace 4.6 万个、输出 82 万个值）；去掉屏障加 `-ffp-contract=fast` 的构建在这些模型上没改变任何输出（只报：clang 没在 `mlp_act` 里融合，探针在别处查出）。Node 扩展 = JS（forward、forwardBatch、trace，`info.act` 是 qsilu）。PyTorch（`t14_torch.py models`）：按规范顺序求和、用 `MlpModel.activation` 的 float64 前向 = JS，**逐位**；model.py 自己的 float64 + 存储点前向在 1e-6·(1 + |y|) 以内（215,046 个值里 4,877 个 float32 输出差一位：torch 矩阵乘的求和顺序）；float32 前向在 1e-3 以内（非压力模型、没有特殊值的行）；载入后再导出 = 原文件（sha256、modelId）。训练冒烟（`t14_torch.py train`）：40 步 AdamW 损失降 > 20%、梯度有限、eager 和 naive 的反向（float64）一致、x = 0 处导数 1/2；MPS 前向和一步 SGD 与 CPU 差 < 1e-4；torch.compile(fullgraph=True) = eager。
- c. 和 1.3.0 前后对比（1.3.0 的树（含审查过的无分支扫描）里要用的 28 个文件存成参考文件 `common/tests/ref/1.3.0`（2026-12-04 起；以前在运行时从 git 历史取），T14 按 `common/tests/ref/MANIFEST.tsv` 核对每个的 sha256，`js/tfm.js`、`golden.json` 另外和测试里写死的 sha256 比，再按原来的路径拷进 `common/tmp/t14/v130`（先清空）；编 1.3.0 的 C 测试驱动；结果里的 `ref` 是 `"1.3.0"`）：66 个 relu / rsilu MLP（41、25；同 b 的结构和行，act 换成 relu、rsilu）：JS 1.3.0 = 现在的 JS（单算、rows、批量、trace）；C 1.3.0（neon、trace）的段文件 = 现在的 JS = 现在的 C（trace）。1.3.0 的 6 个金标准 = 现在的前 6 个，逐字相同，1.4.0 只多了 `golden-mlp-qsilu`（之后的版本又在后面加了用例：T14 c 现在核对加的是 `golden-mlp-qsilu`、`golden-kv-rmsnorm`、`golden-ctx-rmsnorm-bias`、`golden-mlp-tanh`）。1.3.0 的读法（JS、Python、C）读 act qsilu 的文件：都报 E_VALUE，位置 `act`。
- d. 反面对照：`NNX_TEST_BREAK=16`、qsilu.h 去掉屏障加 `-ffp-contract=fast`（NEON、可移植）、qsilu.h 的副本里把 `qsilu_d` / `qsilu_d2` 的 D·t + 2 写成 fma（NEON、可移植）：`nnx_selftest` 失败，QSILUD 组（位 10）报了；qsilu.h 的副本里 a 加 1 ulp：自检失败，载入 qsilu MLP 报 E_UNSUPPORTED，relu、rsilu MLP 照常载入；对照（去掉屏障但 `-ffp-contract=off`、生产构建）：自检 0。JS：`QSiLU.qsilu` 换成舍入成 float32、没有 `qsilu`、`COEFFS.a` 差 1 ulp：载入 qsilu MLP 报 E_UNSUPPORTED；`selfTest()` 失败（内置金标准里有 golden-mlp-qsilu），所以正常使用时**每个模型的载入都被拒绝**；只有跳过自检（测试专用的 `_noSelfTest`，T14 d 就这样测）时 relu、rsilu MLP（和前两种情形下的 qswiglu transformer）才照常载入；`tests/lib/qsilu-d-mutants.js` 的 15 种写法（§2.7）在 100 万个参照输入上改了结果的 13 种全部被查出，2 种等价的照常载入（最难查的是 max 代替选择：只在 −0 上不同，探针里 1 个）；浏览器顺序只载 crexp.js、rsilu.js、sha256.js 时 tfm.js 报“需要 qsilu.js”（bundle 照常）。Python：`io.check_qsilu_consts` 拒绝 a ±1 ulp、a 舍入成 float32、guard 1e7；`qsilu.json` 的副本里 a 不对时 `read_model` 读 qsilu MLP 报 E_UNSUPPORTED（relu 照常）；a 差 1 ulp 的 qsilu.py 副本：`MlpModel(act qsilu)` 报 E_UNSUPPORTED。
- e. 格式和版本：schema 的 MLP act 可选值以 relu、rsilu、qsilu 开头（1.6.0 在后面加了 tanh，由 T21 e 核对），默认 relu，JS 的内嵌副本、C 编进去的表（`nnx_test schemadefault`，NEON 和可移植）、Python 的 `MLP_ACTS` / `DEFAULT_MLP_ACT`、`tools/gen-random.js` 的 `MLP_ACTS` 都和 schema 一样；生成的文件（schema 的 JS 副本和 C 头、金标准、探针、bundle）是最新的；JS、Python、C、Node 扩展的版本相同；`write_model` 写出 act（没写时写 relu）和 producer `nnx-tfm <这个版本>`（1.5.0、1.5.1 时这两处是跟着库的版本改的字面量，1.5.0 那次是 2026-11-22 定的；1.6.0 起不再写死，从 tfm.js 的 `VERSION` 取，可选值也不再写死成三个）；`infer/tools/inspect.js` 显示 act qsilu；T1 有 q10、v-mq（ok）和 q11、q12（E_VALUE）。

**T13 head dim 8 的两行注意力（C）**（1.3.0，`infer/tests/t13_attn.js`，约 37 秒，6 个进程）

- a. 内核：`nnx_test attn`（→ `nnx__attn_test` → 生产的 `att_head`；scale 必须是有限的正数，否则 NNX_E_ARG）上 3,000 个随机记录，另加 64 个 ±0 记录（自己的种子：q 行是 +0 对负的 key 或 −0 对正的 key，候选自己的 key 也是，分数的积全是 −0，分数必须是 +0；有的 V 列全是 −0，输出必须是 +0；审查发现 -fno-signed-zeros 构建在这里出过 −0，见 §5.4 f）：dh 8（7,755 行）和 1、2、3、4、5、7、9、12、16、24、32；1..40 个 key（22 = N-C1F）；每个记录 1..17 行查询（奇数行有尾巴：3,560 对、635 个单行，含 ±0 记录）；一半带候选自己的 k、v；值有高斯、0/1 加 −0、大尺度，以及 ±0、NaN、±Inf、±FLT_MAX、float32 次正规数、1e30 的混合（分数有 ±Inf、NaN，M = −Inf，p 是 NaN 或 0，输出有 NaN、Inf、−0、次正规数），scale 是 1/√dh 和别的值。每个记录 mode 0（一行一行）和 mode 1（前向的选法）都算：分数、p、M、z、舍入之前的输出、float 输出 = 严格的 JS 参照（`infer/js/tfm.js` 的循环、crexp），NaN 只比“是 NaN”；mode 0 = mode 1 **连 NaN 的位模式也一样**。构建：T2 的全部 17 种 arm64 构建、ASan 的 3 种、Rosetta 里的 x86_64 6 种：**0 个不同**。
- b. 模型：C = JS（T2 的段文件方式，trace 开）：150 个随机 transformer（120 个 dh 8，heads 1..8，四种 FFN，1..4 层，C 取 1、2、3、5、8、13、22、31、40；30 个 dh 1、3、4、7、9、16），每个上下文的候选 1、2、3、5、7、8、9、16、17 个，一批和逐个都算；N-C1F 大小 8 个（relu、swiglu、rswiglu、qswiglu × 2、3 层）；24 个压力模型（dh 8；大权重、−0、全 0；±0、次正规数、1e30 / 3e38 的输入）。比输出、K/V、u、单算和批量的候选、trace，a 的全部构建：**0 个不同，trace 相等**。
- c. Wizard 网络（T4 转好的 `tmp/t4/nets` 里全部 dh 8 的 transformer，68 个，59 个有候选头，C 是 13、14、16、22），0/1 输入：neon、port、trace、trace_port、asan = JS；break14、break15 必须改变它们的 trace（两行核确实在 Wizard 网络上跑）。真局面上的 C = JS、C = native-fwd 由 T4b 管。
- d. Node 扩展：92 个模型（62 个 dh 8）的上下文、单个和批量候选 = JS，trace 构建的 trace = JS。
- e. 反面对照（trace 构建）：`NNX_TEST_BREAK=14`（两行核的分数按 e 倒序求和）、`15`（两行核的输出先加候选自己的项）：a 里只有 mode 1、只有 dh 8 的记录（15：只有带自己的项的记录）不同，mode 0 仍等于参照；b、c 里只有 dh 8 的模型 trace 变了；`nnx_selftest()` 失败在 SCORE / ATTOUT 组。别的构建的 `nnx_selftest()` 都是 0。
- 测速不在 T13 里：`infer/tests/t13_bench.js --old <1.2.0 的 tfm 目录>`（只报，T8 C 部分的做法：经 Node 扩展、单线程、真局面，每轮三者轮换，比值是每轮比值的几何平均）：a. N-C1F、bid4-kv-L3 上 C 1.2.0、现在的 C、native-fwd 的上下文、批量候选、单个候选（2026-11-05 起每边都传预先分配的输出数组；原来 tfm 这边每次新建，约多 0.3–0.4 µs），另加 T8 的鹦鹉 MLP；b. 随机结构（d 32 / 64、C 8 / 32、dh 8 / 16 / 32、qswiglu）上新旧 C。结果见 README。单个候选的分解：`infer/tests/t13_prof.js [--tree <别的 tfm 目录>]`（只报）在 `infer/tmp/` 里编两个带探针的副本（本树或 `--tree` 的 C 库和 Node 扩展；`runs/native-fwd/src` 的拷贝，用它自己的编译选项），探针读 CNTVCT_EL0（前面加 `isb`，让前面的指令做完再读），两边在同样的地方累计 12 段：候选 token、LayerNorm、QKV 投影、QKV 转换、K / V 转 double、注意力、输出投影、残差、FFN 的两个线性层和激活、输出层；另记整个 Node 函数、前向本身和 JS 看到的调用时间（差就是参数检查和调用开销）。做法同 T13 的测速（每个决策先算上下文，再算它的第一个候选，K / V 在缓存里）；另报不带探针的单个候选时间（本树的扩展、`m.cand`、native-fwd）。结果见 README。测速和分解都要 Wizard 项目（没设 `WIZARD_ROOT` 时写跳过的记录，退出码 77），测速还要一棵完整的 1.2.0 树（公开仓库里没有）。

**T18 RMSNorm**（1.5.0，`tests/t18_rmsnorm.js`、`train/tests/t18_rms_py.py`）

- a2：LayerNorm 一点不动：金标准（`spec/golden/golden.json`、tfm.js 的内嵌副本、`infer/c/nnx_golden.h`）的前 7 个用例和 Metal block 开发时 1.4.0 的最后状态（加 RMSNorm 之前）逐字节相同（2026-12-04 起，那时的文件存成参考文件 `common/tests/ref/1.4.0-metal`，按测试里写死的 sha256 和 `MANIFEST.tsv` 核对，以前在运行时从 git 历史取；结果里的 `ref` 是 `"1.4.0-metal"`），后面只多两个 RMS 用例（1.6.0 起再后面是 `golden-mlp-tanh`：T18 的 `LATER_GOLDEN` 列出以后的版本加的）；那时的每个 T1 用例（参考文件里是它的 `index.json` 和 749 个用例文件的 sha256 表 `cases.sha256.tsv`）按 “what” 对上，结论不变（只有 s053、s226、s408 改成合法的 RMS 用例）；`infer/c/nnx_probe.h` 只多了行（RMS 组的；1.6.0 起还有 TANH 组的），那时的行都还在（开头的说明、enum 那一行、`NNX_PR_SCRATCH`、`NNX_PR_VALUES` 除外）。
- schema：编进 C 的 norm 表（`nnx_test schemadefault`，NEON 和可移植）= Python 的 spec = JS 的字段表 = gen-random 的 NORMS；生成的文件都是最新的。
- kernel：至少 20 万行过 `nnx_test norm`（生产的归一化内核），在 neon、port、neon_O0、contract_fast、port_contract_fast、trace、asan 构建（有 Rosetta 2 时另加 x86_64 的两种）里 = JS 的 `rmsNorm` = 测试里另写的 double 参照（§5.2 (3b)）：ms、r、舍入之前的输出和 float 输出逐位（NaN = NaN）；d 1..128，eps 2^-126..0.1，bias 关和开，各种行（高斯、带 −0 的 0/1、全 ±0、float32 次正规数、1e30 / 3e38、±Inf、常数行）。
- models：T2 的 rmsnorm 组在 ASan、ASan trace、ASan 可移植、trace 构建上 C = JS（含 trace），Node 扩展（生产和 trace）= JS；JS 和扩展的 `info.norm` 一致；4 线程 = 1 线程。
- t1rms：RMSNorm 的 T1 用例在 C、JS、Python 三边结果和错误位置一样。
- mutants：JS 的 `rmsNorm` 的 13 种单处错误 J1–J13 都必须改变 rmsnorm 组的某个输出或 trace（运行本身正常结束），空的对照 J0 不能有差别；C 的 `NNX_TEST_BREAK=17`–`28` 都必须让 `nnx_selftest` 在 RMS 组失败。
- Python（`t18_rms_py.py`，只用 CPU）：bias 关和开的 RMS 配置不带关键字 `model_from_config` 建出 RMS 模型，export → load 得到 RMSNorm 模块，状态（含额外状态）和输出逐位相同，写出的 norm 块是规范形式；和配置矛盾的关键字报错（`load` 报 E_ARG），一致的照常；1.4.0 的关键字路线建出同样的模块和参数，`model.config` 保留 1.4.0 的写法（§6.1）；LayerNorm 模型 export → load 逐位相同。fit 的 Trainer 训 RMS 模型 2 步，导出的文件读回来是 RMS 模型。`spec.validate` 的 norm 块：规范形式、错误码和位置，身份文本里等于默认值的 bias 不留痕迹，kind 把身份分开。

**T19 默认的 block 后端和 fit 1.2.0**（1.5.0，`train/tests/t19_default.py`、`train/tests/t19_site_lint.py`；只用 CPU，在 `run_all.sh` 里；MPS 的那一半是 `train/tests/t19_default_mps.py`，不在 `run_all.sh` 里）

- b1：LayerNorm、RMSNorm（bias 关和开）的默认模型和明写 `"torch"` 的模型，状态、输出、梯度逐位相同；`block_backend_info()` 是 {requested "default", default "auto", used "torch", reason "device: cpu"}；拷贝、整个模型的存读、导出再读都没有注册；没有任何警告，没 import `nnx_tfm.metal`；全局随机数状态和 `"torch"` 的一样。b1t：默认表的一项改成 `"torch"` 时只影响这一种归一化。named：明写的 `"auto"` 每种原因警告一次，`"metal"` 报 E_UNSUPPORTED。plan：plan.py 那一处改动的单元测试（`"default"` 退回不警告，`"auto"` 警告一次）。
- fit（f1–f13，用一个假的 Metal 臂）：同一种子的 PyTorch 臂和 Metal 臂的设置正好差 `block_backend_used`、`tuning_sha256`；不同种子的两个 PyTorch 臂不差；跨后端的续跑报 SettingsMismatch（不给 metal_shape 时在第一次前向之后、反向之前；给了时在构造时），同一个 Trainer 再调 `fit()` 也照样拒绝；metal_shape 和第一次前向不一致报 FitError；MlpModel 记 ("n/a", None)；调优缓存的位置；FIT_VERSION 1.2.0；验证以后不再读后端（f10）；metal_shape 是只管运行的字段（f11）；第一次前向没跑 block 记 ("n/a", None)（f12）；在任何前向之前存的检查点记 (None, None)，给不给 metal_shape 都能续跑（f13）。
- mech：把 model.py 的设备判断换成假的“在 MPS 上”（张量都还在 CPU），核对注册的时机（只在整个模型的移动里，不在 forward、反向、eval、compile 里）、探针只跑一次、拷贝沿用注册、写错的 `NNX_METAL_TUNING` 在注册时抛 JSONDecodeError 并留下原因（下一次注册或移动时清掉）、新进程里读整个模型时重新注册。extra：`RMSNorm.set_extra_state` 在 CPU 上的状态（int64、float32、float64 的对的状态收；别的 bias、别的归一化、形状不对、复数、不是张量的都拒绝）。
- `t19_site_lint.py`：`{common,infer,train}/tests/`、`{common,infer,train}/tests/lib/`、`{common,infer,train}/tools/` 里每个建模型的地方（TfmModel、model_from_config、load）要么明写 `block_backend`，要么在 `train/tests/t19_sites.tsv` 的清单上（清单在 1.5.0 改动之前写好，只放只用 CPU 等理由的地方）。
- T19M（MPS，在安静的 GPU 上单独跑）：配置 P 的默认模型由 fit 的 Trainer 移到 MPS、开 compile 训一步：一张图、没有断图、用了 Metal，损失和明写 `"auto"` 的逐位相同（两种归一化）；默认设置的 torch.compile 在 B 64、37 上和 eager 一致；整个模型存了在新进程里读回能跑；训练时 dropout > 0 不出声地退回；明写 `"torch"` 是 PyTorch 的 block；一部分一部分挪到 MPS 的模型没注册、原因提到 model.to；state_mps：挪到 MPS 的状态字典和 `map_location="mps"` 读的状态都能严格读进 CPU 和 MPS 上的模型；settings：设置记录的两项。Metal block 第 4 步（DESIGN-metal.md §10.2）在 1.5.0 的树上跑过一次（2026-11-23，配置 P 的 JSON，K 1），9 个部分都过（DESIGN-metal.md §2.1）。

**T20 新进程里反序列化的模型**（1.5.1，`train/tests/t20_unpickle.py`，在 `run_all.sh` 里，T19 之后；CPU 部分约 26 秒（子进程最多 4 个同时跑，`--workers` / `T20_WORKERS`），MPS 部分约 14 秒（CPU 部分跑完以后才开始；11 个子进程一个接一个，它们自己记的时间合计约 11 秒，另有每个子进程的启动），含 MPS 共约 40 秒（加了 threads 部分和 helpers 的编译检查以后 2026-11-25 量的），`SKIP_MPS=1` 或没有 MPS 时跳过，`SKIP_COMPILE=1` 时跳过编译部分；跳过的部分记成跳过的记录，列在 `skippedParts` 里：`parts.mps`、`parts.compile`、`parts.helpers.compiled`）
- 每个部分在新的子进程里跑（`python -I -B t20_unpickle.py --child …`），临时文件在 `train/tmp/t20`。每个读模型的子进程先核对自己是新的：没 import 过 `qsilu`、`rsilu`，import nnx_tfm 以后 `_QS`、`_RS` 都是 None。整个模型用 `torch.load(…, weights_only=True)` 在 safe_globals（T19 的那几个类加 `MlpModel`）里读，`get_unsafe_globals_in_checkpoint` 核对文件要的不超出这张表；`weights_only=False` 是另一条路。比较都是逐位（dtype、形状、原始字节）。每个建 TfmModel 的地方都明写 `block_backend`（构造处的 lint 照旧通过，清单不加行）。safe_globals 的类按名字（`SAFE_NAMES` 的字符串）用 importlib 取，不直接写 `TfmModel` 这个名字：直接写会被 lint 的引用规则算成没列出的引用，要在 `t19_sites.tsv` 加一行，计划不让加；这些类只进 safe_globals，从不调用，所以这是 lint 规矩的一个有意的例外。
- make：在 CPU 上按种子建 26 个模型（TfmModel 的 relu、swiglu、qswiglu、rswiglu × layernorm、rmsnorm，加 qswiglu 的 rmsnorm 带 bias，每个 float32 和存储点模式；明写 `block_backend="torch"` 的 qswiglu layernorm 和 rswiglu rmsnorm，float32（明写的后端不重新注册，门也得载入；`SKIP_MPS=1` 时也查得到）；MlpModel 的 relu、rsilu、qsilu，float32 和存储点模式）和一个明写 `"auto"` 的模型，存整个模型（`torch.save`）和 `pickle.dumps` 的字节，记下输入和输出；另存两个公开的精确门在随机输入和 0、−0、float32 的次正规数、很小、很大（超出 float32 和 1e6 的 guard）、±inf、nan 两两组合上的输出，作“别的进程算的参照”。
- routes：每条路、每组一个新的子进程（5 组：relu / swiglu 的 TfmModel 和 relu 的 MlpModel；qswiglu 的 TfmModel；rswiglu 的 TfmModel；qsilu 的 MlpModel；rsilu 的 MlpModel；所以一个类或一个门的载入盖不住另一个的缺陷）。路：load_wo、load（`weights_only=False`）、pickle、deepcopy 和 copy（读进来以后把 `_QS`、`_RS` 设回 None 再拷贝，只跑拷贝）、spawn（模型作为 spawn 的 Process 的参数传给孙进程，孙进程在 import 时记下自己是新的，经 ForkingPickler 反序列化，把输出的字节传回来）。load_wo、load、pickle 每读一个模型之前把 `_QS`、`_RS` 设回 None（模块还在 `sys.modules` 里），所以每个模型自己证明它的载入，前一个用例盖不住（spawn 按组）。每个模型：读完、前向之前，它要的门已经载入，另一个没有（relu、swiglu：前向以后也都没有）；输出和 make 的逐位相同；前向里没有载入的调用（除 spawn 外，子进程核对是新的以后包住 `qsilu_module`、`rsilu_module`、`_load_gate`、`_import_by_path` 数次数：存储点模式的前向必须调私有的 `_qswiglu_f32_exact` / `_rswiglu_f32_exact`，不调公开的）。spawn 这条路对 TMPDIR 的长度敏感（torch 在 macOS 上的限制，和本库无关）：模型传给 spawn 的孙进程时，torch 经共享内存管理器传张量，管理器在 TMPDIR 下建 Unix socket，macOS 上 socket 的路径最长 104 字节，所以 TMPDIR 太长时 spawn 的用例都失败（序列化 TypedStorage 时报错，TMPDIR 里留下 `torch-shm-dir-*`；2026-11-25 量的：TMPDIR 58、64 个字符没事，76、93 个字符失败）。`run_all.sh` 不设 TMPDIR，T20 的子进程（compile 的除外，见下一条）沿用调用者环境里的；macOS 默认给每个用户的 TMPDIR 是 49 个字符，不受影响（TMPDIR 很长时先把它改短再跑）。TMPDIR 超过 60 个字符时 `run_all.sh` 一开始打一行警告（2026-12-04 起）。
- compile（C2）：包住 `qsilu_module`、`rsilu_module`、`_load_gate`、`_import_by_path` 数调用次数；qswiglu、rswiglu 的 TfmModel 和 qsilu、rsilu 的 MlpModel 一个一个来（读之前把 `_QS`、`_RS` 设回 None），先 `torch.compile(fullgraph=True, dynamic=False)` 的前向，再 eager 的（和 make 的逐位相同）：两次前向里都没有载入的调用，1 张图、0 个断图；最后在这个子进程里构造同样的模型（这时才构造，构造载入门盖不住上面的前向），装进反序列化的状态，同样编译：输出逐位相同。inductor 的缓存和 TMPDIR 在 `train/tmp/t20/compile`，编译用 1 个线程。
- error：`_QSILU_PY`、`_RSILU_PY` 指向不存在的文件：读 qswiglu、rswiglu 的 TfmModel 和 qsilu、rsilu 的 MlpModel 在载入时就报错，类型和同样设置下构造报的一样（FileNotFoundError）；relu 的 TfmModel、MlpModel 照常读、照常算，没 import 门的模块。然后是坏了的库：`_QSILU_PY`、`_RSILU_PY` 指向 `common/rsilu/python/qsilu.py`、`rsilu.py` 的副本，只把 “TMAX = 1e6” 那一行改成 1e5（import 得进来，常数核对不过）：同样四个模型在载入时报 NnxError E_UNSUPPORTED，消息和构造报的一样（每个之前 `_QS`、`_RS` 设回 None，`sys.modules` 里的 `qsilu`、`rsilu` 去掉）。
- named：明写 `"auto"` 的模型在新进程里保留它的 token，读完门已载入（不管什么后端，`__setstate__` 都载入），前向报 NnxError E_STATE（“not registered in this process”；1.4.0 起的规矩，DESIGN-metal.md §2.1）。
- helpers：新进程里不建模型，直接调公开的 `qswiglu_f32_exact`（只载入 qsilu，`_RS` 还是 None），再调 `rswiglu_f32_exact`：输出和 make 的逐位相同。然后（没设 `SKIP_COMPILE` 时）两个都在 `torch.compile(fullgraph=True, backend="eager")` 里跑：各 1 张图、0 个断图、输出逐位相同（载入的快路径只读全局变量，不拿锁）。
- threads（1.5.1，第一次载入的锁；2026-11-26 加了 reload、reentry、forkmid、forkself）：七个新的子进程，只用 CPU，靠“按住”做成确定的，不靠碰巧的时机：trace 函数（线程级的 `threading.settrace`，或线程自己的 `sys.settrace`）在 qsilu.py / rsilu.py 每次执行时在第一行（start）和 “_METAL_SRC = ” 那一行（mid：常数和参考函数之后，Metal 源码、自定义算子和公开的 qsilu / qswiglu、rsilu / rswiglu 之前）按住，forkmid 另在 “_BACKENDS = ” 那一行（late：自定义算子和 register_vmap 的规则之后）和模块的最后一个语句（end）按住；audit hook 数库文件执行了几次（只看不改）；race、flag、reentry、forkmid、forkself 里线程跑着时 `sys.dont_write_bytecode` 设成哨兵值 7。race：8 个线程在一道 Barrier 后同时 `pickle.loads` qswiglu layernorm、rswiglu rmsnorm 的 TfmModel 和 qsilu、rsilu 的 MlpModel（各两个线程，两处各按 50 毫秒）再跑前向：哪个线程都不出错，输出和 make 的逐位相同，每个库只执行一次，`_QS` 就是 `sys.modules["qsilu"]`、`_RS` 就是 `sys.modules["rsilu"]`，再调 `qsilu_module()` / `rsilu_module()` 得到同样的对象，标志回到 7（没有锁时别的线程拿到执行了一半的模块：载入或前向时 AttributeError）。flag：线程 A 调 `qsilu_module()`（第一行按 50 毫秒，再等到 B 开始执行，最多 1 秒）；A 执行起来以后线程 B 调 `rsilu_module()`（按 150 毫秒，再等到 A 的调用返回，最多 1 秒）：两个都得到完整的模块，各执行一次，最后标志是 7（没有锁或每个库一把锁时，B 存下的是 A 设的 True、最后恢复的也是它：True）。fork：一个线程拿着 `_GATE_LOCK` 时主线程 `os.fork()`；孙进程里锁是空的（`acquire(blocking=False)`），`signal.alarm(20)` 下 `qsilu_module()` 得到完整的模块（退出码 0）；子进程放开线程，最多等孙进程 60 秒（超时就杀掉它，算失败），自己的锁还是 fork 之前的那把。Python 3.14 对多线程进程里 fork 发的 DeprecationWarning 只记下，不算失败（下面每次 fork 也是；孙进程都经管道报结果、`os._exit` 退出，最多等 60 秒）。reload（门的状态经得起 reload）：midload：线程 A 执行 qsilu.py 时在 mid 按住，主线程做一次 `importlib.reload(model)` 和一次 superreload（IPython 的 %autoreload：模块的命名空间除 `__name__`、`__loader__` 外清空，再 `importlib.reload`）；`_GATE_LOCK` 还是 A 拿着的那把，线程 B 的 `qsilu_module()` 0.3 秒后还在等，放开 A 以后拿到 A 的模块（只执行一次）。plain、super：`pickle.loads` qswiglu layernorm 的 TfmModel 和 rsilu 的 MlpModel，再做两次 `importlib.reload` / 两次 superreload：`_QS`、`_RS`、`_GATE_LOCK` 还是原来的对象，以前读的模型和之后读的模型的输出都和 make 的逐位相同，库不再执行。copies：再 import 一份 `nnx_tfm.model`（先去掉 `sys.modules` 里的那一项），两份共用 `_QS`、`_RS` 和锁；一个线程拿着这把锁时主线程 fork，孙进程里每一份的 at-fork 钩子各跑了一次（数 `_new_gate_lock_after_fork` 的调用，钩子按名字找它），两份都在同一把新的、空的锁上。reentry：主线程自己的 trace 函数在 qsilu.py 执行到 mid 时调 `qsilu_module()`：NnxError E_STATE（“loaded again by the thread that is executing it”），这时 `_QS` 还是 None；catch（trace 函数吞掉它）：外面那次载入得到完整的模块，执行一次；propagate（抛出去）：外面那次载入也报 E_STATE，`sys.modules` 里没有 qsilu，`_QS` 是 None，之后再载入重新执行、完整（共执行两次）；两种最后标志都是 7，`_LOADING` 是空的。forkmid：start、mid、late、end 各一次：线程 A 执行 qsilu.py 时在那里按住，主线程 fork；孙进程 `pickle.loads` qsilu 的 MlpModel（输出和 make 的逐位相同），`_QS` 就是 `sys.modules["qsilu"]`、完整，标志是 7，`_LOADING` 是空的；然后放开 A，A 执行完（`_QS` 和 `sys.modules["qsilu"]` 是 A 的模块，标志 7）；下一处之前把 `_QS` 设回 None、去掉 `sys.modules` 里的 qsilu（子进程里共执行 4 次）。forkself：执行 qsilu.py 的线程自己在 mid 从它的 trace 函数里 fork：孙进程里执行接着做完（线程的 ident 相同），载入得到完整的模块，它就是 `_QS` 和 `sys.modules["qsilu"]`，只执行一次，`_LOADING` 是空的，标志 7，在那里 `pickle.loads` 的 qsilu MlpModel 输出逐位相同；子进程自己的载入也完整。
- mps：make（MPS 上）建 qswiglu、rswiglu × layernorm、rmsnorm 的 float32 TfmModel（默认的移到 MPS 走 Metal，在 CPU 上和在 MPS 上各存一份整个模型，另有 `"torch"` 的双胞胎）、qsilu、rsilu 的 MlpModel、一个 dropout 0.1 的 qswiglu 模型；然后每项一个新的子进程（default、saved、torch、mlp 按门各一个，共 10 个）：default（CPU 上存的移到 MPS，Metal）、saved（MPS 上存的）、torch（双胞胎在 MPS 上）、mlp、fallback_dropout（默认的模型在训练模式里因为 dropout 退回 PyTorch：和之后在同一个子进程里同样种子的 `"torch"` 双胞胎逐位相同）、fallback_disable（`NNX_METAL_DISABLE=1`，eval：和 make 里双胞胎的输出逐位相同）。每读一个模型之前把 `_QS`、`_RS` 设回 None；都要读完门已载入、输出逐位相同、`block_backend_info()` 的 used 是该是的那个。
- 1.6.0（MLP 的 tanh，第三个门的库 `common/rtanh/python/rtanh.py`：模块 `rtanh`、`model._TS`、`model.rtanh_module()`）：named（它测的是 TfmModel）以外的每个部分都加了 tanh。每个读模型的子进程也核对没 import 过 `rtanh`、`_TS` 是 None。make：28 个模型（加 tanh 的 MlpModel，float32 和存储点模式）；routes：第 6 组 tanh 的 MlpModel（6 条路 × 6 组，36 个子进程），数调用次数时也包住 `rtanh_module`；compile：加 tanh 的 MlpModel，float32 的和 float64 加存储点模式的（走 `rtanh_torch`），6 个模型都是 1 张图、0 个断图；error：缺文件和坏库（rtanh.py 的副本里 q10 大 1 ulp）都包括 tanh 的 MlpModel，另有 brokenjson（原样的 rtanh.py 旁边放一份 q10 大 1 ulp 的 rtanh.json：库自己的核对报 E_UNSUPPORTED，和构造一样）；helpers：另调 `model.rtanh_module().rtanh_torch`（eager，没设 `SKIP_COMPILE` 时也编译）；threads：race 10 个线程（加 tanh 的 MlpModel），flag 另做 rtanh 和 qsilu 的两种先后，fork 的孙进程也载入 rtanh，reload 也核对 `_TS`，flag、reentry、forkmid、forkself 也对 rtanh.py 各做一遍；mps：加 tanh 的 MlpModel（11 个子进程）。
- 有没有牙（变异检查，在临时的树副本里跑；记录是开发记录，不在本仓库）：1.5.0 的 `model.py` 上 routes、compile、error、named（读完门没载入；E_STATE 照旧）、helpers、threads、mps 都失败；去掉 `MlpModel.__setstate__` 只有 MLP 的门的用例失败；去掉 `TfmModel.__setstate__` 里的载入只有 TfmModel 的门的用例失败（named 也是）；改成在前向里载入（设计 b）时 compile 失败（dynamo：spec_from_file_location 被跳过），读完门没载入、前向里有载入的检查和 error、named 也失败；公开的精确门不载入时只有 helpers 失败；存储点模式的前向改调公开的精确门时，存储点模式的 TfmModel 在 routes 里失败（前向里有载入的调用，输出不变）；float32 的前向和 MLP 的激活里调载入的函数时 routes 和 compile 失败（dynamo 照样 1 张图、0 断图，只有数调用次数的检查看得出）；`__setstate__` 只给 float32 的模型载入时，存储点模式的用例在 routes 里失败；载入挪进 `_default_sync`（明写后端的模型不载入）时，torchbb 的用例和 named 失败（MPS 上 torch 也是）；明写 `"auto"` / `"metal"` 的模型不载入时 named 失败；两个库都载入时 routes（另一个门也设了）和 named 失败；`__setstate__` 只 import 不核对门的库时 error 的坏库用例失败，用 try/except 吞掉载入的错时 error 的 8 个用例都失败；不加锁（1.5.1 加锁之前的 `model.py`）时 threads 的 race（别的线程拿到执行了一半的模块，AttributeError）和 flag（标志最后是 True）都失败；每个库一把锁时 flag 每次都失败（race 只在标志上失败，不一定：约一半）；fork 时不换新锁时只有 fork 失败（孙进程的锁被一个不存在的线程拿着）；库的执行挪到锁外、每次调用新建一把锁、标志的存取挪到锁外时 race 和 flag 失败；换锁的函数不写 `global`、换锁放在 fork 之前（`before=`）、锁绑成默认参数时 fork 失败；载入的函数每次调用都拿锁（快路径不再只读全局变量）时只有 helpers 失败（dynamo 不支持 RLock 的 with，公开的精确门在 fullgraph 编译里过不去）。2026-11-26 的四个子进程（开发记录，不在本仓库）：2026-11-25 的 `model.py` 上 reload、reentry、forkmid 失败（late 那处：孙进程里 “module 'qsilu' has no attribute 'qsilu'”），别的子进程和别的部分都过；锁不从持有者取（每次执行 model.py 新建一把）、每次执行都注册 at-fork 钩子、换锁不按 pid 只换一次（每个钩子各建一把）、状态放在模块的全局变量里不用持有者（设计时的方案 A）、钩子按包只注册一次（审查时试过的一个原型）时只有 reload 失败；去掉重入的检查时只有 reentry 失败；去掉 fork 的修复时只有 forkmid 失败（孙进程报 E_STATE）；修复不跳过 fork 的线程自己的执行时只有 forkself 失败（孙进程里 `sys.modules` 没有 qsilu）。T20 看不出的两种：载入挪到重新注册之后（注册用不着门，顺序只能读 model.py 核对）；fork 的修复按最里面那次执行恢复标志（`keeps[-1]`）：只在两次载入嵌套时看得出，T20 没有这种情形，单独核对过（记录同上）；`SKIP_MPS=1` 时还看不出一种：只在参数都在 CPU 上时才载入（只有 mps 部分的 saved 查得出）。

**T21 MLP 的激活 tanh**（1.6.0，`tests/t21_tanh.js`、`tests/lib/t21_torch.py`、`tests/lib/rtanh-d-mutants.js`；`run_all.sh` 里在 T14 之后；要 1.5.1 的参考文件 `common/tests/ref/1.5.1`（2026-12-04 起；以前要 git 历史里有 1.5.1）；下面的“实测”是 2026-11-26 在集成用的树副本上跑的）

- a. 激活本身：13,421,308 个 double：特殊值（±0、±Inf、NaN、次正规数、2⁻³⁰、c 和它的邻居、17.0808、9.0109 等）和 tfm.js 的 `tProbe()`；±c、±2⁻³⁰、±17.0808、±2⁻¹⁰²²、±9.0109 两边各 1000 个 double；100 万个随机位模式；100 万个每种指数都有的 double；[−20, 20] 里均匀的 200 万个；量级在 [2⁻⁴⁰, 4) 里对数均匀的 100 万个；[16.5, 19.5] 里均匀的 50 万个（夹住起作用和阈值的一带，正负都有）；[12, c) 和 [−1.25, −1) 里的全部 float32。比：C 的 `mlp_act`（`nnx_test act`，21 次：NEON 按每行 85、64、13 个（两两一对和标量尾巴），可移植 85、13，NEON 和可移植的 -O0，-O2 通用 CPU，`-ffp-contract=on`（NEON）、`-ffp-contract=fast`（NEON、可移植），trace 构建（NEON、可移植），能编过的禁用选项 4 种（unsafe_assoc、unsafe_recip、unsafe_afn_nsz、unsafe_port_assoc）；Rosetta 里的 x86_64、x86_64 -O0、x86_64 + FMA + fast、x86_64 的 -ffp-model=fast），JS 的 `RTanh.rtanh`（核对 tanh MLP 调的就是它）、它的数组入口和存成 float32 的入口、tfm.js 自己的 RTanh，PyTorch（`t21_torch.py act`：`MlpModel.activation` 在 float64 上、rtanh.py 的 numpy 参照、存储点模式的 z、`rtanh_ref_store_f`）：y 和 z = f32(y) **全部 0 个不同**。relu、rsilu、qsilu 经同一个 `nnx_test act`（NEON、可移植）也 = JS。float32 训练路径（`MlpModel.activation` 在 float32 上）= `torch.tanh`，逐位；float64 的反向 = numpy 算的 g·(1 − t·t)，逐位；float32 训练的值和规范的 z 有多少不同只报（实测 156,981 个）。覆盖（实测）：y 是 NaN 517 个、因为阈值得 ±1 的 1,151,978 个、夹住起作用的 205,121 个、y 是次正规数 27,310 个、y 是 −0 2 个、z 是次正规数 22,956 个。
- b. 模型：73 个 tanh MLP（40 个随机、8 个 Wizard 大小、18 个压力模型（−0、全 0、大权重）、6 个“宽”的：第一层乘 16，为的是让和越过 17.0808 和 c；1 个构造的 `zexp`），前 72 个每个 39 行（同 T12 的行），`zexp` 9 行，共 2,817 行。`zexp` 的输出就是它隐藏层的 z：输入 (1, 1)，256 个隐藏单元的和 s = (b + w0) + w1 正好是选好的 double t（三个 float32 项），t 取在 atanh(m) 旁边（m 是两个相邻 float32 的中点），使 RTanh(t) 离 m 不超过 m 的 1 ulp（实测 256 个都是）；最后一层是单位矩阵、偏置 0，所以输出 i 就是 z_i。这样和 RTanh 差一两个 ulp 的 tanh 也会改它的输出，在 forwardBatch 的块路径上也一样（不开 trace 时）：实测把 RTanh 的结果加或减 1 ulp，256 个里有 242 个的 z 会变。JS = 独立写的稠密参照（完整顺序、tfm.js 自己的 RTanh），forwardBatch = forward（块 1–9、13、16、33、K，带填充的 stride，rows，rows = [] 不写，开 trace 时 lastTraces = 单算的）。实测隐藏层里过 tanh 的和 228,231 个，其中 |s| > c 的 6,006 个、夹住起作用的 15 个。C = JS（T12 d 的方式，含 `nnx_mlp_batch` 按 1、2、3、4、5、7、8、16、全部行一块）：T12 d 的全部构建（arm64 26 种、Rosetta 里的 x86_64 6 种）**0 个不同，trace 相等**（146 项，每种 3,645,429 个值，trace 构建每种 73,242 个 trace）；`NNX_TEST_BREAK=29` 必须改变 trace（实测 43,108 个 trace 不同，2,898 个输出不同）。Node 扩展 = JS（73 个模型、11,268 行，trace 也相等，`info.act` 是 tanh）。PyTorch（`t21_torch.py models`）：按规范顺序求和、用 `MlpModel.activation` 的 float64 前向 = JS，**逐位**（270,663 个值）；model.py 自己的 float64 + 存储点前向在 1e-6·(1 + |y|) 以内（这次实测逐位相同）；float32 前向在 1e-3 以内（非压力模型，164,598 个值）；读进来再导出 = 原文件（73 个）。训练冒烟（`t21_torch.py train`）：float32 的 40 步 AdamW 损失降 > 20%（实测 1.054 → 0.567）、梯度有限；float64 上 gradcheck、gradgradcheck 通过（反向是 rtanh_torch 的 g·(1 − t·t)）；有 MPS 时前向和一步 SGD 与 CPU 差 < 1e-4；torch.compile(fullgraph=True) 的 float32 前向和 eager 差 < 1e-5（实测 0；float64 的这次逐位相同）。
- c. 和 1.5.1 前后对比（1.5.1 的树里要用的 31 个文件存成参考文件，T21 按 `common/tests/ref/MANIFEST.tsv` 核对每个的 sha256，`infer/js/tfm.js`、`common/spec/golden/golden.json`、`infer/c/nnx_golden.h` 另外和测试里写死的 sha256 比，再按原来的路径拷进 `common/tmp/t21/v151`（先清空）；编 1.5.1 的 C 测试驱动；结果里的 `ref` 是 `"1.5.1"`）：72 个 relu / rsilu / qsilu MLP（18、27、27 个；和 b 一样是 40 个随机、8 个 Wizard 大小、18 个压力、6 个“宽”的，行的取法也一样）：JS 1.5.1 = 现在的 JS（单算、rows、批量、trace）；C 1.5.1（trace、NEON、可移植）和现在的 C（trace、NEON、可移植）= 现在的 JS（每种 2,912,013 个值，0 个不同）。这 72 个模型由 1.6.0 的 `write_model` 重写（producer “nnx-tfm 1.6.0”）以后，1.5.1 的 JS、C（NEON）、Python 读出来算的和原来一样；1.5.1 和 1.6.0 的 Python 包在它们上的 float32、float64、存储点模式输出逐位相同（643,383 个值）。1.5.1 的 9 个金标准 = 现在的前 9 个（JSON、tfm.js 里的、C 的块，输出的 sha256 也一样），后面只多了 `golden-mlp-tanh`，`selfTest()` 是 0。1.5.1 的读法（JS、Python、C）读 act tanh 的文件：都报 E_VALUE，位置 `act`。
- d. 反面对照。C：`nnx_selftest` 必须失败并报 TANH 组（位 13）：`gate_nobarrier_fast`（实测失败数 NEON 285、可移植 212）、`NNX_TEST_BREAK=29`（63，只有 TANH 组）、rtanh.h 的副本（经 `-I` 换进去：`infer/c/nnx_internal.h` 先找 include 路径）里 P 的每一步都融合（137、102）、Q 的每一步都融合（186、139）、阈值在代码里写成 19（`RTANH_C` 不变；7、5）、q10 + 1 ulp（10、8）；q10 + 1 ulp 的构建另外拒绝 tanh MLP（E_UNSUPPORTED），relu、rsilu、qsilu MLP 照常载入；两种融合和阈值 19 的构建照常载入 tanh MLP（只有自检查得出）；原样的副本（对照）自检 0，什么都照常载入。JS：在进程里改过的 rtanh.js 模块（`rtanh` 缺了、舍入成 float32、换成 `Math.tanh`，或 `COEFFS` 的 q10、c 大 1 ulp；每次重新 require tfm.js）：载入 tanh MLP 报 E_UNSUPPORTED，`selfTest()` 失败（内置金标准里有 golden-mlp-tanh），所以正常使用时每个模型的载入都被拒绝；只有跳过自检（测试专用的 `_noSelfTest`）时 relu、rsilu、qsilu MLP 和 qswiglu transformer 才照常载入。`tests/lib/rtanh-d-mutants.js` 的 65 种写法：5 种是对照（规范顺序本身、c ± 1 ulp、a ≥ c、s = |x|·|x|），在 a 的全部输入上 0 个不同、照常载入；其余 60 种（21 个系数各 ±1 ulp、P 或 Q 的 Horner 融合、Estrin、x·(P/Q)、乘 1/Q、没有夹住、NaN 变 1 的夹住、没有阈值那一支、结果舍入成 float32、次正规数冲零、`Math.tanh`、阈值在代码里挪到 19、19.5、c ∓ 2⁻³⁰、c − 11 ulp、c + 17 ulp）在 a 的输入上都改了结果，载入都报 E_UNSUPPORTED，0 种漏掉。最难的（实测）：p9 ± 1 ulp 在 a 的输入上只改了 300、277 个结果，q10 ± 1 ulp 只改了 19、28 个，阈值挪到 c − 11 ulp、c + 17 ulp 各只改了 4 个；NaN 变 1 的夹住在 `tProbe()` 的 4,160 个输入里只有 1 个不同。浏览器的顺序只载 crexp.js、rsilu.js、qsilu.js、sha256.js 时，tfm.js 报 “needs crexp.js, rsilu.js, qsilu.js, rtanh.js and sha256.js loaded first”（bundle 照常）。Python（`t21_torch.py neg`）：`io.check_rtanh_consts` 拒绝 c ± 1 ulp、p9 + 1 ulp、q10 + 1 ulp、q1 舍入成 float32、少了 q10；`rtanh.json` 的副本不对时 `read_model` 读 tanh MLP 报 E_UNSUPPORTED（relu 照常），`write_model` 在 verify=False 时写这个 tanh MLP 也报 E_UNSUPPORTED、什么都不写（.json 和 .bin 先放了标记内容，之后还是它；用库自己的 `rtanh.json` 时同样的调用会覆盖它们）；q10 大 1 ulp 的 rtanh.py 副本：构造 tanh 的 MlpModel 报 E_UNSUPPORTED。
- e. 格式和版本：schema 的 MLP act 可选值是 [relu, rsilu, qsilu, tanh]，默认 relu，JS 的内嵌副本、C 编进去的表（`nnx_test schemadefault`，NEON 和可移植）、Python 的 `spec.MLP_ACTS` / `nt.MLP_ACTS`、`tools/gen-random.js` 的 `MLP_ACTS` 都一样；`NNX_ACT_TANH = 3`，`NNX_PG_TANH` 是位 13，QSILUD 还是位 10；生成的文件（schema、金标准、探针、bundle）是最新的；JS、Python、C、Node 扩展的版本相同、不低于 1.6.0；`write_model` 写出 act tanh 和 producer `nnx-tfm <版本>`，`buildModel` 写出 act tanh，`infer/tools/inspect.js` 显示 act tanh；T1 有 v-mt（ok）和 t01–t03（E_VALUE）；`RTanh.COEFFS` 等于 `rtanh.json` 的位串。

**T22 write_model 拒绝时不写任何文件**（2026-12-03 审查的第 5 条，`train/tests/t22_write_model.py`，只用 CPU，不要 torch，约 1 秒；`run_all.sh` 里在 T20 之后；通过时删掉自己的 `train/tmp/t22`）：一个小 MLP（3-4-2）先写一次（旧模型），再把别的权重写到同一个名字，`overwrite=False`：必须报 FileExistsError，目录逐字节不变（文件名、内容、mtime 都一样，没有 .tmp 文件）。四种：旧的是内嵌的 demo.json、新的外置（审查的情形：修之前留下新的 demo.bin）；旧的是 demo.json + demo.bin、新的内嵌；旧的新的都外置；只有一个 demo.bin（没有 demo.json）、新的外置。对照：只有 demo.bin 时写内嵌的不拒绝（.bin 不是目标），那个 .bin 不变；`overwrite=True` 时每种都写成、读回来是新权重。

## 9. 目录（拆成 infer/、train/、common/ 以后的样子，2026-11-25；以后加的文件也列在里面）

```
nn-accel/
├── README.md            总览、各部分的测试命令
├── LICENSE              MIT 许可证
├── .gitignore           tmp/、tests/build/、__pycache__/、*.node 等；/common/tests/out/*.log 和只在开发时跑的 MPS 测试的结果
├── infer/               跑模型的代码（C、Node 扩展、JS）和只用这一边的测试
│   ├── README.md        推理的用法（JS、Node 扩展、C）和推理这边的限制
│   ├── .gitignore       build/
│   ├── js/
│   │   ├── tfm.js       纯 JS：validate、load、前向、trace（UMD：Node 的 require 或浏览器全局 NNXTfm）
│   │   └── sha256.js
│   ├── c/               C 库（§6.3）：nnx_tfm.h（接口）、nnx_internal.h、nnx_json.c、nnx_spec.c、nnx_load.c、nnx_fwd.c、nnx_util.c、
│   │                    nnx_selftest.c；生成的 nnx_schema.h（字段表）、nnx_golden.h（金标准）、nnx_probe.h（内核探针）
│   ├── node/            Node 扩展（§6.4）：nnx_tfm_node.c、index.js（NativeModel）、build.sh
│   ├── exp/             正确舍入的 e^x（crexp）和 float32 快速版 fastexpf（C 和 JS），自己的测试和说明（exp/README.md）
│   ├── tools/
│   │   ├── embed-schema.js  把 common/spec/schema.json 嵌进 js/tfm.js
│   │   ├── embed-schema-c.js、embed-golden-c.js   生成 c/nnx_schema.h、c/nnx_golden.h（--check 核对是最新的）
│   │   ├── make-probe.js    生成 c/nnx_probe.h：内核探针的输入和期望值，并核对每种禁止的变换都会被查出（--check）
│   │   ├── bundle.js        → build/nnx-tfm.bundle.js（crexp + rsilu + qsilu + rtanh + sha256 + tfm，浏览器用）
│   │   └── inspect.js       打印模型结构、张量表、身份
│   ├── tests/
│   │   ├── t0_deps.js、t2_c_vs_js.js、t2_lint.sh、t5_robust.js、t6_determinism.js、t6c_determinism.js、t7_browser.js、t8c_bench.js
│   │   ├── t10_bench.js（新旧门的速度，只报）
│   │   ├── t12_mlp.js（1.3.0：JS 的 MLP 0 输入跳过、多行的 MLP 调用；C、JS、Node，§8 T12）、t12_bench.js（它们的速度，只报）
│   │   ├── t13_attn.js（1.3.0：C 的 dh = 8 两行注意力；内核、模型、Wizard 网络、Node，§8 T13）、t13_bench.js（它的速度，对 1.2.0 和 native-fwd，只报）、
│   │   │   t13_prof.js（单个候选的分解，只报）
│   │   ├── c/           nnx_test.c（C 的测试驱动：selftest、run、t1、loadmem、threads、bench、apitest、gate、act、mlplayer、attn、schemadefault、norm（1.5.0））、build.sh（各种编译 → tests/build/）
│   │   └── lib/         run-js-seg.js（和 C 驱动同格式的 JS 输出）、seg.js（逐位比较）、t2-models.js（T2、T10 共用的随机模型）、rows-race.js（T5 f）、tool-paths.js（Node-API 头文件和 ASan 运行库的位置：NODE_INC、ASAN_RT）
│   ├── build/           bundle、nnx_tfm.node、nnx_tfm_trace.node、BUILD.json（不进 git）；tests/build/ 是 C 测试驱动的各种构建（不进 git）
│   └── tmp/             临时文件（不进 git）
├── train/               做模型的代码（PyTorch 训练和导出、Metal block、Wizard 网络的转换器）和只用这一边的测试
│   ├── README.md        训练和导出、训练循环、Wizard 网络转换的用法和训练这边的限制
│   ├── DESIGN-fit.md、DESIGN-metal.md
│   ├── python/nnx_tfm/  __init__.py、spec.py（解析、校验、规范形式、张量表、modelId；不要 torch）、io.py（读写模型文件；不要 torch）、
│   │                    model.py（TfmModel、MlpModel、RMSNorm、export、load、param_groups）、wizard.py（Wizard 网络转换器）、
│   │                    fit.py（训练循环，DESIGN-fit.md）、metal/（MPS 上训练用的 Metal block，DESIGN-metal.md；1.5.0 起是 MPS 上的默认）
│   ├── tools/
│   │   └── dump-wizard-net.js   用 node 读 Wizard 的 .js 网络文件（转换器调它；.js 只在 --trust-js 时读，§3.2；权重按 Float64Array 的 base64 传，−0 不丢）
│   ├── tests/
│   │   ├── t4c_checkpoint.py、t4h_trust_js.py（2026-12-03 审查：.js 网络只在明写信任时运行，§8 T4h）、t9_fit_mps.py、t9_fit_bench.py（训练循环，DESIGN-fit.md）
│   │   ├── t18_rms_py.py（1.5.0：RMSNorm，§8 T18）；t19_default.py、t19_site_lint.py + t19_sites.tsv、t19_default_mps.py（1.5.0：默认的 block 后端和 fit 1.2.0，§8 T19）
│   │   ├── t20_unpickle.py（1.5.1：新进程里反序列化的模型、公开的精确门和第一次载入的锁，§8 T20）
│   │   ├── t15_*、t16_*、t17_metal_model.py、ts3_*、t2b_rms_*（Metal block 的测试，DESIGN-metal.md §8；run_all 只跑其中只用 CPU 的 t15_metal_lint、t15_reference、ts3_block_lint，别的没有运行脚本调用，开发时单独跑）
│   │   ├── t22_write_model.py（2026-12-03 审查：write_model 拒绝时不写任何文件，§8 T22）
│   │   └── lib/         t9_common.py、t9_worker.py（T9 共用的部分、T9 的子进程）
│   └── tmp/             临时文件（不进 git）
└── common/              两边都要对上的东西，和比较两边的测试
    ├── DESIGN.md        本文件
    ├── README.md        格式、数值约定、版本记录、测试结果（用法在 infer/README.md、train/README.md）
    ├── spec/
    │   ├── schema.json      字段表（§2.2、§2.3、§2.5 的唯一来源）
    │   └── golden/golden.json   金标准：10 个小模型（1.6.0 起；1.5.0 起是 9 个）+ 输入 + 输出（JS 生成；JS 自检、T7、C 的自检用）
    ├── rsilu/           RSiLU 和 QSiLU 的门（C、JS、PyTorch），自己的测试和说明（rsilu/README.md）
    ├── rtanh/           RTanh（1.6.0，MLP 的激活 tanh）：rtanh.json（常数）、c/rtanh.h、js/rtanh.js 和 rtanh.mjs、python/rtanh.py；
    │                    证明（proof/）、拟合和生成器（tools/）、自己的测试和说明（rtanh/README.md）
    ├── wizard/          Wizard 专用（只在设了 WIZARD_ROOT 时用到，§8）
    │   ├── ai-ref.js        参照：只读 src/ai.js，内存里加一处导出（__t）；withCrexp() 用 patchMathExp 换 Math.exp
    │   ├── positions.js     自对弈采真实局面（只用 src/engine.js、src/ai.js 的公开函数），缓存在 tmp/positions/
    │   └── net-list.js      T4 的网络清单（regress-nets 的找法 + 额外的）
    ├── tools/
    │   ├── gen-random.js    随机结构 + 随机权重 + 输入（固定种子；T2、T3、T6、T7 用）
    │   └── make-golden.js   生成金标准，嵌进 infer/js/tfm.js、写 spec/golden/
    ├── tests/
    │   ├── run_all.sh       测试入口（infer、train、common 的测试都从这里跑；MPS 上的测试见 §8）；summary.js、summary_t9.js 汇总成 out/summary.json
    │   ├── t23_portable.js（T23：仓库里的文件不写跑测试的机器或人，§8）
    │   ├── t1_cases.py（生成 cases/）、t1_validate.py、t1c_validate.js、t3_torch.py、t4_wizard.js、t4b_c_wizard.js、t4f_swiglu.py、
    │   │   t4g_ratglu.py（+ lib/rat_orig.py、rat_import.py）、t8_bench.js、t9_fit_cpu.py（训练循环，DESIGN-fit.md）
    │   ├── t10_gate.js、t10_before.json（1.1.0：float32 门；1.0.0 算的段文件 sha256）
    │   ├── t11_qswiglu.js、t11_before.json（1.2.0：qswiglu 和默认值；1.1.0 算的段文件 sha256、1.1.0 读法的结果）
    │   ├── t14_qsilu.js（1.4.0：MLP 的激活 qsilu；激活、模型、1.3.0 前后、反面对照、格式，§8 T14）、t18_rmsnorm.js（1.5.0：RMSNorm，§8 T18）
    │   ├── t21_tanh.js（1.6.0：MLP 的激活 tanh；激活、模型、1.5.1 前后、反面对照、格式，§8 T21）
    │   ├── lib/             run-js.js（Python 测试调的 JS 运行器）、t1-js.js、sg-inputs.js、sg_orig.py（原训练代码，只读 import）、rsilu-f32-mutants.js（T10 c：rsiluF32 的单处错误）、
    │   │                    qsilu-f32-mutants.js、gate-pairs.js、t10_gate_torch.py（T10 的 PyTorch 部分）、t11_torch.py、t14_torch.py（T14 的 PyTorch 部分）、
    │   │                    qsilu-d-mutants.js（T14 d：qsilu 的单处错误）、t21_torch.py（T21 的 PyTorch 部分）、rtanh-d-mutants.js（T21 d：rtanh 的写法）、
    │   │                    portable.js、portable.py（WIZARD_ROOT、跳过的记录、写结果时换掉路径）、ref-files.js、ref_files.py（读 ref/ 的参考文件）
    │   ├── cases/           T1 的用例（固定，进 git）
    │   ├── ref/             旧版本的参考文件（1.2.0、1.3.0、1.4.0-metal、1.5.1；清单 MANIFEST.tsv），T12、T14、T18、T21 和只在开发时跑的 t15_metal_fwd 前后对比用
    │   └── out/             结果 JSON（infer、train、common 的测试都写在这里）
    └── tmp/                 临时文件（不进 git；缓存 tmp/t4、tmp/positions 也在这里）
```

`common/wizard/` 和测试只用环境变量 `WIZARD_ROOT` 找 Wizard 项目（2026-12-04 起）：设了（绝对路径，不空）时那里必须有 `src/ai.js`，否则报错；不设时用到 Wizard 的测试和部分跳过并记下（§8），不往上找。转换器（`train/python/nnx_tfm/wizard.py`）有自己的属性 `WIZARD_ROOT`：取同名的环境变量，不设时取 `train` 往上三级；它只用来把转出文件里记的来源、报告里的文件名和默认的输出名写成相对于它的路径（在它外面的照写绝对路径），不核对那里有什么，测试也不读它。

---

## 10. 实现顺序和进度

1. 设计（第 1 步）。2. 设计审查（第 2 步，F1–F13）。
3. **第 3 步（已完成）**：按审查改设计；Python（spec、io、model、wizard 转换器，含 checkpoint 路径）；JS（validate、load、前向、trace、crsqrt、自检、sha256、bundle）；测试 T0、T1（Python ↔ JS）、T3、T4（JS ↔ ai.js）、T4f、T4c、T6、T7、T8 的 JS 部分。结果见 README。
4. **第 4 步（已完成）**：C 库（解析、校验、打包、前向、trace、自检）和 Node 扩展；测试 T1 三边（`t1c_validate.js`）、T2（`t2_c_vs_js.js` + `t2_lint.sh`）、T4 b / d / f 的 C 部分（`t4b_c_wizard.js`）、T5（`t5_robust.js`）、T6 的 C 部分（`t6c_determinism.js`）、T8 的 C 部分（`t8c_bench.js`）、金标准自检（`nnx_selftest`）。结果见 README。
5. **第 5 步（已完成）**：实现审查（R1–R11）。
6. **第 6 步（已完成）**：按审查修改（见开头的表），重跑全部测试。结果见 README。
7. **库 1.1.0（2026-11-04）**：rswiglu 改成 float32 门（开头的变更记录、§2.7、§5.2），加 T10，重跑全部测试。结果见 README。
8. **库 1.2.0（2026-11-04）**：加 qswiglu，默认的 FFN 改成 qswiglu（开头的变更记录、§2.7、§5.2），加 T11，重跑全部测试（不跑计时：T8、T9 bench 用 `SKIP_BENCH=1` 跳过）。结果见 README。
9. **库 1.3.0（2026-11-04—05）**：JS 的 MLP 0 输入跳过、多行的 MLP 调用、C 的 dh = 8 两行注意力（开头的变更记录），加 T12、T13。
10. **库 1.4.0（2026-11-05）**：MLP 的激活加 qsilu（开头的变更记录、§2.3、§2.7、§5.2 (6)），加 T14，重跑全部测试（`SKIP_BENCH=1`）。结果见 README。
11. **库 1.5.0（2026-11-22—24）**：RMSNorm 进格式和三边的读法，MPS 上默认用 Metal 的 block，fit 1.2.0（开头的变更记录、§2.2、§2.5–2.7、§5.2 (3b)、§6），加 T18、T19。CPU 上的 `run_all.sh`（`SKIP_MPS=1 SKIP_BENCH=1`，30 步）在实现完以后通过（2026-11-23；之后改了 model.py 的一行（`set_extra_state` 的修正）和 T19、T19M 两个测试，T19 的 7 个部分、T18 的 Python 部分和构造处的 lint 在副本里重跑都过）；T19M、T17 的设置记录核对和改过的 MPS 测试的冒烟在 GPU 上单独跑过，都过；最终的树上含 MPS 和计时的完整 `run_all.sh`（33 步）在 2026-11-24 一次全部通过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍没过，9.17 倍，见 README.md 的 T8）。速度闸门和训练 A/B 见 DESIGN-metal.md §9.2、§9.4。
12. **库 1.5.1（2026-11-25）**：新进程里反序列化的整个模型载入门的库，公开的两个精确门自己载入，门的库第一次载入加了锁（开头的变更记录、§6.1），加 T20。最终的树上含 MPS 和计时的完整 `run_all.sh`（34 步）在 2026-11-25 一次全部通过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍照旧没过，9.98 倍，这次 JS 的计时偏慢，见 README.md 的“测试”）；T19M 另外在 MPS 上单独跑过，9 个部分都过。
13. **门的库载入的边角（2026-11-26，库版本不变，仍是 1.5.1）**：同一个线程的重入报 E_STATE，fork 的子进程重新执行别的线程执行了一半的库，reload 保留门的状态（开头的变更记录、§6.1），T20 的 threads 部分加 4 个子进程（§8）。在它之前的三次改动只改测试：`run_all.sh` 的退出码含 `summary.js` 的结论，T9 的“别的 GPU 用户”不算自己的祖先，T4、T4b 去掉不起作用的排序（`common/README.md` 的状态表）。每次改动做完、定稿之前都跑了一次完整的 `run_all.sh`。
14. **库 1.6.0（2026-11-26）**：MLP 的激活加 tanh（新目录 `common/rtanh/`：rtanh 库，它自己的测试和证明；开头的变更记录、§1.6、§2.3、§2.7、§5.2 (6)、§5.4–5.7、§6），加 T21（§8）。
15. **库 1.7.0（2026-12-03）**：2026-12-03 审查的修正（开头的变更记录、§3.2、§6.1、§6.4；DESIGN-fit.md §10；DESIGN-metal.md §2.4），加 T4h、T22，T5 加 f，T17 加 T17d（§8）；fit 1.3.0。
16. **测试在别的机器上也能跑（2026-12-04，库版本不变，仍是 1.7.0）**：只改测试、构建脚本、`.gitignore` 和说明，另加 `LICENSE`（MIT），库的源码一个字节都没动（构建出的 Node 扩展的 sha256 也不变）。`WIZARD_ROOT` 只看环境变量，没设时用到 Wizard 的测试和部分跳过并记下；跳过的记录只有一种格式；`run_all.sh` 的退出码 0 / 1 / 2 和最后一行的结论（`REQUIRE_COMPLETE=1`）；比这次运行早的结果都算缺；旧版本的文件从参考文件 `common/tests/ref` 读，不再在运行时从 git 历史取；写进结果的路径换成相对路径或占位符；加 T23（§8）。

exp 库已经定稿：本组件测试用的 `infer/exp/c/crexp.h`（sha256 `0a197ae0…`）、`infer/exp/js/crexp.js`（`66720d8a…`）和定稿版逐字节相同，`tests/out/summary.json` 记了它们的 sha256，不需要因为 exp 再重跑。

---

## 11. 待定问题（附建议）

| # | 问题 | 建议 |
|---|---|---|
| Q1 | `ffn.hidden` 的默认值 | relu 取 2d，门控取 round(4d/3)，是本项目的等参数量约定。导出器总是把它写明 |
| Q2 | 浏览器里要不要允许用 Math.exp 换速度 | 不要。只慢 2–3%，换来 C = JS、不依赖引擎 |
| Q3 | C 自己解析 JSON，还是让扩展把 JS 解析好的结构传给 C | C 自己解析：C 库能单独用，三边用同一套用例核对。代价约 500 行 C |
| Q4 | 校验和用 sha256 还是 crc32 | sha256。项目里到处用它记来源；JS 的同步实现约 100 行 |
| Q5 | 转换器要不要把共用投影去重 | 要，按 (W, b) 逐位相同去重。N-C1F 的 23 段变成 10 个投影（加上 fz 共 11 个），bid4-kv-L3 的 15 段变成 7 个（已核对，这些段的权重确实逐位相同）。文件更小，也顺带测到共用投影这条路 |
| Q6 | FFN 要不要加 reglu、relu2（项目里有训好的研究版） | v1 不加（作者定的是三种），留成 E_UNSUPPORTED。要的时候每种约几十行代码加测试 |
| Q7 | MLP 隐藏层的激活 | relu（默认，现有网络全是它）加 rsilu（便宜；double 版。1.1.0 只把 rswiglu 的门改成 float32，MLP 的 rsilu 没改）；1.4.0 加 qsilu（也是 double 版）；1.6.0 加 tanh（方案 B1：rtanh 库的有理函数，也是 double 版，§2.7） |
| Q8 | 输入不是 Float32Array 时怎么办 | 报错（E_ARG），不悄悄转换 |
| Q9 | JSON 的重复键 | 【第 3 步改】三边都报 E_FORMAT：JS 在 JSON.parse 之前自己扫一遍文本（查重复键和深度，键名有转义时解出来再比），T1 有用例 |
| Q10 | 多个 worker 线程共享一份打包好的权重（SharedArrayBuffer） | 以后再做。作者的用法（采数据）是多进程，现在用不上 |
| Q11 | 权重 dtype 要不要支持 f16、bf16 | v1 只有 f32。MLP 的 f16 由转换器精确展开，文件大一倍没关系 |
| Q12 | 接进 Wizard（ai.js 的适配层、换掉 native-fwd） | v1 测完以后另提方案。这是 Wizard 项目自己的事，不在本库的范围里 |
| Q13 | 候选头只算部分输出行（比如 J3 的好人只读前 126 个） | v1 不做（u 是整个算的），以后需要再给候选头加 rows |
| Q14 | C 编译用 `-mcpu=native` 还是通用的 `-mcpu=apple-m1` | 数值不依赖 CPU，只影响速度和能不能拷到别的机器。本机用 native，以后分发用 apple-m1 |

风险：

- **exp 库**：已经定稿，测试记录它的 sha256；以后 exp 改了就重跑。
- **crexp 在 JS 里慢约 3 倍。** 估计整体慢 2–3%，T8 实测。
- **通用化以后 C 可能比 native-fwd 慢。** T8 的门槛是 1.25 倍；不达标就给常见形状（dh = 8、d 是 8 的倍数）加特化。
- **三份校验实现可能慢慢分叉。** 靠 T1 的用例集和 T5 的 fuzz 一致性检查。
- **参照依赖 ai.js 的一处结构**：返回对象开头的 `return { LEVELS, mulberry32,`（加 `__t` 导出用；不唯一就报错）。exp 不再按函数名替换（patchMathExp）。转换器不依赖 ai.js，只依赖网络文件的格式。

---

## 附录 A：trace 的定义（测试用）【F13 改过】

**检查点。** 一次调用里，按 §5.2 算出来的下面这些 double 值，每个算一次（“舍入之前”= 存成 float32 之前的那个 double）：

| 种类 | 值 | 层 | token | 下标 |
|---|---|---|---|---|
| 1、2、3 | LN₁ 的第一个统计量（layernorm 是 μ，rmsnorm 是 ms = s ⊘ d）、r，输出舍入之前的值 | l | t | 0、0、i |
| 4 | qkv 舍入之前的值（不池化时上下文最后一层只有 K、V 的行，§5.2 (5)，下标照旧是 H·dh..3·H·dh−1） | l | t | i |
| 5、6 | 注意力的 M、z | l | t | 头号 h |
| 7 | 注意力输出舍入之前的值 A_e ⊘ z | l | t | h·dh + e |
| 8 | 注意力残差舍入之前的值 tok_i ⊕ s_i | l | t | i |
| 9、10、11 | LN₂ 的，同上 | l | t | 0、0、i |
| 12 | FFN 隐藏层舍入之前的值：relu 是 a_i < 0 ? +0 : a_i，swiglu 是 silu(a_i) ⊗ c_i；rswiglu（1.1.0）是 float32 的 hid_i = rsiluF(a′_i) ⊗f c′_i 本身（门整个是 float32，没有更宽的中间值）；qswiglu（1.2.0）同样是 qsiluF(a′_i) ⊗f c′_i | l | t | i |
| 13 | FFN 残差舍入之前的值 | l | t | i |
| 14 | ff1 的输出（激活之前，全部 g·h 行：门控时前 h 个是 a、后 h 个是 c；double，rswiglu、qswiglu 里就是舍入成 a′、c′ 之前的值） | l | t | i |
| 15 | 注意力投影的输出 s_i = LIN(W_proj, b_proj, o)_i（加进残差之前） | l | t | i |
| 16 + k | token 的第 k 个部分加完以后、舍入之前的值（k = 0 时是 s_i ⊕ type_i，或没有类型向量时的 s_i；k ≥ 1 时是 tok_i ⊕ s_i），k = 0..15 | 0 | t | i |
| 32、33、34 | LN_f 的，同上 | 0 | t | 0、0、i |
| 35 | 池化舍入之前的值 S_i ⊘ C | 0 | 0 | i |
| 36 | u_i | 0 | 0 | i |
| 37 | 候选头舍入之前的值 | 0 | 候选 | i |
| 38 | 上下文头舍入之前的值 | 0 | 0 | i |
| 39 | ff2 的输出 s_i = LIN(W₂, b₂, hid)_i（加进残差之前） | l | t | i |
| 40 | 注意力分数 s_j（乘过 scale 以后） | l | 查询 token t | h·(J 的长度上限 C + 1) + j |
| 41 | 注意力权重 p_j = crexp(s_j ⊖ M) | l | 查询 token t | h·(C + 1) + j |
| 42 | token 第 k 个部分的投影输出 s_i = LIN(W_k, b_k, g_k)_i（加类型向量或前面的部分之前） | 0 | t | k·d + i |
| 43 | rswiglu（1.1.0）、qswiglu（1.2.0）：实现里存下的 a′_i = f32(a_i)（下标 i）和 c′_i = f32(c_i)（下标 h + i），float32 的值；只有这两种有 | l | t | i、h + i |
| 48 | MLP 第 l 层隐藏层激活以后、舍入之前的值 | l | 0 | i |
| 49 | MLP 最后一层舍入之前的值（只有算了的行） | 最后一层的 l | 0 | i |
| 50 | MLP 第 l 个隐藏层的线性输出（激活之前） | l | 0 | i |

上下文 token 的 token 号是 0..C−1，候选 token 的 token 号是 2²⁰ − 1。查询是上下文 token 时 j = 0..C−1；查询是候选时 j = 0..C（j = C 是它自己）。

**混合。**

- id = 种类·2⁵⁶ + 层·2⁴⁸ + token·2²⁸ + 下标（层 < 256，token < 2²⁰，下标 < 2²⁸：最大的下标是 h·(C+1)+j < 256·4097，或输出行号 < 2²⁰）。【F13：下标原来只有 20 位，放不下 s_j 的下标，改了编排】
- bits = 这个 double 的 64 位位模式；NaN 一律当成 0x7ff8000000000000（NaN 的载荷 C 和 JS 可能不同），±0 照原样区分。
- 每个值贡献 splitmix64(id ⊕ splitmix64(bits))，全部加起来 mod 2⁶⁴。splitmix64 用标准的那个：x 加 0x9e3779b97f4a7c15，再依次 `z ^= z >> 30; z *= 0xbf58476d1ce4e5b9; z ^= z >> 27; z *= 0x94d049bb133111eb; z ^= z >> 31`。
- 加法和顺序无关，所以 C 的向量化、分块、交错都不影响结果。
- 每次 context 一个值；cand 和 candBatch 每个候选一个值（只含这个候选自己的检查点；上下文的检查点在 context 的值里）；MLP 的 forward 一个值。
- MLP 的 0 输入跳过（§5.4 c）记的是补算以后的最终值，所以和不跳过的一样。
- MLP 的多行调用（`nnx_mlp_batch`、`forwardBatch`）每行一个值，等于单算那一行的值（C 的 `nnx_ws_trace` 返回 K 个）。调试模式的列表在 C 里是整次调用一份，按块交错的计算顺序（JS 的 forwardBatch 开 trace 时逐行算，`lastTraceList` 是最后一行的），按 id 排序以后比才有意义；测试只比每行的值。
- **调试模式**：JS `load(…, {trace: 'list'})`、C 的 `nnx_ws_trace_list` 另把每一项 (id, bits) 按计算顺序记下来（JS 是 BigInt 对）。两边对不上时按 id 排序以后逐项比，第一处不同就是出错的地方。C 的 NEON 构建在 dh = 8 时两行一起算注意力（§5.4 f），两行的项在列表里交错，所以 C 和 JS 的列表只在排序以后才一样（trace 值本来就和顺序无关）。
- JS 用 BigInt 算，只给测试用，不在乎快慢。
