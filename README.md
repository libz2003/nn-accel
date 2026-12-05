# nn-accel

nn-accel: small neural networks (transformers with candidate tokens, MLPs) trained in PyTorch and run in C/NEON, a Node addon and plain JS.
The C and JS forward passes give bit-for-bit identical results (tested over the allowed compiler flags); the model format is one JSON file plus a float32 .bin.
Also inside: a correctly rounded exp (crexp), rational SiLU and tanh approximations (RSiLU, QSiLU, RTanh; the RTanh error bound is proved), and a fused Metal block for training on Apple GPUs.
Tested on macOS on Apple Silicon only (Apple clang, Node 26, PyTorch 2.13). The docs are in Chinese.
License: MIT (see LICENSE).

小型神经网络的加速代码：训练用 PyTorch，推理用 C/NEON 和 JS，C 和 JS 的结果逐位相同。

代码在 GitHub 的 `libz2003/nn-accel`，用 MIT 许可证（见 `LICENSE`）。

## 内容

- `infer/`：跑模型的代码（C 库、Node 扩展、JS）和只用这一边的测试；`infer/exp/` 也在这里。
- `train/`：做模型的代码（PyTorch 训练和导出、Metal block、Wizard 网络的转换器）和只用这一边的测试。
- `common/`：两边都要对上的东西（文件格式 `common/spec/`、门的库 `common/rsilu/`、MLP 激活 tanh 的库 `common/rtanh/`、Wizard 的参考代码）和比较两边的测试；tfm 的测试入口是 `common/tests/run_all.sh`，结果在 `common/tests/out/`。

| 目录 | 是什么 | 状态 |
|---|---|---|
| `common/rsilu/` | SiLU 的两种有理逼近（门），C¹ 范数 ‖e‖∞ + ‖e′‖∞ 最优：**RSiLU**（分子 2 次、分母 5 次，误差 ≤ 2.6e-4）和 **QSiLU**（x/(2 + a x²) 这一族，一个参数，误差 ≤ 0.080，C/NEON 下比 RSiLU 快 2.1–2.3 倍，float32 每个 0.15 ns）。都有 PyTorch（Metal 融合核和 eager / naive）、C 头文件（含 NEON）和 JS 模块，C、JS、PyTorch 的 float32 前向逐位相同（MPS 上的次正规数除外）。另有门的 A/B：在 Wizard 的出牌 transformer 上，2/5、1/3、0/2 三种有理门的验证 NLL 都和精确 SwiGLU 一样，比 ReLU 好约 0.004。用法、精度、测速见 `common/rsilu/README.md` | 完成，测试全过 |
| `common/rtanh/` | MLP 激活 `"tanh"` 的定义（nnx-tfm 库 1.6.0 起，见 `common/README.md` 状态表里“MLP 的激活 tanh”那一行）：有理函数 **RTanh** = x·P(x²)/Q(x²)（P、Q 是 x² 的 9 次、10 次多项式），\|x\| > 19.0625 时是 ±1，结果夹到 [−1, 1]，按 double 的规范顺序算；不是 libm 的 tanh。有 C 头文件（标量、NEON 两路、数组）、JS 模块和 PyTorch（numpy 参照，float64 的 torch 版，反向是 grad·(1 − t²)），C、JS、PyTorch（eager）的 double 结果逐位相同。证明的：对每个不是 NaN 的 double x，\|RTanh(x) − tanh x\| ≤ 2.917e-15·\|tanh x\|；对全部 2³² 个 float32 输入，存成 float32 的结果就是正确舍入的 float32 tanh；在 double 上不单调。实测（[2⁻²⁹, 32) 的全部 float32 输入）最大 8.839 ulp。证明、测试、测速见 `common/rtanh/README.md` | 完成，测试全过 |
| `infer/`、`train/`、`common/` | 通用的小型 transformer（上下文 token + 可选的候选 token）和 MLP：PyTorch 训练和导出（含训练循环 `fit.py`），纯 JS、C/NEON 库和 Node 扩展推理，C 和 JS 逐位相同（trace 也相同）。库 1.7.0（2026-12-03，审查的修正，格式和输出不变）：Wizard 的 .js 网络只在明写 `--trust-js` 时转换（它是程序），Node 扩展的 MLP rows 先拷贝，fit 1.3.0（见 `common/README.md` 的状态表）。库 1.5.1：在新进程里反序列化的整个模型（`torch.load`、pickle、`copy.deepcopy`、spawn）自己载入 qswiglu、rswiglu、rsilu、qsilu 的门的库，公开的两个精确门也是（1.5.0 要先建过一个用这个门的模型；格式和输出不变）；门的库第一次载入加了锁（几个线程同时载入也安全）。库 1.5.0：归一化可以是 LayerNorm（默认）或 RMSNorm（格式和 PyTorch、C、JS 三边，C 和 JS 逐位相同；1.4.0 的读法读 RMSNorm 文件干净地失败）；MPS 上 PyTorch 训练默认用融合的 Metal block（前向 + 反向，`train/DESIGN-metal.md`；`block_backend="torch"` 用 PyTorch 的）。实测的只有配置 P 的训练步：batch 1024 时编译的 PyTorch 一步的时间是 Metal 的 2.10 倍（LayerNorm）和 1.74 倍（RMSNorm），一夜的训练 A/B 里两种归一化的训练曲线都和 PyTorch 的一致，batch 64–2048 都是 Metal 快；别的配置、推理、别的机器和电源模式、动态形状的 compile 没测过；结果和 PyTorch 差舍入，进程里新的候选宽度第一次用时要编一个 Metal 库，二阶导不在 Metal 的范围内。训练循环 fit 1.2.0（设置记录加 block 的后端）。库 1.4.0：MLP 的激活可以是 relu（默认）、rsilu 或 qsilu（`common/rsilu/` 的 QSiLU，double 版；C、JS、PyTorch 存储点模式逐位相同）。库 1.4.0 之后的 C 速度改动（版本不变，结果逐位不变）：多行 MLP 调用里输出不超过 32 个的窄层逐行算、全是小层的网络（定主网络）每行走单算，并集扫描用 NEON（测过的 11 个 Wizard 网络上批量的速度是单算的 0.99–1.13 倍，定主网络从 0.87 倍变成持平，只有 462-32-21 慢约 1%）；注意力的 V 每层转一次 double、K 的补位不再调 bzero，单个候选的时间少 3.5–4.8%，对 native-fwd 的差距（输出数组预先分配时）从 8–9% 降到约 4%（安静机器上测）。库 1.3.0：MLP 跳过 ±0 输入（C 和 JS 都跳，结果和完整求和逐位相同；JS 在 Wizard 的 MLP 网络上因此快 3.5 倍），并有多行一起算的调用（C `nnx_mlp_batch`、JS / Node `forwardBatch`，4 行一块，每行和单算逐位相同；JS 快 1.15–1.5 倍，C 基本不变）。C 的注意力在 head dim 8（Wizard 的网络）时两个查询行一起算（照 Wizard 原生扩展 native-fwd 的做法），结果逐位不变，上下文快约 5%。一个 JSON + float32 `.bin` 的模型格式（字段表 `common/spec/schema.json`，三边同样的校验）。FFN：relu、swiglu、rswiglu、qswiglu，**默认 qswiglu**（库 1.2.0 起；`common/rsilu/` 的 QSiLU 门，float32，和训练时、RT02 训练用的门逐位相同；MPS 上 float32 次正规数除外：GPU 把它们冲成 0）。Wizard 现有网络的转换器（含门 A/B 的网络：SwiGLU，有理门 RT02 → qswiglu、RT25 → rswiglu，转出来和训练时的门逐位相同：CPU 上 float32 的训练门；MPS 上 float32 次正规数除外）。设计 `common/DESIGN.md`；用法见 `infer/README.md`（推理）、`train/README.md`（训练）；格式、版本记录和测试结果 `common/README.md` | 完成，测试全过（`common/tests/run_all.sh`；1.5.1：最终的树上含 MPS 和计时的完整运行（34 步）全过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍照旧没过，9.98 倍，这次 JS 的计时偏慢），T19M 另外在 MPS 上单独跑过、9 个部分都过；1.5.0：最终的树上含 MPS 和计时的完整运行（33 步）全过（计时只报数：T8 的鹦鹉 MLP 门槛 10 倍没过，9.17 倍，见 common/README.md），T19M、T17 的设置记录核对和改过的 MPS 测试的冒烟另外在 MPS 上单独跑过、都过（2026-11-23）） |
| `infer/exp/` | 自己写的正确舍入 e^x（binary64）：C 头文件（标量、NEON 两路、数组；有 fma 和无 fma 两版）和 JS 模块。对每个 double 输入都返回 RN(e^x)，所以 C、JS 和各种编译选项下的结果逐位相同，不依赖 libm 或 JS 引擎的版本。快速路径比 native-fwd 里的 fdlibm 移植版还快，约 1–1.5×10⁻⁷ 的输入改走整数定点的精确路径。另有 float32 的快速版 **fastexpf**（不是正确舍入，对全部 2^32 个输入穷举：误差 < 1.0353 ulp，离 RN ≤ 1 ulp；NEON 每个 0.30 ns，是 crexp 转 float32 的约 4.3 倍快）：C 的标量、NEON、可移植版和 JS 逐位相同（JS 版很慢，约 31 ns/个）。方法、误差分析、测试和测速见 `infer/exp/README.md` | 完成，测试全过 |

## 需要什么

- macOS、Apple silicon（arm64），只在这上面测过；`common/tests/run_all.sh` 和 `infer/node/build.sh` 在别的平台上打一行说明就停下，退出码 2。C 库另在 Rosetta 2 里的 x86_64 上测过（T2）。
- clang（Apple clang）、bash、node（测过 26.7）和 Node-API 的头文件。
- python 3（测过 3.14）：`common/tests/run_all.sh` 要 torch（测过 2.13）和 numpy；`common/rsilu` 的测试要 torch、numpy、mpmath；`common/rtanh` 的要 numpy、torch（CPU）、gmpy2、mpmath，还要 otool 或 objdump；`infer/exp` 的要 numpy、mpmath、gmpy2，不要 torch。
- 只用 JS 推理时不用装别的：`infer/js/tfm.js` 只载入本仓库里的 `infer/exp/js/crexp.js`、`common/rsilu/js/rsilu.js`、`common/rsilu/js/qsilu.js`、`common/rtanh/js/rtanh.js` 和 `infer/js/sha256.js`（`loadFile` 另用 Node 自带的 fs、path）。

## 怎么构建

```bash
bash infer/node/build.sh           # Node 扩展 → infer/build/nnx_tfm.node、infer/build/nnx_tfm_trace.node、infer/build/BUILD.json
bash infer/tests/c/build.sh neon   # C 的测试程序的一种构建 → infer/tests/build/neon/nnx_test（不带参数时是 all；变体见脚本开头）
```

- `infer/node/build.sh` 的 Node-API 头文件：设了 `NODE_INC` 用它，否则用 PATH 上的 node 往上两级目录里的 `include/node`（Homebrew 的 node 就是这样放的）。编译器是 `CC`，默认 clang；`CC` 从环境变量来时脚本打印一行说明。新编的扩展 `nnx_selftest()` 是 0 才替换旧的。
- T5 的 ASan 构建要 ASan 的运行库：设了 `ASAN_RT` 用它，否则用 `clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib` 给出的文件。
- C 库没有单独的构建脚本：把 `infer/c/*.c` 和自己的程序一起编，命令和选项见 `infer/README.md` 的“推理（C）”和 `common/DESIGN.md` §6.3。

## 测试

```bash
PY=/path/to/python3 bash common/tests/run_all.sh  # tfm 的全部测试（约 25 分钟；没设 WIZARD_ROOT 时约 17 分钟）；SKIP_MPS=1 不用 GPU，SKIP_BENCH=1 不测速，
                                                  # SKIP_COMPILE=1 不跑 torch.compile 的冒烟测试
PY=/path/to/python3 common/rsilu/tests/run_all.sh  # RSiLU 和 QSiLU 的全部测试和测速（不测速约 50 秒）；SKIP_MPS=1 跳过 MPS，
                                                   # SKIP_BENCH=1 不测速，ONLY=rsilu / ONLY=qsilu 只跑一种
PY=/path/to/python3 infer/exp/tests/run_all.sh     # crexp 和 fastexpf 的全部测试和测速（不测速约 30 分钟，8 线程）；SKIP_BENCH=1 不测速，
                                                   # ONLY_FASTEXPF=1 只跑 fastexpf
PY=/path/to/python3 common/rtanh/tests/run_all.sh  # RTanh（MLP 的 tanh）的全部测试、证明和测速；SKIP_BENCH=1 不测速，
                                                   # SKIP_PROOF=1 不跑证明，FULL_F32=1 另加 [2^-29, 32) 的全部 float32
```

测试结果写在各目录的 `tests/out/`。QSiLU 和 fastexpf 的测速不加 nice，只在空闲的机器上跑。跑 `common/tests/run_all.sh` 时 `TMPDIR` 最好不超过 60 个字符：torch 在它下面建的 socket 路径不能超过 macOS 的 104 字节，否则 T20 失败；更长时脚本先打一行警告。T9 查测试期间系统的临时目录（`/tmp`、`/var/tmp`、`DARWIN_USER_TEMP_DIR` 和 `$TMPDIR`）里有没有编译留下的文件；别的程序同时在这些共用目录里建 `tmp*` 或 `cc*` 时这项也会失败，在安静的机器上重跑可以分清。

怎么看 `common/tests/run_all.sh` 的结果：

- 每一步一行：`ok`（退出码 0）、`SKIP`（退出码 77：这个测试写了跳过记录）或 `FAIL`（别的退出码）。
- 最后一行是结论：`VERDICT: PASSED (complete)`（什么都没跳过）、`VERDICT: PASSED WITH SKIPS (<n> skipped: <原因>)` 或 `VERDICT: FAIL (...)`。退出码：0 = 没有失败（完整通过，或通过但有跳过），1 = 有失败（某一步、`summary.js`、`summary_t9.js` 或 T23），2 = 这个平台跑不了。跳过的测试和部分不算通过，也不算失败；设了 `REQUIRE_COMPLETE=1` 时任何跳过都算失败（`VERDICT: FAIL (incomplete: ...)`，退出码 1）。
- `common/tests/out/summary.json` 记着每个测试的状态（pass、partial、skipped、fail、missing）、`pass`、`complete`、`verdict`，以及跳过的测试和部分和它们的原因。比这次运行早的结果文件算 missing（测试没写完就停了），也算失败；`SKIP_BENCH=1` 时没跑的三个测速（T8、T8c、T9 bench）除外：它们上一次的文件记成跳过（`SKIP_BENCH`）。
- 跳过的原因只有这几种：`WIZARD_ROOT not set`、`SKIP_MPS`、`no MPS device`、`SKIP_BENCH`、`SKIP_COMPILE`、`not supported by this runtime`。
- 最后一步 T23（`common/tests/t23_portable.js`）查仓库里的文件（在 git 工作树里是 `git ls-files` 列出的文件，否则走整个树）有没有本机的路径、登录名、e-mail 地址或 token，只报文件和行号（不是 UTF-8 的文件按字节只查路径那几种，报字节位置），不报找到的文字；设了 `REQUIRE_COMPLETE=1` 时 UTF-8 的结果文件里的 `~/` 也算；三个子目录测试的结果文件也在里面。

三个子目录的 `run_all.sh` 不看 `REQUIRE_COMPLETE`：汇总在各自的 `tests/out/summary.json`，它说全过（`this_run_passed` 或 `all_passed`）时退出码是 0，否则不是 0。`common/rsilu` 和 `infer/exp` 的最后一行说这次跳过了什么（`skipped: ...`），跳过不算失败。

不在任何 `run_all.sh` 里的：`train/tests` 里开发时用的 t15_metal_fwd、t15_rule、t15_tuner、t16_*、t17_*、t2b_*、ts3_*（ts3_block_lint 除外）和 t19_default_mps（多数部分要 GPU 或 Wizard 项目），以及 `infer/tests` 里只报数的测速 t10_bench、t12_bench、t13_bench、t13_prof。

## 没有 WIZARD_ROOT 时跳过的部分

Wizard 是作者的另一个项目，不公开。有些测试拿它的网络和代码来核对本库（转换器，C 和 JS 在 Wizard 网络上的输出，Wizard 网络上的测速）。只有环境变量 `WIZARD_ROOT`（Wizard 项目的绝对路径，里面要有 `src/ai.js`）打开这些部分：设了，测试用到的 Wizard 输入都必须在，缺了就失败，并写出缺的路径；没设，这些测试和部分跳过，并记在结果里。整个测试跳过时，`tests/out/<名字>.json` 是一条跳过记录 `{"test", "skipped": true, "pass": null, "reason", "needs", "made"}`，退出码 77；跳过的部分记成 `{"skipped": <原因>, "needs": [...], "pass": null}`，列在这个测试的 `skippedParts` 里，测试自己的 pass 只看跑了的部分。

没设 `WIZARD_ROOT` 时跳过的（每次运行的准确名单在 `summary.json` 的 `skipped` 里）：

- 整个测试：T4（`t4_wizard`）、T4b、T4c、T4f、T4g、T8（`t8_bench`）、T8c（`t8c_bench`）；
- 部分：T5 的 `models.wizard`，T6 和 T6c 的 `realNets`，T11 的 `gate.torch.rt02Gate` 和 `gate.torch.info.rt02`，T12 的 f，T13 的 c；
- 子目录：`common/rsilu` 的 `q_literals.training_source_rq_gate`；`infer/exp` 的 `bench_c.fdlibm_port` 和 `other_exp.fdlibm_port`（fdlibm 移植版那一列；也可以用 `NF_EXP_H` 指定那个头文件）。

T4h（`.js` 网络只在明写 `--trust-js` 时转换）不要 Wizard 项目。没有 Wizard 项目时，正确的运行以 `VERDICT: PASSED WITH SKIPS (...)` 结束，退出码 0。文档和结果里写成 `$WIZARD_ROOT/…` 的路径都在 Wizard 项目里。

## 旧版本的参考文件

有几项测试要和旧版本的文件比（T12 比 1.2.0，T14 比 1.3.0，T18 和开发用的 t15_metal_fwd 比 1.4.0-metal，T21 比 1.5.1）。公开的仓库没有 1.7.0 以前的历史，这些文件按原样拷在 `common/tests/ref/<版本>/<原来的路径>`，清单是 `common/tests/ref/MANIFEST.tsv`（每个文件的大小、sha256、哪个测试用），`common/tests/ref/1.4.0-metal/cases.sha256.tsv` 是那个版本 749 个 T1 用例文件的 sha256。测试只读这些拷贝，不调用 git；结果里的 `"ref"` 是版本号。这些文件一个字节都不能改：测试和这些字节比，其中一些的 sha256 写死在测试里。

## 记录和路径

- `common/rsilu/provenance/` 和 `common/rtanh/provenance/` 按原样保留，是当时的原始记录。
- 代码注释里形如 `runs/…` 的路径都从 Wizard 项目的目录算（`$WIZARD_ROOT/runs/…`）：有的是测试读的 Wizard 输入，别的是作者开发记录的位置；都不在本仓库（`fit.py` 用法里的 `run_dir="runs/x"` 只是例子）。

## 许可证

MIT，见 `LICENSE`。`infer/exp/tests/data/core-math/` 里的测试数据来自 CORE-MATH 项目，也是 MIT，许可声明在那个目录的 `LICENSE` 和数据文件开头（来源见同目录的 `SOURCE.md`）。
