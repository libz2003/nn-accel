# tfm 的 Metal block：融合的前向 + 反向（设计 v1）

状态：**设计 v1（2026-11-07，第 0d 步：按两份审查改过，处理见文末 §11）。** 第 1–3 步实现了（`python/nnx_tfm/metal/`；第 2b 步加了 RMSNorm），第 4 步随 nnx-tfm 1.5.0（2026-11-24）把它设成 MPS 上的默认、改了 fit（§2.1、§2.5、§2.6），做了训练 A/B（§9.2、§9.4 有实测结果；§10.4 有作者的决定）。nnx-tfm 1.5.1（2026-11-25）只改了 model.py 里门的库的载入（反序列化和公开的两个精确门；见 §2.1 “环境变量只在注册时读一次”那一条），`train/python/nnx_tfm/metal/` 没改。下面的设计文字照旧是计划时写的，和实现不同的地方在相应的节里注明。第 0a 步的测量（下文简称“剖析”）是开发记录，不在本仓库。审查 B 的实测是在另一个训练同时用 GPU 时测的，原始数据不在本仓库。本文是第 1–4 步的依据，要改设计先改这里。

来由：
- 2026-11-07 约 13:05：定下在 nn-accel 里做 Metal kernel，给以后的项目用；照本文的计划做。
- 约 13:25：参数（例如矩阵大小）都要能调。这一条对每一步都有约束力，见 §3。

记号：B 是样本数，C 是上下文 token 数（schema 保证 C ≥ 1），K 是每个样本的候选数，n = C + K，N = B·n 是 token 行数，N_c = B·K 是候选行数。d 是 token 宽度，H 是头数，dh 是头宽，E = H·dh（可以 ≠ d），h 是 FFN 宽度，F1 = g·h 是 ff1 的输出宽度（relu 的 g = 1，三种门的 g = 2）。pad8(x) = ⌈x/8⌉·8。“估计”是没测过的数；“审查 B 实测”是审查 B 在另一个训练共用 GPU 时测的数。

---

## 1. 目标、范围、不做的事

**目标：** 给 `nnx_tfm.TfmModel` 的 transformer block（§1.4 of DESIGN.md）做一个 MPS 上的 Metal 实现，前向和反向都有，注册成 torch 自定义算子，在 nnx_tfm 里一个开关打开。

- block = LN1 → qkv → 注意力（ctx-full 规则，含候选；没有候选时就是上下文之间的全注意力）→ proj + 残差 → LN2 → FFN（relu / swiglu / rswiglu / qswiglu）+ 残差。LN1、LN2 是 LayerNorm，或者 RMSNorm（第 2b 步加的；`norm.bias` 开关，DESIGN.md §1.4、§5.2 (3b)）。
- 其余的不动，照旧用 PyTorch：token 嵌入、lnf、池化、头、损失、AdamW、EMA。导出、C/JS 推理、模型文件格式都不变。
- `context_cache` / `cand_from_cache`（推理用的分步 API）不走 Metal，照旧用 PyTorch。只有 `forward()` 走 Metal。

**为什么值得做（剖析）：**
- P 1024 一步（编译版 17.5 ms），3 个 block 的前向 + 反向占 13.1 ms（75%）。
- 这一步受开销限制：一个 block 的时间里 57–92% 不随 batch 变。
- 每步 eager 约 728 次派发，block 约占 300 次。注意力最慢，只有 105–166 GFLOP/s。
- 但是能拿到多少还不确定：审查 B 的估计是整步 1.3–1.7 倍，正好落在 1.5 倍闸门附近（§9.2）。所以第 1 步里有一个继续 / 停下的检查点（§9.3）。

**范围外：**
- dropout（必须为 0）。
- fp16 / bf16：**只做 float32**。
- 因果掩码（以后的项目要的话再加，见 §10）。
- CUDA。
- 一个候选多个 token。
- 二阶导。
- `torch.func`（grad / vmap）。
- 改同时在跑的另一个训练的任何东西。

**给以后的项目复用：**
- 所有尺寸都是参数（§3）。DESIGN.md §2.2 的合法配置里，除了 §3.5 列的极限（只有内存）以外都能跑。
- 代码里没有 Wizard 专有的东西。
- 接口就是 `TfmModel(..., block_backend=...)`，加上 `nnx_tfm.metal` 里的配置对象。fit.py 不用改就能用；第 4 步给 fit 加了设置记录、`metal_shape` 和调优缓存的位置（fit 1.2.0，§2.6）。

---

## 2. API

### 2.1 打开

```python
model = nt.TfmModel(cfg, block_backend=None | "torch" | "metal" | "auto", metal_tuning=None, ...)   # None（不给）= 默认（1.5.0，见下）
model.metal_prepare(B, C, K, train=True)   # 可选，eager：先做规划（和调优），见 §2.3
model.block_backend_info()   # {"requested", "used": "metal"|"torch", "reason": None|str, "shape": {...}, "tuning": {...},
                             #  "path": {"ln_mm": "fast", "bwd_ffn": "tiled", ...}, "source_sha256": ..., "env": {...}}
                             #  —— 最近一次规划（§2.3）的结果；默认的模型 "requested" 是 "default"，另有键 "default"（这一种归一化的表项）
from nnx_tfm import metal as M
M.available()                                    # MPS + torch.mps.compile_shader + torch.library.custom_op 都在
M.BlockShape.from_model(model)                   # 结构参数（§3.1）
M.Tuning(...), M.Tuning.default_for(shape, run)  # 调优参数（§3.2）
M.check(shape, run, tuning) -> (ok, reason, path)
M.tune(shape, run, budget_s=120, cache=path)     # 自动调优（§3.8），只在 eager 里调用
M.block_forward(x, params, shape, run, tuning, kv_only=False)   # 函数式入口（测试和别的模型用）
M.dump_source(key, path)
```

各个值的意思：
- `"torch"`：PyTorch 的路径（`forward()` 和以前一样）。nnx-tfm 1.4.0 及以前的默认值（第 3 步的闸门判定以后也还是，到第 4 步才改）；nnx-tfm 1.5.0 起要明写。
- `"metal"`：一定走 Metal。做不到时抛 `NnxError("E_UNSUPPORTED", reason)`，不悄悄变慢。
- `"auto"`：能走 Metal 就走，不能就退回 PyTorch。原因记在 `block_backend_info()["reason"]`，每种原因警告一次。第 3 步的提速过了 1.5 倍（§9.2），第 4 步把默认改成了下面的“默认”。
- **不给（默认，nnx-tfm 1.5.0）**：取 `nt.DEFAULT_BLOCK_BACKEND[归一化]`，现在 LayerNorm 和 RMSNorm 都是 `"auto"`（每种归一化一项，可以单独改回 `"torch"`；2026-11-22 定的：MPS 上所有配置默认 Metal，§10.4）。和明写的 `"auto"` 有三点不同：(a) 参数全部落到 MPS 上时马上注册：用 `device="mps"` 构造时，或者在模型的 `_apply` 里（`model.to("mps")` 这类整个模型的移动），从不在 `forward` 里注册（fit 用 fullgraph 编译，图里不能有注册）；fragment 布局的探针也在这时跑一次（只在能规划 Metal 时）；(b) 退回时不发警告：原因写在 `block_backend_info()["reason"]`，原因的种类和明写 `"auto"` 的一样（§2.5）；(c) 反序列化（新进程里 `torch.load` 整个模型）时按存下的参数重新注册，本进程里的 `copy.deepcopy` 沿用原来的注册。不在 MPS 上时没有注册，就是 PyTorch 的路径（CPU 上和 `"torch"` 逐位相同，不 import `nnx_tfm.metal`）。参数是一部分一部分挪到 MPS 的（子模块的 `.to`、`load_state_dict(…, assign=True)`）时默认看不到，原因是 “not registered: every parameter is on MPS but the model was not moved as a whole; move it once with model.to("mps")”：把模型整个再移一次。注册本身抛了错时（比如 `NNX_METAL_TUNING` 写错），原因是 “not registered: the registration raised <类型>: <消息> …; fix it, then move the model once with model.to("mps")”，下一次注册或移动时清掉。实测（第 4 步，T19M，配置 P）：在 CPU 上建、由 fit 的 Trainer 移到 MPS、开 compile 训一步，一张图、没有断图、用了 Metal，损失和明写 `"auto"` 的逐位相同（两种归一化）；默认设置的 `torch.compile` 在 batch 64 和 37 上都能跑，和 eager 一致；整个模型存了以后在新进程里读回能跑；训练时 dropout > 0 不出声地退回；明写 `"torch"` 是 PyTorch 的 block。默认值实测覆盖的范围见 §9.2。
- `metal_tuning`：
  - `None`：用 §3.2 的缺省值（`Tuning.default_for`）；
  - 一个 `Tuning` 或 dict：只覆盖写到的字段；
  - `"cached"`：查调优缓存，没有就用缺省值；
  - `"tune"`：`metal_prepare` 时缓存里没有就当场调一次。调优只在 `metal_prepare`（eager）里做，从不在 forward 里做。forward 遇到没准备过的形状时用缓存或缺省值，info 里记 `"tuning_source": "default (not prepared)"`。
- 环境变量**只在注册时读一次**（存成模型上的普通字段，记进 info）：明写的 `"metal"`、`"auto"` 在构造时注册（设计时写的“构造时读”指的就是这个），默认的在参数落到 MPS 上时注册（见上）。注册以后再改环境变量不起作用（本进程里的拷贝沿用原来的注册；默认的模型在新进程里反序列化时重新注册、重新读环境变量；明写的 `"metal"`、`"auto"` 照 1.4.0：注册只在本进程里有效，新进程里读回的模型 forward 时报 E_STATE（nnx-tfm 1.5.1 也不改；1.5.1 让反序列化像构造一样载入 qswiglu、rswiglu 的门的库，所以默认的模型在 Metal 退回 PyTorch 时、明写 `"torch"` 的模型在新进程里也能跑，DESIGN.md 的变更记录）；token 是注册参数（形状、请求的后端、调优、两个环境变量、rsilu 的后端）的哈希，所以新进程里先注册过参数完全相同的明写模型时，读回的模型用那次注册）；`NNX_METAL_TUNING` 写错时注册就抛错：
  - `NNX_METAL_TUNING='{"ln_mm.rows":16,...}'`；
  - `NNX_METAL_DISABLE=1`：等于 `"torch"`。
- **模型上只放普通数据**（字符串、冻结的 Tuning、info 字典）。编译好的库、锁、调优器的状态都在模块级的缓存里（§3.7）。所以 fit 的 `copy.deepcopy(model)`（EMA 和导出，1.7.0 的 fit.py l.705、l.1150）照常能用，EMA 的副本做验证时也走 Metal。

### 2.2 和 rsilu / qsilu 后端共存

- `rsilu_backend` 只管 PyTorch 路径上的门（还有 MlpModel）。
- 走 Metal block 时，门在融合的核里，不调 qsilu.py 或 rsilu.py 的算子。门的 MSL 代码就是从它们那里取的（§6），info 里记下 `rsilu_backend` 在 block 里没用上。
- qsilu 的 `"auto"` 在 `torch.compile` 跟踪时选 eager，让 inductor 去融合。block 的 `"auto"` **不这样**：编译时也选 Metal，因为它是个不透明的大算子，inductor 只融合它周围的 PyTorch 部分（嵌入、读出）。

### 2.3 规划和跟踪分开（torch.compile 下的规矩）

fit 用 `torch.compile(fullgraph=True, dynamic=False)`，重编译上限 1、超了报错（1.7.0 的 fit.py l.13–14、l.443、l.821）。验证是 eager + no_grad，最后一批比较小（`drop_last=False`，1.7.0 的 fit.py l.683）。所以后端的决定分两层：

1. **规划（eager）：** `plan(B, C, K, train, device, dtype, dropout) -> key | None`。它做全部检查（§2.5）、建规范的 JSON 键和 sha256、生成源码、查调优缓存、发警告、更新 info。结果按形状放进模块级字典。
   - 用 `torch._dynamo.assume_constant_result` 包起来：dynamo 在跟踪时调用它一次，把返回的键当常量烧进图里，函数体本身不被跟踪。
   - 审查 A 的 CPU 探针和我的探针（torch 2.13，`backend="eager"`，fullgraph，重编译上限 1）都过了：函数体里有 json、hashlib、全局字典和 `warnings.warn`；两次编译调用之间夹一次另一个 B 的 eager 调用（往字典里加了新项），没有重编译，警告只发一次。
   - 也可以先调 `model.metal_prepare(...)`，跟踪时就只是查表。
2. **被跟踪的代码**只做：调 `plan(...)` 拿常量键；`if not torch.compiler.is_compiling() and _in_functorch(x)` 才查 functorch（同 qsilu `_pick` 的写法，编译时不碰 functorch 的检查）；然后调算子。
3. **库的编译**在算子体里懒做（算子对 dynamo 是不透明的，同 qsilu 的 `_metal_lib()`）。fake 实现从不编译。

审查 A 的探针证实了不这样做会坏：被跟踪的代码里直接 `warnings.warn`、json + hashlib、`torch._C._functorch.is_functorch_wrapped_tensor` 都让 dynamo 报 `Unsupported`；跟踪时读一个之后被 eager 调用改过的全局字典，会让守卫失效，触发 `FailOnRecompileLimitHit`。

### 2.4 自定义算子、autograd、opcheck

每层一次调用，算子注册在 `torch.library` 的命名空间 `nnx_tfm_metal` 里（写法同 qsilu.py：`custom_op` + `register_fake` + `register_autograd`）：

```
block_fwd_train(x, ln1_w, ln1_b, w_qkv, b_qkv?, w_proj, b_proj?, ln2_w, ln2_b, w1, b1?, w2, b2?,
                B:int, C:int, K:int, key:str, kv_only:bool) -> (y, *saved)              # saved 见 §5.4
block_fwd_infer(同上的输入) -> y                                                       # 不需要梯度时：不写 saved
block_bwd(dy, x, *saved, 权重..., B, C, K, key, kv_only) -> (dx, dln1_w, dln1_b, dw_qkv, db_qkv, dw_proj, db_proj,
                                                            dln2_w, dln2_b, dw1, db1, dw2, db2)   # 没有偏置时返回 0 元素张量，autograd 包装里换成 None
```

- **`key`** 是规划给的常量字符串。fake 实现**只用 x.shape 和整数参数**推出输出形状（opcheck 的 `test_aot_dispatch_dynamic` 会把尺寸变成符号）；key 只用来读 save.* 开关，决定哪些 saved 输出是 0 元素张量。
- **选哪个算子：** `torch.is_grad_enabled()` 而且有输入要梯度时用 `_train`，否则用 `_infer`。验证（no_grad）不写 saved。
  - 模型（`model.py` 的 `_forward_metal`）在调用 block 之前就要定下来，所以看的是：`x_ctx`、（有候选时）`x_cand`、block 的参数，还有投影（`proj`）和类型嵌入（`type_ctx`、`type_cand`）的参数，有一个要梯度就用 `_train`。进 block 的张量 X 是投影和类型嵌入从输入算出来的，所以它们的参数也算。1.6.0 及以前漏了这两样：block 全冻结（`requires_grad_(False)`）、只训投影或类型嵌入时选了 `_infer`，第一次 backward 报 “no autograd formula”（2026-12-03 的审查；T17d）。
  - grad 模式关着（no_grad、`inference_mode`）时只算 `torch.is_grad_enabled()`，后面的都不看，和以前一样。只给候选用的投影或 `type_cand` 要梯度、而这一批 K = 0 时也会选 `_train`（多存 saved，结果照样对）。
- **autograd：** `register_autograd(bwd, setup_context)`。
  - setup 存输入 x、权重和 saved 输出，并且调 `ctx.mark_non_differentiable(*saved)` 和 `ctx.set_materialize_grads(False)`。否则 autograd 每步给每个 saved 输出补一个全尺寸的 0 梯度（审查 A 的 CPU 探针证实；P 估计每层约 67 MB 的清零）。反向包装里 dy 可能是 None（按 0 处理）。
  - 审查 A 的探针：这样改以后 saved 输出的梯度是 None，opcheck 过（Optional 偏置给和不给都过），`aot_eager` 编译没有重编译。
  - 不存在的输出每次返回新建的 0 元素张量，不共享一个全局占位张量。
- **torch.compile：** 三个算子都是不透明节点，B、C、K、key、kv_only 都是常量。fit.py 的“重编译上限 1、超了报错”照旧成立（§2.3）。
- **opcheck：** `torch.library.opcheck` 查三个算子的 schema、fake、autograd 注册、aot dispatch（§8 T16b）。
- **torch.func / vmap：** 不注册 vmap。`"auto"` 在 functorch 包装的张量上退回 PyTorch（只在不编译时检查，见上）；`"metal"` 在那里抛错。
- 输入一律先 `.contiguous()`。权重本来就是连续的。

### 2.5 自动退回（`"auto"`）和原因

规划时按顺序检查，第一个不满足的就是记下的原因：

1. `metal unavailable`：没有 MPS、`compile_shader` 或 `custom_op`；或者注册时（明写的 `"metal"`、`"auto"`：构造时）设了 `NNX_METAL_DISABLE`。
2. `device`：参数或输入不在 MPS 上。
3. `dtype`：不是 float32（float64 参照、`emulate_f32` 都走 PyTorch）。
4. `dropout`：在训练模式下 dropout 或 attn_dropout > 0。
5. `mask`：不是 ctx-full。现在只有这一种；留着这一条给 v2 的 causal。
6. `functorch`：在 functorch 变换里（只在 eager 检查）。
7. `limits`：超出 §3.5 的极限，原因里写哪一条、值是多少。
8. `compile failed`：生成的源码编译失败，或者建管线失败。原因里带编译器的第一行错误。这算 bug，测试里不许出现。规划时就编译一次（eager）来发现它；算子体里的懒编译只是取缓存。

默认（不给 `block_backend`，nnx-tfm 1.5.0）退回的原因和上面一样，只是从不发警告：它在 plan.py 里注册成 `requested` = `"default"`，`_decide` 只在 `requested` 不是 `"default"` 时调 `_warn_once`（第 4 步对 `train/python/nnx_tfm/metal/` 只改了这一处）。原因只写在 `block_backend_info()` 里；默认没有注册时另有两种原因 “not registered: …”（§2.1）。“不发警告”指退回不发警告；两种不是退回的警告照旧：plan.py 的 “register forms off”（GPU 上 fragment 布局的探针失败时，Metal 照样跑，只是不用寄存器形式）和 tune.py 的尾部保护（调用方要的 cached 或 tuned 的 Tuning 触发时）。

### 2.6 和 fit.py

- **不改 fit.py 就能用：** 模型自己选后端。
- **第 4 步（改已有文件；fit 1.2.0，随 nnx-tfm 1.5.0，已实现，DESIGN-fit.md）：**
  - 设置记录加 `block_backend_used`（实际用的：`"torch"`、`"metal"`，模块没有 `block_backend_info` 或第一次前向没跑 block 时 `"n/a"`）和 `tuning_sha256`（Metal 用的 Tuning 的 sha256，别的情形 None）；给了 `FitConfig.metal_shape` 时在 `metal_prepare` 之后读，否则在第一次训练前向之后、反向之前读，验证以后不再读；
  - `SETTINGS_COMPARED` 加这两项：续跑不能换后端；`same-settings` / `check_same_settings` 也拒绝比较 PyTorch 的一组和 Metal 的一组（同种子时正好差这两项），所以这样的 A/B 用 `settings_diff` 核对差的正好是这两项（DESIGN-fit.md §7，本文 §9.4）；
  - `metal_tuning` 是 `"cached"` 或 `"tune"` 时，调优缓存放在 `run_dir/metal-tune.json`（调用方自己用 `tune.configure` 设了缓存位置时照用它的；写文件的是调优器，fit 和库本身都不写，§3.8）；
  - `FitConfig.metal_shape = (C, K)`：给了时 Trainer 在编译前调 `model.metal_prepare(batch_size, C, K, train=True)`；不给时在第一次训练前向里规划（新形状要编一个 Metal 库，时间算进第一步）；
  - `FIT_VERSION` 1.2.0：1.1.0 的检查点不能续跑。

---

## 3. 配置和可调参数

**规则（可检查，§8.1）：**
- **核模板里没有任何字面的模型尺寸或调优值。** 每个尺寸和每个调优值都来自 `BlockShape`、`RunShape` 或 `Tuning`，经生成器写进生成源码开头的 `constant constexpr` 块。生成的符号一律加 `NNX_` 前缀；`TMAX`、`QA`、`N1` 等门代码的名字保留不用。
- 数字只许出现在三个地方，各定义一次：
  - `metal/hw.py`：硬件常数（simdgroup 矩阵边长 8、SIMD 宽 32、threadgroup 内存上限 32768、每组线程上限 1024、每个核的缓冲绑定上限 31、最大缓冲长度）；
  - `metal/defaults.py`：Tuning 的缺省值、调优网格、计时次数；
  - `metal/limits.py`：硬上限（acc_max 的 20 等）。
- 每个可调的值都有文档写明的缺省值、覆盖的办法（§2.1），并且进调优器（§3.8）。

### 3.1 结构参数

| 对象 | 字段 | 编译期 / 运行期 | 来源 / 约束 |
|---|---|---|---|
| `BlockShape` | d, H, dh, h, ffn ∈ {relu, swiglu, rswiglu, qswiglu}, attn_bias, ffn_bias, norm ∈ {layernorm, rmsnorm}, norm_bias（第 2b 步；None = 这一种的默认：layernorm 有、rmsnorm 没有） | 编译期（写进源码） | 来自模型配置。H·dh ≠ d 允许；d、dh、h 任意（不要求是 8 的倍数）。norm、norm_bias 是默认值时不进键（以前的键不变） |
| | eps | 运行期标量 | float32 值。改 eps 不重编译 |
| | 派生：E = H·dh，F1 = g·h，scale = 1/√dh（float32） | 编译期 | 生成器算 |
| `RunShape` | B, C, K | 运行期（放在运行参数数组里，§3.7） | K = 0 表示没有候选。上界 n ≤ n_max |
| | n_max | 编译期 | 缺省 pad8(C + K)，可以覆盖。threadgroup 数组按它定大小。C + K 不超过它就不重编译 |
| | kv_only | 运行期标志 | 最后一层的捷径（§4.6） |
| 模型 | L | 不进核 | 每层一次调用，所以 L 是任意的 |

校验：`BlockShape.validate()` 查 DESIGN.md §2.2 的范围，再查 §3.5 的极限，超了就给出 reason 字符串。

### 3.2 调优参数（`Tuning`，都是编译期的，冻结的 dataclass，可以序列化成 JSON）

每个核有自己的一组参数，用前缀区分。下表的“P 缺省”就是 `Tuning.default_for` 对 P 给的值；对别的配置，`default_for` 按 §3.3 的公式，在 acc_max、线程数、绑定数的限制下取满足预算的值（先取大的 M，放不下再减 Nt、kc）。

**行核（矩阵乘为主）：** 每个前缀都有同样的 5 个字段 `rows` (M，8 的倍数，≥ 8)、`cols` (Nt，8 的倍数；门的核里按 (a, c) 列对计)、`kc`（归约维分块，8 的倍数）、`sg`（每组 simdgroup 数，线程数 = 32·sg，1..32）、`stage_w`（权重块先放进 threadgroup，还是直接从设备 `simdgroup_load`）。

| 前缀 | 核 | P 缺省 (rows, cols, kc, sg, stage_w) | 另外的字段 |
|---|---|---|---|
| `ln_mm` | F1：LN1 + qkv | 32, 64, 32, 4, true | `col_split`（列方向再拆成几个 threadgroup，> 1 时 LN 在每组里重算；缺省 1） |
| `ffn` | F3：proj + LN2 + ff1 + 门（+ ff2） | 32, 32, 32, 4, true | `fuse_ff2`（ff2 + 残差并进同一个核，hid 留在片上；缺省 true） |
| `ff2` | F4：ff2 + 残差（不合并时） | 32, 64, 32, 4, true | |
| `bwd_ffn` | G1：FFN + LN2 + proj 的反向 | 16, 64, 32, 4, true | |
| `bwd_qkv` | G3：qkv + LN1 的反向 | 32, 64, 32, 4, true | |
| `mm_rows` | tiled 路径的通用矩阵乘（§3.4） | 32, 64, 32, 4, true | |
| `wgrad` | 权重梯度的分组核（§5.2） | rows 512（每段归约几行），tile (32, 32)，sg 4 | `acc`（每个 simdgroup 的累加块数，≤ acc_max；缺省 16）、`ln_on_load`（载入时现算 x̃；缺省 true） |

**注意力：**

| 字段 | 意思 | P 缺省 | 取值 |
|---|---|---|---|
| `attn.samples` (S) | 每组几个样本 | 2 | ≥ 1 |
| `attn.heads` (Hg) | 每组几个头 | 8 | 1..H |
| `attn.regs` | 每条线程的活 float 预算（q、acc 等数组的总和；§3.3） | 32 | ≥ 4 |
| `attn.lanes` | 每个 (查询, 头) 用几条线程；缺省 = 满足 regs 的最小 2 的幂 | 由 regs 定（P：1） | 1, 2, 4, 8, 16, 32 |
| `attn.acc` | 累加放寄存器还是 threadgroup（dh 很大时） | reg | reg / tg |
| `attn_stream.kblock`、`.qblock`、`.heads` | tiled 流式注意力（前向、反向共用）：每块几个 key、几个查询、几个头 | 32, 32, 4 | 8 的倍数；1..H |
| `bwd_attn.samples`、`.heads`、`.lanes`、`.regs` | 注意力反向（fast） | 2, 8, 由 regs 定（P：1）, 32 | 同上 |
| `bwd_attn.stage` | 每个阶段只放它要的（per_phase）还是一起放（all） | per_phase | per_phase / all |

**其它：**

| 字段 | 意思 | P 缺省 | 取值 |
|---|---|---|---|
| `path` | 全局：`auto` / `fast` / `tiled`。auto 是能放进片上就走 fast | auto | |
| `path_by_kernel` | 按核覆盖，比如 `{"bwd_ffn": "tiled"}` | {} | 核名 → fast / tiled |
| `row_stats.rows`、`.sg` | tiled 路径的 LN 统计核：每组几行、几个 simdgroup | 8, 4 | 8 的倍数；1..32 |
| `ln_bwd.rows`、`.sg` | tiled 路径的 LN 反向核 | 8, 4 | 同上 |
| `colsum.chunk` | 一维梯度第一级：每条线程归约几个部分和（组内用固定形状的两两相加） | 16 | ≥ 1 |
| `colsum.threads` | 一维梯度归约核每组线程数 | 256 | 32 的倍数，≤ 1024 |
| `colsum.mode` | 第二级：再派发一次 / 最后一个 threadgroup 收尾（整数原子计数）/ 并进 wgrad 核 | two_dispatch | two_dispatch / last_group / in_wgrad |
| `save.ln_out` | 存 LN 的输出 x̃1、x̃2，还是反向里重算（§4.4） | recompute（wgrad 核 + ln_on_load 时）；mm 模式下 save | save / recompute |
| `save.hid` | 存门的输出 hid，还是反向里从 u 重算 | save | save / recompute |
| `save.attn` | 存 lse（反向重算 P），还是存整个 P | lse | lse / probs |
| `wgrad.mode` | 权重梯度用 `torch.mm` 还是分组核（§5.2） | 第 2 步按测量定；参照臂是 mm | mm / kernel |
| `fp_contract` | 整个生成源码的 `#pragma METAL fp contract` | off | off / fast（只在 T15c、T16c 仍逐位时才可用，§6.1） |
| `tg_mem_bytes` | 每组 threadgroup 内存的预算 | 32768 | ≤ hw 上限 |
| `acc_max` | 每个 simdgroup 最多几个 8×8 累加块（寄存器压力，§3.3） | 16 | 1..20（硬上限，limits.py）；调优器可探到 24 |

- 覆盖：构造参数 `metal_tuning`、环境变量 `NNX_METAL_TUNING`，或者调优缓存（§2.1）。
- 不合法的组合在 `Tuning.validate(shape, run)` 里就报出具体哪个核、要多少字节、预算多少、绑定数多少，不等到编译。
- 某个核在给定 Tuning 下超了 acc_max 或线程数时，`validate` 把这个核送去 tiled 路径（记在 `path` 里），不去生成会溢出寄存器的核。
- 不提供 `save.o`、`save.xmid` 的重算：重算 o 要在反向里再跑一遍注意力前向，重算 x_mid 要再做一次 proj 矩阵乘，各只省 64 float/行（P）。以后真缺显存再加。

### 3.3 片上 fast 路径的范围（32 KB threadgroup 内存，寄存器）

所有尺寸都按 float32 记，单位是 float（4 字节），预算 8192 float = 32768 B。dp = pad8(d)，Ep = pad8(E)，hp = pad8(h)，Cp = pad8(C)，np = pad8(n)。ge 是尾声的列宽系数：F3 的门尾声 ge = 2（a、c 两块），其余 ge = 1。下面是每个核的 threadgroup 用量公式，生成器和 `validate` 用的是同一份代码；T15b 还核对它等于管线报告的 `static_thread_group_memory_length`（按每个数组 16 字节对齐以后）：

| 核 | threadgroup 用量（float） |
|---|---|
| F1 ln_mm | M·dp（x̃1）+ Nt·kc·[stage]（Wᵀ 块）+ sg·64（尾声暂存）+ 2M（μ、r） |
| F2 attn_fwd | S·2·Cp·Hg·dh（只放上下文的 K、V；q、acc 在寄存器里，候选自己的 k、v 从设备读） |
| F3 ffn（fuse_ff2） | M·dp（x_mid → 原地 x̃2）+ max(M·kc, M·hp)（o 的 A 块；之后是 hid）+ g·Nt·kc·[stage]（门的 a、c 两块权重都要在）+ sg·64·ge + 2M |
| F3 ffn（不合并） | M·dp + M·kc + g·Nt·kc·[stage] + sg·64·ge + 2M；F4 ff2：M·kc + Nt·kc·[stage] + sg·64 |
| G1 bwd_ffn | M·2hp（du）+ M·dp（dx̃2 → 原地 dx_mid）+ M·kc（dy 的 A 块）+ Nt·kc·[stage] + sg·64 + 4M |
| G2 bwd_attn（per_phase） | S·max(2·Cp·Hg·dh, 2·np·Hg·dh + 2·np·Hg)（A 阶段：上下文 K、V；B 阶段：全部查询的 q、dO，加 lse、D） |
| G2 bwd_attn（all） | S·(4·np·Hg·dh + 2·np·Hg) |
| G3 bwd_qkv | M·kc（dqkv 的 A 块）+ Nt·kc·[stage] + M·dp（dx̃1）+ sg·64 + 2M |

说明：
- **尾声：** 偏置用步长为 0 的 `simdgroup_load` 预先载入累加器（审查 B 实测可用）。残差、门、边界块（列越界比如 h = 85 时的第 80–87 列，或最后一个不满的行块）都经每个 simdgroup 自己的 8×8 暂存区（sg·64·ge）逐元素做，再带边界检查写回设备。不依赖 `thread_elements()` 的线程布局（没有文档）。
- **门的核：** Nt 按 (a, c) 列对计，a 和 c 的权重块同时在 threadgroup 里（g·Nt·kc），同一个 simdgroup 拥有配对的 a、c 累加块。
- **矩阵乘按列块做：** F3 的 proj、G1 的 dx̃2、G3 的 dx̃1 都按 Nt 列块累加，尾声写进 threadgroup 里的整行区（M·dp），所以累加块数和 d 无关。
- **寄存器：** 每个 simdgroup 的累加块数 = (M/8)·(Nt/8)·ge / sg ≤ acc_max。审查 B 实测（纯 MMA 核，128 线程）：每个 simdgroup 8–24 块是 7.4–7.7 TFLOP/s，32 块掉到 0.75，48 块 0.32；管线照样报告每组上限 1024 线程，`[[max_total_threads_per_threadgroup(128)]]` 也没用。真实的核活变量更多，悬崖会更早，所以缺省 16、硬上限 20。
- **注意力的寄存器：** F2 每条线程 q + acc = 2·dh/lanes 个 float；G2 的 B 阶段 k、v、dk、dv = 4·dh/lanes 个。lanes 取让它 ≤ attn.regs（缺省 32）的最小 2 的幂，上限 32（`simd_shuffle_xor` 求和）。lanes = 32 还超预算时（F2 的 dh > 512，G2 的 dh > 256），`attn.acc = tg`：累加放进 threadgroup，用量另加 S·np·Hg·dh（G2 加倍），放不下就走 tiled。

三个参照配置的算术（P：d 64、E 64、h 85 → hp 88、C 22 → Cp 24、n 23 → np 24；B：C 14 → Cp 16、n 15 → np 16；X：d 128、E 128、h 256、C 48、n 56）：

| 核 | P | B | X |
|---|---|---|---|
| F1（M 32，Nt·kc 2048，sg 4） | 2048 + 2048 + 256 + 64 = 4416（17.7 KB）✓ | 同 P ✓ | 4096 + 2048 + 256 + 64 = 6464（25.9 KB）✓ |
| F2 | S 2，Hg 8：2·2·24·64 = 6144（24.6 KB），384 线程 ✓ | S 3：3·2·16·64 = 6144，384 线程 ✓ | S 1，Hg 4：2·48·64 = 6144（24.6 KB），224 线程 ✓ |
| F3 fuse_ff2（Nt 32 对，kc 32，sg 4） | M 32：2048 + 2816 + 2048 + 512 + 64 = 7488（30.0 KB）✓ | 同 P ✓ | M 16：8736 ✗ → M 8：1024 + 2048 + 2048 + 512 + 16 = 5648（22.6 KB）✓ |
| G1（Nt 64，kc 32，sg 4） | M 16：2816 + 1024 + 512 + 2048 + 256 + 64 = 6720（26.9 KB）✓（M 32 是 11136 ✗） | 同 P ✓ | M 8：4096 + 1024 + 256 + 2048 + 256 + 32 = 7712（30.8 KB）✓ |
| G2 per_phase | S 2，Hg 8：2·max(3072, 3072 + 384) = 6912（27.6 KB），384 线程 ✓ | S 3：3·(2048 + 256) = 6912 ✓ | S 1，Hg 4：7168 + 448 = 7616（30.5 KB），lanes 2，448 线程 ✓ |
| G3（M 32，kc 32，Nt 64，sg 4） | 1024 + 2048 + 2048 + 256 + 64 = 5440（21.8 KB）✓ | 同 P ✓ | 1024 + 2048 + 4096 + 256 + 64 = 7488（30.0 KB）✓ |

累加块（P 缺省）：F1 (4·8)/4 = 8；F3 的 ff1 (4·4·2)/4 = 8，proj、ff2 (4·4)/4 = 4；G1 (2·8)/4 = 4；G3 (4·8)/4 = 8。都 ≤ 16。

fast 路径的条件：每个核取最小的分块（M 8、Nt 8、kc 8、sg 1）时还能满足上面的公式和 acc_max。大致是：
- F1、G3：d ≤ 约 1000；
- F3（门）：d + h ≤ 约 990；
- G1：2h + d ≤ 约 995；
- F2：每个 (样本, 头) Cp·dh ≤ 4096；G2：np·(dh + 1) ≤ 4096（例如 n 128 × dh 16 可以，n 128 × dh 32 的 G2 走 tiled）；
- 线程数 S·np·Hg·lanes ≤ 1024，所以 np·lanes ≤ 1024。

不满足的核单独走 tiled（每个核单独判断，记在 info 的 `path` 里，比如 `{"ln_mm": "fast", "bwd_ffn": "tiled", ...}`）。

**绑定数：** 每个核的缓冲绑定 ≤ 31（Metal 的上限：审查 B 实测 `[[buffer(31)]]` 编译报错 “must be between 0 and 30”）。调用约定见 §3.7；`validate` 和 T15a 数每个生成的核的绑定数。

### 3.4 tiled / 流式路径（一般尺寸）

尺寸超出 fast 路径时照样在 Metal 上跑，只是 kernel 多一些、要多走几次设备内存。每个模板用自己前缀的 Tuning 字段（§3.2）：

- **矩阵乘：** `mm_rows`（字段 `mm_rows.*`）：A 行块 × Wᵀ，沿归约维按 kc 分块流过 threadgroup，输出按 Nt 分块。用量 M·kc + g·Nt·kc + sg·64·ge + 2M。
  - 序言可以选：LN-on-load，即载入 A 的元素时就地算 (x − μ)·r·γ + β，μ、r 来自前面的 `row_stats` 核。
  - 尾声可以选：偏置、残差、门（门对 j 同时出 a_j 和 c_j 两列，所以任何 h 都能把门做成尾声）。
  - 这样就不需要整行放在片上。
- **LN 统计：** `row_stats`（字段 `row_stats.*`）：每行分块算 (个数, 均值, M2)，块之间用 Chan 的合并公式（Welford 一类），不用 E[x²] − μ²（§4.2）。
- **LN 反向：** dx̃ 先写回设备，`ln_bwd_rows`（字段 `ln_bwd.*`）按行流两遍（先求 Σ dx̃·γ 和 Σ dx̃·γ·x̂，再写 dx），同时写 γ、β 的部分和。
- **FFN 链：** 拆开成两个核：`ff1 + 门` 和 `ff2 + 残差`。反向同样拆成 `dhid → du` 和 `du·W1 → LN2 反向`。
- **注意力：** `attn_stream_fwd`（字段 `attn_stream.*`）：每组一个样本的 qblock 个查询 × heads 个头，按 key 分块（每块 kblock 个）流过 threadgroup，用在线 softmax，所以对 n 没有片上限制。用量 2·kblock·heads·dh（+ `attn.acc = tg` 时 qblock·heads·dh）。
  - `attn_stream_bwd`：A 阶段（dQ）每个查询扫 key 块；B 阶段（dK、dV）每个 key 扫查询块（qblock，放 q、dO、lse、D：2·qblock·heads·dh + 2·qblock·heads）。lse、D 从设备读。
  - dh 很大时用 lanes 条线程分摊 dh（§3.3 的寄存器规则）。
- tiled 路径和 fast 路径算的是同一个函数，只是求和顺序可能不同。测试按容差比（§7、§8）。

### 3.5 明确的极限（超出就退回 PyTorch，原因 `limits`）

真正的极限只有内存：
- 单个张量（包括部分和缓冲）不超过 MPS 能分配的最大缓冲。第 1 步测出这台机器的值写进 hw.py。
- 下标：每个 threadgroup 的基址偏移用 64 位（`ulong`）算，块内用 32 位，所以没有 2³¹ 元素的限制。
- 其余就是 DESIGN.md §2.2 的范围（d ≤ 4096，heads ≤ 256，headDim ≤ 1024，H·dh ≤ 16384，h ≤ 65536，C ≤ 4096 个 token），tiled 路径都能跑。dh 到 1024 靠 lanes 32 + `attn.acc = tg`。
- 一维梯度的部分和个数没有限制：`colsum` 的两级树对任何个数都成立，`default_for` 在个数很大时加大 chunk。
- n 没有单独的限制：fast 路径放不下就走流式注意力。
- 第 1 步的 T15 要覆盖每条极限的两边：恰好在极限内的跑 Metal（放得进 4 GB 测试进程的话），超一点的只用 `M.check` 查给出的原因对。

### 3.6 不是 8 的倍数的尺寸

一律在核里补齐和屏蔽，从不拒绝：
- **载入：** 行块和权重块按 pad8 分配 threadgroup 内存。越界的元素载入时填 0（带边界检查的载入，只在边上的块里生成）。行数 N 不是 M 的倍数时，最后一组多出来的行载入 0、不写回。
- **LN：** 均值的和只加 i < d（补位本来就是 0），方差只算 i < d，除以真实的 d。x̃ 的补位列写 0，所以矩阵乘的补位贡献 0。
- **门：** u 在设备上是 [N, 2h] 不补位（和 PyTorch 布局一致：a 在 [0, h)，c 在 [h, 2h)）。片上 a、c 各补到 hp，补位列的门输出写 0、不写回。
- **注意力：**
  - dh 是编译期常数，循环展开。lanes 不整除 dh 时，每条线程分到 ⌈dh/lanes⌉ 个，越界的部分按 0 算（编译期就知道哪几条线程有补位）。
  - E 作为矩阵乘的维度时补到 Ep。
  - n 补到 np，越界的 key 不参加 max 和求和（按 j < n 的循环边界控制，不靠 −∞ 分数）。
- 生成器在维度恰好是分块倍数时省掉边界检查。这是编译期就知道的，运行期的 N 例外，N 的边界只查最后一组。

### 3.7 源码生成、调用约定、编译缓存

- `metal/gen.py`：`generate(shape, tuning, n_max) -> str`。
  - 开头是 `#pragma METAL fp contract(off)`（或 Tuning 的 `fp_contract`），然后是常数块（`constant constexpr uint NNX_D = …; NNX_DP = …; NNX_M_LN = …;` 等）。
  - 然后是门的辅助函数（§6），然后是各个核的模板实例。
  - 模板是 `metal/templates/*.metal.in`，只引用符号名。缓冲的绑定号由生成器按顺序填（模板里写 `[[buffer(@x@)]]` 这样的占位）。
- **调用约定（绑定 ≤ 31）：**
  - 整数运行参数（N、B、C、K、kv_only、行偏移等）合成一个 Python int 列表传进去，核里是 `constant long* NNX_RP`（审查 B 实测：torch 的 `compile_shader` 把 Python int 传成 8 字节 int64，list[int] 传成 int64 数组，Python float 传成 4 字节 float32）。eps 单独一个 float。
  - 一维梯度的部分和写进一个合并的缓冲，各段的偏移是编译期常数。
  - 可选的输出（x̃、hid、调试用的 dhid）不存在时不绑定。
- 编译：`torch.mps.compile_shader(src)`（只收源码字符串，没有 function constants，所以每种配置生成自己的源码）。
  - 模块级缓存：sha256(src) → 库。只在 eager 的规划和不透明的算子体里读写，从不在被跟踪的代码里读（§2.3）。info 里记源码的 sha256。
  - 编译时间：审查 B 实测一个 15 个核的库 0.06–0.07 s（重复编译 0.016 s）。
  - 编译后读管线的 `max_threads_per_threadgroup`、`thread_execution_width`、`static_thread_group_memory_length`（Python 能拿到，审查 B 实测），在 `check()` 里核对。
- threadgroup 数组的大小是编译期常数，这也是必须按配置生成源码的原因。管线建不起来当作 `compile failed`（§2.5）。

### 3.8 自动调优

- **入口：** `M.tune(shape, run, budget_s, cache)`，只在 eager 里（`metal_prepare` 或者直接调用），从不在 forward 里。fit 从不隐式调优，因为调优会改变求和顺序，影响可复现。
- **候选：** 每个核单独枚举它的参数网格（defaults.py：rows ∈ {8, 16, 32, 64}，sg ∈ {1, 2, 4, 8}，Nt ∈ {16, 32, 64}，kc ∈ {8, 16, 32}，stage_w，fuse_ff2，S，Hg，lanes，regs，kblock，qblock，stage，colsum.*，wgrad.*，acc_max ≤ 24）。
  - 先用 §3.3 的公式、累加块上限、线程数、绑定数剪枝。
  - 每个核生成、编译自己的源码；单独计时，其它核用当前最好的，坐标下降两轮。
  - 计时：每个候选预热 3 次，再测 20 次，取中位数，和缺省交错测。
  - **噪声规则：** 只有在两次独立的交错测量里都比缺省快 ≥ 5% 才算赢（审查 B 实测，另一个训练共用 GPU 时同一个核在重复测量之间是 1.52–2.21 TFLOP/s）。
  - **溢出规则：** 分块变大一档而时间变成 > 2 倍的，当作寄存器溢出，丢掉这一档和更大的。
  - 编译失败或建管线失败的候选记成无效。
- **正确性：** 胜出的组合和缺省组合都在一个缩小的 batch（B ≤ 64，同样的 C、K）上对 CPU float64 参照算，按 §7 的规则（基线在同一个 batch 上算）。不过就丢掉，记下来。
- **缓存：** JSON 文件，键是 (设备名、macOS 版本、torch 版本、nnx_tfm 版本、生成器和模板的 sha256、BlockShape、n_max、B 分档（2 的幂）)。值是 Tuning 和计时表。
  - 位置由调用方给（fit 放在 `run_dir/metal-tune.json`，只在 `metal_tuning` 是 `"cached"` 或 `"tune"` 时，§2.6）。不给就只放内存。库不往家目录写。键里有 nnx_tfm 的版本，所以 nnx-tfm 1.4.0 时存的条目在 1.5.0 里、1.5.0 时存的在 1.5.1 里（1.5.1 的在 1.6.0 里、1.6.0 的在 1.7.0 里也一样）都查不到（照设计，重新调优或用缺省值）。
- 调优要占 GPU：另一个训练在跑时，只在事先定好的空档里调，每次 ≤ budget_s。

---

## 4. 前向核

### 4.1 布局

- 每层的输入是一个行矩阵 X [N, d]：先放上下文行（样本 b 的第 t 个 token 是第 b·C + t 行），再放候选行（第 B·C + b·K + j 行）。
- `TfmModel` 的 Metal 路径在第 0 层之前把 ctx、cand 两个 token 张量 `torch.cat` 成 X，最后一层之后再切开，切出来的是视图。
- 普通层的保存张量都用这个行号，列不补位，布局和 PyTorch 的同名张量一样，所以权重梯度可以直接用 torch.mm。kv_only 层的例外见 §4.6。
- 权重是 nn.Linear 的 [out, in]。核里的 B 操作数是 Wᵀ，用 `simdgroup_load(…, transpose)` 或者转置着放进 threadgroup。

### 4.2 一层的前向（fast 路径：3 个核；fuse_ff2 关掉时 4 个）

| 核 | 网格 | 做什么 | 写到设备 |
|---|---|---|---|
| F1 `ln_mm` | ⌈N/M⌉ 组（× col_split），32·sg 线程 | 载入 M 行 → LN1（每个 simdgroup 管几行，两遍法，见下）→ x̃ 放进 threadgroup → 对每个 Nt 列块：沿 kc 做 8×8 MMA，偏置预载进累加器 | μ1、r1、x̃1（save.ln_out = save 时）、qkv [N, 3E] |
| F2 `attn_fwd` | ⌈B/S⌉ × ⌈H/Hg⌉ 组，S·np·Hg·lanes 线程 | 把这些样本、这些头的上下文 K、V 放进 threadgroup；每条线程一个 (查询行, 头)：q 在寄存器里，在线 softmax | o [N, E]、lse [N, H] |
| F3 `ffn` | ⌈N/M⌉ 组 | o 块（按 kc 流入）× Wprojᵀ，按 Nt 列块 + b + x 残差 → x_mid 写进 threadgroup 的整行区 → LN2（两遍法）→ x̃2（原地）→ 对 j 分块：ff1 的 a、c 两列块 → 门 → hid 块写进 threadgroup → （fuse_ff2）hid × W2ᵀ + b2 + x_mid → y | x_mid、μ2、r2、x̃2（save 时）、u [N, F1]、hid [N, h]（save 时）、y [N, d] |
| F4 `ff2_res`（不合并时） | ⌈N/M⌉ × ⌈d/Nt⌉ | hid × W2ᵀ + b2 + x_mid | y |

- **启动数：** 每层 3–4 个，P（L = 3）每步前向 9–12 个。现在 eager 每个 block 前向 39 次派发（剖析）。
- **8×8 MMA 的分工：** 输出块 M×Nt 切成 8×8 小块，按 (M/8)×(Nt/8) 排成网格分给 sg 个 simdgroup，每个 simdgroup 至多 acc_max 块。
  - 内循环是 k 每次走 8：`simdgroup_load` A 块、B 块（来自放进来的 Wᵀ 块），然后 `simdgroup_multiply_accumulate`。
  - 权重块放进 threadgroup 时，全组线程协作载入，前后各一次 `threadgroup_barrier`。
- **尾声：** 见 §3.3（偏置预载；残差、门、边界块经每个 simdgroup 的 8×8 暂存区）。
- **LN 的方差（两遍法）：** 整行已经在 threadgroup 里，先求 μ = Σx/d，再求 var = Σ(x − μ)²/d，不用 E[x²] − μ²（|μ| ≫ σ 时 float32 会丢位数，甚至变成负数）。var 夹到 ≥ 0，r = `precise::rsqrt(var + eps)`。tiled 路径用 §3.4 的 Chan 合并。

### 4.3 ctx-full 注意力（含候选）

F2 的每个样本 b：
- 上下文查询行 i ∈ [0, C)：key = 上下文行 0..C−1。
- 候选查询行（B·C + b·K + j）：key = 这个样本的上下文行 0..C−1，再加它自己（它自己的 k、v 来自它自己那一行的 qkv）。候选之间互相看不见。

所以 threadgroup 里只放上下文的 K、V（Cp 行），候选自己的 k、v 从设备读进寄存器。线程数按 np 算。MSL 草图（fast 路径，lanes = 1）：

```
// thread → (s, r, hd)：样本、查询行（0..C-1 是上下文，C..C+K-1 是候选）、头
float q[NNX_DH]; load_q(row(s, r), hd, q);              // 来自 qkv 的 [hd*DH, (hd+1)*DH)
float m = dot(q, Ktg[s][0][hd]) * NNX_SCALE, z = 1, acc[NNX_DH]; copy(Vtg[s][0][hd], acc);   // 从第 0 个 key 起（C ≥ 1）
for (uint j = 1; j < C; ++j) online_step(dot(q, Ktg[s][j][hd]) * NNX_SCALE, Vtg[s][j][hd], m, z, acc);
if (r >= C) { load_kv_self(row(s, r), hd, ks, vs); online_step(dot(q, ks) * NNX_SCALE, vs, m, z, acc); }
o[row][hd*DH + e] = acc[e] / z;  lse[row][hd] = m + precise::log(z);
```

- `online_step` 是标准的在线 softmax：m' = max(m, s)，z、acc 按 exp(m − m') 缩放，再加 exp(s − m')。
- m 从第一个 key 的分数开始，不用 −INFINITY（不依赖 compile_shader 的数学模式对 inf 的处理，§6.3）。
- exp、log 用 `precise::exp`、`precise::log`（§6.3）。
- 候选行的线程数等于样本数 × K × Hg。K 比 C 小很多时，有些线程闲着，这算在调优里。

### 4.4 存什么（save）、重算什么

缺省全存，除了注意力概率（只存 lse，反向重算 P）。每行存的 float 数（普通层）：

| 张量 | 每行 float | 什么时候不存 |
|---|---|---|
| μ1, r1, μ2, r2 | 4 | 一直存 |
| x̃1, x̃2 | 2d | save.ln_out = recompute |
| qkv | 3E | 一直存 |
| lse | H | save.attn = probs 时改存 P [B, H, n, n] |
| o | E | 一直存（dWproj 和 D = Σ dO·O 要用） |
| x_mid | d | 一直存（LN2 反向要用） |
| u | F1 | 一直存（门的反向要用） |
| hid | h | save.hid = recompute |

加上层输入 x（算子的输入，autograd 本来就留着）。

重算的两种做法和它们省什么：
- **wgrad 分组核 + `wgrad.ln_on_load`（推荐）：** x̃ 在载入 dW1、dWqkv 的 B 操作数时从 x / x_mid 和 μ、r 现算，**从不写出**。省显存，也省前向 128 float/行（P）的写，3 层约 36 MB/步。hid 同理在载入 dW2 的操作数时从 u 现算。
- **mm 模式下 recompute：** torch.mm 要现成的张量，所以 G1 重算并写出 x̃2 和 hid（G1 在门的反向里本来就算 qs_val(a)），G3 重算并写出 x̃1。这**不省**流量（同样的写，只是从前向挪到反向），只降低峰值显存：反向开始时只有当前这一层的 x̃ 和 hid 在，峰值约少 (L − 1)·(2d + h) float/行（P：约 2·213·4·23552 B ≈ 40 MB，估计）。

每步的显存（float32，全存）：
- **P**（N = 1024·23 = 23552）：715 float/行 = 2860 B → 每层 67.4 MB，3 层 202 MB，加上每层输入 6.0 MB。
- **X**（N = 512·56 = 28672）：1676 float/行 = 6704 B → 每层 192 MB，4 层 769 MB。
- 反向的临时张量（du、dqkv、do、dx_mid、dx）：P 约 52 MB，X 约 147 MB。
- 都在测试进程 4 GB 的上限以内。

### 4.5 FLOP 和内存流量（P，B 1024，一层）

- **FLOP：** 每行前向 64·192 + 64·64 + 64·170 + 85·64 = 32704 次乘加，每层前向 1.54 GFLOP。反向（输入梯度 + 权重梯度）是它的 2 倍。3 层前向 + 反向约 13.9 GFLOP。注意力每层前向约 0.13 GFLOP，反向约 0.33 GFLOP（估计，按 2.5 倍）。
- **X：** 每行 163840 次乘加，每层前向 9.4 GFLOP，4 层前向 + 反向约 113 GFLOP。

**屋顶线表**（我按 §4.2、§5 的读写清单算的；时间 = max(字节/带宽, FLOP/速率)；带宽是审查 B 实测的 196 GB/s（64 MB 拷贝，最好的一次）和 150 GB/s（18 MB）；3 TFLOP/s 是假设的融合矩阵乘速率，不是测量）：

| 核 | 读 + 写（float/行） | MB/层 | GFLOP/层 | 流量下限 ms（196 / 150 GB/s） | 3 TFLOP/s 时 ms |
|---|---|---|---|---|---|
| F1 | 64 + 258 = 322 | 30.3 | 0.58 | 0.155 / 0.202 | 0.19 |
| F2 | 192 + 72 = 264 | 24.9 | 0.13（不是 MMA） | 0.127 / 0.166 | — |
| F3 | 128 + 449 = 577 | 54.4 | 0.96 | 0.277 / 0.362 | 0.32 |
| G1 | 300 + 298 = 598 | 56.3 | 0.96 | 0.287 / 0.376 | 0.32 |
| G2 | 328 + 192 = 520 | 49.0 | 0.33（估计，不是 MMA） | 0.250 / 0.327 | — |
| G3 | 322 + 64 = 386 | 36.4 | 0.58 | 0.186 / 0.242 | 0.19 |
| 权重梯度（每个操作数读一次） | 767 + 0 | 72.3 | 1.54 | 0.369 / 0.482 | 0.51 |
| 合计 | 3434 | 323.5 | | 1.65 / 2.16 | |

- 3 层合计约 0.97 GB/步，只算流量就是 4.95 ms（196 GB/s）到 6.5 ms（150 GB/s），安静时假设 250 GB/s 是 3.9 ms（估计）。
- 用 `ln_on_load` 不写 x̃1、x̃2：每行少 128 float，约 0.93 GB/步。
- 生产者 → 消费者的 18 MB 张量（F1 → F2 的 qkv，G2 → G3 的 dqkv）有多少命中系统级缓存，第 3 步测。
- 第 3 步给每个核报实际达到的 GB/s 和 TFLOP/s。

### 4.6 最后一层的捷径和 K = 0（同 model.py）

- **什么时候用 kv_only：** 不需要池化（没有上下文头，候选头也不 pooled，比如 B）而且有候选（K > 0）时，最后一层用 `kv_only = True`。
- **什么时候整个跳过：** K = 0（`forward(x_ctx, None)`，或者 x_cand 的 K 是 0）而且不需要池化时，什么都不用输出（model.py 返回 `Out(None, None)`），Metal 路径不跑任何 block。
- 需要池化（P）时最后一层算全。K = 0 而需要池化时，所有层都算全（没有候选行）。

**kv_only 层的确切规定：**
- 一次启动里，前 ⌈B·C/M⌉ 组是上下文行，后面的组是候选行，按组号区分，不多启动。
- F1 对所有 N 行算 LN1（μ1、r1、x̃1 都是 N 行）。上下文行只算 qkv 的 [E, 3E)（K、V），**Q 列写 0**（这样保存的 qkv 每个元素都有定义）。
- F2 只算候选查询。F3、F4 只算候选行。
- **只有候选行的保存张量紧凑地存成 [N_c, ·]：** lse、o、x_mid、μ2、r2、x̃2、u、hid。输出 y 是 [N_c, d]，dy 也是 [N_c, d]。
- 反向：
  - G1 只跑 N_c 行。
  - G2 的 B 阶段：上下文 key 只扫这个样本的候选查询（上下文查询没算 q、lse，不能碰）。上下文行的 dq 列**写 0**。
  - G3 跑全部 N 行：上下文行 dx = 0 + LN1 反向（dqkv 的 Q 列是 0），候选行 dx = dx_mid + LN1 反向。
  - torch.mm 的行范围：dW2 = dyᵀ@hid、dW1 = duᵀ@x̃2、dWproj = dx_midᵀ@o 都在 N_c 行上；dWqkv = dqkvᵀ@x̃1 在全部 N 行上。
- 测试用调试开关 `debug.nan_fill`：算子把每个输出和保存缓冲先填 NaN，再检查每个元素（§8.3）。这也能查出没写的补位列和越界的边块。

---

## 5. 反向

### 5.1 输入梯度（每层 3 个核 + 权重梯度和一维梯度）

| 核 | 网格 | 做什么 | 写到设备 |
|---|---|---|---|
| G1 `bwd_ffn` | ⌈N/M⌉ | dy 块（按 kc 流入）× W2 → dhid 的 8×8 块经暂存区 → 门的反向（u 从设备读）→ du（写回，也放进 threadgroup 当 A）→ du × W1，按 Nt 列块 → dx̃2 → LN2 反向（行内的 Σ 用 `simd_sum`）→ dx_mid = dy + LN2 反向，整行在 threadgroup 里 → dx_mid × Wproj → do | du [N, F1]、dx_mid [N, d]、do [N, E]；mm 模式下 recompute 时还有 x̃2、hid；一维部分和：Σdy（db2）、Σdu（db1）、Σdx̃2·x̂2、Σdx̃2（dγ2、dβ2）、Σdx_mid（dbproj） |
| G2 `bwd_attn` | ⌈B/S⌉ × ⌈H/Hg⌉ | 阶段 0：D_i = Σ_e dO·O（每条线程一个 (查询, 头)，寄存器里）。阶段 A：放进上下文 K、V；每个 (查询 i, 头) 扫它能看到的 key，重算 P_ij = exp(s_ij − lse_i)，dS = P(dO_i·v_j − D_i)，dQ_i += scale·dS·k_j；候选查询同时算它自己那个 key 的 dK、dV（只有它自己看得到）。屏障。阶段 B：放进全部查询的 q、dO、lse、D；每个 (上下文 key j, 头) 扫看得到它的查询（全部上下文查询加这个样本的全部候选），dV_j += P·dO_i，dK_j += scale·dS·q_i | dqkv [N, 3E] |
| G3 `bwd_qkv` | ⌈N/M⌉ | dqkv 块（沿 3E 按 kc 流入）× Wqkv，按 Nt 列块 → dx̃1（M×d 整行）→ LN1 反向 → dx = dx_mid + LN1 反向 | dx [N, d]；mm 模式下 recompute 时还有 x̃1；一维部分和：Σdqkv（dbqkv）、Σdx̃1·x̂1、Σdx̃1（dγ1、dβ1） |

几点说明：
- 阶段 A、B 都按固定顺序循环，不用原子操作，所以结果确定。
- kv_only 层见 §4.6。
- **派发数：** 每层 G1、G2、G3 加权重梯度。用分组 wgrad 核（§5.2）时每层 4–5 次，P 的 3 层 12–15 次；用 torch.mm 时每层 3 + 4 + 2（colsum 两级）= 9 次，3 层 27 次。现在 eager 每个 block 反向 61 次（剖析）。

### 5.2 权重梯度：确定的分组核，没有浮点原子操作

```
dW2    = dyᵀ    @ hid   [d, h]       dW1  = duᵀ   @ x̃2  [F1, d]
dWproj = dx_midᵀ @ o    [d, E]       dWqkv = dqkvᵀ @ x̃1 [3E, d]
```

审查 B 实测（P，N = 23552，另一个训练共用 GPU）：这 4 个 torch.mm 是 dW2 0.29–0.32 ms、dW1 0.31–0.35、dWproj 0.26–0.29、dWqkv 0.25–0.34，每层 1.12–1.30 ms（中位约 1.19 TFLOP/s），每步 3.3–3.9 ms，接近整个 block 预算的一半（§9.2）。一个朴素的两段 simdgroup 核（操作数直接从设备读）也是 0.215–0.36 ms，和 torch.mm 一样。所以：

**第 2 步的交付物：分组 wgrad 核（`wgrad.mode = kernel`）。**
- 每层一次派发，包括 4 个权重梯度和全部一维梯度（偏置用一个全 1 列；γ、β 用 LN 反向写的部分和），一张 threadgroup → 子问题的表，让 dWproj 64×64 这种小输出也能把 20 个核填满。
- 每个 threadgroup 管一个输出块 To×Ti（`wgrad.tile`），沿行（归约维）走 `wgrad.rows` 行，用 8×8 MMA，A 操作数转置着放进 threadgroup；每个 simdgroup 16–24 个累加块（`wgrad.acc`，受 acc_max 限制）。
- `wgrad.ln_on_load`：载入 x̃1、x̃2 时从 x、x_mid 和 μ、r 现算；hid 从 u 现算（§4.4）。
- 部分块 [⌈N/rows⌉, out, in] 再按段号用固定形状的两两相加归约（可以和 colsum 合进同一次派发）。部分和缓冲：P 的 dWqkv 是 23552/512 = 46 段 × 192·64 = 565k float = 2.3 MB。
- 目标 ≥ 3 TFLOP/s（每层 ≤ 0.5 ms）。torch.mm 只当参照臂和退回臂。

**torch.mm 臂（参照，第 2 步先做）：**
- 输入都是保存的张量（或 recompute 写出的），或者刚算出的梯度，行范围见 §4.6。
- torch.mm 的逐位可复现：审查 B 初步实测，P 的 4 个形状 4 次运行（中间夹别的 GPU 工作）逐位相同。这只覆盖一个 torch / macOS 版本和这几个形状，所以 “mm 模式确定” 只对 T16d 实测过的形状成立。

### 5.3 一维梯度：两级、固定形状的两两相加

- G1、G3、ln_bwd_rows 每组写一行部分和（[⌈N/M⌉, 列数]）。组内 M 行按固定形状的二叉树两两相加（形状只由 M 定）。
- `colsum`：第一级 列数 × ⌈部分和行数/chunk⌉ 条线程，每条线程把 chunk 个部分和按固定形状两两相加；第二级把各 chunk 的结果再两两相加：再派发一次，或者最后一个完成的 threadgroup 收尾（用整数原子计数判断谁是最后一个；整数原子是确定的，只禁浮点原子），或者并进 wgrad 核（`colsum.mode`）。
- 这样误差约是 log₂ 级（和基线的成对 / 分级求和同级），而且逐位确定，不依赖 MPS 的归约。
- 审查 B 实测：一条线程管一列、按顺序加（v0 的设计）在 1472 个部分和 × 746 列上是 0.265–0.278 ms，3 层约 0.8 ms。两级版本的预算是每层 ≤ 30 µs，第 3 步核对。

### 5.4 保存的张量（准确的清单；`block_fwd_train` 的 saved 输出就按这个顺序）

`mu1, rs1, xt1?, qkv, lse|P, o, xmid, mu2, rs2, xt2?, u, hid?`

带 ? 的看 save.* 设置，不存时是 0 元素张量（每次新建）。kv_only 层的行数见 §4.6。另外 autograd 留着输入 x 和 13 个权重。反向用到它们的地方：
- LN 反向：x̂ = (x − μ)·r，r = rs。
- 门的反向：u。
- dW2：hid（或从 u 现算）。
- dW1：x̃2（或从 x_mid 现算）。
- dWproj、D：o。
- 注意力反向：qkv、lse。
- LN2 反向：xmid。
- dWqkv：x̃1（或从 x 现算）。

---

## 6. 融合核里的门

### 6.1 qswiglu / rswiglu：和库的 float32 门逐位相同

- 生成器从已载入的 qsilu.py / rsilu.py 模块的 `_METAL_SRC` 里，把常数和 `static inline` 辅助函数（`qs_t`、`qs_val`、`qs_der` / `rs_*`）原样摘出来。qsilu 是从 `constant float QA` 到 `#define QS_KERNELS` 之前，rsilu 是从 `constant float N1` 到 `#define RS_KERNELS` 之前；找不到就报错。这样只有一份来源。
- 摘出来的这段的 sha256 记进 info，T15a 核对它和从 qsilu.py / rsilu.py 现摘的一致。一个生成的源码里只有一种门，所以 qsilu 和 rsilu 都定义的 `TMAX` 不会冲突；生成器自己的符号都带 `NNX_` 前缀。
- **contract 一律关：** 整个生成源码开头就是 `#pragma METAL fp contract(off)`（qsilu 自己的源码也是这样开头的，摘出来的部分不含这一行，所以生成器自己写）。simdgroup MMA 不受它影响，只少了几个 LN / softmax 里的 FMA。不靠“内联以后 pragma 还管不管用”。`fp_contract = fast` 是一个调优值，只有 T15c、T16c 在它下面仍然逐位相同时才允许用。
- 门的前向：hid = qs_val(a) * c，和 qsilu 的 `qswiglu_fwd` 同序。所以对同一个 float32 的 u，hid 和 `qsilu_ref_f32(a) ⊗f c`（= `qswiglu_f32_exact`）逐位相同，次正规数除外（GPU 冲成 0）。
- 门的反向：da = (g·c)·ds，dc = g·s。和 qsilu 的 Metal `qswiglu_bwd`、`qsilu_ref_deriv_f32` 的顺序一样。
- 这一条由 T15c / T16c 核对：u、hid 本来就是保存的输出（hid 在 save.hid = recompute 时用调试输出），可以直接比；dhid 用调试输出（`debug.dhid` 时 G1 多写一个 dhid）。

### 6.2 relu

- 前向：hid = a < 0 ? 0 : a（NaN 透传，−0 得 −0，同 DESIGN.md §5.2）。
- 反向：a > 0 时 g，否则 0（同 PyTorch 的 threshold_backward）。

### 6.3 swiglu、注意力里的 exp、数学模式

- silu(a) = a / (1 + precise::exp(−a))；反向 silu′ = σ(a)·(1 + a·(1 − σ(a)))。只按容差比，不追求和 PyTorch 逐位相同。
- 注意力的 exp、log 用 `precise::`，不用 `fast::`。LN 用 `precise::rsqrt`。
- torch 的 `compile_shader` 用的数学模式没有文档。第 1 步的探针核测：
  - `exp`、`precise::exp`、`precise::log`、`precise::rsqrt`、除法、`sqrt` 在 2²⁰ 个输入上和 float64 比，看最大 ulp（除法、sqrt 是否正确舍入）；
  - NaN、Inf 的行为：带 NaN 的 max、min，NaN 的比较，−inf − (−inf)，inf·0；
  - 缺省的 contraction（不写 pragma 时 a·b + c 是否变成 FMA）。
- 源码里一律写明 `precise::`，不依赖缺省。§7 的 NaN 透传、NaN 隔离的承诺以这个探针的结论为准；如果数学模式不保证 IEEE 的 NaN 语义，就改成在核里显式判断。

---

## 7. 数值约定

- **只用 float32。** 和 PyTorch 路径不逐位相同（求和顺序、融合、FMA 都不同），也不承诺不同 Tuning 之间逐位相同。不过矩阵乘按 k 递增的顺序累加，很多参数可能不改变结果，测试只报不判。
- **参照：** R 是 CPU 上 float64 的 **函数式 block 参照**（`metal/reference.py`）：照 §4–5 的数学写，返回全部中间量（μ、r、x̃、qkv、lse、o、x_mid、u、hid）和全部梯度。它本身用 `model.double()` 的 PyTorch 路径核对过（输出和 autograd 梯度一致到 float64 舍入）。输入是同一批 float32 值转成 double。
- **基线：** 同样输入下三个 float32 结果对 R 的误差，取最大：
  1. PyTorch MPS float32（模型的 torch 路径）；
  2. PyTorch CPU float32；
  3. 函数式参照的 float32 版本（CPU），按 Metal 的分块求和（行块、两级 colsum）。
  - lse、μ、r 这些 PyTorch 不单独给的量，基线只有 3（和它在 MPS 上的运行）。
- **误差：** e₂(T) = ‖T − R‖₂ / ‖R‖₂；e∞(T) = max|T − R| / rms(R)（rms 是 0 时用 1）。
- **通过：**
  - 元素数 ≥ 256 的张量：e₂ ≤ 4·e₂ᵇ + 2⁻²² **且** e∞ ≤ 4·e∞ᵇ + 2⁻²⁰。
  - 元素数 < 256 的张量（比如 d 16 时的偏置梯度）：只判 e∞ ≤ 4·e∞ᵇ + 2⁻²⁰（两个随机误差的 e₂ 之比在小张量上波动太大）。
  - 大偏移输入组（§8.2，|μ| ≫ σ）只用基线 2、3，不用 MPS（MPS 自己的 LN 在这里可能也不准，会把门槛放松）。
  - 这些常数在第 1 步写死以后，不按测出来的结果去调。哪个用例过不了就当 bug 查。
- **规则能抓到 bug：** 变异测试（T15e、T16f，§8.3）注入一串有名字的错误，每一个都必须让这条规则判失败。哪个变异没被抓到，就先修测试（加输入组），不放松也不收紧常数。
- **门：** §6.1 的逐位约定是另外一条，不是容差。
- **特殊值：**
  - 一个样本里有 NaN / Inf，只影响这个样本的输出和梯度（权重梯度会是 NaN，fit 的 found_inf 照旧跳过这一步）。以 §6.3 探针的结论为准。
  - 常数行：LN 方差为 0，r = 1/√eps，结果有限。
  - 大偏移行（x = c + N(0, 1)，c 到 1e4）和单个很大的离群列：两遍法的方差不丢位数，结果在容差内。
  - 注意力分数大到 ±1e4：softmax 饱和，结果有限，和参照一致。
  - 门的输入超过 1e6 的保护、±0、次正规数（Metal 冲成 0；参照里次正规数的贡献按绝对误差的下限吸收）。
- **RMSNorm 的行和的顺序（step 2b；S2B-74、S2B-93 和下面的 B4 是开发记录里的编号，记录不在本仓库）：** step 2b 在 contract-off 的捕获上实测，Metal 的 RMS 核在 float32 里按
  蝶形顺序 xor_asc 求行和（每一行都对得上）；`metal/reference.py` 的 Metal 顺序形式 "simd"（`rms_defaults.REF_RMS_FORM`，蝶形顺序取
  `defaults.REF_LN_BUTTERFLY`，即 xor_desc）模拟的是另一种顺序，两者在一些行上差一到两个最后一位（S2B-74）。S2B-93：符合性的分类
  从不把行和差一个最后一位算成 Metal 的偏差。这里只记下顺序不同这件事，不加新的判据。`metal/reference.py` 保持冻结（step 4 的
  B4），不改。DESIGN.md §5.2 (3b) 的规范顺序（double，按下标）是 C 和 JS 的，和 Metal 的 float32 顺序无关。
- **确定性：** 同一个 Tuning、同样的输入，两次运行逐位相同。中间夹别的 GPU 工作、换 B 的分组顺序也一样。这包括一维梯度（§5.3 的固定形状的树）和权重梯度（分组核；torch.mm 臂只对实测过的形状）。不用浮点原子操作。

---

## 8. 测试（第 1–2 步；第 3 步加速度，第 4 步加训练 A/B）

文件放在 `train/tests/`：

| 文件 | 内容 |
|---|---|
| `t15_metal_lint.py` | §3 的规则，只用 CPU |
| `t15_metal_fwd.py` | 前向 + 前向变异测试 |
| `t16_metal_bwd.py` | 反向 + opcheck + compile + 确定性 + 反向变异测试 |
| `t17_metal_model.py` | 模型级 + fit 短训 + 冻结的参数（T17d） |
| （速度） | 计划里的 `t18_metal_bench.py` 没有做：第 3 步的速度用一个测速 harness 测（§9.2；开发记录，不在本仓库）；`tests/t18_*` 是 nnx-tfm 1.5.0 的 RMSNorm 测试（DESIGN.md §8 T18） |

- 实际（nnx-tfm 1.5.0）：`run_all.sh` 里只有只用 CPU 的 `t15_metal_lint.py`、`t15_reference.py`、`ts3_block_lint.py`（在 T9 前面），以及默认后端的 T19（`t19_site_lint.py`、`t19_default.py`，DESIGN.md §8 T19）。在 MPS 上跑的（T15–T17 的 MPS 部分、T19M `t19_default_mps.py`、第 2b 和第 3 步的 `t2b_rms_*`、`ts3_*` 等）不在 `run_all.sh` 里，在安静的 GPU 上单独跑。nnx-tfm 1.5.1 起 `run_all.sh` 里还有 T20（`t20_unpickle.py`）的 mps 部分：在 MPS 上读回默认的模型、走 Metal，只核对门的库和输出逐位，不是 Metal block 本身的测试（设了 SKIP_MPS 或没有 MPS 设备时这一部分记为跳过）。
- 只单独跑、没有一个 runner 调的开发用测试：`t15_metal_fwd.py`、`t15_rule.py`、`t15_tuner.py`、`t16_*`、`t17_*`、`t2b_*`、`ts3_*`（`ts3_block_lint.py` 除外，它在 `run_all.sh` 里）。其中用到 Wizard 项目里的开发记录的部分（例如 `t15_rule.py` 的 recheck、`ts3_cpu.py` 的一部分）从环境变量 `WIZARD_ROOT` 找它们；没设时这些部分报错并说缺什么，不去猜路径。T19M 的 `t19_default_mps.py` 也只单独跑（见上一条）。
- 结果写 `common/tests/out/t15*.json` … `t17*.json`。`run_all.sh` 跑的 `t15_metal_lint.json`、`t15_reference.json` 在仓库里；只单独跑的那些（`t15_metal_fwd*`、`t15_rule*`、`t15_tuner*`、`t16_*`、`t17_*`）由 `.gitignore` 忽略，不进仓库。
- GPU 规矩（和另一个训练共用时）：一次一个进程，batch ≤ 2048，进程内存 ≤ 4 GB，每个测试 ≤ 3 分钟的 GPU。

### 8.1 T15a lint（规则可检查，只用 CPU）

- **Python：** `metal/*.py` 里，除 `hw.py`、`defaults.py`、`limits.py` 以外，用 AST 扫 `ast.Constant` 的整数和浮点值（这个环境是 Python 3.14，没有 `ast.Num`），只许 0、1、2。
- **模板：** 用一个简单的 C 词法器扫 `metal/templates/*.metal.in`：跳过标识符（所以 `simdgroup_float8x8` 不算）和注释；整数字面量只许 0、1、2，浮点字面量只许 0.0f、1.0f。缓冲绑定号在模板里是占位，由生成器填。
- **门代码：** 生成源码里摘来的门那一段，sha256 必须和从 qsilu.py / rsilu.py 现摘的一致（这一段免查字面量）。
- **生成的源码：** 在 200 个随机 (BlockShape, Tuning)（其中一半维度不是 8 的倍数）上生成：
  - 常数块的每个符号都能对应到 BlockShape、RunShape、Tuning 或 hw 的一个字段，值一致；
  - 每个 Tuning 字段至少被一个模板用到；
  - 去掉常数块和门那一段以后，不许再有 ≥ 3 的整数字面量（生成器填的绑定号除外）；
  - 每个核的缓冲绑定数 ≤ 31。

### 8.2 配置网格

每个配置 × 至少 4 组 Tuning：缺省、最小（M 8、Nt 8、kc 8、sg 1、不放权重进 threadgroup、不合并、lanes 取最大可行的）、另一组（M 64 或 S 4、lanes 2、bwd_attn.stage = all）、强制 `path = tiled`。最小的那组在大 d 上超了 acc_max 时，validate 把那个核送去 tiled，测试核对 info 里的 path 确实如此。

| 组 | d | H × dh（E） | h、FFN | 偏置 | C / K | B |
|---|---|---|---|---|---|---|
| P | 64 | 8×8（64） | 85 qswiglu | 有 | 22 / 1 | 1、3、1024 |
| B（kv_only） | 64 | 8×8 | 85 qswiglu | 有 | 14 / 1 | 1、17、1024 |
| 奇数 1 | 44 | 5×12（60 ≠ d） | 85 relu | 都没有 | 9 / 3 | 7 |
| 奇数 2 | 16 | 1×4（4） | 7 swiglu | 只有 ffn | 1 / 0、1 / 1、2 / 3 | 1、5 |
| 奇数 3 | 72 | 6×16（96 ≠ d） | 96 qswiglu，eps 1e-3 | 只有 attn | 31 / 2 | 33 |
| 小 d | 5 | 1×5（5，E < 8） | 3 swiglu | 有 | 4 / 2 | 3 |
| 小 d 2 | 20 | 3×5（15），lanes 2、4 | 37 qswiglu | 有 | 6 / 1 | 11 |
| d 100 | 100 | 4×12（48），lanes 8 | 85 rswiglu | 有 | 17 / 3 | 9 |
| dh 3 | 24 | 4×3（12），lanes 2 | 30 relu | 有 | 5 / 2 | 6 |
| 全不整 | 260 | 4×13（52） | 333 qswiglu | 有 | 37 / 5（n 42，N 378） | 9 |
| 门 | 96 | 3×32（96） | 129 rswiglu | 有 | 13 / 8 | 64 |
| X | 128 | 8×16 | 256 qswiglu | 有 | 48 / 8 | 16、512 |
| 大（tiled） | 256 | 8×32 | 1024 qswiglu | 有 | 128 / 8 | 4、16 |
| 大头 | 64 | 1×64、2×128、1×256、1×512、1×1024 | 85 relu | 有 | 20 / 2 | 8 |
| 极限 | 超过最大缓冲长度：只查给出的原因对（`M.check`），不跑 | | | | | |
| 无候选 | 64 | 8×8 | 85 qswiglu | 有 | 1、22、127 / 0 | 9 |
| n = 128 | 64 | 8×8 | 85 | 有 | 120 / 8 | 8 |

- “全不整”这一组 d、E、h、n、N 都不是 8 的倍数，“全不整”和“d 100”另外加强制 tiled。
- 输入：一半高斯，一半像 Wizard 的 0/1 嵌入再过一层随机投影。权重是 PyTorch 缺省初值的 1 倍和 3 倍。
- 特殊输入组（各配置抽 4 个）：
  - 常数行；
  - 输入 ×1e3 和 ×1e-3；
  - 大偏移：x = c + N(0, 1)，c ∈ {1e2, 1e3, 1e4}；一行里只有一个很大的离群列（核对 y、μ、r 和 LN 的梯度）；
  - q、k 放大使分数到 ±1e4；
  - 门的输入里有 ±0、±1e7、次正规数；
  - 一个样本里放一个 NaN（核对只有这个样本受影响）。

### 8.3 各项检查

- **T15b 前向：** y 和 saved（x̃、qkv、o、x_mid、u、hid、lse、μ、r）对 float64 函数式参照，按 §7。kv_only 按 §4.6 的行范围比。不同 Tuning 之间也在容差内；逐位相同的个数只报。另外：
  - `debug.nan_fill` 打开时（输出和保存缓冲先填 NaN）跑一遍，每个元素都必须写到（kv_only 的 Q 列、补位列、边块都算）；
  - 每个生成的核：管线的 `static_thread_group_memory_length` 等于 §3.3 的公式。
- **T15c 门逐位：** 每个 qswiglu / rswiglu 配置的 hid 对 `qswiglu_f32_exact(u)` / `rswiglu_f32_exact(u)`。不是次正规数的地方 100% 逐位相同。
- **T15d 前向编译：** `torch.compile(fullgraph=True)` 包住 `block_forward`，结果和 eager 调用逐位相同（算子不透明，输入一样）。
- **T15e 前向变异：** 生成器的调试开关 `debug.mutation=<名字>` 注入一个错误，每一个都必须让 T15b 判失败：去掉候选对自己的分数、候选能看见别的候选、方差除以 d − 1、漏了 eps、两遍法改成 E[x²] − μ²（只在大偏移组上必须失败）、a 和 c 换位、漏最后一个行组、补位列留非 0。
- **T16a 梯度：** dx 和 12 个参数梯度，对 float64 参照，按 §7。dy 是随机高斯，另外一个 dy 带很大的公共分量；从不用 `sum()` 当损失。`wgrad.mode` 的两种都测。
- **T16b opcheck：** 三个算子在 P、奇数 1、全不整、大四个配置上过 `torch.library.opcheck`（全部缺省测试项，包括 `test_aot_dispatch_dynamic`）。另外断言 saved 输出的 `requires_grad` 是 False，反向收到的 saved 梯度是 None。
- **T16c 门反向逐位：** G1 的 du 对 qsilu 的 Metal `qswiglu_bwd(u, dhid)`，用调试输出的 dhid。
- **T16d 确定性：** 每个配置跑两次，前向、全部梯度逐位相同。中间夹 50 ms 的别的 GPU 工作再跑一次，也逐位相同。torch.mm 的逐位可复现单独报（§5.2）。
- **T16e compile：** 一个 L = 2 的 TfmModel（metal）用 `torch.compile(fullgraph=True, dynamic=False)`，在 fit 的设置下（重编译上限 1、超了报错）训 3 步；第 2、3 步之间夹一次另一个 B 的 eager no_grad 调用（像验证的最后一批）。没有图断裂，重编译数 0。梯度在容差内等于 eager 的 Metal。再跑一个 `compile=True` 带验证的 fit 短训，重编译数 0。
- **T16f 反向变异：** 同 T15e 的办法，每一个都必须让 T16a 判失败：漏了 D_i、LN 反向漏 mean(g·x̂) 那一项、LN 反向漏 mean(g) 那一项、a 和 c 的梯度换位、漏最后一个 colsum 部分和、漏最后一个行组、B 阶段漏候选查询、候选自己那个 key 的 dK 漏掉。
- **T17a 模型级：** 同一组权重，`block_backend="metal"` 对 `"torch"`。Out.cand、Out.ctx 和全部参数的梯度对 float64 参照，都按 §7。配置用 P、B（kv_only 的路径）、无候选、不 pooled、奇数 1，L = 1、2、3；另外 `x_cand=None` 和 K = 0 的 x_cand（不需要池化时不跑任何 block）。
- **T17b 退回：** §2.5 的每条原因都造一个用例。`"auto"` 退回而且原因对，`"metal"` 抛 E_UNSUPPORTED。
- **T17c fit 短训：** fit.Trainer 在一个小的合成任务上（P 的结构，B 256），metal 和 torch 各 300 步，同初值、同数据，`ema_decay` 打开，导出打开（deepcopy 的两处都走一遍）。
  - 第 1 步的梯度在容差内（等价性靠 T16a，这里只是冒烟）；确切梯度是 0 的张量（float64 梯度的范数 < 全部梯度范数的 1e-6：候选 softmax 平移不变，`lnf.bias`、`head_cand.bias`、`head_cand_pool`）的参照只是舍入噪声，改查 Metal 的绝对误差 < 全部梯度范数的 1e-6（2026-12-03 的审查：fit 1.3.0 的 `cand_softmax_ce` 用 `-log_softmax` 以后，这几个张量上 torch MPS 基线的噪声是 CPU 基线的 44–98 倍，§7 的放宽检查不放行；同 T9 的编译梯度检查，DESIGN-fit.md §10 B2）；
  - 两条损失曲线都下降；
  - 最后的验证损失相对差 ≤ max(2%, 3 × 校准差)，校准差是同种子 torch eager 对 torch 编译这一对臂的差（同一个测试里先跑）；
  - 设置记录里有 `block_backend_used`、`tuning_sha256`（fit 1.2.0）：Metal 臂和 PyTorch 臂正好差这两项，PyTorch 臂记 ("torch", None)。第 4 步在 MPS 上跑过，通过。
- **T17d 冻结的参数**（`--part frozen`，2026-12-03 的审查加的）：一部分参数 `requires_grad_(False)`，同 T17a 的四个模型（float64 参照、CPU 和 MPS 的 float32 PyTorch 基线、Metal），冻结的参数一样。Out.cand、Out.ctx 和有的梯度（参数的；输入要梯度时输入的）按 §7 判；要梯度的都有梯度，冻结的都没有；`block_backend_info()` 的 used 是 metal，train 是该选的算子（§2.4）。
  - 选 `_train` 的：block 全冻结、投影、类型嵌入、lnf 和头训（P 上 `"metal"` 和默认的后端、train() 和 eval()；B（kv_only）、无候选、RMSNorm 各一个）；只训投影；只训类型嵌入；冻结一个 block（两个各一次；冻结 block 0 加投影和类型嵌入一次）；全冻结、输入要梯度。
  - 选 `_infer` 的：只训 lnf 和头；全冻结；block 全冻结、在 no_grad 下。
  - fit：默认后端、block 全冻结，fit.Trainer 在 T17c 的任务上（前 64 行，B 16，4 步，最后验证一次），eager 和编译（带 metal_shape）各一次：跑完，`block_backend_used` 是 metal，block 的参数逐位不变，别的各组都动了，编译的 1 张图、不断图。
  - 1.6.0 的 `model.py` 上，投影或类型嵌入要训、block 全冻结的 8 个模型级用例和两个 fit 都失败（backward 报 “no autograd formula”，编译的是 BackendCompilerFailed），别的 7 个过。

---

## 9. 速度

### 9.1 测法（第 3 步；最后的数要在安静的 GPU 上测）

- 照剖析的测法：整步直接调 `fit.Trainer._train_step`（S1 + S3，不带 EMA）。每臂每轮 50 步，前后用 `torch.mps.synchronize()` 围住，各臂轮流、每轮换顺序，≥ 10 轮。取安静轮的中位数，同时报全部轮的中位数和范围。
- **臂：** torch eager、torch 编译、metal eager、metal + 编译（编译周围的部分），还有第 1 步做的**桩 block 臂**（§9.3）。
- **配置：** P 1024、P 2048、B 1024、X 512；另外报大配置（d 256、8×32、h 683、L 4、C 64、K 8、B 256）。
- **还要报：**
  - 每个核的前向、反向时间，TFLOP/s 和 GB/s（对 §4.5 的屋顶线）；
  - 每步的派发数（torch.profiler 加上我们自己的计数）；
  - 每个 block 前向 + 反向的时间，和剖析的 13.1 ms 比；
  - 优化器那一段单独的时间（block 变快以后它可能不再藏在反向后面）；
  - 调优前后的差别；
  - wgrad 用 mm 和分组核各多少时间。
- **安静 GPU：** 另一个训练在跑时只做开发用的短测（不作数）。最后的数要等那个训练停下的空档，或者等它结束。

### 9.2 闸门和预算（整步，P 1024，对最快的 PyTorch 路径，也就是编译版）

| 提速 | 处理 |
|---|---|
| ≥ 1.5 倍 | MPS 上 `block_backend` 的默认改成 `"auto"` |
| 1.2–1.5 倍 | 作为选项，默认还是 `"torch"` |
| < 1.2 倍 | 写进文档，不用 |

- 更大的配置要对它们各自最快的 PyTorch 路径比。X 的最快路径是 eager（剖析：编译版慢约 15%）。
- **block 的预算有两个**（整步 1.5 倍 = 17.53 / 1.5 = 11.69 ms）：
  - 乐观：剩余部分 4.4 ms（剖析的分解，优化器按它藏在反向后面的 0.3 ms 边际算）→ 3 个 block ≤ **7.3 ms**；
  - 保守：优化器不再藏起来，按它单独测的 1.7 ms 算，剩余 4.4 − 0.3 + 1.7 = 5.8 ms → block ≤ **5.9 ms**。
- **预算按部分分（P 每层，估计）：** 注意力类的工作（F2、G2）约 0.35–0.55 ms，流量下限见 §4.5（每层 1.65–2.16 ms，其中矩阵乘的核占大头）。扣掉注意力以后，融合的矩阵乘核要到约 2.4 TFLOP/s（7.3 ms 预算）到约 3.2 TFLOP/s（5.9 ms 预算）（审查 B 的估计）。
- **对照（审查 B 实测，另一个训练共用 GPU）：** 一个普通的 simdgroup K = 64 qkv 核 1.7–2.5 TFLOP/s，torch `F.linear` 同样形状 1.7–2.0，simdgroup MMA 的峰值 7.4–7.9。所以融合的核每个 FLOP 要比普通核和 MPS 快约 1.3–1.6 倍，同时还做 LN、门和残差。
- **现实的估计（审查 B，按每个核 max(FLOP/速率, 字节/带宽)）：**
  - 每层 F1 0.18–0.25、F2 0.15–0.20、F3 0.32–0.45、G1 0.32–0.45、G2 0.30–0.35、G3 0.18–0.25、分组 wgrad 0.45–0.55、两级 colsum 0.03 ms，合计 1.9–2.5 ms/层；
  - 3 个 block 5.8–7.6 ms（block 约 1.7–2.3 倍）；整步 10.2–13.4 ms，**约 1.3–1.7 倍，中心约 1.45–1.5 倍**，正在闸门上；
  - 最好的情况整步约 9–10.5 ms（1.65–1.9 倍），要矩阵乘核 ≥ 4 TFLOP/s，并且碰到流量下限；
  - 如果权重梯度还用 torch.mm、colsum 还是一条线程一列：block 8.5–10.5 ms，只有 1.25–1.55 倍。
  - v0 写的“整步 1.7–2.1 倍”太乐观（只算了 FLOP，用了 7.3 ms 的预算），撤回。
- **第 3 步按测量决定做哪些（先测，再按占比决定）：**
  1. 自动调优。
  2. 一层一个核：每个样本一个 threadgroup 算完整层。P 在 32 KB 里放得下（x 5.9 KB + qkv 17.7 KB，o 和 u 依次复用 qkv 那块），只在小配置仍然受开销限制时才做。它的绑定数超过 31（前向约 x、13 个权重、12 个保存张量、y），所以前提是把权重和保存张量各合成一个缓冲：保存张量本来就由我们分配，合并没有代价；权重每步 `torch.cat` 成一块（每层一次小派发）或者改用压平的参数缓冲（要核对 AdamW 和 state_dict）。
  3. 再往后才考虑把相邻层的 F3/F4 和下一层的 F1 合并。
- **结果：闸门过了。** 第 3 步在冻结的树（1.4.0-metal，即 1.5.0 之前 Metal block 工作的最后状态；参考文件在 `common/tests/ref/1.4.0-metal`）上：配置 P、batch 1024、K 1，两臂都编译，编译的 PyTorch 一步的时间 ÷ Metal 一步的时间，安静窗口里各三次有效运行，取最差的：G1（LayerNorm）2.0794（三次 2.0794–2.0963），G1r（RMSNorm，对 PyTorch 自己的 RMS 模块；作者定的：RMS 模型的默认只看它自己的结果）1.7272（1.7272–1.7327）。第 4 步在最终的树上用新的 harness 副本各测一次：A/A（两臂一样）0.9978（两个中位数都在 0.99–1.01 里），G1 2.0997，G1r 1.7405（G1r 的第一次运行开始时 GPU 占用 23%，作废，31 分钟后重跑有效）。环境：Apple M5 Pro（GPU 20 核）、macOS 26.6.2、torch 2.13.0、接电源、power mode 2。
- **批量扫描**（信息，不是判据；第 3 步，冻结的树，每个点一次运行）：配置 P 在 batch 64、128、256、512、1024、2048 上 Metal 都比编译的 PyTorch 快，LayerNorm 1.72–2.78 倍，RMSNorm 1.52–2.53 倍（最小的是 RMSNorm 的 512，重跑一次也是 1.52）。两条路在小 batch 都有下限：编译的 PyTorch 约 4.5 ms，Metal 约 2.2 ms。所以 `"auto"` 没有按 batch 退回的规则。
- **默认值实测覆盖到哪里：** 实测的只有配置 P 的训练步：batch 1024 由闸门和训练 A/B（§9.4），batch 64–2048 由扫描。没测过：别的配置（B、X、大配置、d 4096 的形状）、推理、别的机器和电源模式、动态形状的 compile。和 PyTorch 的结果差舍入；进程里第一次遇到新的候选宽度（n_max = pad8(C + K)）时要编一个 Metal 库；二阶导不在 Metal 的范围内（§1）。

### 9.3 第 1 步的检查点（继续 / 停下）

- **桩 block 臂：** 在真的 fit 步里放三个自定义算子，分配、派发数都和真的一样，但 GPU 上只做极少的活。它测出真正的下限（剩余部分 + 主机开销）。审查 B 用 3 层的桩测过主机开销：每步 0.58–0.71 ms（eager 和编译都测了）。
- **Metal 4 张量运算的探针（约 1 小时）：** 审查 B 实测 compile_shader 下 `__METAL_VERSION__` = 400，`#include <metal_tensor>` 和 `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` 都能编译。第 1 步比较 mpp 的 `matmul2d`（float 操作数）和 simdgroup 核在 P 的 K = 64 形状上的 TFLOP/s。fp32 不更快就记下来，不用。
- **检查点：** 前向核（F1、F3）做好以后，在 P 上测有效 TFLOP/s。到不了约 3 TFLOP/s 的话（和另一个训练共用 GPU 时测，有噪声），先停下，看桩臂、F1/F3 的数、张量运算探针的结论和修正后的整步估计，再决定做不做第 2–3 步。

### 9.4 第 4 步：训练 A/B

- 计划（第 0 步写的）：4–5 小时，同数据、同种子，torch 编译对 metal（+ 编译）；另跑一个 torch 的换种子臂，用来估噪声；验证 NLL 的差要在噪声以内。
- **做了的（第 4 步，2026-11-24 的一夜，nnx-tfm 1.5.0 的树）：** 合成的教师网络任务。教师是一个固定的 TfmModel（d 128、4 层、8 头 × 16、qswiglu 256，block 的矩阵乘以增益 2.0），软目标 softmax(z / τ)，τ 让验证行的平均熵是 2.0 nats；训练行 3,840,000（40 轮 = 150,000 步，batch 1024），验证行 131,072；软交叉熵；lr 1e-3，warmup 2,000，cosine 降到 0.1，weight decay 0.05，没有 EMA、没有裁剪；每 2,000 步验证一次（75 个点）。学生是配置 P 和它的 RMSNorm 版本，K 1，`metal_shape` (22, 1)，compile 开；每种归一化 PyTorch（明写 `"torch"`）和 Metal（默认）各 3 个种子，共 12 臂；同种子的两臂从同一个状态字典出发，数据只建一次。
- 判据（跑之前定好）：L = 一臂最后 5 个验证点的验证损失的平均；T、M 是三个 PyTorch 臂、三个 Metal 臂的 L；R = max(range(T), range(M), 0.002 × mean(T))；D1（LayerNorm）、D2（RMSNorm）：|mean(M) − mean(T)| ≤ 1.5 R。D3：没有非有限的损失、没有跳过的步、没有从 Metal 退回，Metal 臂在第一步和最后一步都报告用了 Metal。另要求同种子的 PyTorch 臂和 Metal 臂的设置正好差 `block_backend_used`、`tuning_sha256`。
- **结果：通过。** D1：mean(T) 3.0021，mean(M) 3.0021，差 −6.4e-08，R 0.0106（= range(T)），界 1.5 R = 0.0159。D2：mean(T) = mean(M) = 2.9977，差 0，R 0.0060（= 0.002 × mean(T)），界 0.0090。D3：12 臂都过（150,000 步，没有跳过的步，一张图、没有断图，没有 nnx 的警告）。设置：同种子的两臂正好差那两项，同一后端的臂之间不差，Metal 臂共用一个 Tuning。所以默认表两项都留在 `"auto"`。信息：同种子的 Metal 臂和 PyTorch 臂在 75 个验证点上最多差 7.2e-07（3.0 附近 float32 的三个间隔），每对有 33–46 个点完全相同；种子之间的差大得多（LayerNorm 到 0.0146，RMSNorm 到 0.0111）。每步时间（中位数，ms）：LayerNorm 的 Metal 7.58–7.72、PyTorch 15.84–16.00，PyTorch ÷ Metal 2.08；RMSNorm 的 Metal 6.92–6.94、PyTorch 12.02–12.14，1.75。整夜 330.5 分钟。
- 这个 A/B 看不出一个张量的梯度差一个常数倍（AdamW 对它几乎不敏感）；那一类错由第 2–3 步的梯度检查（T16 等）管。

---

## 10. 文件、里程碑、风险、待定问题

### 10.1 文件

```
train/python/nnx_tfm/metal/
  __init__.py      available、BlockShape、RunShape、Tuning、check、tune、block_forward、dump_source
  hw.py            硬件常数（MMA 边长、SIMD 宽、threadgroup 内存、线程数、绑定数 31、最大缓冲长度）
  defaults.py      Tuning 的缺省值、调优网格、计时次数
  limits.py        硬上限（acc_max 20 等）
  config.py        数据类、校验、§3.3 的用量公式、绑定数、default_for
  plan.py          规划（eager，assume_constant_result）、模块级的库缓存和规划缓存
  gen.py           源码生成（pragma + 常数块 + 门的摘取 + 模板实例化 + 绑定号）
  reference.py     函数式参照（float64 / float32，返回全部中间量；§7）
  templates/       ln_mm, attn_fwd, ffn, ff2_res, mm_rows, row_stats, ln_bwd_rows, attn_stream_{fwd,bwd},
                   bwd_ffn, bwd_attn, bwd_qkv, colsum, wgrad, stub（桩，§9.3）（.metal.in）
  ops.py           custom_op 注册、fake、autograd
  tune.py          自动调优和缓存
train/python/nnx_tfm/model.py   加 block_backend、metal_tuning、metal_prepare、block_backend_info、_forward_metal（第 1 步改）
train/tests/t15_* … t18_*、common/tests/run_all.sh；DESIGN-metal.md（本文）；DESIGN.md §6.1 和 README 加一节（第 4 步；做了：DESIGN.md §6.1，README 的“训练和导出”）
实验输出、剖析、速度：开发记录，不在本仓库
```

### 10.2 里程碑

| 步 | 内容 | 交付 |
|---|---|---|
| 1 | hw、defaults、limits、config、plan、gen、reference；F1–F4、F2 的流式版、mm_rows、row_stats；`block_fwd_infer` / `_train`（只前向）；model.py 的开关；数学模式探针；张量运算探针；桩 block 臂 | T15a–e 全过；探针结论；编译时间；**§9.3 的检查点报告** |
| 2 | G1–G3、两级 colsum、ln_bwd_rows、attn_stream_bwd、**分组 wgrad 核**（和 torch.mm 参照臂）、autograd、opcheck | T16a–f、T17a–c 全过；torch.mm 确定性的结论；wgrad 两种的时间 |
| 3 | 速度（安静 GPU）、调优器、按占比做一层一个核 | 速度报告 + 闸门判定 |
| 4 | A/B、fit 的设置记录、文档、run_all，提交 | A/B 报告、README，nnx_tfm 1.5.0（做了：RMSNorm 进三边的读法、MPS 上的默认、fit 1.2.0、A/B（§9.4）、最终的树上的复测（§9.2）、文档） |

### 10.3 风险

1. **离闸门很近。** 审查 B 的估计中心约 1.45–1.5 倍（§9.2）。对策：第 1 步的检查点（§9.3），桩臂先测出下限；分组 wgrad 核是第 2 步的交付物；结果照实写。
2. **8×8 MMA 在 K = 64 这种窄矩阵上到不了 3 TFLOP/s。** 普通核实测只有 1.7–2.5。对策：调优、放权重进 threadgroup、加大 M、mpp 张量运算探针；最后的选项是一层一个核。
3. **内存流量的下限**（§4.5）：只算流量 3 层就是 3.9–6.5 ms。对策：`ln_on_load` 不写 x̃，看系统级缓存，报每个核的 GB/s。
4. **寄存器溢出看不到。** 管线的 `max_threads_per_threadgroup`、`thread_execution_width`、`static_thread_group_memory_length` 在 Python 里都能拿到（审查 B 实测，v0 的“拿不到”已解决），但它们不显示溢出（32 个累加块时管线照样报 1024 线程，速度掉 10 倍）。对策：acc_max 缺省 16、硬上限 20；注意力按活 float 预算定 lanes；调优器的溢出规则。
5. **compile_shader 的数学模式没有文档。** 对策：整个源码 contract(off)，一律写 `precise::`，第 1 步的探针（§6.3）。
6. **custom_op 和 compile 的细节**（Optional 张量的参数、元组输出、AOT 的 fake、规划放在跟踪外）。审查 A 的探针已经验证了 §2.3、§2.4 的做法；T16b、T16e 在第 2 步一开始就跑。
7. **GPU 和另一个训练共用：** 测量有噪声，调优占 GPU。最后的数等安静窗口。
8. **结构冻结：** 加 causal、多 token 候选都要改模板（RMSNorm 在第 2b 步加了，就是这样做的）。生成器把各部分拆成模块，降低这个成本，但新功能还是要新的核和测试。
9. **`torch.mps.compile_shader` 是比较新的 API**（torch 2.13 上测过），以后可能会变。

### 10.4 待定问题（附建议）

1. **闸门过了以后，默认值是不是改成 `"auto"`？**（建议：是，只在 MPS 上。）**决定**（2026-11-22，第 4 步开始时）：MPS 上所有配置默认 Metal；第 3 步定的：RMSNorm 单独测、单独决定。做了：默认表两项都是 `"auto"`，只在 MPS 上（§2.1）；依据和实测覆盖的范围见 §9.2、§9.4。
2. **`"metal"` 做不到时抛错，`"auto"` 才退回。** 计划写的是“自动退回”，这里把它放在 `"auto"` 上。（建议：照这样。）
3. **block 以外的开销**决定了上限（剖析）：嵌入 3.2–4.2 ms，优化器那一段 211 次派发是 MPS 上 foreach 的回退。要不要在这个项目之后单独做嵌入的融合核，和一个把全部参数压平成一块的 AdamW？（建议：第 3 步的数出来以后再定。）
4. **调优缓存放在调用方给的目录**（fit 放 run_dir），库本身不写缓存。可以吗？**决定**（2026-11-24）：照这里的建议。做了：fit 放 `run_dir/metal-tune.json`（§2.6），库本身不写缓存。
5. **以后的项目需不需要 causal、多 token 候选、bf16？** 要的话越早知道越好，因为会影响模板的拆法。
6. **第 1 步检查点的门槛：** F1、F3 在 P 上到不了约 3 TFLOP/s 时停下来，看了数再决定（§9.3）。（建议：照这样。）

---

## 11. 审查意见的处理

第 0c 步有两份独立审查（A、B）。下面是每一条的处理。另外在 CPU 上跑了一个探针（一次性的脚本，不在本仓库）：`assume_constant_result` 包住的规划函数里有 json、hashlib、全局字典和 `warnings.warn`，fullgraph + 重编译上限 1，两次编译调用之间夹一次另一个 B 的 eager 调用，结果没有重编译，警告只发一次。

| 编号 | 处理 |
|---|---|
| A1 | 改了。新的 §2.3：规划（eager，`assume_constant_result`，或者 `metal_prepare`）和被跟踪的代码分开；被跟踪的代码只拿常量键，functorch 检查放在 `is_compiling()` 之后；库在不透明的算子体里懒编译，fake 不编译；环境变量只在构造时读；调优只在 eager 里做（§2.1、§3.8）。T16e 加了夹 eager 调用和带验证的 fit 编译短训，断言重编译数 0。 |
| A2 | 改了。§2.4：`mark_non_differentiable(*saved)` + `set_materialize_grads(False)`，dy 可能是 None，不存在的输出每次新建 0 元素张量。T16b 断言 saved 的 `requires_grad` 是 False。 |
| A3 | 改了。§4.6 写了 kv_only 的确切规定：F1 把上下文行的 Q 列写 0；G2 的 B 阶段对上下文 key 只扫候选查询，上下文行的 dq 写 0；只有候选行的保存张量紧凑地存成 [N_c, ·]；每个 torch.mm 的行范围；`debug.nan_fill` 检查每个元素。§4.1 的“同一个行号”改成只对普通层成立。 |
| A4 | 改了。§8.2：奇数 1 的 d 改成 44；加了 d 5（E 5 < 8）、d 20（dh 5，lanes 2、4 不整除）、d 100（dh 12，lanes 8 不整除）、dh 3（lanes 2）、“全不整”d 260 / E 52 / h 333 / n 42 / N 378；每个配置跑缺省、最小、另一组和强制 tiled 四组 Tuning。 |
| A5 | 改了。§4.2、§3.4：fast 路径两遍法求方差，tiled 路径用 Chan 合并，var 夹到 ≥ 0，`precise::rsqrt`。§8.2 加了大偏移（c ∈ {1e2, 1e3, 1e4}）和单个离群列的输入组；T15e 有 “E[x²] − μ²” 这个变异，必须在大偏移组上被抓到。 |
| A6 | 改了。(1) §5.3：组内和 colsum 都用固定形状的两两相加，确定、没有原子操作，误差和基线同级。(2) §7：基线取 MPS f32、CPU f32、按 Metal 分块的 CPU f32 函数式参照三者的最大，系数 4；元素数 < 256 的张量只判 e∞；大偏移组不用 MPS 基线。没有采用“或者按条件数的界”的另一条规则，因为“或”会让规则变松。(3) §7、§10.1：`reference.py` 函数式参照返回全部中间量，本身对 `model.double()` 核对过。(4) T15e、T16f 变异测试，每个变异都必须失败。(5) T16a 用随机高斯 dy 和带公共分量的 dy，不用 sum()。 |
| A7 | 改了。§3.2 加了：`attn.regs`、`attn.acc`、`attn_stream.{kblock,qblock,heads}`（前向、反向的流式注意力共用；反向的 A 阶段是 key 块、B 阶段是查询块）、`bwd_attn.{regs,stage}`、`mm_rows.*`、`ff2.*`、`row_stats.*`、`ln_bwd.*`、`colsum.{threads,mode}`、`wgrad.{acc,ln_on_load}`、`path_by_kernel`、`fp_contract`。T15a 核对常数块的每个符号都对应一个字段、每个 Tuning 字段都被用到。没有加 `save.o`、`save.xmid`：重算 o 要在反向再跑一遍注意力前向，重算 x_mid 要再做一次 proj 矩阵乘，各只省 64 float/行（P），不值得；理由写在 §3.2。 |
| A8 | 改了。§3.5：lanes 可以到 32（`simd_shuffle_xor`），再加 `attn.acc = tg`，dh 到 schema 的上限 1024 都能跑；基址偏移用 64 位，去掉 2³¹ 的限制；colsum 的两级树对任何部分和个数成立；去掉 n ≤ 65535。剩下的真极限只有最大缓冲长度。网格里大头组加了 dh 512 和 1024。 |
| A9 | 改了。§8.1：用 `ast.Constant`（这个环境是 Python 3.14.7，我核对过 `hasattr(ast, "Num")` 是 False）；数字可以放在 hw.py、defaults.py、limits.py 三个地方；缓冲绑定号由生成器填；模板用 C 词法器扫，跳过标识符；门那一段按 sha256 核对。 |
| A10 | 改了。§6.1、§3.7：整个生成源码开头就是 `contract(off)`（我核对过：qsilu.py 的 pragma 在第 263 行，摘取区从第 264 行 `constant float QA` 开始，所以确实不含 pragma）；`fp_contract = fast` 是调优值，只在门仍然逐位时才允许；生成器的符号加 `NNX_` 前缀。TMAX：qsilu 和 rsilu 都定义了（我核对过），但一个生成的源码里只有一种门，所以不会冲突；名字照样保留不用。 |
| A11 | 改了。§4.3：m 从第一个 key 的分数开始（schema 保证 C ≥ 1）；§4.2、§6.3：`precise::rsqrt`；数学模式探针扩到 NaN / Inf 的行为、除法和 sqrt 是否正确舍入、缺省的 contraction。 |
| A12 | 改了。§4.6：K = 0 而且不需要池化时什么都不跑（我核对过 model.py：`forward` 只在 `x_cand is not None` 时调 `cand_from_cache`，`need_pool = pooled or n_ctx > 0`）。T17a 加了 `x_cand=None` 和 K = 0 的用例。 |
| A13 | 改了。§4.4、§5.1：mm 模式下 save.hid = recompute 时 G1 写出 hid（门的反向本来就算 qs_val(a)）；分组 wgrad 核下 hid 从 u 现算。写明了 mm 模式下的 recompute 只降峰值显存（估计 P 约 40 MB），不省流量。 |
| A14 | 改了。§2.1：模型上只放普通数据，库和调优器的状态在模块级缓存里，所以 deepcopy 可以用；T17c 打开 ema_decay 和导出。 |
| A15 | 改了。(a) T17c 的门槛改成 max(2%, 3 × torch eager 对 torch 编译的校准差)，等价性靠 T16a。(b) §3.8：调优器的正确性检查对 B ≤ 64 的 CPU float64 参照，按 §7。(c) §2.4：fake 只用 x.shape 和整数参数，key 只用来读 save 开关。 |
| A16 | 改了。§3.3 的公式加了尾声暂存（sg·64·ge）、F3 的 o 操作数块（和 hid 区取 max）、门的 a、c 两块权重（g·Nt·kc）、G1 的 dy 操作数块和 G3 的 dqkv 操作数块；F2 的 K、V 按 Cp，线程按 np。三个参照配置重算过，都在 8192 以内（P 的 F3 7488、G1 6720）。T15b 核对公式等于管线报告的 threadgroup 内存。 |
| B1 | 改了。§9.2 给了两个预算（7.3 和 5.9 ms），按部分分开，写了对照的实测速率，撤回 v0 的 1.7–2.1 倍，换成审查 B 的 1.3–1.7 倍估计。§9.3 加了桩 block 臂和第 1 步的继续 / 停下检查点（F1、F3 约 3 TFLOP/s），§10.4 问题 6 定门槛。 |
| B2 | 改了。§4.5 加了每个核的屋顶线表。我按读写清单重算过：每行 3434 float，每层 323.5 MB，3 层 0.97 GB，和审查 B 一致。`ln_on_load` 成了一级选项（§3.2、§5.2）；§4.4 写明了 mm 模式下 recompute 不省流量；第 3 步报每个核的 GB/s 并测系统级缓存。 |
| B3 | 改了。§5.2：分组 wgrad 核（一层一次派发，包括一维梯度，子问题表，16–24 个累加块，ln_on_load，目标 ≥ 3 TFLOP/s）是第 2 步的交付物，torch.mm 只当参照臂和退回臂。§10.2 跟着改了。 |
| B4 | 改了。§5.3：两级 colsum（第一级 列数 × 块数 条线程；第二级再派发、最后一组收尾（整数原子计数）或者并进 wgrad），每层预算 ≤ 30 µs。`colsum.threads`、`colsum.mode` 进了 Tuning。 |
| B5 | 改了。§3.7：整数运行参数合成一个 `constant long*` 数组，eps 单独一个 float，部分和合成一个缓冲；hw.py 有绑定上限 31，validate 和 T15a 数绑定。§9.2：一层一个核要把权重和保存张量合并成缓冲才能做，写了两种办法。 |
| B6 | 改了。§3.2、§3.3：acc_max 缺省 16、硬上限 20、调优器可到 24；注意力按每条线程的活 float 预算（`attn.regs`，缺省 32）定 lanes，lanes 可到 32；超了上限的核由 validate 送去 tiled，不生成会溢出的核；调优器的溢出规则（> 2 倍就丢）。 |
| B7 | 改了，和 A16 一起。另外：边界块不直接 `simdgroup_store` 到设备，经暂存区；偏置用步长 0 的载入预载；不依赖 `thread_elements()` 的布局；门的 Nt 按列对计；K、V 按 Cp、线程按 np。 |
| B8 | 改了。风险 4 改成“管线属性拿得到，但看不到溢出”；`check()` 在编译后核对这些属性（§3.7）；调优器加了两次交错都快 ≥ 5% 的规则、按公式 / 累加块 / 绑定数剪枝；编译时间写成审查 B 的实测值。 |
| B9 | 改了。§3.3、§5.1：G2 按阶段放（A 阶段只放上下文 K、V，B 阶段只放 q、dO、lse、D），`bwd_attn.stage` 进了 Tuning。P 是每样本 3456 float，所以 S 2 放得下（6912）。 |
| B10 | 改了。张量运算的探针挪进第 1 步（§9.3，约 1 小时），v0 的待定问题 6 删掉了（现在的问题 6 是检查点的门槛）。 |
| B11 | 改了。§5.2 记了初步结论，“mm 模式确定”只对 T16d 实测过的形状成立。v0 没有编号 7 的待定问题；对应的内容在 §5.2 和 T16d。 |

没有整条拒绝的意见。部分没采用的：A6 的“或者按条件数的界”（理由见上），A7 的可选项 `save.o`、`save.xmid`（理由见 §3.2）。
