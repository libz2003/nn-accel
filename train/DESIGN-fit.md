# fit.py：通用训练循环（设计）

`python/nnx_tfm/fit.py`。给 nnx_tfm 的模型（TfmModel、MlpModel；任何 nn.Module 也行）用的 PyTorch 训练循环。

来由（2026-11-03）：
- 约 18:30，定下做通用 transformer 框架，默认用 rswiglu。
- 约 18:58，定下给框架加训练循环（S1 fused AdamW 默认开，S3 不在步内同步、内置，S4 torch.compile 是开关、默认关）。

文件名不以 `train` 开头：作者用的一个 A/B 训练启动器（不在本仓库）看到参数里有 `train*.py` 的 python 进程就不启动。

版本：fit 1.3.0（随 nnx-tfm 1.7.0，2026-12-03：2026-12-03 审查的 B1–B4，见 §10：`export="best"` 只导出这次运行的 `best.pt`，检查点记架构、续跑核对，`cand_softmax_ce` 改算法，验证的 `n_terms`；1.2.0 和更早的检查点不能续跑：settings 里 fit 和 nnx_tfm 的版本变了）。fit 1.2.0（随 nnx-tfm 1.5.0，2026-11-24：MPS 上的 Metal block 的设置记录、`metal_shape`、调优缓存，见 §2.2、§2.3、§3.3、§3.4，DESIGN-metal.md §2.6）。fit 1.1.0（2026-11-04，按独立审查 F1–F7 改过，见 §9）。旧版本的检查点不能续跑：1.0.0 的（settings 多了 `cpu_threads`，fit 版本也变了），1.1.0 的（settings 多了 `block_backend_used`、`tuning_sha256`，nnx_tfm 和 fit 的版本也变了）。nnx-tfm 1.5.1（2026-11-25，只修了门的库的载入（整个模型的反序列化和公开的两个精确门），DESIGN.md 的变更记录）没改 fit，仍是 fit 1.2.0；但 settings 里的 `nnx_tfm` 从 1.5.0 变成 1.5.1，所以 1.5.0 时存的检查点在 1.5.1 里也不能续跑（规矩照旧：设置不同就不续，补丁版本不开例外），1.5.0 和 1.5.1 的两次运行 `same-settings` 报不同。

## 1. 三招从哪里来

都来自 Wizard 项目（作者的另一个项目，不公开）的“第 0 步”提速（`runs/train-speed/`，`runs/v5-tfm-full/step0sw/`；本文里以 `runs/` 开头的路径都在 Wizard 项目里，从它的根目录算）。这里重写成通用的，没有直接 import 那些文件。

| 招 | 本文件里的做法 | 出处 |
|---|---|---|
| S1 fused AdamW | `torch.optim.AdamW(..., fused=True)`，默认开 | `runs/train-speed/step0/new/runs/tfm-online/dev/learner_online_tfm.py`（`NetState`）；`runs/v5-tfm-full/optB/train_optB.py` 的 `TFM_STEP0`（两个参数组都 fused） |
| S1 读档修正 | `fix_after_load`：读档后按代码重设 `fused` / `foreach`，`state['step']` 挪到参数的设备、float32 | 同上 learner 的 `NetState.load` |
| S1 防悄悄退回 | 数 `torch.optim.adam` 三个实现函数的调用次数，每个记录点核对 | `train_optB.py` 的 `Step0`（`IMPLS`、`_counted`、`end_epoch`） |
| S3 不同步 | non_blocking 拷贝、损失晚读、`found_inf` 跳坏步、EMA 用 `torch.where` 屏蔽 | learner 的 `_step_async`、`_ema`；`PLAN-step0.md` 记的事实 |
| S4 编译 | `torch.compile(fullgraph=True, dynamic=False)` 只编训练的前向加损失；缓存和 TMPDIR 放运行目录；1 个编译线程；拒绝调试变量 | `train_optB.py` 的 `step0_env`、`Step0`；`step0sw/README.md`（系统临时目录被写过一次的事故） |
| 编译梯度核对 | 编译版梯度对 float64 参照，和 eager 比 | `step0sw/tests/gradcheck.py` |

已知的事实（第 0 步测出来的）：
- MPS 上 AdamW 的默认实现是逐个张量的 for 循环，要明写 `fused=True`。
- `load_state_dict` 会把存档里的 `fused` / `foreach` 带回来。不重设的话，会悄悄退回 for 循环。
- `lerp_` 的 EMA 和“先乘再加”不是逐位一样；foreach 和 `torch.where` 屏蔽版是。
- `found_inf` 要是优化器上的 0 维张量（GradScaler 的接口）。fused 实现看到 1 就不更新，步数也撤回。
- GPU 上排着活时，不带 non_blocking 的 `.to(device)` 会卡 27–42 ms。
- torch 2.13：dynamo 的重编译上限是 8，默认超过以后悄悄退回 eager；inductor 默认开很多编译进程；缓存默认在系统临时目录。
- 当时测的加速（单进程、有负载）：S1 1.145 倍，加 S3 1.26–1.28 倍，加 S4 1.15 倍，合计 1.655 倍。离线训练器在空闲 GPU 上只快约 1.05 倍。

## 2. API

```python
import sys; sys.path.insert(0, "train/python")    # 从仓库根目录算；别处用它的绝对路径
import nnx_tfm as nt
from nnx_tfm import fit as F

cfg = F.FitConfig(batch_size=1024, epochs=10, lr=3e-3, weight_decay=0.05, schedule="onecycle", ema_decay=0.999)
tr = F.Trainer(model, loss_fn, train_data, val_data, run_dir="…/runs/x", config=cfg, device="auto", resume=False)
res = tr.fit()                 # 训到底；fit(stop_at=k) 训到第 k 步就存档返回（status "stopped"）
F.check_same_settings("a/results.json", "b/results.json")   # A/B 两组的设置不同就抛 SettingsMismatch
F.settings_diff("a/results.json", "b/results.json")         # {键: (A 的值, B 的值)}：哪些设置不同（PyTorch 臂对 Metal 臂见 §7）
```

命令行（在仓库根目录）：`PYTHONPATH=train/python python3 -B -m nnx_tfm.fit same-settings A B`（A、B 是 results.json 或 ckpt .pt）。相同退出码 0，不同 1，用法错 2。

### 2.1 数据和损失

- `train_data`、`val_data`：CPU 上的张量，或张量的 tuple / list / dict，第一维是行数，要一样长。
- `Batcher`：一切都在内存里。第 e 轮的顺序是 `randperm(N)`，种子只由 (seed, e) 决定。训练用 drop_last，所以每批形状一样。验证不打乱、不丢最后一批。
- `loss_fn(model, batch)`：batch 和数据同样结构，已经在设备上。返回 0 维的损失，或者 `(损失, {名字: 0 维张量})`。
  - 训练时在 train 模式下调（compile=True 时是编译版）。验证时在 eval 模式、no_grad 下调，永远是 eager。
  - 名字 `loss`、`grad_norm` 留给循环自己用。
- 两个现成的损失：
  - `cand_softmax_ce(scores [B, K], target [B], mask [B, K] 或 None)`：在候选上做 softmax 交叉熵，mask 为 False 的补齐行不算。对 B 行求平均。算法是 `-log_softmax(s)[target]`：一行的分数一起平移多少，损失和梯度都不变（以前是 `logsumexp(s) - s[target]`，logsumexp 按平移量的大小舍入，平移大时损失和梯度都丢了，例如 `[1e8, 1e8]` 得 0 而不是 ln 2，§10 B2）。目标被 mask 掉的行给 inf、没有一个真候选的行给 nan（NaN 保护跳过这一步），梯度也和以前一样。
  - `cross_entropy(logits [..., n], target [...], ignore_index=-100, return_terms=False)`：普通交叉熵，对不是 `ignore_index` 的目标求平均。`return_terms=True` 时返回 `(损失, n_terms)`，n_terms 是这些目标的个数（0 维 float32 张量，在设备上，不同步）。
- **验证怎么加权**（`Trainer.validate`，§10 B4）：
  - 指标里没有 `n_terms`（缺省）：每批的损失和每个指标乘这批的行数，加起来除以总行数。损失是“对行求平均”时（`cand_softmax_ce`；没有被忽略的标签的 `cross_entropy`）这就是整个验证集上的平均，和 `val_batch_size` 无关。`cross_entropy` 有被忽略的标签时不是：每批的平均的分母是这批的有效标签数，各批的有效标签数不同，结果就随 `val_batch_size` 变（审查的例子：4 行、标签 `[1, -100, 0, 0]`，每批 4、2、1、3 行时是 3.33338、5.00005、nan、3.75005），有效标签全被忽略的一批是 nan，整个验证就是 nan、不会有最好的一次。
  - loss_fn 把自己的分母作为指标 `n_terms` 返回（0 维张量）：每批的损失和**每个**别的指标都乘这批的 n_terms，加起来除以 n_terms 的总和；n_terms 为 0 的批什么都不加（它的 nan 不进总和）；结果里的 `n_terms` 是总和，总和为 0 时损失和指标都是 nan。`cross_entropy` 用一行就行：`loss, n = F.cross_entropy(y, t, return_terms=True); return loss, {"n_terms": n}`，这时验证损失就是整个验证集上有效标签的平均（上面的例子每种批大小都是 3.33338）。按行算的指标（比如“这一行对了没有”）这时也按 n_terms 加权，不是按行；要按行的指标就不要和 n_terms 放在同一个 loss_fn 里。叫 `n_terms` 的指标都按这个意思用。
  - 训练日志不加权（和以前一样）：每个记录点的损失和每个指标（`n_terms` 也是）是这段时间里各步的值的平均。
- 输入可以是 uint8，在 loss_fn 里转 float（Wizard 的学习进程也是这样省拷贝的）。

### 2.2 FitConfig 的字段

| 字段 | 缺省 | 说明 |
|---|---|---|
| batch_size, epochs, seed | 1024, 1, 0 | seed 只管数据顺序；模型初值由调用方定 |
| lr, weight_decay, betas, eps | 1e-3, 0, (0.9, 0.999), 1e-8 | AdamW；lr 必须 > 0；权重衰减只给二维以上的参数（`nt.param_groups`，matrix） |
| schedule | constant | `constant`、`cosine`（带 warmup，末尾 lr × min_lr_ratio）、`onecycle` |
| warmup_steps, min_lr_ratio | 0, 0 | constant / cosine 用：前 w 步 lr × (t+1)/w |
| pct_start, div_factor, final_div_factor, base_momentum, max_momentum, cycle_momentum | 0.3, 25, 1e4, 0.85, 0.95, True | onecycle 用，同 torch 的 OneCycleLR 缺省（两段、cos）。cycle_momentum 时每步改 beta1。pct_start 在 [0, 1]；pct_start × 总步数 = 1 或 pct_start = 1 时有一段长度为 0，torch 在这里除以 0，这里建 Trainer 时就抛 FitError 说清楚（审查 F6） |
| ema_decay | None | 设了就有 EMA：每次真更新后 EMA ← d·EMA + (1−d)·参数 |
| grad_clip | None | 梯度总 L2 范数上限，必须 > 0 |
| check_grads | True | NaN 保护也看梯度范数。False 时不算范数、只看损失；但设了 grad_clip 时范数反正要算，就总是也看它（审查 F3） |
| max_skips | None | 跳过的步数超过它就报错（在记录点查） |
| fused | True | S1 |
| compile | False | S4 |
| log_every | 100 | 每多少步读一次设备上的累计值、写一行日志 |
| val_every | None | None = 每轮结束；k ≥ 1 = 每 k 步（最后也验一次） |
| val_batch_size, val_on, val_metric, val_mode | None, auto, loss, min | val_on：model / ema / auto（有 EMA 就用 EMA） |
| ckpt_every | None | None = 每轮结束存；k ≥ 1 = 另外每 k 步也存 |
| export, export_name | best, None | best / ema / last / None。只有带 tensor_dict 的 nnx_tfm 模型能导出 |
| hold_cap | 64 | 最多留多少个还在拷的主机批（见 §3.2） |
| compile_cache_dir, compile_tmp_dir | None | None = 运行目录下的 inductor-cache/、tmp/ |
| metal_shape | None | (C, K)：每个训练批的上下文 token 数和候选数（fit 1.2.0）。给了时 Trainer 在编译之前调 `model.metal_prepare(batch_size, C, K, train=True)`，Metal block 的规划（和 Metal 库的编译）不进第一步，后端在构造时就定下来（§3.4）；None 时在第一次训练前向里规划。必须是整数 C ≥ 1、K ≥ 0，否则 FitError；模型没有 `metal_prepare`（比如 MlpModel）时不起作用 |

`log_every`、`max_skips`、`export*`、`hold_cap`、`compile_*_dir`、`val_every`、`ckpt_every`、`metal_shape` 不影响训练轨迹，续跑时可以改（`metal_shape` 只改规划的时间；后端本身续跑时照样要一样，§3.4）（验证是 eval 模式、no_grad，不用随机数；存档只读状态）。别的字段续跑时必须一样，比如 `epochs`：总步数变了，onecycle 和 cosine 的日程就变了。

输入检查：数据里不是 torch 张量（比如 numpy 数组）、`val_every` / `ckpt_every` 为 0 或负数、`grad_clip` ≤ 0、`lr` ≤ 0，都抛 FitError（审查 F7）。

### 2.3 运行目录里的文件

- `log.txt`：人读的日志。每个记录点一行：步数、轮次、损失和指标、跳过数、lr、beta1、梯度范数、ms/步。续跑接着往后写。
  - ms/步 = 上一个记录点同步结束到这个记录点同步结束的墙钟时间 ÷ 步数，所以含记录点时 GPU 上还排着的活。验证和存档的时间不算（它们结束时重新起表）。1.0.0 在同步之前就停表，偏低约 3%（审查 F4）。
- `results.json`：设置、配置、每个记录点、每次验证、最好的一次、编译统计、AdamW 实现的调用次数、跳过数、导出信息；fit 1.2.0 另有 `metal`：调优缓存的位置和来源（`tune_cache`、`source`），给了 `metal_shape` 时还有规划的形状和键（`prepared`：B、C、K、key），都没有时是 null。日志开头相应地多一行 `metal: …`；第一次训练前向定下后端时写一行 `block backend: <后端> (tuning sha256 …)`。
- `metal-tune.json`（fit 1.2.0）：模型的 `metal_tuning` 是 `"cached"` 或 `"tune"` 时，Metal 调优器的缓存放在这里（调用方自己用 `nnx_tfm.metal.tune.configure` 设过缓存位置时照用它的，`metal.source` 记是哪一种）。fit 不写这个文件，写它的是调优器；库本身从不写缓存（DESIGN-metal.md §3.8）。
- `ckpt-last.pt`：完整的训练状态（§4）。每轮结束、每 ckpt_every 步、stop_at、结束时写。
- `best.pt`：验证最好时的权重（验证的是哪个就存哪个：模型或 EMA），带这次的记录 (step, metric, which)。它在验证时写，`ckpt-last.pt` 在轮末、每 ckpt_every 步写，所以两者之间中断时 `best.pt` 可以比检查点新；目录里也可能留着另一次尝试的 `best.pt`。
- `export/<名字>.json` + `.bin`：`nt.export` 的输出（RMSNorm 的模型从 nnx-tfm 1.5.0 起也导出，以前跳过）。`export="best"`（§10 B1）：这次运行没有最好的一次（没有验证集，或验证都不是有限值）时导出这次最后的权重，记作 `last (no validation: no best)`，目录里的 `best.pt` 不管；有时只在 `best.pt` 的 (step, metric, which) 和这次运行的 `best` 记录完全相等时导出它，记作 `best (<model|ema> at step <k>)`，不等（或 `best.pt` 没了）就在 `save("end")` 之后抛 FitError，说 `export="last"` 导出这次的权重（`export` 续跑时可以改，§2.2）。以前只要目录里有 `best.pt` 就导出它。`meta` 里有 `fit`（版本、权重来源、步数）；nnx-tfm 1.1.0 起另有 `producer`（`io.write_model` 写的）。1.1.0 以前导出的 rswiglu 模型（有 `meta.fit`、没有 `meta.producer`）在 1.1.0 里读不了（E_UNSUPPORTED：rswiglu 改成了 float32 门，DESIGN.md §2.7），要重新导出。
- compile=True 时：`inductor-cache/`、`tmp/`。

## 3. 三招的细节

### 3.1 S1：fused AdamW（默认开）

- `fused=True` 时直接 `AdamW(..., fused=True)`。设备不支持 fused 就报错，要明写 `fused=False`。torch 2.13 的 CPU 和 MPS 都支持。
- 读档以后 `fix_after_load`：defaults 和每个参数组设 `fused=True`、`foreach=None`；每个 `state['step']` 挪到参数所在的设备，float32。`fused=False` 时 `fused=None`，step 放 CPU。
- 防悄悄退回：第一次建 Trainer 时，给 `torch.optim.adam` 的 `_fused_adam`、`_multi_tensor_adam`、`_single_tensor_adam` 各包一层计数（全进程一次）。只在本 Trainer 的 `opt.step()` 期间记到它自己的计数里。每个记录点核对：应有的实现被调用“优化器步数 × 参数组数”次，另两个是 0。不对就抛 FitError。
- 读档后再算一次应走的实现，和建的时候不同也报错。
- `fused=False`（给 A/B 基线、或不支持 fused 的设备）：用 torch 默认的实现。这时 NaN 保护没有 found_inf 可用（另两个实现不认），每步要读回一次 `ok`（一次同步）。这是唯一一处步内同步，文档化、测试里单独记。

### 3.2 S3：步内不同步（一直开，没有开关）

一步里做的事，都不把设备上的值读回主机：
1. 从内存里取一批（CPU 上 `index_select`，新张量）。
2. `.to(设备, non_blocking=True)`。
3. **主机批留着**：MPS 的 non_blocking 拷贝直接读主机内存，GPU 轮到它时才读（测试里实测：拷贝后马上改主机缓冲，设备上 5/5 次看到改后的值）。所以 Trainer 给每批记一个 MPS 事件，把主机批放进队列，事件完成（`query()`，不阻塞）才放手。队列超过 hold_cap 时等最老的那个（`Event.synchronize`，记在 `hold_waits`；测试里一直是 0）。记录点读回以后整个队列清空。CPU 上不需要留。
4. 前向加损失（compile=True 时是编译版），`zero_grad(set_to_none=True)`，反向。
5. 梯度总范数：`vector_norm(stack(_foreach_norm(grads)))`，在设备上。
6. `ok = isfinite(损失) & isfinite(梯度范数)`，0 维布尔张量。check_grads=False 且没设 grad_clip 时不算范数，只看损失。设了 grad_clip 时范数总算，也总参与 ok：否则一个 NaN 梯度会让裁剪系数变 NaN，所有参数都被写成 NaN（审查 F3）。
7. grad_clip：系数 `clamp(max / (范数 + 1e-6), max=1)`，`_foreach_mul_`，不同步。
8. lr、beta1 按 t（Python 数）设好；`opt.found_inf = (~ok).float()`；`opt.step()`。fused 实现看到 1 就什么都不动（参数、exp_avg、exp_avg_sq），步数也撤回。
9. EMA：`T = _foreach_mul(E, d)`、`_foreach_add_(T, P, alpha=1−d)`、`E ← where(ok, T, E)`。正常步和 `e.mul_(d).add_(p, alpha=1−d)` 逐位一样（测试 300 步核对），坏步不动。不用 `lerp_`（不逐位一样）。
10. 累计：`[损失, 指标…, 梯度范数]` 在 ok 时加进设备上的一个 float32 向量，另记好步数、坏步数。

记录点（每 log_every 步、验证前、存档前、结束）：`acc.tolist()` 一次，这是唯一的同步。算平均（只对好步）、ms/步，核对 AdamW 实现次数和编译图数，查 max_skips，写日志。

**坏步的规则：** 跳过这一步，接着训，报出来。
- 参数、优化器状态、EMA 都不动；Adam 的步数也不加（偏差修正照真更新的次数算）。
- 学习率日程照走：日程按“处理过的批数” t 算，跳过的批也算。所以跳步不会让日程错位，续跑也一样（存档里只有 t）。
- 损失和指标的平均不算坏步。坏步数在记录点读出来，进日志和 results.json；超过 max_skips 就写 results.json（status failed）再抛 FitError。

### 3.3 S4：torch.compile（开关，默认关）

- 只编训练用的“前向 + 损失”：`fwd(batch) = loss_fn(model, batch)`，`torch.compile(fwd, fullgraph=True, dynamic=False)`。反向、优化器、EMA、验证、导出都是 eager。
- 每个 Trainer 给 fwd 换一个新的 code 对象（名字带 pid 和序号）。dynamo 按 code 对象存编译结果，所以同一进程里几个 Trainer 互不干扰，图数也能各自数。
- 每次调用都在 `torch._dynamo.config.patch(recompile_limit=1, fail_on_recompile_limit_hit=True)` 里：出现第二张图（比如 batch 形状变了）马上抛 `FailOnRecompileLimitHit`，不会悄悄退回 eager。全局也设 `fail_on_recompile_limit_hit=True`。
- 第一次调用后核对：1 张图、没有断图（fullgraph 本来也不许）。记录点再核对一次。
- 环境（`compile_env`，第一次编译之前）：
  - 设了 `TORCHDYNAMO_DISABLE`、`TORCH_COMPILE_DEBUG`、`TORCH_COMPILE_DEBUG_DIR`、`TORCH_LOGS`、`TORCH_TRACE`，或 `suppress_errors` / `disable` 打开：报错。
  - `TORCHINDUCTOR_CACHE_DIR`，按先后：
    1. 明写了 `compile_cache_dir`：就用它。
    2. 环境变量是调用方自己设在别处的：照用。
    3. 其余情况改成运行目录下的 `inductor-cache/`：没设；等于 torch 的缺省目录（`import torch._dynamo` 会自己设成它，在系统临时目录下）；在系统临时目录里；或者是本进程里前一个 Trainer 设的（模块记着自己设过哪些值）。
    - 目录变了时调 `torch._inductor.utils.clear_caches()`，清掉 inductor 按旧目录缓存的路径（比如 `CacheBase.get_local_cache_path`），和 torch 自己的 `temporary_cache_dir` 一样。这样同一进程里每个编译的 Trainer 的缓存都在自己的运行目录下。1.0.0 里第二个 Trainer 会沿用第一个的目录（审查 F2）。results 里的 `env.cache_source` 记是哪一种。
  - `TMPDIR` 改成运行目录下的 `tmp/`，并让 `tempfile` 重新读。整个进程都改了，之后不改回来（inductor 可能晚些还会写临时文件）。
  - `TORCHINDUCTOR_COMPILE_THREADS=1`，同时把已经载入的 `torch._inductor.config.compile_threads` 设成 1（这个配置在 import 时就读了环境变量）。
- 编译统计进 results.json：图数、重编译、断图、各形状第一次调用的秒数（主机时间，编译就发生在这次调用里，不用同步）。
  - 同一进程里后建的编译 Trainer，第一次调用会快很多（实测 42 s 对 23 s：进程里的内存缓存、编译器探测已经有了），所以编译时间只在各自新进程里比。
- **Metal block（fit 1.2.0）：** block 走哪条路由模型自己定（nnx-tfm 1.5.0 起，默认的 TfmModel 在 MPS 上走 Metal，DESIGN-metal.md §2.1）。Trainer 把模型整个移到设备上（`model.to(device)`），默认的模型就在这里注册，不在编译的前向里注册。给了 `metal_shape` 时，Metal 的规划在构造时做（`metal_prepare`，eager，编译之前）；没给时，第一次训练前向里规划，新形状还要编一个 Metal 库：这些都是主机上的事，S3 照旧成立，只是时间算进第一步（第一个记录区间的 ms/步因此更大）。自己写的模块包着 TfmModel 时，要把 `block_backend_info`、`metal_prepare` 转给里面的模型，否则设置记录里是 `"n/a"`（§3.4）。

### 3.4 A/B 设置一致

- 设置记录 `settings`：fused、compile、设备类型、dtype、`cpu_threads`、torch、python、nnx_tfm、fit 的版本，fit 1.2.0 起还有 `block_backend_used`（`"torch"`、`"metal"`，或者模块没有 `block_backend_info`、第一次前向没跑 block 时 `"n/a"`）和 `tuning_sha256`（Metal 用的 Tuning 的 sha256，别的情形 None）。写进 results.json 和每个检查点。这些都在 `SETTINGS_COMPARED` 里。
  - 后端只读一次：给了 `metal_shape` 时在 `metal_prepare` 之后（构造时）；没给时在第一次训练前向之后、反向和更新之前。验证（eval 的前向）以后不再读（Metal 的规划会被验证改掉，记录不跟着变）。给了 `metal_shape` 而第一次训练前向用的后端和规划的不同：FitError。
  - `cpu_threads`：设备是 CPU 时记 `torch.get_num_threads()`，别的设备记 null。CPU 上线程数会改变求和顺序，所以改变轨迹：审查实测 d64、L2、batch 1024、8 步，1 线程和 4 线程跑完 35/35 个张量都不同（maxAbs 2.07e-3）。MPS 上主机只做 `index_select`，结果是精确的，不受影响（审查 F1）。
- `check_same_settings(A, B)` / 命令行 `same-settings`：这些有一个不同就拒绝比较。所以 PyTorch 的一组和 Metal 的一组总是被拒绝（同样的种子时正好差 `block_backend_used`、`tuning_sha256` 两项），这样的 A/B 怎么比见 §7。
- 续跑时检查点的设置和这次的不同，也拒绝（SettingsMismatch），线程数不同也拒绝。后端不同（跨后端续跑）也拒绝：没给 `metal_shape` 时在第一次训练前向之后、反向和更新之前抛 SettingsMismatch，给了时在构造时；同一个 Trainer 再调一次 `fit()` 也照样拒绝。在任何前向之前存的检查点（`fit(stop_at=0)`）记的是 (None, None)，不比、不沿用，续跑时由规划或第一次前向定。
- 运行中改了线程数（`torch.set_num_threads`），下一个记录点抛 FitError。

## 4. 检查点

`ckpt-last.pt`，只用 `torch.load(…, weights_only=True)` 读（检查点里只有 state_dict 和普通数据，没有整个模型的 pickle；续跑把状态读进调用方建好的模型，所以构造跑过、门的库载入过，1.5.0 那个反序列化的缺陷碰不到续跑）：
- format / version、settings、config；
- arch（§10 B3）：模型的类名（`type(model).__qualname__`）、每个子模块按模块路径的类名（`modules`，`named_modules()` 的全部路径：普通模块里的 `nn.ReLU` 换成 `nn.Tanh`、加减一个没有参数的子模块，张量都不变）、模型里每个 nnx-tfm 模块（模型本身，或包在别的模块里的 TfmModel / MlpModel）的规范配置（`io.validate_arch` 的结果，去掉 name、meta、app），按模块路径（模型本身是 `''`；没有时是 None），和每个 `nn.Dropout` 的 p。激活、FFN 的门、heads × headDim 的分法、归一化的 eps、token 的接法只在配置里，state_dict 的名字和形状看不出来；
- model、ema 的 state_dict（CPU）；
- 优化器 state_dict（CPU；读回后按 §3.1 修）；
- t（处理过的批数）、epoch、pos（这一轮里的第几批）；
- 随机数状态：CPU 的，加上设备的（MPS / CUDA）。数据顺序不用存，由 (seed, epoch) 重算；
- 计数：跳过、真更新、hold_waits、AdamW 实现调用次数；
- best、history、val_history、指标名。

续跑：`Trainer(..., resume=True)`。`run_dir/ckpt-last.pt` 存在就读它（没有就从头开始）。没有 resume 而运行目录里已经有 ckpt-last.pt 或 results.json：报错，不覆盖。

续跑时依次核对：settings（§3.4）、不是只影响运行的 FitConfig 字段（§2.2）、arch，然后才 `load_state_dict`（它只核对张量的名字和形状）：
- arch 的类名、任何一个路径上子模块的类名、路径的集合或任何一个 nnx-tfm 模块的配置不同：FitError，逐项列出不同的字段（例如 `{"config[''].act": ('relu', 'tanh')}`、包着的模型是 `config['net'].act`，普通模块是 `{"modules['1']": ('ReLU', 'Tanh')}`，多出来的路径是 `{"modules['2']": (None, 'Identity')}`：路径和两边的类名），不读权重。以前 ReLU 的检查点能读进 tanh 的模型（张量一样，函数不同）。
- 只有 dropout 的 p 不同：照样续跑，日志里写一行 `dropout changed on resume: …`（运行可以在中途改 dropout，轨迹从这里起变了）。
- 检查点里没有 arch（没有这条记录的旧 fit 写的）：照旧续跑，只靠名字和形状，日志里写一行 `architecture not checked: …`。fit 1.2.0 和更早写的检查点到不了这一步：settings 里 fit 和 nnx_tfm 的版本不同，先报 SettingsMismatch（§3.4）；这一条管的是 settings 相同、却没有 arch 的检查点。
- 记录取自调用方给的模型（`self.model`）：fit 编译的是损失函数，不是模型；EMA 是它的 deepcopy。所以同一个模型每次保存和续跑的记录都一样（T9 的 arch 项另测了带 EMA 和 compile 的续跑）。看不出来的：只写在 `forward()` 代码里的不同（同样的子模块、同样的配置，`forward()` 里换了一个函数，例如 `torch.relu` 换成 `torch.tanh`）；普通模块里不是张量的构造参数（同一个类、别的参数，例如 `nn.LeakyReLU` 的斜率、`nn.GELU` 的 `approximate`、普通 `nn.LayerNorm` 的 eps、`nn.MultiheadAttention` 的 `num_heads`）；`rsilu_backend`、`emulate_f32` 这些构造参数也不在记录里。
- 目录里有 `best.pt` 而它的 (step, metric, which) 和检查点的 `best` 记录不同（例如在检查点之后写的）：日志里写一行 `best.pt holds …`。不拒绝：续跑以后这次运行有了新的最好的一次时 `best.pt` 被重写；没有时 `export="best"` 不会导出它（§2.3）。

## 5. 保证什么

都有测试（`common/tests/t9_fit_cpu.py`、`tests/t9_fit_mps.py`；结果见 `common/README.md`。设了 SKIP_MPS 或没有 MPS 设备时 `t9_fit_mps.py` 整个跳过：写跳过记录、退出码 77，不算通过）：
- fused 时只调 `_fused_adam`，存档 → 新进程读档后也一样；step 在参数的设备上、float32。
- 步内 0 次主机读（Python 层能看到的：item、float、int、bool、index、tolist、cpu、numpy、.to(cpu)、mps.synchronize、Event.synchronize）；每个记录点、每次验证恰好一次 tolist。
- MPS 上排着约 150–160 ms 的 GPU 活时，5 步在主机上就返回了（两次测量：24–31 ms、49–64 ms；门槛是不到排队活的 0.8 倍），说明 C++ 里也没有藏着的同步。
- 记录点的 ms/步含排着的 GPU 活：MPS 上排着活时，区间时间是到记录点结束的墙钟时间的 0.9–1.0 倍。
- 主机批的留存机制有结构检查：每批拷贝后都在队列里，事件完成或记录点同步后才放手。但测试没能构造出“不留就出错”的实际损坏（不留的对照 0/5 出错，审查用 32 KB 小张量也是 0/12），所以“不留会坏”这一点没有直接证据；风险本身是真的（拷贝后马上改主机缓冲，5/5 改到了设备上）。
- NaN / Inf（批里或梯度里，eager 和编译版）：那一步参数、exp_avg、exp_avg_sq、step、EMA 都不变，下一步照常训，跳过数报对。
- CPU 上，**线程数相同时**：不中断 == 中途存档 + 新进程续跑，参数、优化器状态、EMA、lr、beta1、数据顺序、跳步数逐位一样。T9 测了 eager 加 dropout（续跑时改了 val_every、ckpt_every），和编译加 dropout 加 NaN 行（停点前后都有跳步）。
- 线程数不同的续跑、不同设置的续跑都拒绝。
- onecycle 的 lr 和 beta1 和 torch 的 OneCycleLR 每一步 `==`。
- EMA 和“先乘再加”逐位一样。
- 编译：每个 Trainer 一张图，没有断图；新形状报错；编译版的梯度对 float64 和 eager 一样准（确切的梯度是 0 的参数除外：玩具模型的 `head_cand.bias`、`lnf.bias`、`head_cand_pool` 在候选 softmax 下梯度恒为 0，float64 的参照只是舍入噪声，相对误差没有意义，对它们改查绝对误差 < 总梯度范数的 1e-6；§10 B2）；不往系统临时目录写编译文件（这项检查的限制见 §6 的“系统层面的写入”）；没有编译子进程。模型：TfmModel 的四种 FFN（CPU；MPS 上 relu、rswiglu、qswiglu）和 MlpModel 的四种激活 relu、rsilu、qsilu、tanh（CPU；MPS 上 rsilu、qsilu、tanh。qsilu 是 2026-11-05 补的：nnx-tfm 1.4.0 加了这个激活，当时 T9 的编译检查没跟上；tanh 是 nnx-tfm 1.6.0 加的，float32 的 MlpModel 用 `torch.tanh`）。
- fit 1.2.0（`tests/t19_default.py` 的 fit 部分 f1–f13，CPU 上用一个假的 Metal 臂；MPS 上 `tests/t19_default_mps.py` 和 T17 的设置记录核对，DESIGN.md §8 T19）：同一种子的 PyTorch 臂和 Metal 臂的设置正好差 `block_backend_used`、`tuning_sha256`，不同种子的两个 PyTorch 臂不差；跨后端续跑被拒绝（再调一次 `fit()` 也拒绝）；`metal_shape` 和第一次前向不一致报 FitError；MlpModel 记 ("n/a", None)；验证以后不再读后端；`metal_shape` 续跑时可加可去；没跑 block 的前向记 ("n/a", None)；任何前向之前存的检查点给不给 `metal_shape` 都能续跑；调优缓存在运行目录、调用方自己设的照用。MPS 上：默认的 TfmModel 由 Trainer 移到 MPS、开 compile 训一步，一张图、没有断图、用了 Metal，损失和明写 `"auto"` 的逐位相同（LayerNorm 和 RMSNorm）。T9 在 MPS 上的部分从 nnx-tfm 1.5.0 起明写 `block_backend="torch"`，测的是 PyTorch 的 block。
- 2026-12-03 的审查（§10）：`export="best"` 只导出属于这次运行的 `best.pt`，这次没有最好的一次时导出这次最后的权重；续跑拒绝张量一样、架构不同的模型（含包着的模型和普通模块里换掉的子模块），只改 dropout 时记日志、照样续跑，没有 arch 的旧检查点照样续跑；`cand_softmax_ce` 在分数平移 1e4、1e8、−1e8 时和 torch 的 `cross_entropy`、float64 一样（损失 1e-6 × (1 + |l|)，梯度 1e-6 / B），inf / nan 行照旧；验证带 `n_terms` 时每批 4、2、1、3 行的验证损失是同一个值（T9 CPU 的 export、arch、loss、valterms 四项，loss、valterms 在 MPS 上也测）。
- 导出的模型在 infer/js/tfm.js 里和 float32 存储点模式的 PyTorch 逐位相同（T3 的 emu 门槛 1e-6 内，实测差 0）。训练时 rswiglu 的门（rsilu 库的 float32 后端）和导出后推理用的门是同一个 float32 门（nnx-tfm 1.1.0 起，DESIGN.md §5.6）；qswiglu（nnx-tfm 1.2.0 起的默认 FFN）一样（qsilu 的 float32 后端；CPU 的 eager 和 C、JS、RT02 的训练门逐位相同，T11 a）。MLP 的 tanh（nnx-tfm 1.6.0）不一样：float32 训练用 `torch.tanh`，推理用 rtanh 库的 double 函数再舍入成 float32，有少数值差一个 float32 步长（train/README.md 的“已知的限制”）；float64 的存储点模式里 tanh 本身和推理逐位相同，和推理的差别只来自线性层的求和顺序（DESIGN.md §5.6）。T9 的玩具模型用库的默认 FFN（`nt.DEFAULT_FFN_KIND`，1.2.0 起是 qswiglu），编译检查覆盖全部四种。

## 6. 不保证什么

- **编译版和 eager 的轨迹不一样**：每步差舍入，长训练会分开（`step0sw` 实测每步损失最多差约 1e-3）。fused 和 for 循环也差舍入。所以 A/B 两组要用同样的设置（§7）。
- **MPS 上逐位续跑**：这次测试里 MPS 的续跑也逐位一样，两次不中断的运行也逐位一样（小模型、这版 torch）。但 MPS 的 kernel 不承诺确定性，换模型或 torch 版本可能不再逐位。测试里两次不中断也不同时，只要求续跑的差不超过那个差的 10 倍。
- **MPS 上编译版的续跑**：T9 没测（为了少占 MPS）。独立审查测过一次编译加 dropout 加 NaN 跳步，停在第 29 步再续跑，逐位一样。CPU 上 T9 测了，逐位一样。
- **CPU 上换线程数**：轨迹会变（见 §3.4），所以续跑和 A/B 都要求线程数相同。
- **CUDA**：代码里留了 CUDA 的事件和随机数，这台机器没有 CUDA，没测过。
- **同步计数只看得到 Python 层**：C++ op 里面的同步看不到。MPS 上用“排着活时步能不能先返回”来补查。
- **fused=False**：每步一次同步（NaN 保护），而且 for 循环实现会读它在 CPU 上的步数（不碰设备）。
- **全进程的副作用**：`torch.optim.adam` 的三个实现函数被包了一层（只计数，行为不变）；compile=True 会改整个进程的 TMPDIR 和 inductor 设置。
- **EMA 只平均可训练的参数**，不管 buffer。nnx_tfm 的模型只有常量 buffer，没关系；带 BatchNorm 之类的模型要注意。
- **累计值是 float32**（MPS 没有 float64）：log_every 很大时平均值会差一点。
- **第一个记录区间的 ms/步** 含编译时间（没给 `metal_shape` 时也含 Metal 的规划和 Metal 库的编译）。
- **Metal 和 PyTorch 的轨迹不一样**（nnx-tfm 1.5.0 起 MPS 上默认走 Metal，DESIGN-metal.md）：每步差舍入，和编译版对 eager 一样，所以 Metal 的一组和 PyTorch 的一组设置不同（§3.4），比法见 §7。实测（Metal block 第 4 步的训练 A/B，DESIGN-metal.md §9.4）：同一种子的 Metal 臂和 PyTorch 臂在 75 个验证点上的验证损失最多差 7.2e-07，有 33–46 个点完全相同；最后的验证损失的差远小于种子之间的差。Metal 默认值实测覆盖的范围见 DESIGN.md §6.1（只测了配置 P 的训练步）。
- **onecycle 的边界**：pct_start × 总步数 < 1 时第一段的终点是负数，和 torch 一样直接进第二段（不报错）。
- **系统层面的写入**：
  - 每个 torch 进程都建 `/tmp/__KMP_REGISTERED_LIB_<pid>`（退出时删）。
  - 用 MPS 的进程会更新用户临时目录下的 `com.apple.MetalPerformanceShadersGraph`（系统框架的缓存，机器上别的 MPS 进程也在写）。
  - 建 Trainer 时，即使 compile=False，torch 内部也会 import `torch._dynamo`，在当时的 `$TMPDIR` 下建一个空目录 `torchinductor_<用户名>`（实测：沙盒 TMPDIR 里建 Trainer 前没有，建后有，空的）。不想要它，就在启动前把 `TORCHINDUCTOR_CACHE_DIR` 设到项目里。
  - 这几样都不是编译文件：`__KMP_REGISTERED_LIB_<pid>` 和 `com.apple.*` 在测试里单独列出、不算失败；`torchinductor_<用户名>` 在 T9 拍快照之前就有了（T9 一开始就 import `torch._dynamo`，这一步就建了它），所以 T9 的快照看不出来。
  - T9 的“测试期间系统临时目录里没有编译文件”（CPU 和 MPS 两部分）按名字认：`/tmp`、`/private/tmp`、`/var/tmp`、`DARWIN_USER_TEMP_DIR` 和 `$TMPDIR` 下新出现或改过的顶层项，名字里有 torch、inductor、triton、dynamo、clang、fxgraph、aotautograd 或以 cc、tmp 开头的，都算编译文件。这些目录是共用的，测试期间别的程序在那里建的 `tmp*`、`cc*` 也会让这一项失败；失败时这一项的 `cause` 说明了这一点，在安静的机器上重跑来判断。

## 7. 怎么做 A/B

1. 两组用同一个 FitConfig，只改要比的那一项（比如模型的 FFN）。`fused`、`compile` 两组一样（推荐都用默认：fused 开、compile 关；或者都开 compile）。nnx-tfm 1.5.0 起 MPS 上 TfmModel 默认走 Metal，两组都不给 `block_backend` 时两组都是 Metal（设置一样）。
2. 同一台机器、同一个 torch（settings 会记版本）。
3. 各自一个 run_dir。训完：
   ```
   PYTHONPATH=train/python python3 -B -m nnx_tfm.fit same-settings A/results.json B/results.json
   ```
   不同就不比。
4. 比验证集上的指标（results.json 的 `best`、`validation`），种子噪声要另外量（换 seed 或模型初值多跑几组）。
5. 速度数字只在同一进程里交替跑的配对测量里可信（`tests/t9_fit_bench.py` 的做法）；两次训练的总时长受机器负载影响很大，不能拿来比速度。
6. **PyTorch 对 Metal**（fit 1.2.0）：PyTorch 的一组明写 `block_backend="torch"`，Metal 的一组用默认（或明写 `"metal"`），模型在 CPU 上建、用同样的初值和数据、同一个 FitConfig（给 `metal_shape`）。`same-settings` 会拒绝这样的两组（退出码 1），所以改用 `F.settings_diff(A, B)` 核对：差的必须正好是 `block_backend_used`、`tuning_sha256` 两项。例子：Metal block 第 4 步的训练 A/B（DESIGN-metal.md §9.4）：配置 P 和它的 RMSNorm 版本，batch 1024，compile 开，150,000 步，每种归一化 PyTorch 和 Metal 各 3 个种子，同种子的两臂从同一个状态字典出发；结果两种归一化都通过（Metal 三个种子的最后验证损失的平均和 PyTorch 的差：LayerNorm −6.4e-08，RMSNorm 0，判据的界是 1.5 R，R 是 0.0106 和 0.0060），每步时间 PyTorch ÷ Metal 是 2.08（LayerNorm）和 1.75（RMSNorm）。

## 8. 测试结果（2026-11-04，按审查改完后完整的 run_all 一次，20 步全部通过，exit 0）

- `t9_fit_cpu`：26/26，378 s。`t9_fit_mps`：12/12，105 s。`t9_fit_bench`：只报，156 s。数字见 `common/README.md` 的测试表。
- 速度（N-C1F 大小，batch 1024，同进程交替 24 轮）：基线 110.5 ms/步；S1+S3 84.8（1.35 倍，95% 区间 1.22–1.49）；S1+S3+S4 66.6（1.72 倍，1.63–1.87）；编译第一次调用 14.5 s。
  测时有两个离线 MPS 训练在跑（ratglu A/B），算有噪声。上一次（审查前）同样的测法是 1.19 倍和 1.52 倍，审查复测 1.16 倍和 1.44 倍：这些倍数随机器负载变化很大，只能看个大概。第 0 步在 Wizard 学习进程上测的是 1.655 倍；这里的基线没有 EMA，而 S1+S3 多了 NaN 保护的梯度范数，所以不完全可比。

## 9. 独立审查 F1–F7 的处理（fit 1.1.0，2026-11-04）

| 审查 | 问题 | 改了什么 | 测试 |
|---|---|---|---|
| F1（中） | CPU 线程数会改变轨迹，设置核对和续跑都不比它 | settings 加 `cpu_threads`（CPU 时 = `torch.get_num_threads()`，别的设备 null），进 `SETTINGS_COMPARED`；续跑线程数不同就拒绝；运行中线程数变了，下一个记录点抛 FitError；fit 版本 1.0.0 → 1.1.0 | t9_fit_cpu：线程 1 续跑线程 2 的存档被拒（SettingsMismatch，含 cpu_threads）；运行中改成 3 线程，记录点抛 FitError；same-settings 拒绝 cpu_threads 2 对 4 |
| F2（低） | 同一进程里第二个编译 Trainer 沿用第一个的缓存目录，还忽略明写的 compile_cache_dir | 模块记着自己设过的 `TORCHINDUCTOR_CACHE_DIR`，遇到就当“没设”；明写的 compile_cache_dir 优先；目录变了时 `clear_caches()`；results 记 `cache_source` | t9_fit_cpu：同进程 5 个编译 Trainer（relu / swiglu / rswiglu、MLP relu / rsilu）各自的环境变量指向自己的 `inductor-cache/`，里面都有文件；再建一个明写 compile_cache_dir 的，用的是明写的目录 |
| F3（低） | check_grads=False 加 grad_clip 时，NaN 梯度会把参数全写成 NaN | 梯度范数只要算了（check_grads 或 grad_clip），就总参与 ok | t9_fit_cpu：check_grads=False、grad_clip=1，批里 NaN / Inf、梯度里 NaN / -Inf 各一次：那一步 0 个张量变，跳过 4，之后照常训，全部有限 |
| F4（低） | ms/步偏低约 3%：停表在记录点同步之前 | 停表挪到 `tolist()` 之后；下一区间从这次同步结束算起 | t9_fit_mps：GPU 排着活时，区间时间 ≥ 0.8 × 排队活，且是到记录点结束墙钟时间的 0.9–1.0 倍（改之前停表在同步之前，区间里只有发出这几步的主机时间） |
| F5（低） | 文档和测试的几处说法 | T9 的编译续跑改成开 dropout 0.1、加 3 个 NaN 行（停点前后都有跳步），从“只报”改成判定；README、§5、§6 改成和实测一致；§6 补上 `torchinductor_<用户名>` 空目录；§5 的主机批留存改成“有结构检查，没构造出实际损坏”；README 状态标题改了 | t9_fit_cpu 的编译续跑项 |
| F6（低） | onecycle 有一段长度为 0 时抛 ZeroDivisionError | Schedule 建的时候查两段的长度，是 0 就抛 FitError 并说怎么调；pct_start 要在 [0, 1] | t9_fit_cpu config 项：640 行、batch 64、pct_start 0.1（共 10 步），pct_start 1.0，都是 FitError |
| F7（低） | 输入检查不全；run_all 不看 summary_t9 的退出码；续跑时 val_every 不能改 | Batcher 先查是不是 torch 张量；`_check_config` 查 val_every、ckpt_every、val_batch_size ≥ 1，max_skips ≥ 0，grad_clip > 0，lr > 0，warmup_steps ≥ 0；run_all 里 `node tests/summary_t9.js \|\| fail=1`；val_every、ckpt_every 进 `_RUN_ONLY` | t9_fit_cpu config 项（numpy 数据、val_every 0、ckpt_every −1、grad_clip 0、lr 0 都是 FitError）；eager 续跑项在续跑时把 val_every 改成 5、ckpt_every 改成 11，仍逐位相同 |

## 10. 2026-12-03 审查的处理（fit 的部分：B1–B4）

2026-12-03 一次外部代码审查找到的六个 bug 有四个在 fit.py，复核都属实，都改了。都只影响用到这些功能的运行，不改训练的一步（`cand_softmax_ce` 的舍入除外，见 B2）。

| 审查 | 问题 | 改了什么 | 测试（T9 CPU） |
|---|---|---|---|
| B1 | `export="best"` 只看目录里有没有 `best.pt`：另一次尝试留下的 `best.pt`（这次没有验证、或验证都是 NaN，续跑或从头跑都一样）被当成这次的导出，记作 `best (model at step None)`；续跑前的中断让 `best.pt` 比检查点新、续跑后又没有新的最好时，导出的是检查点记录之外的权重，标的却是记录的步数 | 这次没有最好的一次：导出这次最后的权重（`last (no validation: no best)`），不管 `best.pt`；有：`best.pt` 的 (step, metric, which) 必须和这次的 `best` 记录相等，否则在 `save("end")` 之后抛 FitError，说 `export="last"`；续跑时 `best.pt` 的记录和检查点的不同就在日志里写一行（§2.3、§4）。`best.pt` 被删了而记录里有最好的一次时也抛 FitError（以前不出声地导出最后的权重、标“no validation”） | export 项：复核时的情形 A（续跑、无验证）、B（从头跑）、C（验证都是 NaN）导出这次的权重，E（检查点之后写的 `best.pt`、续跑后没有新的最好）抛 FitError、日志有那一行；对照 D（有限的验证）、F（`export="last"`）、G（同样的 `val_every` 重放，`best.pt` 被重写，导出第 6 步）、H（G 从没有 arch 的检查点续跑）都对。改之前 A、B、C 导出旧尝试的 0.999，E 不出声地导出第 6 步、标第 4 步 |
| B2 | `cand_softmax_ce` 用 float32 的 `logsumexp(s) - s[target]`：logsumexp 按平移量的大小舍入，相减时小的差已经丢了，平移大时损失和梯度都错（`[1e8, 1e8]`：0 和 `[0, 1]`，应为 ln 2 和 `[-0.5, 0.5]`），而且是有限值，NaN 保护放行 | 改成 `-log_softmax(s).gather(target)`；目标被 mask 掉（inf）和没有真候选（nan）的行、它们的梯度不变。普通的输入上不是逐位相同：复核时 35–44% 的行差约一个 ulp（那一行 logsumexp 的），批平均在复核的 8 批里逐位相同，梯度更接近 float64。T9 的编译梯度检查：确切梯度是 0 的参数（float64 的梯度 < 总范数的 1e-6；玩具模型正好是 `head_cand.bias`、`lnf.bias`、`head_cand_pool`，它们的参照是舍入噪声）不比相对误差，改比绝对误差 < 总范数的 1e-6。24 个批种子上：旧判据在没改的代码上就有 3–6 个失败、改后 5–8 个（都是这三个参数），新判据 0 个；这三个参数的 float64 梯度 ≤ 3.1e-8 × 总范数、绝对误差 ≤ 3.1e-8 × 总范数，其余参数的梯度 ≥ 4.7e-3 × 总范数（都不豁免） | loss 项（CPU 和 MPS）：平移 0、1e4、1e8、−1e8，K = 2 和带 mask 的 K = 8，和 torch 的 `cross_entropy`、float64 比，损失差 ≤ 1e-6 × (1 + \|l\|)，梯度差 ≤ 1e-6 / B；六种 inf / nan 行。改之前 1e4 时损失差约 5e-5、梯度差 7e-5，1e8 时损失是 0。T17c（DESIGN-metal.md §8.3）的第 1 步梯度冒烟对这三个张量同样改查绝对误差（集成时查出：改后 torch MPS 基线在它们上的噪声是 CPU 基线的 44–98 倍，§7 的放宽检查不放行） |
| B3 | 续跑只比 settings、FitConfig 和张量的名字、形状：ReLU 的检查点能读进同样层尺寸的 tanh 模型（激活、FFN 的门、heads × headDim、norm 的 eps、token 的接法、dropout 都不比） | 检查点加 `arch`（§4）：类名、每个子模块按路径的类名、每个 nnx-tfm 模块按路径的规范配置、dropout 的 p；续跑时类名、路径或配置不同就 FitError，逐项列出；只有 dropout 不同时记日志、照样续跑；没有 arch 的旧检查点照旧续跑、记一行日志 | arch 项：复核表里的 8 种（relu → tanh / rsilu / qsilu，qswiglu → swiglu / rswiglu，heads 2 → 4，eps，token 的列互换）、两个本来就因形状不同被拒的对照、包在普通模块里的 MLP relu → tanh、普通的 `nn.Sequential` 里 ReLU → Tanh 和多加一个 `nn.Identity` 都被拒，错误里有那个字段（普通模块的：路径和两边的类名）；dropout 0 → 0.5、运行中把 Dropout 的 p 从 0.5 改成 0.1 都照样续跑、记一行日志；同样的模型（也有普通的 `nn.Sequential`，和带 EMA、compile 训练的 TfmModel）续跑、没有日志；没有 arch 的检查点续跑、记一行日志 |
| B4 | 验证把每批的平均损失乘这批的行数：`cross_entropy` 有被忽略的标签时，结果随 `val_batch_size` 变，有效标签全被忽略的一批让整个验证变成 nan（可能选错 `best.pt`） | 可选的 `n_terms`（§2.1）：loss_fn 把分母作为指标 `n_terms` 返回时按它加权，n_terms 为 0 的批不算；`cross_entropy(..., return_terms=True)` 返回 (损失, n_terms)，不同步。不返回 `n_terms` 时和以前完全一样（训练日志也不变） | valterms 项（CPU 和 MPS）：审查的 4 行、每批 4、2、1、3 行：不带 n_terms 时是文档里的按行加权的值（3.33338、5.00005、nan、3.75005），带时都是 3.33338（有效标签上的平均），按项算的指标 2/3、n_terms 3，验证只读回一次；全部忽略时 nan、n_terms 0、没有最好的一次 |
