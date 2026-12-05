# tfm 的训练：PyTorch 训练和导出、训练循环、Wizard 网络的转换

tfm 的训练这一边：PyTorch 模块和导出、训练循环 `fit.py`、MPS 上的 Metal block、Wizard 网络的转换器（`train/python/nnx_tfm/`）。tfm 是什么、文件格式、数值约定、版本记录和测试结果见 `common/README.md`；下文的 DESIGN 指 `common/DESIGN.md`，DESIGN-metal、DESIGN-fit 指本目录的 `DESIGN-metal.md`、`DESIGN-fit.md`。环境见 `common/README.md` 的“用法”。以 infer/、train/、common/ 开头的路径从仓库根目录算，以 runs/ 开头的（前面可以带 ./；代码例子里的 `runs/x` 除外）是 Wizard 项目（作者的另一个项目，不公开）里的路径，从它的根目录（测试里的 `$WIZARD_ROOT`）算，其余的从本文件所在的目录算；命令里 `cd` 之后的路径从 `cd` 到的目录算。

## 训练和导出（PyTorch）

```python
import sys; sys.path.insert(0, "train/python")
import torch, nnx_tfm as nt

cfg = nt.load_config({
    "format": "nnx-tfm", "version": 1, "kind": "tfm", "name": "demo",
    "d": 64, "layers": 2, "attention": {"heads": 8},          # ffn 不写 = qswiglu（1.2.0 起），hidden = round(4d/3) = 85
    "inputs": {"ctx": 30, "cand": 6},
    "projections": [{"name": "seat", "in": 10}, {"name": "c", "in": 6}],
    "tokens": {"ctx": [{"name": f"s{i}", "parts": [{"proj": "seat", "cols": [[10 * i, 10 * i + 10]]}]} for i in range(3)],
               "cand": {"name": "cand", "parts": [{"proj": "c", "cols": [[0, 6]]}]}},
    "outputs": {"cand": {"n": 21, "pooled": True}}})
model = nt.TfmModel(cfg)                              # float32；dropout=…, attn_dropout=… 可选；block_backend=… 见下面的 Metal block
opt = torch.optim.AdamW(nt.param_groups(model, 0.05), lr=3e-3)
y = model(x_ctx, x_cand).cand                         # x_ctx [B, 30]，x_cand [B, K, 6] → [B, K, 21]
...
info = nt.export(model, "out/demo.json")              # 写 demo.json + demo.bin，读回来逐位核对；info["modelId"]
m2 = nt.load("out/demo.json")                         # 读回（不用 pickle）
```

- 一批是 B 个上下文 × 每个 K 个候选；候选之间互不影响，K 不等长时只在损失里屏蔽补齐的行。
- MPS 上默认走 Metal 的 block（1.5.0，见下）。PyTorch 的 block（`block_backend="torch"`）在 MPS 上 qswiglu、rswiglu 自动用 rsilu 库的 Metal 核；`torch.compile(fullgraph=True)` 能用（T3、T9 每种 FFN 都测）。`rsilu_backend=` 同时管两种门在 PyTorch 路径上的后端。
- RMSNorm（1.5.0）：配置里写 `"norm": {"kind": "rmsnorm"}`（加 `"bias": true` 就带 bias），`nt.TfmModel(cfg)` 就建 RMS 模型，`nt.export` / `nt.load` 和 LayerNorm 的一样。关键字 `norm=`、`norm_bias=` 留着，要和配置一致；1.4.0 的写法（LayerNorm 配置加 `norm="rmsnorm"`）照旧能用，规则见 DESIGN §6.1。
- **Metal block（1.5.0，MPS 上训练的默认）：** 不给 `block_backend` 时，参数全在 MPS 上的 TfmModel 的 block 走融合的 Metal 实现（前向和反向，DESIGN-metal.md），用不了时（dropout > 0、不是 float32、functorch 等）不出声地退回 PyTorch，原因看 `model.block_backend_info()`。要 PyTorch 的 block 就明写 `block_backend="torch"`；明写 `"metal"`（做不到就报错）、`"auto"`（退回时警告）和 1.4.0 一样。模型要整个移到 MPS（`model.to("mps")` 或用 `device="mps"` 构造）；一部分一部分挪过去的再整个移一次。实测覆盖的：配置 P 的训练步，batch 1024 由速度闸门（最终的树上编译的 PyTorch ÷ Metal：LayerNorm 2.10，RMSNorm 1.74）和训练 A/B（两种归一化的训练曲线都和 PyTorch 的一致，每步时间 PyTorch ÷ Metal 2.08、1.75），batch 64 到 2048 由批量扫描（都是 Metal 快）。没测过的：别的配置、推理、别的机器和电源模式、动态形状的 compile。和 PyTorch 的结果差舍入；进程里第一次遇到新的候选宽度要编一个 Metal 库；二阶导不在 Metal 的范围内。冻结参数（`requires_grad_(False)`）可以：block 全冻结、只训投影或类型嵌入时也走 Metal 的训练算子（1.6.0 及以前这种组合在第一次 backward 报 “no autograd formula”，那时的绕法是 `block_backend="torch"`；DESIGN-metal §2.4，T17d）。
- **整个模型的 pickle（1.5.1）：** `torch.save(model, f)` 再读回（`torch.load(f, weights_only=False)`，只用于自己存的可信文件；或者下面的 safe_globals）、`pickle`、`copy.deepcopy`、传给 spawn 出来的进程，得到的模型在新进程里直接能跑（反序列化时像构造时一样载入门的库）。现在的 torch 里 `torch.load` 默认 `weights_only=True`，这时要把类放进 `torch.serialization.safe_globals`：`nnx_tfm.model` 里的 `TfmModel`、`_Block`、`RMSNorm`、`MlpModel`（`import nnx_tfm` 不 import `nnx_tfm.model`：新进程里先 `import nnx_tfm.model`，它不载入门的库）和 torch 的 `ModuleList`、`Dropout`、`Linear`、`LayerNorm`（T20 核对过它的整个模型的文件只要这些；`metal_tuning` 给了 `Tuning` 对象的模型另要 `nnx_tfm.metal.config` 里的 `Tuning` 和它的子 dataclass；不确定时用 `torch.serialization.get_unsafe_globals_in_checkpoint(f)` 查）。门的库坏了或找不到时在载入时报错。几个线程同时第一次载入也安全（载入加了锁）。另一个线程正在载入时 fork，子进程也能直接用门模型（2026-11-26 起）。
  门的库第一次执行的那几毫秒里，执行它的线程自己（信号处理函数、trace / profile 函数、终结器）又来载入同一个库时报 NnxError E_STATE；`importlib.reload(nnx_tfm.model)` 和 IPython 的 %autoreload 保留已经载入的门的库，reload 以前建的门模型照常能跑（2026-11-26 起，版本号仍是 1.5.1；见 `common/README.md` 的“现在的状态”里“门的库载入的边角”那一行）。
  明写 `block_backend="auto"` / `"metal"` 的模型只在构造它的进程里注册，新进程里读回来前向报 E_STATE（不给 `block_backend` 的默认模型会重新注册）。要跨版本、跨机器存模型，还是用 `nt.export` / `nt.load`。
- `norm.eps` 至少是 2^-126（float32 最小的正规数，约 1.18e-38），更小的三边都报 E_VALUE：那样的 eps 在 float32 里是 0 或次正规数，常数行的 LayerNorm 会得 NaN（审查 R6）。
- 测试用：`model.double(); model.emulate_f32 = True` 是“float32 存储点”参照（每个规范里存 float32 的地方都舍入一次，rswiglu、qswiglu 的门是规范的 float32 门 `nt.model.rswiglu_f32_exact` / `nt.model.qswiglu_f32_exact`，逐位），它和 JS 的差别只来自 double 里的求和顺序（T3 报告不逐位相同的个数，只报不判，实测 0；门本身由 T10 a、T11 a 逐位核对）。普通的 `model.double()` 里 rswiglu、qswiglu 的门是 double 的 rsilu(a)·c、qsilu(a)·c（“实数”参照）。
- 已有的输出不覆盖（`overwrite=False` 是缺省）：写任何文件之前先查全部目标（.json，不内嵌时还有 .bin），有一个已存在就报 FileExistsError，目录不变（2026-12-03 起；以前会先写出新的 .bin 再拒绝 .json）。`overwrite=True` 时每个文件各自原子地替换，两个合起来不是：在两次替换之间中断，会留下旧 .json 配新 .bin，读时报 E_CHECKSUM（不核对时除外）。
- 写出的文件带 `meta.producer = "nnx-tfm 1.7.0"`（库的版本），并且总是明写 `ffn.kind`（配置里没写也一样）。1.1.0 以前的 rswiglu 文件（`meta.producer` < 1.1.0，或 fit.py 旧导出：有 `meta.fit`、没有 producer）三边都报 E_UNSUPPORTED；重新导出：`c, t, _ = nt.read_model(p, allow_old_rswiglu=True); nt.write_model(c, t, 新路径)`。
- **MLP 的激活 tanh（1.6.0）**：MLP 的配置写 `"act": "tanh"`。它是 `common/rtanh/` 的有理函数 RTanh，不是 libm 的 tanh（定义、精度和不承诺的见 DESIGN §2.7）。`MlpModel` 按张量的类型算：float32（训练；CPU、MPS 和 `torch.compile` 里都一样）用 `torch.tanh`，不用库；float64（`model.double()`、存储点模式 `emulate_f32`）用库的 `rtanh_torch`：按规范顺序算，eager 下和 C、JS 逐位相同，反向是 grad·(1 − t·t)（t 是前向的结果）。`torch.compile` 时 inductor 可能把乘加融合成 fma，所以 float64 的逐位相同只保证 eager。库（`common/rtanh/python/rtanh.py`）在构造和反序列化 tanh 的 MlpModel 时按文件路径载入（`nt.rtanh_module()`；和 rsilu、qsilu 的库同一把锁，不往 `common/rtanh` 写字节码），float32 的模型也载入；库找不到时报 FileNotFoundError，常数不对时报 NnxError E_UNSUPPORTED，都在构造或载入时报。`nt.write_model`（`nt.export` 也经过它）写 tanh 的 MLP 之前核对常数，`verify=False` 时也核对。训练和推理差多少见下面“已知的限制”。

## 训练循环（PyTorch，`fit.py`）

通用的训练循环，设计和保证在 `DESIGN-fit.md`。来由：2026-11-03 定的（S1 默认开、S3 内置、S4 开关默认关）。

```python
from nnx_tfm import fit as F

def loss_fn(m, b):                                    # b：数据同样结构，已在设备上；训练时 train 模式，验证时 eval + no_grad
    s = m(b["xc"].float(), b["xk"].float()).cand[..., 0]
    loss = F.cand_softmax_ce(s, b["y"], b["mask"])    # 候选上的 softmax 交叉熵（mask=False 的补齐行不算）；另有 F.cross_entropy
    return loss, {"acc": (s.argmax(-1) == b["y"]).float().mean()}   # 指标：0 维张量

cfg = F.FitConfig(batch_size=1024, epochs=10, lr=3e-3, weight_decay=0.05, schedule="onecycle",   # 也有 constant、cosine（带 warmup）
                  ema_decay=0.999, grad_clip=1.0, log_every=100)                                 # fused=True、compile=False 是缺省
tr = F.Trainer(model, loss_fn, train, val, run_dir="runs/x", config=cfg, device="auto")         # train / val：CPU 上的张量 dict
res = tr.fit()             # → runs/x/{log.txt, results.json, ckpt-last.pt, best.pt, export/x.json}
tr = F.Trainer(..., resume=True); tr.fit()            # 断了以后续跑（CPU、同样线程数时新进程里也逐位一样；MPS 见 DESIGN-fit §6）
```

- **S1 fused AdamW**（默认开）：读档后自动改回 fused、把 step 挪到设备上；每个记录点核对 AdamW 真的走了 fused，不是就报错。
- **S3 步内不同步**（一直开）：拷贝 non_blocking（主机批留到拷完）；损失、指标、跳步数在设备上累计，每 `log_every` 步读一次；坏批（NaN / Inf，损失或梯度）由 fused AdamW 的 `found_inf` 跳过，EMA 也不动，记进日志；`max_skips` 可设上限。
- **S4 torch.compile**（`compile=True`，默认关）：只编训练的前向加损失，fullgraph、固定形状；多出一张图就报错；编译缓存和 TMPDIR 放在运行目录下；验证照样 eager。
- **A/B**：两组的 fused、compile、设备、dtype、版本必须一样，CPU 上线程数也要一样（线程数会改变 CPU 轨迹），`PYTHONPATH=train/python python3 -B -m nnx_tfm.fit same-settings A/results.json B/results.json` 核对（不同就退出码 1）。编译版和 eager、fused 和 for 循环之间只差舍入，但轨迹会分开，所以不跨设置比。fit 1.2.0 起设置里还有 block 的后端（`block_backend_used`）和 Metal 的 Tuning 的 sha256（`tuning_sha256`），所以 PyTorch 的一组和 Metal 的一组 `same-settings` 也拒绝（退出码 1）；要比这两种，PyTorch 的一组明写 `block_backend="torch"`，用 `F.settings_diff(A, B)` 核对差的正好是这两项（DESIGN-fit §7）。
- **Metal block 的规划**（fit 1.2.0）：`FitConfig(..., metal_shape=(C, K))` 让 Trainer 在编译之前先规划 Metal（`model.metal_prepare`），不给时在第一步里规划（第一步慢一些）；`metal_tuning="cached"` / `"tune"` 的调优缓存放 `runs/x/metal-tune.json`；results.json 的 `metal` 记这些。
- 导出：缺省导出验证最好的那份权重（有 EMA 时是 EMA），`nt.export` 写 JSON + bin，JS / C 直接能用。`best.pt` 只在它是这次运行的最好记录时导出：这次没有验证（或都不是有限值）时导出这次最后的权重；续跑前的中断让 `best.pt` 和记录对不上时报 FitError，改用 `export="last"`（DESIGN-fit §2.3）。
- **续跑核对架构**：检查点记着模型的架构（每个子模块按路径的类名、每个 nnx-tfm 模块的配置、dropout）；激活、FFN 的门、heads、norm 的 eps、token 的接法、某个路径上子模块的类（例如 `nn.ReLU` 换成 `nn.Tanh`）或子模块的路径不同时拒绝（FitError，列出字段），只改 dropout 时记日志、照样续跑，没有这条记录的检查点只比张量、记一行日志（fit 1.3.0 以前的检查点因为设置里的版本不同本来就续不了；DESIGN-fit §4）。看不出来的：只在 `forward()` 的代码里的不同，和普通模块里不是张量的构造参数（例如 `nn.LeakyReLU` 的斜率、`nn.MultiheadAttention` 的 `num_heads`）。
- **验证损失和被忽略的标签**：`F.cross_entropy` 有 `ignore_index` 的标签时，缺省的验证（按行加权）随 `val_batch_size` 变；`loss, n = F.cross_entropy(y, t, return_terms=True); return loss, {"n_terms": n}` 让验证按有效标签数加权（这时别的指标也按它加权；DESIGN-fit §2.1）。`cand_softmax_ce` 不受影响。
- 名字不以 train 开头（`fit.py`），因为作者用的一个 A/B 训练启动器（不在本仓库）看到 `train*.py` 进程会拒绝启动。

## 转换 Wizard 网络

```bash
cd train/python
python3 -B -m nnx_tfm.wizard --trust-js "$WIZARD_ROOT"/runs/v5-tfm-full/nextjs/nets/N-C1F.js --out /some/dir     # 可以一次给很多个文件
python3 -B -m nnx_tfm.wizard --trust-js --checkpoint …/N-C1F/tfm-best.pt …/nextjs/nets/N-C1F.js --out /some/dir  # 训练 checkpoint + 同架构的导出
```

- 收：`type 'tfm'`（kv 和平均池化、readout ctxmean、fz、773 维拼起来的段、playGap、gapNs、gapSeats、J3 的 567 行输出）、MLP（f32、f16）、`tfm-exp-swiglu`、`tfm-exp-ratglu`（见下）。别的 `tfm-exp` 先用 `runs/v5-tfm-full/nextjs/make-net-js-next.js` 转。不收的报出原因、不写文件（退出码 2）。
- **有理门 A/B 的网络**（`tfm-exp-ratglu`，2026-11-05）：门的形式决定 FFN。**RT02（0/2，QSiLU）→ `qswiglu`**，**RT25（2/5，RSiLU）→ `rswiglu`**：训练时的 float32 门和 tfm 的 float32 门逐位相同（T4g 在约 100 万对输入上核对；CPU 上 float32 的训练门；MPS 上 float32 次正规数除外，同 DESIGN §2.7），所以转出来的网络算的就是训练时的那个函数（门逐位相同；矩阵乘法按 tfm 的 double 累加和 float32 存储点，和训练时的 float32 前向差约 1e-6）。
  **RT13（1/3）不收**（tfm 没有这个门）。`rat` 对象的系数（十进制和 hex）、guard、运算顺序必须和 tfm 的定义逐位、逐字一致，否则报不支持（a 差 1 ulp 也报）。同样在 `train/python` 里：
  ```bash
  python3 -B -m nnx_tfm.wizard …/runs/v5-tfm-full/ratglu02/nets/tfm-optB-RT02-play.json --out /some/dir                              # 导出 → qswiglu
  python3 -B -m nnx_tfm.wizard --checkpoint …/ratglu02/RT02-play/tfm-best.pt …/ratglu02/nets/tfm-optB-RT02-play.json --out /some/dir  # checkpoint（同样的 bin）
  ```
- **checkpoint 的门**：checkpoint 里没有门，门取自给的导出。checkpoint 旁边记着训练的 act 时，它必须是导出的门，不然报不支持（例如 RT02 的 checkpoint 配 SG-play 的导出）。记 act 的有两处，有哪处就核对哪处：`results.json` 的 `config.act`（训练结束时写）和 `log.txt` 第一行的 `TFM_ACT=…`（训练一开始就写，所以训练中途的 checkpoint 也核对）。两处都没有时不核对。核对的结果写进报告的 `gateCheck` 和转出文件的 `meta.converted.gateCheck`。请用同一配方的导出做结构。gate-seeds 的 RQ-s1 / RQ-s2（ratglu02 的配方 + torch.compile 前向和损失）存的 checkpoint 文件名、键都和 RT02-play 一样，照这条路转；键带 `_orig_mod.`（编译过的模块）时自动去掉。
- 共用的段（tie）按权重逐位相同去重成一个投影；转出来的参数个数等于训练时记的 `params_unique`。
- 应用专有的东西在 `app.wizard`：候选流怎么拼（`candPack`：x 的哪几列，加 fz 的 F）、fz 的 ids 和版本、gapNs、playCond3、用哪个读法（loadNet / loadJ3）等。
- .js 网络文件是程序：`tools/dump-wizard-net.js` 用 node 的 require 读，也就是以当前用户的权限运行它（连同它导出的函数），所以要明写 `--trust-js`（Python 里 `trust_js=True`；单独调这个 node 工具也要给它 `--trust-js`），只给自己做的文件；别人的网络先在能放心运行它的机器上转成 .json。.json 当数据读。别的文件名（`.JSON`、没有扩展名、`.node`、`.mjs`、`.cjs` 等）一律拒绝、不运行；名字是 .js、实际文件（跟着符号链接找到的）不是 .js 的也拒绝。拒绝的文件在报告里是 `ok: false, refused: true`，原因里写着怎么明写，不写输出，命令行退出码 2（2026-12-03 起；以前不加 `--trust-js` 也照样运行 .js，`.JSON` 和没有扩展名的文件也当 JS 运行）。转换器本身不写源文件。

## 已知的限制和待办

- **fit.py 的检查点**：settings 里记了 `nnx_tfm` 的版本，所以 1.0.0 时存的检查点在 1.1.0 里、1.1.0 时存的在 1.2.0 里、1.4.0 时存的在 1.5.0 里、1.5.0 时存的在 1.5.1 里、1.5.1 时存的在 1.6.0 里、1.6.0 时存的在 1.7.0 里续跑会被拒绝（fit 的规矩：设置不同就不续；1.5.0 的 fit 1.2.0 另比 block 的后端；1.7.0 的 fit 1.3.0 另比架构，DESIGN-fit §4）。1.5.1 只修了门的库的载入（反序列化的模型和公开的两个精确门），训练的轨迹不变，但 fit 不为补丁版本开例外（FIT_VERSION 仍是 1.2.0）；1.5.0 和 1.5.1 的两次运行做 A/B 时，`same-settings` 会报 `nnx_tfm` 不同。检查点里存的是 state_dict，续跑在调用方建好的模型上读，从来不走整个模型的反序列化。
- **新进程里反序列化的、明写 `block_backend="auto"` / `"metal"` 的模型**前向报 E_STATE（除非这个进程里先注册过参数完全相同的明写模型，那时读回的模型用那次注册）：明写的后端只在构造的进程里注册（1.4.0 起的规矩，DESIGN-metal.md §2.1 “环境变量只在注册时读一次”那一条）。要在新进程里用，就在那里重新构造（或 `nt.load` 读导出的文件），或者不给 `block_backend`（默认的模型会重新注册）。T20 的 named 部分盯着这条规矩。（1.5.0 的另一个反序列化缺陷：门的库只在构造时载入，1.5.1 修了，见 `common/README.md` 的状态表。）
- **Metal block 的默认**：一部分一部分挪到 MPS 的模型（子模块的 `.to`、`load_state_dict(…, assign=True)`）默认看不到，要整个再移一次；实测覆盖的范围只有配置 P 的训练步（上面“训练和导出”，DESIGN-metal §9.2）。torch 2.13 在 MPS 上把 int64 张量一步转成 CPU 的 float64（`x.to("cpu", torch.float64)`）会得到错的值：MPS 上的张量要先挪到 CPU 再转换（DESIGN §6.1）。
- **MLP 的 qsilu 训练和推理差最后几位**：训练（float32）用 float32 的 QSiLU，推理（C、JS、PyTorch 存储点模式）用 double 版再舍入，T14 a 的 105 万个值里约 17% 的 z 不同，几乎都差 1 ulp（另测 50 万个 |x| 在 2^-10..2^11 的值：37% 不同，其中 98% 差 1 ulp，最多 3 ulp；rsilu 一直也是这样）。要和推理逐位一致只能用 float64 的存储点模式。
- **MLP 的 tanh 训练和推理差最后一位**（1.6.0）：训练（float32）用 `torch.tanh`，推理（C、JS、PyTorch 存储点模式）用 RTanh 的 double 值再舍入成 float32。设计阶段的独立复测（2026-11-26）在 [2⁻²⁹, 32) 的全部 float32 输入上量到：CPU 上 float32 的 `torch.tanh` 和 z 有 1,584,334 个（0.56 %）不同，都差一个 float32 步长。T21 a 在它自己的 13,421,308 个输入上报这个数（只报，实测 156,981 个）。要和推理逐位一致只能用 float64 的存储点模式。
