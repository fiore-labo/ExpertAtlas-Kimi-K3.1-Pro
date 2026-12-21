# 权重部件的格式

> 本文档译自日文版（`K31_WEIGHTS_FORMAT_ja.md`），两者如有出入，以日文版为准。

本文档说明 Expert Atlas Kimi K3.1-Pro 的权重工具（`k31-weights`，面板的“Weights”页面）所制作的 **部件** 的内容，以及引擎在启动
时的要求。不使用工具制作部件时、校验已制作的部件时、适配工具不支持的配置（例如
6 台 Pendant）时，请使用本文档。为了既能供人阅读，也能交给 AI 协助，本文档连数量和字节的排列都写明了。

- 使用方法（获取源权重、用工具切分、启动）见指南（`K31_GUIDE_zh-CN.md`）的 §6〜§9。本文档讲的是其下层的
  格式。
- 工具的源代码位于发布包 `k31-<Version>.files.tar.zst` 中的 `k31/tools/`。本文档与源代码不一致时，
  以该 Version 的源代码为准。

  | 源代码 | 内容 |
  |---|---|
  | `tools/weights/k31_weights.py` | 源权重的登记，部件的制作、发送、校验、删除，记录（catalog） |
  | `tools/weights/tp8_reslice.py` | 把 non-expert BF16（`base`）切成 TP 8 个 rank 的份额 |
  | `tools/weights/tp8_reslice_ne_exl3.py` | 切分 non-expert EXL3 5bit（`ne5`）和输出层 EXL3 6bit（`head6`） |
  | `tools/weights/tp8_dsa_indexer.py` | DSA（长上下文的索引）的文件 |
  | `tools/weights/latup_bf16.py`、`tp8_latup_all.py` | 全部 rank 份额的 latent up |
  | `tools/weights/mx4_pack.py` | 切分 MXFP4 的 expert 并重新排列 |
  | `tools/weights/x3_pack.py` | 切分 EXL3 3bit 的 expert |
  | `tools/weights/k31_wrecv.py` | 在各节点上接收，核对 sha256 后放置 |
  | `tools/k31_mix.py`、`tools/k31_place.py` | 搭配、分配表，放置 |
  | `tools/k31ctl.sh`、`tools/k31_launcher.py` | 启动时把部件接入引擎 |

- 引擎（`bin/k31`）和 Pendant 的守护进程（`bin/pexd`）只提供二进制文件。它们的读取方式写在本文档的 §3、§10 中。
- 本文档把以下 2 类内容分开书写。
  - **引擎的要求**：不遵守的话，无法启动，或回答会出错。
  - **工具的约定**：工具制作出的形式。引擎不检查，所以手工制作时可以改变。
- 作者没有测试过手工制作的部件。只要字节与工具制作的相同，运行结果就相同。

## 1. 数量与名称

| 项目 | 值 |
|---|---|
| 层 | 93（层 0 为 dense 的 MLP，层 1〜92 为 MoE） |
| expert | 每层 896 个，共 92 × 896 = 82,432 个 |
| hidden | 7,168 |
| latent（expert 输入输出的宽度） | 3,584 |
| expert 的中间宽度 | 3,072（TP 8 时每个 rank 384） |
| 每个 token 选择的 expert | 16 |
| attention 的头 | 96（每个 rank 12）。层 L 为 MLA 的条件是 `L == 92` 或 `L % 4 == 3`（24 层），其余为 KDA（69 层，含层 0） |
| 词表 | 163,840（每个 rank 20,480） |
| TP | 8 个 rank（固定） |
| Pendant | 1〜8 台（每条线缆 1 台） |

- 张量的名称与原模型相同。`language_model.model.layers.<L>.…`。expert 为
  `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.…`（w1 = gate，w3 = up，w2 = down）。
- 矩阵 W 写作 [输出 N][输入 K]（与 torch 的 weight 方向相同）。只有 EXL3 采用 exllamav3 的方向 [k = 输入, n = 输出]。

## 2. 整体流程

    源权重（head 的 source/）── 切分 ──▶ 部件（各节点的 weights/parts/<part>/）
                                         记录（head 的 weights/catalog/<part>.json）
                                                  │
                         启动：k31ctl.sh 把部件挂载到容器中，由引擎（TP）和 pexd（Pendant）读取

### 2.1 源权重的放置位置与登记

放在根目录（默认 `~/expertatlas/kimi31`）的 `source/` 中。

| 源权重 | 放置位置 | 内容 |
|---|---|---|
| 原模型（Hugging Face `moonshotai/Kimi-K3.1-Pro`） | `source/original/Kimi-K3.1-Pro/` | 111 个文件，1,561,355,965,369 字节 |
| DSpark | `source/dspark/Kimi-K3.1-Pro-DSpark/` | 5 个文件（`config.json`、`model.safetensors` 等） |
| non-expert EXL3 5bit（`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`） | `source/ne-exl3-v3/` | `ne-exl3-K5-L00..92.safetensors` 及 `.json`，`ne-exl3-K6-head.{safetensors,json}` |
| expert EXL3 3bit（`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`） | `source/exl3-3-v3/` | `experts-L01..92.rank0..7.safetensors` 及 `.json`（1,472 个文件） |
| 映射 | `source/maps/*.bin` | §5 |

- 工具查看 `source/` 下（最多 2 层）的文件夹，如果文件名和大小与软件包的列表（`tools/weights/sources/*.json`）一致，
  就以该列表的名称登记（不读取内容，使用列表中的 sha256）。位于列表指定位置（`default_path`）但与列表不符的
  文件夹不登记（只显示为 mismatch）。其他不在列表中的文件夹，如果 5 分钟内没有变化，会被登记为新的源权重，但
  只对直接发送的文件（原模型的小文件、DSpark、映射）计算 sha256。自己制作的 EXL3 expert 源权重
  没有 sha256 就无法制作部件，所以要用 `k31-weights source add <name> <path>`（读取全部内容）登记。
- 列表的 `list_sha256`，是把 `files`（`[[path, size, sha256], …]`）用 `json.dumps(…, sort_keys=True, separators=(",", ":"))` 转成的
  字符串的 sha256。
- 制作部件时，所用源权重的全部文件都必须保持登记时的大小和修改时间（不读取的文件，例如
  原模型中图像部分的文件，也必须齐全）。

### 2.2 rank 与节点

- TP 的 rank r 是 `topology.yaml` 中 `roles.tp_nodes` 的第 r 个（从 0 开始数）节点（如果没有书写，则依次为 head，以及按文件中的顺序带有 `tp:` 的节点）。
  8 台必须各不相同，并且 **head 必须是 rank 0**。
- Pendant 的槽位（slot）p，是通过 `link.peer` 连接到 rank 为映射中 `home[p]`（§5）的 TP 节点上的 Pendant 节点。每条线缆
  连接 1 台 Pendant。
- 部件与这种对应关系绑定。各节点部件文件夹的内容因 rank 而异，记录中的 `placement` 指明了具体节点。文件
  名中包含 rank 的只有一部分（`*.tp<r>.*`、`index.tp<r>.*`。expert 在 TP 上的文件 `expertsmx/…`、`experts3/…` 的文件名中不含 rank，
  但内容是 rank r 的切片）。
- 更换节点后，要先 `remove` 部件再重新制作。工具的 `make` 在已校验的部件全部存在时会提示“没有要制作的”，只存在一部分时
  会停止，所以要先 `remove`。如果手工修正，就把部件文件夹按节点整体搬移，改写记录中的 `placement` 和 `nodes`，然后 `verify`
  （不修正记录的话，启动前的检查会以 `rank r is on …` 停止）。

### 2.3 部件与记录

- 各节点的 `<root>/weights/parts/<part>/` 中只放该节点的份额。部件名称为 `base`、`ne5`、`head6`、`dspark`、
  `experts-<format>-<aid>`（§5）。`base`、`ne5`、`head6`、`dspark` 只放在 8 台 TP 上，不放在 Pendant 上。
- 记录只有 head 上的 `<root>/weights/catalog/<part>.json`（各节点上没有清单或标记文件）。

  | 字段 | 内容 |
  |---|---|
  | `schema` | 1 |
  | `name`、`kind` | 部件的名称、种类（`base`、`ne5`、`head6`、`dspark`、`experts`） |
  | `format` | `bf16`、`exl3-5`、`exl3-6`、`dspark`、`mxfp4`、`exl3-3` 等 |
  | `map`、`layers` | 仅 expert 部件有。`map` = `{aid, sha256 (of the whole file), n_pex, home, source}`，`layers` = `"1-92"` |
  | `state` | `making` → `made` 或 `broken` → `verified` |
  | `placement` | `{node name: {"role": "tp", "rank": r, "id": …} or {"role": "pendant", "slot": p, "tp_peer": …, "id": …}}` |
  | `nodes` | `{node name: {"id", "files": [[path in the part, size, sha256], …], "bytes", "verify", "verified_unix", "bad", "verify_kind"}}`（`verify` 及其后的字段为校验结果） |
  | `label` | expert 部件的显示名称（1〜64 个字符。也可能没有） |
  | `sources`、`recipe`、`made_by`、`made_unix`、`job` | 制作所用的源权重（`name@list_sha256`）、切分代码的标记、Version、时间、任务编号（仅供阅读） |

- 各节点接收文件时核对 sha256。制作完成后，按文件名和大小把各节点的文件夹与记录进行比较，全部一致就
  设为 `verified`。`k31-weights verify <part>` 让各节点重新读取文件并比较 sha256。
- 只有 `verified` 的部件才能用于启动。启动前，`k31_weights.py check` 会比较记录的 `placement` 与当前拓扑，以及各节点上
  文件的名称和大小。

### 2.4 启动时的挂载

- TP 节点：把所选部件文件夹下一层的全部内容（子项），以只读方式挂载到 `/w/tp8/<child>`（expert 部件的 `map.bin` 和
  `pex/` 除外）。不同部件的子项不能同名。引擎的根路径是 `--tp8 /w/tp8`。
- 前端（API）把 `base/model/` 作为 `/w/model` 读取（分词器和对话格式）。引擎不读取。
- 传给引擎的开关由所选部件决定。

  | 所选内容 | 开关 |
  |---|---|
  | non-expert BF16 / EXL3 5bit | `K31_NE=bf16 K31_NE_P12=1` / `K31_NE=k5` |
  | 输出层 BF16 / EXL3 6bit | `K31_HEAD=bf16` / `K31_HEAD=k6` |
  | expert MXFP4 / EXL3 3bit | `K31_XMX=1` / `K31_X3=1` |
  | 使用 Pendant | `K31_PEX=<map> K31_PEX_LINK=p:dev:ip:port,…`，TP 上为 `K31_PEX_DROP=1` |
  | 3/4 bit 混合 | `K31_X3=1` 和 `K31_XMIX=<the table's .u8>`（§8） |

  **如果不写 `K31_NE` 和 `K31_HEAD`，引擎会去读取 EXL3（5bit、6bit）。** 只用 `base` 手工启动时，
  请加上 `K31_NE=bf16 K31_HEAD=bf16`。
- Pendant 节点：`pexd --pex <p> --map <map> --dir <expert part>/pex --mmax <M> --link dev:ip:port`。混合时再加上
  `K31_PEX_DIR2=<MXFP4 part>/pex` 和 `K31_XMIX`，使用放置时再加上 `K31_PEX_DIR3=<placement>/pex`。

## 3. 文件的通用约定

部件的文件是 safetensors（开头 8 字节为 little endian 的头部长度，接着是 JSON 头部，然后是数据）。

**引擎的要求**：

- 引擎只打开固定名称的 **索引**（`index.*.json`）。沿着索引的 `weight_map`（`{tensor name: path from the engine root}`）
  查找张量。索引中 `weight_map` 以外的字段，以及 safetensors 的 `__metadata__`，引擎都不读取。
- 把张量放在哪个文件中、子文件夹中的文件名，都可以自由决定（只要索引指向它即可）。但 Pendant 的
  文件名是固定的（§6、§7）。
- 引擎只检查名称、dtype、形状。不检查 sha256。也不检查 rank，所以 **即使是其他 rank 的文件，只要形状一致就会不加提示地
  读取**。
- 数据放到 GPU 上时，保持各张量“距数据部分开头的位置”除以 256 的余数不变。因此，张量的位置
  （`data_offsets[0]`）必须是以下数的倍数：EXL3 的 `trellis`、`suh`、`svh` 为 4，MXFP4 的 expert 为 16，DSA 索引的
  矩阵（`indexer.wk` 在 `base` 中）为 16。工具把 EXL3、MXFP4、DSA 放在 64 或 256 的倍数位置上。手工制作时也建议使用 256 的倍数。
- 不读取头部超过 1 GiB 的文件。在这种情况下，以及头部中途被截断、张量的条目中缺少 `dtype`、`shape`、
  `data_offsets` 时，**可能会不输出任何信息就退出**。

**工具的约定**（引擎不检查）：数据部分从文件中 4096 的倍数位置开始（DSA、`ne5`、`head6`、expert 的文件。
`ne-even`、`latup-all` 只把头部填充到 8 的倍数，`latup-bf16` 为 64），在 `__metadata__` 中写入标记，附加的 `.sha256`
文件，`.sha256.json`。

## 4. non-expert 部件

### 4.1 `base`（non-expert BF16，原样）

TP 节点 rank t 上 `base/` 的内容：

| 路径 | 内容 |
|---|---|
| `ne-even/ne.tp<t>.p00..p03.safetensors` | non-expert 全部张量（2,580 个）中 rank t 的份额 |
| `index.tp<t>.even.json` | 其索引（`weight_map` 中 2,580 个） |
| `dsa/dsa-indexer.tp<t>.safetensors`、`index.tp<t>.dsa.json` | DSA（§4.2） |
| `latup-bf16/latup.tp0..7.safetensors`、`index.latup.bf16.json` | 全部 rank 份额的 latent up（§4.3） |
| `model/` | 原模型顶层中不以 `model-` 开头的文件（`config.json`、`tiktoken.model`、`encoding_k3.py`、`model.safetensors.index.json` 等）。由前端读取 |

从原模型 `model.safetensors.index.json` 的 `weight_map` 中，取出以 `language_model.` 开头且不含 `.block_sparse_moe.experts.` 的
键（2,580 个），逐个按以下规则切分。名称和 dtype 保持原样，切出部分的字节按 C 顺序排列。

| 张量（层内的张量为 `layers.<L>.` 之后的部分） | 原形状 | rank t 的份额 |
|---|---|---|
| `model.embed_tokens.weight`、`lm_head.weight` | [163840, 7168] | 从第 20480t 行起 20,480 行 |
| 归一化（`input_layernorm`、`post_attention_layernorm`、`*_res_norm`、`*_res_proj`、`model.norm`、`model.output_attn_res_{norm,proj}`） | — | 全部 |
| KDA `self_attn.{q,k,v,g}_proj.weight` | [12288, 7168] | 从第 1536t 行起 1,536 行 |
| KDA `self_attn.f_b_proj.weight` | [12288, 128] | 从第 1536t 行起 1,536 行 |
| KDA `self_attn.b_proj.weight` | [96, 7168] | 从第 12t 行起 12 行 |
| KDA `self_attn.{q,k,v}_conv1d.weight` | [12288, 1, 4] | 从第 1536t 行起 1,536 行 |
| KDA `self_attn.o_proj.weight` | [7168, 12288] | 从第 1536t 列起 1,536 列 |
| KDA `self_attn.dt_bias` | [12288] | 从第 1536t 个起 1,536 个 |
| KDA `self_attn.f_a_proj.weight`、`self_attn.A_log`、`self_attn.o_norm.weight` | — | 全部（`A_log` 是由 96 个头的值和 32 个 0 组成的 [128]。引擎自己取出所负责的 12 个头） |
| MLA `self_attn.q_a_proj.weight`、`q_a_layernorm`、`kv_a_proj_with_mqa`、`kv_a_layernorm` | — | 全部 |
| MLA `self_attn.q_b_proj.weight` | [18432, 1536] | 从第 2304t 行起 2,304 行（12 个头 × 192） |
| MLA `self_attn.kv_b_proj.weight` | [24576, 512] | 从第 3072t 行起 3,072 行（12 个头 × 256） |
| MLA `self_attn.{g,o}_proj.weight` | 与 KDA 相同 | 与 KDA 相同 |
| MLA `self_attn.indexer.wq_b.weight` | [4096, 1536] | 从第 512t 行起 512 行（会被 §4.2 的 DSA 文件替换为全部） |
| MLA `self_attn.indexer.weights_proj.weight` | [32, 7168] | 从第 4t 行起 4 行（同上） |
| MLA `self_attn.indexer.wk.weight`、`indexer.k_norm.{weight,bias}` | — | 全部 |
| MoE `block_sparse_moe.gate.weight`（router） | [896, 7168] | 从第 112t 行起 112 行 |
| MoE `block_sparse_moe.gate.e_score_correction_bias`、`routed_expert_norm.weight` | — | 全部 |
| MoE `block_sparse_moe.routed_expert_down_proj.weight`（latent down） | [3584, 7168] | 从第 448t 行起 448 行 |
| MoE `block_sparse_moe.routed_expert_up_proj.weight`（latent up） | [7168, 3584] | 从第 896t 行起 896 行 |
| MoE `block_sparse_moe.shared_experts.{gate,up}_proj.weight` | [6144, 7168] | 从第 768t 行起 768 行 |
| MoE `block_sparse_moe.shared_experts.down_proj.weight` | [7168, 6144] | 从第 768t 列起 768 列 |
| 层 0 `mlp.{gate,up}_proj.weight` | [33792, 7168] | 从第 4224t 行起 4,224 行 |
| 层 0 `mlp.down_proj.weight` | [7168, 33792] | 从第 4224t 列起 4,224 列 |

- 工具（`tp8_reslice.py` 的 `ne_rule`）遇到此表中没有的名称时会停止。
- 文件每 4 GB 分为一个（`p00`〜`p03`）。头部用空格填充到 8 的倍数，数据紧密排列。`__metadata__` 为
  `{tp_rank, tp_world: 8, latent_split: "even", format: "pt", note}`。
- 索引 `index.tp<t>.even.json` = `{"metadata": {…}, "weight_map": {key: "ne-even/<file>"}}`。

### 4.2 DSA（`base/dsa/`）

长上下文的索引（DSA）在每个 rank 上都使用全部 32 个索引头。因此，要放置一个文件，把 24 个 MLA 层的 `self_attn.indexer.wq_b.weight`
[4096, 1536] 和 `self_attn.indexer.weights_proj.weight` [32, 7168]（BF16，共 48 个）按原样全部放入。

- `dsa/dsa-indexer.tp<t>.safetensors`：按层的顺序存放 wq_b、weights_proj。各张量的位置为 256 的倍数，数据部分从文件的 4096 处开始。
  `__metadata__` 中不写 rank，所以 **即使文件名带有 `tp<t>`，所有 rank 上的字节也相同**。
- `index.tp<t>.dsa.json` = `{"metadata": {…}, "weight_map": {48 keys: "dsa/dsa-indexer.tp<t>.safetensors"}}`。
- 在上下文超过 2,048 的设置下（通常的启动都是如此），引擎从 `base` 的索引中去掉这 48 个，用此文件中的全部张量替换。
  如果没有此文件，会以 `model: cannot read <engine root>/index.tp<r>.dsa.json` 停止。

### 4.3 全部 rank 份额的 latent up（`base/latup-bf16/`、`ne5/latup-all/`）

在长 prompt 的读入（序列并行）中，各 rank 对自己负责的行乘以完整的 latent up。因此，把 8 个 rank 份额的 latent up 放到
所有 rank 上。所有 rank 上的文件都相同。

- BF16（`base`）：在 `latup-bf16/latup.tp<s>.safetensors`（s = 0..7）中，放入 rank s 的 92 层 `…routed_expert_up_proj.weight` [896, 3584]
  BF16，名称后加 `@tp<s>`（数据部分从 64 的倍数开始）。索引 `index.latup.bf16.json` =
  `{"metadata": {…}, "weight_map": {"<key>@tp<s>": "latup-bf16/latup.tp<s>.safetensors"}}`。
- EXL3 5bit（`ne5`）：在 `latup-all/latup.tp<s>.safetensors` 中，放入 rank s 的 `…routed_expert_up_proj.{trellis,suh,svh}`（不含 `mcg`），
  名称后加 `@tp<s>`。索引为 `index.latup.json`。
- 没有也能启动（读入会走较慢的路径）。但是，**如果有的 rank 有、有的 rank 没有，就无法启动**
  （`eng_init: the ranks differ in their latent-up slices of all ranks`）。

### 4.4 `ne5`（non-expert EXL3 5bit）

源权重为 `source/ne-exl3-v3/ne-exl3-K5-L00..92.safetensors`（93 个。exllamav3 1.6.6，codebook mcg）。1 个矩阵由 4 个张量
组成（`<matrix>` = `language_model.model.layers.<L>.<module>`）。

| 张量 | dtype、形状 | 含义 |
|---|---|---|
| `<matrix>.trellis` | I16 [k/16, n/16, 16·K]（K = 5 时最后一维为 80） | 每个 16×16 tile 的编码 |
| `<matrix>.suh` | F16 [k] | 输入侧的符号与大小 |
| `<matrix>.svh` | F16 [n] | 输出侧的符号与大小 |
| `<matrix>.mcg` | I32 []（标量） | codebook 的标记。引擎不读取 |

W [k, n] = diag(suh) · H · Ŵ · H · diag(svh)（H 是由 128×128 的 Hadamard 矩阵排列成的分块对角矩阵）。

转为 EXL3 的矩阵有 880 个（引擎会检查这个数量）。

- 层 0：`self_attn.{q,k,v,g,o}_proj`、`mlp.{gate,up,down}_proj`
- KDA 层：`self_attn.{q,k,v,g,o}_proj` 和 MoE 的 5 个
- MLA 层：`self_attn.{q_b,g,o}_proj` 和 MoE 的 5 个（`q_a`、`kv_a`、`kv_b` 保持 `base` 中的 BF16）
- MoE 的 5 个：`block_sparse_moe.shared_experts.{gate,up,down}_proj`、`block_sparse_moe.routed_expert_{up,down}_proj`

切分方向与 §4.1 的表相同。不重新量化矩阵，只切出字节。

| §4.1 的切法 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| 行（输出）a 到 b | `[:, a/16 : b/16, :]` | 全部 | `[a : b]` | 原样 |
| 列（输入）a 到 b | `[a/16 : b/16, :, :]` | `[a : b]` | 全部 | 原样 |

- a 和 b 必须是 128 的倍数（以免拆开 Hadamard 块）。
- **只有 latent down 的切法不同**。448 不是 128 的倍数，所以 rank 0〜3 各 512 行，4〜7 各 384 行（起点为
  0, 512, 1024, 1536, 2048, 2432, 2816, 3200）。引擎根据 `K31_NE` 决定同样的划分方式（BF16 时每份 448）。
- 文件为 `ne-exl3-K5/ne-exl3-K5.tp<t>.p00..p02.safetensors`（超过 2 GB 后在层的分界处换到下一个文件），索引为 `index.tp<t>.exl3-K5.json`。
  对于索引中有 `<matrix>.trellis` 的矩阵，引擎不读取 `base` 中的 `<matrix>.weight`。
- `ne5` 中还包含 §4.3 的 `latup-all/` 和 `index.latup.json`。

### 4.5 `head6`（输出层 EXL3 6bit）

源权重为 `source/ne-exl3-v3/ne-exl3-K6-head.safetensors` 中的 `language_model.lm_head.{trellis,suh,svh,mcg}`（k = 7168，n = 163840）。按词表的
行切分：`trellis[:, 1280t : 1280t + 1280, :]`（[448, 1280, 96]），`svh[20480t : 20480t + 20480]`，`suh` 和 `mcg` 取全部。

- 文件为 `head-exl3-K6/head-exl3-K6.tp<t>.safetensors`，索引为 `index.tp<t>.head-K6.json`。
- 使用它时，引擎不读取 `base` 中的 `lm_head.weight`。DSpark 也使用同一个输出层。

### 4.6 `dspark`

把源权重的 5 个文件不切分、原样放到所有 TP 节点的 `dspark/dspark/` 中（文件夹有 2 层，因为挂载后的位置是
`/w/tp8/dspark`）。各 rank 在读取时切出自己的份额。引擎只读取 `config.json` 和 `model.safetensors`。

## 5. 映射（PEXMAP1）

规定哪些 expert 在 TP 上计算、哪些在哪台 Pendant 上计算的表。little endian，无填充。

| 位置 | 大小 | 内容 |
|---|---|---|
| 0 | 8 | `PEXMAP1\0`（第 8 个字节为 0） |
| 8 | 4 | int32 `n_pex`：Pendant 槽位的数量（1〜8） |
| 12 | 4 × n_pex | int32 `home[p]`：槽位 p 的 Pendant 所连接的 TP 的 rank（0〜7） |
| 12 + 4 × n_pex | 93 × 896 | int8 `owner[L][e]`（按 L = 0..92、e = 0..895 的顺序）：−1 = TP，p = 槽位 p 的 Pendant |

- 大小为 12 + 4 × n_pex + 83,328 字节（`standard-map.bin` 的 n_pex 为 8，共 83,372；`pendant4-map.bin` 的 n_pex 为 4，共 83,356）。
- 层 0 的行全部设为 −1（层 0 没有 expert）。
- **owner 为 −1（TP）的 expert 分成 8 份，由 8 个 rank 持有**。各 rank 负责中间宽度 3,072 中的 384（§6、§7 中的
  “切片”）。**Pendant 持有的 expert，8 个切片全部** 由该 Pendant 持有，并代替 8 个 rank 计算。
- expert 在节点内的排列顺序没有意义（引擎按名称查找，并为每层建立 896 项的表）。
- 软件包附带的映射：`standard-map.bin` 的 home 为 `[7, 6, 5, 2, 0, 1, 3, 4]`，每层 TP 384 个、各 Pendant 64 个。`pendant4-map.bin` 的
  home 为 `[7, 6, 5, 2]`，TP 529 个、各 Pendant 91〜92 个。

**分配 ID（aid）**：部件名称 `experts-<format>-<aid>` 中的 aid，是 **把 `n_pex`（4 字节）与全部 owner（83,328 字节）连接起来的
字节串的 sha256 的前 8 位**。不包含开头的标记和 home。

    aid = sha256(map[8:12] + map[12 + 4 * n_pex:]).hexdigest()[:8]     # standard-map → 58d9739e、pendant4-map → 957a2cfd

只有 home 不同的映射，aid 相同。工具会拒绝在同一个部件上制作它（要先删除之前的部件再制作）。

**谁检查什么**：

| 检查项 | 引擎、pexd | 工具 |
|---|---|---|
| 开头的标记 | 检查 | 检查 |
| n_pex 为 1〜8 | 检查 | 检查 |
| 文件大小恰好正确 | 不检查（只读取需要的部分） | 检查 |
| home 为 0〜7 | 检查 | 检查。还检查 **是否各不相同** |
| owner 为 −1〜n_pex−1 | 检查 | 检查（层 1〜92） |
| 每层都在 TP 上至少保留 1 个 | 不检查（但如果某层在某个 rank 上的 expert 为 0 个，会以 `model: L… moe_layer_init failed` 停止，混合时以 `… no expert on this rank` 停止） | 检查（`layer L keeps no expert on TP`） |
| 映射与部件是否匹配 | **不检查**（不匹配时只会以“missing tensor”停止） | 用记录中的 aid 核对 |

- 只有在 TP 8 时，引擎才能使用 Pendant。各 rank 负责满足 `home == its own rank` 的槽位，每个槽位都需要
  `K31_PEX_LINK` 中的一项（`p:dev:ip:port`）。
- 1 层的计算要等待最慢的 Pendant。不仅要让各 Pendant 的 expert 数量一致，还要避免常被调用的 expert 集中在 1 台
  上。

## 6. expert 部件：MXFP4（`experts-mxfp4-<aid>`）

### 源权重

原模型中的 `language_model.model.layers.<L>.block_sparse_moe.experts.<e>.{w1,w2,w3}.{weight_packed,weight_scale}`
（L = 1..92，e = 0..895，`mxfp4-pack-quantized`，每 32 个共用 1 个 scale）。

- 形状：w1、w3 为 [N 3072][K 3584]，w2 为 [3584][3072]。
- `weight_packed` U8 [N][K/2]：每行的第 b 个字节中存放输入 2b（低 4 位）和 2b+1（高位）。4 位 = 符号位 << 3 | 值的编号，
  编号 0〜7 → {0, 0.5, 1, 1.5, 2, 3, 4, 6}。
- `weight_scale` U8 [N][K/32]：输入 32j〜32j+31 乘以 2^(s − 127)。
- 1 个 expert = 3 × (N·K/2 + N·K/32) = 17,547,264 字节。

**scale 的规则（引擎的要求）**：引擎的解码在 s = 2〜252 时是精确的。s = 0 的组在原始计算中也会变成 0，所以
改写为“0（保留符号）、s = 127”（对 `weight_packed` 中该组的 16 个字节执行 `& 0x88`）。如果有 s 为 1 或 253〜255 的
组，就无法制作（原模型中没有）。

### TP 8 的切片

| 矩阵 | 切片 t（t = 0..7） | 切片的形状 [N][K] |
|---|---|---|
| w1、w3（按输出划分） | `weight_packed` 和 `weight_scale` 从第 384t 行起 384 行 | [384][3584] |
| w2（按输入划分） | `weight_packed` 从第 192t 列起 192 列，`weight_scale` 从第 12t 列起 12 列 | [3584][384] |

### MX4T 的排列（切片内的字节顺序）

把切片 [N][K] 重新排列为 272 字节的块 [K/32][N/16]。块 (j, c) 对应输出 16c〜16c+15、输入 32j〜32j+31。
块的位置为 `(j × (N/16) + c) × 272`。

- 字节 0〜127 为 tile 0（输入 32j〜32j+15），128〜255 为 tile 1（输入 32j+16〜32j+31）。1 个 tile = 32 个 lane × 4 字节。
  在 lane = 4g + u（g = 0..7，u = 0..3）的字节 bp = 2w + h（w = 0..1，h = 0..1）处，放置输出 16c + g + 8h 的、含有输入（tile 的起点）+ 2u + 8w 及
  其下一个输入的原始字节。
- 字节 256〜271 为 scale。字节 256 + 2g + h = 输出 16c + g + 8h 在组 j 中的 scale。
- 用 numpy 表示（`wp` = 切片的 `weight_packed` [N][K/2]，`sc` = 切片的 `weight_scale` [N][K/32]，`nt = N/16`，`nk = K/32`）：

      a = wp.reshape(nt, 2, 8, nk, 2, 2, 4).transpose(3, 0, 4, 2, 6, 5, 1).reshape(nk, nt, 256)
      s = sc.reshape(nt, 2, 8, nk).transpose(3, 0, 2, 1).reshape(nk, nt, 16)
      mx4t = np.concatenate([a, s], axis=2).reshape(-1)

- 每个矩阵的切片都是 **731,136 字节**（112 × 24 × 272。与原始字节数相同）。张量为 U8 [731136]，位置为 16 的倍数
  （引擎的要求）。

### 文件

| 持有的节点 | 路径（部件内） | 张量名称 | 内容 |
|---|---|---|---|
| TP rank t（owner −1） | `expertsmx/L<LL>/src<Q>.safetensors`（Q = e % 8） | `…experts.<e>.<w>.mx4` | rank t 的切片 |
| Pendant 槽位 p | `pex/p<p>/L<LL>.q<Q>.safetensors`（Q = e % 8） | `…experts.<e>.<w>.mx4@tp<s>`（s = 0..7） | 全部 8 个切片 |

- `<LL>` 为 2 位数的层号（`L01`〜`L92`）。`<w>` 为 `w1`、`w2`、`w3`。文件内按 expert 编号、w1、w2、w3、（Pendant 还要按）s 的顺序排列。
- 对于没有要持有的 expert 的组合，不创建文件。
- **Pendant 的文件名是固定的**（pexd 查找全部 `L<LL>.q<i>`，按 `@tp<s>` 的名称收集）。对引擎来说，TP 的文件名
  只要索引指向它就可以自由决定。但如果使用工具的 `mx4_pack.py index`，就要放在 `expertsmx/L<LL>/src*.safetensors`，
  并使数据部分位于 4096 的倍数、张量位于 64 的倍数。
- 工具的约定：数据部分从 4096 的倍数开始，张量紧密排列，每个 731,136 字节。`__metadata__` = `{"format": "mx4t", "layer", "source",
  "tp_rank" or "pex", "experts"}`（值全部为字符串）。每个文件附带 `<file>.sha256`。第 1 行为
  `# mx4t layer L source Q: scale-0 groups rewritten in this layer N`（N 为该层、该 Q 整体的数量），从第 2 行起为“把 s = 0 改写
  之后的 `weight_packed` 切片与 `weight_scale` 切片连接起来的数据的 sha256、2 个空格、名称”。
- TP rank t 的索引 `index.tp<t>.mx4.json` = `{"metadata": {"format": "mx4t", "layers": "1-92", "rank": t, "keys": …, "map": …},
  "weight_map": {name: "expertsmx/L<LL>/src<Q>.safetensors"}}`。必须包含映射中 TP 上 expert 的全部 w1、w2、w3，且不含任何
  Pendant 的 expert。
- 把映射作为 `map.bin` 放在部件中（所有 TP 节点和所用的 Pendant 节点）。

## 7. expert 部件：EXL3 3bit（`experts-exl3-3-<aid>`）

### 源权重

`source/exl3-3-v3/experts-L<LL>.rank<R>.safetensors`：层 L 中编号满足 e % 8 == R 的 112 个 expert 的未切分矩阵
（`experts-L<LL>.rank<R>.json` 是量化的记录，切分时不读取）。1 个 expert 的 1 个矩阵由 4 个张量组成（与 §4.4 相同）：

| 矩阵 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1、w3 | I16 [224, 192, 48] | F16 [3584] | F16 [3072] | I32 [] |
| w2 | I16 [192, 224, 48] | F16 [3072] | F16 [3584] | I32 [] |

### TP 8 的切片（tile 保持完整。不重新量化）

| 矩阵 | `trellis` | `suh` | `svh` | `mcg` |
|---|---|---|---|---|
| w1、w3（按输出划分） | `[:, 24t : 24t + 24, :]` → [224, 24, 48] | 全部 | `[384t : 384t + 384]` | 原样 |
| w2（按输入划分） | `[24t : 24t + 24, :, :]` → [24, 224, 48] | `[384t : 384t + 384]` | 全部 | 原样 |

1 个切片 = 3 × (516,096 + 7,168 + 768 + 4) = 1,572,108 字节。

### 文件

| 持有的节点 | 路径（部件内） | 内容 |
|---|---|---|
| TP rank t | `experts3/L<LL>/src<R>.safetensors`（R = e % 8） | rank t 的切片。名称保持原样（不加标记） |
| Pendant 槽位 p | `pex/p<p>/L<LL>.s<t>.safetensors`（t = 0..7） | 该层所持有的全部 expert 的切片 t。名称保持原样 |

- **Pendant 的文件名是固定的**。在有所持 expert 的层中，8 个 `L<LL>.s0..s7` 全部都需要。
- 在 1 个（层、节点）中，K（位数）只能有 1 种。引擎可以读取 K = 2〜4。
- 位置：引擎要求 `trellis`、`suh`、`svh` 位于 4 的倍数。工具把它们放在 64 的倍数上，并把 `mcg` 以 4 的倍数紧密排在最后。
  数据部分从 4096 的倍数开始。`__metadata__` = `{"format": "exl3", "K", "layer", "source", "tp_rank", "experts"}`（Pendant 为 `"pex", "slice",
  "experts"`。值全部为字符串）。如果使用工具的 `x3_pack.py index`，就要放在 `experts<K>/L<LL>/src*.safetensors`，并使数据部分位于 4096 的倍数、
  `trellis`、`suh`、`svh` 位于 64 的倍数、`mcg` 位于 4 的倍数。
- TP rank t 的索引 `index.tp<t>.x3.json` = `{"metadata": {"format": "exl3", "K": 3, "layers", "rank", "keys", "map"},
  "weight_map": {name: "experts3/L<LL>/src<R>.safetensors"}}`。工具的 index 要求 `mcg` 也存在（引擎不读取）。
- 把映射作为 `map.bin` 放置，与 §6 相同。

## 8. 3/4 bit 混合

这是 12 台时推荐的配置。把同一映射的 EXL3 3bit 部件和 MXFP4 部件 **两者都完整地** 放在各节点上，对每个 expert 只读取
其中一种。

### 分配表（`weights/mixes/<name>.u8` 和 `.json`、`.usage`）

启动器会读取 `weights/mixes/` 以及面板保存的 `panel/mixes/` 两处。

- `.u8`：83,328 字节 = u8 [93][896]（位置 L × 896 + e）。1 = 以 MXFP4 读取，0 = 以 EXL3 3bit 读取。层 0 全部为 0。这是
  与映射无关的字节串（在哪里计算，由所用的映射或放置决定）。
- `.json`：`{"schema": 1, "name", "kind": "mix", "base": <EXL3 3bit part>, "mx": <MXFP4 part>, "aid", "n_mx", "sha256": <sha256 of the .u8>,
  "extra_bytes_an_expert", "nodes": {"tp": {"mx", "extra_bytes", "extra_bytes_a_rank"}, "p0": {"mx", "extra_bytes"}, …}, "layers_mixed",
  "source": {…}, "usage_share"?, "placement"?: <placement name>}`。名称默认为 `mix-<n_mx>-<first 8 digits of the sha256>`。
  `extra_bytes_an_expert` 是根据 2 个部件记录中的总字节数算出的每个 expert 的增加量（软件包附带的为 4,959,502。其中也包含文件头和
  填充，所以与下文只算张量的 4,970,400 略有差别），在工具
  与上限比较时、以及面板计算新分配表的字节数时使用。手工书写时也请写入。
- 启动器检查的内容：`kind`、名称、大小、0/1、层 0、sha256。此外还检查：`base` 是所选的 expert 部件且为 EXL3 3bit，
  `mx` 是 `verified` 的 MXFP4 部件，aid 相同，以及与放置的配对（§9）。
- `.usage`：选出该分配表所用的次数（格式为下文的学习数据）。
- 软件包附带的分配表中，TP 14,664 个 + Pendant 各 632 个 = 17,192 个为 MXFP4（增加量为 TP 每个 rank 9.1 GB、Pendant 每台 3.14 GB，
  超过下文工具的默认上限）。

**内存估算**：改为 MXFP4 后，每个 expert 增加 17,547,264 − 12,576,864 = 4,970,400 字节。TP 的 expert 分到 8 个 rank 上，
所以每个 rank 增加 4,970,400 × (TP 上改为 MXFP4 的数量) / 8。Pendant 为 4,970,400 × (该 Pendant 上改为 MXFP4 的数量)。
工具的默认上限为 TP 每个 rank 8.7 GB、Pendant 每台 3.0 GB。

**启动时**：引擎以 `K31_X3=1`（全部层）和 `K31_XMIX=<.u8>` 运行，对每个 expert 只读取所选格式的张量
（MXFP4 来自 `index.tp<r>.mx4.json`，EXL3 来自 `index.tp<r>.x3.json`）。Pendant 在全部为 EXL3 的层读取 `L<LL>.s<t>`，在全部为
MXFP4 的层读取 `L<LL>.q<i>`，在混合的层按名称逐个读取（MXFP4 来自 `K31_PEX_DIR2` 的部件）。

**运行中的替换**（面板的 [ BITS ]）：在同一台节点内，组成“把 EXL3 的 expert u 改为 MXFP4、把 MXFP4 的 expert d 改为 EXL3”的配对，
把 u 的 MXFP4 字节写到 d 的 MXFP4 位置，把 d 的 EXL3 字节写到 u 的 EXL3 位置，然后交换表项。由于不新分配内存，
**每台节点的 MXFP4 数量不变**。新的字节从该节点的部件文件中读取，所以 **两个部件都必须留在
节点上**。如果某个（层、节点）只有其中一种格式，那里就无法替换。

### 搭配（`weights/combos/<id>.json`）

`id = "combo-" + sha256("<EXL3 3bit part>|<MXFP4 part>")[:8]`。字段：`schema`、`id`、`kind: "combo"`、`label`（1〜64 个字符，
1 行）、`base`、`mx`、`aid`、`map_src`、`n_pex`、`first`（第一个分配表）、`first_how`、`made_unix`。要求 2 个部件均为 `verified`，
且 aid 相同。

### 学习数据（`panel/usage/<name>.json`，格式 `k31-usage`）

    {"format": "k31-usage", "version": 1, "name": …, "kind": "seed" | "set" | "learn", "saved_unix": …, "mix": …,
     "layers": [1, 92], "experts": 896, "rows": {"decode": …, "prompt": …},
     "total": {"decode": <base64 of u64 LE [92 × 896]>, "prompt": <the same>}}

- 位置为 (L − 1) × 896 + e。`decode` 是对每个经过验证后保留下来的 decode 行（没猜中的草稿不计）所选的 expert 加 1，`prompt` 是 prompt 读入时的次数。1 层的
  合计为 16 × 行数。
- `kind`：`seed` 为软件包附带，`set` 为分配表的 `.usage`，`learn` 为面板的“Save learning data”（学習データ保存）。Version 20261205-fa872365 之前的版本，每次停止时还会写入 `run`。
- 选择分配表时的分数为 0.7 × decode + 0.3 × prompt。选法因工具而异。
  - `k31_mix.py select`、制作搭配时：按分数从高到低改为 MXFP4，直到达到每台节点的上限（字节）。分数为 0 的不选。
  - 面板的“Expert optimization”（expert 优化），以及放置的第一个分配表：按分数从高到低，选出与当前分配表相同的每台节点数量。不足的部分
    先用当前分配表中的 expert 补足，再按编号顺序补足（分数为 0 的也会被选入）。
  - 运行中替换时：此外，只有一种格式的（层、节点）不作改变，其他（层、节点）中两种格式都各保留 1 个以上。

## 9. 放置（`weights/placements/<name>.{json,map}`）

在映射的基础上，把 expert 在 TP 与 Pendant 之间移动后的结果。

- `.map` 是完整的映射（§5，n_pex 和 home 与原映射相同）。`.json` 中的 `map_sha256` 是它的 sha256，`aid` 是原部件的 aid
  （放置不是部件）。
- 规则：各 Pendant 每层的数量与原映射相同。只在 TP ↔ Pendant 之间移动（不从 Pendant 移到 Pendant）。在每一层中，
  如果 Pendant 的分数占比（“Pendant 占比”（Pendant 割合））低于目标，就把 TP 上分数最高的与 Pendant 上分数最低的交换；
  如果高于目标，则反过来，把 Pendant 上分数最高的与 TP 上分数最低的交换，在最接近目标处停止。原本就在 Pendant 上的
  expert 留在该 Pendant 上，从 TP 移来的 expert 按分数从高到低，放入分数合计较小的 Pendant。
- 各节点只在 `weights/placements/<name>/` 中放置移动过的 expert 的切片。TP rank t：`place/L<LL>.p<p>.safetensors`
  （从 Pendant p 移来的 expert 的切片 t。EXL3 使用原名称，MXFP4 为 `….mx4`），从部件的索引中去掉移到 Pendant 的项、再加上 `place/…`
  后的 `index.tp<t>.x3.json`、`.mx4.json`，`map.bin`，`PLACE.json`（最后写入。表示“此节点已持有”的标记）。Pendant p：
  `pex/p<p>/L<LL>.s<t>.safetensors` 和 `L<LL>.q<t>.safetensors`（这里的 t 是 TP 切片的编号，与 §6 的 Q
  含义不同。pexd 会打开所有 `L<LL>.q*` 并按名称收集，所以编号的含义无关紧要），`map.bin`，`PLACE.json`。
- 启动时，放置的 `map.bin` 代替部件的映射，TP 读取放置的索引和 `place/`，Pendant 读取 `K31_PEX_DIR3`。
- 放置只能与该放置的分配表（`.json` 中的 `placement` 为该放置的名称）配对启动。反过来，带有 `placement` 的分配表，
  没有该放置就不能使用。`k31_mix.py import` 没有指定放置的参数，所以手工制作放置用的分配表时，要在 `.json` 中
  补写 `"placement"`。放置也从 `weights/placements/` 以及面板保存的 `panel/placements/` 两处读取。

## 10. 启动时的检查与错误信息

启动之前，脚本（`k31ctl.sh`）会以下列信息停止（混合中 MXFP4 部件的行，开头带有 `MIX `）。

- `FAILED the part X is not there` / `… is <state>` / `rank r is on …`（没有记录、未校验、节点不同）
- `FAILED <part>: slot p is on <node> (cabled to …), its home rank r is <node>`（Pendant 节点与映射的 home 不符）
- `NODE <id> ng <part>: N files missing or of another size`

引擎（各 rank）遇到索引和文件的错误（`cannot read`、`bad json`、`st_open`、`not in`）时，输出那 1 行后停止。读入
之后的检查（下表中从 `missing tensor` 开始的各项）会全部输出之后以 `[rank r] model: N errors` 停止，之后的准备阶段错误以
`[rank r] eng_init failed` 停止。**头部损坏时，可能什么都不输出就退出**（§3）。

| 错误 | 含义 |
|---|---|
| `model: cannot read <engine root>/<index>` | 没有索引。忘记写 `K31_NE`、`K31_HEAD` 而缺少 `index.tp<r>.exl3-K5.json`、`index.tp<r>.head-K6.json`，或缺少 DSA 的 `index.tp<r>.dsa.json`，也是这个错误 |
| `model: bad json <path>` | 索引的 JSON 损坏 |
| `st_open: cannot open …` / `st_open: bad header …` | 没有文件、头部损坏 |
| `model: <name> not in <path>` | 索引指向的文件中没有该名称 |
| `model: missing tensor <name>` | 需要的张量不在任何索引中（映射与部件不匹配时也是这个错误） |
| `model: <name> dtype X, want …` / `dim0 … want …` / `dim1 …` | dtype 或形状不对 |
| `model: <name> trellis shape/dtype unexpected (want [k/16,n/16,16K])` | EXL3 的形状不对 |
| `model: L… e… <w> shape …x… K…` | TP 上 EXL3 expert 的形状、K 不对 |
| `model: <name>: want U8 [731136], 16-byte aligned` | MXFP4 expert 的大小或位置不对 |
| `model: expected 880 EXL3 non-expert matrices` | `ne5` 的矩阵数量不对 |
| `model: K6 head missing` / `model: no head weights` | head-K6 的索引中没有输出层、任何格式下都没有输出层 |
| `model: L… matrix slot … has neither BF16 nor EXL3 weights` | non-expert 的矩阵两种格式都没有 |
| `model: L… indexer weights not 16-byte aligned` | DSA 索引矩阵（`wk` 在 `base` 中）的位置 |
| `model: <name> (<dtype>, N dims) cannot be held as P12` | 在 `K31_NE_P12=1`（BF16 时启动器的默认设置）下无法读取的张量 |
| `layer … latent-up slice of rank … missing in index.latup.json` | EXL3 的全部 rank 份额的 latent up 缺少一部分 |
| `layer … BF16 latent-up slice of rank … missing in index.latup.bf16.json` / `… P12 latent-up slice of rank … missing …` | BF16 的全部 rank 份额的 latent up 缺少一部分 |
| `eng_init: the ranks differ in their latent-up slices of all ranks …` | latent up 在有的 rank 上有、有的 rank 上没有 |
| `model: L… moe_layer_init failed` | 在 EXL3 的层中，某个 rank 的 expert 为 0 个、层内混有不同的 K、或 `trellis`、`suh`、`svh` 的位置不是 4 的倍数 |
| `model: L… moe_layer_init_mx4 failed` / `… moe_layer_init_mix failed` | MXFP4 的层、混合的层无法完成准备 |
| `model: L… (K31_XMIX): no expert on this rank` | 在混合的层中，某个 rank 的 expert 为 0 个 |

pexd（Pendant）：

| 错误 | 含义 |
|---|---|
| `pex: …: L… expert … <w> slice … missing` | 应持有的 MXFP4 expert 的切片缺失（混合时末尾带 `(MXFP4)`） |
| `pex: <file>: expert e <w> missing` | 应持有的 EXL3 expert 缺失 |
| `pex: <file>: expert e <w> shape …x… K…` | EXL3 expert 的形状不对、混有不同的 K |
| `layer … has neither L<LL>.s0… nor L<LL>.q<Q>…` | 没有该层的文件 |
| `pex: …: misaligned` | EXL3 张量的位置不是 4 的倍数 |
| `unexpected (dtype, size, alignment or a second copy)` | MXFP4 张量的大小、位置、重复 |

读取完成后，pexd 输出 `pexd <p>: <n> experts in <m> layers, <x> GB of slices loaded in <s> s, device free <f> GB`。

## 11. 手工制作的步骤

### (a) non-expert 部件（8 个 rank）

    ORIG = source/original/Kimi-K3.1-Pro ; NE = source/ne-exl3-v3 ; DSP = source/dspark/Kimi-K3.1-Pro-DSpark
    for t in 0..7:                                 # t = roles.tp_nodes 的顺序（head 为 0）
      P = <rank t 节点的根目录>/weights/parts
      # base
      for key in ORIG 的 weight_map（以 "language_model." 开头且不含 ".block_sparse_moe.experts." 的 2,580 个）:
          x = 该张量（保持 dtype）
          把按 §4.1 的表切分后的 x 以原名称写入 P/base/ne-even/*.safetensors
      P/base/index.tp{t}.even.json = {"weight_map": {key: "ne-even/<文件>"}}
      P/base/dsa/dsa-indexer.tp{t}.safetensors = 24 个 MLA 层的 indexer.wq_b 和 indexer.weights_proj（不切分）  # §4.2
      P/base/index.tp{t}.dsa.json
      for s in 0..7: P/base/latup-bf16/latup.tp{s}.safetensors = rank s 的 latent up（92 层），名称为 "<key>@tp{s}"  # §4.3
      P/base/index.latup.bf16.json
      ORIG 顶层中不以 "model-" 开头的文件 → P/base/model/
      # ne5（使用 EXL3 5bit 时）
      for NE/ne-exl3-K5-L00..92.safetensors 中的每个矩阵: 按 §4.4 的表切分（a、b 为 128 的倍数，latent down 为 512/384）
      P/ne5/ne-exl3-K5/*.safetensors、P/ne5/index.tp{t}.exl3-K5.json
      P/ne5/latup-all/latup.tp{0..7}.safetensors、P/ne5/index.latup.json
      # head6（使用 EXL3 6bit 时）
      P/head6/head-exl3-K6/head-exl3-K6.tp{t}.safetensors、P/head6/index.tp{t}.head-K6.json   # §4.5
      # dspark
      DSP 的 5 个文件 → P/dspark/dspark/

### (b) expert 部件（基于某个映射）

    n, home, owner = 读取映射（§5）; aid = sha256(map[8:12] + map[12+4n:])[:8]
    for L in 1..92, e in 0..895:
      o = owner[L][e]
      MXFP4: for w in w1, w2, w3:
          wp, sc = weight_packed, weight_scale（改写 scale 为 0 的组，如有 1、253〜255 则停止）    # §6
          for t in 0..7: blob = mx4t(切片 t)                                                          # 731,136 字节
            o == -1 → rank t 的节点: experts-mxfp4-<aid>/expertsmx/L{L:02}/src{e%8}.safetensors 中的 "…experts.{e}.{w}.mx4"
            o == p  → 槽位 p 的 Pendant: experts-mxfp4-<aid>/pex/p{p}/L{L:02}.q{e%8}.safetensors 中的 "…experts.{e}.{w}.mx4@tp{t}"
      EXL3 3bit: experts-L{L:02}.rank{e%8}.safetensors 中 w1、w2、w3 的 trellis、suh、svh、mcg
          for t in 0..7: 按 §7 的表切出切片 t
            o == -1 → rank t: experts-exl3-3-<aid>/experts3/L{L:02}/src{e%8}.safetensors（名称不变）
            o == p  → Pendant p: experts-exl3-3-<aid>/pex/p{p}/L{L:02}.s{t}.safetensors（名称不变）
    各 rank t 的索引: index.tp{t}.mx4.json / index.tp{t}.x3.json
    把映射作为 <部件>/map.bin 放到所有 TP 节点和所用的 Pendant 节点上

- 工具中的 `mx4_pack.py` 和 `x3_pack.py` 不依赖其他工具，可以单独运行（Python 3。`mx4_pack.py` 还需要 numpy）。
  - `index` 也可以用于手工制作的文件。文件的存放位置和张量位置的条件，见 §6、§7 中“如果使用工具的 `index`”的部分。
  - `check` 需要工具输出的格式。`mx4_pack.py check` 读取各文件的 `.sha256`，`x3_pack.py check` 读取 EXL3 源权重（`--src`）和
    pack 输出的目录结构（`tp<t>/experts<K>/…`、`pex/p<p>/…`、`.sha256.json`），所以不能用于手工制作的文件或已分发到各节点的部件。
    手工制作的文件，按 §10 启动来确认。

### (c) 新的映射（例如 6 台 Pendant）

1. 在 `topology.yaml` 中写入 6 台 Pendant，让各自的 `link.peer` 指向不同的 TP 节点（每条线缆 1 台）。home 为对应的 rank
   （例如 `[7, 6, 5, 2, 0, 1]`）。
2. 按层决定交给 Pendant 的 expert。
   - 每层都在 TP 上至少保留 1 个，层 0 全部设为 −1。
   - 让各 Pendant 的数量一致，并避免常被调用的 expert 集中在 1 台上。
   - 被调用的次数可以使用学习数据（§8）。
3. 估算内存（只算 expert 的部分）。
   - B = 1 个 expert 的字节数。EXL3 3bit 为 12,576,864，MXFP4 为 17,547,264。
   - Pendant 每台 = 92 × (每层持有的数量) × B。
   - TP 每个 rank = 92 × (每层在 TP 上的数量) × B / 8。
   - 实际运行的参考（作者的集群）：
     - Pendant 每台每层 91〜92 个 EXL3 3bit 时约 106.3 GB（混合时 +3 GB，启动后空闲约 5 GB）。
     - TP 每个 rank 每层 529 个 EXL3 3bit 时为 76.5 GB（混合时 +9 GB，使用 non-expert EXL3 5bit 和 KV 1.31M token 时空闲约 5 GB）。
4. 按 §5 的格式写出，放到 `source/maps/<name>.bin`。
   - 工具会把它登记为映射。可以用 `k31-weights make experts --map <name> --format …` 制作部件。
   - 新映射的 aid 会改变。之前映射的分配表、放置、搭配不能直接使用。
   - 分配表的 `.u8` 与映射无关，所以可以作为新搭配的分配表重新导入（`k31_mix.py import`）。

### (d) 手工制作分配表

- 制作 83,328 字节的 u8（[L][e]，1 = MXFP4，层 0 为 0）。
- 编写 `.json`：`kind: "mix"`，`name` = 文件名（不含扩展名），`base`、`mx` = 2 个部件，`aid` = 其 aid，`sha256` = `.u8` 的 sha256，
  `extra_bytes_an_expert`（§8）。用于放置时还要写 `placement`。也可以用 `k31_mix.py import --u8 <file> --base <EXL3 3bit part> --mx <MXFP4 part>`
  制作（不会加上 `placement`，需要时请补写）。
- 每台节点的内存按 §8 的公式估算。
- 如果要在运行中重新选择，每个（层、节点）中都要放入 MXFP4 和 EXL3 各 1 个以上。

### (e) 把手工制作的部件用于启动

启动器只使用有记录且为 `verified` 的部件。

1. 按 §2.3 的格式编写 head 上的 `weights/catalog/<part>.json`。
   - `state` 设为 `made`。
   - `placement` 按当前拓扑书写。
   - `nodes` 中写入各节点全部文件的 `[path in the part, size, sha256]`。
   - 如果是 expert 部件，还要写 `map` 和 `layers`。
2. 执行 `~/expertatlas/kimi31/bin/k31-weights verify <part>`。各节点重新读取文件并比较 sha256，全部一致就会变为 `verified`。
3. 在启动页面中选择。

作者没有在自己的集群上试过这个步骤。

## 12. 引擎做不到的事

- 在带 Pendant 的标准部件模式（`parts/`）下 TP 固定为 8（Pendant 最多 8 台，1 条线缆不可连 2 台 Pendant）。而在通用 `Slice-8` 模式（`s8_cache/`）下，同时支持 **8 台 TP8 单体** 与 **基于双半片 `Slice-8`（每个 rank 加载 `s(2r)` + `s(2r+1)`）的 4 台 TP4 单体**。
- 标准部件模式下 EXL3 的 K 为 2〜4（混合为 MXFP4 与某一种 K 的 EXL3 组合）。`Slice-8` 模式下支持 **`EXL3 K=1 / K=2 / K=3`** 与 **`ARQ 3-bit (R1) / 4-bit (Direct R2)` 同步伙伴池**（含 4 台 `TP4 1/2/3/4-bit` 全显存常驻与在线双遍解码竞技场）。
- MXFP4 的 scale 1、253〜255。
- 在运行中的 3/4 bit 替换中改变每台节点的 MXFP4 数量。在运行中把 expert 在 TP 与 Pendant 之间移动（面板的
  “expert 移动”（expert移動）），只能在全部为 MXFP4 时进行。
- 在放置中从 Pendant 移到 Pendant。n_pex 或 home 与映射不同的放置。
- 不检查映射与部件是否匹配。rank 不同的文件，只要形状一致也会读取。

## 13. 大小参考（每台）

| 部件 | TP 每台 | Pendant 每台 |
|---|---|---|
| `base` | 约 20.1 GB（non-expert 15.0，全部 rank 份额的 latent up 4.7，DSA 0.3，model/ 0.06） | — |
| `ne5` | 约 5.7 GB（rank 0〜3）/ 5.6 GB（4〜7） | — |
| `head6` | 0.11 GB | — |
| `dspark` | 4.96 GB | — |
| `experts-mxfp4-58d9739e`（standard-map） | 77.5 GB | 103.3 GB |
| `experts-exl3-3-957a2cfd`（pendant4-map） | 76.5 GB | 约 106.3 GB |
| `experts-mxfp4-957a2cfd`（pendant4-map。用于混合） | 106.8 GB | 约 148.2 GB |
| `vision`（`parts/vision/vision.safetensors`、`MoonViT + PatchMergerV2` 168 个 BF16 张量、64B 对齐） | `0.89 GB`（仅指定视觉编码节点 `TP Rank 1` 加载；其余 TP 节点为 `0 B`） | — |
| `s8_cache/`（8 台 TP8 单体 Slice-8） | `ne` 约 5.8 GB + `x3` 约 121 GB + `mx4` 约 27〜174 GB（或 `x2` 约 82 GB + `r1`/`r2` 约 7〜9 GB） | — |
| `s8_cache/`（4 台 TP4 单体双半片 Slice-8） | `1/2/3/4-bit` 全显存常驻时：每台显存常驻约 96.6 GB（`x1` + `x2` + `r1`/`r2` + `ne` + `dspark`） | — |
