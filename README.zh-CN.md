# Expert Atlas Kimi K3.1-Pro

[English](README.md) | [日本語](README.ja.md) | **简体中文**

在 NVIDIA DGX Spark（GB10，每台 128 GB 统一内存）上运行 Kimi K3.1-Pro（Moonshot AI：92 层，每层 896 个 expert，发布时
1.56 TB，含 27 层 MoonViT 视觉编码器）的软件包。支持使用原样（MXFP4）expert 的 **16 台**配置、使用 4 台 Pendant 的 **12 台**配置、
不使用 Pendant 的 **8 台（TP8 单体 · Slice-8）**配置，以及仅需 **4 台（TP4 单体 · 100 % VRAM 常驻 `1/2/3/4-bit` + 在线切换
高精度双遍 `Self-SpecTree` 解码）**配置，并原生内置无 PyTorch 依赖的 C++/CUDA 多模态 **Vision（`MoonViT` BF16）**。在 12 台
**3/4 bit 混合**（`EXL3-3 + MXFP4 21 %`）下，在外部基准 **方法 A**（[`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) 的 `8× B300` FP32 教师 logits）上回答 Top-1 一致率达 **`97.54 %`（KLD `0.00712`）**，
Prefill **`约 929 tok/s`**，Decode **`35.1–37.5 tok/s`**（`1.31M` KV）。软件包版本 **R4.1 · 20261223-faf10d48**。

软件包包含 Fiore-lab 编写的文件（`k31-20261223-faf10d48.files.tar.zst`）：推理引擎、Pendant 守护进程、OpenAI 兼容的 API
（前端）、面板（Expert Atlas）、启动器（launcher）、启动脚本和权重工具。软件包中的第三方部分只有面板的字体和结构化输出
（默认开启）的语法引擎 llguidance（MIT，`bin/libllguidance.so`，见“许可”）。安装时在 head 上组装镜像
`k31:20261223-faf10d48`；其下的运行时 k31-runtime:r4 在 head 上直接从各发布方的来源构建（NVIDIA 的 CUDA 基础镜像与 CUDA 软件源、
Ubuntu、PyPI）。软件包中也不含权重，权重从 Hugging Face 下载。

## 适合谁使用

这个引擎面向这样的人：能在 DGX Spark 集群上运行 Kimi K3.1-Pro，这件事本身对他有意义。适用面并不宽。

适合：

- 数据不能离开本地，需要在自己的机器上运行这个规模的模型；
- 用不上数据中心级的 GPU 服务器，但可以放 4 到 16 台 DGX Spark；
- 一个人或小团队使用长上下文（8 台及以上时 KV 最多 `1.31M` token）；
- 关心量化和分布式推理的方法及其实测结果（[benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md)）。

不适合：

- 用 API 就够了；
- 想同时给很多人提供服务：同时推理最多 8 路；
- 想在其他 GPU 上运行：本引擎只支持 GB10（DGX Spark）。

安装前请了解：

- **长输入需要等待。** 输入 128K token 时，到第一个 token 输出，8〜12 台约 2 分钟多，4 台约 4 分半到 5 分半
  （实测见 benchmarks/BENCHMARKS_ja.md 第 7.1 节）。后续轮次会复用 KV，所以很快。
- **内存余量很小。** 运行中每台的可用内存约 3〜5 GB；任何一台低于 2 GB（默认值）时，引擎会停止。
  不要在引擎的节点上运行其他占资源的任务。
- **一台停止，整个引擎就停止。** 因为所有节点分担同一个模型。
- **输出与原模型不完全相同。** 12 台及以下的配置对 expert 做了量化。接近程度见“配置”表和 benchmarks/。

## R4.1 新增内容（相对 20261223-e6082a60 [R4]）

- **引擎端无工具请求 XTML 控制 token logits 掩码（`K31_SV_F_NO_TOOLS`）**：
  - 对无工具请求（未传 `tools` 或 `tool_choice="none"`），直接在 `bin/k31` 内对特殊 token（`163584..163839`）的 logits 施加 XTML 结构状态掩码（兼容 CUDA Graph，覆盖单遍、双遍、SpecTree、多路批解码、贪婪与采样全部路径，**零吞吐开销**）。
  - 在采样阶段从概率上彻底杜绝 `response` 输出正文前提前闭合（4 token 空 `stop`）以及误采样 `<|open|>` 生成未请求调用块（如 `reasoning_effort: "none"` 下的 `reasoning_content` 伪工具调用或静默耗尽 `max_tokens`），并修复投机采样在概率下溢时可能误采纳目标概率为 0 的草稿的边界情况。
- **`STRUCTURED_AUTO=1` 默认开启与 `Reply` 解析器 / `finish_reason` 加固（`tools/k31_openai.py`, `tools/k31_launcher.py`, `tools/k31ctl.sh`）**：
  - 传入 `tools` 且 `tool_choice="auto"`（或省略）的请求现默认开启 `llguidance` 语法约束（`STRUCTURED_AUTO=1`），将调用严格限制在已声明的工具名与 JSON Schema 内。
  - 即使关闭语法约束，解析器也会过滤未声明或无名工具调用；因 `max_tokens` 截断的未闭合调用将被丢弃并返回 `finish_reason: "length"`，同时在日志中记录异常 XTML 诊断信息。
- **启动器 `LANES` 内存估算与 `EXL3 2-bit` vs ARQ `R1`/`R2` 兼容性校验（`tools/k31_launcher.py`, `host/arq.cpp`, [Issue #2](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues/2)）**：
  - 内存估算与自动提升名额计算现已计入并发路数 `LANES` 的增减（相对 `LANES=2` 基准：`LANES=1` 在 TP8 / TP4 分别释放 `0.55 / 0.85 GB/rank`，`LANES > 2` 按路累加状态与批解码缓冲）。
  - 在 `Check`/`Start` 启动前检查与引擎加载 `ARQ` 时校验 `EXL3 2-bit` 基础权重是否匹配 `fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit`，防止与不兼容的自制 2-bit 权重混用（提示改用纯 `exl3-2`，可通过 `K31_ARQ_SKIP_BASE_CHECK=1` 显式跳过）。

### R4 要点（20261222-569d6b93 至 20261223-e6082a60）

- **4 台 `TP4` 单体配置（`4 × DGX Spark = 512 GB UMA`）—— 100 % VRAM 常驻 `1/2/3/4-bit` 与在线切换高精度双遍 `Self-SpecTree` 解码**：
  - 通过无需重切分的双半片 `Slice-8`（`s(2r)` + `s(2r+1)`）在**无 Pendant 的 4 台节点**上使全部 `82,432` 个 expert 100 % 常驻显存（`4,456` 个高 KL 与边界层 expert 直接以无 1-bit 冗余的 `EXL3 2-bit` 常驻 + `77,976` 个 `EXL3 1-bit` + 动态 `2-bit` 热池 + `3/4-bit ARQ` 伙伴池）：配合 5 级 Prefill 流水线（提前路由 `O_DIRECT`、KL 自适应 `CAP=64`、`2×(M/2)` 乒乓 RoCE 重叠、直接 BF16 多 MoE 归并、后台 `EXL3` 预展开）实现 **Prefill `465–568 tok/s`** 与 **常规单遍解码 `23.7–60.9 tok/s`**。
  - **高精度双遍 `Self-SpecTree` 解码（额外显存 `0.0 MB`）**：按真实路由频率（`rcal`）仅原地借用每层最冷门的 `168` 个 `1-bit` 槽位（覆盖 `93.6 %` 命中的高频槽位完整保留），构建 **`8,696` 个 `>= 2-bit` + `4,726` 个 `4-bit Direct R2` 直通槽位**；对临界犹豫 token（`margin < 0.85`）优先升级 4-bit，嫁接第 2/第 3 候选 `DSpark` 分支并在单次 `M <= 16` CUDA Graph 中完成树验证（采纳率 `86.5–100 %`），对高置信块（`margin >= 2.40`）以 **`0.00 ms` 零开销直通跳过**。将 `8× NVIDIA B300` 教师 logits 回答 KLD 降低 **`3.57×`（`0.09313 → 0.02609`，Top-1 `89.62 % → 94.83 %`，较 `1.15-bit` `E8-1.15bpw` 的 `0.07391 / 90.54 %` 误差降低 `2.83×` / `+4.29 pt`）**，速度达 **`13.5–14.4 tok/s`（峰值 `17.7`）**，可在面板或按请求（`"k31_high_precision": true`）**`0 ms` 在线切换**。
- **8 台 `TP8` 同步 `2/3/4-bit EXL3 + ARQ` 伙伴池与 `1.31M KV`（`DCP=8`）**：
  - 在 8 台单体 TP 节点上支持 `EXL3 2-bit` 100 % 常驻 + `ARQ 3-bit R1` / `4-bit Direct R2` 同步伙伴池（4-bit 占比 `60 %`）。提升名额的默认值（`PROMO_TP8_ARQ=0`，自动）按 KV 大小计算，使启动后约有 3 GB 可用内存（KV `1,048,576` 时为 `6,293` 个、约 `4.7 GB/rank`；KV `1,310,720` 时为 `4,926` 个、约 `3.7 GB/rank`），也可在启动前指定；未使用的 KV 区域也会临时用于提升。在测量条件（`5.60 GB/rank`）下，回答 KLD 达 **`0.01500–0.01849` / Top-1 `94.74–95.77 %`**（较 `E8-1.15bpw` 降低 `4.0–4.9×`），并支持 **`1.31M` KV（`DCP=8`）**。
- **`TP8` 单体与 `TP8 + Pen4` 零额外显存提速（默认 `K31_TP8_FAST=1`）**：
  - 实装 KDA 69 层 4 路宽融合 + `[fa|b]` 融合、MLA 24 层 4 路 `[qa|kva|ix_wk|ix_wp]` 融合、第 0 层 Dense MLP 与 92 层 MoE `G_FRONT` / `G_LU` 8 路宽融合、`TP8 + Pen4` 零 FP32 中转直接 BF16 分块 PEX 归并（`pex_k_scatter_add_y16_chunk`）及贪婪解码零 `AllGather` 取消传播。
  - 8 台 `TP8` 的 8K/16K Prefill 提升 **`+13.8–14.2 %`（`789–821 → 901–934 tok/s`）**、解码提升 **`+10.3 %`（`29.3 → 32.3 tok/s`，峰值 `33.7`）**；12 台 `TP8 + Pen4`（回答 KLD `0.00712` = 较 `E8-1.15bpw` 降低 **`10.39×`**，Top-1 **`97.54 %`**）解码提升至 **平均 `35.1–35.4 tok/s`（峰值 `37.5 tok/s`）**，额外显存 **`0.0 MB`**。
- **原生 C++/CUDA 多模态视觉（`MoonViT` + `PatchMergerV2` BF16，`VISION=auto`）**：
  - 无 PyTorch 依赖的 27 层 `MoonViT`（Blackwell `sm_121a` Tensor Core FlashAttention-2、2D RoPE、双线性 `pos_emb`）+ `PatchMergerV2`（未量化 BF16 原权重 `853.3 MiB`，与 PyTorch 参考基准 `cos_sim 0.9989–0.9994`、预处理 `diff = 0.0` 逐位一致），仅在指定单一节点（`Rank 1`，`+0.94 GB`；**`head`、其余 TP 与 Pendant 额外占用 `0 MB`**，热态约 `33 ms` + RoCE 广播，**纯文本速度零退化 `0.0 %`**）上运行。
  - 支持首次启动自动从 `source/original` 提取并分发 `vision.safetensors`、基于 SHA-256 负数合成 token ID 的 `pool` KV 前缀缓存零改动复用（多轮追问 **`0 ms` 跳过 `MoonViT`** 且同分辨率异图零碰撞）、OpenAI `/v1/chat/completions` `image_url` 多模态接口（多图、透明 RGBA、SSE 流式、可与 `json_schema` 组合）以及面板 `[ CHAT ]` 图片按钮、拖拽、`Ctrl+V` 粘贴与缩略图预览。
- **公开方法 A（[`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits)，`8× NVIDIA B300` FP32 教师 logits）与吞吐基准套件（`benchmarks/`）**：
  - 随附三语基准测试报告（[benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md)、[benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md)、[benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md)）及全部 11 个领域的原始 JSON 数据。

### R3（20261213-de1ff60c）要点

- **先选节点再选权重的启动流程（8〜16 台）与启动时自动切分/容器分发**：
  - `[ LAUNCH ]`（以及 `k31-launch choose`）统一为 **① 选择节点**（`8n` / `12n` / `16n` 预设，或任意勾选 2〜8 台 Pendant）→
    **② 选择权重格式**（`EXL3 3bit + MXFP4`、`EXL3 3bit`、`MXFP4`、`EXL3 3bit + ARQ`、`EXL3 2bit + ARQ (Slice-8)`、
    `non-expert`、`head`、`DSpark`、`SpecTree`、`KV 大小`、`并发推理数`）→ **③ `Check` / `Start`**。
  - 取消了单独的手动切分标签页：只需在 `head` 的 `~/expertatlas/kimi31/source/` 中放入未切分的基础权重并点击 `Start`，缺少引擎容器镜像
    （`k31:20261223-faf10d48`）的节点会自动接收镜像，未放置的权重切片会自动从 `source/` 切分、校验并通过 200GbE RoCE 分发。第 2 次及之后启动
    直接以只读方式打开各节点本地文件，**零网络重传、零磁盘写入**（分发完成后即使删除 `head` 上的 `source/` 也可照常启动）。
- **单独执行启动前检查的 `Check` 按钮（`k31-launch dist-check`）**：
  - 点击 `Check` 即可在不执行任何传输或启动的情况下，以约 0.2 秒**单独执行与点击 `Start` 时完全相同的启动前检查**——包括配置/端口/KV
    规则、节点×权重组合与单机 **128 GB 内存容量估算**，以及对所有所选节点的并行 SSH 检查（RoCE 线缆链路、GPU 响应与空闲状态、实时
    `MemAvailable`、Docker 镜像层/清单哈希、已切分权重文件的逐文件大小校验），并可展开查看各节点的 **`Details`** 明细。
- **SpecTree 多分支草稿树验证（默认 `SPEC_TREE=auto`）**：
  - 使用树状注意力掩码在单个权重周期内同时验证最多 4 条 DSpark 候选草稿分支（覆盖 MLA、DSA、KDA 与 MoE）。不启用分支的步零开销直通
    快速线性路径（保持 925–950 tok/s 的 prefill 速度）；默认 `Auto`（`auto`）按配置、温度、思考状态、预测置信度与采纳长度逐歩自动切换
    （运行中也可在 `[ NODE ]` 或通过 `POST /v1/schedule` 实时切换）。
- **支持 8 台 TP8 单体（Slice-8）、内置 `Guide` 标签页与 `Usage data`（默认 `None`）**：
  - 支持在无 Pendant 的 **8 台 TP 节点**上通过 4K 对齐、CRC64 + SHA-256 校验的最小公共单元（Slice-8，`~/expertatlas/kimi31/s8_cache/`）直接运行。
  - 面板顶部新增 **`Guide`**（`使い方`）页面，汇总目录结构、磁盘空间需求、Hugging Face 下载命令及 API/CLI 示例。原“学习数据”更名为
    **`Usage data`**（`使用頻度データ`），默认改为 `None`（不加载）。

### R2 及先前版本要点（20261202-dd20409f 至 20261211-2184eb3f）

- **零停顿 3/4 bit 实时动态替换（默认开启，`LIVE_MIX=1`）。** 在 12 台的 `EXL3-3 + MXFP4` 混合（21 %＝17,192 个 MXFP4 槽位；
  已切分好的部件无需重切即可直接使用）下，后台线程从 NVMe 实时在 MXFP4 与 EXL3 3bit 之间升级或降级 expert，decode 全程无停顿。
  - **Soft-Pin（全槽位动态自适应）**：启动分配表赋予衰减初始分而非硬固定，所有 expert 均根据近期调用频率（指数衰减）和
    每个 expert 的 KL 敏感度（随附于 `arq_scores.bin`）随当前对话主题自动换入 4bit。专用拷贝流与单步隔离槽位使步边界开销接近 0 ms。
  - **更高的有效位数与实际质量 bpw**：在存储平均 3.21 bit 不变的情况下，按调用次数计的有效位数从静态分配的约 3.5 bpw 提升到
    **约 3.7–3.8 bpw**（按物理位宽 EXL3 3.005 / MXFP4 4.25 bpw 计），按路由权重平方与 KL 敏感度加权的**实际质量 bpw 达到约 4.0+ bpw**。
  - 如需使用固定分配表（以及 `[ BITS ]` 中的两步手动“Expert optimization”），可在引擎设置中关闭“3/4-bit live swap”（`LIVE_MIX`）。
- **12 台 · 3/4 bit 混合提速**：面向 GB10 的混合 MoE 内核与 prefill 流水线优化后，128K 代码基准 prefill 达 **约 925–950 tok/s**，
  16K 上下文 decode 单步（1 / 2 / 4 / 8 行）缩短至 **59.7 / 70.7 / 92.2 / 121.65 ms**（持续 decode **25–27 tok/s**）。
- **无推理时的 GPU 时钟节能（`k31_clockd`，`IDLE_CLOCK=1`）**：30 秒内既无请求也无替换时，前端将全部节点的 GPU 降至 300 MHz，
  并在下一请求到来前自动恢复（在 head 上执行一次 `~/expertatlas/kimi31/bin/k31-install.sh clockd install` 即可；`[ NODE ]` 显示时钟控制状态与月亮图标）。
- **面板（Expert Atlas）升级**：
  - **同心圆实时升降级动画与 4/3bit 分区对齐**：升级为 4bit 的 expert 沿该层圆环逆时针飞向 9 点钟方向，降级为 3bit 的顺时针移动，
    每层圆环内 4bit 与 3bit 弧段始终清晰分界、不会散乱。
  - **`[ BITS ]` 实时质量指标**：显示按次数计的 `Effective bpw`、`Quality bpw (KL / w²)`、`Live turnover`（TP / Pendant 替换比例与累计次数）及说明提示。
  - **可折叠 `[ CHAT ]`**：在圆环与平均速度下方内置简洁的流式对话面板，对话保存在浏览器本地（`localStorage`），支持折叠思考过程、
    多轮 KV 缓存续接，以及一键导出本地 Markdown（`.md`）文件。
  - **实时流带宽降低 71 % 与移动端平滑闪烁**：采用 10bit 二进制打包（`pack=1`）将 decode 期间面板流量减少约 71 %（首次打开突发流量减少 97 %），
    并按实际网络到达间隔自适应调节亮灯节奏，在移动网络/VPN 与 120 Hz 屏幕上也能平滑闪烁、不中断。
- **12 台 3/4 bit 混合与放置**：最常用的 21 %（17,192 个）以 MXFP4 读取、其余以 EXL3 3bit 读取，与原模型的 KL 从 0.0286 降至
  **0.0146**（仅改变求和顺序的下限约为 0.011）。软件包随附 Pendant 约占 25 % 计算量的 `place-p4-25`、预设分配表与 `seed-ops8` 使用频率数据。
- **Pendant 内存稳定与结构化输出**：启动时按行数分档（1, 2, 3, 6, 8, 12, 16）预建全部计算 graph，并发推理后可用内存不下降；支持基于
  llguidance 的 JSON schema `response_format` 与强制 `tool_choice`（`STRUCTURED=1`）。
- **文档**：附带完整使用与 API 指南（`K31_GUIDE_zh-CN.md`）以及权重部件二进制规范（`K31_WEIGHTS_FORMAT_zh-CN.md`）。

## 运行方式

- **8 台 TP 节点**（TP4 单体配置为 4 台）运行引擎主体：每台持有每个 non-expert 矩阵的等分份额，以及一部分 expert
  （没有 Pendant 的配置中则是全部 expert）。第一台（**head**）还运行 API
  （端口 8131）、面板（8141）和镜像分发（registry）。
- **Pendant 节点**（8 台或 4 台；8 台 TP8 单体与 4 台 TP4 单体不使用）各自通过一根专用线缆直连一台 TP 节点，负责计算分配给它的 expert。
- 小型草稿模型 **DSpark** 预测接下来的若干 token，主模型在一次计算（一个*权重周期*，weight cycle）中一起验证，
  猜对的部分一次前进。输出不变，decode 速度约提高 1.5–2 倍。
- **复制草稿**（copy drafts）：当回答要把对话中已有的文本重新写出时（例如把文件或文档稍作修改后整体输出），草稿直接取自
  该文本先前出现的位置，并以同样方式验证。这类请求每个 token 的时间缩短 18–33 %，其他请求不变。在 Engine settings 的
  “Other environment variables”（其他环境变量）中加入 `K31_SV_COPY=0` 即可关闭。
- 首次启动时，会自动从 `head` 的 `source/` 把权重**切分**成各节点的份额（**部件**或 **Slice-8**）并分发到各节点；之后每次启动，
  各节点只以只读方式读取本地文件（约 3.5 分钟，零重传、零磁盘写入）。

## 配置

| | 16 台 | 12 台 · 3/4 bit 混合（推荐） | 8 台 · TP8 单体（Slice-8） | 4 台 · TP4 单体（Slice-8） |
|---|---|---|---|---|
| 节点 | 8 TP + 8 Pendant | 8 TP + 4 Pendant | 8 TP（无 Pendant） | 4 TP（无 Pendant） |
| expert | MXFP4（发布时原样） | 21 %（17,192 个）为 MXFP4，其余为 EXL3 3bit（实时替换） | EXL3 3bit（+ MXFP4 混合）或 EXL3 2bit + 3/4bit ARQ | 100 % VRAM 常驻 `EXL3 1/2bit + 3/4bit ARQ`（+ 在线双遍解码），或 NVMe `2/3/4bit` |
| expert 映射（map） | `standard-map.bin` | `pendant4-map.bin`（Pendant 接在 TP rank 2、5、6、7 上） | 无（TP 8 等分 Slice-8） | 无（双半片 Slice-8） |
| 方法 A 回答 KLD / Top-1（对 `8× B300` FP32） | 即下限 | **`0.00712` / `97.54 %`** | **`0.01500` / `95.77 %`**（`2/3/4bit ARQ`） | **`0.02609` / `94.83 %`**（双遍）· `0.01666` / `95.23 %`（NVMe `2/3/4b`） |
| 方法 A 全部 `512` 个切片 · 与 `E8-1.15bpw` 卡片相同的统计口径（回答 KLD / Top-1，Prefill 路径） | 未测 | **`0.01501` / `96.78 %`** | **`0.03145` / `94.43 %`** | `0.06596` / `91.08 %` |
| Prefill / Decode 速度（`EXL3 5bit` NE, `SpecTree`） | 约 930+ / 约 27+ tok/s | **`约 929` / `35.1–37.5 tok/s`**（`1.31M` KV） | **`901–934` / `32.3–33.7 tok/s`**（最高 `1.31M` KV） | **`465–568` / `24–61 tok/s`**（单遍）或 **`13.5–17.7 tok/s`**（双遍） |

**方法 A** 是针对公开数据集 [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits)（在 `8× NVIDIA B300` 上采集的全 `163,840` 词表 FP32 教师 logits）的外部基准评测。方法 A 的两行条件不同：上一行是 `11` 个切片的子集、且不含回答消息头的口径；下一行是全部 `512` 个切片、与 `E8-1.15bpw` 卡片（回答 KLD `0.07391` / Top-1 `90.54 %`）相同的口径。与卡片比较时请使用下一行（详见 [benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md) 的 §7）。

所有配置均使用同一个镜像：只需在 `[ LAUNCH ]` 中选择所用节点与权重格式，即可在同一集群上面板自由切换。
non-expert 可以用 BF16（发布时原样）或 EXL3 5bit（decode 约快 20 %，可给 KV 留出更多内存）。

3/4 bit 混合是在各节点上放置同一映射的 EXL3 3bit 和 MXFP4 两种 expert 部件，并在启动时选择初始的 MXFP4 分配表。
作者的搭配、分配表和放置（Pendant 承担约 25 % 的计算）包含在软件包中，安装时放入。运行期间默认在后台实时动态互换
MXFP4 与 EXL3 3bit 而无需暂停推理（也可关闭实时替换，按使用次数手动替换）。
在作者集群上的实测（non-expert EXL3 5bit，使用 DSpark）：prefill 32K–128K 为 925–950 tok/s，持续 decode 为
25–27 tok/s，单步 59.7 ms（1 行）–121.65 ms（8 行）。

## 准备

- DGX Spark 4 台、8 台、12 台或 16 台，DGX OS。所需磁盘空间因配置而异（明细见指南 §2）：
  - 16 台：head 需要约 1.71 TB 可用空间（4 TB SSD 机型），其他节点约 110 GB。
  - 12 台 · 3/4 bit 混合：head 约 1.75–2.85 TB（每次只放 1 种源权重时为较小值），其他 TP 节点约 215 GB，Pendant 约 255 GB。
  - 8 台（TP8 单体）：源权重合计约 3.31 TB，切分后每台约 230 GB。
  - 4 台（TP4 单体）：源权重合计约 3.65 TB，切分后每台约 540 GB。即使是 4 TB 机型，1 台也放不下，因此要把源权重分散到
    多台节点（`--source-nodes`）；存放原模型（1.56 TB）的节点须为 4 TB 机型。
- TP 节点：CX7 的一个端口接 200G 交换机（4 台时也可使用无交换机的直连环网，见指南 §4.1）。每台 Pendant：用一根 CX7 线缆直连一台 TP 节点。
- docker 和 NVIDIA Container Toolkit（无需 sudo 即可运行 GPU 容器）、python3、zstd、免密码 sudo、从 head 到所有节点的 ssh。
- 安装期间 head 需要访问互联网：Docker Hub、NVIDIA 的 CUDA 软件源、Ubuntu、PyPI（构建运行时，几分钟）以及 Hugging Face
  （权重）。
- 引擎只为 GB10（DGX Spark）构建。

## 开始

    v=20261223-faf10d48; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 写入自己的集群：节点、地址、设备
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # 在此组装镜像，然后安装
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

之后在 head 上：

1. **获取基础权重**，放到 `head`（或指定的存储节点）的 `~/expertatlas/kimi31/source/`（`~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8 --source-nodes "<节点 ID,...>"` 可从 Hugging Face 自动下载并校验 SHA256；映射文件来自本软件包；目录与命令示例见面板顶部的 `Guide` 页面）。
2. **选择节点与权重并启动**：在面板（`http://<head>:8141/panel?lang=en`）的 `[ LAUNCH ]` 中选择 **Nodes**（`4 nodes` / `8n` / `12n` / `16n` 等）和 **权重格式**，可先点击 **`Check`** 单独运行启动前检查，再点击 **`Start`** 启动（或用命令行：`k31-launch choose --pendants pen4 --format exl3-3+mxfp4 --non-expert exl3-5` → `k31-launch dist-check` → `k31-launch start --check`）。首次启动会自动从 `source/` 切分并分发（约 20 分钟），第 2 次起零重传直接启动（约 3.5 分钟；若 `head` 磁盘空间较紧，仍可用 `k31-weights make` 每次放 1 种源权重按顺序切分）。
3. **使用 API / `[ CHAT ]`**：`http://<head>:8131/v1`，OpenAI 兼容（模型名 `kimi-k3.1-pro`），或直接使用面板内的 `[ CHAT ]`。

每一步的操作、页面和命令都在指南中。面板没有中文显示，请使用英文显示（`?lang=en`）。

## 文档

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 完整指南：准备、安装、权重、切分、启动、API、故障排除 | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| 权重部件的格式：如何把原始文件切成部件，映射、分配表、放置的格式，引擎检查的内容（不用工具、手工或借助 AI 切分或核对时） | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |
| 精度（`8× NVIDIA B300` FP32 教师 logits 方法 A · 全部 11 领域）及 12 / 8 / 4 台与 Vision 实测吞吐基准 | [benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md) | [benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md) | [benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md) |

日文文档为原文，英文和中文是其翻译。引擎（`k31`）与 Pendant 守护进程（`pexd`）的完整 C++/CUDA 源代码（`include/`、`kernels/`、`host/`、`tests/pex/`、`Makefile`）以及权重工具、启动器和前端的源代码（`tools/`）均在本仓库公开（发布包 `k31-<Version>.files.tar.zst` 内包含预编译的 `k31/bin/` 与 `k31/tools/`）。

## 权重

| 内容 | `source/` 下路径 | 适用配置 | Hugging Face |
|---|---|---|---|
| 原模型（BF16 NE + MXFP4 expert + Vision） | `original/Kimi-K3.1-Pro/` | 全部配置必需 | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)，revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark（草稿模型） | `dspark/Kimi-K3.1-Pro-DSpark/` | 全部配置（推荐） | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)，revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| non-expert EXL3 5bit + head EXL3 6bit | `ne-exl3-v3/` | 全部配置（推荐） | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| expert EXL3 3bit | `exl3-3-v3/` | 12 台（`TP8 + Pen4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |
| expert EXL3 2bit | `exl3-2-v3/` | 8 台（`TP8`）、4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit) |
| expert EXL3 1bit | `exl3-1-v3/` | 4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit) |
| expert ARQ 残差 R1（3bit） | `arq-k2r1/` | 8 台（`TP8`）、4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit) |
| expert ARQ 残差 R2（4bit） | `arq-k2r2/` | 8 台（`TP8`）、4 台（`TP4`） | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit) |

## 安全

**面板和 API 没有身份验证。** 只在可信的局域网内使用，不要暴露到互联网。

## 许可

Fiore-lab 编写的文件（引擎 k31 与 Pendant 守护进程 pexd、前端、面板、启动器、脚本、权重工具、`standard-map.bin`、
`pendant4-map.bin`）采用 Apache License 2.0（`LICENSE`、`NOTICE`）。面板内嵌的字体 M PLUS 1 Code 采用 SIL Open Font
License 1.1，结构化输出（默认开启）的语法引擎 llguidance（`bin/libllguidance.so`）采用 MIT License。除这两者外，
软件包中不含其他第三方软件：运行时在安装时从各发布方获取——NVIDIA 的 CUDA 基础镜像（NVIDIA Deep Learning
Container License）、CUDA 运行时与 cuBLAS（CUDA Toolkit EULA）、Ubuntu 的软件包、PyPI 上的 NCCL 与 Python 软件包、
Docker Hub 上的 registry 镜像——各自的许可直接适用于安装者（列表见 `THIRD_PARTY_NOTICES.md`）。

模型以及由其制作的所有权重（切分后的部件、EXL3 5bit 的 non-expert、EXL3 3bit / 2bit / 1bit 的 expert、ARQ 残差 R1 / R2）采用 Kimi K3.1-Pro License
（Moonshot AI，模型目录中的 `LICENSE`）：每个副本都须附带其版权声明和许可声明；年收入超过 2,000 万美元的
Model-as-a-Service 业务需要与 Moonshot AI 签订协议；月活跃用户超过 1 亿或月收入超过 2,000 万美元的产品须显示
“Kimi K3.1-Pro”（内部使用除外）。DSpark 模型（Inferact）采用相同的许可（其目录中的 `LICENSE`）。

Kimi 是 Moonshot AI 的商标。NVIDIA、CUDA、DGX Spark、ConnectX 是 NVIDIA Corporation 的商标。Expert Atlas Kimi K3.1-Pro 是
Fiore-lab 的独立项目，与 Moonshot AI、NVIDIA、Inferact、Red Hat 不存在隶属、赞助或认可关系。

## 致谢

本软件包建立在他人公开的成果之上。在此感谢：

- **Moonshot AI**：以开放许可发布了 Kimi K3.1-Pro（权重、分词器与对话编码）。
- **Inferact** 与 **Red Hat AI 的 speculators 团队**：DSpark 草稿模型。
- **turboderp** 与 **ExLlamaV3** 的贡献者：EXL3 格式，以及制作 EXL3 权重所用的量化工具。引擎的 EXL3 内核为自研，按与
  ExLlamaV3 逐位一致的结果编写。
- **QTIP** 的作者（Cornell RelaxML）：EXL3 所基于的格状（trellis）量化。
- **DeepSeek-AI**：模型所采用的注意力设计（Multi-head Latent Attention 与 DeepSeek Sparse Attention）。
- **flash-linear-attention（fla）**：其 Kimi Delta Attention 实现是我们 KDA 层的参考。
- **SGLang** 与 **vLLM**：我们用来核对结果与 API 的参考实现。
- **TensorFold**（[ashhart/TensorFold](https://github.com/ashhart/TensorFold)，TensorFold contributors）：Expert Atlas
  从它起步，其内核是本引擎内核的参考与对比对象。
- **NVIDIA**：DGX Spark、CUDA、NCCL。**Hugging Face**：hub、transformers、tokenizers、safetensors。
- **llguidance**（[guidance-ai/llguidance](https://github.com/guidance-ai/llguidance)，Microsoft）：
  结构化输出的语法引擎，软件包以 `bin/libllguidance.so` 收录。
- **M+ FONTS Project**：M PLUS 1 Code。

引擎代码由 Fiore-lab 编写：上述项目我们阅读、运行并对比过，但没有复制其代码。

## 问题与故障

请提交到本仓库的 [Issues](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues)。
