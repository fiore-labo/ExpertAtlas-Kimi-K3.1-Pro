# Expert Atlas Kimi K3.1-Pro

[English](README.md) | [日本語](README.ja.md) | **简体中文**

在 NVIDIA DGX Spark（GB10，每台 128 GB 统一内存）上运行 Kimi K3.1-Pro（Moonshot AI：92 层，每层 896 个 expert，发布时
1.56 TB）的软件包。支持使用原样（MXFP4）expert 的 **16 台**配置、使用 4 台 Pendant 的 **12 台**配置，以及不使用 Pendant 的
**8 台（TP8 单体 · Slice-8）**配置（也支持任意 2〜8 台 Pendant）。12 台时推荐 **3/4 bit 混合**：常用的 expert 以 MXFP4 读取，
其余以 EXL3 3bit 读取，并在推理期间于后台自动动态替换（比全部使用 EXL3 3bit 精度更高，与原始模型的 KL 从 0.0286 降到 0.0146，
动态替换下实际质量约达 4.0 bpw）。软件包版本 **R3 · 20261213-de1ff60c**。

软件包包含 Fiore-lab 编写的文件（`k31-20261213-de1ff60c.files.tar.zst`）：推理引擎、Pendant 守护进程、OpenAI 兼容的 API
（前端）、面板（Expert Atlas）、启动器（launcher）、启动脚本和权重工具。软件包中的第三方部分只有面板的字体和结构化输出
（默认关闭）的语法引擎 llguidance（MIT，`bin/libllguidance.so`，见“许可”）。安装时在 head 上组装镜像
`k31:20261213-de1ff60c`；其下的运行时 k31-runtime:r3 在 head 上直接从各发布方的来源构建（NVIDIA 的 CUDA 基础镜像与 CUDA 软件源、
Ubuntu、PyPI）。软件包中也不含权重，权重从 Hugging Face 下载。

## R3 新增内容（相对 20261211-2184eb3f [R2]）

- **先选节点再选权重的启动流程（8〜16 台）与启动时自动切分/容器分发**：
  - `[ LAUNCH ]`（以及 `k31-launch choose`）统一为 **① 选择节点**（`8n` / `12n` / `16n` 预设，或任意勾选 2〜8 台 Pendant）→
    **② 选择权重格式**（`EXL3 3bit + MXFP4`、`EXL3 3bit`、`MXFP4`、`EXL3 3bit + ARQ`、`EXL3 2bit + ARQ (Slice-8)`、
    `non-expert`、`head`、`DSpark`、`SpecTree`、`KV 大小`、`并发推理数`）→ **③ `Check` / `Start`**。
  - 取消了单独的手动切分标签页：只需在 `head` 的 `~/kimi31/source/` 中放入未切分的基础权重并点击 `Start`，缺少引擎容器镜像
    （`k31:20261213-de1ff60c`）的节点会自动接收镜像，未放置的权重切片会自动从 `source/` 切分、校验并通过 200GbE RoCE 分发。第 2 次及之后启动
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
  - 支持在无 Pendant 的 **8 台 TP 节点**上通过 4K 对齐、CRC64 + SHA-256 校验的最小公共单元（Slice-8，`~/kimi31/s8_cache/`）直接运行。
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
  并在下一请求到来前自动恢复（在 head 上执行一次 `~/kimi31/bin/k31-install.sh clockd install` 即可；`[ NODE ]` 显示时钟控制状态与月亮图标）。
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

- **8 台 TP 节点**运行引擎主体：每台持有每个 non-expert 矩阵的 1/8，以及一部分 expert。第一台（**head**）还运行 API
  （端口 8131）、面板（8141）和镜像分发（registry）。
- **Pendant 节点**（8 台或 4 台）各自通过一根专用线缆直连一台 TP 节点，负责计算分配给它的 expert。
- 小型草稿模型 **DSpark** 预测接下来的若干 token，主模型在一次计算（一个*权重周期*，weight cycle）中一起验证，
  猜对的部分一次前进。输出不变，decode 速度约提高 1.5–2 倍。
- **复制草稿**（copy drafts）：当回答要把对话中已有的文本重新写出时（例如把文件或文档稍作修改后整体输出），草稿直接取自
  该文本先前出现的位置，并以同样方式验证。这类请求每个 token 的时间缩短 18–33 %，其他请求不变。在 Engine settings 的
  “Other environment variables”（其他环境变量）中加入 `K31_SV_COPY=0` 即可关闭。
- 首次启动时，会自动从 `head` 的 `source/` 把权重**切分**成各节点的份额（**部件**或 **Slice-8**）并分发到各节点；之后每次启动，
  各节点只以只读方式读取本地文件（约 3.5 分钟，零重传、零磁盘写入）。

## 配置

| | 16 台 | 12 台 · 3/4 bit 混合（推荐） | 12 台 · 仅 EXL3 3bit | 8 台 · TP8 单体（Slice-8） |
|---|---|---|---|---|
| 节点 | 8 TP + 8 Pendant | 8 TP + 4 Pendant | 8 TP + 4 Pendant | 8 TP（无 Pendant） |
| expert | MXFP4（发布时原样） | 21 %（17,192 个）为 MXFP4，其余为 EXL3 3bit | EXL3 3bit（[fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） | EXL3 3bit（+ MXFP4 混合）或 EXL3 2bit + ARQ |
| expert 映射（map） | `standard-map.bin` | `pendant4-map.bin`（Pendant 接在 TP rank 2、5、6、7 上） | 同左 | 无（TP 8 等分 Slice-8） |
| 下载 | 原模型 1.56 TB，DSpark 5 GB（+ 推荐 non-expert EXL3 5bit 34 GB） | 同左 + EXL3 3bit 的 expert 1.02 TB | 同左 | 同左（2bit+ARQ 需对应源权重） |
| expert 位数（存储平均 / 有效） | 4 / 4 | 3.21 / 约 3.7–3.8（KL 质量约 4.0） | 3 / 3 | 3–3.17（或 2 + ARQ） |
| 与原模型的 KL（代码与运维类文本。下限约 0.011） | 即下限 | 0.0146（静态） | 0.0286 | 0.015–0.0286（3/4bit 至 3bit） |

所有配置均使用同一个镜像：只需在 `[ LAUNCH ]` 中选择所用节点与权重格式，即可在同一集群上面板自由切换。
non-expert 可以用 BF16（发布时原样）或 EXL3 5bit（decode 约快 20 %，可给 KV 留出更多内存）。

3/4 bit 混合是在各节点上放置同一映射的 EXL3 3bit 和 MXFP4 两种 expert 部件，并在启动时选择初始的 MXFP4 分配表。
作者的搭配、分配表和放置（Pendant 承担约 25 % 的计算）包含在软件包中，安装时放入。运行期间默认在后台实时动态互换
MXFP4 与 EXL3 3bit 而无需暂停推理（也可关闭实时替换，按使用次数手动替换）。
在作者集群上的实测（non-expert EXL3 5bit，使用 DSpark）：prefill 32K–128K 为 925–950 tok/s，持续 decode 为
25–27 tok/s，单步 59.7 ms（1 行）–121.65 ms（8 行）。

## 准备

- DGX Spark 16 台（或 12 台），DGX OS。head 需要约 1.71 TB 可用空间（4 TB SSD 机型），其他节点约 110 GB。
  12 台 · 3/4 bit 混合时：head 约 1.75–2.85 TB（每次只放 1 种源权重时为较小值），其他 TP 节点约 215 GB，Pendant 约 255 GB。
- TP 节点：CX7 的一个端口接 200G 交换机。每台 Pendant：用一根 CX7 线缆直连一台 TP 节点。
- docker 和 NVIDIA Container Toolkit（无需 sudo 即可运行 GPU 容器）、python3、zstd、免密码 sudo、从 head 到所有节点的 ssh。
- 安装期间 head 需要访问互联网：Docker Hub、NVIDIA 的 CUDA 软件源、Ubuntu、PyPI（构建运行时，几分钟）以及 Hugging Face
  （权重）。
- 引擎只为 GB10（DGX Spark）构建。

## 开始

    v=20261213-de1ff60c; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 写入自己的集群：节点、地址、设备
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # 在此组装镜像，然后安装
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

之后在 head 上：

1. **获取基础权重**，仅放到 `head` 的 `~/kimi31/source/`（从 Hugging Face 下载；映射文件来自本软件包；目录与命令示例见面板顶部的 `Guide` 页面）。
2. **选择节点与权重并启动**：在面板（`http://<head>:8141/panel?lang=en`）的 `[ LAUNCH ]` 中选择 **Nodes**（`8n` / `12n` / `16n` 等）和 **权重格式**，可先点击 **`Check`** 单独运行启动前检查，再点击 **`Start`** 启动（或用命令行：`k31-launch choose --pendants pen4 --format exl3-3+mxfp4 --non-expert exl3-5` → `k31-launch dist-check` → `k31-launch start --check`）。首次启动会自动从 `source/` 切分并分发（约 20 分钟），第 2 次起零重传直接启动（约 3.5 分钟；若 `head` 磁盘空间较紧，仍可用 `k31-weights make` 每次放 1 种源权重按顺序切分）。
3. **使用 API / `[ CHAT ]`**：`http://<head>:8131/v1`，OpenAI 兼容（模型名 `kimi-k3.1-pro`），或直接使用面板内的 `[ CHAT ]`。

每一步的操作、页面和命令都在指南中。面板没有中文显示，请使用英文显示（`?lang=en`）。

## 文档

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 完整指南：准备、安装、权重、切分、启动、API、故障排除 | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| 权重部件的格式：如何把原始文件切成部件，映射、分配表、放置的格式，引擎检查的内容（不用工具、手工或借助 AI 切分或核对时） | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |

日文文档为原文，英文和中文是其翻译。权重工具、启动器和前端的源代码（Python 和 shell）在发布的
`k31-<Version>.files.tar.zst` 中的 `k31/tools/` 下（引擎和 Pendant 守护进程只有二进制）。

## 权重

| 内容 | Hugging Face |
|---|---|
| 原模型 | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)，revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark（草稿模型） | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)，revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| non-expert 的 EXL3 5bit（可选） | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| expert 的 EXL3 3bit（12 台） | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |

## 安全

**面板和 API 没有身份验证。** 只在可信的局域网内使用，不要暴露到互联网。

## 许可

Fiore-lab 编写的文件（引擎 k31 与 Pendant 守护进程 pexd、前端、面板、启动器、脚本、权重工具、`standard-map.bin`、
`pendant4-map.bin`）采用 Apache License 2.0（`LICENSE`、`NOTICE`）。面板内嵌的字体 M PLUS 1 Code 采用 SIL Open Font
License 1.1，结构化输出（默认关闭）的语法引擎 llguidance（`bin/libllguidance.so`）采用 MIT License。除这两者外，
软件包中不含其他第三方软件：运行时在安装时从各发布方获取——NVIDIA 的 CUDA 基础镜像（NVIDIA Deep Learning
Container License）、CUDA 运行时与 cuBLAS（CUDA Toolkit EULA）、Ubuntu 的软件包、PyPI 上的 NCCL 与 Python 软件包、
Docker Hub 上的 registry 镜像——各自的许可直接适用于安装者（列表见 `THIRD_PARTY_NOTICES.md`）。

模型以及由其切分得到的所有权重（部件、EXL3 5bit 的 non-expert、EXL3 3bit 的 expert）采用 Kimi K3.1-Pro License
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
