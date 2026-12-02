# Expert Atlas Kimi K3.1-Pro

[English](README.md) | [日本語](README.ja.md) | **简体中文**

在 NVIDIA DGX Spark（GB10，每台 128 GB 统一内存）上运行 Kimi K3.1-Pro（Moonshot AI：92 层，每层 896 个 expert，发布时
1.56 TB）的软件包。有两种配置：使用发布时原样（MXFP4）expert 的 **16 台**配置，以及把 expert 量化为 EXL3 3bit 的
**12 台**配置。软件包版本 **20261202-dd20409f**。

软件包只包含 Fiore-lab 编写的文件（`k31-20261202-dd20409f.files.tar.zst`）：推理引擎、Pendant 守护进程、OpenAI 兼容的 API
（前端）、面板（Expert Atlas）、启动器（launcher）、启动脚本和权重工具。安装时在 head 上组装镜像 `k31:20261202-dd20409f`；其下的
运行时 k31-runtime:r3 在 head 上直接从各发布方的来源构建（NVIDIA 的 CUDA 基础镜像与 CUDA 软件源、Ubuntu、PyPI）。软件包中也
不含权重，权重从 Hugging Face 下载。

## 运行方式

- **8 台 TP 节点**运行引擎主体：每台持有每个 non-expert 矩阵的 1/8，以及一部分 expert。第一台（**head**）还运行 API
  （端口 8131）、面板（8141）和镜像分发（registry）。
- **Pendant 节点**（8 台或 4 台）各自通过一根专用线缆直连一台 TP 节点，负责计算分配给它的 expert。
- 小型草稿模型 **DSpark** 预测接下来的若干 token，主模型在一次计算（一个*权重周期*，weight cycle）中一起验证，
  猜对的部分一次前进。输出不变，decode 速度约提高 1.5–2 倍。
- **复制草稿**（copy drafts）：当回答要把对话中已有的文本重新写出时（例如把文件或文档稍作修改后整体输出），草稿直接取自
  该文本先前出现的位置，并以同样方式验证。这类请求每个 token 的时间缩短 18–33 %，其他请求不变。在 Engine settings 的
  “Other environment variables”（其他环境变量）中加入 `K31_SV_COPY=0` 即可关闭。
- 首次启动前，需要把权重**切分**成各节点的份额（**部件**，part）并放到各节点上；之后每次启动，各节点只读取自己的份额
  （约 3.5 分钟）。

## 两种配置

| | 16 台 | 12 台 |
|---|---|---|
| 节点 | 8 TP + 8 Pendant | 8 TP + 4 Pendant |
| expert | MXFP4（发布时原样） | EXL3 3bit（[fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） |
| expert 映射（map） | `standard-map.bin` | `pendant4-map.bin`（Pendant 接在 TP rank 2、5、6、7 上） |
| 下载 | 原模型 1.56 TB，DSpark 5 GB（+ 可选的 non-expert EXL3 5bit 34 GB） | 同左 + EXL3 3bit 的 expert 1.02 TB |
| 与原权重的 top-1 一致率（自然文本） | 原样 | 98.3–98.5 %（测量方法本身的下限：99.1 %） |

两种配置使用同一个镜像：区别只在于切分并在启动时选择的部件，因此一个集群可以同时保存两种部件，在面板上切换。
non-expert 可以用 BF16（发布时原样）或 EXL3 5bit（decode 约快 20 %，可给 KV 留出更多内存）。

## 准备

- DGX Spark 16 台（或 12 台），DGX OS。head 需要约 1.71 TB 可用空间（4 TB SSD 机型），其他节点约 110 GB。
- TP 节点：CX7 的一个端口接 200G 交换机。每台 Pendant：用一根 CX7 线缆直连一台 TP 节点。
- docker 和 NVIDIA Container Toolkit（无需 sudo 即可运行 GPU 容器）、python3、zstd、免密码 sudo、从 head 到所有节点的 ssh。
- 安装期间 head 需要访问互联网：Docker Hub、NVIDIA 的 CUDA 软件源、Ubuntu、PyPI（构建运行时，几分钟）以及 Hugging Face
  （权重）。
- 引擎只为 GB10（DGX Spark）构建。

## 开始

    v=20261202-dd20409f; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # 全部 OK
    cp topology.example.yaml my-topology.yaml                  # 写入自己的集群：节点、地址、设备
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # 在此组装镜像，然后安装
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

之后在 head 上：

1. **获取权重**，放到 `~/kimi31/source/`（从 Hugging Face 下载；映射文件来自本软件包）。
2. **切分成部件**：面板的 Weights 页面（`http://<head>:8141/panel?lang=en`），或 `k31-weights make`。16 台约 20 分钟。
3. **启动**：面板的 [ LAUNCH ]（选择 expert 部件即决定使用哪些 Pendant），或 `k31-launch start --check`。
4. **使用 API**：`http://<head>:8131/v1`，OpenAI 兼容（模型名 `kimi-k3.1-pro`）。

每一步的操作、页面和命令都在指南中。面板没有中文显示，请使用英文显示（`?lang=en`）。

## 文档

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| 完整指南：准备、安装、权重、切分、启动、API、故障排除 | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |

日文指南为原文，英文和中文是其翻译。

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
License 1.1。软件包中不含其他第三方软件：运行时在安装时从各发布方获取——NVIDIA 的 CUDA 基础镜像（NVIDIA Deep Learning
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
- **M+ FONTS Project**：M PLUS 1 Code。

引擎代码由 Fiore-lab 编写：上述项目我们阅读、运行并对比过，但没有复制其代码。

## 问题与故障

请提交到本仓库的 [Issues](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues)。
