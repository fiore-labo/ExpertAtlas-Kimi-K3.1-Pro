# K3.1 软件包使用指南

> 本指南译自日文版指南（K31_GUIDE_ja.md），两者如有出入，以日文版为准。面板没有中文显示，请使用英文显示：在地址后加 `?lang=en`（例如 `http://<head>:8141/panel?lang=en`）。

这是在 16 台（或 12 台、8 台 TP8 单体、4 台 TP4 单体，支持原生 Vision 图像输入）DGX Spark 上运行 Kimi K3.1-Pro 的一整套软件包。本指南面向初次拿到软件包的用户，按照准备、安装、准备权重、启动、
通过 API 使用的顺序编写。请从上往下依次操作。

| 节 | 内容 | 所需时间（参考） |
|---|---|---|
| 1 | 这是什么 | |
| 2 | 需要准备的东西（机器、布线、软件、磁盘） | |
| 3 | 事先准备（所有节点） | 1〜2 小时 [估计] |
| 4 | 编写拓扑 | 30 分钟 [估计] |
| 5 | 安装（bootstrap） | 几分钟到十几分钟 [估计] |
| 6 | 获取权重（各配置所需的权重） | 下载 1.56 TB（1 Gbps 下约 3.5 小时）。12 台的配置还需另外 1.02 TB；8 台合计约 3.31 TB，4 台合计约 3.65 TB |
| 7 | 什么是切分、为什么需要切分、切分之后 | |
| 8 | 启动时自动切分权重与通过 CLI 预先切分（存储空间不足时按顺序进行） | 仅首次 约 20 分钟 |
| 9 | 启动（“Inference”页面 `[ LAUNCH ]`，或命令 `k31-launch`） | 约 3.5 分钟 |
| 10 | 使用（API） | |
| 11 | 日常操作 | |
| 12 | 故障排除 | |
| 13 | 命令一览 | |
| 14 | 术语 | |
| 15 | 许可证 | |

估计的数字标注了 [估计]。

---

## 1. 这是什么

本软件包把 Kimi K3.1-Pro（Moonshot AI 出品。92 层、每层 896 个 expert 的 MoE + 27 层 MoonViT 视觉编码器。原始检查点共 1.56 TB），
运行在 16 台、12 台、8 台（TP8 单体 · Slice-8）或 **4 台（TP4 单体 · 双半片 Slice-8 `1/2/3/4-bit` 100 % VRAM 常驻 + 在线切换高精度双遍解码）** DGX Spark（NVIDIA GB10，1 台有 128 GB 统一内存）上。

- **8 台 TP 节点**（4 台单体时为 4 台）：引擎的主体。它们把 non-expert（attention、KDA 等）按台数等分、各持一份，同时也持有一部分 expert（8 台单体和 4 台单体时持有全部 expert）。
  rank 0 的节点称为 **head**。head 还运行 API 的前端（front，API 入口）、操作面板（panel；即启动器，launcher），以及分发镜像的 registry。
- **8 台 Pendant 节点**（12 台的配置中为 4 台，8 台单体和 4 台单体中为 0 台；也支持任意 2〜8 台 Pendant）：持有其余的 expert，只负责这些 expert 的计算。每台 Pendant 用线缆与其中 1 台 TP 节点直连
  （1 台 TP 连 1 台 Pendant）。

**运行起来的流程非常简洁。**

1. 把未切分的基础源权重放到 **`head`（或指定的存储节点）的 `~/expertatlas/kimi31/source/`** 下（§6；面板顶部的 `Guide` 页面也有目录结构与下载命令示例）。
2. 在面板的 `[ LAUNCH ]`（或用 `k31-launch`）中先选 **① 使用的节点**、再选 **② 权重格式**，可点击 **`Check`** 单独执行启动前检查，随后点击 **`Start`** 启动（§9）。
3. **仅在首次启动时**，会自动向缺失镜像的节点推送引擎容器，并从 `source/` 自动切分、通过 200GbE RoCE 分发并校验各节点的权重（约 20 分钟；若 `head` 空间不足，可按 §8 用 CLI 每次放 1 种源权重依次切分）。**第 2 次及之后启动**时，各节点直接以只读方式打开本地文件，零网络重传、零磁盘写入，约 3.5 分钟就绪。

在使用 4 台 Pendant 的 **12 台的配置**中，要事先把 expert 切分成 EXL3 3bit 和 MXFP4（原样的 4bit）2 种形式。
常用的 expert（全部的 21 %，17,192 个）以 MXFP4 读取，其余以 EXL3 3bit 读取（**3/4 bit 混合**，§7“3/4 bit 混合”）。
精度比全部以 EXL3 3bit 读取更高。12 台时推荐这种方式。把 expert 全部换成 EXL3 3bit 也能运行
（§7“把 expert 换成 EXL3”）。

软件包的内容：

| 文件 | 内容 |
|---|---|
| `k31-<Version>.files.tar.zst` | Fiore-lab 编写的内容：引擎、Pendant 的守护进程（pexd）、前端、面板、启动器、启动脚本、权重工具；此外只有 2 个第三方部分：面板的字体、llguidance 的 `bin/libllguidance.so`（§15）。其中还包含 12 台 3/4 bit 混合的作者记录（§7），安装时会放入根目录。bootstrap 在 head 上用它和运行时组装 docker 镜像 `k31:<Version>`（§5） |
| `k31-bootstrap.sh` | 最初在 head 上只运行 1 次的脚本 |
| `k31-install.sh` | 用于安装、更换 Version、回退等的脚本（与 files 中的相同。运行前可以先阅读） |
| `topology.example.yaml` | 拓扑的示例（节点名称和地址是虚构的）。请改写成自己集群的内容（§4） |
| `K31_GUIDE_ja.md` | 日文版指南（本指南的原文） |
| `K31_GUIDE_en.md`、`K31_GUIDE_zh-CN.md` | 本指南的英文和简体中文翻译 |
| `K31_WEIGHTS_FORMAT_ja.md`（`K31_WEIGHTS_FORMAT_en.md`、`K31_WEIGHTS_FORMAT_zh-CN.md` 为英文和简体中文翻译） | 权重部件的格式。从源文件切分成部件的方法，映射、分配表、放置的格式，引擎检查的内容。用于不使用工具自行切分、校验时，或请 AI 协助时 |
| `README.md`、`README.ja.md`、`README.zh-CN.md` | 入口页面（英文、日文、中文）。在 GitHub 上首先显示 |
| `MANIFEST.json` | files 中的全部文件及其 sha256、配置格式的编号、runtime |
| `standard-map.bin` | expert 的放置方案（映射（map），83 KB）。用于 8 台 Pendant。在 §6 中放到 `source/maps/` |
| `pendant4-map.bin` | expert 的放置方案（映射，83 KB）。用于 4 台 Pendant（expert 为 3/4 bit 混合或 EXL3 3bit）。在 §6 中放到 `source/maps/` |
| `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md` | 许可证（§15） |
| `SHA256SUMS` | 以上各文件的 sha256 |

软件包中不含权重。原模型（Moonshot AI）、DSpark（Inferact 与 Red Hat AI 的 speculators 团队合作制作的草稿模型（draft））、
non-expert 的 EXL3 5bit（作者（Fiore-lab）为本软件包量化的权重）都从 Hugging Face 下载（§6）。

**下载软件包**：作者是 Fiore-lab，软件包放在 GitHub 上 `fiore-labo/ExpertAtlas-Kimi-K3.1-Pro` 的发布页
（Releases）中。问题和缺陷请提交到该仓库的 Issues。在 head 上，把发布页的所有文件下载到同 1 个文件夹中：

    v=<Version>; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                       # 应全部为 OK

## 2. 需要准备的东西

### 机器与布线

- 4 台、8 台、12 台或 16 台 DGX Spark（GB10）。其中 1 台作为 head。如果把源权重全部放在 head 上，16 台需要约 1.71 TB、12 台约 1.75〜2.85 TB、8 台约 3.54 TB 的空闲空间，所以请选用 SSD 为 4 TB 的型号。4 台时 1 台放不下，要分散到多台节点（见下文“磁盘”）。
- **TP 节点**（8 台，TP4 单体为 4 台）：把 CX7 的其中一个端口接到 200G 交换机上（用于 TP 之间的通信，NCCL）。
  4 台时也可以不用交换机，采用直连环网（§4.1）。
- **8 台单体、4 台单体**：不使用 Pendant，因此不需要其他线缆。
- **8 台 Pendant 节点**（16 台的配置）：用 CX7 的另一个端口与其中 1 台 TP 节点直连。8 台 TP 节点各连 1 台 Pendant。
  TP 一侧也使用它的另一个端口。
- **12 台的配置**（expert 使用 3/4 bit 混合或 EXL3 3bit，4 台 Pendant）：Pendant 与 4 台 TP 节点各直连 1 台。
  `pendant4-map.bin` 的前提是 Pendant 连接在 **TP 的 rank 2、5、6、7** 的节点上。
  哪台节点对应哪个 rank 由拓扑决定（§4），所以布线可以自由安排。把连了 Pendant 的 4 台 TP 节点，
  写在 `roles.tp_nodes` 的第 3、6、7、8 个位置（第 1 个是 head，即 rank 0。head 上不连 Pendant）。
- 所有节点都能通过**管理网络**（ssh）访问到。

在示例集群（`topology.example.yaml`）中，NCCL 使用 `enp1s0f1np1`（RDMA 设备 `rocep1s0f1`），Pendant 链路使用
`enp1s0f0np0` 和 `enP2p1s0f0np0`（`rocep1s0f0` 和 `roceP2p1s0f0`。在 DGX Spark 上，1 个端口会显示为 2 个半边）。

### 软件（所有节点）

- DGX OS（含驱动）。
- docker 和 NVIDIA Container Toolkit。使用 GPU 的容器必须能**不加 sudo** 运行（把用户加入 docker 组）。
- python3。head 上还需要 zstd。拓扑的 YAML 由容器内的 Python 读取，宿主机不需要 PyYAML。
- head 能访问互联网（安装时构建运行时：Docker Hub、NVIDIA 的 CUDA 软件源、Ubuntu、PyPI；权重来自 Hugging Face）。
  软件包中的第三方软件只有面板的字体和结构化输出（默认开启）的语法引擎 llguidance（MIT，`bin/libllguidance.so`），
  运行时则直接从各发布方获取。
- 所有节点上有同名、同 uid 的用户。以该用户执行 `sudo -n true` 能成功（免密码 sudo。用于丢弃页缓存、
  创建 `/run/k31`）。
- 可选（有了更方便）：`ib_write_bw`（perftest。用来测量线缆的速度。没有也能运行）。

### 磁盘

| 节点 | 16 台的配置 | 12 台 · 3/4 bit 混合 | 12 台 · 仅 EXL3 3bit | 8 台 · TP8 单体（`exl3-2+arq`） | 4 台 · TP4 单体（`exl3-1+2+arq`） | 明细 |
|---|---|---|---|---|---|---|
| 源权重合计 | 约 1.60 TB | 约 2.62 TB | 约 2.62 TB | 约 3.31 TB | 约 3.65 TB | `pull-weights` 的下载量（§6） |
| head（源权重全部放在 head 时） | 约 1.71 TB | 约 2.85 TB（按顺序切分则约 1.75 TB） | 约 2.7 TB（按顺序则约 1.71 TB） | 约 3.54 TB | 约 4.19 TB（4 TB 机型也放不下，需分散放置） | 源权重（原模型 1.56 TB、DSpark 5 GB、non-expert 的 EXL3 5bit 34 GB。12 台的配置还有 EXL3 3bit 的 expert 1.02 TB；8 台和 4 台还有 EXL3 2bit 684 GB、ARQ R1 341 GB、ARQ R2 681 GB，4 台另有 EXL3 1bit 344 GB）＋ head 自己的部件（part） |
| 其他 TP 节点 | 约 110 GB | 约 215 GB | 约 110 GB | 约 230 GB | 约 540 GB | 部件（§7）或 Slice-8 |
| Pendant 节点 | 约 103 GB | 约 255 GB | 约 106 GB | — | — | 部件 |

- 16 台的配置中，head 需要约 1.71 TB（= 1.56 TiB）。`df -h` 中的 T 指 TiB（1 TB = 0.91 TiB）。head 的 `df -h` 中的 Avail 请以
  **1.7T 以上**（留有少许余量的值）为准。
- 源权重通常放在 head 上。head 放不下时，**可以按文件夹分散放到多台节点**（`--source-nodes`，§6）。head 也可以兼作存储节点。
  8 台单体和 4 台单体时，存储节点要从 TP 节点中选择。
  - 文件夹不能再拆分，因此存放原模型（1.56 TB）的节点需要同时容纳原模型和它自己的 Slice-8：4 台单体约 2.1 TB，
    **必须有 1 台 4 TB 机型**（其余 3 台用 2 TB 机型即可）；8 台单体约 1.8 TB，按计算 2 TB 机型也放得下，但余量只有约 0.1 TB。
- 切分之后，可以删除源权重（§7“切分之后”）。但更改配置后重新切分时还会用到。
- 在 12 台的配置中，EXL3 expert 的源权重（1.02 TB）也要放在 head 上。与原模型同时放置时为上表中的值；每次只放 1 个、
  按顺序切分，则需要的空间更少（§8“存储空间不足时”）。
- 在 3/4 bit 混合中，各节点上同时放置 EXL3 3bit 和 MXFP4 两种 expert 部件。启动时只读取分配表选中的那部分。

## 3. 事先准备（所有节点）

bootstrap 只检查这些项目，不会替你修复。如有不满足的项目，它会输出该节点的名称和 `NG:` 后的原因，然后停止。

1. **确定根目录（root）**。所有节点使用相同的绝对路径（默认是 `/home/<user>/expertatlas/kimi31`）。文件夹由 bootstrap 在所有节点上
   自动创建，无需手工创建；只需确认该用户对上级文件夹有写入权限。

2. **让 docker 无需 sudo**：执行 `sudo usermod -aG docker <user>` 后，重新登录。
3. **免密码 sudo**：`sudo -n true` 必须能成功（例如在 `/etc/sudoers.d/` 中写入 `<user> ALL=(ALL) NOPASSWD: ALL`）。
4. **ssh**：从 head 能用该用户的密钥免密码登录所有节点（包括 head 自身）。此外，请用 §4 拓扑中要填写的
   **管理地址（IP）逐台登录 1 次**，确认主机指纹（这样会以 IP 的形式记录到 head 的 `~/.ssh/known_hosts` 中）。
   用主机名登录留下的记录不算数。

       for a in <all management addresses>; do ssh $a hostname; done  # 在 head 上执行。首次登录的节点请确认后回答 yes

5. **CX7 的地址**：事先用 netplan 等工具设置好 NCCL 的地址（TP 节点），有 Pendant 时还包括线缆两端的地址。
   每条线缆使用不同的网段（示例中为 10.2.<TP 的 rank>.1 和 .2）。部件的分发也经由这些地址。
   接交换机的 TP 节点示例（`enp1s0f0np0` 一行只用于有 Pendant 线缆的节点；地址因节点而异；仅当交换机端口也支持巨型帧时才写 `mtu: 9000`）：

       # /etc/netplan/60-k31-cx7.yaml
       network:
         version: 2
         ethernets:
           enp1s0f1np1: {addresses: [10.0.1.10/24], mtu: 9000}
           enp1s0f0np0: {addresses: [10.2.0.1/24], mtu: 9000}

       sudo chmod 600 /etc/netplan/60-k31-cx7.yaml && sudo netplan apply

6. **端口**：在 head 上空出 8131（API）、8141（面板）、127.0.0.1:5000（registry）。使用无推理时的 GPU 时钟（§11）时，
   还要空出各节点的 8139（只接受来自 head 的请求）。

## 4. 编写拓扑

拓扑（`topology.yaml`）描述集群中不会变化的事实（节点、地址、设备）。复制软件包中的 `topology.example.yaml`，然后改写。

    cp topology.example.yaml my-topology.yaml

各项的含义（带注释的示例。名称和地址是虚构的）：

```yaml
schema: 1                         # 必须为 1
user: k31                         # 所有节点的用户名
host_root: /home/k31/expertatlas/kimi31       # 根目录。不要用 ~，写绝对路径（与 bootstrap 的 --root 相同）
tz: UTC                           # 日志时间所用的时区（IANA 名称。见下文）
head: 0                           # head 节点的 id（TP 中的 1 台，即 rank 0）
nccl: {hca: rocep1s0f1, socket_ifname: enp1s0f1np1}      # TP 之间的 RDMA 设备和网络接口的名称
pendant_link: {devs: [rocep1s0f0, roceP2p1s0f0], ifnames: [enp1s0f0np0, enP2p1s0f0np0]}   # Pendant 链路（两边列出相同的数量）
registry_port: 5000               # head 上的 registry（仅限 127.0.0.1）
roles: {tp_nodes: "0 1 2 3 4 5 6 7"}    # 按 rank 顺序写出 8 台 TP 的 id。用引号括起、以空格分隔的字符串（第 1 个是 head）
nodes:                            # 全部 16 台
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: {addr: 10.0.1.10, gid: 3}, link: {addr: 10.2.0.1}}   # TP：NCCL 的地址和 GID 的编号
  - {id: 8, name: node-8, addr: 10.0.0.18, link: {addr: 10.2.0.2, peer: 0}}     # Pendant：线缆上的地址、所连 TP 节点的 id
  # ……（其余节点）
```

- `id` 是 0〜999 的整数，`name` 是用于显示的名称，`addr` 是管理地址（即 §3 第 4 步中记入 known_hosts 的地址）。
- `tz` 是 IANA 时区名称（如 `Asia/Tokyo`、`UTC`、`America/New_York`。完整列表见 `timedatectl list-timezones`）。
  用于引擎和启动器日志中的时间。请不要写 `JST` 这样的缩写（会被当作 UTC 处理）。
  省略时为 `Asia/Tokyo`。
- CX7 的端口分为 2 个半边，每个半边可能各有一个地址（例如 NCCL 端口的 2 个
  半边分别带有不同网段的地址）。`tp.addr` 填 `nccl.socket_ifname` 的地址，`link.addr` 填 `pendant_link.ifnames` 中
  第 1 个接口的地址。
- TP 节点写 `tp: {addr, gid}`。`gid` 是 NCCL 设备的 RoCE v2 GID 中、映射了 IPv4 地址的那一项的编号。各节点可能不同
  （作者的集群中，有的节点是 3，有的是 5。示例中全部是 3），因此要在 8 台 TP 节点上分别查询：

      d=/sys/class/infiniband/rocep1s0f1/ports/1
      for i in $(ls $d/gids); do t=$(cat $d/gid_attrs/types/$i 2>/dev/null); g=$(cat $d/gids/$i); \
        case "$t $g" in "RoCE v2 0000:0000:0000:0000:0000:ffff:"*) echo "gid $i $g";; esac; done

- 有 Pendant 线缆的节点写 `link`。Pendant 一侧写 `peer`（所连 TP 节点的 id），TP 一侧不写。
- **TP 的 rank** 就是在 `roles.tp_nodes` 中书写的顺序（第 1 个为 rank 0 = head）。映射决定了 Pendant 连在哪个 rank 的 TP 上
  （standard-map 为每个 rank 各 1 台，`pendant4-map.bin` 为 rank 2、5、6、7）。
  在 12 台的配置中，把连了 Pendant 的 4 台 TP 节点写在第 3、6、7、8 个位置。例如 TP 的 id 为 0〜7，
  Pendant 连在 id 为 1、2、3、4 的 TP 上，则写 `tp_nodes: "0 5 1 6 7 2 3 4"`。
  即使是 16 台的集群，用 `pendant4-map.bin` 启动时，也只使用 rank 2、5、6、7 上的 Pendant（其余 4 台闲置）。
- 如果示例中有 `roles.pendant_links`，那是旧格式的遗留，现在不再使用（可以删除）。
  使用哪些 Pendant，由启动时选择的 expert 部件决定（§9）。

### 4.1 无交换机 4 台 DGX Spark 直连环网（`TOPOLOGY=auto` / `ring4`）

4 台配置（`TP4` 单体 Slice-8）同样支持**不使用 200GbE 交换机**、以 4 根 200 Gb/s 线缆将 4 台 NVIDIA DGX Spark 直连成环运行（引擎、权重、高精度双遍解码、原生视觉与控制面板完全一致；RoCE 解码集合通信与 Prefill all-to-all 自动通过两侧相邻节点以双条带两跳中继对向节点的数据）。

1. **交叉布线与每半边独立 `/24` 网段**：
   - 将每台节点的**端口 0（`enp1s0f0np0` / `enP2p1s0f0np0`）连接到下一台节点的端口 1（`enp1s0f1np1` / `enP2p1s0f1np1`）**（不可 0 对 0 或 1 对 1，否则 NCCL 子网感知路由无法匹配设备）。
   - 每根线缆的每个 PCIe 半边分配独立的 `/24` 网段（4 根线 × 2 半边 = 8 个 `/24`，MTU 9000），并在全部 4 台节点安装 `lldpd`（`sudo apt install lldpd`）。SSH 与 TCP 握手通过管理网（`addr`）进行，对向节点之间无需直连线缆。
   - 单台节点的 netplan 示例（线缆两端使用不同地址；其他节点按同样形式填写各自的地址）：

     # /etc/netplan/60-k31-cx7.yaml (node-0)
     network:
       version: 2
       ethernets:
         enp1s0f0np0:   {addresses: [172.16.88.1/24], mtu: 9000}
         enP2p1s0f0np0: {addresses: [172.16.89.1/24], mtu: 9000}
         enp1s0f1np1:   {addresses: [172.16.92.2/24], mtu: 9000}
         enP2p1s0f1np1: {addresses: [172.16.93.2/24], mtu: 9000}

2. **环网 `topology.yaml`**：
   - 设置 `topology: auto`（或 `ring4`）并将各节点设为 `tp: true`（可省略 `nccl` 与 `pendant_link`）。在 `auto` 模式下，每次 `check`、`topology-check` 与启动都会通过 LLDP 与 `/24` 自动校验环网布线，并在保持 `head` 为 rank 0 的前提下按物理环顺序自动排列节点（可通过 `~/expertatlas/kimi31/bin/k31ctl topology` 查看判定结果）。

```yaml
schema: 1
user: k31
host_root: /home/k31/expertatlas/kimi31
tz: UTC
head: 0
topology: auto
roles: {tp_nodes: "0 1 2 3"}
nodes:
  - {id: 0, name: node-0, addr: 10.0.0.10, tp: true}
  - {id: 1, name: node-1, addr: 10.0.0.11, tp: true}
  - {id: 2, name: node-2, addr: 10.0.0.12, tp: true}
  - {id: 3, name: node-3, addr: 10.0.0.13, tp: true}
```

3. **带 Arm 获取栅栏（Acquire Fence）的 NCCL（环网推荐）**：
   - 在全部 4 台节点的 `~/fenced-nccl/libnccl.so.2.30.7` 放置合入 `NVIDIA/nccl#2393`（commit `05d026f4`，针对 `sm_121` 编译的 `v2.30.7-1`）的 `libnccl.so.2.30.7` 后，`k31ctl.sh` 会在 `ring4` 启动时自动挂载并预加载。
   - 不放置时，会使用运行时自带的 NCCL 启动。为防止长时间运行时无提示地停住，环网配置强烈建议放置（接交换机时不使用）。
   - 构建方法（在 1 台 DGX Spark 上构建，再复制到 4 台；需要 CUDA Toolkit 和 git）：

         git clone -b v2.30.7-1 https://github.com/NVIDIA/nccl.git && cd nccl
         git fetch origin 05d026f4685c1c15f53f8f76af91766e3e0eb4b6 && git cherry-pick -n FETCH_HEAD
         make -j src.build CUDA_HOME=/usr/local/cuda NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"
         mkdir -p ~/fenced-nccl && cp build/lib/libnccl.so.2.30.7 ~/fenced-nccl/

## 5. 安装（bootstrap）

在 head 上，以 §3 中的用户身份（不加 sudo）运行。

    sha256sum -c SHA256SUMS                       # 应全部为 OK（缺少任何 1 个文件都会失败）
    bash k31-bootstrap.sh k31-<Version>.files.tar.zst --topology my-topology.yaml      # 更改了根目录时，加上 --root <root>
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check    # 把拓扑与实际节点进行核对

如果把根目录从 `~/expertatlas/kimi31` 改到了其他位置，请把本指南中的 `~/expertatlas/kimi31` 全部换成该根目录（`<root>/bin/` 下的命令
作用于它自己所在的根目录）。

bootstrap 做的事情：

1. 在 head 上组装镜像：从各发布方获取并构建运行时（`k31-runtime:r4`，几分钟，需要互联网），再把 files 的内容放在其上，成为
   `k31:<Version>`。每个文件都与 `MANIFEST.json` 中的 sha256 核对（`ASSEMBLED k31:<Version>`）。运行时只构建一次，之后的
   Version 会沿用。
2. 检查所有节点：docker、NVIDIA Container Toolkit、sudo、python3、根目录、uid。每台都显示 `ok` 即为通过。
   同时在所有节点的根目录下创建文件夹（`weights/parts`、`s8_cache`、`logs`、`dev`，存储节点上还有 `source/maps`）。
   同时用 sudo 在所有节点上放置 `/etc/tmpfiles.d/k31.conf`（每次 OS 启动时创建 `/run/k31` 的配置）。
3. 创建启动器专用的 ssh 密钥，并在所有节点的 `~/.ssh/authorized_keys` 中添加 1 行（显示 `key added`，第 2 次起显示 `key kept`。
   添加之前的文件保留为 `authorized_keys.bak-<date>-pre-k31launcher`）。
4. 创建 `<root>/conf/k31.conf`（启动配置）。`MIGRATED {"commented": {}, "set": {}, "already": 7}` 表示配置格式
   已经是本 Version 的格式（格式编号 7）（全新安装时会这样显示）。这个编号不是 Version 的名称，
   只在配置格式有变化的 Version 中增加。
5. 在 head 上运行 registry（其镜像来自 Docker Hub），把镜像分发到所有节点并校验（`VERIFIED <Version> on every node (16)`）。分发的几分钟内
   输出会停住，结束后各节点的行会一起显示。
   如果镜像已经在所有节点上（如第 2 次运行），则不再分发，也不会显示这一行。
6. 运行启动器（`LAUNCHER k31:<Version> on 8141: stopped`）。最后的 `stopped` 是引擎的状态（启动器本身在运行）。
   同时把映射（`standard-map.bin`、`pendant4-map.bin`）放到 head 和存储节点的 `source/maps/`，并在所有节点上安装无推理时
   GPU 时钟的常驻程序（`k31_clockd`，§11）。

**全新安装时，最后会以下面 2 行 ERROR 结束（退出码 1）。这是正常的**（因为还没有部件）：

    ERROR EXPERTS: expert の部品を選ぶ（起動画面）
    ERROR installed. Before the first start (normal on a new install): download weights onto designated storage node(s) with '…/k31-install.sh pull-weights --profile <tp4|tp8|tp8-pen4|tp8-pen8>' …

（第 1 行中 `expert の部品を選ぶ（起動画面）` 的意思是：选择 expert 的部件（启动页面）。）

如果 ERROR 只有这 2 行，就是成功。若有其他 ERROR，请按其中写明的原因修正，然后再次运行 bootstrap。
重新运行不会删除密钥、配置和权重。

**topology-check** 检查各节点的用户、根目录、NCCL 地址、GID、线缆地址，并对 Pendant 线缆执行 ping。
最后显示 `TOPOLOGY OK` 即为通过。`NG:` 的含义：

| 输出 | 含义 |
|---|---|
| `NG:user` | 拓扑中的 `user` 与该节点的用户不一致 |
| `NG:no-<root>` | 该节点上没有根目录，或无法创建（§3 第 1 步） |
| `NG:tp-addr-not-<address>` | NCCL 的网络接口上没有拓扑中写的地址 |
| `NG:gid-<number>-not-RoCEv2-IPv4` | 该 GID 编号对应的不是 RoCE v2 的 IPv4（按 §4 的查询方法修正编号） |
| `NG:link-<address>-not-here` | 该节点上没有线缆的地址 |
| `cable … NG:no-answer` | ping 不到线缆的另一端（检查布线、地址、`peer`） |
| `NG:ssh`、`NG:no-answer` | 无法通过 ssh 登录该节点 |

安装后如需修改拓扑，请直接修改 `~/expertatlas/kimi31/conf/topology.yaml`，然后重新运行 topology-check
（如果给 bootstrap 传入另一个 my-topology.yaml，它会显示“is there and differs”并停止）。

打开面板：在浏览器中打开 `http://<head management address>:8141/panel`。用顶部的切换按钮选择“Inference”（推理）、“Architecture”（配置）、“Links”（连接）、
“Engine settings”（引擎设置）、“Guide”（使用说明）页面。英文显示的地址是 `http://<head>:8141/panel?lang=en`。

**面板和 API 没有身份验证**。请只在可信的局域网（LAN）内使用，不要暴露到互联网上。

## 6. 获取权重

**各配置所需的权重**

| 权重 | 16 台（TP 8 + Pendant 8，expert 为 MXFP4） | 12 台 · 3/4 bit 混合（TP 8 + Pendant 4。推荐） | 8 台 · TP8 单体（`exl3-2+arq`） | 4 台 · TP4 单体（`exl3-1+2+arq`） |
|---|---|---|---|---|
| 原模型（1.56 TB） | 需要（non-expert、输出层、路由器、DSA、Vision、expert 全部） | 需要（non-expert、输出层、路由器、DSA、Vision 及 MXFP4 的 expert） | 需要（non-expert、输出层、路由器、DSA、Vision 从这里切分） | 需要（同左） |
| DSpark（5 GB） | 需要（不使用 DSpark 运行时不需要） | 同左 | 同左 | 同左 |
| non-expert EXL3 5bit（34 GB） | 可选（decode 约快 20 %） | 推荐 | 必需（满足内存容量） | 必需（满足内存容量） |
| EXL3 3bit expert（1.02 TB） | 不需要 | 需要（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)） | 不需要（仅单用 EXL3 3bit 时需要） | 不需要 |
| EXL3 2bit expert（684 GB） | 不需要 | 不需要 | 需要（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit)） | 需要（同左） |
| EXL3 1bit expert（344 GB） | 不需要 | 不需要 | 不需要 | 需要（[`fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit)） |
| ARQ R1 3bit 残差（341 GB） | 不需要 | 不需要 | 需要（[`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit)） | 需要（同左） |
| ARQ R2 4bit 残差（681 GB） | 不需要 | 不需要 | 需要（[`fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit)） | 需要（同左） |
| 映射 | `standard-map.bin`（本软件包） | `pendant4-map.bin`（本软件包） | 不需要（Slice-8 等分） | 不需要（Dual-Half Slice-8） |

- 即使是 12 台的配置，也需要完整的原模型。原模型的文件按层把 expert 和 non-expert 放在同 1 个文件中
  （96 个 safetensors 中的 92 个。1 个文件中含 expert 约 15.7 GB、non-expert 约 1.3 GB），无法只挑出 non-expert
  下载。
- 如果 head 上无法同时放下原模型和 EXL3 的 expert，就每次放 1 个、按顺序切分（§8“存储空间不足时”）。

以下是 16 台配置的放置方法。12 台配置还请参阅后面的“12 台配置需要追加的内容”。

在 §5 通过之后再开始下载，就不会在下载完之后才发现集群有问题（下载耗时较长，可以与其他工作
并行进行）。在 head 的 `<root>/source/` 下，按以下路径放置（3 个文件夹和 1 个文件）。

| 放置位置 | 内容 | 获取来源 |
|---|---|---|
| `source/original/Kimi-K3.1-Pro/` | 原模型（1.56 TB，111 个文件。non-expert 为 BF16，expert 为 MXFP4） | Hugging Face [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e)，revision（commit）`d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| `source/dspark/Kimi-K3.1-Pro-DSpark/` | DSpark（小型的草稿模型。由 Inferact 与 Red Hat AI 的 speculators 团队合作制作。5 GB，5 个文件。下载后连同 `.gitattributes` 共 6 个文件） | Hugging Face [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f)，revision（commit）`e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f`（之前的 `-preview` 是另一个模型。比这个更新的 revision 只改动了 README，与列表不符） |
| `source/ne-exl3-v3/` | non-expert 的 EXL3 5bit 和输出层的 EXL3 6bit（34 GB，188 个文件）。为本软件包量化而成。如果 non-expert 和输出层都用 BF16，则不需要（见下文“non-expert 用 BF16 还是 EXL3 5bit”） | Hugging Face [`fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| `source/maps/standard-map.bin` | expert 的放置方案（映射）。决定哪些 expert 放在 TP 上、哪些放在哪台 Pendant 上 | 本软件包中的 `standard-map.bin` |

**从 Hugging Face 下载**（示例。使用 huggingface_hub 的 CLI `hf`）：

    sudo apt install pipx && pipx install huggingface_hub && pipx ensurepath   # DGX OS 上不能直接使用 pip install。如果找不到 hf，请重新登录
    hf download moonshotai/Kimi-K3.1-Pro --revision d9e99b0792a5e93b78ea9bea62a68167e36ddd9e \
      --local-dir ~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro
    hf download Inferact/Kimi-K3.1-Pro-DSpark --revision e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f \
      --local-dir ~/expertatlas/kimi31/source/dspark/Kimi-K3.1-Pro-DSpark
    # non-expert 的 EXL3 5bit（仅在使用时）：先下载到别处并校验，再把 ne-exl3-v3 移到根目录下
    hf download fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit --local-dir ~/k31-ne5
    (cd ~/k31-ne5 && sha256sum -c SHA256SUMS) && mv ~/k31-ne5/ne-exl3-v3 ~/expertatlas/kimi31/source/

- 如果模型页面要求登录（`hf auth login`）或同意使用条款，请照做。
- 在之前已装有其他 `hf` 的节点上，pipx 可能不会创建 `hf` 的链接（会显示“symlink missing or pointing to
  unexpected location”）。请用 `hf version` 确认是否为 2.x 版本，如果不是，请使用 pipx 安装的
  `~/.local/share/pipx/venvs/huggingface-hub/bin/hf`。
- 对 EXL3 5bit 执行 `mv` 之后，`~/k31-ne5` 中剩下的 LICENSE、README.md、SHA256SUMS、`.cache/` 都不再需要（可以删除。
  该 LICENSE 与原模型文件夹中的 LICENSE 内容相同）。
- 上述文件数不含 `.gitattributes` 等以“.”开头的文件（原模型下载后为 112 个文件，DSpark 为
  6 个文件）。以“.”开头的文件不参与校验，留着也没关系。
- `--local-dir` 中生成的 `.cache/` 也不计入（留着也没关系）。
- 如果 head 无法连接互联网，请在另一台机器上下载，然后把整个文件夹（不改变文件名和大小）
  用 rsync 等方式传到 head 上的相同路径。

**映射**（2 个）由 bootstrap 自动放到 head 和存储节点的 `source/maps/`。只有需要手工重新放置时，才在软件包所在的文件夹中执行：

    mkdir -p ~/expertatlas/kimi31/source/maps && cp standard-map.bin pendant4-map.bin ~/expertatlas/kimi31/source/maps/

**12 台配置需要追加的内容**（3/4 bit 混合，或 expert 全部使用 EXL3 3bit，用 4 台 Pendant 运行）：

    # EXL3 3bit 的 expert（1.02 TB）：先下载到别处并校验，再把 exl3-3-v3 移到根目录下
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit --local-dir ~/k31-x3
    (cd ~/k31-x3 && sha256sum -c SHA256SUMS) && mv ~/k31-x3/exl3-3-v3 ~/expertatlas/kimi31/source/

- 放置位置为 `source/exl3-3-v3/`（1,472 个文件）。软件包内置了文件名和大小的列表，放好后就会被登记。
- 映射使用 `pendant4-map.bin`（见上文“映射”）。
- 如果 head 上无法与原模型同时放置，请按 §8“存储空间不足时”的顺序进行。

**8 台（TP8 单体 `exl3-2+arq`）与 4 台（TP4 单体 `exl3-1+2+arq`）所需追加权重（或使用 `pull-weights` 自动下载）**：

使用 `k31-install.sh pull-weights` 可无需在宿主机安装 `pipx`，直接将配置所需的全部权重下载到指定权重存储节点（`--source-nodes`，支持按文件夹分布到多台节点）的 `<root>/source/` 下并完成 SHA256 校验：

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp8 --source-nodes "0"   # 8 台 TP8（无 ARQ 纯 2-bit 用 tp8-exl3-2，4 台 TP4 用 tp4，12 台用 tp8-pen4）

分散到多台节点时，用 `--on <键>=<节点 id>` 指定哪个文件夹放到哪台节点（在终端中不加 `--on` 运行时，会逐项询问）。
4 台 TP4 中只有 0 号节点是 4 TB 机型时的示例：

    ~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4 --source-nodes "0,1,2,3" \
      --on original=0 --on exl3-2=1 --on ne-exl3=1 --on dspark=1 --on arq-r2=2 --on exl3-1=3 --on arq-r1=3

- 下载前，可用 `pull-weights --list` 查看键和大小的列表；同一命令加上 `--dry-run` 则只检查放置位置和可用空间。
- 中途断开时，再次运行同一命令即可：已校验的文件会跳过，从中断处继续下载。
- 使用 Hugging Face 令牌时，把它放在环境变量 `HF_TOKEN` 中运行，或用 `--hf-token-stdin` 从标准输入传入（不会出现在命令行中）。
- 首次启动时，直接从各存储节点切分并分发。

若手动使用 `hf download`，校验后移入 `<root>/source/`（各 1,472 个文件）：

    # 8 台 TP8 与 4 台 TP4 共用：exl3-2-v3（684 GB）、arq-k2r1（341 GB）、arq-k2r2（681 GB）
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit --local-dir ~/k31-x2 && (cd ~/k31-x2 && sha256sum -c SHA256SUMS) && mv ~/k31-x2/exl3-2-v3 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit --local-dir ~/k31-r1 && (cd ~/k31-r1 && sha256sum -c SHA256SUMS) && mv ~/k31-r1/arq-k2r1 ~/expertatlas/kimi31/source/
    hf download fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit --local-dir ~/k31-r2 && (cd ~/k31-r2 && sha256sum -c SHA256SUMS) && mv ~/k31-r2/arq-k2r2 ~/expertatlas/kimi31/source/
    # 仅 4 台 TP4 追加：exl3-1-v3（344 GB）
    hf download fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit --local-dir ~/k31-x1 && (cd ~/k31-x1 && sha256sum -c SHA256SUMS) && mv ~/k31-x1/exl3-1-v3 ~/expertatlas/kimi31/source/

如果从作者处收到了追加权重包（`k31-weights-extra-<date>/`），执行 `sha256sum -c SHA256SUMS` 之后，
把其中的 `ne-exl3-v3/` 和 `maps/standard-map.bin` 放到相同路径，就不需要再从 Hugging Face 下载 EXL3 5bit。

**non-expert 用 BF16 还是 EXL3 5bit**：

- non-expert 可以用 BF16 运行（即原模型本身，无需额外下载）。
- 如果下载 Hugging Face 上的 `fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit`（34 GB）并使用 EXL3 5bit，
  精度几乎不变，输出速度（decode）约提高 20 %。由于占用的内存更少，可以容纳更多 KV（记住上下文的内存）。
  读入速度（prefill）两者几乎相同。
- 两者都能以全新安装时的默认值（上下文上限 1M、DCP 4）启动。KV 的默认值：BF16 为 1,048,576 个位置，EXL3 5bit 为
  1,310,720 个位置。

| | non-expert BF16 | non-expert EXL3 5bit |
|---|---|---|
| 获取方式 | 包含在原模型中 | 从 Hugging Face 下载 34 GB |
| 精度（与 BF16 的 KL，自然文本） | 基准 | 0.0017（同样用 BF16、仅改变计算顺序时的差异为 0.0011） |
| 第 1 位 token 的一致率 | — | 99.1 %（仅改变计算顺序时为 99.2 %） |
| prefill（32K） | 993 tok/s | 1,005 tok/s |
| decode（64K，使用 DSpark） | 25〜28 tok/s | 32〜34 tok/s |
| 上下文长度（全新安装时的默认值） | 1M（KV 1,048,576，DCP 4）。启动后 TP 节点的空闲内存约 8 GB。处理 13.4 万 token 的 prompt 期间也基本相同 | 1M（KV 1,310,720，DCP 4） |

以上数字是在作者的集群（TP 8 台 + Pendant 8 台，expert 为 MXFP4）上测得的。输出层（head）用 BF16 还是 EXL3 6bit，
速度几乎没有差别。使用 EXL3 6bit 时同样需要 ne-exl3-v3。

**确认方法**：软件包内置了这 4 项的文件名和大小列表。放到上述路径后，启动器会在后台比对并
登记（即使不打开面板，放好后约 1 分钟即可）。结果可以用
`~/expertatlas/kimi31/bin/k31-weights status` 查看（如果 1 项都还没有登记，status 不会输出任何内容）。

- 与列表一致的项不需重新读取，会立即变为“Registered”（已登记）。
- 位于上述路径但不一致的项（复制尚未完成、revision 不同）会显示“Does not match the list”（与列表不符），不会被使用。请确认复制是否已完成，
  以及 Hugging Face 的 revision（commit）是否与上面相同（下载时是否加了 `--revision`）。
- 放在上述路径以外的文件夹，如果 5 分钟内没有变化，会被登记为新的源权重（这种情况下不保证质量）。

## 7. 什么是切分、为什么需要切分、切分之后

**切分**（cut）是指：从源权重（从 Hugging Face 下载的原样文件）中，只取出各节点负责的那一部分，重新排列成引擎
可以直接读取的形式，放到该节点的 SSD 上。head 读取源权重并切分，再经 CX7 发送到各节点。
接收的节点逐个文件核对 sha256 之后再放置。切分得到的东西称为 **部件**（part）。
启动之前需要做 1 次这一步（§8）。

为什么需要切分：

- **1 台装不下**：原模型有 1.56 TB，而 1 台的内存是 128 GB。只能由 16 台分别持有。
- **每台需要的部分不同**：TP 的 rank r 只使用 non-expert 矩阵中的第 r 个 1/8，以及自己负责的 expert。
  Pendant 只使用映射中分配给自己的 expert。如果直接使用源文件，每次启动时
  所有节点都要读取 1.56 TB。
- **加快启动**：预先只切分 1 次并放到各节点上，启动时各节点只需读取自己的那一份（100 GB 左右）
  （启动约 3.5 分钟）。
- **可以选择格式**：non-expert 可选 BF16（原样）或 EXL3 5bit（decode 约快 20 %，占用内存更少，省下的部分可分给 KV。§6），
  输出层（lm_head）可选 BF16 或 EXL3 6bit，expert 为 MXFP4（原样）。使用哪种在启动时选择。

切分得到的东西称为 **部件**。部件按种类分别制作，放在各节点的 `<root>/weights/parts/<part>/` 中。
部件的记录（内容清单、各节点的状态）位于 head 的 `<root>/weights/catalog/`。
部件文件的内容（张量的切分方法与排列、映射和分配表的格式、引擎在启动时检查的内容）写在
`K31_WEIGHTS_FORMAT_zh-CN.md` 中。不使用工具自行切分时，或要适配工具不支持的配置时，请阅读该文档。

| 部件 | 内容 | 放置的节点 | 1 台的大小 |
|---|---|---|---|
| `base` | non-expert BF16、输出层 BF16、DSA（长上下文的索引）、模型的配置文件 | 8 台 TP | 20 GB |
| `ne5` | non-expert EXL3 5bit | 8 台 TP | 6 GB |
| `head6` | 输出层 EXL3 6bit | 8 台 TP | 0.1 GB |
| `dspark` | DSpark | 8 台 TP | 5 GB |
| `experts-<format>-<assignment id>` | expert（TP 的部分和各 Pendant 的部分）及映射 | 8 台 TP，以及映射所用的 Pendant | TP 78 GB，Pendant 103 GB |

- `base` 始终需要（因为 EXL3 是在 BF16 的基础上替换其中一部分来读取的）。
- expert 部件名称中的“分配 ID”（assignment id）是映射中 Pendant 的数量以及“哪个 expert 放在哪里”的表的 sha256 的前 8 位
  （不包含 Pendant 所连的 rank。`K31_WEIGHTS_FORMAT_zh-CN.md` §5）。
  standard-map 的分配 ID 是 `58d9739e`，部件名称为 `experts-mxfp4-58d9739e`。`pendant4-map.bin` 的分配 ID 是 `957a2cfd`，
  部件名称为 `experts-exl3-3-957a2cfd`。
- 部件与制作时的拓扑（TP 的 rank 顺序、哪台 Pendant 连在哪台 TP 上）绑定。
  如果更换了节点或改接了线缆，请重新制作部件。
- 部件由 head 从源权重切分，经 CX7 发送到各节点。接收的节点逐个文件核对 sha256 之后再放置。
- **把 expert 换成 EXL3**（12 台配置）：expert 除了 MXFP4 之外，也可以制作成 EXL3 3bit。其源权重是作者量化的 EXL3
  expert（Hugging Face 上的 `fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit`，§6），放到 `source/exl3-3-v3/` 即会被登记。
  与映射 `pendant4-map.bin` 组合后，部件为 `experts-exl3-3-957a2cfd`（1 台 TP 上 expert 约 77 GB，1 台 Pendant 上
  约 106 GB），用 4 台 Pendant 即可运行。
  - 质量参考（作者的集群，与源权重比较）：自然文本中第 1 位 token 的一致率为 98.5 %（仅改变计算顺序时的下限为
    99.1 %），KL 为 0.0043（下限 0.0011）。如果 non-expert 也用 EXL3 5bit，则为 98.3 %、0.0046。
- **用 `pendant4-map.bin` 制作 MXFP4 的 expert**，是为了 3/4 bit 混合（部件 `experts-mxfp4-957a2cfd`，1 台 TP 上
  约 107 GB，1 台 Pendant 上约 148 GB）。如果全部以 MXFP4 读取，Pendant 的内存（128 GB）装不下。请不要只把这个部件
  选作 expert 来启动。

### 3/4 bit 混合（12 台时推荐）

在 12 台的配置中，要制作 2 个 expert 部件。两者都采用 `pendant4-map.bin` 的放置方案。

- `experts-exl3-3-957a2cfd`：EXL3 3bit
- `experts-mxfp4-957a2cfd`：MXFP4（原模型的 expert 原样）

启动时，按照**分配表**，每个 expert 只读取其中一种。

- 以 MXFP4 读取的占全部的 21 %（17,192 个），其余以 EXL3 3bit 读取。
- 改为 MXFP4 的 expert 从常用的开始选。使用随附的分配表时，改为 MXFP4 会使 TP 每台增加约 9.1 GB、Pendant 每台增加约 3.1 GB
  内存（用工具重新选择时，默认上限为 TP 8.7 GB、Pendant 3.0 GB）。

这里用到 3 个术语。

| 术语 | 含义 |
|---|---|
| **搭配**（combination） | 把同一映射的 EXL3 3bit 部件和 MXFP4 部件放在一起并命名 |
| **分配表**（allocation） | 规定哪些 expert 以 MXFP4 读取的表。1 个搭配可以有任意多个 |
| **放置**（placement） | 在映射的基础上，改动各 expert 在 TP 还是 Pendant 上计算的方案 |

软件包中包含作者的记录。在安装时（§5）和更换 Version 时（§11），只放入根目录中还没有的部分
（不会覆盖根目录中已有的文件）。

| 记录 | 内容 |
|---|---|
| 搭配 `combo-2980f3d5`“EXL3-3/4 · Pendant 4” | 上面的 2 个部件 |
| 分配表 `mix-17192-5c2a2313`（coding default） | 该搭配的第一个分配表 |
| 分配表 `mix-17192-3805ab5f` | 放置 `place-p4-25` 所用的分配表 |
| 分配表 `mix-17192-01e21cb9`（set A） | 按各 expert 误差的大小选出的分配表。下面的 KL 是用它测得的 |
| 放置 `place-p4-25`（coding default） | 让 Pendant 承担约 25 % 计算的放置。在作者的实测中，20〜25 % 最快 |
| 次数 `seed-ops8` | 选出上述分配表所用的、各 expert 的使用次数。只有次数，不含文本。启动时读取的学习数据的默认值 |
| 敏感度表 `arq_scores.bin` | 实时动态替换（Soft-Pin）所用的各 expert 初始分与 KL 敏感度，随附在镜像内 |

- 部件的名称由映射决定。只要用同一映射制作，在任何集群上名称都相同。2 个部件制作完成后（§8），
  即可直接使用这个搭配。
- 在启动页面中，expert 选择该搭配，“Placement”（放置）选择 `place-p4-25`（§9）。选择放置后，初始分配表就会变为该放置的
  分配表（`3805ab5f`）。
- **运行期间的实时动态替换（默认开启）**：启动后，后台线程会根据近期调用频率与 KL 敏感度从 NVMe 在 MXFP4 与 EXL3 3bit 之间实时升级或降级
  expert，全程不暂停 decode（§11）。按次数计的有效位数约为 3.7〜3.8 bpw，按路由权重平方与 KL 敏感度加权的实际质量约为 4.0+ bpw。
  如果在引擎设置中关闭“3/4-bit live swap”（`LIVE_MIX`），则保持启动时的分配表固定不变，可在 `[ BITS ]` 中手动重新选择（§11）。

质量和速度的参考（作者的集群。TP 8 + Pendant 4，non-expert EXL3 5bit，使用 DSpark，放置 place-p4-25）。

| | 全部 EXL3 3bit | 3/4 bit 混合 |
|---|---|---|
| 与原模型的 KL（代码与运维类文本。仅改变计算顺序时的下限约为 0.011） | 0.0286 | 0.0146（固定分配表） |

- 1 步的时间（上下文 16K，1 / 2 / 4 / 8 行）：59.7 / 70.7 / 92.2 / 121.65 ms。
- prefill（32K〜128K）：925〜950 tok/s。
- 持续 decode：25〜27 tok/s。
- 启动后的空闲内存：TP 4.6〜5.1 GB，Pendant 4.4〜5.6 GB。

### 切分之后

- **启动只使用部件。** 启动时不读取源权重。部件制作完成后，可以删除源权重。
  工具只会把记录标为“源权重不存在”并移到一旁（`SOURCE_GONE`），已制作的部件照常可用。
- **更改配置时需要重新切分。** 这时又需要源权重。

  | 更改的内容 | 需要重新切分的部件 | 需要的源权重 |
  |---|---|---|
  | Pendant 的台数（所用映射）。如 16 台 ↔ 12 台 | 只需 expert 部件（只要 8 台 TP 不变，`base`、`ne5`、`head6`、`dspark` 可照常使用） | MXFP4 的 expert 需要原模型，EXL3 的 expert 需要 EXL3 的源权重；另外都需要映射 |
  | 更换节点、改接线缆（TP 的 rank 顺序、哪台 Pendant 连在哪台 TP 上） | 全部 | 原模型（如有使用，还需要 DSpark、EXL3 的源权重） |

- 删除源权重之后如果要重新切分，需要再下载一次（原模型 1.56 TB，1 Gbps 下约 3.5 小时）。
  如果磁盘有余量，保留源权重会省事一些。
- 不同配置的 expert 部件可以同时保留（例如 `experts-mxfp4-58d9739e` 和 `experts-exl3-3-<ID>`）。如果各节点的磁盘上
  两者都有，只需在启动时选择即可切换配置，不需要重新切分（§9）。

## 8. 启动时自动切分权重与通过 CLI 预先切分

从 R3 起，面板中不再需要单独打开手动“Weights”切分标签页。只要按 §6 把未切分的基础权重和映射放到 `head` 的 `~/expertatlas/kimi31/source/` 下，
**在 `[ LAUNCH ]` 点击 `Start` 时就会自动切分、分发并校验所选节点上尚未放置的部件（或 8 台 TP8 单体的 `s8_cache/`）**（16 台约发送
1.6 TB、约 20 分钟，12 台 3/4 bit 混合约 2.7 TB；最初约 4 分钟 `head` 正在将约 114 GB 的 non-expert 切成 8 个 rank，进度保持 `0/8`，
请耐心等待，随后按 `1/8`、`2/8`…推进）。

- 仍可在**引擎停止状态**下使用 CLI（`k31-weights`）手工制作、校验或删除部件（若任何节点上引擎或其他 GPU 进程正在运行，或有节点无响应，
  工具会拒绝执行；切分时 `head` 最多使用 96 GB 内存）。
- 一旦各节点分发完成，后续启动均以只读方式直接读取本地文件，零网络重传、零磁盘写入；除非切换到尚未分发的新配置，否则即使删除 `head` 上的
  `source/` 也能直接启动。

### 存储空间不足时（每次只放 1 种源权重，按顺序切分）

部件可以按源权重分开制作。`base` 等只从原模型制作，EXL3 的 expert 部件只从 EXL3 的源权重和映射制作。
因此，当 head 上无法同时放下所有源权重时（12 台配置约需 2.7 TB），可以用 CLI 每次放 1 种、按顺序切分。

1. 放置原模型、DSpark（以及 EXL3 5bit）（§6），制作 expert 以外的部件：
   `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark`（如果没有下载 EXL3 5bit，则为 `base,dspark`）。
   如果采用 3/4 bit 混合，此时也制作 MXFP4 的 expert 部件
   （`~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format mxfp4`）。
2. 用 `~/expertatlas/kimi31/bin/k31-launch parts` 确认制作的部件已变为 `verified`。
3. 删除原模型的文件夹 `~/expertatlas/kimi31/source/original/Kimi-K3.1-Pro/`。DSpark 和 EXL3 5bit 的源权重也可以删除。
4. 把 EXL3 expert 的源权重和映射放到 `source/` 中，登记完成后（`k31-weights status`）制作 expert 部件：
   `~/expertatlas/kimi31/bin/k31-weights make experts --map pendant4-map --format exl3-3`
5. 制作完成后，EXL3 expert 的源权重也可以删除（更换映射重新切分时还会用到）。
   3/4 bit 混合的搭配在软件包的记录中，所以 2 个部件制作完成后即可直接使用（用 `k31-launch parts` 查看）。

按顺序进行时，head 所需的空闲空间在需求最大的第 1 步约为 1.71 TB（3/4 bit 混合因多了 MXFP4 部件，约为 1.75 TB）。在 16 台配置中（expert 也从原模型切分），
因为要使用完整的原模型，即使按顺序进行也需要约 1.71 TB。

## 9. 启动（“Inference”页面）

在“Inference”页面的 `[ LAUNCH ]` 卡片中，按 **① 选择节点（Nodes）** → **② 选择权重格式** 的顺序选择，再点击 **③ `Check` 或 `Start`**
（顶部栏的 **`Guide`** 标签页也提供了完整的目录结构、所需文件与启动说明）。

- **① Nodes（`使うノード`）**：通过预设按钮（`4 nodes`＝TP4 单体 / `8n`＝TP8 单体，无 Pendant 的 Slice-8 / `12n`＝4 台 Pendant 推荐配置 / `16n`＝全部 8 台 Pendant）或单选复选框（支持任意 2〜8 台 Pendant）选择要使用的 Pendant 节点。
- **② 权重格式与主要选项**：
  - **expert**：可选 `EXL3 3-bit + MXFP4 (3/4-bit mixed)`（12 台推荐）、`EXL3 3-bit`、`MXFP4 (4-bit)`（适用于 15〜16 台）、`EXL3 3-bit + ARQ`、`EXL3 2-bit + ARQ (Slice-8)`（8 台 TP8 单体专用）、`EXL3 1/2-bit + ARQ`（4 台 TP4 单体专用，`exl3-1+2+arq`）。
  - **non-expert**：`BF16` 或 `EXL3 5bit`（推荐：decode 约快 20 %，默认 KV 扩大为 1,310,720 token）。**head**（输出层）：`BF16` 或 `EXL3 6bit`。**DSpark**：`On` / `Off`。
  - **SpecTree**：开启 DSpark 时的草稿树验证模式（`Auto`〔推荐、默认〕/ `By config` / `On` / `Off`；运行中也可在 `[ NODE ]` 实时切换）。
  - **KV size** 与 **Concurrent inference**：可直接选择共享 KV 池总容量（`Auto` 或指定 token 数）及并发通道数（`1..8`）。
  - **提升名额**：可在启动前按配置指定提升到较高位宽并常驻的 expert 数量。输入框中已填入计算好的默认值，即引擎启动完成时可用内存（`MemAvailable`）约为 3 GB 的数量（在 Engine settings 页面可通过“Auto / Custom”按钮切换）。名额越多，以较高位宽常驻的 expert 越多，可用内存相应减少（任一节点的可用内存低于停止阈值（默认 2 GB）时全部停止）。设置项名称：4 台为 `PROMO_TP4_X2`（2bit）与 `PROMO_TP4_ARQ`（3/4bit），8 台单体为 `PROMO_TP8_ARQ`（3/4bit），12 台混合为 `PROMO_MIX_TP`（TP 侧的 4bit）与 `PROMO_MIX_PEN`（每台 Pendant 的 4bit）。
  - **▸ Advanced**（折叠高级项）：包含 **Set**（命名保存/调用预设）、**Placement**（12 台混合推荐 `place-p4-25`）、**Allocation**、**3/4-bit live swap**（默认 `On`）、**Usage data**（默认 `None`）。
- **③ `Check` 按钮与 `Start` 按钮**：
  - **`Check`（`チェック`）**：**在不执行传输与启动的情况下，单独运行点击 `Start` 时执行的同一套启动前检查**。包含配置/端口/KV 规则、节点×权重组合与 **128 GB 内存容量估算**，以及对全部所选节点的并行 SSH 检查（约 0.2 秒：RoCE 线缆链路、GPU 响应及无外部进程占用、实时 `MemAvailable`、引擎容器镜像层/清单校验、已切分权重文件的逐文件大小校验），显示 `Check OK` / `Check NG (cannot start)` 以及可展开的各节点 **`Details`** 明细。
  - **`Start`（`起動`）**：采用防误触 **连按 2 次**（第 1 次变为红色 `Start (confirm)`，8 秒内再按一次开始）。点击后首先执行完全相同的 `dist_check`；若 `NG` 则给出原因并停止；若 `OK` 则自动向缺失镜像的节点推送引擎容器（`k31:<Version>`）、自动切分并传输缺失权重（`distribute` 阶段），随后启动引擎（若均已就绪则零传输直接启动）。

更多细项可在顶部的“Engine settings”页面修改（保存在 `<root>/conf/k31.conf`，请勿手工编辑）。

各阶段（`check`〔→ 需分发时 `distribute`〕→ `caches` → `pendant` → `engine` → `drafter` → `front` → `smoke`）依次推进，权重已放置时约 3.5 分钟后 `[ NODE ]` 标签变为“Running”。

点击 `[ NODE ]` 中的“Health check”可执行 1 次简短推理测试（几秒内显示 `Inference OK` 即通过，记录在 `/run/k31/launcher.log`）。

### 用命令启动（不使用面板）

只用 `head` 上的 `k31-launch` 命令即可完成节点选择、权重选择、单独预检与启动（含缺失权重的自动切分与分发；调用与面板相同的 HTTP 接口，无需按 2 次）：

    # 示例 1：12 台推荐配置（TP8 + 4 台 Pendant、3/4bit 混合、EXL3 5bit、SpecTree Auto、实时替换开启）
    ~/expertatlas/kimi31/bin/k31-launch choose --pendants pen4 --format exl3-3+mxfp4 \
      --non-expert exl3-5 --head exl3-6 --dspark 1 --spec-tree auto --live-mix 1
    ~/expertatlas/kimi31/bin/k31-launch dist-check                  # 单独运行启动前检查（结论、预估内存、各节点状态）
    ~/expertatlas/kimi31/bin/k31-launch start --check               # 启动（未放置时自动切分分发）→ RUNNING 后执行正常性检查
    ~/expertatlas/kimi31/bin/k31-launch status                      # running (ready)

    # 示例 2：切换到其他配置
    # 16 台 MXFP4（TP8 + 8 台 Pendant）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants all --format mxfp4 --non-expert exl3-5
    # 8 台 TP8 单体，推荐（2/3/4-bit，Slice-8 + ARQ）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2+arq --non-expert exl3-5 --head exl3-6
    # 8 台 TP8 单体，纯 EXL3 2-bit（无需 ARQ 残差，适用于自制 EXL3 2-bit 权重等）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 8 --pendants none --format exl3-2 --non-expert exl3-5 --head exl3-6
    # 4 台 TP4 单体，推荐（1/2/3/4-bit 全部常驻，Slice-8 + ARQ）
    ~/expertatlas/kimi31/bin/k31-launch choose --tp 4 --pendants none --format exl3-1+2+arq --non-expert exl3-5 --head exl3-6
    # 4 台 TP4 运行期间 0 ms 在线切换单遍 / 高精度双遍解码（无需重启）：
    curl -X POST http://<head>:8131/v1/schedule -H 'Content-Type: application/json' -d '{"two_pass": true}'

- 如需事先用 CLI 显式切分部件，`k31-weights plan` / `k31-weights make`（§8、§13）仍可照常使用。
- 上下文长度、KV、DCP 等用 `k31-launch get` 查看，用 `k31-launch set KEY=VALUE` 修改（“From next start”项在 `k31-launch restart` 后生效）。
- 停止用 `k31-launch stop`，重新启动用 `k31-launch restart`（Ctrl-C 退出 `start` 不会中断启动，可用 `k31-launch status` 查看）。

## 10. 使用（API）

这是与 OpenAI 兼容的 API。请求发送到 head 的 8131 端口（前端）。

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "stream": true, "messages": [{"role": "user", "content": "こんにちは"}]}'

- 模型名称是设置中的“Model name”（模型名称）（默认 `kimi-k3.1-pro`）。可以用 `curl http://<head>:8131/v1/models` 确认。
  请求中的 `model` 不会被读取，所以任何名称都能通过。
- 回答之前会先输出思考（reasoning）（`reasoning_content`）。包括思考在内，到出现第一个回答可能需要几十秒，
  因此建议使用 `"stream": true`。思考的上限等可以在“Inference”页面的 [ REASONING CONTROL ] 中修改。
- 速度参考（作者的集群，12 台的 3/4 bit 混合）：长 prompt 的读入约 930 tok/s（32K），1 路生成约 25〜35 tok/s
  （用于编程时的参考）。生成速度因文本而异，DSpark 或复制草稿越容易猜中的文本越快（§14）。
  思考多时接近 25，把前面出现过的代码原样写出的编辑多时更快。实测示例：
  - 让模型读日语小说（《心》）并用日语论述：约 23〜25 tok/s（§7）
  - 让模型读 Python 代码（2.1〜2.7 万 token）并用日语说明：思考约 25 tok/s，回答约 31 tok/s（整个请求约 26 tok/s）
  - 改写代码或文档（把前面出现过的文本几乎原样写出）：约 55〜58 tok/s
- 没有身份验证。请只在可信的局域网（LAN）内使用。

### 前端的路径

| 路径 | 内容 |
|---|---|
| `POST /v1/chat/completions` | 推理（stream 与非 stream）。推理的路径只有这一个（没有 `/v1/completions`、`/v1/responses`、`/v1/embeddings`） |
| `GET /v1/models` | 模型名称、上下文长度（`max_model_len`）以及多模态视觉启用状态（`"vision": true/false`） |
| `GET /health` | 与引擎连接正常时返回 200，否则返回 503。`vision` 中是 `MoonViT` 视觉状态，`structured` 中是结构化输出状态，`clock` 中是 GPU 时钟状态 |
| `GET /v1/clock` | 无推理时的 GPU 时钟（§11）：各节点的状态和时钟、降低和恢复的次数及所用时间 |
| `POST /v1/tokenize` | 计算 token 数。请求体为 `{"prompt": "…"}`，或带有 `messages` 的 chat 请求体（按与推理相同的方式排列后计数）。返回 `count`、`max_model_len`、`tokens` |
| `GET /metrics` | Prometheus 格式（名称与 vLLM 相同。如 `vllm:num_requests_running`） |

### 请求中可以写的内容

| 字段 | 含义 |
|---|---|
| `messages` | 必填。role 有 `system`、`user`、`assistant`、`tool` 这 4 种（`developer` 返回 400。请用 `system` 发送） |
| `stream` | 用 SSE 逐步返回 |
| `stream_options.include_usage` | 在最后追加一个只含 `usage` 的 chunk |
| `max_tokens` / `max_completion_tokens` | 思考与回答合计的上限（两者都有时使用 `max_completion_tokens`）。省略时取“Engine settings”中的默认值（196,608）与上下文剩余量中较小的一个。与 prompt 合计超过上下文时返回 400（code `context_length_exceeded`） |
| `temperature`、`top_p` | 默认 1.0、0.95 |
| `top_k`、`min_p` | 含义与 vLLM 相同。默认为 0（不使用） |
| `seed` | 整数。省略时每次随机（与其他请求同时运行时，即使 seed 相同，回答也可能不同） |
| `stop` | 字符串或字符串数组。只作用于回答（`content`），不作用于思考和工具的参数 |
| `n` | 只能为 1（其他值返回 400。`"n": null` 也返回 400） |
| `reasoning_effort`（也可以写成 `chat_template_kwargs.reasoning_effort`） | 思考的强度。`none` 表示不思考。`low`、`minimal` → low，`medium`、`high` → high，`xhigh`、`max` → max（默认） |
| `chat_template_kwargs.enable_thinking: false` | 不思考（`chat_template_kwargs.thinking: false` 也相同） |
| `thinking_budget` | 仅对该请求生效的思考上限（token 数）。代替 [ REASONING CONTROL ] 的上限使用 |
| `tools`、`tool_choice`、`parallel_tool_calls` | 工具调用（见下文“工具调用”） |
| `response_format`、`guided_json`、`structured_outputs` | 结构化输出（见下文“结构化输出”） |
| `messages[].content` 中的 `image_url` | 多模态图像输入（`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`；支持多图、透明 RGBA 及与 `json_schema` 组合） |
| `k31_high_precision` | `true` / `false`：在 4 台 `TP4 1/2/3/4-bit` 下仅针对本请求强制开启或关闭高精度双遍 `Self-SpecTree` 解码 |

`presence_penalty`、`frequency_penalty`、`repetition_penalty`、`logprobs`、`logit_bias`、`user` 等不会被读取（发送了也不会
报错）。

### 多模态图像输入（Vision / `MoonViT` + `PatchMergerV2`）

- 当引擎设置 `VISION`（默认 `auto`）启用时，首次启动会自动从 `source/original` 提取未量化 BF16 视觉权重 `weights/parts/vision/vision.safetensors`（`853.3 MiB`）并仅分发至指定视觉编码节点（`TP Rank 1`），通过无 PyTorch 依赖的原生 C++/CUDA 运行（`head`、其余 TP 与 Pendant 额外占用 `0 MB`，纯文本速度零退化 `0.0 %`）。
- 多轮对话通过 SHA-256 负数合成 token ID 自动命中 `pool` KV 前缀缓存，第 2 轮起 **`0 ms` 跳过 `MoonViT`** 且同分辨率异图不会碰撞。面板 `[ CHAT ]` 也直接支持**图片按钮、拖拽上传与 `Ctrl+V` 剪贴板粘贴**。

    curl http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}},
            {"type": "text", "text": "请详细描述这张图片的内容。"}
          ]}]}'

### 返回的格式

非 stream 时的回答：

    {"id": "chatcmpl-…", "object": "chat.completion", "created": …, "model": "kimi-k3.1-pro",
     "choices": [{"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": "…", "reasoning_content": "…", "tool_calls": […]}}],
     "usage": {"prompt_tokens": …, "completion_tokens": …, "total_tokens": …,
               "prompt_tokens_details": {"cached_tokens": …}, "completion_tokens_details": {"reasoning_tokens": …}}}

- `content` 是回答。只有工具调用、没有文本时为 `null`。
- `reasoning_content` 是思考（仅在有思考时出现）。
- `finish_reason`：`stop`（回答结束，或遇到 `stop` 中的字符串）、`length`（`max_tokens` 或上下文用尽）、`tool_calls`（至少有 1 个
  调用）。
- `usage.completion_tokens` 是思考、回答以及 [ REASONING CONTROL ] 插入的文本的总和。`max_tokens` 计数的也是它。
  `cached_tokens` 是从之前的对话中通过缓存复用的位置数。

stream 时：

- 首先是 `{"role": "assistant", "content": ""}`（回答以工具调用开头时为 `"content": null`），之后陆续发送 `reasoning_content` 和
  `content` 的增量。
- 如果 9 秒没有任何输出，会发送 SSE 注释 `: ping` 以保持连接（排队等待、读入长 prompt、模型正在写调用的期间）。
- 工具调用在模型将其闭合时整体发送（先是带名称和空 `arguments` 的 chunk，接着是包含全部 `arguments` 的 chunk）。
  参数不会逐步发送。
- 最后是 `finish_reason` 的 chunk 和 `data: [DONE]`。没有 `include_usage` 时，finish 的 chunk 中带有 `usage`。
  `include_usage: true` 时，finish 的 chunk 中不带，之后会发送一个只含 `"choices": []` 和 `usage` 的 chunk。
- 中途失败时，会先发送一个带有 `error`、`finish_reason: "error"` 的 chunk，然后是 `data: [DONE]`。

继续对话时，请把上一个回答的 `reasoning_content` 也放进 assistant 消息中发送（如果返回了
`reasoning_details`，也一并发送）。Kimi K3.1-Pro 的对话格式在开启思考时也包含之前的思考。

### 工具调用

- `tools` 采用 OpenAI 的格式（`{"type": "function", "function": {"name": …, "description": …, "parameters": {JSON schema}}}`）。
  该列表以 JSON 原样放入对话开头的 system 中，由模型读取。
- 模型发起调用时，`tool_calls` 中会放入 `{"id": "call_…", "type": "function", "function": {"name": …, "arguments": "<JSON string>"}}`，
  `finish_reason` 为 `tool_calls`。1 个回答中可能有多个调用（按书写的顺序）。调用之前，
  `content` 中也可能有一段简短的文本。
- 结果用 `{"role": "tool", "tool_call_id": "call_…", "content": "…"}` 返回。之前的 assistant 消息（包含 `tool_calls` 的那一条）
  也要原样发送。工具的名称根据 `tool_call_id` 查找。

`tool_choice` 的效果，取决于结构化输出（见下文）是开启还是关闭。

| `tool_choice` | 结构化输出关闭（默认） | 结构化输出开启 |
|---|---|---|
| 省略、`"auto"` | 由模型决定 | 相同（默认 `STRUCTURED_AUTO=1`，在模型调用时将其名称和参数约束在已声明的工具内） |
| `"none"` | 告诉模型不要调用 | 相同（只是告诉模型） |
| `"required"` | 告诉模型要调用（不保证一定调用） | 一定写出 1〜16 个调用（`parallel_tool_calls: false` 时为 1 个） |
| `{"type": "function", "function": {"name": "X"}}` | 与 `"required"` 一样告诉模型（不使用名称） | 一定调用 X，且只调用 1 次 |

- 结构化输出开启时，`tool_choice` 的格式不对、名称不在 `tools` 中、`tools` 为空却指定 `"required"`，都会返回 400
  （错误信息中一定包含 `tool_choice` 这个词）。
- “一定写出”“一定调用”的前提是结构化输出可用（`/health` 的 `structured.state` 为 `ready`）。在不可用期间，以及工具列表
  无法生成语法时、在 system 消息中写入 `tools` 时（`{"role": "system", "tools": […]}`），不加约束地运行（只是对模型的指示）。
- 受约束的调用（`"required"`、指定名称）的参数按 `parameters` 的 schema 约束。无法完全约束的部分会放宽。字符串参数
  由模型写成不带引号的原始字符串，所以不遵守 `pattern`、`format`，只约束类型。语法库不接受的关键字也只约束类型；
  `additionalProperties: true` 和 root 的 `anyOf` 等，只约束调用的格式和工具的名称（参数的键不受限制）。如果 `parameters` 的 root 中没有 `additionalProperties`，
  则视为只有所写键的封闭形式。
  工具的 schema 不会导致 400。

例（询问天气，再返回结果，共 2 次请求）：

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "长野的天气怎么样？"}],
      "tools": [{"type": "function", "function": {"name": "get_weather", "description": "城市当前的天气",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    }'
    # → finish_reason "tool_calls"，tool_calls[0] = {"id": "call_abc…", "type": "function",
    #     "function": {"name": "get_weather", "arguments": "{\"city\": \"长野\"}"}}

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [
        {"role": "user", "content": "长野的天气怎么样？"},
        {"role": "assistant", "content": null, "reasoning_content": "<returned reasoning_content>",
         "tool_calls": [{"id": "call_abc…", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"长野\"}"}}]},
        {"role": "tool", "tool_call_id": "call_abc…", "content": "{\"temp_c\": -3, \"sky\": \"snow\"}"}],
      "tools": [ …same list… ]
    }'

### 结构化输出

这是让回答符合 JSON schema 的功能。用语法库 llguidance（`bin/libllguidance.so`，1.9.1）把回答的 token 逐个
限制在符合 schema 的范围内。

**设置**：默认开启。如需关闭，可在“Engine settings”中关闭“構造化出力”（结构化输出，`STRUCTURED`）后重新启动（用命令则是先
`k31-launch set STRUCTURED=0`，再 `restart`）。`curl http://<head>:8131/health` 的 `structured.state` 为 `ready` 即可使用。

**关闭时**：`response_format` 只会变成对模型的指示（“只用 JSON 回答”“符合这个 schema”之类的 system 文本），
不保证会被遵守。`guided_json`、`structured_outputs` 不会被读取。这些都不会报错。

**开启时接受的格式**：

| 写法 | 约束方式 |
|---|---|
| `"response_format": {"type": "json_object"}` | 任意 JSON object |
| `"response_format": {"type": "json_schema", "json_schema": {"schema": {…}}}` | 该 schema（`schema` 也可以是 JSON 字符串。不读取 `name`、`strict`、`description`，始终约束） |
| `"guided_json": {…}`（vLLM 的格式） | 该 schema |
| `"structured_outputs": {"json": {…}}` / `{"json_object": true}` | 该 schema / 任意 object |
| `"response_format": {"type": "text"}` 或 `null` | 不约束 |

同时有多个时，按 `response_format`、`guided_json`、`structured_outputs` 的顺序只使用其中 1 个。

**组合使用**：

| 请求 | 回答 |
|---|---|
| 只指定 JSON | `content` 中是符合 schema 的 JSON |
| 指定 JSON + `tools`（`tool_choice` 省略或为 `auto`） | 符合 schema 的 JSON（没有调用）或调用（`content` 为空），二者之一 |
| 指定 JSON + `tools` + `tool_choice: "none"` | 符合 schema 的 JSON |
| `tool_choice: "required"` 或指定名称 | 按上文“工具调用”中的表 |
| 指定 JSON + `"required"` 或指定名称 | `content` 为空，只有调用 |

**与思考的关系**：不约束思考，只约束回答。由前端结束思考，从回答的第一个 token 开始约束。

- 受约束的回答，其思考上限取 [ REASONING CONTROL ] 的上限（有 `thinking_budget` 时用它）与 `max_tokens − 547` 中较小的一个。
  547 是为回答预留的部分（回答 256，等待换行 256，截断思考的文本和闭合标签 35）。
- 如果 `max_tokens` 在 547 以下，该请求不思考，直接回答。
- 如果在回答中途用尽 `max_tokens`，会返回 HTTP 200、`finish_reason: "length"`，`content` 是只写到一半的 JSON（作为 JSON
  不完整）。请设置足够大的 `max_tokens`，能容纳思考部分和完整的 JSON。

**关于返回的 JSON**：

- 其中可能有换行和缩进。请不要作为字符串比较，而要作为 JSON 解析。
- 有 `properties`、但既没有 `additionalProperties` 也没有 `patternProperties` 的 object，会变成只有所写键的封闭形式
  （加上 `additionalProperties: false`。`allOf` 的分支除外）。不在 `required` 中的键可能会被省略。
- 日文等字符不使用 `\u`，直接写出。

**拒绝的主要内容**（400，`invalid_request_error`。完整内容见 `tools/k31_schema.py`）：

- regex、choice、grammar 的约束（`guided_regex`、`guided_choice`、`guided_grammar`，以及 `structured_outputs` 中的 `regex`、`choice`、
  `grammar`）。
- `stop` 与 JSON 指定同时使用（因为会把 JSON 从中途截断）。
- schema 的错误，以及不接受的写法：`nullable`（请写成 `"type": [..., "null"]`）、数组形式的 `items`（请写成 `prefixItems`）、
  `additionalItems`、`#`、`#/$defs/<name>`、`#/definitions/<name>` 以外的 `$ref`、超过 2^53 的整数（边界、`const`、`enum`）、
  NaN、Infinity、无法表示的 `multipleOf`、开放 object 的 `minProperties`、`maxProperties`、2020-12 和旧草案（draft-04/06/07、
  2019-09）以外的 `$schema`、`x-guidance`。schema 某一部分的错误，会以 `<field>: <keyword> at <JSON Pointer>: <reason>` 的形式
  指出哪里有问题。
- 语法库不接受的：`uniqueItems`、`not`、`if`/`then`/`else`、`contains`、`dependentRequired`、
  `unevaluatedProperties`、`$dynamicRef`、`propertyNames`（`true`、`{}`、`{"type": "string"}` 以外）、未知的 `format`、使用先行断言、后行断言、
  反向引用的 `pattern`、分支有重叠的 `oneOf`（请使用 `anyOf`）。
- 超过上限的：schema 64 KiB（去掉空白后的 JSON）、嵌套 32 层、`$ref` 的链 64 层、需要计数长度的字符串（`minLength`、
  `maxLength`、需要计数的 `pattern`）合计 4,096 个字符、1 个 object 中可省略的 property 64 个（连同 `anyOf` 的分支合计 128 个）、1 处
  `enum`、`const` 可选的值中，数组和 object 256 个。生成语法超过 1 秒的也会拒绝。

**开启后的注意事项**：`response_format` 的格式不对、`tool_choice` 的值不对的请求，即使是不加约束的请求，也会返回 400（关闭时
这些请求会不报错地直接通过）。

**不可用期间**：即使开启了结构化输出，在 `/health` 的 `structured.state` 不是 `ready` 的期间（没有语法库、下文的“暂停”等），
指定 JSON 会返回 400（`… structured output is not available on this server now …`），`"required"`、指定名称的调用不加约束地运行。刚启动后，在与引擎交接完词表之前（最多 15 秒，设置项 `STRUCTURED_WAIT_S`），请求会等待。

**速度**（作者的集群）：

- 不加约束的请求，开启和关闭时速度相同（每个 token 43.81 / 43.72 ms。《心》（夏目漱石）的 8K〜128K）。
- 受约束的回答，rank 0 的 CPU 开销每步平均增加约 0.4 ms。含有 `pattern` 或需要计数超过 256 个字符长度的字符串的 schema，
  在回答期间不使用 DSpark 的草稿，因此会变慢。
- 新的语法生成后放入引擎的缓存（最多 64 个，合计 256 KiB）。生成期间其他请求也会停下（100 个工具的
  列表需要 0.02 秒）。放不进缓存的大语法（例如 9,000 个工具的列表，约 390 KB），每次请求都会重新生成
  （每次 0.17 秒）。
- 44 项测试（逐个运行，以及把受约束和不受约束的请求混在一起 2〜4 路同时运行）全部通过。

**失败时**：

- 语法无法继续：400，code `structured_output_failed`（相同的请求会在相同的位置停止）。stream 时 HTTP 仍为 200，
  会收到带有该 code 的 `error` 的 chunk。
- 引擎的 1 步失败：500，或 stream 中的 `server_error`（重新发送有时能通过）。连续 3 次后，约束功能暂停 60 秒
  （这期间与上文“不可用期间”相同）。

例（用 schema 分类。思考较少，stream）：

    curl -sN http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "stream": true, "reasoning_effort": "low", "max_tokens": 4000,
      "messages": [{"role": "user", "content": "请对以下咨询进行分类：我想预订下周二的位子，2 个人。"}],
      "response_format": {"type": "json_schema", "json_schema": {"name": "label", "schema": {
        "type": "object",
        "properties": {"label": {"enum": ["billing", "booking", "complaint", "other"]},
                       "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["label", "confidence"]}}}
    }'

例（任意 JSON object 即可。不思考）：

    curl -s http://<head>:8131/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "kimi-k3.1-pro", "reasoning_effort": "none", "max_tokens": 400,
      "messages": [{"role": "user", "content": "用包含名称、人口、特点的 JSON 介绍长野市"}],
      "response_format": {"type": "json_object"}
    }'

例（必须调用某个工具 / 调用指定的工具 1 次。在上面天气示例的请求中，与 `tools` 并列，再加上下面的其中一个）：

    "tool_choice": "required"
    "tool_choice": {"type": "function", "function": {"name": "get_weather"}}

### 容易出错的地方

- 思考默认为最大。抽取、分类这类简短的任务，把 `reasoning_effort` 设为 `low` 或 `none` 会更快返回。
- `max_tokens` 也计入思考。省略时会是很大的值（196,608 或上下文的剩余量）。
- role 为 `developer` 时返回 400。请用 `system` 发送。
- 工具的参数不会逐步发送。调用闭合时才整体发送。
- 不受约束的调用因 `max_tokens` 被截断时，可能带着不完整的参数以 `finish_reason: "tool_calls"` 返回。请确认参数能否作为 JSON
  解析。
- 结构化输出保持关闭时，`response_format` 和 `tool_choice: "required"` 都只是“拜托”。一定要得到 JSON 时，请将其开启。

## 11. 日常操作

- **停止、重新启动**：[ NODE ] 中的“Stop”“Start”（都需要按 2 次。第 1 次会变为“… (confirm)”（确认），第 2 次才执行）。
  用命令则是 `~/expertatlas/kimi31/bin/k31-launch stop`、`start`、`restart`。
- **修改设置**：在“Engine settings”页面中修改。标有“From next start”（下次启动起生效）的项，重新启动后生效。
- **更新 Version（程序）**（GitHub 的发布页上出现了新的 Version 时。按 §1 的方法下载并校验后，在 head 上执行）：

      ~/expertatlas/kimi31/bin/k31-install.sh assemble k31-<new Version>.files.tar.zst   # 在 head 上组装
      ~/expertatlas/kimi31/bin/k31-install.sh push <new Version>              # 分发到所有节点并校验
      ~/expertatlas/kimi31/bin/k31-install.sh upgrade <new Version>           # 更换启动器（引擎从下次启动起生效。加 --restart 则立即重新启动）
      ~/expertatlas/kimi31/bin/k31-install.sh rollback                     # 回退到前 1 个 Version（也可以加 --restart）

  Version 的名称格式为“最初制作的日期 - 内容的 sha 的前 8 位”。Version 只包含程序，不包含权重（更换 Version 后部件
  照常可用）。upgrade 会把该 Version 的 3/4 bit 混合记录（§7）中根目录里还没有的部分放入根目录。如果根目录不在默认位置，请使用 `<root>/bin/k31-install.sh`（它作用于该根目录。从其他路径调用时加 `-r <root>`）。
- **3/4 bit 实时动态替换、保存与手动重选**（12 台混合）：
  - **实时动态替换（默认，`LIVE_MIX=1`）**：无需暂停推理，后台会根据近期调用频率和 KL 敏感度在 MXFP4（4bit）与 EXL3 3bit 之间持续自动替换。
    圆环上会显示升级（蓝色，逆时针飞向 9 点钟方向）与降级（橙色，顺时针移动）动画，每层内 4bit 与 3bit 始终分区对齐。`[ BITS ]` 显示实时的
    `Effective bpw`（次数基准）、`Quality bpw (KL)` 和 `Live turnover`（初始 4bit 槽位被动态替换的比例与累计次数）。点击“Save”（保存）可将当前
    4bit 分配表命名保存，供下次启动时选作初始分配表。
  - **固定分配表与手动重新选择（`LIVE_MIX=0`）**：在引擎设置中关闭“3/4-bit live swap”并启动后，分配表保持固定。此时点击 `[ BITS ]` 中的
    “Expert optimization”（expert最適化），会根据使用次数生成估算（替换数量、变更层数、估计 4bit 选择率与 bpw），按钮变为“Run optimization”
    （最適化実行），在无推理时点击即可在线替换（若估算后次数发生变化，会刷新估算并停止）。满意时可用“Save”（保存）保留。
- **面板内置对话（`[ CHAT ]`）**：点击圆环和平均速度下方的 `[ CHAT ]` 可展开简洁的浏览器流式对话窗口。对话保存在浏览器内存（`localStorage`）中，
  支持折叠思考过程和多轮 KV 缓存续接；点击“Save locally”（ローカル保存）可下载为本地 Markdown（`.md`）文件，连按 2 次“Clear”（クリア）可清空。
- **SpecTree（实时切换草稿树验证模式）**：开启 DSpark 运行期间，可在 `[ NODE ]` 的 `SpecTree` 单选按钮（`Auto` / `By config` / `On` / `Off`）
  或通过 `POST /v1/schedule {"spec_tree": "auto"}` 零停顿（0 ms）即时切换。默认的 `Auto` 模式根据配置、温度、思考状态、草稿置信度和采纳长度，
  逐歩自动在多分支树验证与快速线性验证之间切换。
- **使用频率数据**（`Usage data` / `使用頻度データ`，各 expert 的调用次数）：可在 `[ LAUNCH ]` 的 `▸ Advanced` → “Usage data”中选择启动时读取的
  一项（默认 **`None`** 不加载；软件包也随附 `seed-ops8` 可供选择；命令为 `k31-launch choose --usage <名称|none>`）。圆环排列（使用顺序）与手动
  “Expert optimization”使用读取的数据加上本次的次数。停止时不会自动保存。如需保留，用 `[ BITS ]` 的“Save usage data”（`使用頻度データ保存`）将
  总次数以新名称保存到 `<root>/panel/usage/`（不会覆盖同名文件）。用 `[ BITS ]` 的“Reset”（`リセット`）无需停止服务即可将次数清零重计：
  “This run's counts only”（`今回の回数だけ`）保留已读数据，“Also drop usage data”（`使用頻度データも外す`）等同于以 `None` 启动。不会删除文件，
  但未保存的次数无法恢复。
- **结构化输出**（`response_format` 的 JSON schema、强制的工具调用）默认开启。如需关闭，在“Engine settings”中关闭
  “構造化出力”（结构化输出，`STRUCTURED`）后重新启动（用命令则是先 `k31-launch set STRUCTURED=0`，再 `restart`）。
  接受的格式和拒绝的内容见 §10“结构化输出”。
- **无推理时的 GPU 时钟**：既没有请求、也没有 expert 交换的状态持续 30 秒后，前端会把所有节点的 GPU 降到 300 MHz。
  下一个请求到来时，在交给引擎之前先恢复（要等所有节点的回复，会晚几 ms）。在 [ NODE ] 中，GPU 在 300 MHz 以下的节点，
  名字前会显示月亮标记（引擎停止时，如果 GPU 在低时钟下休息，也会显示）。
  由各节点上的小常驻程序（`k31_clockd`，以 root 运行的 systemd 服务）负责。bootstrap 和 `upgrade` 会自动安装，只有重新安装、
  查看状态或卸下时才需要下面的命令（各节点的 sudo 必须无需密码即可使用）：

      ~/expertatlas/kimi31/bin/k31-install.sh clockd install      # 装到所有节点（只装部分节点时用 --nodes "编号 …"）
      ~/expertatlas/kimi31/bin/k31-install.sh clockd status       # 各节点的状态和时钟
      ~/expertatlas/kimi31/bin/k31-install.sh clockd remove       # 卸下（时钟恢复，文件移到各节点的 ~/trash/<日期>/）

  恢复时的时钟：该节点有 `gpu-clock-cap.service`（`nvidia-smi -lgc 下限,上限`）时用其值，否则不锁定
  （也可以指定，如 `--up 300,2200`）。常驻程序只接受来自 head 的指令。时钟降低期间如果 GPU 被使用（例如其他程序），
  常驻程序会自己恢复时钟。没有装常驻程序的节点保持原样。不使用时，在“Engine settings”中关闭
  “GPUアイドリング”（`IDLE_CLOCK`）；降低前的秒数是 `IDLE_CLOCK_S`（两者都从下次启动起生效）。
  常驻程序是与引擎分开的服务，由各节点的 systemd 启动和停止（节点启动时随之启动，崩溃后会重新启动）。
  在 [ NODE ] 标题下方的“クロック制御 ● 运行中的节点/全部节点”可以看到状态（引擎停止时也会显示）。圆点在所有节点都运行时为绿色，
  有节点停止、无应答、未安装或版本较旧时为橙色，所有节点都未安装或已关闭时为灰色。有问题的节点名字前会显示“!”，
  把光标放在该行上会显示原因。“版本较旧”是指该节点的 `k31_clockd.py` 与当前 Version 的不同：`upgrade` 时会自动更新，
  如果仍有此标记，请再执行一次 `clockd install`。
- **删除部件**（面板上没有此功能。需先停止引擎）：`~/expertatlas/kimi31/bin/k31-weights remove <part> --confirm <part>`。
  当前启动设置正在使用的部件不能删除。删除的部件只是被移到各节点的 `~/trash/<date>/` 中，要腾出空间，需要删除那里的内容。

## 12. 故障排除

| 现象 | 查看什么、怎么做 |
|---|---|
| `Check` 或 `Start` 提示 `head` 的 `source/` 缺少切分源文件 | 所选节点上尚未放置已切分权重，且 `head` 的 `~/expertatlas/kimi31/source/` 中也没有基础权重。请按 §6（或 `Guide` 标签页）把基础权重和映射放好后再试 |
| 启动页面显示“ランク r は …”（rank r 是 …）、“ケーブルが topology.yaml と違う”（线缆与 topology.yaml 不一致） | 节点、线缆与制作部件时不同。请恢复原状，或重新制作部件 |
| ① 中显示“Does not match the list” | 复制尚未完成，或 Hugging Face 的 revision 不同（§6） |
| `k31-weights plan` 或 `make` 报 `ERROR no source for ne` | EXL3 5bit 的源权重（`source/ne-exl3-v3/`）尚未登记（§6）。请下载并放置，或者去掉 ne5 和 head6 后再制作 |
| 启动日志中的 `NOTE free memory in blocks of 2 MB or more: … %` | 每次都会输出的信息。表示各节点的空闲内存中，2 MB 以上连续块所占的比例。TP 节点上低于 50 % 时，会输出下一行 |
| 启动日志中出现 `NOTE memory in small pieces on …` | 该节点的内存碎片化严重，长 prompt 的读入会慢约 20 %。重启该节点（OS）即可恢复。做完重负载工作后，先重新启动一次再使用 |
| 中途全部停止 | 某台节点的空闲内存（MemAvailable）低于“Min free memory”（停止前的最低空闲内存，默认 2 GB）。请调低 KV 或并发推理数 |
| Pendant 节点坏了 | 用相同的布线（连到同一台 TP 节点）接入替换节点，修改拓扑，然后重新制作 expert 部件 |
| 推理似乎卡住了 | 用 [ NODE ] 中的“Dump”保存状态，交给作者 |
| 面板打不开 | 用 `~/expertatlas/kimi31/bin/k31-install.sh status` 查看。用 `~/expertatlas/kimi31/bin/k31-install.sh launcher restart` 重新运行。记录在 `/run/k31/launcher.log` 中 |

**日志**：默认保存在内存上（各节点的 `/run/k31/<start time>/`，OS 重启后消失）。可以通过设置中的“Logs”（日志）改为保存到磁盘。

    ~/expertatlas/kimi31/bin/k31ctl logs <node id>                  # 该节点最近一次启动的日志列表
    ~/expertatlas/kimi31/bin/k31ctl logs <node id> engine           # engine / pexd / front / launcher 的日志

## 13. 命令一览（在 head 上执行）

| 命令 | 作用 |
|---|---|
| `~/expertatlas/kimi31/bin/k31-install.sh status` | Version、启动器、registry 的状态 |
| `~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile <tp4\|tp8\|tp8-exl3-2\|tp8-pen4\|tp8-pen8> [--source-nodes "…"] [--on KEY=ID …] [--dry-run]`, `pull-weights --list` | 从 Hugging Face 把源权重下载到存储节点的 `source/` 并校验 SHA256。`--list` 显示列表，`--dry-run` 只做检查（§6） |
| `~/expertatlas/kimi31/bin/k31-install.sh topology-check` | 把拓扑与实际节点进行核对 |
| `~/expertatlas/kimi31/bin/k31-install.sh push <Version> [--nodes "编号 …"]` | 把 Version 分发到所有（或指定）节点并校验 |
| `~/expertatlas/kimi31/bin/k31-install.sh upgrade <Version> [--restart] [--nodes "编号 …"]` | 更换 Version |
| `~/expertatlas/kimi31/bin/k31-install.sh rollback [--restart]` | 回退到前 1 个 Version |
| `~/expertatlas/kimi31/bin/k31-install.sh launcher restart [<Version>]` | 重新运行启动器 |
| `~/expertatlas/kimi31/bin/k31-install.sh clockd install\|status\|remove` | 在所有节点上安装、查看、卸下无推理时 GPU 时钟的常驻程序（§11） |
| `~/expertatlas/kimi31/bin/k31-weights status` | 源权重、部件、作业的一览 |
| `~/expertatlas/kimi31/bin/k31-weights plan base,ne5,head6,dspark,experts --map standard-map` | 配置试算（与页面相同） |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map standard-map` | 制作部件（与页面相同） |
| `~/expertatlas/kimi31/bin/k31-weights make base,ne5,head6,dspark,experts --map pendant4-map --format exl3-3+mxfp4` | 制作 12 台 3/4 bit 混合的部件（EXL3 3bit 和 MXFP4 的 expert 部件。如果记录中没有对应的搭配，也会创建） |
| `~/expertatlas/kimi31/bin/k31-weights combo list` | expert 搭配的一览 |
| `~/expertatlas/kimi31/bin/k31-weights place build <placement>`、`place check <placement>` | 在各节点上创建、校验放置的文件（启动时也会自动执行） |
| `~/expertatlas/kimi31/bin/k31-weights verify <part> [--quick]` | 重新读取各节点上的文件并核对 sha256（--quick 只核对文件名和大小） |
| `~/expertatlas/kimi31/bin/k31-weights remove <part> --confirm <part>` | 把部件移到各节点的 trash 中 |
| `~/expertatlas/kimi31/bin/k31-launch status` | 引擎的状态、Version、当前所选节点与权重设置（与面板的 `[ LAUNCH ]` 和 `[ NODE ]` 相同） |
| `~/expertatlas/kimi31/bin/k31-launch dist-check`（别名 `precheck`） | 单独运行与点击 `Start` 时完全相同的启动前检查（配置、128 GB 内存估算、所选节点链路/GPU/空闲内存及容器/权重放置状态） |
| `~/expertatlas/kimi31/bin/k31-launch parts` | 部件（是否已校验）以及已保存的权重组合 |
| `~/expertatlas/kimi31/bin/k31-launch choose [--tp 4\|8] --pendants <pen4\|all\|none\|编号,…> --format <exl3-3+mxfp4\|exl3-3\|mxfp4\|exl3-3+arq\|exl3-2+arq\|exl3-2\|exl3-1+2+arq> [--non-expert bf16\|exl3-5] [--head bf16\|exl3-6] [--dspark 1\|0] [--spec-tree auto\|config\|on\|off] [--kv-size N] [--lanes 1..8] [--live-mix 1\|0]` | 选择使用的节点与权重格式（与 `[ LAUNCH ]` 相同） |
| `~/expertatlas/kimi31/bin/k31-launch choose --experts <part\|only>` / `--combo <combination> [--placement <placement>\|none] [--mix <allocation>]` | 直接按具体部件名或搭配、放置、分配表选择（`--set <name>` 使用已保存的预设） |
| `~/expertatlas/kimi31/bin/k31-launch choose --usage <usage data\|none>` | 选择启动时读取的使用频率数据（默认 `none`；兼容 `--learn`） |
| `~/expertatlas/kimi31/bin/k31-launch save <name>` | 把当前的选择保存为权重组合（与“Save as”相同） |
| `~/expertatlas/kimi31/bin/k31-launch get [key …]`、`set key=value …` | 查看、修改设置（与“Engine settings”页面执行相同的检查。例 `set DCP=2`） |
| `~/expertatlas/kimi31/bin/k31-launch start [--check]` | 启动，并逐个阶段跟踪，直到“Running”（不需要按 2 次。加 `--check` 会接着执行正常性检查。用 Ctrl-C 停止查看后，启动仍会继续） |
| `~/expertatlas/kimi31/bin/k31-launch stop`、`restart [--check]` | 停止、重新启动 |
| `~/expertatlas/kimi31/bin/k31-launch check` | 正常性检查（执行 1 次简短的推理） |
| `~/expertatlas/kimi31/bin/k31ctl check` | 启动前的检查（所有节点和部件） |
| `~/expertatlas/kimi31/bin/k31ctl nodes` | 各节点上容器的情况 |
| `~/expertatlas/kimi31/bin/k31ctl down` | 停止引擎（与面板的“Stop”相同） |
| `~/expertatlas/kimi31/bin/k31ctl logs <node id> [engine\|pexd\|front\|launcher]` | 日志 |

- `k31-weights make` 约需 20 分钟，完成之前不会返回。为了避免 ssh 断开导致中止，请在 tmux 中或用 `nohup` 运行。
  进度可以在另一个终端中用 `k31-weights status`（`job` 那一行）查看。从面板制作时，无需担心这一点。

**执行与面板相同操作的 HTTP 接口**（即 `k31-launch` 调用的接口，供其他程序使用。在 head 上执行
`curl http://127.0.0.1:8141/...`，POST 请求加上 `-H 'Content-Type: application/json' -d '<body>'`）：

| HTTP | 请求体 | 作用 |
|---|---|---|
| `GET /v1/launch/status` | | 状态（`state`：stopped / starting / running，`phase`：启动的阶段） |
| `POST /v1/launch/settings` | `{"values": {"PENDANTS": "12,13,14,15", "EXPERT_FMT": "exl3-3+mxfp4"}}` | 修改启动设置（经过与 `[ LAUNCH ]` 及“Engine settings”相同的检查；可用键见 `GET /v1/launch/settings`） |
| `POST /v1/launch/dist-check` | `{"force": true}` | 单独运行启动前检查（返回 `ok`、`errors`、`memory`、`actions` 及各节点 `nodes`） |
| `POST /v1/launch/start` | `{}` | 启动（不需要面板上的“按 2 次”；若有缺失的容器或权重会自动分发） |
| `POST /v1/launch/stop` | `{}` | 停止 |
| `POST /v1/launch/inference-check` | `{}` | 正常性检查。结果通过同一路径的 `GET` 获取 |

## 14. 术语

| 术语 | 含义 |
|---|---|
| TP | 引擎主体的 8 台节点（TP4 单体为 4 台；张量并行，tensor parallel）。rank 0 的节点为 head |
| head（节点） | TP 中 rank 0 的节点。还运行前端、面板、registry |
| 输出层（lm_head） | 模型的最后一层。页面上的“head BF16 / EXL3 6bit”指的是它 |
| Pendant | 只计算一部分 expert 的节点。与 1 台 TP 节点直连 |
| expert / non-expert | MoE 的 expert（每层 896 个），以及其余部分（attention、KDA、共享层等） |
| KDA | K3.1 的部分层所使用的线性 attention |
| DSA | 在长上下文中用于选择读取位置的索引 |
| KV | 记住上下文的内存。越多，就能容纳越长的上下文和越多的并发推理 |
| DCP | 把长上下文的 KV 分摊到各 TP 节点上持有的方式 |
| BF16 / MXFP4 / EXL3 | 权重的数值格式。BF16 为原样，MXFP4 为原始 expert 的 4bit 格式，EXL3 是用于缩小体积的量化（5bit、6bit） |
| CX7 | DGX Spark 的 200G 网络（ConnectX-7） |
| GID | RDMA（RoCE v2）地址的编号 |
| 前端（front） | 接收 API 请求的程序（8131） |
| 启动器（launcher） | 提供面板，并执行启动、停止、部件制作的程序（8141） |
| 试运行（smoke，面板上显示为 Test） | 启动最后阶段的简短推理检查 |
| 源权重 | 从 Hugging Face 等处获取的、切分之前的权重（`source/`） |
| 切分（cut） | 从源权重中取出各节点负责的那一份，转换为引擎读取的形式并放到各节点上（§7）。启动前做 1 次，更改配置时再做一次 |
| 部件（part） | 切分后放在各节点上的一组权重（`weights/parts/`） |
| 权重组合（weight set） | 在启动页面中选择的部件组合。可以命名保存 |
| 映射（map） | 规定哪些 expert 放在 TP 上、哪些放在哪台 Pendant 上的表 |
| 分配 ID（assignment id） | 映射中 Pendant 的数量以及“哪个 expert 放在哪里”的表的 sha256 的前 8 位。包含在 expert 部件的名称中 |
| 3/4 bit 混合 | 在 12 台的配置中，对每个 expert 选择以 EXL3 3bit 还是 MXFP4（4bit）读取（§7） |
| 搭配（combination） | 把同一映射的 EXL3 3bit 和 MXFP4 的 expert 部件放在一起并命名（`weights/combos/`） |
| 分配表（allocation） | 在 3/4 bit 混合中，规定哪些 expert 以 MXFP4 读取的表（`weights/mixes/`）。即启动页面中的“Allocation”一行（与映射的“分配 ID”不是同一个东西） |
| 放置（placement） | 在映射的基础上，改动各 expert 在 TP 还是 Pendant 上计算的方案（`weights/placements/`）。即启动页面中的“Placement”一行 |
| 学习数据（learning data） | 各 expert 的使用次数（`panel/usage/`）。启动时读取一个，加上本次的次数，用于圆环的排列和“Expert optimization”。只通过面板的“Save learning data”保存 |
| Version | 程序整体（镜像 `k31:<Version>`）的名称。不包含权重 |
| DSpark | 小型草稿模型。通过投机解码（speculative decoding）加快生成 |
| 权重周期（weight cycle） | 把整个模型（92 层）完整计算 1 遍。主模型在 1 个周期内，把当前 token 和 DSpark 的草稿（最多 7 个）一起验证，猜对多少就一次前进多少。“Engine settings”中“Speculative decoding (DSpark)”的各项设置使用这个术语 |
| 复制草稿（copy drafts） | 当回答要把对话中已有的文本重新写出时（例如把文件或文档稍作修改后整体输出），草稿不取自 DSpark，而是取自该文本先前出现的位置，并在同一个权重周期中验证。这类请求每个 token 的时间缩短 18–33 %，其他请求不变。在 Engine settings 的“Other environment variables”（其他环境变量）中加入 `K31_SV_COPY=0` 即可关闭 |

## 15. 许可证

Fiore-lab 编写的内容（引擎 k31 与 Pendant 守护进程 pexd、前端、面板、启动器、脚本、权重工具、
`standard-map.bin`、`pendant4-map.bin`）采用 Apache License 2.0（`LICENSE`、`NOTICE`）。面板中内嵌的字体 M PLUS 1 Code 采用
SIL Open Font License 1.1，结构化输出（默认开启）的语法引擎 llguidance（`bin/libllguidance.so`）采用 MIT License。
除这两者外，软件包中不含其他第三方软件：运行时（NVIDIA 的 CUDA 基础镜像、CUDA 运行时与 cuBLAS、Ubuntu
的软件包、NCCL 与 Python 软件包）和 registry 的镜像在安装时从各发布方获取，各自的许可证直接适用于安装者（列表见
`THIRD_PARTY_NOTICES.md`）。

原模型以及由其制作的所有权重（部件、non-expert 的 EXL3 5bit、expert 的 EXL3 3bit）遵循 Kimi K3.1-Pro License（Moonshot AI，模型文件夹中的
`LICENSE`）。所有副本都必须附带版权声明和许可声明。年收入超过 2,000 万美元的 Model-as-a-Service 业务
需要与 Moonshot AI 达成协议；月用户超过 1 亿或月收入超过 2,000 万美元的产品须显示“Kimi K3.1-Pro”（内部使用除外）。
DSpark（Inferact）也采用相同的许可证（DSpark 文件夹中的 `LICENSE`）。

Kimi 是 Moonshot AI 的商标。NVIDIA、CUDA、DGX Spark、ConnectX 是 NVIDIA Corporation 的商标。本项目是独立项目，与 Moonshot AI、
NVIDIA、Inferact、Red Hat 不存在隶属、赞助或认可关系。对本项目所受益的各项目的致谢见 `README.zh-CN.md`（“致谢”）。
