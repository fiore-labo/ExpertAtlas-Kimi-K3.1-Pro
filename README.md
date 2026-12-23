# Expert Atlas Kimi K3.1-Pro

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro (Moonshot AI: 92 layers, 896 experts a layer, 1.56 TB as released, plus 27-layer MoonViT vision) on NVIDIA
DGX Spark (GB10, 128 GB of unified memory each): **16 nodes** with the experts as released (MXFP4), **12 nodes** with 4
Pendants, **8 TP nodes alone (Slice-8)**, or **4 TP nodes alone (`TP4` 100 % VRAM-resident `1/2/3/4-bit` with live
high-precision `2-Pass Self-SpecTree Decode`)**, with native C++/CUDA multimodal **Vision (`MoonViT` BF16)**. On 12
nodes, **3/4-bit mixing** (`EXL3-3 + MXFP4 21 %`) reaches **`97.54 %` Assistant Top-1 (`0.00712` KLD on Method A vs [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) `8× B300` FP32
teacher logits)** at **`~929 tok/s` prefill** and **`~35.1–37.5 tok/s` decode** (`1.31M` KV). Package **R4.1 · 20261223-faf10d48**.

The package holds what Fiore-lab wrote (`k31-20261223-faf10d48.files.tar.zst`): the engine, the Pendant daemon, the
OpenAI-compatible API (the front), the panel (Expert Atlas), the launcher, the start script and the weights tool. Its
only third-party parts are the panel's font and llguidance (MIT, `bin/libllguidance.so`, the grammar engine of the
structured output, which is on by default; see License). The install assembles the image `k31:20261223-faf10d48` on your head
over the runtime k31-runtime:r4, which it builds there from its publishers' own sources: NVIDIA's CUDA base image and CUDA
repository, Ubuntu and PyPI. The weights are not in the package either: they come from Hugging Face.

## Who this is for

This engine is for people to whom running Kimi K3.1-Pro on a DGX Spark cluster matters in itself. That is a narrow
audience.

It fits you if:

- your data cannot leave your site, and you need a model of this size on your own machines;
- a data-center GPU server is out of reach, but 4 to 16 DGX Sparks are not;
- you are one person or a small team working with long contexts (up to `1.31M` tokens of KV on 8 nodes or more);
- you care about quantization and distributed inference, and about how they were measured
  ([benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md)).

It does not fit you if:

- an API is enough;
- you want to serve many people at once: at most 8 requests run concurrently;
- you want to run on other GPUs: the engine is for GB10 (DGX Spark) only.

Before you install, know that:

- **Long inputs take time.** A 128K-token input takes a little over 2 minutes to the first token on 8 to 12 nodes, and
  about 4.5 to 5.5 minutes on 4 (measured: benchmarks/BENCHMARKS_ja.md, section 7.1). A follow-up turn reuses the KV,
  so it is short.
- **Memory headroom is small.** A running node has about 3 to 5 GB free, and the engine stops when any node falls
  under 2 GB (the default). Run nothing else heavy on the engine's nodes.
- **One node down stops the whole engine.** Every node holds its share of the one model.
- **The output is not identical to the original model's.** Setups of 12 nodes or fewer quantize the experts. How close
  they come is in the Setups table and in benchmarks/.

## What is new in R4.1 (since 20261223-e6082a60 [R4])

- **Engine-level XTML control-token logit masking on tool-less replies (`K31_SV_F_NO_TOOLS`)**:
  - Enforces Kimi K3.1 XTML structural invariants directly on the special-token logits (`163584..163839`) inside `bin/k31` (`host/serve.cpp`, `host/fwd.cpp`, `host/hk.cu`, `host/specsamp.h`) across 1-Pass, 2-Pass, SpecTree, multi-lane batched decode, greedy, and sampled paths with **zero throughput overhead** (CUDA-Graph compatible).
  - Guarantees non-empty `response` text before `<|close|>response<|sep|>` (eliminating rare 4-token empty `stop` replies) and forbids `<|open|>` throughout tool-less turns (eliminating unrequested `<|open|>call` / `<|open|>argument` blocks such as `reasoning_content` pseudo-tool calls under `reasoning_effort: "none"`). Also closes the `0/0` probability-zero draft acceptance edge case in speculative sampling.
- **`STRUCTURED_AUTO=1` on by default & `Reply` / `finish_reason` hardening (`tools/k31_openai.py`, `tools/k31_launcher.py`, `tools/k31ctl.sh`)**:
  - Requests with `tools` and `tool_choice="auto"` (or omitted) are now constrained by default (`STRUCTURED_AUTO=1`, Row 7) to declared tool names and JSON schemas via `llguidance`.
  - The XTML reply parser now filters undeclared or unnamed tool calls even when grammar constraints are disabled, drops truncated unclosed tool calls when `max_tokens` is reached (`finish_reason: "length"`), and logs explicit diagnostics when malformed XTML tags are dropped or produce empty visible text.
- **Launcher `LANES` memory accounting & `EXL3 2-bit` vs ARQ `R1`/`R2` compatibility check (`tools/k31_launcher.py`, `host/arq.cpp`, [Issue #2](https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues/2))**:
  - `estimate_memory`, `_tp8_s8_arq_budget`, and `_tp4_s8_plan` now account for per-rank `LANES` memory delta (`-0.55 GB/rank` on TP8 / `-0.85 GB/rank` on TP4 at `LANES=1`, and per-lane state/batched buffer overhead for `LANES > 2`).
  - Pre-flight `Check`/`Start` and runtime `arq_store_open` verify that the `EXL3 2-bit` base weights match `fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit` before combining with `ARQ R1/R2` residuals (directing custom 2-bit sets to pure `exl3-2`, overridable via `K31_ARQ_SKIP_BASE_CHECK=1`).

### Highlights from R4 (20261222-569d6b93 to 20261223-e6082a60)

- **4-node `TP4` standalone (`4 × DGX Spark = 512 GB UMA`) — 100 % VRAM-resident `1/2/3/4-bit` & live `2-Pass Self-SpecTree Decode`**:
  - Runs Kimi K3.1-Pro on **4 nodes without Pendants** via zero-reconversion Dual-Half `Slice-8` (`s(2r)` + `s(2r+1)`), keeping all `82,432` experts resident in VRAM (`4,456` top-KL/boundary experts directly in `EXL3 2-bit` + `77,976` `EXL3 1-bit` + dynamic `2-bit` hot pool + `3/4-bit ARQ` buddy pool): **`465–568 tok/s` prefill** (5-stage pipeline: early-router `O_DIRECT`, KL-adaptive `CAP=64`, `2×(M/2)` ping-pong RoCE overlap, direct-BF16 multi-MoE combine, background `EXL3` fold) and **`23.7–60.9 tok/s` 1-Pass decode**.
  - **High-Precision `2-Pass Self-SpecTree Decode` (`0.0 MB` extra VRAM)**: borrows only the rarest-routed `168` `1-bit` tail slots per layer (`rcal` frequency order, leaving `93.6 %` of routed hits untouched) to form **`8,696` `>= 2-bit` + `4,726` `4-bit Direct R2` slots**, boosts near-tie decision tokens (`margin < 0.85`), grafts 2nd/3rd-place `DSpark` branches into a single `M <= 16` CUDA-Graph tree verification (`86.5–100 %` acceptance), and bypasses high-confidence chunks (`margin >= 2.40`) in **`0.00 ms`**. Cuts `8× NVIDIA B300` teacher-logits Assistant KLD by **`3.57×` (`0.09313 → 0.02609`, Top-1 `89.62 % → 94.83 %`, outperforming `1.15-bit` `E8-1.15bpw`'s `0.07391 / 90.54 %` by `2.83×` / `+4.29 pt`)** at **`13.5–14.4 tok/s` (peak `17.7`)**, toggleable in **`0 ms` live** on the panel or per request (`"k31_high_precision": true`).
- **8-node `TP8` simultaneous `2/3/4-bit EXL3 + ARQ` buddy pool & `1.31M KV` (`DCP=8`)**:
  - Simultaneous 3-tier `EXL3 2-bit` (100 % VRAM-resident) + `ARQ 3-bit R1` & `4-bit Direct R2` buddy pool (`60 %` 4-bit share) on 8 standalone TP nodes. The default number of promotion slots (`PROMO_TP8_ARQ=0`, automatic) is computed from the KV size so that about 3 GB stays free after the start (`6,293` slots, about `4.7 GB/rank`, at KV `1,048,576`; `4,926` slots, about `3.7 GB/rank`, at KV `1,310,720`), and can be set before a start; unused KV memory is also lent to promotion. Measured at `5.60 GB/rank`: **`0.01500`–`0.01849` Assistant KLD / `94.74–95.77 %` Top-1** (`4.0–4.9×` lower KLD than `E8-1.15bpw`) and full **`1.31M` KV (`DCP=8`)** support.
- **Zero-VRAM kernel & collective speedups across `TP8` & `TP8 + Pen4` (`K31_TP8_FAST=1`, default)**:
  - KDA 69-layer 4-way wide `EXL3` fold + 2-way `[fa|b]` BF16 GEMM; MLA 24-layer 4-way `[qa|kva|ix_wk|ix_wp]` BF16 GEMM; Layer-0 Dense MLP 2-way fold + 92-layer `G_FRONT` / `G_LU` 8-way wide fold; `TP8 + Pen4` zero-`FP32`-bounce direct `BF16` `AS_M(c)` combine + binary-searched `pex_k_scatter_add_y16_chunk`; and zero-`AllGather` greedy decode.
  - Accelerates 8-node `TP8` 8K/16K prefill by **`+13.8–14.2 %` (`789–821 → 901–934 tok/s`)** and greedy decode by **`+10.3 %` (`29.3 → 32.3 tok/s`, peak `33.7`)**, and raises 12-node `TP8 + Pen4` (`0.00712` Assistant KLD = **`10.39×` lower than `E8-1.15bpw`**, `97.54 %` Top-1) greedy decode to **`35.1–35.4 tok/s` mean (`37.5 tok/s` peak)** with **`0.0 MB` extra VRAM**.
- **Native C++/CUDA Multimodal Vision (`MoonViT` + `PatchMergerV2` BF16, `VISION=auto`)**:
  - Zero-PyTorch 27-layer `MoonViT` (Blackwell `sm_121a` Tensor Core FlashAttention-2, 2D RoPE, bilinear `pos_emb`) + `PatchMergerV2` (`853.3 MiB` unquantized BF16, `cos_sim 0.9989–0.9994` to PyTorch reference, bit-exact `0.0` preprocessing diff) executed on a single designated rank (`Rank 1`, `+0.94 GB`; **`+0 MB` on `head`, other TP ranks, and Pendants**; `~33 ms` warm encode + RoCE broadcast; **`0.0 %` text speed impact**).
  - Automatic `vision.safetensors` extraction & distribution at startup from `source/original`, SHA-256 negative synthetic token IDs for zero-change `pool` KV prefix caching (**`0 ms` `MoonViT` skip** on multi-turn follow-ups with zero same-resolution collision), OpenAI `/v1/chat/completions` `image_url` support (single/multi-image, RGBA, SSE streaming, composable with `json_schema`), and panel `[ CHAT ]` image button, drag & drop, `Ctrl+V` paste, and thumbnail preview.
- **Public Method A ([`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits), `8× NVIDIA B300` FP32 teacher-logits) & throughput benchmark suite (`benchmarks/`)**:
  - Trilingual reports ([benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md), [benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md), [benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md)) and raw 11-domain JSON results (`163,840`-vocab IEEE-754 `float64` `log_softmax` KLD & Top-1 across `TP8 + Pen4`, `TP8`, `TP4 1/2/3/4-bit` 1-Pass & 2-Pass Decode, `TP4 2/3/4-bit`, and Vision).

### Highlights from R3 (20261213-de1ff60c)

- **Node-first launch workflow (8–16 nodes) & automatic startup weight cutting / container push**:
  - `[ LAUNCH ]` (and `k31-launch choose`) now follows a clean **1) Select Nodes** (`8n` / `12n` / `16n` presets or any
    2–8 Pendant checkboxes) → **2) Select Weights** (`EXL3 3-bit + MXFP4`, `EXL3 3-bit`, `MXFP4`, `EXL3 3-bit + ARQ`,
    `EXL3 2-bit + ARQ (Slice-8)`, `non-expert`, `head`, `DSpark`, `SpecTree`, `KV size`, `Concurrent inference`) →
    **3) `Check` / `Start`** flow.
  - The separate manual weight-cutting tab has been removed: place un-sliced base weights under `~/expertatlas/kimi31/source/` on
    `head` only and press `Start`. Any missing engine container image (`k31:20261223-faf10d48`) is pushed automatically, and any
    missing weight slices are cut, verified, and distributed over 200GbE RoCE. Subsequent starts open each node's local
    files read-only with **zero network transfers and zero disk writes** (even if `source/` on `head` is deleted afterwards).
- **Standalone pre-launch `Check` button (`k31-launch dist-check`)**:
  - Pressing `Check` runs **standalone the exact same pre-flight check executed when `Start` is pressed**—settings/port/KV
    rules, node×weight compatibility & per-node **128 GB memory estimator**, and a ~0.2 s parallel SSH check across all
    selected nodes (RoCE link carrier, GPU health & idle check, live `MemAvailable`, Docker image layers/manifest, and
    exact byte-size verification of sliced weight files)—with a toggleable per-node **`Details`** breakdown.
- **SpecTree multi-branch draft tree verification (`SPEC_TREE=auto` default)**:
  - Verifies up to 4 DSpark candidate draft branches in a single weight cycle using a tree attention mask across MLA, DSA,
    KDA, and MoE. Non-branching steps bypass tree indexing with zero overhead (preserving full 925–950 tok/s prefill), and
    `Auto` (`auto`, default) switches step by step based on config, temperature, thinking state, draft confidence, and
    acceptance length (also switchable live on `[ NODE ]` or via `POST /v1/schedule`).
- **8-node TP8 standalone (`Slice-8`), built-in `Guide` tab, and `Usage data` (default `None`)**:
  - Supports running on **8 TP nodes without Pendants** via 4K-aligned CRC64 + SHA-256 verified **Slice-8** records
    (`~/expertatlas/kimi31/s8_cache/`).
  - Added a built-in **`Guide`** (`使い方`) tab in the panel header with directory trees, disk requirements, Hugging Face
    download commands, and API/CLI examples. Renamed "Learning data" to **`Usage data`** (`使用頻度データ`) and changed its
    startup default to `None` (since live swapping adapts dynamically without pre-loaded usage history).

### Highlights from R2 and earlier releases (20261202-dd20409f to 20261211-2184eb3f)

- **Zero-stall 3/4-bit live expert swapping (on by default, `LIVE_MIX=1`).** On 12-node `EXL3-3 + MXFP4` mixing (21 % =
  17,192 MXFP4 slots; existing cut parts work unchanged), a background thread promotes and demotes experts between MXFP4
  and EXL3 3-bit from NVMe in real time without pausing decode.
  - **Soft-Pin (100 % dynamic adaptation)**: the startup allocation begins with decaying seed scores rather than hard pins,
    so every expert can be promoted or evicted dynamically by recent frequency and per-expert KL sensitivity (bundled in
    `arq_scores.bin`). Dedicated copy streams and one-step quarantine slots keep step-boundary overhead effectively 0 ms.
  - **Higher effective and quality bpw**: at the same 3.21-bit stored average, pick-count effective bits rise from ~3.5 bpw
    (static table) to **~3.7–3.8 bpw** (physical EXL3 3.005 / MXFP4 4.25 bpw), and routing-weight² / KL-sensitivity
    weighted **quality bpw reaches ~4.0+ bpw** as residency adapts to the active topic.
  - To run with a fixed table (and manual two-step "Expert optimization" in `[ BITS ]`), turn off "3/4-bit live swap"
    (`LIVE_MIX`) in Engine settings.
- **Faster 12-node 3/4-bit prefill and decode**: GB10 mixed-MoE kernel and prefill pipeline tuning bring 128K coding-bench
  prefill to **~925–950 tok/s** and 16K decode steps (1 / 2 / 4 / 8 rows) to **59.7 / 70.7 / 92.2 / 121.65 ms** (**25–27 tok/s**
  sustained decode).
- **Idle GPU clock power saving (`k31_clockd`, `IDLE_CLOCK=1`)**: after 30 seconds with no request or swap, the front drops
  every node's GPU clock to 300 MHz and raises it automatically before the next request (install once via
  `~/expertatlas/kimi31/bin/k31-install.sh clockd install`; `[ NODE ]` shows `Clock control ● running/all` and a moon icon while resting).
- **Expert Atlas panel upgrades**:
  - **Live concentric-ring swap animation & clean 4/3-bit partitioning**: promoted 4-bit experts fly counter-clockwise
    toward 9 o'clock and demoted 3-bit experts fly clockwise along each layer's ring, keeping 4-bit and 3-bit arcs cleanly
    separated at all times.
  - **Live `[ BITS ]` quality telemetry**: displays pick-count `Effective bpw`, `Quality bpw (KL / w²)`, `Live turnover`
    (TP / Pendant turnover % and cumulative swap count), and an explanatory info popover.
  - **Collapsible `[ CHAT ]`**: built-in browser-stored (`localStorage`) streaming chat directly below the circle and speed
    averages, with collapsible thinking blocks, multi-turn KV cache continuation, and local Markdown (`.md`) download.
  - **71 % lower live stream bandwidth & adaptive mobile pacing**: 10-bit binary packing (`pack=1`) cuts active decode panel
    traffic by ~71 % (and initial page-open burst by 97 %), while fractional arrival-interval pacing keeps expert flashes
    smooth on mobile/VPN links and 120 Hz screens.
- **12-node 3/4-bit mixing & placements**: reading the top 21 % (17,192) experts in MXFP4 and the rest in EXL3 3-bit cuts KL
  to the original model from 0.0286 to **0.0146** (against the ~0.011 floating-point reordering floor). Includes the ~25 %
  Pendant placement `place-p4-25`, preset tables, and `seed-ops8` usage data.
- **Stable Pendant memory & structured output**: all row-bucket CUDA Graphs (1, 2, 3, 6, 8, 12, 16) are captured at startup
  so concurrent requests never erode free memory. Optional schema-constrained `response_format` (`json_object`, `json_schema`)
  and `tool_choice` via llguidance (`STRUCTURED=1`).
- **Documentation**: full operational & API guide (`K31_GUIDE_en.md`) and complete binary/slice specification
  (`K31_WEIGHTS_FORMAT_en.md`).

## How it runs

- **8 TP nodes** (4 in the TP4 standalone setup) run the engine: each holds an equal share of every non-expert matrix and
  its share of the experts (all of them are on the TP nodes when there is no Pendant). The first one,
  the **head**, also runs the API (port 8131), the panel (8141) and the image registry.
- **Pendant nodes** (8, or 4; none in the 8-node TP8 and 4-node TP4 standalone setups) each sit on their own cable to one TP node and compute their share of the experts.
- **DSpark**, a small draft model, guesses the next tokens; the model checks them in one pass (a *weight cycle*) and
  keeps what is right, so decoding is about 1.5–2 times as fast with the same output.
- **Copy drafts**: when the answer writes out again text that is already in the conversation (a file or a document
  rewritten with a few changes), the draft is taken from where that text appeared and checked in the same way. On such
  requests a token takes 18–33 % less time; other requests are unchanged. Adding `K31_SV_COPY=0` to the engine settings'
  "Other environment variables" turns it off.
- On the first start, the weights are automatically **cut** from `head`'s `source/` into each node's share (*parts* or
  *Slice-8*) and placed on that node; subsequent starts read each node's local files read-only (about 3.5 minutes, zero
  transfers and zero disk writes).

## Setups

| | 16 nodes | 12 nodes, 3/4-bit mixing (recommended) | 8 nodes, TP8 standalone (Slice-8) | 4 nodes, TP4 standalone (Slice-8) |
|---|---|---|---|---|
| Nodes | 8 TP + 8 Pendant | 8 TP + 4 Pendant | 8 TP (no Pendant) | 4 TP (no Pendant) |
| Experts | MXFP4, as released | 21 % (17,192) in MXFP4, rest EXL3 3-bit (live swap) | EXL3 3-bit (+ MXFP4 mix) or EXL3 2-bit + 3/4-bit ARQ | 100 % VRAM `EXL3 1/2-bit + 3/4-bit ARQ` (+ live `2-Pass Decode`), or NVMe `2/3/4-bit` |
| Expert map | `standard-map.bin` | `pendant4-map.bin` (Pendants on TP ranks 2, 5, 6, 7) | none (TP 8-way Slice-8) | none (Dual-Half Slice-8) |
| Method A Assistant KLD / Top-1 (vs `8× B300` FP32) | ~floor | **`0.00712` / `97.54 %`** | **`0.01500` / `95.77 %`** (`2/3/4-bit ARQ`) | **`0.02609` / `94.83 %`** (2-Pass) · `0.01666` / `95.23 %` (NVMe `2/3/4b`) |
| Method A, all `512` cuts, counted as on the `E8-1.15bpw` card (Assistant KLD / Top-1, prefill path) | not measured | **`0.01501` / `96.78 %`** | **`0.03145` / `94.43 %`** | `0.06596` / `91.08 %` |
| Prefill / Decode speed (`EXL3 5-bit` NE, `SpecTree`) | ~930+ / ~27+ tok/s | **`~929` / `35.1–37.5 tok/s`** (`1.31M` KV) | **`901–934` / `32.3–33.7 tok/s`** (up to `1.31M` KV) | **`465–568` / `24–61 tok/s`** (1-Pass) or **`13.5–17.7 tok/s`** (2-Pass) |

**Method A** is the external evaluation against [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (full `163,840`-vocab FP32 teacher logits captured on `8× NVIDIA B300`). The two Method A rows use different conditions. The upper row is a subset of `11` cuts, counted without the header tokens of a reply; the lower row is all `512` cuts counted as on the `E8-1.15bpw` card (Assistant KLD `0.07391` / Top-1 `90.54 %`). Use the lower row when comparing with the card (details in §7 of [benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md)).

All setups run from the same image: you simply pick the nodes and weight format on `[ LAUNCH ]`, so one fleet can switch
freely on the panel. The non-experts run in BF16 (as released) or EXL3 5-bit (decode about 20 % faster, more room for KV).

3/4-bit mixing puts the EXL3 3-bit and the MXFP4 expert parts of the same map on each node, and chooses an initial MXFP4
allocation at the start. The maker's combination, table and placement (the Pendants take about 25 % of the computation)
are in the package and are put in place when you install. While running, experts are swapped live in the background
between MXFP4 and EXL3 3-bit without pausing inference by default (or swapped manually from usage counts when live swap
is turned off). Measured on the maker's fleet (EXL3 5-bit non-experts, DSpark on): prefill 925–950 tok/s at 32K–128K,
sustained decode 25–27 tok/s, a step 59.7 ms (1 row) to 121.65 ms (8 rows).

## What you need

- DGX Spark ×4, ×8, ×12 or ×16, DGX OS. The disk space depends on the setup (breakdown in the guide, §2):
  - 16 nodes: the head about 1.71 TB free (a 4 TB model), the other nodes about 110 GB.
  - 12 nodes with 3/4-bit mixing: the head about 1.75–2.85 TB (the lower if you place the sources one at a time), the other
  TP nodes about 215 GB, the Pendants about 255 GB.
  - 8 nodes (TP8 standalone): about 3.31 TB of source weights in all, and about 230 GB of cut weights on each node.
  - 4 nodes (TP4 standalone): about 3.65 TB of source weights in all, and about 540 GB of cut weights on each node. That does
    not fit on one node even with 4 TB, so spread the sources over several nodes (`--source-nodes`); the node that holds the
    original model (1.56 TB) has to be a 4 TB model.
- TP nodes: one CX7 port on a 200G switch (4 nodes also run as a switchless ring, guide §4.1). Each Pendant: its own CX7 cable to one TP node.
- docker and the NVIDIA Container Toolkit (GPU containers without sudo), python3, zstd, passwordless sudo, ssh from the
  head to every node.
- The internet on the head while installing: Docker Hub, NVIDIA's CUDA repository, Ubuntu, PyPI (the runtime, a few
  minutes) and Hugging Face (the weights).
- The engine is built for the GB10 (DGX Spark) only.

## Getting started

    v=20261223-faf10d48; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # every file OK
    cp topology.example.yaml my-topology.yaml                  # write your fleet: nodes, addresses, devices
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # assembles the image here, then installs
    ~/expertatlas/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

Then, on the head:

1. **Place base weights** under `~/expertatlas/kimi31/source/` on `head` or designated storage nodes (`~/expertatlas/kimi31/bin/k31-install.sh pull-weights --profile tp4|tp8|tp8-exl3-2|tp8-pen4|tp8-pen8 --source-nodes "<node_id,...>"` downloads and SHA256-verifies them from Hugging Face automatically; maps come from this package; see the panel's `Guide` tab for exact paths and commands).
2. **Select nodes & weights, then Start**: on the panel (`http://<head>:8141/panel?lang=en`), pick **Nodes** (`4 nodes` / `8n` / `12n` / `16n`, etc.) and **Weight format** on `[ LAUNCH ]`, optionally press **`Check`** to run the pre-flight check standalone, and press **`Start`** (or via CLI: `k31-launch choose --pendants pen4 --format exl3-3+mxfp4 --non-expert exl3-5`, `k31-launch dist-check`, `k31-launch start --check`). The first start cuts & distributes slices automatically (~20 min); subsequent starts boot directly (~3.5 min) with zero transfers (if `head` disk space is tight, `k31-weights make` can still cut one source at a time).
3. **Use the API / `[ CHAT ]`**: OpenAI-compatible at `http://<head>:8131/v1` (model `kimi-k3.1-pro`) or `[ CHAT ]` on the panel.

Each step, the screens and the commands are in the guide.

## Documentation

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| The full guide: preparing, installing, the weights, cutting, starting, the API, troubles | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| The format of the weight parts: how the original files are cut into parts, the formats of the maps, tables and placements, what the engine checks (for cutting or checking by hand, or with an AI, without the tool) | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |
| Accuracy (`8× NVIDIA B300` FP32 teacher-logits Method A across 11 domains) & throughput benchmarks across 12 / 8 / 4 nodes and Vision | [benchmarks/BENCHMARKS_ja.md](benchmarks/BENCHMARKS_ja.md) | [benchmarks/BENCHMARKS_en.md](benchmarks/BENCHMARKS_en.md) | [benchmarks/BENCHMARKS_zh-CN.md](benchmarks/BENCHMARKS_zh-CN.md) |

The Japanese documents are the originals; the English and Chinese ones are their translations. The full C++/CUDA sources of
the engine (`k31`) and Pendant daemon (`pexd`) (`include/`, `kernels/`, `host/`, `tests/pex/`, `Makefile`), together with the
Python and shell sources of the weights tool, launcher and front (`tools/`), are published in this repository (release archives
`k31-<Version>.files.tar.zst` bundle prebuilt `k31/bin/` and `k31/tools/`).

## The weights

| What | Path under `source/` | Used by | Hugging Face |
|---|---|---|---|
| The original model (BF16 NE + MXFP4 experts + Vision) | `original/Kimi-K3.1-Pro/` | All configurations (required) | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark (the draft model) | `dspark/Kimi-K3.1-Pro-DSpark/` | All configurations (recommended) | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark), revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| Non-experts EXL3 5-bit + head EXL3 6-bit | `ne-exl3-v3/` | All configurations (recommended) | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| Experts in EXL3 3-bit | `exl3-3-v3/` | 12 nodes (`TP8 + Pen4`) | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |
| Experts in EXL3 2-bit | `exl3-2-v3/` | 8 nodes (`TP8`), 4 nodes (`TP4`) | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit) |
| Experts in EXL3 1-bit | `exl3-1-v3/` | 4 nodes (`TP4`) | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-1bit) |
| Experts ARQ R1 residuals (3-bit) | `arq-k2r1/` | 8 nodes (`TP8`), 4 nodes (`TP4`) | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R1-3bit) |
| Experts ARQ R2 residuals (4-bit) | `arq-k2r2/` | 8 nodes (`TP8`), 4 nodes (`TP4`) | [fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-ARQ-R2-4bit) |

## Security

**The panel and the API have no authentication.** Use them on a trusted LAN only; do not expose them to the internet.

## License

Fiore-lab's files (the engine k31 and the Pendant daemon pexd, the front, the panel, the launcher, the scripts, the
weights tool, `standard-map.bin`, `pendant4-map.bin`) are under the Apache License 2.0 (`LICENSE`, `NOTICE`). The font
embedded in the panel (M PLUS 1 Code) is under the SIL Open Font License 1.1, and llguidance (`bin/libllguidance.so`,
the grammar engine of the structured output, which is on by default) under the MIT License. The package holds no other
third-party software: the install fetches the runtime from its publishers (NVIDIA's CUDA base image under the NVIDIA
Deep Learning Container License, the CUDA runtime and cuBLAS under the CUDA Toolkit EULA, Ubuntu's packages, NCCL and
the Python packages from PyPI, the registry image from Docker Hub), each under its own license, which applies to you as
you install it: `THIRD_PARTY_NOTICES.md` lists them.

The model and every weight made from it (the cut parts, the EXL3 5-bit non-experts, the EXL3 3-bit, 2-bit and 1-bit
experts, the ARQ residuals R1 and R2) are under the
Kimi K3.1-Pro License (Moonshot AI, `LICENSE` in the model's folder): keep its copyright and permission notice with every
copy; a Model-as-a-Service business over 20 million US dollars a year needs an agreement with Moonshot AI, and a product
over 100 million monthly users or 20 million US dollars a month must display "Kimi K3.1-Pro" (internal use excepted).
The DSpark model (Inferact) is under the same license (`LICENSE` in its folder).

Kimi is a trademark of Moonshot AI. NVIDIA, CUDA, DGX Spark and ConnectX are trademarks of NVIDIA Corporation. Expert
Atlas Kimi K3.1-Pro is an independent project of Fiore-lab: it is not affiliated with, sponsored or endorsed by
Moonshot AI, NVIDIA, Inferact or Red Hat.

## Acknowledgments

This package stands on other people's open work. Thank you to:

- **Moonshot AI**, for Kimi K3.1-Pro: its weights, tokenizer and chat encoding, released under an open license.
- **Inferact** and **Red Hat AI's speculators team**, for the DSpark draft model.
- **turboderp** and the **ExLlamaV3** contributors, for the EXL3 format and the quantizer that made the EXL3 weights;
  the engine's EXL3 kernels are our own, written to match ExLlamaV3's results bit for bit.
- The authors of **QTIP** (Cornell RelaxML), the trellis quantization EXL3 builds on.
- **DeepSeek-AI**, for Multi-head Latent Attention and DeepSeek Sparse Attention, the attention designs the model uses.
- The **flash-linear-attention (fla)** project, whose Kimi Delta Attention code was our reference for the KDA layers.
- **SGLang** and **vLLM**, the reference implementations we checked our results and the API against.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), TensorFold contributors): Expert Atlas
  began on it, and its kernels were a reference and a benchmark for this engine's.
- **NVIDIA**, for DGX Spark, CUDA and NCCL; **Hugging Face**, for the hub, transformers, tokenizers and safetensors.
- **llguidance** ([guidance-ai/llguidance](https://github.com/guidance-ai/llguidance), Microsoft): the grammar engine of
  the structured output, which the package carries as `bin/libllguidance.so`.
- The **M+ FONTS Project**, for M PLUS 1 Code.

The engine's code is Fiore-lab's own: the projects above were read, run and compared against, not copied.

## Questions and faults

The Issues of this repository (https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/issues).
