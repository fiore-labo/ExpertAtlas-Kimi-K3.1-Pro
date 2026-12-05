# Expert Atlas Kimi K3.1-Pro

**English** | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

Kimi K3.1-Pro (Moonshot AI: 92 layers, 896 experts a layer, 1.56 TB as released) on NVIDIA DGX Spark (GB10, 128 GB of
unified memory each): **16 nodes** with the experts as released (MXFP4), or **12 nodes** with 4 Pendants. On 12 nodes,
**3/4-bit mixing** is recommended: the most used experts are read in MXFP4, the rest in EXL3 3-bit (more accurate than
all EXL3 3-bit: KL to the original model 0.0286 → 0.0146). Package **20261206-21d1fa1d**.

The package holds what Fiore-lab wrote (`k31-20261206-21d1fa1d.files.tar.zst`): the engine, the Pendant daemon, the
OpenAI-compatible API (the front), the panel (Expert Atlas), the launcher, the start script and the weights tool. Its
only third-party parts are the panel's font and llguidance (MIT, `bin/libllguidance.so`, the grammar engine of the
structured output, which is off by default; see License). The install assembles the image `k31:20261206-21d1fa1d` on your head
over the runtime k31-runtime:r3, which it builds there from its publishers' own sources: NVIDIA's CUDA base image and CUDA
repository, Ubuntu and PyPI. The weights are not in the package either: they come from Hugging Face.

## What is new (since 20261202-dd20409f)

- **Higher accuracy on 12 nodes (3/4-bit mixing).** Each expert is read in EXL3 3-bit or in MXFP4 (the original model's
  4-bit). With the 21 % most used (17,192 experts) in MXFP4, the KL to the original model falls from 0.0286 (all EXL3
  3-bit) to **0.0146**. Against the floor of changing only the order of the sums (about 0.011), about four fifths of what
  the quantization added is won back (Fiore-lab's fleet, measured on coding and operations text).
  - **Effective bits**: stored, the experts average 3.21 bits (MXFP4 counted as 4, EXL3 3-bit as 3), but the 4-bit ones
    are the most picked, so the experts actually picked average about 3.5 bits (the effective bits, shown on the panel's
    hub): about half of the picks are 4-bit (coding and operations text; 3.3–3.4 bits on a Japanese novel).
  - Fiore-lab's combination, tables and placement are in the package and the install puts them under the root. Once the
    two expert parts (EXL3 3-bit and MXFP4) are cut, they can be chosen as they are.
  - While running, the panel's [ BITS ] chooses again which experts are MXFP4 from how often they were used, and swaps
    them in place with no restart.
- **Placements**: the experts' layout is set from a target share of the work on the Pendants, saved and chosen at the
  start. 20–25 % was the fastest on Fiore-lab's fleet; the package's `place-p4-25` is about 25 %.
- **Faster decode steps** (12 nodes, 3/4-bit, 16K context, 1 / 2 / 4 / 8 rows): 63.4 / 74.9 / 96.9 / 124.1 ms →
  60.55 / 71.75 / 92.2 / 121.65 ms. The output's bits are the same as before.
- **The Pendants' memory stays put**: a Pendant's compute graphs are made for row buckets (1, 2, 3, 6, 8, 12, 16), all of
  them at the start. Concurrent requests no longer eat its free memory (lowest 2.4 GB → 4.9 GB on Fiore-lab's fleet).
  Same output, same speed.
- **Structured output** (off by default): `response_format` (`json_object`, `json_schema`) and `tool_choice` (`required`,
  a function's name) held to their JSON schema. Turn on "Structured output" (構造化出力) in Engine settings and restart.
- **The panel**: KV POOL as a tree, the experts' arc in the colours of their bits, the [ BITS ] and [ PLACEMENT ] cards,
  the launch screen's combination, table and placement.
- **Commands**: `k31-weights make … --map pendant4-map --format exl3-3+mxfp4` (both parts and their combination),
  `k31-launch choose --combo <combination> --placement <placement>`.
- **Learning data**: a stop no longer saves the counts of use by itself. [ BITS ]' "Save learning data" saves them, and the launch
  screen chooses the one a start reads.
- **Documents**: the guide's §10 now describes the API in full (tool calls, the forms structured output accepts and refuses, curl
  examples). A new document, "The format of the weight parts" (`K31_WEIGHTS_FORMAT_en.md`), describes how the source files are cut,
  the maps, the forms of tables and placements, and what is checked at start, far enough to make parts without the tool.

## How it runs

- **8 TP nodes** run the engine: each holds 1/8 of every non-expert matrix and its share of the experts. The first one,
  the **head**, also runs the API (port 8131), the panel (8141) and the image registry.
- **Pendant nodes** (8, or 4) each sit on their own cable to one TP node and compute their share of the experts.
- **DSpark**, a small draft model, guesses the next tokens; the model checks them in one pass (a *weight cycle*) and
  keeps what is right, so decoding is about 1.5–2 times as fast with the same output.
- **Copy drafts**: when the answer writes out again text that is already in the conversation (a file or a document
  rewritten with a few changes), the draft is taken from where that text appeared and checked in the same way. On such
  requests a token takes 18–33 % less time; other requests are unchanged. Adding `K31_SV_COPY=0` to the engine settings'
  "Other environment variables" turns it off.
- Before the first start, the weights are **cut** into each node's share (*parts*) and put on that node; a start then
  reads only its own share (about 3.5 minutes).

## Setups

| | 16 nodes | 12 nodes, 3/4-bit mixing (recommended) | 12 nodes, EXL3 3-bit only |
|---|---|---|---|
| Nodes | 8 TP + 8 Pendant | 8 TP + 4 Pendant | 8 TP + 4 Pendant |
| Experts | MXFP4, as released | 21 % (17,192, the most used) in MXFP4, the rest in EXL3 3-bit | EXL3 3-bit ([fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit)) |
| Expert map | `standard-map.bin` | `pendant4-map.bin` (Pendants on TP ranks 2, 5, 6, 7) | the same |
| Download | the model 1.56 TB, DSpark 5 GB (+ EXL3 5-bit non-experts 34 GB, optional) | the same + the EXL3 3-bit experts 1.02 TB | the same |
| Expert bits, stored mean / effective (MXFP4 counted as 4, EXL3 3-bit as 3) | 4 / 4 | 3.21 / about 3.5 | 3 / 3 |
| KL against the original model, code and operations text (the floor, from only reordering the computation: about 0.011) | the floor | 0.0146 | 0.0286 |

All three use the same image: the setup is the parts you cut and choose at the start, so one fleet can hold them side by
side and switch on the panel. The non-experts run in BF16 (as released) or EXL3 5-bit (decode about 20 % faster, more
room for KV).

3/4-bit mixing puts the EXL3 3-bit and the MXFP4 expert parts of the same map on each node, and chooses at the start
which experts are read in MXFP4 (the table). The maker's combination, table and placement (the Pendants take about 25 %
of the computation) are in the package and are put in place when you install. While it runs, the table can be chosen
again from the counts of use and swapped in without a restart. Measured on the maker's fleet (EXL3 5-bit non-experts,
DSpark on): prefill 925–941 tok/s at 32K, a longer decode 40.3 ms a token (24.8 tok/s), a step 60.55 ms (1 row) to
121.65 ms (8 rows).

## What you need

- DGX Spark ×16 (or ×12), DGX OS. The head needs about 1.71 TB free (a 4 TB model); the other nodes about 110 GB.
  12 nodes with 3/4-bit mixing: the head about 1.75–2.85 TB (the lower if you place the sources one at a time), the other
  TP nodes about 215 GB, the Pendants about 255 GB.
- TP nodes: one CX7 port on a 200G switch. Each Pendant: its own CX7 cable to one TP node.
- docker and the NVIDIA Container Toolkit (GPU containers without sudo), python3, zstd, passwordless sudo, ssh from the
  head to every node.
- The internet on the head while installing: Docker Hub, NVIDIA's CUDA repository, Ubuntu, PyPI (the runtime, a few
  minutes) and Hugging Face (the weights).
- The engine is built for the GB10 (DGX Spark) only.

## Getting started

    v=20261206-21d1fa1d; u=https://github.com/fiore-labo/ExpertAtlas-Kimi-K3.1-Pro/releases/download/$v
    mkdir k31-$v && cd k31-$v && curl -fLO $u/SHA256SUMS
    awk '{print $2}' SHA256SUMS | while read -r f; do curl -fLO "$u/$f"; done
    sha256sum -c SHA256SUMS                                    # every file OK
    cp topology.example.yaml my-topology.yaml                  # write your fleet: nodes, addresses, devices
    bash k31-bootstrap.sh k31-$v.files.tar.zst --topology my-topology.yaml   # assembles the image here, then installs
    ~/kimi31/bin/k31-install.sh topology-check                 # TOPOLOGY OK

Then, on the head:

1. **Get the weights** into `~/kimi31/source/` (Hugging Face; the maps from this package).
2. **Cut them into parts**: the panel's Weights screen (`http://<head>:8141/panel`), or `k31-weights make`. About
   20 minutes for 16 nodes.
3. **Start**: the panel's [ LAUNCH ] (choose the experts part or combination: it decides the Pendants), or
   `k31-launch start --check`.
4. **Use the API**: OpenAI-compatible at `http://<head>:8131/v1` (model `kimi-k3.1-pro`).

Each step, the screens and the commands are in the guide.

## Documentation

| | 日本語 | English | 简体中文 |
|---|---|---|---|
| The full guide: preparing, installing, the weights, cutting, starting, the API, troubles | [K31_GUIDE_ja.md](K31_GUIDE_ja.md) | [K31_GUIDE_en.md](K31_GUIDE_en.md) | [K31_GUIDE_zh-CN.md](K31_GUIDE_zh-CN.md) |
| The format of the weight parts: how the original files are cut into parts, the formats of the maps, tables and placements, what the engine checks (for cutting or checking by hand, or with an AI, without the tool) | [K31_WEIGHTS_FORMAT_ja.md](K31_WEIGHTS_FORMAT_ja.md) | [K31_WEIGHTS_FORMAT_en.md](K31_WEIGHTS_FORMAT_en.md) | [K31_WEIGHTS_FORMAT_zh-CN.md](K31_WEIGHTS_FORMAT_zh-CN.md) |

The Japanese documents are the originals; the English and Chinese ones are their translations. The sources of the weights tool,
the launcher and the front (Python and shell) are in the release's `k31-<Version>.files.tar.zst`, under `k31/tools/` (the
engine and the Pendant daemon are binaries only).

## The weights

| What | Hugging Face |
|---|---|
| The model | [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` |
| DSpark (the draft model) | [Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark), revision `e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f` |
| Non-experts in EXL3 5-bit (optional) | [fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-non-expert-EXL3-5bit) |
| Experts in EXL3 3-bit (12 nodes) | [fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit](https://huggingface.co/fiore-lab/Kimi-K3.1-Pro-experts-EXL3-3bit) |

## Security

**The panel and the API have no authentication.** Use them on a trusted LAN only; do not expose them to the internet.

## License

Fiore-lab's files (the engine k31 and the Pendant daemon pexd, the front, the panel, the launcher, the scripts, the
weights tool, `standard-map.bin`, `pendant4-map.bin`) are under the Apache License 2.0 (`LICENSE`, `NOTICE`). The font
embedded in the panel (M PLUS 1 Code) is under the SIL Open Font License 1.1, and llguidance (`bin/libllguidance.so`,
the grammar engine of the structured output, which is off by default) under the MIT License. The package holds no other
third-party software: the install fetches the runtime from its publishers (NVIDIA's CUDA base image under the NVIDIA
Deep Learning Container License, the CUDA runtime and cuBLAS under the CUDA Toolkit EULA, Ubuntu's packages, NCCL and
the Python packages from PyPI, the registry image from Docker Hub), each under its own license, which applies to you as
you install it: `THIRD_PARTY_NOTICES.md` lists them.

The model and every weight cut from it (the parts, the EXL3 5-bit non-experts, the EXL3 3-bit experts) are under the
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
