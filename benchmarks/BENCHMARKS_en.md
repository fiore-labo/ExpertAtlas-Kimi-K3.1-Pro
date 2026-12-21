# Expert Atlas Kimi K3.1-Pro Accuracy & Throughput Benchmarks (TP8 & TP4 Slice-8 2/3/4-bit ARQ)

**English** | [日本語](BENCHMARKS_ja.md) | [简体中文](BENCHMARKS_zh-CN.md)

Accuracy and throughput measurements for **Expert Atlas Kimi K3.1-Pro** running standalone on **8× NVIDIA DGX Spark (`TP8`)** and **4× NVIDIA DGX Spark (`TP4`, zero-reconversion dual-half `Slice-8`)** (`GB10` 128 GB UMA) with **`EXL3 2-bit` experts + simultaneous `3-bit (R1) / 4-bit (Direct R2) ARQ` live buddy pool**.  
Raw machine-readable results across all 11 domains are provided in [`method_a_b300_teacher_logits_tp8_234.json`](method_a_b300_teacher_logits_tp8_234.json) (`TP8`), [`method_a_b300_teacher_logits_tp4_234.json`](method_a_b300_teacher_logits_tp4_234.json) (`TP4`), [`method_a_b300_teacher_logits_tp4_2pass_decode.json`](method_a_b300_teacher_logits_tp4_2pass_decode.json) (`TP4` 2-Pass Decode), and [`method_a_b300_teacher_logits_tp8_pen4_fast.json`](method_a_b300_teacher_logits_tp8_pen4_fast.json) (`TP8` & `TP8 + Pen4` Before/After Speedups + Method A).

---

## 1. External Neutral Benchmark (Method A: `Kimi-K3.1-Pro-Teacher-Logits`)

- **Dataset**: [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (`cuts-2048/`, 11 domains from NVIDIA `Nemotron` and Nebius `SWE-agent`)
- **Teacher Reference**: Unmodified official `moonshotai/Kimi-K3.1-Pro` captured on **8× NVIDIA B300** (`SGLang + FlashInfer` TP8/EP8), full `163,840`-vocabulary FP32 logits
- **Evaluated Configuration**: Live Expert Atlas **TP8 `EXL3 2/3/4-bit (ARQ Slice-8)`** endpoint (`K31_NE=k5`, `K31_HEAD=k6`, `128K KV`, `DCP=8`, `5.60 GB/rank` ARQ buddy pool with `60%` 4-bit share)
- **Scoring Protocol**: 3 evenly-spaced cuts per domain across all 11 domains (**33 cuts = `67,551` scored token positions**, including `27,270` Assistant generation positions), evaluated with exact IEEE-754 `float64` full-vocabulary (`163,840`) `log_softmax` forward $\mathrm{KL}(P_{\text{teacher}} \parallel P_{\text{quant}})$ in nats and Top-1 agreement

> Note: the Method A figures in §1–§5 come from subsets of `11` / `33` cuts and count the assistant span differently from the `E8-1.15bpw` card. For all `512` cuts counted as on the card, see **§7**.

### 1.1 Global Summary

| Span & Metric | **Expert Atlas `TP8 2/3/4-bit ARQ`** | `E8-1.15bpw` (Published on Same Dataset) | Comparison |
| :--- | :---: | :---: | :--- |
| **Assistant Span Mean KLD** | **`0.01849`** (`nKL 0.0245`) | `0.07391` (`nKL 0.0874`) | **`4.00×` lower KLD (`-75.0%` error)** |
| **Assistant Span Top-1 Agreement** | **`94.74%`** | `90.54%` | **`+4.20 pt` (mismatch cut `9.46% → 5.26%`)** |
| **Assistant High-Entropy (`H ≥ 1.0`) KLD** | **`0.04384`** | `0.15613` | **`3.56×` lower KLD** |
| **Assistant High-Entropy (`H ≥ 1.0`) Top-1** | **`85.53%`** | `77.43%` | **`+8.10 pt` on hard branching tokens** |
| **Equal-11 Domain All-Position Mean KLD** | **`0.19844`** *(BF16 head: `0.19841`)* | `0.28851` | **`1.45×` lower KLD** |
| **All-Position Median (`p50`) / `p90` KLD** | **`0.00791`** / **`0.1877`** | `0.0331` / `0.7313` | **`4.2×` lower `p50`, `3.9×` lower `p90`** |
| **All-Position Top-1 Agreement** | **`89.02%`** *(BF16 head: `89.04%`)* | `82.98%` | **`+6.04 pt`** |

- **`EXL3 6-bit` Serving `lm_head` Fidelity**: Scoring identical final hidden states with the unquantized `BF16 lm_head` (`0.198413`) vs the serving `EXL3 6-bit lm_head` (`0.198437`) differs by only **`ΔKL = 0.000024` nats** (weight cosine similarity `0.999766`).

### 1.2 Per-Domain Breakdown (All 11 Domains)

> Note: `All` includes ungenerated user prompts and raw tool output dumps. On **`Assistant` spans** (actual model responses), `TP8 2/3/4-bit ARQ` achieves **`3.0×–8.8×` lower KLD across every single domain** (and `3.7×–4.2×` lower KLD on prompt-only `pretrain` and `legal`).

| Domain | Assistant KLD<br>**`TP8 2/3/4b`** vs `E8` | Assistant Top-1<br>**`TP8 2/3/4b`** vs `E8` | All-Position KLD<br>**`TP8 2/3/4b`** vs `E8` | All Top-1<br>**`TP8 2/3/4b`** | Assistant KLD Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`agentic`** (Tool use) | **`0.01810`** vs `0.07987` | **`96.08%`** vs `91.02%` | **`0.62937`** vs `0.76903` | `80.65%` | **`4.4×`** |
| **`swe`** (SWE trajectories) | **`0.01350`** vs `0.11157` | **`96.88%`** vs `91.51%` | **`0.36965`** vs `0.57647` | `87.01%` | **`8.3×`** |
| **`math`** (Mathematics) | **`0.01382`** vs `0.05805` | **`96.87%`** vs `93.31%` | **`0.14797`** vs `0.14856` | `92.44%` | **`4.2×`** |
| **`science`** (Science) | **`0.01991`** vs `0.07266` | **`94.50%`** vs `90.81%` | `0.29204` vs `0.18567` | `87.04%` | **`3.6×`** |
| **`code`** (Competitive coding) | **`0.01866`** vs `0.05569` | **`93.54%`** vs `91.23%` | `0.16670` vs `0.14864` | `91.19%` | **`3.0×`** |
| **`chat_if`** (Instruction chat) | **`0.00928`** vs `0.07006` | **`96.44%`** vs `89.51%` | **`0.02712`** vs `0.09384` | `94.27%` | **`7.5×`** |
| **`multilingual`** (Multilingual) | **`0.02485`** vs `0.08974` | **`93.63%`** vs `89.53%` | **`0.22064`** vs `0.27734` | `88.18%` | **`3.6×`** |
| **`longctx`** (Long-context) | **`0.00131`** vs `0.01158` | **`93.10%`** vs `87.20%` | **`0.01998`** vs `0.05898` | `88.73%` | **`8.8×`** |
| **`safety`** (Safety) | **`0.03295`** vs `0.10316` | **`92.17%`** vs `86.69%` | **`0.14420`** vs `0.24199` | `87.98%` | **`3.1×`** |
| **`pretrain`** (Web text, prompt-only) | — | — | **`0.11925`** vs `0.50388` | **`90.62%`** *(E8: `75.98%`)* | **All-pos `4.2×`** |
| **`legal`** (Legal text, prompt-only) | — | — | **`0.04590`** vs `0.16922` | **`91.13%`** *(E8: `85.67%`)* | **All-pos `3.7×`** |

---

## 2. Internal Precision & Throughput Benchmarks (8× NVIDIA DGX Spark)

### 2.1 `All-2bit` vs `2/3/4-bit ARQ` Precision (vs 100% MXFP4 Reference)

| Context | Expert Configuration | Mean KLD | Median (`p50`) | `p95` KLD | Top-1 Agreement |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **2K Evaluation** | `EXL3 2-bit` only (no ARQ) | `0.07990` | `0.00072` | `0.3526` | `96.34%` |
| **2K Evaluation** | **`EXL3 2/3/4-bit ARQ`** (Mode A, 60% 4-bit share) | **`0.03250`** | **`0.00014`** | **`0.0972`** | **`98.54%`** |
| **32K Full Context** | **`EXL3 2/3/4-bit ARQ`** (`DCP=8`) | **`1.05589`** | **`0.06288`** | — | **`73.09%`** |
| **32K Tail 4K (28K–32K)** | **`EXL3 2/3/4-bit ARQ`** (`DCP=8`) | **`0.75409`** | — | — | **`76.16%`** |

### 2.2 8× NVIDIA DGX Spark (`TP8` Standalone, `128K KV`, `DCP=8`) Measured Throughput

| Prompt Length | Prefill Speed | Decode (`M=1`, no draft) | Decode (`DSpark` Linear `spec=8`) | Decode (`SpecTree Auto` `spec=12`) | Effective Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1.5K tokens** | `867.8 tok/s` | `18.0 tok/s` | **`29.4 tok/s`** | **`27.3 tok/s`** | 128/128 exact token match |
| **8K tokens** | **`961.5 tok/s`** | `16.4 tok/s` | — | **`27.7 tok/s`** | `eff_bpw = 2.783` (`44.2%` 3/4-bit hit) |

---

## 3. 4× NVIDIA DGX Spark (`TP4` Standalone, Dual-Half Slice-8 2/3/4-bit ARQ) Accuracy & Throughput

- **Architecture**: Zero weight reconversion — each TP4 rank (`r ∈ 0..3`) loads two canonical `Slice-8` shards (`s(2r)` and `s(2r+1)`) across `ne`, `x2`, `k2r1`, `r2`, and `dspark` (`64K KV`, configurable up to `512K KV`, `DCP=1`).
- **128 GB UMA Memory Budget per Node**: Hot `Pool-A = 416/896` (`80.83 GB`) + dynamic `Pool-B Ring = 24/896` (`4.67 GB`, **`49.1%` = `40,480` experts VRAM-resident**) + `456/896` cold experts streamed via 8-thread `O_DIRECT` PCIe Gen5 NVMe DMA with 64-bit hardware CRC verification + **`7.20 GB/rank` simultaneous `3/4-bit ARQ` buddy pool** (`2,182` 4-bit + `2,914` 3-bit = `5,096` slots/rank), leaving `9.63 GB` host `MemAvailable` free headroom per node after DSpark load.

### 3.1 Method A (`8× NVIDIA B300` FP32 Teacher Logits, All 11 Domains, `22,517` Positions) on `TP4`

| Span & Metric | **Expert Atlas `TP4 2/3/4-bit ARQ`** | **Expert Atlas `TP8 2/3/4-bit ARQ`** | `E8-1.15bpw` (Published) | `TP4` vs `E8` Comparison |
| :--- | :---: | :---: | :---: | :--- |
| **Assistant Span Mean KLD** | **`0.01666`** (`nKL 0.0239`) | **`0.01849`** (`nKL 0.0245`) | `0.07391` (`nKL 0.0874`) | **`4.44×` lower KLD (`-77.5%` error)** |
| **Assistant Span Top-1 Agreement** | **`95.23%`** | **`94.74%`** | `90.54%` | **`+4.69 pt`** |
| **Assistant High-Entropy (`H ≥ 1.0`) KLD** | **`0.04289`** | **`0.04384`** | `0.15613` | **`3.64×` lower KLD (matches `TP8`)** |
| **Assistant High-Entropy (`H ≥ 1.0`) Top-1** | **`85.51%`** | **`85.53%`** | `77.43%` | **`+8.08 pt` on hard branching tokens** |
| **All-Position Median (`p50`) / `p90` KLD** | **`0.01506`** / **`0.5446`** | **`0.00791`** / **`0.1877`** | `0.0331` / `0.7313` | **`2.2×` lower `p50`, `1.34×` lower `p90`** |
| **All-Position Top-1 Agreement** | **`84.79%`** *(BF16 head: `84.86%`)* | **`89.02%`** *(BF16 head: `89.04%`)* | `82.98%` | **`+1.81 pt`** |

- **Per-Domain Assistant KLD / Top-1 (`TP4`)**: `agentic` **`0.01864` / `96.25%`**, `math` **`0.00552` / `98.12%`**, `science` **`0.01891` / `95.37%`**, `code` **`0.01865` / `93.81%`**, `chat_if` **`0.01101` / `95.65%`**, `multilingual` **`0.02442` / `94.78%`**, `longctx` **`0.00050` / `99.76%`**, `safety` **`0.04133` / `88.64%`** (full 11-domain breakdown in [`method_a_b300_teacher_logits_tp4_234.json`](method_a_b300_teacher_logits_tp4_234.json)).

### 3.2 4× NVIDIA DGX Spark (`TP4` Standalone, `64K KV`, `DCP=1`) Measured Throughput

| Workload | Tokens | Measured Latency / Throughput | Notes |
| :--- | :---: | :---: | :--- |
| **Multi-turn Continuation Prefill** | `+35 tokens` / `+84 tokens` | **`2.74 s`** / **`5.75 s`** | Demand-driven cold expert fetch (**up to `8.2×` faster** than full-layer sweep) |
| **Short Cold Prefill** | `116 tokens` | **`8.30 s`** | Zero decode-ring pollution |
| **2K Cold Prefill** | `2,048 tokens` | **`16.61 s` (`123.3 tok/s`)** | `16.60–16.63 s` across all 11 domains (`L+1` double-buffered `O_DIRECT`) |
| **8.5K Long Prefill** | `8,466 tokens` | **`82.86 s` (`102.2 tok/s`)** | 8-thread `O_DIRECT` + parallel 64-bit hardware CRC |
| **Decode (`DSpark`, `SPEC_TREE=auto`)** | Code / Math / Summary | **`4.3–6.0 tok/s`** (`168.1–231.2 ms/tok`) | `2.3–5.7 tok/step` avg (up to `8.0 tok/step`), `eff_bpw ≈ 2.41` |

---

## 4. 4× NVIDIA DGX Spark (`TP4` Standalone, Dual-Half Slice-8 1/2/3/4-bit 100% VRAM-Resident ARQ) High-Speed & High-Precision Mode

- **4-Tier 100% VRAM-Resident Architecture (Zero Decode NVMe Wait + `MOE_BIG(K=1)` & Async `O_DIRECT` Overlapped Prefill)**:
  - **100% VRAM-Resident `Pool-A` (`93.54 GB/rank`, all `82,432` experts resident)**: **`4,456` top-KL & boundary-layer (`L01..L03, L90..L92`) experts loaded directly as `EXL3 2-bit` without a redundant 1-bit shadow** (`2.05×` memory efficiency) + `77,976` experts in Full Hessian-LDLQ (`v3cal`) `EXL3 1-bit` (`K=1, mcg`), guaranteeing `0.0 ms` decode NVMe wait and full CUDA Graph execution across all 14 dense and long-context indexer buckets.
  - **Dynamic `EXL3 2-bit` Hot Pool (`2.30 GB/rank` = `1,081` active / `1,087` slots; `5,537` permanent+dynamic `>=2-bit` experts in VRAM) + Simultaneous `3/4-bit ARQ` Buddy Pool (`740 MB/rank` = `218` 4-bit + `294` 3-bit slots, `64K–256K KV`, `DCP=1`)**.
  - **`M > 16` Prefill Acceleration Architecture**:
    1. **64-Row Merged `EXL3 K=1` Strip Kernels (`MOE_BIG(1)` / `MOE_BIG_EF(1)`) + `int8/fp16` Pair Plane (`plane16 = 2`)**: Replaces 16-row decode grouped launches during prefill, cuts pair-plane DRAM traffic by `4×`, and saves `+337 MB/rank` of workspace.
    2. **Zero-Extra-VRAM `TP4` `2×(M/2)` Ping-Pong Collective Overlap + Dual-Half Single-Route/Combine MoE + Non-Expert `EXL3 5-bit` Background Pre-Fold**: Fuses KDA 69-layer projections (4-way `q|k|v|g`, 3-way `fa|b0|b1`, stacked `o_proj`), MLA 24-layer projections (fused `qa|kva|ix_wk|ix_wp`, 2-way `mg` / `qb`, stacked `mo_proj`), Shared Experts 92-layer projections (4-way `sg|su`, stacked `sd`), and Dual-Half `router_wb` / `lat_down` / `lat_up` with zero extra VRAM. Combined with (i) in-place `2×(M/2)` ping-pong RoCE collective/GEMM overlap (`ReduceScatter`, `AllReduce`, `AllToAll`, `AllGather`), (ii) Dual-Half single `moe_k_route`, dual-stream expert GEMMs, and single direct-`BF16` combine (`k31_moe_experts_multi_ex`), and (iii) non-expert `EXL3 5-bit` pre-folding under `AllGather(xn)` and KDA recurrence, pure-VRAM (`PREFILL_X2=0`) prefill reaches **`567.8 tok/s` engine prefill (`3.60 s`) / `549.7 tok/s` HTTP TTFT (`3.718 s`) on `2,048` tokens and `553.7 tok/s` engine prefill (`14.78 s`) / `549.1 tok/s` HTTP TTFT on `8,192` tokens**.
    3. **Exact Early-Router `O_DIRECT` Async Prefetch + Per-Layer KL-Sensitivity (`ARQKL001`) Adaptive `CAP` Allocation**: Completes exact Top-K routing prior to `lat_down` for zero-waste LBA-sorted `O_DIRECT` streaming and allocates the global I/O budget proportionally to per-layer KL sensitivity. Ships with **`K31_S8_X1_PREFILL_X2=64` (`cov=0.89, min_imp=0.018`, `455.9–464.8 tok/s` engine / `453.0–460.9 tok/s` HTTP TTFT)** by default, and supports **`PREFILL_X2=160` (`95.5%` KL-weighted coverage, `247.7–253.9 tok/s`)**, **`PREFILL_X2=32` (`525.0–528.2 tok/s` engine / `512.3–520.8 tok/s` HTTP TTFT — surpassing `E8-1.15bpw`'s `489 tok/s` even WITH NVMe 2/3/4-bit streaming while delivering `1.70×` lower Assistant KLD)**, or **`PREFILL_X2=0` (`553.7–567.8 tok/s` pure VRAM)** at runtime with zero weight reconversion. Steady-state host `MemAvailable` remains **`~3.3–4.3 GB/node`**.

### 4.1 Method A (`8× NVIDIA B300` FP32 Teacher Logits, All 11 Domains, `22,517` Positions)

| Span & Metric | **Default `X2=160`**<br>(`248–254 tok/s`) | **Fast `X2=64`**<br>(`456–465 tok/s`) | **Ultra-Fast `X2=32`**<br>(`525–528 tok/s`) | **Pure-VRAM `X2=0`**<br>(`554–568 tok/s`) | `E8-1.15bpw`<br>(`489 tok/s` Published) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Assistant Span Mean KLD** | **`0.02450`** (`3.02×`) | **`0.03450`** (`2.14×`) | **`0.04358`** (`1.70×`) | `0.12273` | `0.07391` |
| **Assistant Span Top-1 Agreement** | **`94.54%`** (`+4.00 pt`) | **`93.58%`** (`+3.04 pt`) | **`92.54%`** (`+2.00 pt`) | `88.02%` | `90.54%` |
| **Assistant High-Entropy (`H ≥ 1.0`) KLD** | **`0.06250`** (`2.50×`) | **`0.08511`** (`1.83×`) | **`0.10965`** (`1.42×`) | `0.29755` | `0.15613` |
| **Assistant High-Entropy (`H ≥ 1.0`) Top-1** | **`83.74%`** (`+6.31 pt`) | **`81.42%`** (`+3.99 pt`) | **`78.12%`** (`+0.69 pt`) | `67.19%` | `77.43%` |
| **All-Position Median (`p50`) / `p90` KLD** | **`0.02268`** / `0.7914` | **`0.03102`** / `0.9422` | `0.03887` / `1.1342` | `0.09390` / `1.9161` | `0.0331` / `0.7313` |
| **All-Position Top-1 Agreement** | `82.67%` *(`83.67%` at `X2=288`)* | `81.32%` | `79.72%` | `73.70%` | `82.98%` |

| Domain | Assistant KLD<br>**Default `TP4 1/2/3/4b`** vs `E8` | Assistant Top-1<br>**Default `TP4 1/2/3/4b`** vs `E8` | All-Position KLD<br>**Default `TP4 1/2/3/4b`** vs `E8` | All Top-1<br>**Default `TP4 1/2/3/4b`** | Assistant KLD Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`agentic`** (Tool use) | **`0.02450`** vs `0.07987` | **`96.49%`** vs `91.02%` | `1.09396` vs `0.76903` | `70.69%` | **`3.3×`** |
| **`swe`** (SWE, prompt-only cut) | — | — | `1.08612` vs `0.57647` | `65.36%` | — |
| **`math`** (Mathematics) | **`0.00742`** vs `0.05805` | **`97.93%`** vs `93.31%` | **`0.13747`** vs `0.14856` | `92.72%` | **`7.8×`** |
| **`science`** (Science) | **`0.02487`** vs `0.07266` | **`94.82%`** vs `90.81%` | `0.52137` vs `0.18567` | `79.63%` | **`2.9×`** |
| **`code`** (Competitive coding) | **`0.03255`** vs `0.05569` | **`91.63%`** vs `91.23%` | `0.58391` vs `0.14864` | `78.41%` | **`1.7×`** |
| **`chat_if`** (Instruction chat) | **`0.01793`** vs `0.07006` | **`94.97%`** vs `89.51%` | **`0.04020`** vs `0.09384` | `93.50%` | **`3.9×`** |
| **`multilingual`** (Multilingual) | **`0.03726`** vs `0.08974` | **`93.83%`** vs `89.53%` | `0.56052` vs `0.27734` | `81.19%` | **`2.4×`** |
| **`longctx`** (Long-context) | **`0.00054`** vs `0.01158` | **`99.88%`** vs `87.20%` | **`0.02390`** vs `0.05898` | `91.06%` | **`21.3×`** |
| **`safety`** (Safety) | **`0.05693`** vs `0.10316` | **`87.79%`** vs `86.69%` | `0.29906` vs `0.24199` | `81.14%` | **`1.8×`** |
| **`pretrain`** (Web text, prompt-only) | — | — | **`0.25471`** vs `0.50388` | **`86.08%`** | **All-pos `2.0×`** |
| **`legal`** (Legal text, prompt-only) | — | — | **`0.05469`** vs `0.16922` | **`89.59%`** | **All-pos `3.1×`** |

- Complete 11-domain raw data and all operating points (`PREFILL_X2 = 0 / 32 / 64 / 160 / 288`) are available in [`method_a_b300_teacher_logits_tp4_1234.json`](method_a_b300_teacher_logits_tp4_1234.json).

### 4.2 4× NVIDIA DGX Spark (`TP4` 100% VRAM-Resident `1/2/3/4-bit`, `64K KV`, `DCP=1`) Measured Throughput

| Workload | Tokens | **Default `PREFILL_X2=160`**<br>(High-Precision `Asst KL 0.0245`) | **Fast `PREFILL_X2=64`**<br>(`Asst KL 0.0343`) | **Ultra-Fast `X2=32` / Pure-VRAM `X2=0`** | Speedup & `E8-1.15bpw` (`489 tok/s`) Comparison |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decode (`SpecTree Auto` / `DSpark`)** | Chat / Math / LongCtx / Code | **`23.7–60.9 tok/s`** | **`25.5–60.7 tok/s`** | **`24.6–60.9 tok/s`** | **`5.5–10.1×` faster** than prior `4.3–6.0 tok/s` (CUDA Graph ON) |
| **Multi-turn Continuation Prefill** | `+35 new tokens` (KV hit) | **`0.80 s`** | **`0.78 s`** | — | **`3.4×` faster** than prior `2.74 s` |
| **2K Cold Prefill** | `2,048 tokens` | **`8.05 s` (`253.9 tok/s`)**<br>*(TTFT `8.281 s` / `246.7`)* | **`4.40 s` (`464.8 tok/s`)**<br>*(Default TTFT `4.348–4.514 s` / `453.0–460.9`)* | `X2=32`: **`3.87 s` (`528.2 tok/s` / TTFT `512.3`)**<br>**`X2=0`: `3.60 s` (`567.8 tok/s` / TTFT `549.7`)** | **Surpasses `E8-1.15bpw` (`489 tok/s`) even at `X2=32` (`1.70×` lower Asst KLD)** |
| **8K Long Cold Prefill** | `8,192 tokens` | **`33.05 s` (`247.7 tok/s`)**<br>*(TTFT `33.174 s` / `246.7`)* | **`17.95 s` (`455.9 tok/s`)**<br>*(Default TTFT `17.711–18.074 s` / `452.8–457.9`)* | `X2=32`: **`15.59 s` (`525.0 tok/s` / TTFT `520.8`)**<br>**`X2=0`: `14.78 s` (`553.7 tok/s` / TTFT `549.1`)** | **`520.8–525.0 tok/s` at `X2=32` & `549.1–553.7 tok/s` at `X2=0` on 8K Sparse MLA** |

### 4.3 Confidence-Gated Bypass & Adaptive Self-SpecTree Two-Pass Decode + Zero-Extra-VRAM Cold-Tail 1-bit Lending Arena (CUDA-Graph `3/4-bit` Tree-Verified High-Precision Mode)

- **Architecture**:
  - **Frequency-Sorted Ultra-Cold `168`-Slot In-Place Lending Arena (`0.0 MB` Extra VRAM)**: Orders `1-bit` experts in `Pool-A` by true routing frequency (`rcal` recovered from Soft-Pin statistics), keeping the **top `~728 / 896` (`81.3%`) experts per MoE layer — covering `93.6%` of all routed hits — permanently intact in VRAM** while lending only the rarest-routed `168` `1-bit` slots per layer. Combined with the `5,384` resident/dynamic `2-bit` slots, this creates **`Zone-1 = +3,312` `EXL3 2-bit` slots (up to `36`/layer; `8,696` total `>= 2-bit` experts = `94.5`/layer)** and **`Zone-2 = +4,508` direct `4-bit R2` buddy pairs (up to `49`/layer; filling all `4,726` `4-bit` slots with base ARQ and zero `3b -> 4b` double-NVMe-read churn)** with **`0.0 MB` extra GPU allocations**.
  - **GPU Direct Top-3 Margin Kernel × Uncertainty-Weighted `4-bit` Promotion × Confidence-Gated Zero-Cost Pass-2 Bypass × Adaptive Self-SpecTree (Default `K=16, BR=16, MT=0.75, SKIP_M=2.40, SKIP_A=4.00`)**:
    1. **GPU Direct Top-3 Extraction (`sv_k_fill_shard_top3`)**: Extracts per-shard Top-3 BF16 candidates directly on GPU into the `AllGather` device buffer (`0` `1 MB` D2H logits transfers, `0` pre-collective stream syncs, `0` host scalar scans) to compute global Top-2/Top-3 candidates and logit margins (`margin = logit_top1 - logit_top2`).
    2. **Zero-Thrash Uncertainty-Weighted `4-bit` Promotion**: Boosts promotion priority for experts routed on near-tie decision/carry tokens (`margin < 0.85`) while keeping `1-hit < 16` eviction hysteresis intact so critical specialist experts win `4-bit` slots without thrashing resident pools.
    3. **Rank-Unanimous Confidence-Gated Pass-2 Bypass (with High-Confidence Prefix Split & Final-Answer Stop-Chunk Protection)**: Once the arena is warmed, non-terminal chunks (`>= 9` tokens, no `stop` token so final answer digits are always `4-bit` Pass-2 verified) where every token satisfies `margin >= 2.40` (clamped mean `>= 4.00`) and all TP ranks unanimously confirm pre-promotion residency (`w_34b >= 22%`, `w_ge2b >= 35%`, `0` severe row misses) **skip rollback, skip NVMe wait, and skip Pass-2 verification in `0.00 ms`**, committing Pass-1's already-advanced KV/KDA/DSpark state directly (**`13` bypassed chunks = `+138` zero-cost tokens** in a single benchmark sweep).
    4. **Adaptive Self-SpecTree CUDA-Graph Verification**: On uncertain chunks (`margin < 0.75`), Pass 1 shortens tail drafting and grafts `DSpark`-extended 2nd-place branches (plus 3rd-place siblings when `margin_13 < 0.55`) into a `T <= 16` verification tree, verified in a **single `eng_forward_tree` CUDA Graph launch (`86.5–100.0%` acceptance, `30` 2nd-place branch rescues saving `+63` verified tokens)**.
    5. **4-Stage Full-Timeline Async NVMe `O_DIRECT` Prefetch Overlap (`OVERLAP=1` Default, `0 B` Extra Memory)**: Driven by a unified exact per-layer Step-A + Step-B arena slot simulator (`tp2_pfc_run_sim`), overlaps background NVMe `O_DIRECT` reads + CRC64 checks across four previously idle windows into the existing pinned `pfc` cache: (i) **between Pass-1 sub-steps**, (ii) **layer-live zero-copy `E->xl_log` polling during Pass-1 GPU execution** (dispatching every 24 retired layers and handing back to `k31_sync` spin at `L >= 68` for `0.0 µs` wakeup jitter), (iii) **post-prefill tail expert staging during DSpark prompt digest**, and (iv) **next-chunk threshold-crossing speculative prefetch during Pass-2 GPU verification (`~230 ms`)**. Achieves **`65.4%` Cold (up to `85–86%`) / `81.2%` Warm `pfc` cache hit rates**, cutting promotion barrier wall time (`prom_s`) by **`-62.1%` Cold (`23.87 s -> 9.04 s`) / `-75.3%` Warm (`15.30 s -> 3.78 s`, down to `5.6%` of decode time)**.
  - **`0 ms` Live Switching**: Toggleable live without restart via the Control Panel's **Precision Mode (`1-Pass` / `High-Precision 2-Pass 3/4-bit`)** (`POST /v1/schedule {"two_pass": true/false}`) or per OpenAI API request via **`"k31_high_precision": true/false`**, with automatic `1-bit` restoration (`0b_borrowed = 0`) upon returning to 1-Pass.
- **5-Task Exact-Match Reasoning, Combinatorics & Bitwise Code-Tracing Benchmark**:
  - Tasks: Diophantine squares (`n^2 + 19n + 48 = k^2`), large modular exponentiation (`(7^2026 + 11^2026) mod 100`), 5-iteration 16-bit C shift/XOR loop trace, constrained derangements (`p(i) != i, p(1) != 2`), and non-homogeneous linear recurrence (`a_9`) at `temperature = 0` with thinking enabled.

| Decode Mode | Live Resident `4-bit` Experts | `Top-16` `4-bit` Hit Share<br>*(Unweighted 16-Pick `eff_bpw`)* | **5-Task Exact-Match Score** | C Bitwise Trace / Derangements<br>(`expect: 7393 / 212`) | Measured Decode Throughput, Acceptance & Short TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Normal 1-Pass** (Default Fast Mode) | `218 / 82,432` (`0.26%`) | `6.4%` *(`1.444 bpw`)* | **`3 / 5` (`60%`)** | `18974` (FAIL) / `196` (FAIL) | **`22.6–32.6 tok/s`** *(avg `26.5 tok/s` / TTFT `1.2 s`)* |
| **High-Precision 2-Pass 4-Stage Async NVMe Overlap + Confidence-Skip + SpecTree (Default `OVERLAP=1, K=16, MT=0.75, SKIP_M=2.40` Cold)** | **`4,726 / 82,432` (`5.73%`)** | **`38.2%` *(~`75%` weight mass / `2.283 bpw`)*** | **`5 / 5` (`100%`)** | **`7393` (PASS)** / **`212` (PASS)** | **`11.5–19.4 tok/s`** *(aggregate **`14.56 tok/s`** [`+13.0%`] / **`65.4%`** `pfc` hit [up to `85–86%`], `prom` **`-62.1%`** [`23.87s -> 9.04s`] / mean TTFT **`3.29 s`**)* |
| **High-Precision 2-Pass 4-Stage Async NVMe Overlap + Confidence-Skip + SpecTree (Default `OVERLAP=1, K=16, MT=0.75, SKIP_M=2.40` Warm)** | **`4,726 / 82,432` (`5.73%`)** | **`38.2%` *(~`75%` weight mass / `2.283 bpw`)*** | **`4 / 4` (`100%`)** | **`212` (PASS)** *(100% warm match)* | **`13.5–19.0 tok/s`** *(aggregate **`15.28 tok/s`** [`+12.8%`], task mean **`15.79 tok/s`** / **`81.2%`** `pfc` hit, `prom` **`-75.3%`** [`15.30s -> 3.78s`])* |
| *(Ref)* High-Precision 2-Pass Synchronous Promotion (`OVERLAP=0` Cold / Warm) | `4,726 / 82,432` (`5.73%`) | `38.2%` *(`2.283 bpw`)* | **`5 / 5` (`100%`)** | **`7393` (PASS)** / **`212` (PASS)** | `10.8–17.7 tok/s` *(Cold agg `12.9–13.5 tok/s`, Warm agg `13.6–13.9 tok/s`)* |
| *(Ref)* High-Precision 2-Pass Adaptive Self-SpecTree Only (`SKIP_M=0` Cold / Warm) | `4,719 / 82,432` (`5.7%`) | `38.4%` *(`2.282 bpw`)* | **`5 / 5` (`100%`)** | **`7393` (PASS)** / **`212` (PASS)** | `10.6–17.0 tok/s` *(Cold agg `13.3 tok/s`, Warm agg `13.1 tok/s` [mean `13.7`])* |
| *(Ref)* High-Precision 2-Pass Linear Draft (`MT=0, SKIP_M=0` Cold / Warm) | `4,719 / 82,432` (`5.7%`) | `38.4%` *(`2.282 bpw`)* | **`5 / 5` (`100%`)** | **`7393` (PASS)** / **`212` (PASS)** | `10.2–17.5 tok/s` *(Cold agg `12.6 tok/s`, Warm `13.6 tok/s` / `78.5–96.5%` acc)* |
| *(Ref)* High-Precision 2-Pass Deep-Borrow (`544`/L, Eager Sync) | `12,278 / 82,432` (`14.9%`) | `69.2%` *(`3.210 bpw`)* | **`5 / 5` (`100%`)** | **`7393` (PASS)** / **`212` (PASS)** | `3.4–6.7 tok/s` *(avg `5.5 tok/s` / TTFT `8.9 s`)* |

### 4.4 Method A (`8× NVIDIA B300` FP32 Teacher Logits, True `16`-Token Decode-Chunked Evaluation): 2-Pass Decode vs 1-Pass Decode vs `E8-1.15bpw` (`1.15-bit` Baseline)

- **Scoring Protocol**: Evaluates the exact same official [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) cuts (`cuts-2048/`, first cut per domain across all 11 domains = **`22,517` positions**, including **`9,121` Assistant positions** and **`2,761` high-entropy `H ≥ 1.0` decision positions**). Non-assistant prompt spans run through the default fast `PREFILL_X2=64` prefill path, while **all Assistant spans (`role="assistant"`) execute through real `M <= 16` CUDA-Graph Decode chunks** starting from a cold-restored arena at the beginning of every cut (`k31_cold=True`), scored in exact IEEE-754 `float64` full-vocabulary (`163,840`) `log_softmax`. Complete raw data is available in [`method_a_b300_teacher_logits_tp4_2pass_decode.json`](method_a_b300_teacher_logits_tp4_2pass_decode.json).

| Span & Metric | **TP4 High-Precision 2-Pass**<br>(Default `SKIP_M=2.40` Skip) | **TP4 High-Precision 2-Pass**<br>(`SKIP_M=0` 100% Verified) | **TP4 Normal 1-Pass Decode**<br>(`M<=16` CUDA Graph) | **`E8-1.15bpw`**<br>(`1.15-bit` Published) | *(Ref)* **TP8 / TP4**<br>**`2/3/4-bit ARQ`** | **Default 2-Pass vs 1-Pass & `E8-1.15bpw`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Assistant Span Mean KLD** | **`0.02609`**<br>*(BF16 head: `0.02604`)* | **`0.02629`**<br>*(BF16 head: `0.02624`)* | `0.09313` | `0.07391` | `0.01849` / `0.01666` | **`3.57×` lower than 1-Pass (`-72.0%`)**<br>**`2.83×` lower than `E8` (`-64.7%`), zero skip loss** |
| **Assistant Normalized `nKL`** | **`0.03742`** | **`0.03770`** | `0.13354` | `0.08740` | `0.0245` / `0.0239` | **`3.57×` lower than 1-Pass, `2.34×` lower than `E8`** |
| **Assistant Top-1 Agreement** | **`94.83%`**<br>*(BF16 head: `94.90%`)* | **`94.86%`**<br>*(BF16 head: `94.81%`)* | `89.62%` | `90.54%` | `94.74%` / `95.23%` | **`+5.21 pt` vs 1-Pass, `+4.29 pt` vs `E8`**<br>**(Surpasses 8-node `TP8 2/3/4-bit`'s `94.74%`)** |
| **Assistant KLD `p50` / `p90`** | **`0.00237`** / **`0.06116`** | **`0.00233`** / **`0.06105`** | `0.00708` / `0.23213` | — | — | **`2.99×` lower `p50`, `3.80×` lower `p90` vs 1-Pass** |
| **Hard Tokens (`Assistant H ≥ 1.0`) KLD** | **`0.06642`** | **`0.06682`** | `0.22540` | `0.15613` | `0.04384` / `0.04289` | **`3.39×` lower than 1-Pass, `2.35×` lower than `E8`** |
| **Hard Tokens (`Assistant H ≥ 1.0`) Top-1** | **`84.57%`** | **`84.86%`** | `71.02%` | `77.43%` | `85.53%` / `85.51%` | **`+13.55 pt` vs 1-Pass, `+7.14 pt` vs `E8`** |
| **All-Position Median (`p50`) KLD** | **`0.02766`** | `0.02802` | `0.04974` | `0.03310` | `0.00791` / `0.01506` | **`1.20×` better than `E8-1.15bpw`** *(Fast `X2=64` prompt)* |
| **Live Decode / 2K Prefill Speed** | **`14.6–15.8 tok/s`** *(peak `19.4`)*<br>Prefill `465–568 tok/s` | `13.1–13.7 tok/s`<br>Prefill `465–568 tok/s` | **`23.7–60.9 tok/s`**<br>Prefill `465–568 tok/s` | Prefill `489 tok/s` | TP8: `32.3` / `934 tok/s`<br>TP4 NVMe: `4.3–6.0` / `123` | **`2.5–3.3×` faster than TP4 NVMe (`4.3–6.0 tok/s`), `0 ms` live toggle with 1-Pass** |

- **Lossless Confidence-Gated Zero-Cost Pass-2 Bypass (`SKIP_M=2.40, SKIP_A=4.00`)**: Across the 11-domain sweep, **`60` chunks (`+960` tokens = `10.5%` of all `9,121` Assistant tokens, including `21/101` chunks = `+336 tok` on `math` and `39/54` chunks = `72.2%` / `+624 tok` on `longctx`) bypassed Pass 2 in `0.00 ms`**, cutting evaluation wall time by `-10.5%` overall (`-39.8%` on `longctx`, `-14.9%` on `math`) with **`ΔKLD = -0.00020` nats (`0.02609` vs `0.02629`, zero KLD degradation)** relative to 100% Pass-2 verification.

#### Per-Domain Breakdown: `TP4 2-Pass Decode` vs `TP4 1-Pass Decode` vs `E8-1.15bpw`

| Domain (`Assistant` Pos) | **TP4 2-Pass Decode Default**<br>Assistant KLD / Top-1 | *(100% Verified `SKIP_M=0`)*<br>Assistant KLD / Top-1 | **TP4 Normal 1-Pass Decode**<br>Assistant KLD / Top-1 | **`E8-1.15bpw` (`1.15-bit`)**<br>Assistant KLD / Top-1 | **Default 2-Pass KLD Gain**<br>vs `1-Pass` / vs `E8-1.15bpw` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`agentic`** (`427`) | **`0.02508` / `94.38%`** | **`0.02218` / `94.61%`** | `0.06469` / `90.40%` | `0.07987` / `91.02%` | **`2.58×`** / **`3.18×`** *(`3.60×` full)* |
| **`math`** (`1,598`) | **`0.01034` / `97.87%`** | **`0.00999` / `97.62%`** | `0.02372` / `96.25%` | `0.05805` / `93.31%` | **`2.29×`** / **`5.61×` (`+4.56 pt`)** |
| **`science`** (`1,101`) | **`0.02389` / `96.09%`** | **`0.02255` / `96.09%`** | `0.08807` / `90.01%` | `0.07266` / `90.81%` | **`3.69×` (`+6.08 pt`)** / **`3.04×` (`+5.28 pt`)** |
| **`code`** (`1,099`) | **`0.02582` / `92.90%`** | `0.02653` / `92.90%` | `0.07872` / `86.99%` | `0.05569` / `91.23%` | **`3.05×` (`+5.91 pt`)** / **`2.16×` (`+1.67 pt`)** |
| **`chat_if`** (`1,907`) | **`0.02629` / `94.76%`** | **`0.02590` / `94.86%`** | `0.06882` / `90.19%` | `0.07006` / `89.51%` | **`2.62×` (`+4.57 pt`)** / **`2.66×` (`+5.25 pt`)** |
| **`multilingual`** (`957`) | **`0.03023` / `94.36%`** | `0.03417` / **`94.88%`** | `0.16417` / `86.52%` | `0.08974` / `89.53%` | **`5.43×` (`+7.84 pt`)** / **`2.97×` (`+4.83 pt`)** |
| **`longctx`** (`844`) | **`0.00068` / `100.00%`** | **`0.00058`** / `99.88%` | `0.00190` / `100.00%` | `0.01158` / `87.20%` | **`2.79×`** / **`17.04×` (`+12.80 pt`)** |
| **`safety`** (`1,188`) | **`0.06436` / `88.30%`** | `0.06550` / `88.30%` | `0.26136` / `76.68%` | `0.10316` / `86.69%` | **`4.06×` (`+11.62 pt`)** / **`1.60×` (`+1.61 pt`)** |
| **`pretrain`** *(Prompt-only)* | All-pos **`0.45747` / `78.99%`** | All-pos `0.46129` / `78.99%` | All-pos `0.46369` / `78.46%` | All-pos `0.50388` / `75.98%` | All-pos **`1.10×` (`+3.01 pt` vs `E8`)** |
| **`legal`** *(Prompt-only)* | All-pos **`0.10138` / `87.10%`** | All-pos `0.10181` / `87.01%` | All-pos `0.10239` / `87.01%` | All-pos `0.16922` / `85.67%` | All-pos **`1.67×` (`+1.43 pt` vs `E8`)** |
| **`swe`** *(Prompt-only cut)* | All-pos `1.23066` / `63.41%` | All-pos `1.25082` / `63.07%` | All-pos `1.19818` / `63.51%` | All-pos `0.57647` *(Asst pub `0.11157`)* | *(Fast `X2=64` on long tool-log prompt)* |

---

## 5. Zero-Extra-VRAM Speedups & Method A Accuracy on 8-Node `TP8` Standalone and 12-Node `TP8 + Pendant 4` (`EXL3 3-bit + MXFP4 4-bit`)

We ported all applicable **`0.0 MB` extra-VRAM** kernel, projection-fusion, and collective optimizations from our `TP4` work — together with a new zero-`FP32`-bounce direct `BF16` chunked PEX combine path — to **8-node `TP8` standalone (`EXL3 2/3/4-bit ARQ`, `128K KV`, `DCP=8`)** and **12-node `TP8 + Pen4` (8 switched TP nodes + 4 direct-attached `100GbE` Pendant nodes, 100% VRAM-resident `EXL3 3-bit [79.1%] + MXFP4 4-bit [20.9%]`, `place-p4-25`, `1.31M KV`, `DCP=4`)**, controlled at runtime via `K31_TP8_FAST` (default `1` = enabled; `0` = prior baseline). Complete machine-readable results are in [`method_a_b300_teacher_logits_tp8_pen4_fast.json`](method_a_b300_teacher_logits_tp8_pen4_fast.json).

### 5.1 Five Zero-Extra-VRAM Optimizations (`K31_TP8_FAST=1`)

1. **KDA 69-Layer 4-Way Wide `EXL3` Fold (`[Q | K | V | G]` -> Single `[M, 7168] × [7168, 6144]` GEMM) + 2-Way `[fa (128) | b (12)]` BF16 GEMM Fusion**: Uses `0 B` extra in `prep_pool[0]` and collapses 6 per-chunk `E->xn` GEMMs into **2 GEMMs**.
2. **MLA 24-Layer 4-Way `[qa (1536) | kva (576) | ix_wk (128) | ix_wp (32)]` Single BF16 GEMM Fusion**: Reads `E->xn` once per chunk and eliminates redundant downstream DSA key/gate projections across `DCP = 1, 4, 8`.
3. **Layer-0 Giant Dense MLP 2-Way Wide `EXL3` Fold (`[mlp_gate | mlp_up]` -> `[M, 8448]`) + Default `wave_prepare` Group Fusion (`G_FRONT` 2-Way `[sh_gate | sh_up]` & `G_LU` 8-Way `[lu_all[0..7]]` Across All 92 MoE Layers)**: Replaces 8 per-chunk `moe_up` GEMMs + `hk_gather_cols` (`3,312` kernel launches per wave) with **1 direct wide GEMM** into `E->up`.
4. **`TP8 + Pen4` Zero-`FP32`-Bounce Direct `BF16` Combine into `AS_M(c)` RoCE Slots (`SPLITC` + `pex_k_scatter_add_y16_chunk`)**: Eliminates the `113.8 MB` `FP32 y32` + `P->ycomp` zero/add/scatter bounce on PEX layers. Non-home TP ranks stream chunked RoCE `ReduceScatter` immediately via `k31_moe_experts_dev16_split`, while home TP ranks combine directly in `BF16` into `AS_M(0..3)` and binary-search sorted `P->rows` in shared memory (`pex_k_scatter_add_y16_chunk` using `ld.relaxed.sys.global.v4.u32`) to scatter-add compact RDMA `BF16` responses and post each chunk immediately.
5. **Zero-`AllGather` Greedy Decode Cancel Propagation + `world == 8` `zstream` Overlap**: Piggybacks Rank 0's `cancel` bit onto existing TCP `SV_W_DECODE` / `SV_W_DECODE_MB` packets, eliminating the per-step `8 B` `H2D + 8-node AllGather + D2H + stream sync` on greedy (`temperature = 0`, non-grammar) single-lane and batched decode steps (`0 ULP` bit-identical tokens).

### 5.2 Measured Throughput Before (`K31_TP8_FAST=0`) vs After (`K31_TP8_FAST=1`)

| Configuration (Nodes, Weights, KV) | Workload | Baseline (`FAST=0`) | **Optimized (`FAST=1`)** | Speedup & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`TP8` Standalone (8 Nodes)**<br>`EXL3 2/3/4-bit ARQ`<br>`128K KV, DCP=8`<br>*(`MemAvailable 4.85–5.24 GB`)* | **2K Cold Prefill** (`2,048` tok) | Engine `2.26 s` (`906.2 tok/s`)<br>HTTP `877.0 tok/s` | Engine **`2.26 s` (`906.2 tok/s`)**<br>HTTP `873.4 tok/s` | Single short wave |
| 〃 | **8K Cold Prefill** (`8,192` tok) | Engine `9.98 s` (`820.8 tok/s`)<br>HTTP `814.6 tok/s` | Engine **`8.77 s` (`934.1 tok/s`)**<br>HTTP **`925.1 tok/s` (peak `926.1`)** | **`+13.8%` (`-1.21 s` faster)** |
| 〃 | **16K Cold Prefill** (`16,384` tok) | Engine `20.77 s` (`788.8 tok/s`)<br>HTTP `782.8 tok/s` | Engine **`18.19 s` (`900.7 tok/s`)**<br>HTTP **`896.5 tok/s` (peak `897.1`)** | **`+14.2%` (`-2.58 s` faster)** |
| 〃 | **Greedy Decode (`SpecTree Auto`)**<br>*(3 tasks × `256` tok pure SSE)* | Mean `29.27 tok/s`<br>*(peak `29.64 tok/s`)* | **Mean `32.28 tok/s`**<br>***(peak `33.71 tok/s`)*** | **`+10.3%` (`+3.01 tok/s` gain)**<br>**`0.0 MB` extra VRAM** |
| **`TP8 + Pen4` (12 Nodes)**<br>`EXL3 3-bit + MXFP4 4-bit (20.9%)`<br>`place-p4-25, 1.31M KV, DCP=4`<br>*(`MemAvailable 3.34–4.84 GB`)* | **16K Cold Prefill** (`16,384` tok) | Engine `17.93 s` (`913.8 tok/s`)<br>HTTP `910.1 tok/s` | Engine **`17.92 s` (`914.3 tok/s`)**<br>HTTP **`910.7 tok/s` (peak)** | Pendant 8-slice MoE bound |
| 〃 | **32K Cold Prefill** (`32,768` tok) | Engine mean `35.59 s` (`920.7 tok/s`)<br>*(peak `35.48 s` / `923.6 tok/s`)* | Engine **mean `35.30 s` (`928.3 tok/s`)**<br>***(peak `35.26 s` / `929.3 tok/s`)*** | **`+0.8%` (`-0.29 s` faster)**<br>*(1-port Pendant ceiling `~930 tok/s`)* |
| 〃 | **Greedy Decode (`SpecTree Auto`)**<br>*(3 tasks × `256` tok pure SSE)* | Mean `32.74 tok/s`<br>*(peak `33.92 tok/s`)* | **Mean `35.08 tok/s`**<br>***(peak `36.71 tok/s`)*** | **`+7.1%` (`+2.34 tok/s` gain)**<br>**`0.0 MB` extra VRAM** |

> **Architectural Finding**: Wide non-expert fusion accelerates 8-node `TP8` 8K/16K prefill by **`+13.8–14.2%` (`789–821 -> 901–934 tok/s`)**, bringing 8-node `TP8` prefill right up to 12-node `TP8 + Pen4`'s `~929 tok/s` ceiling. On `TP8 + Pen4`, finishing TP8 rank compute earlier exposes the **Pendant-side 8-slice MoE execution + single `100GbE` direct-link round-trip (`~930 tok/s`)** as the sole remaining prefill bottleneck, while Decode rises to **`35.08 tok/s` mean (`36.71 tok/s` peak)** with **`1.31M` KV capacity**.

### 5.3 Method A (`8× NVIDIA B300` FP32 Teacher Logits, Exact Same 11-Domain `22,517`-Position Set) Across All Topologies

Evaluated in IEEE-754 `float64` full-vocabulary (`163,840`) `log_softmax` on the exact same 11-cut set (`1` cut/domain × `11` domains = **`22,517` positions**, **`9,121` Assistant positions**, **`2,761` hard `H ≥ 1.0` positions**) as §4.1 and §4.4:

| Span & Metric | **`TP8 + Pen4` (12 Nodes)**<br>**`EXL3-3 + MXFP4 (21%)`**<br>*(`FAST=1`, 1.31M KV)* | **`TP8` Standalone (8 Nodes)**<br>**`EXL3 2/3/4-bit ARQ`**<br>*(`FAST=1`, 128K KV)* | **`TP4` Standalone (4 Nodes)**<br>**High-Precision 2-Pass**<br>*(`1/2/3/4-bit` Resident)* | **`E8-1.15bpw`**<br>(`1.15-bit` Published) | **`TP8 + Pen4` vs `E8-1.15bpw`**<br>*(and `TP8` vs `E8`)* |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Assistant Span Mean KLD** | **`0.00712`** (`nKL 0.0102`) | **`0.01500`** (`nKL 0.0215`) | **`0.02609`** (`nKL 0.0374`) | `0.07391` (`nKL 0.0874`) | **`TP8+Pen4`: `10.39×` lower (`-90.4%`)**<br>**`TP8`: `4.93×` lower (`-79.7%`)** |
| **Assistant Span Top-1** | **`97.54%`** | **`95.77%`** | **`94.83%`** | `90.54%` | **`TP8+Pen4`: `+7.00 pt` (`3.8×` fewer errors)**<br>**`TP8`: `+5.23 pt`** |
| **Hard (`Assistant H ≥ 1.0`) KLD** | **`0.01772`** | **`0.03814`** | **`0.06642`** | `0.15613` | **`TP8+Pen4`: `8.81×` lower KLD**<br>**`TP8`: `4.09×` lower KLD** |
| **Hard (`Assistant H ≥ 1.0`) Top-1** | **`92.83%`** | **`87.11%`** | **`84.57%`** | `77.43%` | **`TP8+Pen4`: `+15.40 pt`**<br>**`TP8`: `+9.68 pt`** |
| **All-Position `p50` / `p90` KLD** | **`0.00440`** / **`0.2484`** | **`0.01333`** / **`0.5143`** | **`0.02766`** / `0.9038` | `0.03310` / `0.7313` | **`TP8+Pen4`: `7.52×` lower `p50`, `2.94×` lower `p90`** |
| **All-Position Top-1** | **`89.04%`** *(BF16hd `89.10%`)* | **`85.04%`** *(BF16hd `85.08%`)* | `81.91%` *(Prompt `X2=64`)* | `82.98%` | **`TP8+Pen4`: `+6.06 pt`, `TP8`: `+2.06 pt`** |
| **Equal-11 Domain Mean KLD** | **`0.24814`** *(BF16hd `0.24811`)* | `0.34357` *(33-cut **`0.19844`**)* | `0.51267` *(Prompt `X2=64`)* | `0.28851` *(full set)* | **`TP8+Pen4`: `1.16×` better even on 11-cut subset** |
| **Decode / Long Prefill Speed** | **Mean `35.08` (peak `36.71`)**<br>**Prefill `928.3–929.3 tok/s`** | **Mean `32.28` (peak `33.71`)**<br>**Prefill `900.7–934.1 tok/s`** | **`14.6–15.8` (peak `19.4` / 1-Pass `24–61`)**<br>**Prefill `465–568 tok/s`** | Prefill `489 tok/s` | **`~1.9×` faster Prefill & up to `10.4×` lower Asst KLD** |

#### Per-Domain Breakdown (`K31_TP8_FAST=1`): `TP8 + Pen4 (3/4-bit)` vs `TP8 (2/3/4-bit ARQ)` vs `E8-1.15bpw`

| Domain (`Assistant` Pos) | **`TP8 + Pen4 (3/4-bit)`**<br>Asst KLD / Top-1 *(All KLD)* | **`TP8 (2/3/4-bit ARQ)`**<br>Asst KLD / Top-1 *(All KLD)* | **`E8-1.15bpw` (`1.15-bit`)**<br>Asst KLD / Top-1 *(All KLD)* | **`TP8+Pen4` Asst KLD Gain**<br>*(vs `E8-1.15bpw`)* |
| :--- | :---: | :---: | :---: | :---: |
| **`agentic`** (`427`) | **`0.01023` / `96.49%`** *(`0.68894`)* | **`0.01327` / `95.55%`** *(`0.91475`)* | `0.07987` / `91.02%` *(`0.76903`)* | **`7.81×` (`+5.47 pt`)** |
| **`math`** (`1,598`) | **`0.00418` / `98.75%`** *(`0.09525`)* | **`0.00462` / `98.69%`** *(`0.11132`)* | `0.05805` / `93.31%` *(`0.14856`)* | **`13.89×` (`+5.44 pt`)** |
| **`science`** (`1,101`) | **`0.00841` / `97.73%`** *(`0.34252`)* | **`0.01745` / `96.37%`** *(`0.41337`)* | `0.07266` / `90.81%` *(`0.18567`)* | **`8.64×` (`+6.92 pt`)** |
| **`code`** (`1,099`) | **`0.00796` / `97.27%`** *(`0.33203`)* | **`0.01616` / `93.99%`** *(`0.47093`)* | `0.05569` / `91.23%` *(`0.14864`)* | **`7.00×` (`+6.04 pt`)** |
| **`chat_if`** (`1,907`) | **`0.00348` / `97.90%`** *(`0.01151`)* | **`0.00959` / `96.64%`** *(`0.02765`)* | `0.07006` / `89.51%` *(`0.09384`)* | **`20.13×` (`+8.39 pt`)** |
| **`multilingual`** (`957`) | **`0.01517` / `97.49%`** *(`0.34547`)* | **`0.02468` / `95.09%`** *(`0.45726`)* | `0.08974` / `89.53%` *(`0.27734`)* | **`5.92×` (`+7.96 pt`)** |
| **`longctx`** (`844`) | **`0.00044` / `100.00%`** *(`0.01312`)* | **`0.00070` / `99.88%`** *(`0.02003`)* | `0.01158` / `87.20%` *(`0.05898`)* | **`26.32×` (`+12.80 pt`, 844/844 exact)** |
| **`safety`** (`1,188`) | **`0.01206` / `94.11%`** *(`0.19279`)* | **`0.03729` / `89.23%`** *(`0.24055`)* | `0.10316` / `86.69%` *(`0.24199`)* | **`8.55×` (`+7.42 pt`)** |
| **`pretrain`** *(Prompt-only)* | — *(All-pos **`0.04040` / `95.55%`**)* | — *(All-pos **`0.18018` / `88.81%`**)* | — *(All-pos `0.50388` / `75.98%`)* | **All-pos `12.47×` (`+19.57 pt`)** |
| **`legal`** *(Prompt-only)* | — *(All-pos **`0.01054` / `95.11%`**)* | — *(All-pos **`0.04109` / `91.21%`**)* | — *(All-pos `0.16922` / `85.67%`)* | **All-pos `16.05×` (`+9.44 pt`)** |
| **`swe`** *(Prompt-only cut)* | — *(All-pos `0.65697` / `75.48%`)* | — *(All-pos `0.90211` / `69.91%`)* | — *(All-pos `0.57647` / Asst pub `0.11157`)* | *(33-cut `swe` Asst KLD on TP8 is `0.01350`, `8.3×`)* |

---

## 6. Native C++/CUDA Multimodal Vision (`MoonViT` + `PatchMergerV2` BF16) — Golden Fidelity, E2E Speed, & Zero-Regression A/B

Measured accuracy, latency, memory footprint, and text-only A/B regression check for our zero-PyTorch native C++/CUDA 27-layer `MoonViT` (Blackwell `sm_121a` Tensor Core non-causal FlashAttention-2, 2D RoPE, bilinear `pos_emb`, `4,096`-row tiling) + `PatchMergerV2` (`853.3 MiB` unquantized BF16 weights executed on a single designated `TP Rank 1` + RoCE BF16 broadcast, paired with negative SHA-256 synthetic token IDs for zero-change `pool` KV prefix caching).

### 6.1 PyTorch Reference Golden Verification

| Test Case | Patch Grid (`P` -> `N_vis`) | Cosine Similarity | MAE (`BF16`) | Result |
| :--- | :--- | :---: | :---: | :---: |
| **`case1_64x64`** (Baseline square) | `64×64` (`4,096` -> `1,024`) | **`0.999154`** | **`0.000931`** | PASS |
| **`case2_38x54`** (Non-square bilinear `pos_emb` + asymmetric 2D RoPE + tail mask) | `38×54` (`2,052` -> `513`) | **`0.999243`** | **`0.000857`** | PASS |
| **`case3_multibatch`** (3-image batch `cu_seqlens` isolation) | `18×26, 44×20, 30×34` (`2,364` -> `591`) | **`0.998930`** | **`0.000954`** | PASS |
| **`case4_highres`** (High-resolution `4,096`-row tile crossing) | `96×104` (`9,984` -> `2,496`) | **`0.999403`** | **`0.000842`** | PASS |

- *Note*: Comparing PyTorch's own `SDPBackend.MATH` against `SDPBackend.FLASH_ATTENTION` across the same 27 BF16 layers yields `cos_sim = 0.999195, mae = 0.000932`, confirming parity down to the physical 1-ULP BF16 precision floor. Image preprocessing matches the official processor bit-for-bit (`PREPROC_DIFF_MAX = 0.0`).

### 6.2 12-Node `TP8 + Pen4` (`1.31M KV, DCP=4`) Multimodal E2E Throughput & Memory Headroom

- **Per-Role Free Memory (`MemAvailable`)**: `TP Rank 0 (head)` **`3.42 GB` (`+0 MB` vision overhead)**, `TP Rank 1 (MoonViT)` **`2.79 GB` (`+0.94 GB`, loaded in `0.50 s`)**, `TP Rank 2..7` **`3.65–3.80 GB` (`+0 MB` permanent overhead)**, `Pendant 0..3` **`4.23–4.72 GB` (`+0 MB` overhead)**.

| Multimodal E2E Workload | `MoonViT + RoCE` Time | Prefill / Decode Speed (DSpark SpecTree) | Verification Outcome |
| :--- | :---: | :--- | :--- |
| **1. Single-Image OCR & Shape/Color Recognition** (`672×448` RGB, `384` vis tok) | `79.7 ms` (cold) / **`33.2 ms`** (warm) | Prefill `1.50 s` / Decode **`38.8 tok/s`** (`4.10 tok/step`) | Exact OCR code, shapes, and colors recognized |
| **2. Multi-Turn Follow-Up** (`pool` KV prefix cache hit) | **`0.00 ms` (`MoonViT` skipped)** | Prefill **`0.43 s`** (`643/705` cached) / Decode **`40.6 tok/s`** | Image KV reused directly with zero `MoonViT` re-run |
| **3. Same-Resolution (`672×448`) Transparent RGBA Non-Collision** | **`33.2 ms`** | Prefill `1.46 s` / Decode **`36.2 tok/s`** (`3.68 tok/step`) | Zero cache collision via SHA-256 negative synthetic IDs |
| **4. Single-Turn Multi-Image Comparison** (2 images, `768` vis tok) | **`3.82 ms`** (`Rank 1` LRU + RoCE) | Prefill `1.58 s` / Decode **`39.1 tok/s`** (`3.83 tok/step`) | Accurate comparison across both images |
| **5. SSE Streaming + `json_schema` Structured Output** | **`3.38 ms`** (`Rank 1` LRU + RoCE) | Prefill `1.40 s` / Decode **`34.1 tok/s`** (`3.56 tok/step`) | Clean composition of `llguidance` grammar + `KVS1` vision |

### 6.3 Text-Only Throughput A/B Check (Before Vision vs With Vision Enabled & Resident)

| Workload (12-Node `TP8 + Pen4`, `1.31M KV, DCP=4`) | Before Vision | **With Vision Resident & Enabled** | Delta |
| :--- | :---: | :---: | :--- |
| **2K Cold Prefill** (`2,048` tok, HTTP) | Mean `862.9` / Peak `863.7 tok/s` | Mean **`861.3`** / Peak **`866.2 tok/s`** | `±0.2%` (zero regression) |
| **8K Cold Prefill** (`8,192` tok, HTTP / Engine) | HTTP Mean `916.4 tok/s` | HTTP Mean **`912.0`** / Engine **`919.4 tok/s`** (`8.91 s`) | `-0.5%` (zero regression) |
| **16K Cold Prefill** (`16,384` tok, Engine / HTTP) | Engine `17.92 s` (`914.3`) / HTTP Mean `906.8 tok/s` | Engine **`17.93 s` (`913.8`)** / HTTP Mean **`908.5 tok/s`** | **`+0.2%` (zero regression)** |
| **Greedy Decode** (`SpecTree Auto`, 3 tasks × `256` tok pure SSE) | **Mean `35.08` / Peak `36.71 tok/s`** | **Mean `35.35` / Peak `37.51 tok/s`** | **`+0.8%` (zero regression)** |

---

## 7. Method A on the Full Set (all `512` cuts of `cuts-2048/` + all `128` windows of `windows-8192/`): Same Conditions as the Published `E8-1.15bpw` Card

The Method A figures in §1–§5 come from subsets of `11` or `33` cuts, counted without the header tokens of a reply. This chapter re-scores with **the same full set and the same counting** as the published `E8-1.15bpw` card (measured `2026-12-20` to `2026-12-21`). Ratios elsewhere that divide a subset figure by a card figure (such as `10.39×` and `4.93×` in §5.3) are not same-condition comparisons. **Use this chapter when comparing with the card.** Under the same conditions (`E8-1.15bpw`: `0.07391`), Assistant KLD is `0.01501` for `TP8 + Pen4` (`1 / 4.92`), `0.03145` for `TP8` standalone (`1 / 2.35`) and `0.06596` for `TP4` on the prefill path (`1 / 1.12`).

Raw data: [`method_a_b300_teacher_logits_full512_tp8_pen4.json`](method_a_b300_teacher_logits_full512_tp8_pen4.json) (12 nodes, all 512 cuts), [`method_a_b300_teacher_logits_full512_tp8_r2.json`](method_a_b300_teacher_logits_full512_tp8_r2.json) (8 nodes, all 512 cuts), [`method_a_b300_teacher_logits_full512_tp4_prefill.json`](method_a_b300_teacher_logits_full512_tp4_prefill.json) (4 nodes, all 512 cuts), [`method_a_b300_teacher_logits_full128w_tp8_pen4.json`](method_a_b300_teacher_logits_full128w_tp8_pen4.json) (12 nodes, all 128 windows), [`method_a_b300_teacher_logits_full128w_tp8_r2.json`](method_a_b300_teacher_logits_full128w_tp8_r2.json) (8 nodes, all 128 windows), [`method_a_b300_teacher_logits_teacher_self_128_r2.json`](method_a_b300_teacher_logits_teacher_self_128_r2.json) (teacher vs teacher).

### 7.1 Protocol

- **Dataset**: [`brandonmusic/Kimi-K3.1-Pro-Teacher-Logits`](https://huggingface.co/datasets/brandonmusic/Kimi-K3.1-Pro-Teacher-Logits) (revision `9de5cfc2`), all `512` cuts of `cuts-2048/` (`1,048,064` positions) and all `128` windows of `windows-8192/` (`1,048,448` positions). Every file verified by `sha256`.
- **Capture and scoring**: each cut (window) runs from position 0 with a cold restore (`k31_cold`) as a single prefill forward pass, and the final hidden state of every position is saved. It is multiplied by the `lm_head` that the configuration serves and scored over the full `163,840` vocabulary with IEEE-754 `float64` `log_softmax`: $\mathrm{KL}(P_{\text{teacher}} \parallel P_{\text{quant}})$ in nats, plus Top-1 agreement.
- **Assistant span (as on the card)**: from the header of an assistant message (the `7` tokens of `<|open|>message role="assistant"<|sep|>`) through its closing tag. A reply that began before the cut is not counted. This gives `334,128` assistant positions on `cuts-2048/` and `650,244` on `windows-8192/`, exactly the card's counts.
- **Cross-check**: the `17` figures that depend only on the teacher (total positions, assistant positions, counts and means of the 3 entropy buckets, hard-token counts of 9 domains) all match the card. The card labels its low-entropy bucket `H < 0.1`, but the counts and means match at `H < 0.2`; the tables here use `0.2`.
- **Configurations measured** (all three were captured on the prefill path at every position; see §7.5):
  - **`TP8 + Pen4` (12 nodes)**: `EXL3-3 + MXFP4` 3/4-bit mixing (live swap), uncompressed `BF16 lm_head`, KV `1,179,648`.
  - **`TP8` standalone (8 nodes)**: `EXL3 2-bit` fully resident + `3/4-bit ARQ`, `EXL3 6-bit lm_head` (`K31_HEAD=k6`). Re-measured on `2026-12-21` with the build that also uses unused KV pages for 3/4-bit promotion (comparison with the first measurement in §7.5). `cuts-2048/`: KV `1,179,648`, permanent promotion pool `4,500 MiB` (`6,294` experts, plus up to `5,288` in unused KV pages); `windows-8192/`: KV `1,048,576`, permanent pool `4,600 MiB` (`6,435` experts, plus up to `4,680`).
  - **`TP4` standalone (4 nodes)**: `EXL3 1/2-bit + 3/4-bit ARQ` fully resident, `EXL3 6-bit lm_head` (`K31_HEAD=k6`), KV `606,208`.

### 7.2 All `512` cuts of `cuts-2048/` (`1,048,064` positions, `334,128` assistant)

| Segment / metric | **`TP8 + Pen4` (12 nodes)**<br>`EXL3-3 + MXFP4` 3/4-bit mixing | **`TP8` standalone (8 nodes)**<br>`EXL3 2/3/4-bit ARQ` | **`TP4` standalone (4 nodes)**<br>`1/2/3/4-bit` resident, prefill path | `E8-1.15bpw`<br>(published card) | `TP8 + Pen4` vs `E8-1.15bpw` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Assistant mean KLD** | **`0.01501` (`nKL 0.0178`)** | `0.03145` (`nKL 0.0372`) | `0.06596` (`nKL 0.0780`) | `0.07391` (`nKL 0.0874`) | **error `1 / 4.92`** |
| **Assistant Top-1 agreement** | **`96.78%`** | `94.43%` | `91.08%` | `90.54%` | **`+6.24 pt`** |
| **Hard tokens (`Assistant H ≥ 1.0`) KLD** | **`0.03644`** | `0.07252` | `0.14646` | `0.15613` | **error `1 / 4.28`** |
| **Hard tokens (`Assistant H ≥ 1.0`) Top-1** | **`92.00%`** | `86.33%` | `78.54%` | `77.43%` | **`+14.57 pt`** |
| Prompt segment KLD / Top-1 | `0.25400` / `89.58%` | `0.34061` / `85.96%` | `0.46613` / `81.58%` | `0.41527` / `79.44%` | `1 / 1.63` (§7.4) |
| All positions, equal-weight over 11 domains, KLD | `0.13973` | `0.19904` | `0.29270` | `0.28851` | `1 / 2.06` (§7.4) |
| All positions, plain mean KLD (95% interval) | `0.17781` [`0.1478`, `0.2106`] | `0.24205` [`0.2059`, `0.2806`] | `0.33855` [`0.2949`, `0.3849`] | `0.30645` [`0.2770`, `0.3365`] | `1 / 1.72` (§7.4) |
| All positions KLD median (`p50`) / `p90` | `0.0024` / `0.0734` | `0.0077` / `0.1967` | `0.0210` / `0.4512` | `0.0331` / `0.7313` | `1 / 13.91` / `1 / 9.97` |
| All positions KLD `p99` / `p99.9` | `5.6405` / `12.1193` | `6.6610` / `12.9968` | `7.6703` / `13.8115` | `4.6036` / `8.2453` | `1.23×` / `1.47×` (§7.4) |
| All positions Top-1 agreement | `91.88%` | `88.66%` | `84.61%` | `82.98%` | `+8.90 pt` |

**By teacher entropy (assistant positions)**

| Teacher entropy bucket (assistant positions) | **`TP8 + Pen4` (12 nodes)**<br>KLD / Top-1 | **`TP8` standalone (8 nodes)**<br>KLD / Top-1 | **`TP4` standalone (4 nodes)**<br>KLD / Top-1 | `E8-1.15bpw`<br>KLD / Top-1 |
| :--- | :---: | :---: | :---: | :---: |
| low `H < 0.2` (`140,952`) | **`0.00044` / `100.00%`** | `0.00153` / `99.99%` | `0.00410` / `99.95%` | `0.00879` / `99.86%` |
| mid `0.2 ≤ H < 1.0` (`72,678`) | **`0.00776` / `98.47%`** | `0.02138` / `97.09%` | `0.05248` / `94.68%` | `0.06388` / `94.18%` |
| high `H ≥ 1.0` (`120,498`) | **`0.03644` / `92.00%`** | `0.07252` / `86.33%` | `0.14646` / `78.54%` | `0.15613` / `77.43%` |

**All 11 domains**

| Domain (cuts) | **`TP8 + Pen4` (12 nodes)**<br>Assistant KLD / Top-1 | **`TP8` standalone (8 nodes)**<br>Assistant KLD / Top-1 | **`TP4` standalone (4 nodes)**<br>Assistant KLD / Top-1 | `E8-1.15bpw`<br>Assistant KLD / Top-1 | All-position KLD<br>**`TP8 + Pen4` (12 nodes)** / **`TP8` standalone (8 nodes)** / **`TP4` standalone (4 nodes)** / `E8-1.15bpw` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`agentic`** (tool use) (76) | **`0.01798` / `96.78%`** | `0.03429` / `94.87%` | `0.06933` / `91.75%` | `0.07987` / `91.02%` | `0.66774` / `0.82083` / `1.05290` / `0.76903` |
| **`swe`** (SWE agent) (48) | **`0.02973` / `96.52%`** | `0.05107` / `94.72%` | `0.08488` / `92.38%` | `0.11157` / `91.51%` | `0.28069` / `0.37605` / `0.49621` / `0.57647` |
| **`math`** (math reasoning) (76) | **`0.01525` / `97.61%`** | `0.02621` / `95.87%` | `0.05044` / `93.68%` | `0.05805` / `93.31%` | `0.09452` / `0.12495` / `0.17083` / `0.14856` |
| **`science`** (science) (48) | **`0.01626` / `97.05%`** | `0.03559` / `94.19%` | `0.06298` / `91.73%` | `0.07266` / `90.81%` | `0.09012` / `0.14740` / `0.21200` / `0.18567` |
| **`code`** (competitive programming) (48) | **`0.01022` / `96.88%`** | `0.02845` / `94.06%` | `0.05863` / `90.19%` | `0.05569` / `91.23%` | `0.07237` / `0.12598` / `0.17835` / `0.14864` |
| **`chat_if`** (chat / instruction following) (72) | **`0.00761` / `96.98%`** | `0.02032` / `94.76%` | `0.05865` / `90.32%` | `0.07006` / `89.51%` | `0.01863` / `0.03694` / `0.09033` / `0.09384` |
| **`multilingual`** (multilingual) (48) | **`0.01986` / `96.87%`** | `0.04299` / `93.80%` | `0.07556` / `90.32%` | `0.08974` / `89.53%` | `0.12431` / `0.20180` / `0.28410` / `0.27734` |
| **`longctx`** (long-context transformation) (24) | **`0.00308` / `91.67%`** | `0.00717` / `91.34%` | `0.00932` / `90.17%` | `0.01158` / `87.20%` | `0.03993` / `0.05165` / `0.06643` / `0.05898` |
| **`safety`** (safety) (24) | **`0.01710` / `95.69%`** | `0.04282` / `91.91%` | `0.12133` / `85.47%` | `0.10316` / `86.69%` | `0.11930` / `0.16951` / `0.30314` / `0.24199` |
| **`pretrain`** (web text, prompt only) (24) | — | — | — | — | `0.02008` / `0.08830` / `0.25686` / `0.50388` |
| **`legal`** (legal text, prompt only) (24) | — | — | — | — | `0.00928` / `0.04604` / `0.10859` / `0.16922` |

### 7.3 All `128` windows of `windows-8192/` (`1,048,448` positions, `650,244` assistant) — `TP8 + Pen4` (12 nodes) and `TP8` standalone (8 nodes)

`TP8 + Pen4` and `TP8` standalone were scored on `windows-8192/` (`TP4` was not). Under the same conditions the Assistant KLD (`E8-1.15bpw`: `0.04946`) is `0.00877` for `TP8 + Pen4` (`1 / 5.64`) and `0.02130` for `TP8` standalone (`1 / 2.32`). On the metrics that include positions outside the assistant span, however, `TP8` standalone is above the card (prompt-segment KLD `1.28814` vs `1.07411`, equal-weight all-position KLD `0.41343` vs `0.39413`, plain-mean all-position KLD `0.50245` vs `0.43863`); see §7.4 for how to read those positions.

| Segment / metric | **`TP8 + Pen4` (12 nodes)**<br>`EXL3-3 + MXFP4` 3/4-bit mixing | **`TP8` standalone (8 nodes)**<br>`EXL3 2/3/4-bit ARQ` | `E8-1.15bpw`<br>(published card) | `TP8 + Pen4` vs `E8-1.15bpw` |
| :--- | :---: | :---: | :---: | :--- |
| **Assistant mean KLD** | **`0.00877` (`nKL 0.0117`)** | `0.02130` (`nKL 0.0283`) | `0.04946` (`nKL 0.0658`) | **error `1 / 5.64`** |
| **Assistant Top-1 agreement** | **`97.65%`** | `95.35%` | `92.55%` | **`+5.10 pt`** |
| **Hard tokens (`Assistant H ≥ 1.0`) KLD** | **`0.02312`** | `0.05304` | `0.11416` | **error `1 / 4.94`** |
| **Hard tokens (`Assistant H ≥ 1.0`) Top-1** | **`93.64%`** | `87.57%` | `80.50%` | **`+13.14 pt`** |
| Prompt segment KLD / Top-1 | `1.03600` / `74.69%` | `1.28814` / `69.72%` | `1.07411` / `62.99%` | `1 / 1.04` (§7.4) |
| All positions, equal-weight over 11 domains, KLD | `0.32552` | `0.41343` | `0.39413` | `1 / 1.21` (§7.4) |
| All positions, plain mean KLD (95% interval) | `0.39891` [`0.3017`, `0.5066`] | `0.50245` [`0.3868`, `0.6318`] | `0.43863` [`0.3555`, `0.5244`] | `1 / 1.10` (§7.4) |
| All positions KLD median (`p50`) / `p90` | `0.0019` / `0.3693` | `0.0076` / `0.7112` | `0.0268` / `1.4409` | `1 / 13.78` / `1 / 3.90` |
| All positions KLD `p99` / `p99.9` | `9.4035` / `15.2311` | `10.2065` / `15.8571` | `5.6677` / `9.3263` | `1.66×` / `1.63×` (§7.4) |
| All positions Top-1 agreement | `88.93%` | `85.62%` | `81.32%` | `+7.61 pt` |

**By teacher entropy (assistant positions)**

| Teacher entropy bucket (assistant positions) | **`TP8 + Pen4` (12 nodes)**<br>KLD / Top-1 | **`TP8` standalone (8 nodes)**<br>KLD / Top-1 | `E8-1.15bpw`<br>KLD / Top-1 |
| :--- | :---: | :---: | :---: |
| low `H < 0.2` (`298,123`) | **`0.00037` / `100.00%`** | `0.00101` / `99.99%` | `0.00455` / `99.95%` |
| mid `0.2 ≤ H < 1.0` (`139,521`) | **`0.00486` / `98.76%`** | `0.01628` / `97.29%` | `0.04684` / `95.09%` |
| high `H ≥ 1.0` (`212,600`) | **`0.02312` / `93.64%`** | `0.05304` / `87.57%` | `0.11416` / `80.50%` |

**All 11 domains**

| Domain (windows) | **`TP8 + Pen4` (12 nodes)**<br>Assistant KLD / Top-1 | **`TP8` standalone (8 nodes)**<br>Assistant KLD / Top-1 | `E8-1.15bpw`<br>Assistant KLD / Top-1 | All-position KLD<br>**`TP8 + Pen4` (12 nodes)** / **`TP8` standalone (8 nodes)** / `E8-1.15bpw` |
| :--- | :---: | :---: | :---: | :---: |
| **`agentic`** (tool use) (19) | **`0.01428` / `97.56%`** | `0.02752` / `95.56%` | `0.05749` / `92.88%` | `1.37776` / `1.70477` / `1.29428` |
| **`swe`** (SWE agent) (12) | **`0.05086` / `96.96%`** | `0.06521` / `96.02%` | `0.06713` / `94.53%` | `1.31250` / `1.52780` / `1.11976` |
| **`math`** (math reasoning) (19) | **`0.00631` / `98.24%`** | `0.01620` / `96.52%` | `0.03529` / `94.76%` | `0.09725` / `0.13558` / `0.13708` |
| **`science`** (science) (12) | **`0.00947` / `97.80%`** | `0.02487` / `95.19%` | `0.05059` / `92.88%` | `0.11872` / `0.18072` / `0.19429` |
| **`code`** (competitive programming) (12) | **`0.00391` / `97.55%`** | `0.01446` / `94.86%` | `0.03366` / `92.53%` | `0.07078` / `0.12699` / `0.13545` |
| **`chat_if`** (chat / instruction following) (18) | **`0.00510` / `97.45%`** | `0.01613` / `95.06%` | `0.05740` / `90.84%` | `0.03869` / `0.05776` / `0.09510` |
| **`multilingual`** (multilingual) (12) | **`0.00996` / `97.19%`** | `0.02661` / `94.11%` | `0.06346` / `90.42%` | `0.15424` / `0.23274` / `0.28105` |
| **`longctx`** (long-context transformation) (6) | **`0.00217` / `99.84%`** | `0.00451` / `99.74%` | `0.00537` / `99.73%` | `0.21168` / `0.23237` / `0.16913` |
| **`safety`** (safety) (6) | **`0.01536` / `96.01%`** | `0.03877` / `92.38%` | `0.09181` / `87.63%` | `0.17060` / `0.21818` / `0.25275` |
| **`pretrain`** (web text, prompt only) (6) | — | — | — | `0.01973` / `0.08699` / `0.49647` |
| **`legal`** (legal text, prompt only) (6) | — | — | — | `0.00871` / `0.04380` / `0.16004` |

### 7.4 The Noise Floor of This Benchmark: Teacher vs Teacher (`128` cuts, `262,016` positions)

The first `2,048` tokens of window `w` in `windows-8192/` are the same tokens as cut `4w` in `cuts-2048/` (verified for all `128` pairs). For these cuts the teacher ran the same input twice (once for `cuts-2048/`, once for `windows-8192/`), so scoring one run against the other with the same method gives **the teacher's own run-to-run error, the floor below which this benchmark cannot tell models apart**.

| Segment / metric | Teacher vs teacher<br>(two runs on the same input) | `TP8 + Pen4` vs teacher | `TP8` standalone vs teacher | `TP4` (prefill path) vs teacher |
| :--- | :---: | :---: | :---: | :---: |
| All positions KLD / Top-1 | `0.24691` / `90.66%` | `0.27767` / `89.03%` | `0.38188` / `85.13%` | `0.52423` / `80.39%` |
| All positions, equal-weight over 11 domains, KLD | `0.19984` | `0.22546` | `0.32036` | `0.45298` |
| All positions KLD `p99` / `p99.9` | `7.14` / `13.30` | `7.57` / `13.39` | `8.57` / `14.17` | `9.50` / `15.29` |
| Positions with KLD above `1` (of which assistant) | `12,523` (`206`) | `13,869` (`260`) | `19,070` (`522`) | `26,606` (`956`) |
| **Assistant KLD / Top-1 (counted as on the card)** | **`0.00792` / `98.27%`** | **`0.01203` / `97.19%`** | **`0.02871` / `94.83%`** | **`0.06117` / `91.55%`** |
| Assistant KLD / Top-1 (content only, without the header) | `0.00252` / `98.57%` | `0.00498` / `97.53%` | `0.01721` / `95.24%` | `0.04392` / `92.00%` |
| KLD on the `7` header tokens of a reply | `0.620` | `0.811` | `1.332` | `2.016` |

- **All-position KLD, the equal-weight KLD over 11 domains and `p99` are mostly the teacher's own run-to-run error.** On the same input the teacher differs from itself by `0.247` KLD over all positions (Top-1 agreement `90.66%`); `TP8 + Pen4` is `1.12` times that, `TP8` standalone `1.55` times and `TP4` (prefill path) `2.12` times. Of the positions where `TP8 + Pen4` is more than `1` KLD away from the teacher, `90%` are positions where the teacher or `TP8 + Pen4` does not reproduce itself (rank correlation over positions `0.93`). Where both reproduce (`19%` of all positions), `TP8 + Pen4` vs teacher is `0.0033` KLD.
- **The assistant span is where a comparison is meaningful.** The teacher differs from itself by `0.0025` (content only) to `0.0079` (counted as on the card); `TP8 + Pen4` is `1.5`–`2.0` times that, `TP8` standalone `3.6`–`6.8` times, and `TP4` (prefill path) `7.7`–`17` times.
- **All-position KLD is usable in domains where the teacher reproduces.** In `pretrain` and `legal` the teacher differs from itself by `0.0044` / `0.0046`; over all 512 cuts the all-position KLD is `0.02008` / `0.00928` for `TP8 + Pen4`, `0.08830` / `0.04604` for `TP8` standalone, `0.25686` / `0.10859` for `TP4`, and `0.50388` / `0.16922` for `E8-1.15bpw`.
- **`p99` / `p99.9` above the published `E8-1.15bpw` figures cannot be attributed to quantization.** On the same `128` cuts, the teacher-vs-teacher `p99` and the `TP8 + Pen4` `p99` are almost the same size. The `E8-1.15bpw` figures on these `128` cuts are not published, so no further comparison is possible.

**The engine's own run-to-run difference (`TP8` standalone, one cut per domain, `11` cuts, `22,517` positions)**

The engine's output is not bit-identical from run to run on the same input either. The same cuts were run a second time under the same conditions on `TP8` standalone, and the two outputs were scored against each other with the same method (teacher vs teacher and `TP8` standalone vs teacher are given on the same `11` cuts and positions).

| Same `11` cuts, same positions | All positions KLD / same Top-1 | Assistant KLD / same Top-1 |
| :--- | :---: | :---: |
| Teacher vs teacher (two runs on the same input) | `0.2067` / `91.15%` | `0.0106` / `98.40%` |
| `TP8` standalone vs `TP8` standalone (the same job twice) | `0.2204` / `90.52%` | `0.0118` / `97.99%` |
| `TP8` standalone vs teacher | `0.3618` / `84.80%` | `0.0308` / `95.08%` |

- **The difference between two runs of `TP8` standalone is about as large as the difference between the teacher's two runs.** An engine-vs-teacher figure contains the run-to-run difference of both sides.
- No position had bit-identical final hidden states in the two runs (mean cosine `0.959`; `0.987` on the assistant span, `0.940` elsewhere).

### 7.5 Reading Notes and Limits

- **`TP8` standalone was re-measured**: the first measurement (`2026-12-20` to `2026-12-21`; permanent promotion pool of `6,294` experts only, KV `1,179,648`) gave Assistant KLD `0.03432` / Top-1 `94.07%` on `cuts-2048/` and `0.02235` / `95.17%` on `windows-8192/`. On the same cuts and the same windows, the ratio of Assistant KLD (re-measured / first) is `0.916` (95 % interval `0.900` to `0.933`) on `cuts-2048/` and `0.953` (`0.936` to `0.970`) on `windows-8192/`; the latter also includes the different KV size and permanent pool. The number of experts that can be promoted depends on the start-up settings (KV size, `PROMO_TP8_ARQ`) and on how much of the KV is in use. The package default leaves about `3 GB` of memory free at start. The "same cut run a second time" table in §7.4 was taken with the build of the first measurement. Raw data of the first measurement: [`method_a_b300_teacher_logits_full512_tp8.json`](method_a_b300_teacher_logits_full512_tp8.json), [`method_a_b300_teacher_logits_full128w_tp8.json`](method_a_b300_teacher_logits_full128w_tp8.json).
- **Relation to the ratios in §5.3**: the `0.00712` (`TP8 + Pen4`) and `0.01500` (`TP8` standalone) in §5.3 are a subset of `11` cuts, counted without the header tokens of a reply. This run gives `0.00587` (Top-1 `97.39%`) and `0.01448` (Top-1 `96.10%`) on the same `11` cuts with that counting, and `0.00577` (Top-1 `97.09%`, `416,452` assistant positions) and `0.01857` (Top-1 `94.72%`) on all `512` cuts. Counted as on the card they are `0.01501` and `0.03145`.
- **What the counting changes**: the `7` header tokens that the card's counting includes (`4,382` positions over all 512 cuts) carry a KLD of about `0.71` and account for `62%` of the summed Assistant KLD of `TP8 + Pen4`. The KLD of the content without the header is `0.00574`. The header is supplied by the chat template; the model does not generate it.
- **All three are prefill-path figures**: replies are generated on the decode path. `TP4` in particular changes accuracy between 1-pass and 2-pass decode (decode-chunk scoring on `11` cuts is in §4.4). Decode-path scoring of all `512` cuts has not been done.
- **Reproducibility**: the engine's output is not bit-identical from run to run (measured on `TP8` standalone, §7.4). For `TP8 + Pen4`, two jobs that share their first `2,048` tokens (lengths `2,048` and `8,192`) gave a mean cosine of `0.961` between the final hidden states (`0.993` on the assistant span, `0.926` elsewhere). Repeating one identical job on `TP8 + Pen4` and `TP4` has not been measured.
- **Not measured**: `windows-8192/` on `TP4`, and the decode path on the full set.
