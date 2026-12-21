# kernels/dsa — DSA indexer for long contexts (module A2)

Once a query row sees more than 2048 cache positions, every MLA layer attends only the 2048 positions its indexer
selects (the FP8 path SGLang runs for K3.1). This module is the
indexer: K1 makes and stores one FP8 key per position, K2 makes the FP8 query of a row, K3 scores every visible key and
returns the exact top-2048 per row (`sel`, consumed by `k31_mla_*_absorbed_idx`). Own code; SGLang is the
description of the arithmetic only. Everything is replicated on every rank (all 32 index heads per rank).

## Files

| file | content |
|---|---|
| `kernels/dsa/dsa.cu` | K1 `k31_dsa_key_append` / `k31_dsa_key_store`, K2 `k31_dsa_query` / `k31_dsa_query_quant`, K3 `k31_dsa_select` |
| `tests/dsa/probe_mma.cu` | hardware probe: FP8 conversion and the accumulation model of the FP8 tensor core (`make dsa-probe`) |
| `tests/dsa/gen_inputs.py` | real layer-3 weights, 131072 real token positions, torch emulation -> `~/expertatlas/kimi31/engine_golden/dsa` |
| `tests/dsa/dsa_ref.h` | CPU reference of every kernel in its exact operation order, incl. the tensor-core model |
| `tests/dsa/test_dsa.cu` | 20 checks (A)-(F) + cold graph timing |
| `tests/dsa/cmp_ref.py` | kernels vs `ref/ours/dsa_ref.py` (mode `fp8`), stage by stage |
| `tests/dsa/bench_dsa.cu` | K3 by launch, cold / warm (`make dsa-bench`, `DSA_BENCH_FLAGS` for variants) |
| `tests/dsa/module.mk`, `run_dsa.sh` | `make dsa-test / dsa-run / dsa-run-var / dsa-bench / dsa-probe`; `run_dsa.sh [notime]` runs all of it, raw output in `build/a2_logs` |
| `kernels/dsa/dsa_dcp.h` | DCP API (section "DCP"): sharded key stores, local select, merge, per-member filter (implemented in `dsa.cu`) |
| `tests/dsa/test_dsa_dcp.cu`, `test_dsa_dcp_big.cu`, `bench_dsa_dcp.cu`, `run_dsa_dcp.sh` | DCP checks (S1 S2 L A M F G W), large positions up to Cmax 1M (S P Q W), timings; `make dsa-dcp-test / dsa-dcp-run / dsa-dcp-big / dsa-dcp-run-var / dsa-dcp-bench` |
| `tests/dsa/a2dock.sh` | sync the tree to `node-5:~/expertatlas/kimi31/engine-a2` and run a command in a throw-away fleet container there (waits while `k31-run` is up) |

## API (include/k31.h, section "DSA")

```c
size_t k31_dsa_cache_bytes(Cmax);  size_t k31_dsa_workspace_bytes(M, Cmax);  int k31_dsa_init(void);
int k31_dsa_key_append(p, x, ldx, M, cache, d_pos, Cmax, gates /*or NULL*/, ws, d_sync, stream);   // K1, M <= 16, 1 launch
int k31_dsa_key_store (p, a, lda, M, cache, d_pos, Cmax, stream);                                  // K1 epilogue, any M
int k31_dsa_query     (p, q_lora, ldq, x, ldx, gates /*or NULL*/, M, qbuf, ws, stream);            // K2, M <= 16
int k31_dsa_query_quant(u, ldu, gates, ldg, M, qbuf, stream);                                      // K2 epilogue, any M
int k31_dsa_select    (qbuf, M, cache, d_pos, Cmax, sel, count, ws, stream);                       // K3, M <= 16, 4 launches
```

- Position of row m = `*d_pos + m` (device int, read by the kernels): one captured graph serves every position.
  Grids depend on M only. No host reads, no allocation, deterministic; a row's key / query / scores / selection do not
  depend on M or on the other rows of the call (tested bitwise).
- `sel [M][2048]` int32, ascending positions; `count [M]`. A row that sees <= 2048 positions gets `0 .. pos`
  (count = pos + 1, rest -1) without scoring. The keys of all positions up to `*d_pos + M - 1` must be in the cache:
  K1 runs from position 0, also while the rows are still dense.
- One step: K1 with `gates` (keys + gates in one pass over x), K2 with those gates, K3. `k31_dsa_query` with
  `gates == NULL` computes them from x with the same arithmetic (one more launch).
- `k31_dsa_init()` once before a graph capture (shared-memory attributes). `d_sync`: a device int zeroed once.
- Limits: M <= 16 (K1, K2, K3), `Cmax <= 2^24`, all buffers 16-byte aligned, `K31_ERR_ARG` otherwise.

## Exact arithmetic

All FP32 unless noted, round to nearest even; `bf16()` = rounding to bf16; `e4m3()` = `cvt.rn.satfinite.e4m3x2.f32`
(nearest FP8 value, ties to the even code, saturating at +-448; identical to the host encoder on 580544 probes).

**K1, key of position p** (`x` = the MLA layer input row):
1. `a[i] = bf16(sum_j x[j] wk[i][j])`, i < 128: four column-quarter sums `p0..p3` (quarter q = columns 1792 q ..);
   inside a quarter lane l owns the columns `256 c + 8 l + e` and adds them in ascending order with one FMA chain, then
   the lane tree (xor 16, 8, 4, 2, 1); `a = bf16((p0 + p1) + (p2 + p3))`.
   (`k31_dsa_key_store` takes `a` from the caller instead: the prefill GEMM.)
2. `mean = (sum_i a[i]) / 128`, `var = (sum_i (a[i] - mean)^2) / 128` (lane: 4 terms in order, FMA for the squares;
   lane tree), `rstd = 1 / sqrt(var + 1e-5)`, `k[i] = bf16(((a[i] - mean) * rstd) * w[i] + b[i])` (no FMA).
3. `scale = max(1e-4, max_i |k[i]|) / 448` (a division), `code[i] = e4m3(k[i] * (1 / scale))`.
   Gates (same pass): `gate[h] = bf16(sum_j x[j] weights_proj[h][j])` with the summation of step 1.

**K2, query of a row**: `u = bf16(wq_b . q_lora)` by `k31_bf16_linear` (kernels/linear), head h = `u[128 h ..]`.
`s_q[h]` = the smallest power of two >= `fl(max(1e-4, max_d |u_h[d]|) * fl(1/448))`; `Q[h][d] = e4m3(u_h[d] / s_q[h])`;
`w[h] = fl(fl(bf16(gate[h] * fl(32^-0.5)) * s_q[h]) * fl(128^-0.5))`.

**K3, score of key j for a row**: `d[h] = <Q[h], K[j]>` by four FP8 tensor-core steps with the accumulator carried
through; step c covers the dims with `(dim % 32) / 8 == c`. Then, with `r[h] = max(d[h], 0)`:
`p_t = w[2t] r[2t]`, then FMAs in the order `2t+1, 8+2t, 9+2t, 16+2t, 17+2t, 24+2t, 25+2t` (t = 0..3);
`score = ((p_0 + p_1) + (p_2 + p_3)) * s_k[j]`.

The FP8 tensor core (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`) as measured on GB10 by `probe_mma`
(2.56 M outputs, 100% bit-exact against this model, which `dsa_ref.h` implements):
`D = RTZ24(trunc_G(c) + sum_k trunc_G(a_k b_k))`, `G = 2^(E - 25)`, `E` = the largest exponent among c and the
nonzero products (`exponent(a_k) + exponent(b_k)`), `trunc_G` = truncation toward zero to a multiple of G, the sum is
exact, `RTZ24` = truncation to 24 significant bits. A head's dot is therefore within ~2^-21 of the exact value
relative to `sum |q_i k_i|`; against an fp32 GEMM on the same operands the scores differ by at most 3.2e-7 of the
row's largest score.

**K3, selection**: the 2048 largest of `score[0 .. pos]` under "score descending, then position ascending" (-0 = +0),
returned in ascending position order. Exact for any input (ties, negative scores, all scores equal).

## Layouts

- **Key cache** (one per layer): pages of 64 positions, `[64][128]` e4m3 codes then `[64]` fp32 scales = 8448 bytes;
  position p = page `p / 64`, slot `p % 64`. 132 B per position, 17.3 MB for 131072.
- **Query buffer** row (4224 bytes): `Q [32][128]` codes in natural order, then 32 fp32 weights; slot `8 t + 2 hg + u`
  holds the weight of head `8 hg + 2 t + u` (the order the score kernel's lanes read them).
- **Workspace** (one per stream, `k31_dsa_workspace_bytes(16, Cmax)`, 25.6 MB for 131072): `a [16][128]` | gates
  `[16][32]` @4096 | `u [16][4096]` @8192 | scores `[M][Cs]` fp32 @139264 (`Cs` = Cmax rounded up to 64; readable after
  a select for debugging) | candidates `[M][Cs]` (key, position) | per-row state `[M][4176]` u32 (level-1 histogram,
  per-block counts and offsets, counters, threshold).

## Kernels

**K1** `dsa_key_kernel`, 32 blocks (40 with gates) x 512 threads, one launch. A block owns 4 weight rows, each streamed
by 4 warps (one per column quarter, 7 chunks of 256 columns), so a decode call is 7 load rounds. x is staged in shared
memory 4 rows at a time (M > 4: the weights are streamed again per group of 4 rows, from the L2). The block that
finishes last (atomic counter in `d_sync`) turns `a [M][128]` into keys, one warp per row.

**K2** `k31_bf16_linear` (wq_b, 12.6 MB: the DRAM stream is the cost) + `dsa_qquant_kernel` (one block per row, one
warp per head).

**K3 scores** `dsa_score_kernel`, 48 blocks x 8 warps; warp i owns a contiguous range of 16-key groups, so every warp
streams sequentially through the key pages. Tensor-core operands: A = 16 keys (rows), B = 8 heads (columns). Lane
(g, t) holds dims `32t .. 32t+31` of keys g and g + 8 (4 non-coherent 16-byte loads per group, issued one group
ahead) and, per row and head group hg, the same dims of head `8 hg + g` from shared memory (2 loads); its results are
keys g, g + 8 x heads `8 hg + 2t`, `8 hg + 2t + 1`, so the head sum is lane-local over 8 heads and needs a 2-round
lane tree only. Four head groups = four independent mma chains, issued interleaved. Per (row, 16 keys): 16 mma,
10 shared-memory loads, 32 relu / FMA, 8 for the tree, 4 for scale and store.
What the measurements said (M = 16, 131072 keys, warm): the mma is ~15% of the time, relu + FMA and the operand loads
are the rest (the kernel is bound by instructions issued, not by the tensor core). The first layout (A = 16 heads,
B = 8 keys: 3-round tree, per-key operand loads) took 204 us; this one 123 us. Interleaving several rows in a warp
gained nothing; 4 warps per block lose 40%, 16 are equal to 8.

**K3 selection**, three launches with grid (32, M) x 256 threads. A row uses `min(32, ceil(N / 4096))` of its
blocks; a block owns a contiguous slice, a thread a run of it in chunks of 16 scores, the first of which stays in
registers (rows up to 131072 positions are read once per kernel). key = order-preserving 32-bit image of the score.
1. `dsa_hist_kernel`: block-local histogram of key bits 31..20 (shared-memory atomics); non-empty bins are added to
   the row's histogram in global memory; the block that finishes last (atomic counter) finds the bin b0 of the
   2048-th largest key and how many elements of it are needed.
2. `dsa_cand_kernel`: every block counts its elements above b0 and appends those inside b0 to the row's candidate
   list (typically 80 - 3500 of them). The last block resolves the rest on the candidates: histogram levels over key
   bits 19..8 and 7..0 give the threshold key T; if more keys equal T than are needed, two levels over the position
   give the largest admitted position Pt; then the selected count of every block = its output offset.
3. `dsa_emit_kernel`: element j is selected iff `key > T`, or `key == T` and `j <= Pt`; every block writes its
   positions in order from its offset.
The candidate list's order depends on which block arrives first; no result does (histograms and counts only).
Rules these kernels keep (2026-11-13: a race in the one-block path of `dsa_cand_kernel` had slipped through):
- Every read of memory that another thread of the same launch writes (shared memory, the candidate list, the
  per-row state) is behind a barrier on every path: `__syncthreads()` inside a block, `__threadfence()` + the atomic
  block counter between blocks. A row of <= 4096 positions is ONE block that writes its candidates and reads them
  back; the barrier between the two is unconditional (several blocks only add the fence and the counter).
- The workspace may hold anything when `k31_dsa_select` starts (other modules may share it between calls): the score
  kernel zeroes the per-row state, and whatever is read from the workspace afterwards cannot leave an array or
  lengthen a loop: the candidate count is clamped to the row length, candidate loads to the list, the list start to
  the list, histogram indices are masked, block indices clamped, `dsa_find` returns bin 0 when no bin qualifies, and
  emit never writes outside the row's 2048 slots.
- The two histograms of the finalizer are one shared array (no layout assumption).
Designs measured before this one: one 1024-thread block per row (one SM re-reading 512 KB: 104 us at 131072
positions); level-1 histogram by global atomics inside the score kernel (+24 us at M = 1, +58 us at M = 16: most
scores of a row fall into a few bins, and atomics on one address serialize in the L2).

## Timing

GB10, CUDA graph of 24 layers, each layer with its own weights (14.9 MB) and key cache (17.3 MB), i.e. everything
cold as in the engine; fastest of 12 launches; us per layer (`test_dsa`, 2026-11-13).

| | M = 1 | M = 4 | M = 16 |
|---|---|---|---|
| K1 `k31_dsa_key_append` (wk 1.84 MB) | 11.7 | 12.0 | 22.2 |
| K1 + gates (wk + weights_proj 2.29 MB) | 13.4 | 14.1 | 24.3 |
| K2 `k31_dsa_query`, gates given (wq_b 12.6 MB) | 59.7 | 60.8 | 71.0 |
| K1 `k31_dsa_key_store`, 2048 rows | 2.3 (1.1 ns per key) | | |
| K3, 2048 positions visible (dense rows) | 3.4 | 3.9 | 6.3 |
| K3, 8192 positions | 21.0 | 24.6 | 38.3 |
| K3, 32768 positions | 36.2 | 40.3 | 66.3 |
| K3, 131072 positions | 93.6 | 106.0 | 173.6 |
| whole sparse step (K1 + gates, K2, K3), 8192 | 94.4 | 100.1 | 134.8 |
| whole sparse step, 32768 | 108.3 | 115.1 | 162.0 |
| whole sparse step, 131072 | 170.7 | 187.8 | 285.5 |

Targets were K3 <= 40 us at 8K and <= 150 us at 128K (decode). The first design of K3 (scores + one 1024-thread
selection block per row) measured 19.1 / 58.4 / 181.0 us at 8192 / 32768 / 131072 positions for M = 1 and
32.4 / 87.4 / 283.8 for M = 16 (whole step, M = 1: 95.2 / 132.7 / 257.3). node-6 is shared: single runs vary by a
few us, and a run that overlaps another job is visibly off (the table is from a run on an idle GPU). The tables
were measured before the barrier / clamp changes of the selection kernels (see "K3 selection" rules: one more
`__syncthreads()` for one-block rows, a few compares and masks) and were not re-measured.
K3 by launch (`bench_dsa`; cold / warm key cache):

| positions, M | scores | + histogram | + candidates | + emit | total cold | total warm |
|---|---|---|---|---|---|---|
| 8192, 1 | 4.4 / 2.6 | 4.5 | 8.5 | 3.3 | 20.7 | 19.0 |
| 8192, 16 | 14.0 / 13.7 | 7.5 | 12.5 | 4.4 | 38.3 | 38.4 |
| 32768, 1 | 20.2 / 4.7 | 4.9 | 9.0 | 2.5 | 36.6 | 21.1 |
| 32768, 16 | 36.5 / 34.4 | 10.3 | 14.9 | 4.1 | 65.8 | 63.5 |
| 131072, 1 | 76.4 / 13.2 | 5.0 | 9.3 | 2.8 | 93.5 | 30.8 |
| 131072, 4 | 81.1 / 34.1 | 5.4 | 14.7 | 3.2 | 104.4 | 60.9 |
| 131072, 16 | 122.5 / 120.0 | 17.0 | 25.8 | 7.8 | 173.1 | 170.6 |

- Decode (M = 1) is the DRAM stream of the key cache (132 B per position at ~220 GB/s: 75 us for 131072) plus
  ~17 us of selection; K2 is the DRAM stream of wq_b. Nothing in the kernels can shorten those two streams. If the
  engine's L2 prefetch rail has bandwidth to spare before K3 runs, the cache pages `[0, ceil((pos + 1) / 64))` are
  a pure sequential read: 32768 positions (4.3 MB) drop from 36 to 21 us when they are in the L2.
- M = 16 (the stand-in for long prefill chunks) is bound by instructions: 0.059 ns per (row, key) for the scores,
  ~3 us per row for the selection. A 131072-token prefill costs about 12 s of scoring + 8 s of selection per rank
  over the 24 layers (first design: 29 s). A dedicated many-row prefill path could only remove the per-row operand
  loads and the per-launch costs: 16 mma + 32 relu / FMA of the ~70 instructions per (row, 16 keys) are inherent, so
  at most ~1.3x on the scores; not built.
- The selection's cost is the chain of dependent L2 round trips (~0.5 us each) and block-wide synchronizations of
  three launches, not the data volume.

## Tests (`tests/dsa/run_dsa.sh`, all on real layer-3 weights and 131072 real token positions)

`test_dsa`: 25/25 PASS (24 without the engine dump of (H)).
- (A) `k31_dsa_key_store` of all 131072 positions == CPU reference (codes + scales); against the torch emulation
  (`F.layer_norm`, true division, FP8) 66 of 16.8 M codes differ by one step, 1 scale.
- (B) `k31_dsa_key_append` with M = 1, 4, 16 == CPU reference, gates exact, nothing outside the 64 slots written,
  rows beyond Cmax skipped, `d_sync` back to 0. Keys are identical to an exactly rounded wk linear in 64 of 64 rows,
  to the cuBLAS path of (A) in 60 of 64 (a prefill key and a decode key of the same position can differ in rare
  codes; both are valid keys).
- (C) keys appended and query buffers of 96 rows == CPU reference.
- (D) 16-row steps at positions 2040, 4088, 8184, 32760, 65528, 131056: dense rows trivial; selection == exact
  top-2048 of the kernel's scores (88 rows); all scores of 8 rows (up to 131072 keys) bit-identical to the CPU
  tensor-core model; causality; every row as an M = 1 step identical.
- (E) torch pipeline (torch keys, u, gates; float64 scores; `torch.topk`) at positions 2048, 8191, 32767, 131071:
  0 of 2048 selected positions differ.
- (F) 5000 identical keys -> positions 0..2047; 8192 positions with 12 distinct scores == reference tie rule; gates
  computed inside `k31_dsa_query` == those of K1; NaN codes in all later pages change nothing (5 repeats identical);
  one captured graph (M = 4) replayed at three positions == direct calls == the M = 16 steps.
- (G) one-block rows in the engine's prefill pattern: 2048 rows at positions 2048..4095, one qbuf / sel / count
  array, `k31_dsa_select` in 128 groups of 16 rows back to back on one stream (`d_pos = 2048 + 16 g`), the workspace
  overwritten before every call (0xFF, random bytes, the previous call's contents, 0x7F), Cmax 8192 (24 passes) and
  131072 (8 passes): every row == the CPU selection of its scores; the same rows in calls of M = 1, 5, 11; all scores
  of positions 3504..3519 == CPU tensor-core model.
- (H) the inputs of the call that faulted in the engine (`<goldens>/ixdump_L15_g91.bin`: Cmax 8192, 16 rows at
  position 3504): 400 calls on a garbage workspace == full CPU reference (scores and selection).
The eval tokens repeat (15763 distinct among 131072), so identical keys and exact score ties are everywhere in these
tests.

`make dsa-run-var` runs the same checks on a kernel variant (`DSA_VAR_FLAGS`), `run_dsa.sh` runs four of them:
- `-DDSA_SB=8` (8 selection blocks per row, so a thread owns several 16-score chunks at 131072 positions, the path
  the library's 32 blocks only take beyond 131072 positions): 25/25 PASS.
- `-DDSA_TEST_DELAY=300` and `=-300`: the warps of a block arrive staggered (ascending / descending) at every point
  where they write memory that other threads read, in all kernels with such writes. A missing barrier then gives
  wrong results almost surely. Must pass.
- `-DDSA_TEST_DROP_BARRIER` (with and without the delay): fault injection, the one-block barrier of
  `dsa_cand_kernel` removed. Checks (G) and (H) must FAIL (measured: with the delay 47010 of 49152 and 15644 of
  16384 rows of (G) and 3700 of 6400 of (H) differ; without it, i.e. the natural race, 2 of 49152 and 56 of 6400),
  the few one-block rows of (D) / (F) may fail too, and nothing may fault (the robustness rule above).

`cmp_ref.py` against `ref/ours/dsa_ref.py` (mode `fp8`), 88 sparse rows, 180224 selected positions:
- scoring and selection of the same operands: the reference's fp32 GEMM on the kernel's keys and queries is within
  3.2e-7 of the kernel's scores, `D.topk_mask()` of the kernel's scores is identical in 88 of 88 rows, and
  `D.score_select()` on the kernel's keys and queries selects the same positions: 0 of 180224 differ.
- keys: 12 of 16.8 M codes and 1 scale differ (the reference divides by 448 since 2026-11-13; while it multiplied
  by fl(1/448), as torch does for a division by a Python scalar, 64% of the scales differed in the last bit, 0.21%
  of the codes rounded the other way and 371 selected positions differed because of it).
- end to end 177 positions differ (0.10%), all from the reference's gates: `F.linear(x, weights_proj [32, 7168])`
  is a few-row cuBLAS GEMM whose bf16 rounding depends on the batch shape (kernels/linear/README.md): in a 16-row
  call 29% of the gates are one bf16 step away from the 96-row call (which equals the kernel's gates in 3072 of
  3072), and one step moves a head's weight by 0.4 - 0.8%. u (`wq_b`) differs in 10 of 393216 FP8 codes.

## vs SGLang (`ref/sglang_upstream_9f6d998`, read only)

- Same math and the same FP8 formats: key = LayerNorm + bias, per-key fp32 scale by division, per-(row, head)
  power-of-two query scale, relu, gate weights, per-key scale on the sum. Their logits are FP8 GEMMs (DeepGEMM-style);
  ours are FP8 mma steps with a measured accumulation model, so a CPU reference reproduces every score bit for bit.
- Their key cache is the same 132 B per position in 64-position pages, addressed through the page table; ours is
  linear per layer (position = index), so the score kernel streams it without indirection.
- Their streaming top-k: a 12-bit coarse histogram, a bounded tie buffer for the threshold bin ranked all-to-all, a
  refine pass when the buffer overflows, register-resident variants for rows up to 16384, cooperative cluster
  variants. Ours keeps no capacity limit anywhere: three histogram levels (12 + 12 + 8 bits) on the candidates give
  the exact threshold key, two more over positions give the tie cut, for any number of equal scores.
- Tie order is defined (score descending, position ascending) and the output is ascending in position (DRAM
  locality for the MLA gather); a row's result does not depend on M, on block arrival order or on the other rows.
- One graph for every context length: positions come from device memory, grids from M only.

## Integration notes

- Per layer: one key cache (`k31_dsa_cache_bytes(Cmax)`), per stream one workspace and one `qbuf [16][4224]`,
  `sel [16][2048]`, `count [16]`, `d_sync` (zeroed once). `k31_dsa_init()` before the first capture.
- The workspace carries nothing from one call to the next; other modules may use it in between. Calls that share
  a workspace must be ordered (one stream).
- Prefill chunks: `a = bf16(wk . x)` by the caller's GEMM + `k31_dsa_key_store`; `u`, gates by the caller +
  `k31_dsa_query_quant` (any M), then `k31_dsa_select` in groups of <= 16 rows.
- The MLA entries take `sel` / `count` as written (ascending, count = min(pos + 1, 2048), -1 padding).
- Different ranks select the same positions only if they are given bit-identical x and q_lora rows.

## DCP (decode context parallelism, `kernels/dsa/dsa_dcp.h`)

A DCP group has D = 1, 2, 4 or 8 members, member index j. Positions stay global everywhere.

**Layout.** Global page P = p / 64 is owned by member P % D and stored at its **local page P / D**, slot p % 64; local
index l = (P / D) * 64 + p % 64, global position of l = ((l / 64) * D + j) * 64 + l % 64. The local index grows with
the position, so inside a member "ascending local index" = "ascending position". A member's cache has
ceil(ceil(Cmax / 64) / D) pages (`k31_dsa_cache_bytes_dcp`); member j sees n_j(p) = its owned positions in
0 .. min(p, Cmax - 1) (a prefix of its local indices; `dsa_nloc`). D = 1, j = 0 is the plain layout: every DCP call
then equals its k31.h counterpart bit for bit (tested), and the plain kernels run through the same code with D = 1.

**API** (C linkage, includes k31.h; all graph-capturable, positions from `*d_pos`, grids independent of Cmax):

```c
size_t k31_dsa_cache_bytes_dcp(Cmax, D);            size_t k31_dsa_workspace_bytes_dcp(M, Cmax, D);
int k31_dsa_key_store_dcp (p, a, lda, M, cache, d_pos, Cmax, D, j, stream);                      // any M
int k31_dsa_key_append_dcp(p, x, ldx, M, cache, d_pos, Cmax, D, j, gates, ws, d_sync, stream);   // M <= 16
int k31_dsa_select_local  (qbuf, M, cache, d_pos, Cmax, D, j, cand_pos, cand_key, cand_count, ws, stream);  // M <= 16
int k31_dsa_select_merge  (cand_pos, cand_key, cand_count, D, M, sel, count, d_pos, ws, stream);           // any M
int k31_dsa_select_merge_ld(cand_pos, cand_key, cand_count, D, M, ld_rows, sel, count, d_pos, ws, stream);
int k31_dsa_sel_local     (sel, count, M, sel_ld, D, j, sel_local, count_local, stream);                   // any M
```

- Stores: identical key bits to `k31_dsa_key_store` / `_append` (same epilogue `dsa_key_finish`); a row is written only
  if j owns its page, at its local index; rows at or beyond Cmax are skipped. `_append_dcp` computes the gates of every
  row (all members need every row's query).
- `k31_dsa_select_local`: per row m (pm = *d_pos + m) the exact top-2048 of the scores of j's positions 0 .. pm, order
  key = `dsa_key32(score)` descending (-0 = +0), then position ascending; output `cand_pos [M][2048]` **global**
  positions in **ascending** order, `cand_key [M][2048]` their keys, `cand_count [M]`; slots >= count: -1 / 0. A row
  with min(pm + 1, Cmax) > 2048 (sparse for `k31_dsa_select`) is scored even if j sees <= 2048 positions (then all of
  them with real keys, count n_j); a dense row gets j's positions with key 0 (the merge ignores them). The scores are
  those of `k31_dsa_select` bit for bit (same kernel; readable at `ws + K31_DSA_WS_SCORES`, row stride = local
  capacity, by local index). Inside, histograms / candidates / block offsets work on LOCAL indices (the selection
  kernels are unchanged apart from the row length n_j); only the emit converts to global positions.
- `k31_dsa_select_merge(_ld)`: input member-major, member k's row r at `(k * ld_rows + r) * 2048`, its count at
  `k * ld_rows + r` (`_merge` = `ld_rows = M`); output exactly `k31_dsa_select`'s `sel [M][2048]` / `count [M]`. Rows with
  pm + 1 <= 2048: 0 .. pm, count pm + 1 (candidate slots read but unused: they must be allocated). Requires each
  member's list ascending and the members' positions disjoint (as select_local writes them). Any M (one block a row).
- `k31_dsa_sel_local`: the entries of `sel [M][sel_ld]` (first count[m]) owned by j as local indices, ascending,
  `sel_local [M][2048]` (stride 2048), `count_local [M]`, -1 padding. Any M (8200 tested), sel_ld >= 2048, % 4 == 0.
- Workspace: select_local needs `k31_dsa_workspace_bytes_dcp(16, Cmax, D)` = the plain workspace of the local capacity
  <= `k31_dsa_workspace_bytes(16, Cmax)` (so the engine's existing workspace is enough); merge and sel_local need none
  (ws may be NULL). Nothing is kept between calls; calls sharing a workspace must be ordered.
- No PDL triggers anywhere (dependent kernels can read sel / count after a normal kernel boundary).

**Exactness.** The global top-2048 is contained in the union of the local top-2048 lists (an element of the global
top-2048 owned by j has fewer than 2048 elements of j's set before it), and the merge applies the same total order
(key, then global position) to the union, so merge(select_local of all members) == k31_dsa_select bit for bit.

**Kernels.**
- select_local = the 4 launches of k31_dsa_select with (ld, own) arguments: `dsa_score_kernel` (key groups of the local
  shard up to n_j of the last row; rows below 2048 global positions unscored as today), `dsa_hist_kernel` /
  `dsa_cand_kernel` (row length n_j), `dsa_emit_local_kernel` (same emit; writes global position + key). Grids,
  barrier rules and clamps of "K3 selection" apply unchanged.
- merge (`dsa_merge_kernel_D`, D = 1/2/4/8 variants), one block of 1024 threads per row, the row's D x 2048 slots in
  registers (2D per thread, a warp inside one member):
  1. n = sum of the counts; n <= 2048: everything selected.
  2. lo = the largest of the smallest keys of the full lists (a full list has 2048 keys >= its smallest key, so no
     smaller key can be in the top-2048), hi = the largest key.
  3. histogram levels of 4096 bins over [lo, hi] (bin width 2^s, s = bit length of hi - lo - 12; <= 3 levels) until
     the bin that holds the 2048-th element has <= 512 elements (or s = 0). Keys above it are selected.
  4. one pass over the slots appends the selected positions to S and the cut bin's (key, position) to U in shared
     memory (one atomic per warp); U is ranked all against all, its best `need` join S. More than 512 equal keys
     (s = 0): the tie cut of `dsa_cand_kernel` (two 12-bit levels over the inverted position) instead.
  5. output order: counting sort of S on p >> sh (4096 buckets of 2^sh positions, sh = bit length of pm - 12), then
     each position's rank inside its bucket.
  Barriers: every shared-memory write that other threads read is followed by `__syncthreads()` on every path (all
  branches depend only on block-uniform values); `DSA_STAGGER` points at all of them; `-DDSA_TEST_DROP_MERGE_BARRIER`
  removes the one between the bucket scatter and the ranks (fault injection).
- sel_local: one 256-thread block per row, 8 entries a thread, block prefix sum keeps the order.

**Tests** (`tests/dsa/run_dsa_dcp.sh`; real layer-3 data of the suite, 131072 positions; all bitwise; 2026-11-14 node-5):
`test_dsa_dcp`: 58/58 PASS, also with `-DDSA_SB=8` and with the warps staggered (`-DDSA_TEST_DELAY=+-300`).
- (S1) key_store_dcp of all 131072 positions in 10 configurations (D 1/2/4/8 at Cmax 131072, D 2/4/8 at 262144 /
  524288 / 1048576 and at 100001), every member: 0 of 1,217,507 owned keys differ from the plain cache, 0 other bytes
  written, the D = 1 shard == the plain cache byte for byte.
- (S2) key_append_dcp, 8 runs of 64 positions in calls of M = 1, 4, 16 (gates): 0 of 2048 owned keys differ from
  `k31_dsa_key_append`, nothing else written, gates identical in 120 of 120 calls; Cmax cut (Cmax 70, rows 60..75).
- (L) 139 calls (M = 16, 11, 5, 3, 1; positions 0, 63, 64, 127, 2046 .. 2049, 64 D boundaries +-1, the positions where
  a member's local count is 2047 / 2048 / 2049, 131071 = Cmax - 1, random) x 7 configurations: select_local of every
  member == the CPU top-2048 of its positions of the plain select's scores (positions, keys, counts, padding), its
  15.2 M local scores == the plain scores (bits), merge == `k31_dsa_select` (sel + count) in 515 of 515 rows each;
  Cmax 100001 (not a multiple of 64, rows up to and beyond Cmax - 1): 81 of 81 rows for D 2 / 4 / 8.
- (A) 9 adversarial caches x D (71 rows each): all keys equal, 13 distinct keys, +0 / -0 / negative scores, low-bit
  near-ties (one key, scales 0 .. 4095 ulps apart), member 0's pages high (+ / -: the whole top-2048 on one member in
  5 .. 49 rows), high-scoring keys at future positions (causality), two members' pages equal: all 0 differences.
- (M) merge on synthetic lists: D 1/2/4/8 x 12 distributions (full 32-bit / tiny / 2^20 key ranges, 3 values, all
  equal, many low-bit ties, two far clusters, extremes 0 / 1 / 2^32-2 / 2^32-1, one member above all, partial lists
  with counts 0 / 2047 / random, totals below 2048, dense rows), `merge_ld` with a member stride of 40 rows, and D 8
  with 3000 rows in one call: 0 of 3768 rows differ from the CPU merge.
- (F) sel_local on 941 selections x every member of D 1/2/4/8 (14115 rows) == CPU filter, the members' counts add up
  to the selection's count; M = 8200 in one call with sel_ld 2052.
- (G) one captured graph (4 members' select_local + merge, M 4) replayed at 8184, 65532, 2046, 2044, 255, 131068 on a
  dirty workspace == `k31_dsa_select`.
- (W) the engine prefill pattern (32 groups of 16 rows back to back on one stream, the workspace overwritten before
  every call with 0xFF / random / previous / 0x7F, 8 passes), D 2 / 4 / 8, one-block local rows (local counts 2112 ..
  2368) and multi-block rows: 0 differences to clean calls; `merge_ld` of the members' row blocks == `k31_dsa_select`.
- Fault injection: without the merge's barrier between the bucket scatter and the ranks 52 of 58 checks fail (with and
  without the stagger), without the one-block barrier of `dsa_cand_kernel` (staggered) 47 checks fail (e.g. (W): 7742 of 8192 one-block member rows differ); no CUDA error in any injection run.
The plain suite `run_dsa.sh` passes unchanged (25/25, variant 25/25, stagger both orders, injection detected).

`test_dsa_dcp_big` (large positions; `make dsa-dcp-big`, a phase of `run_dsa_dcp.sh`; ~1.5 GB GPU memory), 34/34 PASS
(2026-11-14, node-5). Cmax 1048576, 786432 and 524289 (not a multiple of 64), D 8 and 4. Keys: pseudo-random a rows
through the real key epilogue; caches (r) as stored, (p) + 20 planted high-score keys for the query Q* (at 7, 1000,
65537, 131071 / 131072, 262143 / 262144, 524286 .. 524288, 786431 / 786432, 1048575, ...: far before the rows and
beyond them), (t) + 3000 equal high keys spread over the capacity (tie cut at large positions).
- (S) key_store_dcp of every row (and 128 rows beyond Cmax): 2,097,152 / 1,572,864 / 1,048,578 owned keys == the plain
  cache, nothing else written; (P) key_append_dcp (M 1 / 4 / 16 + gates) at bases 524256, 786400 and Cmax - 32 (half
  beyond Cmax) == k31_dsa_key_append, gates identical.
- (Q) 22 calls per capacity (M 16 at 2040, 131064, 524272, 524280, 524288, 786416, 786424, 900000, Cmax - 32, - 16,
  - 8 (rows beyond Cmax); M 1 at 524287, 524288, 524289, 786431, 786432, 655360, 1000000, Cmax - 2, Cmax - 1; M 5 at
  Cmax - 13; those that fit): the plain k31_dsa_select at Cmax 1M itself == the CPU selection of its scores, 35308 sampled
  scores == the CPU tensor-core model; local lists == CPU (positions, keys, counts), 129 M local scores == the plain
  ones (1M), merge == k31_dsa_select in 190 / 156 / 105 rows for each D and cache, every planted key at or before the
  row selected (2548 / 1748 / 803), none after it; sel_local == CPU filter, largest local index 131071 < 131072 (D 8,
  1M), 262143 < 262144 (D 4).
- (W) the last 128 rows of a 1M prefill (1048448 .. 1048575) in 16-row groups back to back on a dirty workspace,
  merge_ld with ld_rows 128 == k31_dsa_select.
Limits of the module: Cmax <= 2^24 (select; the tie histograms use 24-bit positions); merge positions must be < 2^24;
nothing else depends on the size of a position.

**Integration notes (host, engine-int).**
- Per layer and member: one shard `k31_dsa_cache_bytes_dcp(Cmax, D)` (1M with D 8: 17.3 MB, as 131072 today); every
  rank computes every row's key (as today), the _dcp stores keep the owned rows. The workspace of today
  (`k31_dsa_workspace_bytes(16, Cmax)` per stream, global Cmax) is enough for select_local; merge / sel_local need none.
- Decode (M <= 16): K1 `_append_dcp` + gates, K2 for all rows, `select_local` -> all-gather in the group of
  cand_pos + cand_key (`[M][2048]` x 2 x 4 B = 16 KB a row) and cand_count -> member-major `[D][M][2048]` / `[D][M]`
  -> `k31_dsa_select_merge` on every member (identical result) -> `k31_dsa_sel_local` for the member's attention.
- Prefill: rows split over members; for a 16-row group of a member's block of R rows, `k31_dsa_select_merge_ld(cand +
  g * 16 * 2048, ..., ld_rows = R)` with d_pos = the group's first position (16-row groups and any M work).
- A member's list must arrive in the order written (ascending positions); counts bound the valid slots (never -1 or
  key 0: keys of real scores can be 0 and negative scores have small keys).
- Dense rows (pm + 1 <= 2048) need allocated candidate slots (contents unused). No PDL triggers in these kernels.

**Timing** (node-5, 2026-11-14, `bench_dsa_dcp`: CUDA graph of 24 layers, fastest of 12 launches, us per layer;
cold = own key cache / candidate buffers per layer, warm = one; rows at the end of the context; the local shard holds
the 131072 real keys as its local positions). By launch: scores + histogram + candidates + emit = total.

| | M = 1 cold / warm | M = 4 cold / warm | M = 16 cold / warm |
|---|---|---|---|
| `k31_dsa_select`, 131072 positions | 92.6 / 37.2 | 103.3 / 61.5 | 175.0 / 174.4 |
| `select_local` D 2, Cmax 262144 (local 131072) | 93.2 / 37.9 | 103.8 / 61.8 | 176.8 / 176.1 |
| `select_local` D 4, Cmax 524288 (local 131072) | 93.2 / 37.9 | 105.1 / 61.9 | 176.9 / 175.8 |
| `select_local` D 8, Cmax 1048576 (local 131072) | 94.1 / 38.0 | 104.5 / 62.0 | 177.0 / 175.6 |
| `select_local` D 8, Cmax 131072 (local 16384) | 27.8 / 20.2 | 31.9 / 26.6 | 51.6 / 49.3 |

The local select costs what the plain select costs for the same number of local positions (+0.5 .. 2 us in the emit:
global positions + keys); the scores of a 1M context with D 8 cost what 131072 cost today. (Warm M = 1 varies run to
run: 15.5 / 18.7 us of scores for the same graph in two runs; the rows of one run are comparable.)

`k31_dsa_select_merge` on the real candidates of the 16 rows at 131056 .. 131071 (select_local of every member on the
shards of the 131072-position cache; M 256 = those rows 16 times), cold / warm:

| | M = 1 | M = 16 | M = 256 |
|---|---|---|---|
| D 2 (4096 candidates a row) | 8.1 / 8.1 | 13.2 / 13.2 | 63.9 / 54.3 |
| D 4 (8192) | 9.5 / 9.5 | 15.9 / 14.3 | 93.5 / 63.5 |
| D 8 (16384) | 13.0 / 12.9 | 35.8 / 20.9 | 317.5 / 312.1 |

The same with the low 8 key bits replaced by a hash of the position (the test data's keys repeat exactly, e.g. 2861
equal keys at the cut of one row): within 0.3 us, D 8 M 16 33.7 / 18.5. Where the time goes (D 8 / D 2, M 1, phases
timed by early exits whose output depends on the phase's results, `-DDSA_BENCH_FLAGS=-DDSA_MG_STOP=1..5`): launch +
loading the candidates 3.2 / 1.6 us, min / max 0.8 / 0.7, histogram level(s) 2.4 / 1.2, tie cut 0.6 / 0.4, the
compaction to S / U + the rank of U 3.7 / 2.0, the bucket sort 2.2 / 2.2. A barrier in a 1024-thread block costs 64 - 100 ns
(micro-benchmark in the bench), a graph node 0.7 us; the merge is a chain of ~15 block-wide dependent steps, not bound
by its arithmetic. M = 256 is the candidate read (128 KB a row from DRAM: 1.2 us a row for D 8). Earlier designs:
compaction + one binary search per member for the order 25.8 us (shared-memory bank conflicts), histogram levels down to
64 elements + passes over the register slots 13.5 us (D 8 M 1). Possible next step for decode: a cluster of D blocks
per row (one member each, DSMEM histograms) to spread the load and the passes over D SMs.

`k31_dsa_sel_local` (D 8): M 1 2.2 us, M 16 3.1 us, M 2048 136 us. `k31_dsa_key_store_dcp` 2048 rows 2.3 us
(plain 2.5). Plain suite timings after the change (test_dsa / bench_dsa, same run): K3 131072 positions 94.5 / 106.0 /
177.9 us (M 1 / 4 / 16, graph), by launch cold 93.2 / 104.6 / 175.6: unchanged within the run-to-run spread.

**Open (DCP).** The merge for decode is a chain of ~15 block-wide steps on one SM (8 / 9.5 / 13 us for D 2 / 4 / 8,
24 layers: 0.2 - 0.3 ms a token); a cluster variant could spread it over D SMs. The prefill merge reads 16 KB of
candidates per row and member (D 8: 1.2 us a row, DRAM-bound); fewer candidates need a threshold exchange,
not a smaller local K. `dsa_merge_kernel_8` spills 24 - 40 B at the 64-register cap of 1024
threads. The test data repeats keys exactly (identical tokens), so ties at the cut are far more common than in a real
forward; both cases are timed above.
