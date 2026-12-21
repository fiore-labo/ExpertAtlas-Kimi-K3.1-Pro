# kernels/mla — MLA dense causal attention (module A3)

Own code. Reference read: HF `KimiMLAAttention` / `eager_attention_forward`
(`modeling_kimi_linear.py`), TensorFold `prefill_attention.cu` and GLM-5.3 `native_ops.cu`
(read only, see "vs TensorFold").

## What it computes

One TP8 rank = 12 of the 96 heads, ONE sequence. The engine has already done the projections
(q_a -> q_a_layernorm -> q_b; kv_a_proj_with_mqa -> kv_a_layernorm(512 latent) -> kv_b; K3.1 has `mla_use_nope`, so
the 64 "rope" channels are NOT rotated). T new query rows sit at positions `C-T .. C-1` of a cache of C positions
(`1 <= T <= C`; prefill T = C, decode T = 1, continuation 1 < T < C):

```
for every head h < 12, row t < T (position p_t = C - T + t):
    s[j]   = (q[t,h,:] . k[j,h,:]) * 192^-0.5               j = 0 .. p_t   (fp32 scores from bf16 operands)
    w[j]   = bf16( 2^(s[j] log2e - m) ),  m = running max   (online softmax, fp32 statistics)
    out[t, h*128 + d] = bf16( sum_j w[j] v[j,h,d] / sum_j w[j] )
```

- q head = `[q_nope 128 | q_tail 64]` (the q_b_proj output layout), k head = `[k_nope 128 | tail 64]` where the tail
  is kv_a's 64 "rope" columns, the same for all heads; v head = 128.
- The probabilities enter the P.V tensor-core product as bf16 (as the HF eager path does with `probs.to(bf16)`); the
  normalizer is the sum of exactly those bf16 weights, so every output is a convex combination of v rows.
- Output is head-major `[T, 12*128]` = the `o_proj` input (`attn_output.reshape(b, T, -1)`); the output gate
  `attn * sigmoid(g_proj(x))` is NOT part of this kernel (host/hk.cu has it).
- Accuracy vs a torch fp32 reference: NRMSE 1.6-1.9e-3, max abs error <= 8.2e-3 on |out| <= 3.8 (the bf16 rounding of
  the output alone gives NRMSE ~1.1e-3). The HF eager reference itself rounds the scores to bf16 before the softmax,
  so this kernel is closer to exact attention than the reference is.

## API (include/k31.h, MLA section)

```c
int    k31_mla_attention(int T, int C, const bf16* q, const bf16* k, const bf16* v, bf16* out, void* ws, cudaStream_t);
size_t k31_mla_workspace_bytes(int T, int C);
int    k31_mla_attention_ex(const k31_mla_args* a, int T, int C, void* ws, cudaStream_t);
```

- `k31_mla_attention`: packed layouts `q [T][12][192]`, `k [C][12][192]`, `v [C][12][128]`, `out [T][1536]`.
- `k31_mla_attention_ex`: every operand with its own row stride and head stride (elements, multiples of 8; base
  pointers 16-byte aligned; `out_ld` even). The key is read in two pieces, `kn` (128 nope dims) and `kt` (64 tail dims);
  `kt_hs = 0` means one tail row shared by all heads. This lets the engine attend straight from the projection
  outputs, with no expanded-key buffer and 18% fewer bytes per decode step:

  | operand | pointer | ld | hs |
  |---|---|---|---|
  | q | q_b out `[T, 2304]` | 2304 | 192 |
  | kn | kv_b out `[C, 3072]` (per head `[k_nope 128 | v 128]`) | 3072 | 256 |
  | v | kv_b out + 128 | 3072 | 256 |
  | kt | kv_a out `[C, 576]` + 512 (the 64 tail columns) | 576 | 0 |
  | out | `[T, 1536]` | 1536 | (128 per head) |

- Workspace: `k31_mla_workspace_bytes(T, C)` bytes, 256-byte aligned, is enough for EVERY call with `T' <= T` and
  `C' <= C`, so the engine allocates once with `k31_mla_workspace_bytes(2048, 2048)` (1.6 MB). Only the split-KV path
  (T <= 16) uses it. Returns `K31_ERR_ARG` for bad shapes / alignment or a missing workspace when one is needed.
- Never allocates, never synchronizes; launches 1 kernel (prefill path, or split path with one split) or 2.

## Kernels and dispatch

Both kernels use `mma.sync.m16n8k16` (bf16 in, fp32 accumulate), `ldmatrix` (`.trans` for V) from shared-memory
tiles of 64 keys with a 16-byte row pad (row strides 400 B / 272 B: conflict-free ldmatrix, no swizzle arithmetic),
and `cp.async` 16-byte copies with zero fill past C. Scores are kept in the log2 domain (`s * scale * log2e`,
`exp2f`); masking is applied only on tiles that cross the causal diagonal or C.

| T | kernel | grid | work per block |
|---|---|---|---|
| T > 16 | `mla_prefill_kernel` | `ceil(T/64) * 12` blocks of 128 threads, heads fastest, heaviest (last) query tile first | 64 query rows (16 per warp, Q A-fragments in registers, 48 regs) over all causal 64-key tiles; V(j) loads during Q.K^T(j), K(j+1) during P.V(j); 43 KB smem, 2 blocks/SM |
| T <= 16 | `mla_split_kernel` (+ `mla_combine_kernel`) | `(12, nsplit, ceil(T/16))`, nsplit ~ 192 / (12 groups) (16 for decode at C = 2048) | 16 query rows (padded) x a range of 64-key tiles; warp w owns keys 16w..16w+15 of each tile; 4 warp partials merged in smem; fp32 partial (m, l, o) to the workspace; the combine merges splits (one block per row and head) |

The threshold 16 comes from the dispatch study below (`k31_mla_split_max_t`, a test-only knob, like
`k31_mla_split_target`).

## Performance (node-7, GB10, CUDA 13.0; `make mla-run`)

"cold" rotates 10 K/V buffer sets (157 MB, far beyond the 24 MiB L2) as decode sees them; "hot" reuses one set.

Times are per call; graph = calls captured in a CUDA graph (GPU time, as the engine's graphs will see it),
stream = back-to-back launches (includes ~3 us host launch cost per kernel on the GB10 ARM host). TFLOP/s counts
exact causal work (2 * 12 * 320 per query-key pair); GB/s = K/V bytes / time.

| case | path | graph us cold | graph us hot | TFLOP/s cold | GB/s cold |
|---|---|---|---|---|---|
| prefill T = C = 2048 | prefill | 297 - 306 | 283 | 52.6 - 54.2 | - |
| prefill T = C = 2048, `_ex` kt_hs = 0 | prefill | 290 | - | 55.5 | - |
| prefill T = C = 512 | prefill | 38.5 | 32 - 33 | 26.2 | - |
| T = 300, C = 2048 | prefill | 116 | 111 | 37.7 | - |
| T = 100, C = 1124 | prefill | 61 | 44 | 13.5 | - |
| T = 64, C = 2048 | prefill | 105 - 107 | 77 | 9.4 | 148 |
| T = 16, C = 2048 | split | 87 - 90 | 26 - 28 | - | 175 - 180 |
| T = 4, C = 2048 | split | 84 - 85 | 21 | - | 185 |
| **decode T = 1, C = 2048** | split | **84 - 86** | 19.6 | - | 182 - 188 |
| decode T = 1, C = 2048, `_ex` kt_hs = 0 | split | **71** | - | - | 181 (12.8 MB) |
| decode T = 1, C = 513 | split | 26 - 27 | 10 | - | 147 - 150 |
| decode T = 1, C = 2 | split | 3.2 | 3.2 | - | - |

Ranges are over three runs (run-to-run noise is about +-3-5 %). Prefill reaches 50 % of the measured 107.5 TFLOP/s
mma peak. Cold decode reaches 75 % of the 243 GB/s plain-load DRAM read rate (M0), and the hot (L2-resident)
decode takes 20 us.

Dispatch study (cold, graph us, C = 2048; `k31_mla_split_max_t`):

| T | 4 | 16 | 32 | 64 | 100 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| split kernel | 86 - 92 | 89 | 105 - 108 | 121 - 124 | 151 - 153 | 154 - 158 | 230 - 232 | 410 - 414 |
| prefill kernel | 106 - 121 | 101 - 103 | 101 - 103 | 102 - 111 | 108 - 110 | 103 - 109 | 111 - 113 | 124 - 130 |

So T <= 16 takes the split kernel. The split target hardly matters for T = 1 (96..768 blocks: 84-89 us); 192 is
best for T = 16 (86-89 us, against 93 us at 384), and halves the workspace to 1.6 MB.
Registers (`make mla-ptxas`): prefill 198, split 184, combine 40; 0 spills; 43,008 B static shared memory.

## Tests

```
python3 tests/mla/gen_golden.py      # in the fleet image; writes /w/engine_golden/mla (raw bf16/fp32 + cases.txt)
make mla-test && make mla-run        # MLA_ARGS=--no-perf for correctness only
python3 tests/mla/gen_golden_idx.py  # indexed path: 131072-row cache, 22 cases -> /w/engine_golden/mla/idx (0.2 GB)
make mla-idx-run                     # indexed decode / prefill: goldens, identity vs dense, graph replays, timing
make mla-abs-run                     # absorbed dense decode; K31_MLA_DUMP=dir / K31_MLA_CMP=dir: bitwise regression
tests/mla/a3dock.sh '<cmd>'          # sync to node-7:~/expertatlas/kimi31/engine-a3 and run <cmd> in the fleet image
make mla-ptxas                       # register / spill report (prefill 198 regs, split 184 regs, 0 spills)
make build/tests/mla/test_mla_bulk   # variants: MLA_BULK=1 (bulk row copies), test_mla_nohint / MLA_L2HINT=1,
                                     # test_mla_w8 (MLA_PF_WARPS=8); each runs the full test + timing
```

Golden: one synthetic MLA-structured cache (k_nope per head, ONE 64-dim tail shared by all heads, v per head; heads
0..5 flat softmax, heads 6..11 peaky with a strong tail term), reference = torch fp32 (TF32 off) causal softmax
attention. Cases: prefill T = C in {1, 17, 512, 2048}; decode T = 1 with C in {2, 513, 2048}; continuation T = 4 at
C = 1000; plus T = 16/C = 1024, 64/2048, 65/2048, 100/1124, 300/2048 (non-aligned causal offsets, multi-tile splits).
Each case runs four ways: default dispatch, `k31_mla_attention_ex` straight from kv_b/kv_a buffers with `kt_hs = 0`
and `out_ld = 1600`, everything through the prefill kernel, everything (T <= 512) through the split kernel. Pass:
NRMSE <= 4e-3, max abs <= 1.5e-2, no non-finite values (an unwritten output is NaN-poisoned). Plus argument checks.

## vs TensorFold

References read (not copied): TensorFold `prefill_attention.cu`
(`pattn_kernel<128, 8, 8, 8>`, Nemotron GQA prefill) and `glm53/native_ops.cu` (GLM-5.3 absorbed-MLA decode
`attn_body`, `merge_lse`, RMSNorm, top-k). Its kernel cannot run our shapes (template for head dim 128 with 8 query
heads per KV head), so the comparison is by design and by efficiency on GB10 (48 SMs, 107.5 TFLOP/s bf16 mma,
268 GB/s DRAM read with TMA bulk / 243 GB/s with ld.nc.v4, both from M0).

Adopted:
- FlashAttention-2 structure on `mma.sync.m16n8k16` with `ldmatrix` (`.trans` for V), the score C-fragments reused
  in registers as the P A-fragments, online softmax in the exp2 domain, causal tile skipping
  (`tiles = last position / 64 + 1`).
- Query A-fragments loaded straight from global memory into registers, overlapped with the first key tile (TF's
  QREG path for D <= 128). We keep them in registers at D = 192 too: 48 registers, 198 regs/thread, 0 spills.
- Split-KV partials (log2 max, weight sum, unnormalized o, fp32) merged by a second kernel with empty-split guards
  (TF's `merge_lse`).

Done differently, and why:
- Reuse from query rows, not heads: MLA's expanded K/V is per head, so TF's head grouping (one KV tile staged for 8
  query heads) does not apply. A prefill block takes 64 query rows of one head. The 8-warp / 128-row variant was
  slower: 331 vs 299 us for T = 2048.
- 16-byte row padding instead of TF's XOR swizzle. Both are conflict-free for `ldmatrix`; padding keeps the addressing
  of the 24-chunk (192-dim) rows trivial. 43 KB per block gives 2 blocks per SM, versus TF's 96 KB 8-slot ring at
  1 block per SM. K(j+1) loads during P.V(j) and V(j) during Q.K^T(j).
- Heaviest-first causal order and a head-fastest grid. TF launches row tiles in ascending order, so the heaviest
  tiles run last (tail effect). Head-fastest order makes adjacent blocks read the same key rows, which helps DRAM
  locality: decode went from 96 to 87 us with this and the combine fix.
- Masks only the tiles that cross the diagonal or C. TF compares every score of every tile.
- The normalizer sums the bf16-rounded weights actually used in P.V, so each output is an exact convex combination.
  TF reproduces Triton bit for bit instead (ex2.approx, div.full, fixed butterflies). The HF eager reference itself
  rounds the scores to bf16, so it cannot be matched bit for bit; we target exact attention within bf16 noise
  (NRMSE 1.7e-3 vs fp32, at the bf16 output-rounding floor).
- Decode: TF's GLM-5.3 path is absorbed MLA over an FP8 latent cache. Our engine expands K/V (stage-1 decision), so
  decode is a split-KV over 12 independent heads. The `_ex` form reads the kv_b / kv_a outputs directly (shared tail,
  `kt_hs = 0`), with no expand pass and 18% fewer bytes.
- Tried and rejected: TMA bulk row copies (`cp.async.bulk` of one 384-B key row / 256-B value row, mbarrier
  completion, `-DMLA_BULK=1`). It needs ~128 instead of 2560 copy instructions per tile, but measured worse: prefill
  T = 2048 535 vs 306 us, decode 81.7 vs 85.6 us (expanded) and 91 vs 73 us (`_ex`, two copies per key row). The
  copy engine needs much larger transfers than one cache row.

Numbers (cold L2, CUDA graph): prefill T = 2048 at 53-54 TFLOP/s (50 % of the mma peak). The bulk-copy
variant reached 30 TFLOP/s and the 8-warp variant 48.7. Decode T = 1, C = 2048 takes 84-86 us (71 us with `_ex`),
at 75 % of the plain-load DRAM rate. The absorbed-MLA layout TF uses would cut that traffic about 6x (see
Limitations).


Absorbed decode vs TF's GLM-5.3 path (`attn_body`, `tf_glm53_n_absorb` / `tf_glm53_n_expand`, `merge_lse`):
- Same design idea: heads (and here also the new rows) are the MMA rows over a key tile that all of them share. Warps
  split the keys for the scores and the latent columns for the output, splits are merged by log-sum-exp, and q / o
  go through separate absorb / expand steps (TF: 192-dim nope with RoPE, 16 latent blocks; ours: 128-dim nope, no
  RoPE, 8 blocks).
- Different:
  - Our cache is bf16. TF uses FP8 e4m3 with a per-row scale, or FP4. Stage 1 keeps the reference's numerics;
    an FP8 latent would halve the 2.4 MB per call.
  - Our cache is plain row-major `[C][576]`. TF's 656-byte rows carry a scale and a byte-permuted FP4 layout.
  - We prefetch through the TMA L2 engine in the order data is needed, use PDL with late triggers, and have a
    T = 1 kernel that fuses the merge with the v projection. TF launches the merge and the expand separately.
  - We are not bit-exact with Triton (not a goal).
- Numbers: TF's kernels target GLM-5.3 shapes (64+ heads per rank, FP8), so no direct run.
## Absorbed decode over a latent cache (T <= 16, CUDA-graph safe) — `kernels/mla/mla_absorbed.cu`

Stage 2: the decode / verify step becomes one CUDA graph, so no kernel argument may depend on the position, and the
expanded per-head K/V cache (15.7 MB of reads per MLA call, 377 MB of memory) is replaced by the 576-wide latent.

**Cache** (per MLA layer and rank): `lat [Cmax][576]` bf16, row p = `[ kv_a_layernorm(kv_a[p, 0:512]) | kv_a[p, 512:576] ]`
(2.36 MB at Cmax 2048, 57 MB for the 24 MLA layers instead of 377 MB). `k31_mla_cache_append(kva, M, w, 1e-6, d_pos,
lat, Cmax)` writes rows `*d_pos .. *d_pos + M - 1` from the kv_a output, with the KimiRMSNorm op order
`bf16(w * bf16(x * rsqrt(mean(x^2) + eps)))`, fp32 statistics (bit-exact vs torch on the test data: 0 of 1,048,576
values differ). It is a plain launch: the decode kernels rely on it having completed before they start.

**Math** (`k31_mla_decode_absorbed`, C = `*d_pos + T`, row t at position C-T+t, per head h; W_kb[h] = kv_b rows
[256h, 256h+128), W_vb[h] = rows [256h+128, 256h+256) of the TP8 slice `kv_b_proj.weight [3072][512]`):

```
q_lat[t,h,c]  = bf16( sum_{i<128} q_nope[t,h,i] W_kb[h][i][c] )                         c < 512     (rounding 1)
s[t,h,p]      = ( q_lat[t,h] . lat[p][0:512] + q_tail[t,h] . lat[p][512:576] ) * 192^-0.5   p <= C-T+t  (fp32 mma)
w             = bf16( 2^(s log2e - m) )  per 64-key split,  l = sum of those bf16 weights                 (rounding 2)
o_lat[t,h,c]  = sum_splits 2^(m_s - M) (sum_p w lat[p][c]) / sum_splits 2^(m_s - M) l_s     fp32
out[t, h*128+d] = bf16( sum_c W_vb[h][d][c] o_lat[t,h,c] )                                  fp32 dots  (rounding 3)
```

Compared with the HF reference (which rounds k_nope and v to bf16 after kv_b and its scores to bf16), this rounds q_lat
(1) instead of k_nope and never rounds v; the error vs exact fp32 attention is the same bf16 level or smaller
(NRMSE 1.7-2.8e-3 absorbed vs 2.4-3.2e-3 for the expanded path built from the same cache).

**Kernels** (T = 1: 3 launches, T >= 2: 4; grids depend on T and Cmax only; blocks past C exit at once;
deterministic, no atomics). All use programmatic dependent launch: a kernel stages its independent inputs (weights,
latent keys) before `griddepcontrol.wait` and triggers its successor once its own inputs have landed (triggering at
kernel start let chains of waiting blocks race ahead and crowd the SMs: the merge then cost 9.5 instead of ~6 us).

| kernel | grid | work |
|---|---|---|
| 1 `mla_qabs_kernel` | (12, 8) x 128 | W_kb[h] slice [128 x 64] to smem in one cp.async burst, q_lat = q_nope . W_kb (fp32, i ascending), q_abs [T][12][576] bf16 (tail passes through); once its slice landed, L2-prefetches the cache rows [0, C) (DRAM order = order of need) |
| 2 `mla_lat_attn_kernel` | (Cmax/64, ceil(ceil(12T/16)/4)) x 128, 96 KB smem | MQA-style: the 12 T (row, head) pairs are the MMA rows and share one 64-key latent tile, loaded once per block and kept for up to 4 row groups of 16 (used as K over 576 dims and as V over 512 dims); warp w: scores of keys 16w..16w+15 (36 k-steps), one smem exchange for the row max, P (bf16) via smem, P.V for latent dims [128w, 128w+128); fp32 partials (m, l, o[512]) per 64-key split; L2-prefetches W_vb |
| 3+4 `mla_vproj_fused1_kernel` (T = 1) | (12, 4) x 256 | W_vb rows [32 x 512] to smem before the wait; each warp derives the split weights itself (lane = split, fixed butterflies), every thread merges 2 latent dims with all loads of a 32-split chunk in flight, then out = bf16(W_vb . o_lat) |
| 3 `mla_lat_combine_kernel` (T >= 2) | (12T, 4) x 128 | same split merge per row and 128 dims, no block barrier |
| 4 `mla_vproj_kernel` (T >= 2) | (12, 16) x 128 | W_vb[h] rows [8 x 512] to smem in one burst, out = W_vb . o_lat (fp32, 16 parts per row added by a fixed butterfly) |

Workspace `k31_mla_decode_workspace_bytes(Tmax, Cmax)` (0.8 MB for T = 1, 13.2 MB for T = 16 at Cmax 2048) serves every
T <= Tmax; call it once before any graph capture (it also sets kernel 2's 96 KB shared-memory attribute).
`k31_mla_decode_prefetch` stages the kv_b slice (3 MB) and the cache rows into L2 ahead of time (e.g. on a graph branch
during the previous layer's MoE).

**Prefill (T > 16), path (c):** append the M new rows, expand from the cache with ONE kv_b GEMM over the C rows
(`kvx [C][3072] = lat[0:C, 0:512] (ld 576) x kv_b^T`, bf16 out, fp32 accumulate: exactly the reference's kv_b output
for those rows) and call `k31_mla_attention_ex` with kn = kvx (3072, 256), v = kvx + 128 (3072, 256),
kt = lat + 512 (576, **kt_hs 0**), q = q_b out (2304, 192). Tested for T = C = 2048, T = 100 at C = 1124 and every decode
case: PASS (NRMSE 2.4-3.2e-3 vs exact fp32).

**Timing** (node-7, CUDA graph of 100 calls, minimum of 7 replays; the GPU was shared with the 8-rank engine run
`k31-run` on node-7, so absolute numbers carry its noise): | C = 2048 | T = 1 | T = 2 | T = 4 | T = 16 |
|---|---|---|---|---|
| **cold** (16 rotating cache + kv_b sets, 87 MB) | **30.0 - 30.7 us** | 40.0 | 45.3 - 45.9 | 116.7 - 117.4 |
| **hot** (cache + kv_b in L2, e.g. after `k31_mla_decode_prefetch`) | **15.5 - 15.6 us** | 26.5 | 33.6 - 33.8 | 111.6 - 112.2 |
| cold without the in-kernel L2 prefetch | 32.1 - 32.8 | 42.5 - 42.8 | 46.7 - 47.1 | 118.3 - 120.7 |
| cold / hot without PDL | 29.9 - 30.3 / 15.0 | 40.4 - 40.6 / 26.8 | 45.5 - 46.0 / 33.6 | 120 - 123 / 108 - 111 |
| in-chain hot: qabs / + attention / + merge+vproj | 3.0 / 9.4 / 15.5 | 3.1 / 12.9 / 20.3 / 26.5 | 4.2 / 17.9 / 26.0 / 33.7 | - |
| cache append (M = T rows) | 1.3 | 1.3 | 1.3 | 1.4 |

- **Reference point, T = 1 at C = 2048:** the expanded path read 15.7 MB per call in 85.6 us cold, plus the kv_b
  GEMM of the new row (3 MB). The absorbed step reads 5.4 MB: 2.4 MB cache plus the same 3 MB of kv_b weights, now
  as W_kb and W_vb. It takes 30 us cold (5.4 MB / 30 us = 180 GB/s; the DRAM floor at 243 GB/s is 22 us) and
  15.5 us when the data is already in L2.
- **T = 1 without the fused merge + v-projection kernel:** 36.2 cold / 21.3 hot.
- **T = 16:** 117 us, slower than the expanded split kernel (90 us). The 192 rows need 12 row groups, each
  re-reading the latent tile, and the fp32 partials are 12.6 MB. A 32-row block (8 warps, 32-key tiles) or several
  key tiles per block would cut both; it is a verify-only cost.
- **Cache memory:** 2.36 MB per layer instead of 15.7 MB.

### Host integration (host/fwd.cpp)

1. `eng_init`: per MLA layer `lat[L] = dalloc(Cmax * 576 * 2)` (zero it once) instead of `Kc/Vc`; one device int
   `d_pos` (position of the current step's first row); workspace = max(old, `k31_mla_decode_workspace_bytes(16, Cmax)`)
   (call it at init); for prefill one scratch `kvx [Cmax][3072]` bf16 (12.6 MB, shared by all layers).
2. `attention_mla(E, L, M)`: q path unchanged (q_a GEMM, `k31_rmsnorm` eps 1e-6, q_b GEMM -> `qm [M][2304]`);
   kv_a GEMM -> `kva [M][576]`; then `k31_mla_cache_append(kva, M, l->kva_norm, 1e-5f, d_pos, lat[L], Cmax, s)` (eps = config rms_norm_eps, 11-19)
   (replaces cudaMemcpy2DAsync + k31_rmsnorm + kv_b GEMM + hk_mla_split).
   - M <= 16: `k31_mla_decode_absorbed({q = qm, q_ld 2304, lat = lat[L], kvb_w = l->kvb, out = att, out_ld 1536,
     d_pos, Cmax}, M, ws, s)`.
   - M > 16: kv_b GEMM over cache rows [0, pos + M) with A = lat[L] (lda 576, K 512) into kvx, then
     `k31_mla_attention_ex(q = qm (2304, 192), kn = kvx (3072, 256), v = kvx + 128 (3072, 256), kt = lat[L] + 512
     (576, 0), out = att (1536))`, T = M, C = pos + M.
   - gate (`k31_mul_sigmoid`), o_proj, all-reduce: unchanged.
3. `d_pos` stays constant for all layers of a step; advance it by M once per step (an in-graph 1-thread kernel or a
   memcpy node), not between layers.
4. `l->kvb` is the TP8 slice `kv_b_proj.weight [3072][512]` exactly as loaded (rows 256h..256h+127 = k_nope of local
   head h, rows 256h+128..256h+255 = v); no re-layout.

## Indexed attention for long contexts (DSA selection) — `kernels/mla/mla_absorbed.cu`

K3.1's 24 MLA layers are DSA layers: a query row that sees more than 2048 positions attends only the 2048 positions
its indexer selects (`kernels/dsa`, another module); softmax over the selected set, everything else as in the absorbed
path (NoPE, scale 192^-0.5, V = the first 512 latent dims, then W_vb).
Rows that see <= 2048 positions keep the dense paths.

**Inputs** (`k31_mla_idx_args`): `q [T][2304]` (q_b out), the latent cache `lat [Ccap][576]` (any capacity; 131072
rows = 151 MB per layer), `kvb_w [3072][512]`, and per query row its selection `sel [T][sel_ld >= 2048]` int32
(distinct positions in slots `[0, count[t])`, ascending for DRAM locality) with `count [T]`. Slots past the count,
negative positions and positions >= Ccap are ignored; a row without valid slots gives zeros; a position named twice
is weighted twice. sel / count are device memory written earlier in the same graph: no host reads, grids depend on
T only, work is fixed (32 tiles of 64 keys per row whatever the context length), deterministic.

**Math** per row t and head h, S_t = the row's selected positions:

```
q_lat      = bf16( q_nope[t,h] . W_kb[h] )                                      (as the dense absorbed path)
s[p]       = ( q_lat . lat[p][0:512] + q_tail[t,h] . lat[p][512:576] ) * 192^-0.5        p in S_t   (fp32 mma)
w[p]       = bf16( 2^(s[p] log2e - m) ),  m = running max of the block                  (online softmax)
o_lat      = sum_{p in S_t} w[p] lat[p][0:512] / sum w[p]                                 fp32
out[t,h]   = bf16( W_vb[h] . o_lat )
```

**Entries**

| entry | kernels per call | structure |
|---|---|---|
| `k31_mla_decode_absorbed_idx`, T = 1..16 | q-absorb (the dense path's), `mla_idx_attn_kernel` grid (nsplit, T), merge + v-projection (the dense path's: fused for T = 1) | block (split, row): the row's 12 heads (16-row MMA tile, 4 padding rows) over `tps` key tiles; tile j = cache rows `sel[t][64j .. 64j+63]` gathered into shared memory by one bulk (TMA) copy of 1152 B per row, completion on an mbarrier; tiles of a block folded by an online softmax in registers; fp32 partials per split. Plan: T = 1: 32 blocks x 1 tile; T >= 2: about 48 blocks (T = 4: 11 splits x 3 tiles, T = 16: 3 x 11) |
| `k31_mla_prefill_absorbed_idx`, any T | per group of 96 rows: `mla_qabs_tc_kernel`, `mla_idx_attn_kernel` grid (1, rows), `mla_vproj_tc_kernel` | one block per row over all 32 tiles, no partials and no merge; q-absorb as a tensor-core GEMM (64 rows x 128 latent columns per block, W_kb slice in shared memory); o_lat leaves the attention as bf16 pairs hi = bf16(o), lo = bf16(o - hi), and the v projection is a tensor-core GEMM of W_vb with hi + lo (2^-18 relative error of o_lat: fp32 quality). Groups of 96 rows keep q_abs / o_lat in L2 |

Per tile the arithmetic is the dense latent kernel's, so with the identity selection (`sel[t] = 0 .. C-T+t`,
C <= 2048) the T = 1 result equals `k31_mla_decode_absorbed` **bit for bit** (and for any T when the test knob forces
one tile per block). With several tiles per block (T >= 2, prefill) the bf16 weights are rounded against another
running maximum: 8-19 % of the outputs then differ from the dense kernel's, NRMSE 0.7-1.2e-3, largest difference
<= 2 bf16 ulps of the largest output. Both orders are equally close to exact attention (NRMSE 2.1-3.2e-3 vs fp32, the
bf16-weight noise floor of every MLA path here).

Workspace `k31_mla_idx_workspace_bytes(Tmax)`: (1) 0.83 MB, (16) 1.8 MB, (2048) 3.7 MB; call once before graph capture.

**Timing** (node-7, GPU otherwise idle, cache of 131072 rows = 151 MB, CUDA graph of 96 calls, minimum of 5 replays;
"cold" rotates 48 selections and 16 kv_b copies, so every call gathers rows that are not in L2; us per call):

| T | random selection, cold | clustered selection, cold | clustered, hot | dense path at C = 2048, cold / hot |
|---|---|---|---|---|
| 1 | 31.8 | **31.6** | 16.3 | 30.2 / 15.7 |
| 2 | 48.7 | 40.4 | 25.3 | 39.8 / 26.5 |
| 4 | 66.2 | 44.7 | 32.2 | 45.2 / 33.6 |
| 8 | 111.0 | 63.8 | 54.1 | - |
| 16 | 201.0 | 101.4 | 91.0 | 117.9 / 111.3 |

- "random" = 2048 positions uniform over the 131072 for every row independently (no overlap between rows);
  "clustered" = a recent window of 384 plus runs of 8..96 around recency-skewed centers, a row keeping ~96 % of its
  predecessor's selection (16 neighbouring rows select about 3,650 distinct positions). The clustered model is synthetic:
  no real K3.1 indexer output existed when this was measured.
- T = 1 costs what the dense path costs at C = 2048 (cold stages: q-absorb 13.1, + attention 19.8, + merge and
  v projection 31.6 us), independent of the context length.
- Verify steps (T >= 2): every row gathers its own tiles. Overlapping neighbours already share the DRAM traffic
  through the L2 (T = 16: 101 us clustered vs 201 us without overlap), and with ~48 blocks folding 11 tiles each the
  indexed T = 16 step is faster than the dense one (118 us, 384 partials). A union gather (one key list for the 16
  rows, ownership masks) was not built: the dense kernel over 3,264 contiguous keys, its best case, takes 184 us.
- Gather by 16-byte `cp.async` instead of bulk row copies: T = 1 31.6 / 17.1 (cold / hot), T = 16 110.6 / 103.9.

Prefill, 2048 rows beyond position 2048 at C = 131072 (ms per call = per MLA layer and 2048-token chunk):

| selections | 128 x decode entry (16-row groups) | prefill entry | q-absorb / attention / v projection |
|---|---|---|---|
| clustered (4 % churn per row) | 12.2 | **6.5** | 0.31 / 5.95 / 0.28 |
| random, no overlap (4.8 GB of gathers, DRAM-bound) | 25.8 | 17.6 | 0.28 / 16.8 / 0.5 |
| every row the same | 12.2 | 6.3 | 0.29 / 5.7 / 0.3 |

For 24 MLA layers that is 157 ms per 2048-token chunk with clustered selections (3.0 % of today's 5.3 s chunk; the
16-row-group plan: 292 ms, 5.5 %) and 423 ms (8 %) in the no-overlap worst case. Where the 6.5 ms go, and what was
tried:
- Tile compute is 2.0 ms (146 GFLOP executed incl. the 4 padding rows, 73 TFLOP/s). Staging the gathered tiles from
  L2 into shared memory is about 3 ms (4.8 GB; staging-only runs gave 1.2-1.6 TB/s over all SMs). The rest is launch
  and loop overhead.
- Scalar q-absorb / v-projection kernels (the decode path's) cost 1.3 + 2.0 ms per 2048 rows; the tensor-core ones
  0.31 + 0.28 ms.
- Bulk row copies vs `cp.async`: 6.5 vs 7.9 ms. A lookahead L2 prefetch of the next tile costs more than it saves in
  prefill (5.9 vs 6.4 ms attention) and is used only in the decode entry.
- Rejected: a pipelined kernel (half tiles of 32 keys in two buffers, the next half arriving during the tensor work).
  Attention 6.5 ms against 5.9 ms: compute alone 2.7 ms, staging alone 3.8 ms, loop 0.6 ms, so only ~0.5 ms of the
  staging hid behind the tensor work on the same SM, and half tiles cost more compute. Removed.
- A union gather for G neighbouring rows (SGLang's remedy) is the only way to cut the staged bytes; it exists since
  2026-11-14 as an opt-in (`K31_MLA_UNION=G`): 3.4 ms instead of 6.5 for G = 4, see "Union gather of the indexed
  prefill" at the end of this file.

### Host integration (long contexts)

1. Caches: `mlat[L] [Ccache][576]` with Ccache up to 131072 (151 MB per layer, 3.6 GB for 24 layers per rank);
   `k31_mla_cache_append(..., Cmax = Ccache)` from token 0 as today.
2. Dense paths (rows that see <= 2048 positions): unchanged, with the dense capacity `Cdense = min(Ccache, 2048)` in
   `k31_mla_dec_args.Cmax`, `k31_mla_decode_workspace_bytes(16, Cdense)`, `k31_mla_workspace_bytes(Mmax, Cdense)` and the
   `kvx [Cdense][3072]` scratch (the host does this already). A dense call must satisfy `*d_pos + T <= Cdense`.
3. Workspace: add `k31_mla_idx_workspace_bytes(Mmax)` to the maximum (3.7 MB for 2048 rows); call it at init.
4. Sparse decode / verify graphs (M <= 16, used when `pos + M > 2048`): append -> select kernel writes
   `sel [M][2048]` / `count [M]` -> `k31_mla_decode_absorbed_idx({q = qm, q_ld 2304, lat = mlat[L], Ccap = Ccache,
   kvb_w = l->kvb, out = att, out_ld 1536, sel, sel_ld 2048, count}, M, ws, s)`; gate, o_proj, all-reduce unchanged.
   A step that straddles position 2048 needs no split if the select kernel writes the identity list (count = p + 1)
   for its rows below 2048, which is what the K3.1 rule selects there.
5. Sparse prefill (chunk rows at positions >= 2048): `k31_mla_prefill_absorbed_idx` with the same arguments and M up
   to 2048 (`sel [M][2048]` = 16 MB of scratch, written by the select kernel for the whole chunk or group by group).
   Split a chunk that straddles position 2048 on the host: rows below 2048 through the dense prefill (0.3 ms per 2048
   rows), the rest through the indexed entry.
6. Launch order: sel / count must be final when the kernel launched just before the indexed call completes. With
   the select kernel as that predecessor (plain launch or PDL) this holds: the call's first kernel waits for it before
   reading q, sel or count, and the later kernels start after that. Do not put a kernel that triggers its dependents
   early between the select kernel and the call.
7. `k31_mla_decode_prefetch` is for the dense path only (it stages at most `Cmax` = Cdense rows).

### vs SGLang (`ref/sglang/kernels/ops/attention/dsa/triton_sparse_mla*.py`, read only)

- Same contract: `indices [T, topk]` int32 with -1 padding into `kv [S, 576]`, V = `kv[:, :512]`, softmax over the
  selected set, no position bound check, repeats weighted twice.
- Same per-row layout in prefill: one program per query token, the heads padded into a 16-row MMA tile, 64-key
  tiles, the online softmax in registers, no partials.
- Different:
  - The call includes the q absorption and the v projection (SGLang's kernel takes absorbed q and returns the
    512-wide o_lat). For prefill both are tensor-core kernels; o_lat crosses as bf16 hi / lo pairs.
  - Decode: SGLang uses a split-K kernel with partial buffers; here T = 1 is 32 blocks of one tile and reuses the
    dense path's fused merge + v projection, which makes it bit-identical to the dense kernel on an identity selection.
  - Gather: Triton emits generic loads; here one TMA bulk copy per 1152-byte row with an mbarrier (17 % faster than
    16-byte `cp.async` in prefill).
  - Graph capture: sel, count and the cache position come from device memory and every grid depends on T only.
  - Union path: opt-in like SGLang's (2 or 4 adjacent rows there, device-side dedup and ownership bits); here G = 2..4,
    a sorted merge on the device, and one per-chunk decision with a fallback; see "Union gather of the indexed
    prefill".
  - bf16 cache only (SGLang also has FP8 / FP4 key variants).
- No SGLang timing on GB10 to compare with: its Triton kernels were not run here.

## Limitations / next steps

- The expanded decode path (`k31_mla_attention` with T <= 16) reads 15.7 MB per call; use the absorbed path above.
- Absorbed decode reads 5.4 MB per call at C = 2048 (2.4 MB cache + 3 MB kv_b weights, the same weights the expanded
  path reads in its kv_b GEMM); without staging the weights earlier it is bound by that DRAM traffic.
- Indexed path: count <= 2048 per row; the decode entry takes T <= 16; selections without overlap make prefill
  DRAM-bound (17.6 ms per layer and 2048-row chunk); the clustered timing model is synthetic until real indexer
  output is available. The dense verify path at T = 16 (118 us) could adopt the indexed kernel's tile loop (101 us).
- One sequence only (no batch / varlen); heads fixed at 12; head dims fixed at 192 / 128.
- Medium T (17..64) with long C runs the prefill kernel with only 12 blocks per query tile; a split-KV variant of the
  prefill kernel would help there (rare in this engine: prefill is T = C, decode T = 1).

## Union gather of the indexed prefill (`K31_MLA_UNION=G`, 2026-11-14)

Candidate E of the prefill speed study. With env `K31_MLA_UNION=G` (G = 2, 3, 4; test knob `k31_mla_union`)
`k31_mla_prefill_absorbed_idx` treats G consecutive rows of the call as one group. Their selections are merged into
one sorted union with a membership bit per (position, row); each union position is gathered once for the 12 G
(row, head) pairs, and each pair attends only over its own selection (mask). Semantics per row are unchanged: the
key set is the row's own list, the causal limit is the list's. Unset / 0: today's kernels; the output is bit-identical
to the kernel object from before this change (0 of 4,044,288 values differ, prefill and decode entries, all 22 golden
cases: `test_mla_union --dump-default` built against the old object, `--cmp-default` against the new one). The
decode entry is unchanged. Same signature and argument struct; nothing new from the host but the env.

**Per chunk of 48 G rows** (5 launches, PDL chain, grids depend on T only, graph-safe, deterministic, no atomics):

| kernel | grid | work |
|---|---|---|
| `mla_union_build_kernel` | 48 x 512 threads, 56 KB smem | rows' lists to smem (all loads in flight); any slot outside [0, Ccap) or a list that is not strictly ascending marks the group invalid (per-row kernel: keeps "ignored slots" and "repeats weighted twice"); merge rank of every entry by branch-free 12-step binary searches in the other lists; first occurrences compacted in order -> union list `(p << 4) \| bits` + [size, valid, union cost, per-row cost]; runs next to the q absorption |
| `mla_qabs_tc_kernel` | as today | launched by the build's early trigger, waits for it at its end |
| `mla_idx_attn_kernel` | (1, 48 G) | today's per-row kernel for groups the decision sends back; the blocks of union groups exit |
| `mla_uni_attn_kernel` | 48 x 128 ceil(12 G / 16) threads, 95.4 KB smem | one block per group (MMA rows = 12 G (row, head) pairs, G = 4: exactly 3 row tiles): union tiles of 32 positions in two buffers (the bulk gather of tile j + 2 flies during tiles j and j + 1); Q in registers (warp (row tile, k) holds 144 of the 576 dims, partial scores of all 32 keys, one warp per row tile adds them, masks, runs the online softmax); P.V per warp 128 latent dims; o_lat as bf16 hi / lo |
| `mla_vproj_tc_kernel` | as today | |

**Decision** (one per chunk; mixed chunks, union blocks next to 32-tile per-row blocks, scheduled badly: G = 3,
25 % churn: 10.5 ms against 8.0 for either pure mode): union iff the chunk's sum of ceil(|U| / 32) * cost <= its sum of
256 * per-row tiles, i.e. for full lists iff the union ratio |U| / (2048 G) <= 128 / cost. `k31_mla_union_cost[G]` =
171 / 197 / 160 (G = 2 / 3 / 4: ratio <= 0.75 / 0.65 / 0.8) when the group's largest position is below
`k31_mla_union_far` = 24576 (the context's latent rows fit in the 24 MiB L2, per-row gathers are cheap);
`k31_mla_union_cost_far[G]` = 128 (always union) beyond: the per-row gathers then come from DRAM, and a sorted union
tile of 32 positions spans a small address range, so the union path wins even without any overlap.

**Speed** (node-7, `make mla-union-run`, GPU otherwise idle; 2048 rows at positions C - 2048 .. C - 1 of the
131072-row cache, ms per call = per MLA layer and 2048-row chunk, CUDA graph, min of 5; default decision; "r" = the
decision took the per-row kernel, the union time in parentheses). Selections: the clustered model of
`test_mla_idx` (recent 384 + runs around recency-skewed centers) with x % of a row's older positions replaced per
row, "random" = 2048 uniform positions per row (no overlap beyond chance), "golden" = the Python model of the
2048-row golden case (the README's 6.5 ms case above).

| C | selection | union ratio G = 2 / 3 / 4 | today (G = 1) | G = 2 | G = 3 | G = 4 |
|---|---|---|---|---|---|---|
| 8192 | clustered 4 % | 0.52 / 0.36 / 0.28 | 6.41 | 4.66 | 4.04 | **3.31** |
| 8192 | clustered 25 % | 0.60 / 0.46 / 0.38 | 6.38 | 5.25 | 4.88 | **4.14** |
| 8192 | clustered 50 % | 0.68 / 0.54 / 0.45 | 6.39 | 5.80 | 5.62 | **4.82** |
| 8192 | random | 0.83 / 0.70 / 0.60 | 6.58 | 6.50 r (6.86) | 6.52 r (6.90) | **5.97** |
| 16384 | clustered 4 % | 0.52 / 0.36 / 0.28 | 6.40 | 4.66 | 4.05 | **3.34** |
| 16384 | clustered 25 % | 0.62 / 0.48 / 0.41 | 6.44 | 5.46 | 5.14 | **4.45** |
| 16384 | clustered 50 % | 0.72 / 0.60 / 0.53 | 6.47 | 6.18 | 6.21 | **5.53** |
| 16384 | random | 0.93 / 0.86 / 0.81 | 7.60 | 7.66 r (7.64) | 7.64 r (8.28) | 7.58 r (7.60) |
| 32768 | clustered 4 % | 0.52 / 0.36 / 0.28 | 6.45 | 4.70 | 4.10 | **3.36** |
| 32768 | clustered 10 % | 0.55 / 0.40 / 0.32 | 6.48 | 5.04 | 4.48 | **3.75** |
| 32768 | clustered 25 % | 0.62 / 0.49 / 0.43 | 6.78 | 5.70 | 5.43 | **4.73** |
| 32768 | clustered 50 % | 0.73 / 0.63 / 0.58 | 7.35 | 6.85 | 6.83 | **6.04** |
| 32768 | clustered 75 % | 0.84 / 0.76 / 0.71 | 7.92 | 7.79 | 7.99 | **7.24** |
| 32768 | random | 0.97 / 0.94 / 0.90 | 11.19 | 8.18 | 8.93 | **8.41** |
| 131072 | clustered 4 % | 0.52 / 0.36 / 0.28 | 6.48 | 4.75 | 4.13 | **3.37** |
| 131072 | clustered 10 % | 0.55 / 0.40 / 0.33 | 6.77 | 5.15 | 4.59 | **3.96** |
| 131072 | clustered 25 % | 0.62 / 0.50 / 0.43 | 7.92 | 6.70 | 6.24 | **5.48** |
| 131072 | clustered 50 % | 0.75 / 0.66 / 0.61 | 10.45 | 8.76 | 8.21 | **7.36** |
| 131072 | clustered 75 % | 0.87 / 0.81 / 0.79 | 12.58 | 10.44 | 10.01 | **9.07** |
| 131072 | random | 0.99 / 0.98 / 0.98 | 17.39 | 12.38 | 10.82 | **9.62** |
| 131072 | golden clustered | 0.53 / 0.37 / 0.29 | 6.54 | 4.84 | 4.20 | **3.47** |

- G = 4 is the fastest everywhere and never slower than today: 1.9x for clustered selections (3.4 instead of 6.5 ms;
  24 MLA layers: 81 instead of 156 ms per 2048-token chunk), 1.8x without overlap at 131072 (DRAM-bound case).
- The fallback (per-row forced) costs today's time within -4 .. +1.5 % (+ the build, - fewer launches for the
  192-row union chunk): 32768 random 11.34 against 11.19, 8192 clustered 6.13 against 6.41.
- Where the 3.36 ms go (G = 4, clustered 4 %, C = 32768): q absorption 0.23, union build +0.28 in the chain (0.22
  alone), attention 2.61, v projection 0.24. Without the gathers 3.02, without the MMAs 2.51, without both 1.79: the
  gathers are mostly hidden, the MMAs are not, and the per-tile fixed work (partial-score exchange, 3 barriers per
  32-key tile) is ~1 ms.
- Workspace `k31_mla_idx_workspace_bytes(2048)`: 3.69 MB today, 4.47 / 6.71 / 8.95 MB with G = 2 / 3 / 4 (the q_abs /
  o_lat buffers of the 48 G-row chunk plus the union lists). The host already sizes its workspace with this call
  (host/fwd.cpp, at init, after the env is read), so nothing changes there; `K31_MLA_UNION=4` in the environment of the
  ranks is enough (run8.sh passes `K31_*`).

**Real selections.** The engine's one indexer dump (`K31_IX_DUMP`, layer 15, the select call of rows 3504 .. 3519,
copied to `node-7:~/expertatlas/kimi31/engine_golden/mla/ixdump_L15_g91.bin`) through `k31_dsa_select`: neighbouring rows share
89.6 % of their selection (min 82.8 %; two random sets of 2048 of the 3505 visible positions would share 58 %), 4
rows select 2,419 distinct positions (union ratio 0.295: 3.4x fewer staged rows, between the clustered 4 % and
10 % models), 16 rows 2,838. Only short-context (3.5K) selections exist so far; the thresholds above were set with
the synthetic models and should be checked on real 32K / 128K dumps.

**Numerics** (16 golden cases with T >= 2: T = 4 .. 2048, C = 4096 .. 131072, random / clustered / short lists;
`test_mla_union`, which also checks fallbacks: an unsorted list, an invalid slot, a repeated position -> that group
bit-identical to today):

| comparison | outputs that differ | largest difference / max abs output | RMS relative difference |
|---|---|---|---|
| union G = 4 vs today | 3.4 - 10.9 % | 1.2 - 4.4e-3 (<= 1 bf16 ulp of the largest output) | 3.0 - 7.0e-4 |
| G = 2, 3 vs today | 3.1 - 10.5 % | 1.2 - 4.4e-3 | 3.0 - 6.7e-4 |
| today vs today with every list reversed (same set, another valid order) | 8.1 - 20.3 % | 2.4 - 6.3e-3 (<= 1 ulp) | 6.6e-4 - 1.40e-3 |

The 2048-row clustered case: union 3.7 % / RMS 3.9e-4, reversed lists 19.2 % / 1.29e-3. Against exact fp32
attention both paths are at the same bf16 floor (NRMSE 2.13 - 3.15e-3 union, 2.16 - 3.15e-3 today). The union
path's scores are fp32 sums in another order (4 partial MMA chains of 9 k-steps), its bf16 weights are rounded
against the running max of 32-position union tiles; it differs from today by less than a reordering of today's own
lists does.

**Tried and dropped**
- Version 1 of the union kernel: Q (48 x 576) in shared memory, which left room for one 32-key buffer, so gathers and
  MMAs ran one after the other: G = 4 union 4.15 / 6.06 / 7.89 / 11.47 ms at C = 32768 (clustered 4 / 25 / 50 %,
  random) and 14.18 at 131072 random, against 3.36 / 4.73 / 6.04 / 8.41 and 9.62 now.
- A per-group decision (mixed chunks, see above), a sequential first build (256 threads, runs of 16 entries:
  0.31 - 0.55 ms alone instead of 0.22), and 2 waves per union chunk (no gain: G = 4 4.13 vs 4.14 ms).
- Run order q absorption -> build (the build waiting for it): 3.41 ms against 3.36 with the build first and the q
  absorption beside it (G = 4, clustered 4 %, C = 32768); the overlap buys little because both are short.

**Next steps**: the build still adds ~0.28 ms per call (8 % at G = 4); the per-tile fixed work of the union kernel
(~1 ms) would shrink with 64-key tiles, which do not fit twice next to P and the partial scores; real long-context
selections to re-check the thresholds.

## DCP: attention over a member's pages — `kernels/mla/mla_dcp.h`, `mla_dcp.cu`

Decode context parallelism: a group of D members holds one latent cache split by 64-position pages. A member keeps a local cache
`[cap_local][576]` (local row = its page index P / D times 64 + p % 64) and gets per query row the LOCAL part of the row's
selection: local rows, ascending, `count[t]` of them (~2048 / D, but anything from 0 to 2048). It computes the attention
of every head block of the group (12 heads, that block's q columns and kv_b slice) over its local lists; the partials
are merged across members by their log-sum-exps. Declarations are in `mla_dcp.h` (k31.h untouched; to be merged by the
main session as they are: putting a new `lse` field into `k31_mla_idx_args` would hand garbage to callers that fill the
struct field by field, as host/fwd.cpp and the tests do).

**Entries**

| entry | what |
|---|---|
| `k31_mla_decode_absorbed_idx_lse(a, lse, out32, T, ws, s)` | `k31_mla_decode_absorbed_idx` (T = 1..16) + `lse [T][12]` + optional fp32 output |
| `k31_mla_prefill_absorbed_idx_lse(a, lse, out32, T, ws, s)` | `k31_mla_prefill_absorbed_idx` (any T, union gather included) + the same outputs |
| `k31_mla_decode_absorbed_idx_dcp(d, T, ws, s)` / `..._prefill_..._dcp` | one call for `d->nb` head blocks (block b: q + b q_bs, kvb_w + b kvb_bs, out + b out_bs, lse + b lse_bs; engine buffers dq_all / kvb_g / dpart / dlse give q_bs = M 2304, kvb_bs = 3072 512, out_bs = M 1536, lse_bs = M 12); bit for bit nb `_lse` calls |
| `k31_mla_dcp_merge(parts, lses, D, T, out, out_ld, s)` | parts `[D][T][1536]` bf16 + lses `[D][T][12]` -> out bf16 |
| `k31_mla_dcp_merge_f32(...)` | the same with fp32 parts (comparison mode) |
| `k31_mla_dcp_workspace_bytes(Tmax, nb)` | workspace of the `_dcp` entries (decode: one section per head block; (1, 8) 6.6 MB, (16, 8) 14.4 MB); the `_lse` entries use `k31_mla_idx_workspace_bytes` |

- **lse** (natural log): `lse = (m + log2 L) ln 2` with m = the final running max of the row / head's scores in the log2
  domain and L = the sum of the bf16-rounded weights after the online rescaling, i.e. exactly the normalizer `out` was
  divided by (decode: after the final split combine). Merge with `exp`, not `exp2`. One writer per (row, head): the T = 1
  fused combine + v projection (block y = 0, thread 0), the T >= 2 split combine, the one-split attention block (warp 0),
  the prefill per-row block, the union block (kq = 0 warps). A row without keys (count 0, no valid slot, or a row of a
  union group with an empty membership): `out = 0`, `lse = -inf`, always written.
- **out32** (comparison mode): the projected output in fp32, the value before the bf16 rounding (so
  bf16(out32) is the bf16 output bit for bit); `a->out` is then not written.
- **Work** is proportional to the counts: ceil(count / 64) key tiles a row (the per-row prefill block, the decode
  splits), the union of the group's local lists in union mode. The decode entries spread the tiles over their fixed grid
  by the largest count: tiles per block = max(1, ceil(max_t ceil(count[t] / 64) / nsplit)), which for full lists is the
  plain plan (`tps = ceil(32 / ns)`, `nsplit = ceil(32 / tps)` give `ceil(32 / nsplit) = tps` for every ns), so a DCP
  call over full lists equals the plain call bit for bit. Grids depend on T (and nb) only; graph and PDL rules as for the
  plain entries (sel / count final when the kernel launched just before the call completes; plain launch, no early
  trigger). The union decision's `k31_mla_union_far` now compares local rows (= the member's L2 working set).
- **Merge**: one block of 192 threads per row, thread i = 8 output columns of head i / 16. M = max of the finite lse,
  w_m = exp(lse_m - M) / sum_k exp(lse_k - M) (= exp(lse_m - LSE)), out = bf16(sum_m w_m part_m), fp32, member order.
  -inf members weigh 0 and their parts are not read; all -inf -> 0; one finite member -> w = 1 exactly, its part unchanged.
- **Multi-block** (`_dcp`): decode launches each kernel once for all blocks (extra grid index = head block, own workspace
  section, the blocks' kv_b slices are read in parallel); prefill runs per chunk of rows the blocks one after the other
  (ONE union build per chunk, the chunk's gathered rows still in the L2). `k31_mla_dcp_vbpf` (default 1): the
  single-block decode entry also L2-prefetches W_vb from the q absorption (prefetch only; 22.3 instead of 25.2 us a call
  at count 256; with several blocks it slows the W_kb stream, so the multi-block form does not use it).

**Tests** (`make mla-dcp-run`, `tests/mla/test_mla_dcp.cu`, golden data of `gen_golden_idx.py`):

- Plain entries bit for bit vs the kernel object from before the change (`test_mla_dcp_base --dump-base` built from the
  old tree, `test_mla_dcp --cmp-base`): decode entry 205,824 values, prefill G = 0 / 2 / 3 / 4 / 4 forced 3,838,464 each:
  **0 differ**. `test_mla_idx` 89 / 89, `test_mla_union` 158 / 158, `test_mla_absorbed` 45 / 45 PASS.
- `_lse` entries on all 22 golden cases: `out` vs the plain entry 0 differ (decode, prefill G = 0, G = 4 union);
  lse vs a host fp64 log-sum-exp (with the kernels' q_lat rounding) max 1.0e-3 (typically 1e-4 .. 7e-4); fp32 mode:
  bf16(out32) = out everywhere, same lse.
- Split + merge (selection split by owner = (p / 64) % D, global indices into the full cache; D = 2, 4, 8; decode T = 1,
  4, 8, 16; prefill T = 1 .. 2048, G = 0 and G = 4 default / forced; random, clustered, short lists):

  | comparison (page splits, all cases) | merged vs the full-set call (same entry) | vs exact fp32 |
  |---|---|---|
  | bf16 parts (`k31_mla_dcp_merge`) | max <= 1 bf16 ulp of max\|out\|, RMS rel 1.7 - 2.7e-3 | NRMSE 2.3 - 3.2e-3 (full call 2.2 - 2.8e-3) |
  | fp32 parts (`k31_mla_dcp_merge_f32`) | max <= 1 ulp, RMS rel 4.6e-4 - 1.3e-3 | - |
  | LSE of the members' lse vs the full call's lse | <= 1.1e-3 | - |

  So rounding the parts to bf16 adds ~0.3e-3 NRMSE vs fp32 (about one more bf16 rounding); the fp32 parts isolate the
  tile-order noise (~1e-3). Degenerate splits: everything in one member -> merged = full call bit for bit (all
  entries); each row wholly in one member -> bit for bit in decode and prefill G = 0 (union: other groups, <= 1 ulp);
  an empty member -> as page splits. Every subset call checks out = 0 / lse = -inf on its rows without keys.
- Merge unit gates: one finite member -> its part bit for bit (bf16 and fp32 parts), D = 1 identity, all -inf -> 0 with
  NaN parts (not read), cancellation case (equal lse, 256.75 and -255: 0.875 from fp32 parts, 0.5 from bf16
  parts), argument checks. Multi-block vs per-block `_lse` calls (own q and kv_b slice per block, nb = 2 and 8, 18
  configurations incl. T = 2048 union): 0 differ, lse identical.

**Timing** (node-7 idle; member 0 of D: local cache of 131072 / D rows built from its pages, local lists of its pages,
D head blocks with their own q and kv_b copy; cold: 48 selection sets and 16 kv_b copies rotated; CUDA graph of 48
layers, min of 5). Decode / verify, us per layer:

| T | selection | today (one call, full lists) | D = 2: D `_lse` calls / one `_dcp` call | D = 4 | D = 8 | merge D = 2 / 4 / 8 |
|---|---|---|---|---|---|---|
| 1 | clustered | 32.7 | 50.3 / **44.5** | 90.3 / **75.3** | 178.4 / **142.2** | 2.1 / 2.5 / 3.4 |
| 1 | random | 33.1 | 50.6 / 44.4 | 90.0 / 74.2 | 178.0 / 140.5 | |
| 4 | clustered | 46.0 | 72.0 / 68.0 | 122.3 / 101.4 | 235.7 / 188.9 | 2.1 / 2.5 / 3.4 |
| 4 | random | 67.7 | 82.3 / 75.0 | 125.7 / 106.5 | 237.7 / 188.5 | |
| 16 | clustered | 101.9 | 157.3 / 138.7 | 268.7 / 213.5 | 489.5 / 371.8 | 2.1 / 3.0 / 6.3 |
| 16 | random | 200.7 | 198.1 / 188.0 | 274.2 / 241.0 | 483.8 / 373.4 | |

Average local counts 1013 - 1036 (D = 2), 512 - 546 (D = 4), 256 - 273 (D = 8). Stages, T = 1: one block at count 256
q-absorb 6.8, + attention 10.1, all 24.9 us (today's call at 2048: 13.1 / 19.8 / 31.6, so the attention itself shrinks
from 6.7 to 3.3 us); the `_dcp` call at D = 8: q-absorb of 8 blocks 33.7, + attention 52.4, all 142.2 us.

Prefill, 2048 rows at C = 131072, ms per layer and 2048-row chunk:

| selection | G | today | D = 2: D `_lse` calls / `_dcp` | D = 4 | D = 8 | merge D = 2 / 4 / 8 |
|---|---|---|---|---|---|---|
| golden clustered | 0 | 6.50 | 7.61 / 7.41 | 9.84 / 9.57 | 13.83 / 14.11 | 0.033 / 0.12 / 0.25 |
| golden clustered | 4 | 3.50 | 4.38 / 4.30 | 6.16 / 6.14 | 9.44 / 9.58 | |
| random | 0 | 17.34 | 18.99 / 18.97 | 18.55 / 18.37 | 14.45 / 14.59 | |
| random | 4 | 9.70 | 10.96 / 10.86 | 13.57 / 13.42 | 15.71 / 15.19 | |

Stages at D = 8 (`_dcp`, golden clustered): G = 0 q-absorb 2.98, + attention 11.15, all 14.11 ms; G = 4 q-absorb 2.09,
+ build + attention 7.41, all 9.58 ms. One block at count ~256 (G = 0): q-absorb 0.38, attention 1.07, v projection
0.29 ms.

**What it means**

- The attention work follows the counts, but every head block carries fixed work that does not: its kv_b slice (W_kb
  for the q absorption, W_vb for the v projection: 3 MB a block), and in prefill its q absorption and v projection of all
  rows (design section 4: every member serves all 12 D heads, so a member does D times the projections of today's rank).
  D calls therefore cost 1.4 / 2.3 / 4.4x today's decode call (`_dcp`, D = 2 / 4 / 8, T = 1) and 1.2 / 1.8 / 2.7x the
  G = 4 prefill. The multi-block form reads the D kv_b slices in parallel (decode -12 .. -29 %); its floor at D = 8 is
  24 MB of weights a layer, ~90 us at 268 GB/s. In prefill it gives nothing measurable (the union build is cheap on
  short lists; the cost is the per-block projections and the union kernel's per-group work).
- Decode recommendation (built since, see "Absorbed exchange" below): for M <= 16 exchange
  ABSORBED queries and LATENT partials instead — each member absorbs and v-projects only its own 12 heads with its own
  kv_b slice. The kernels are the existing stages: own q absorption (13.8 KB per row to all-gather instead of 4.6 KB),
  the multi-block attention + split combine writing o_lat [T][12][512] + lse per head block (the D = 8 attention stage
  above: ~19 us), and a merge of the D latent partials followed by the own v projection (fp32 merge; parts as bf16 12 KB
  or fp32 24 KB per row and peer instead of 3 KB). Estimated member compute at D = 8, T = 1: ~40 us instead of 142 us,
  for two collectives with 3-4x the (latency-bound) bytes. Prefill keeps the v-projected exchange (absorbed queries
  would triple the q wire of a wave).
- Merge cost is small: 2 - 6 us per decode step, 0.03 - 0.25 ms per 2048-row prefill chunk (D = 2 - 8).

### Absorbed exchange for decode / verify (T <= 16, 2026-11-14) — `k31_mla_dcp_qabs`, `_attn_core`, `_merge_vproj`

The exchange carries absorbed queries and 512-wide latent partials, so a member reads only its OWN kv_b slice (W_kb in
(a), W_vb in (c)); the post-v path reads all D slices (24 MB a layer at D = 8):

| step | entry | work | bytes a row |
|---|---|---|---|
| (a) own heads | `k31_mla_dcp_qabs(q, q_ld, T, kvb_w, qabs, s)` | the plain decode entry's q absorption (same kernel, bit for bit), plain launch | qabs [T][12][576] bf16: **13,824 B** a row to all-gather (post-v: 4,608 B of q_b) |
| (b) attention core | `k31_mla_dcp_attn_core(&{qabs, qabs_bs, lat, Ccap, sel, sel_ld, count, nb, part, part_f32, part_bs, lse, lse_bs}, T, ws, s)` | indexed attention + split combine of nb head blocks in one launch each (grid index = block, count-driven tiles as the `_lse` entries); the combine writes the NORMALIZED o_lat of block b to part + b part_bs and lse to lse + b lse_bs; no kv_b reads | partial [T][12][512]: **12,288 B** bf16 (24,576 B fp32) + 48 B lse a row and (member, owner) pair (post-v: 3,072 + 48 B) |
| (c) owner | `k31_mla_dcp_merge_vproj(&{part, part_f32, part_bs, lse, lse_bs, D, kvb_w, out, out_ld}, T, ws, s)` | merge of the D members' partials of its heads (weights as `k31_mla_dcp_merge`, fp32, member order, -inf members not read), then the v projection with its own W_vb: T = 1 one fused kernel with `mla_vproj_fused1_kernel`'s summation order, T >= 2 merge kernel + the plain path's `mla_vproj_kernel`; out [T][out_ld] bf16 in the plain decode layout | - |

Strides are in elements, so (b) can write straight into packed send blocks and (c) can read straight from a gathered
buffer (member stride). Workspace: `k31_mla_dcp_workspace_bytes(Tmax, D)` for (b) and (c). The first kernel of (a), (b)
and (c) is launched plainly (its predecessor is a collective or the select step); the later ones use PDL as before.

**Gates** (`test_mla_dcp` section (5); the whole protocol on one GPU: D head blocks with their own q rows and kv_b slice
(heads rotated), D members with their page subsets; T = 1, 4, 8 (short lists), 16; D = 2, 4, 8; 4 split patterns; bf16
and fp32 partials; 144 configurations, all PASS):

| vs | bf16 partials | fp32 partials |
|---|---|---|
| plain full-set call of each block (page splits) | max <= 1 bf16 ulp of max\|out\|, RMS rel 1.7 - 2.5e-3 | max <= 1 ulp, RMS rel 5.1e-4 - 9.9e-4 |
| one member holds all slots of a (row, head) (all in one, row in one, empty member at D = 2) | <= 1 ulp, RMS rel 2.1 - 2.7e-3 | **0 values differ** (bit for bit the plain call); exception: short lists split row by row (a member's largest count differs from the call's, so the count-driven plan differs from the plain plan): <= 1 ulp, RMS rel <= 3.0e-4, and still 0 differ from the post-v path |
| exact fp32 attention (block 0) | NRMSE 2.3 - 3.3e-3 (post-v 2.2 - 3.1e-3) | 2.1 - 2.7e-3 = the plain call's floor |
| lse of the core vs the post-v path's lse | bit for bit | bit for bit |

Every member's rows without keys: o_lat 0 and lse -inf for every block. With fp32 partials the absorbed path is closer to
the plain call than the post-v path (RMS 0.5 - 1e-3 against 2.2 - 2.6e-3): the merge happens before the v projection
and before any bf16 rounding.

**Timing** (node-7 idle; member 0 of D, local cache and lists, cold: 48 selection sets, 16 kv_b copies, 8 partial
sets rotated; graph of 48, min of 5; us per layer; bf16 partials, fp32 within +-0.5 us except (c) at T = 16 D = 8 37.2):

| T | D | today (one call) | post-v `_dcp` | (a) qabs | (b) core | (c) merge + v proj | **a + b + c** |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 33.3 | 45.6 | 6.4 | 10.8 | 8.1 | **25.2** |
| 1 | 4 | 33.3 | 75.7 | 6.4 | 9.6 | 8.4 | **24.4** |
| 1 | 8 | 33.3 | 144.9 | 6.4 | 13.2 | 9.3 | **29.0** |
| 4 | 2 | 44.8 | 65.8 | 8.4 | 25.8 | 12.5 | **46.7** |
| 4 | 4 | 44.8 | 101.2 | 8.4 | 26.5 | 13.0 | **47.8** |
| 4 | 8 | 44.8 | 188.3 | 8.4 | 34.3 | 13.5 | **56.2** |
| 16 | 2 | 100.0 | 137.1 | 17.4 | 73.5 | 25.7 | **116.7** |
| 16 | 4 | 100.0 | 208.9 | 17.4 | 92.1 | 27.4 | **137.0** |
| 16 | 8 | 100.0 | 366.5 | 17.5 | 123.0 | 29.3 | **169.8** |

(plus two collectives a layer instead of the post-v path's two, with ~3-4x the bytes). At T = 1 the member's MLA work is
below today's single call at every D (25 - 29 us: the attention over 1/D of the keys is cheaper and only one kv_b slice
is read); at D = 8 it saves 116 us a layer = 2.8 ms a token over 24 layers against the post-v path. At T = 16 the core
dominates (123 us at D = 8: 8 x 16 (row, block) CTAs of one 12-head row each, one CTA per SM, ~2 tiles each, and a
combine of 6,144 CTAs); a CTA covering 2 rows or 2 head blocks would cut it (not built).

### Prefill: sharing key tiles across head blocks (estimate, 2026-11-14; not built)

Where the D = 8 prefill time goes (`_dcp`, G = 4, golden clustered, 2048 rows, per layer): q absorption 2.09 ms (8 blocks
x 0.26), union build + attention 5.32 ms (8 x 0.66), v projection 2.17 ms (8 x 0.27) = 9.58 ms, against 0.23 + 0.28 +
2.61 + 0.24 = 3.5 ms without DCP. The excess is 3.8 ms of projections (every member projects all 12 D heads: inherent
in the post-v exchange) and 2.7 ms of attention (same MMA work as today, but per (4-row group, head block) CTA only ~10
union tiles of 32 keys instead of ~75; with one CTA per SM (97 KB of shared memory) the prologue / epilogue of a CTA
(first gathers, Q fragments from the L2, 98 KB of o_lat hi / lo out) never overlaps the next one: ~19 us fixed a CTA).

A kernel that stages a key tile once for several head blocks does not fit:
- union kernel, 2 head blocks a CTA: 96 MMA rows = 6 row tiles; Q in registers needs 24 warps x 168 registers = 129K
  (64K per SM), Q in shared memory 96 x 1168 B = 112 KB (> 99 KB). With 64-key tiles it is worse.
- per-row kernel, 2 head blocks a CTA with 32-key tiles: fits (Q 2 x 18.7 KB + tile 37 KB + P 4 KB = 78 KB, 8 warps with
  64 accumulator registers each), halves the staging, but the per-row path is the slower one (D = 8: 14.1 ms with G = 0
  against 9.6 with G = 4; the earlier 32-key pipelined per-row kernel was 0.5 ms slower per 2048 rows than 64-key tiles).
  Estimate: G = 0 attention 8.2 -> ~6 ms, total ~12 ms: still slower than today's G = 4 path.
- 4 head blocks a CTA: Q 75 KB + tile 37 KB > 99 KB.
Other measures, estimated: (a) one launch per chunk for the q absorption and the v projection of all head blocks (8x
the CTAs a launch): the chunk's intermediates are then D times larger (192-row union chunk: 59 MB at D = 8, beyond the
24 MiB L2), so the chunk shrinks to 24 rows and the launch count returns to today's ~440 a call: <= 1 - 1.5 ms, unsure;
(b) a persistent union CTA looping over the head blocks of its group (the next block's first gathers during the current
block's last tiles): ~1 - 1.5 ms. Both together: 9.6 -> ~6.5 - 7 ms, still ~2x the 3.5 ms without DCP. In the engine at
131K with D = 8 the MLA attention excess is ~24 x 6.1 ms x 64 chunks = 9 s of the 49 s prefill difference (155 vs 106 s),
so most of the prefill cost of DCP is outside this kernel (local select, candidate / q / partial exchanges).
