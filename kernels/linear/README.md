# kernels/linear — BF16 linear for a few rows (module A2)

`out[m][i] = bf16(sum_j x[m][j] * W[i][j])`, 1 <= M <= 16, FP32 accumulation, `W [n][k]` bf16 row-major (torch
Linear weight), k a multiple of 256. One launch streams W once. Written for the BF16 matrices that stay in the decode
/ verify path: KDA `f_a_proj` [128, 7168] + `b_proj` [12, 7168] (69 layers), MLA `q_a_proj` [1536, 7168] (+ the
`q_a_layernorm` epilogue) and `kv_a_proj_with_mqa` [576, 7168] (24 layers). Own code; cuBLAS is the comparison only.

## Files

| file | content |
|---|---|
| `kernels/linear/linear.cu` | `k31_bf16_linear`, `k31_bf16_linear_rmsnorm`, `k31_bf16_linear2` |
| `tests/linear/gen_inputs.py` | real MLA layer-3 weights (TP8 slices) + x + torch references -> `~/expertatlas/kimi31/engine_golden/linear` |
| `tests/linear/test_linear.cu` | exactness vs the exactly rounded sum / cuBLAS / torch, strides, decompositions, timing |
| `tests/linear/module.mk` | `make linear-test`, `make linear-run`, `make linear-sweep` |

## API (include/k31.h, section "linear")

```c
int k31_bf16_linear(x, ldx, W, M, k, n, out, ld_out, stream);
int k31_bf16_linear_rmsnorm(x, ldx, W, M, k, n, norm_w, eps, out, ld_out, int* d_sync, stream);
typedef struct { x, ldx, M, k,  W0, n0, out0, ld0,  W1, n1, out1, ld1,  norm_w, eps, d_sync,  pf, npf; } k31_lin2;
int k31_bf16_linear2(const k31_lin2* a, stream);
```

- `x [M][k]` bf16 with row stride `ldx` (elements, multiple of 8); `out[m * ld + i]`; x and W 16-byte aligned.
- `k31_bf16_linear2`: two weights sharing x in ONE launch (`n1 = 0`: one), each with its own output.
- Epilogue (`norm_w != NULL`, on out0): `out = bf16(norm_w * bf16(y * rsqrt(mean_i(y^2) + eps)))`, `y = bf16(x W0^T)`,
  the KimiRMSNorm op order (same formula as `k31_rmsnorm`; q_a_layernorm: eps 1e-6). Needs n0 and ld0 multiples of 8,
  out0 / norm_w 16-byte aligned and `d_sync`: a device int the caller zeroes ONCE; the kernel leaves it at 0.
  (The block that finishes last normalizes; the counter tells which one that is. One int per call that may run
  concurrently with another.)
- `pf / npf`: up to 8 `(pointer, bytes)` regions the kernel asks the L2 for when it starts
  (`cp.async.bulk.prefetch.L2`), for the kernel the caller launches next. See "L2 hints" below before using it.
- No workspace, never synchronizes, a given (M, shapes) is always the same single launch (graph-capturable).
  `K31_ERR_ARG` for bad shapes / alignment. More than 48 KB of shared memory is used: the first call sets the
  kernels' attribute (do that call before a graph capture).

## Exact arithmetic

Per output (m, i): 32 lane partial sums, lane l owning the columns `j = 256 c + 8 l + e` (c = chunk 0..k/256-1,
e = 0..7); a lane adds its products in ascending j with one FMA chain (`s = fma(x, w, s)`, FP32, products exact);
the 32 partials are then added by a xor-shuffle tree (offsets 16, 8, 4, 2, 1); `bf16()` is round-to-nearest-even.
The order does not depend on M, the strides or the block decomposition (tested bitwise).

Against the exactly rounded result (host, double): 0.02% of the outputs differ, by one bf16 step. cuBLAS
(`cublasGemmEx`, bf16 in/out, `CUBLAS_COMPUTE_32F`, what torch `F.linear` runs) is further away, and for matrices
with few rows it is only bf16-accurate:

| matrix (M = 16) | k31 vs exact | cuBLAS = torch vs exact |
|---|---|---|
| q_a [1536, 7168] | 6 / 24576 differ, 1 step, NRMSE 6e-5 | 91 / 24576, up to 2 steps, NRMSE 2.0e-4 |
| kv_a [576, 7168] | 2 / 9216 differ, 1 step, NRMSE 3e-5 | 3510 / 9216 (38%), NRMSE 2.3e-3 |
| KDA f_a [128, 7168] | 0 / 2048 | 2 / 2048, NRMSE 9e-7 |
| KDA b [12, 7168] | 0 / 192 | 86 / 192 (45%), NRMSE 3.1e-3 |

So an engine that uses this kernel differs from the HF reference by the reference's own GEMM noise on kv_a and b.

## Kernel

One kernel body, compiled variants for the rows per warp (R = 1, 2, 4). A warp owns R consecutive weight rows; its
32 lanes split a 256-column chunk (16 B per lane: one coalesced 512-B non-coherent load per row and chunk, issued
one chunk ahead and kept in registers). x sits in shared memory as raw bf16 (64 KB: all of x for M <= 4, else two
tiles of 16384 / M columns double-buffered with `cp.async`), read with one conflict-free 16-B load per lane and m.
`grid = ceil(rows / (R * warps))`, about one block per SM (R = 1 up to 768 rows, else 4).

What the measurements on GB10 decided (all in `tests/linear`, knobs `k31_lin_*`):

- **The SM issues in order.** An accumulator written as 8 back-to-back dependent FMAs ran 4-7x slower than the
  instruction count says. The chains of G m's x R rows are interleaved column by column (a dependent FMA follows
  8-16 instructions later).
- **A load must be issued before anything that depends on an earlier load.** Loading 4 chunks ahead with a shift
  register (`w[d] = w[d+1]`) was slower than 1 chunk ahead: the copy of a register whose load is pending waits for
  that load. With rotating slots it is correct, and then neither faster nor slower: the stream is at the DRAM rate.
- An L2 bulk prefetch of the weight rows (per row, 1-14 KB ahead, or whole rows up front) only costs time.
- x tiles: the first version refilled the tile synchronously (11 dependent L2 rounds per tile) and read fp32 tiles
  with an 8-way bank conflict; raw bf16 + `cp.async` double buffering removed both.

## Results (node-6, GB10, idle GPU; CUDA graph over 8 cold copies of the weights, fastest of 24 launches)

| us per call | M = 1 | M = 4 | M = 16 | GB/s (weight bytes / time) |
|---|---|---|---|---|
| k31 q_a [1536, 7168], 22.0 MB | 95.8 | 98.8 | 103.6 | 230, 223, 213 |
| k31 q_a + RMSNorm, one launch | 99.6 | 101.1 | 108.2 | 221, 218, 203 |
| k31 kv_a [576, 7168], 8.3 MB | 38.5 | 39.7 | 42.8 | 215, 208, 193 |
| k31 q_a + RMSNorm + kv_a, one launch | 136.7 | 140.9 | 147.8 | 221, 215, 205 |
| cuBLAS q_a | 95.5 | 105.4 | 104.2 | 231, 209, 211 |
| cuBLAS kv_a | 39.8 | 41.2 | 41.2 | 207, 201, 200 |
| cuBLAS q_a, kv_a (2 launches; the norm is a third) | 135.1 | 145.3 | 146.9 | 224, 208, 206 |

Over six runs the one-launch q_a + norm + kv_a took 128-137 us at M = 1 and the two cuBLAS GEMMs 130-140 us: the
stream time is the same (both are at the DRAM rate), the kernel saves two launches per MLA layer and rounds exactly.

KDA projections (f_a [128, 7168] + b [12, 7168] in one launch, 69 cold copies; `tests/kda/test_kda`):

| us per layer | M = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| k31, one launch (fa, b) | 17.1 | 18.0 | 18.9 | 21.7 | 28.0 |
| cuBLAS x3 (fa, f = f_b(fa), b) | 26.2 | 60.8 | 22.5 | 24.0 | 24.5 |

(k31 leaves f to `k31_kda_step`, which computes it in its own launch.) The small matrix is not at the DRAM rate
(2 MB in 17 us = 115 GB/s) and its compute grows with M: use it for M <= 4.

Compute only (kv_a resident in the L2, M = 1 / 4 / 16, includes about 8 us of graph launch): k31 18.7 / 20.3 /
33.2 us, cuBLAS 14.5 / 15.0 / 18.8 us. Rows per warp 1 / 2 / 4 on kv_a (cold, M = 16): 42.6 / 46.9 / 54.6 us.
Row prefetch 8 chunks ahead: q_a 106.9 vs 98.5 us without, kv_a 44.9 vs 38.2.

## L2 hints

A cold KDA step is DRAM-bound (0.77 MB of S read + 0.77 MB written back per layer). Hints issued from the f_a / b
launch, which itself streams from DRAM, change nothing (measured: `tests/kda/test_kda`, rows "+ L2 hints"). They
can only pay when the hint is issued while the GPU does not use the DRAM (e.g. during a collective wait) and at
most ~16 MB of other data pass through the L2 before the use (M0). The field is kept for that case.

## Commands (node-6; this tree syncs to its own copy `~/expertatlas/kimi31/engine-a2`)

```
K31_NAME=k31-a2-gold tests/kda/a2dock.sh 6 'python3 tests/linear/gen_inputs.py'
K31_NAME=k31-a2-test tests/kda/a2dock.sh 6 'make linear-test && tests/kda/idle.sh build/tests/linear/test_linear /w/engine_golden/linear'
K31_NAME=k31-a2-test tests/kda/a2dock.sh 6 'tests/kda/run_all.sh'          # KDA + linear suites
```

## Limitations / next steps

- Scalar FMAs: at M = 16 the kernel is level with cuBLAS on q_a, 4% behind on kv_a, and compute-bound on the
  140-row KDA matrix (28 us vs 21 us for the two cuBLAS GEMMs). A tensor-core (`mma.sync` bf16 -> fp32) inner loop
  would make the time flat in M; it changes the sum order (then "bf16 of the tensor-core sum" like cuBLAS, no
  longer the FMA chain above).
- M <= 16 only (prefill keeps cuBLAS).
- At M = 1 both this kernel and cuBLAS already run at 220-240 GB/s on a 22 MB matrix; the gain is in the fused
  epilogue / second matrix (fewer launches), the exact rounding and the small matrices, not in bandwidth.
