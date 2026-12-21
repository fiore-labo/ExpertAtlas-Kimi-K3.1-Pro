# kernels/kda — Kimi Delta Attention core (module A2)

One TP8 rank = 12 of the 96 heads (channels `c = h*128 + d`, h = 0..11, d = 0..127), one sequence, T >= 1 new
tokens continuing the carried state (prefill T <= 2048, decode T = 1, speculative verify T = 2..16).
Reference: `ref/model/tiny-random/modeling_kimi_linear.py` `KimiDeltaAttention` + fla 0.6.0 (`chunk_kda`,
`fused_recurrent_kda`, `ShortConvolution`, `FusedRMSNormGated`). Own code; fla / TensorFold were read only.

## Files

| file | content |
|---|---|
| `kernels/kda/kda.cu` | `k31_kda_forward`, `k31_kda_step`, `k31_kda_prefetch_regions`, `k31_kda_workspace_bytes` |
| `kernels/linear/` | the f_a / b projection launch used in front of the step (own README) |
| `tests/kda/gen_golden.py` | golden generator: HF `KimiDeltaAttention` of layer 1 with real weights, rank-0 slices |
| `tests/kda/test_kda.cu` | golden tests (a)-(d), path equality (e), rollback (f), aux projections (g), timing |
| `tests/kda/bench_kda.cu`, `bench_tpr.sh`, `run_bench.sh` | per-kernel timing, register counts, `KDA_TPR` / `KDA_TT` variants |
| `tests/kda/a2dock.sh`, `idle.sh`, `run_all.sh` | sync to an own copy on node-6 + run; wait for an idle GPU; both suites |
| `tests/kda/module.mk` | `make kda-test`, `make kda-run`, `make kda-bench` |

## API (include/k31.h)

```c
typedef struct { const float *conv_q, *conv_k, *conv_v;   // [1536][4] f32 (conv1d.weight [1536,1,4])
                 const float *A_log, *dt_bias;            // [128] f32 (shared by all heads), [1536] f32
                 const float *o_norm_w; } k31_kda_params; // [128] f32
int k31_kda_forward(const k31_kda_params* p, int T, q, k, v, f, b, g, conv_state, S, o, workspace, stream);
size_t k31_kda_workspace_bytes(int T);   // 24.6 KB/token (50.4 MB at T=2048), 256-byte aligned
typedef struct { q, k, v,  f | (fa, fb_w),  b, g,  conv_in, S_in,  conv_out, S_out,  conv_prev, S_prev,  o,  d_count; } k31_kda_io;
int k31_kda_step(const k31_kda_params* p, int T, const k31_kda_io* io, void* workspace, cudaStream_t stream);
int k31_kda_prefetch_regions(p, conv_state, S, k31_pf_region out[8]);   // host helper for L2 hints
```

- Inputs bf16 row-major: `q, k, v [T,1536]` = q/k/v_proj outputs (before the conv), `f [T,1536]` = f_b(f_a(x)),
  `b [T,12]` = b_proj, `g [T,1536]` = g_proj. Output `o [T,1536]` bf16 = o_proj input.
- Params have the checkpoint / TP8-slice dtypes (conv weights, o_norm, A_log, dt_bias are F32 there).
- State, zeroed by the caller for a new sequence:
  - `conv_state [3][3][1536]` bf16 = `[q,k,v][tap][c]`: raw projection inputs of the 3 most recent tokens, tap 0 =
    oldest (coalesced per tap). fla's cache is `[N, D, 4]`: ours[s][tap][c] = fla_cache_s[c][tap+1].
  - `S [12][128][128]` f32 = `[head][v][k]` (fla `transpose_state_layout=True`), directly comparable with fla.
- Async on `stream`, no allocation, no synchronization. Errors: `K31_ERR_ARG`, `K31_ERR_CUDA`.

`k31_kda_forward` is `k31_kda_step` with f given, the state updated in place and no extras. The step adds:

- **f inside**: `io.f = NULL`, `io.fa [T][128]` (f_a_proj output), `io.fb_w` = f_b_proj.weight rank slice
  `[1536][128]` bf16: the kernel computes `f[t][c] = bf16(sum_j fa[t][j] * fb_w[c][j])` (4 interleaved FP32
  accumulators j mod 4, `(p0+p1)+(p2+p3)`). On the golden rows the step results (o, S) are bit-identical to those
  with torch's f.
- **State in / out**: read from `(conv_in, S_in)`, written to `(conv_out, S_out)`; they may alias (in place).
- **Shadow copies**: `conv_prev / S_prev` (or NULL) receive the state before the call, written by the kernel that
  loads it.
- **State only**: `io.o = NULL` skips q, the output and the gated norm (`g` unused): the replay.
- **Device-side count**: `io.d_count` (device int n): n >= T writes nothing; else exactly n rows are processed
  (n <= 0: out = in). T <= 16.
- A given (T, options) is always the same launch sequence: one launch for steps with T <= 2, state-only steps with
  T <= 8 and every call with `d_count`; three launches otherwise (the workspace is only used by those). Both paths
  give bitwise the same result, and so do all option combinations.

### Rollback (speculative verify: T tokens fed, a < T accepted)

| recipe | step | replay | cost on top of a plain step |
|---|---|---|---|
| out of place | `in = bufA, out = bufB` | `in = bufA, out = bufB, o = NULL, T = a` | none (bufA simply is the old state) |
| copies | `in = out = state, prev = shadow` | `in = shadow, out = state, o = NULL, T = a` | +3 us per layer (0.77 MB more DRAM writes) |

The engine keeps each layer's step inputs (q, k, v rows, fa, b: 9.5 KB per row and layer; g is not needed). After
a replay the state is bitwise the state of a direct a-token step (test (f)). With out-of-place buffers the roles
alternate per step (two captured graphs, or the copies recipe with one graph). A replay node can also sit in the
graph with `d_count`: when everything was accepted (n = T) it costs 0.9 us per layer and writes nothing.

## Exact math (per token t, head h, channel d; "bf16(x)" = round-to-nearest-even)

1. Short conv + SiLU, separately for q, k, v (FP32): `a = fma(x[t], w3, fma(x[t-1], w2, fma(x[t-2], w1, x[t-3]*w0)))`
   (oldest tap first, x = fp32 of the bf16 input, positions < 0 of this call from `conv_state`);
   `y = bf16(a * sigmoid(a))`, `sigmoid(a) = 1/(1+exp(-a))`. (fla causal_conv1d: FP32 accumulation, bf16 store.)
2. L2 norm over the head's 128 channels, FP32, not rounded:
   `qn = y_q / sqrt(sum_d y_q^2 + 1e-6) * 128^-0.5`, `kn = y_k / sqrt(sum_d y_k^2 + 1e-6)`.
3. Gate (HF code computes it outside the kernel; note the double rounding):
   `gam = bf16(sigmoid(exp(A_log[d]) * (fp32(f) + dt_bias[c])))`, `g = bf16(-5 * gam)`, `alpha = exp(fp32(g))` FP32.
4. `beta = sigmoid(fp32(b[t,h]))` FP32 (`use_beta_sigmoid_in_kernel`).
5. Delta rule, FP32 state S[v][k] (state_v_first), per head:
   `S = S * alpha[k]` (decay along k) ; `u[v] = beta * (y_v[v] - sum_k S[v][k] kn[k])` ;
   `S[v][k] += u[v] * kn[k]` ; `o[v] = bf16(sum_k S[v][k] qn[k])` (o is rounded to bf16 like both fla paths).
6. Gated RMSNorm (FusedRMSNormGated, activation sigmoid, eps = rms_norm_eps 1e-5), FP32 over the 128 v-channels:
   `rstd = 1/sqrt(sum_v o^2 / 128 + 1e-5)`, `out = bf16(o * rstd * o_norm_w[d] * sigmoid(fp32(g_proj)))`.
7. Conv history: the last 3 raw inputs of (old history ++ this call's T tokens) per stream.

IEEE `/` and `sqrtf`, accurate `expf` everywhere (no fast-math).

**Differences from the references.**
- The fla **chunk** path (HF prefill, i.e. the golden) rounds `qn, kn` to bf16 (`l2norm_fwd` stores in the input
  dtype) and runs the intra-chunk algebra with bf16 tensor-core matmuls. Our FP32 recurrence is therefore at the
  chunk path's own noise floor: fla fused_recurrent vs fla chunk = o NRMSE 4.3e-3, S NRMSE 1.9e-3. We get exactly that.
- The fla **fused_recurrent** path (HF decode) uses the same FP32 math. It differs from ours only by Triton's
  approximate div/sqrt and the reduction order: 99.7% of o is bit-identical and S NRMSE is 1e-5.
- The HF decode path continues a chunk-prefill state, so it carries chunk-level noise.

## Kernels

Three launches (any T):

| kernel | grid x block | work |
|---|---|---|
| `kda_prep_kernel` / `_fa_` | (T, 12) x 128 | steps 1-4 (+ f from fa), writes qn/kn/alpha f32, y_v bf16, beta f32 [12][T] to the workspace; asks the L2 for S; copies the old conv history (shadow) |
| `kda_recur_kernel` | (128/RPB, 12) x 128 | step 5; thread (r, j) holds `S[h][v0+r][4(i*TPR+j)..+3]` in registers (TPR = 4 threads per row, RPB = 32 rows per block, 48 blocks = one per GB10 SM). Per-token inputs come through 12-token shared tiles, double-buffered with `cp.async`. The lane reduction of `o_{t-1}` is merged with that of `S k_t` |
| `kda_norm_kernel` | (T, 12) x 128 | step 6 + conv-history roll (state only: (1, 12), roll only) |

Single launch (T <= 16), `kda_small_*_kernel` (4 compiled variants: output / state only x f given / f inside):
grid 12 (one block per head) x 512 threads = 128 rows x 4 lanes. The block asks the L2 for its 64 KiB of S, does
steps 1-4 for all T tokens into shared memory (a warp = one token x 32 channels), then loads S into registers, runs
the same per-token function as `kda_recur_kernel`, the gated norm, the history roll, and stores S.

Both paths call the same device functions with the same reduction orders (and `__fmul_rn` where a contraction
could differ), so they are bitwise identical (test (e)); the dispatcher takes the faster one.

What the GB10 measurements taught (they changed the code):

- **The SM issues in order and an L2 / DRAM round trip costs 0.4-0.6 us.** A load that sits behind arithmetic
  depending on an earlier load becomes its own serialized round trip. The first single-launch kernel loaded the
  16 f_b weight words between FMAs (16 rounds per token) and each conv loaded its taps after the previous conv
  had finished. Now every load of a (token, channel) is issued as one batch (`kda_load`), the f_b row in two
  batches, the history roll loads everything before the first store.
- **512 threads allow 128 registers per thread.** With S (32) live during the prep phase the kernel spilled; S is
  now requested from the L2 at entry and loaded after the prep phase, and the f / fa options are compile-time
  variants.
- **A cold state update is DRAM-bound**: 0.77 MB of S read + 0.77 MB written back per layer = 6.7 us at the DRAM
  rate, out of 9.8 us. A shadow copy is one more 0.77 MB write (+3 us); out-of-place costs nothing. L2 hints
  issued by a launch that itself streams from DRAM (the f_a / b projection) gain nothing.

## Results (node-6, GB10, layer 1 real weights, eval row 0 = 2048 real tokens through input_layernorm)

Goldens: `~/expertatlas/kimi31/engine_golden/kda/` (32 tensors + manifest.json). `tests/kda/run_all.sh`: **169/169 PASS**.

| check | max abs | NRMSE | cosine |
|---|---|---|---|
| (a) T=2048 o vs HF chunk golden | 9.8e-4 | 4.29e-3 | 0.9999908 |
| (a) T=2048 o vs fla recurrent | 2.4e-4 | 1.84e-4 | 0.99999998 (99.7% bit-exact) |
| (a) S[2048] vs HF chunk golden | 1.3e-3 | 1.88e-3 | 0.9999982 |
| (a) S[2048] vs fla recurrent | 9.1e-6 | 1.16e-5 | 1.0000000 |
| (b) 1000 + 8x T=1, decode o vs HF chunk golden | 4.9e-4 | 4.31e-3 | 0.9999909 |
| (b) decode o vs fla recurrent | 3.1e-5 | 9.6e-5 | 0.999999995 |
| (b) S[1008] vs HF chunk / fla recurrent | 6.8e-4 / 5.2e-6 | 2.09e-3 / 6.6e-6 | 0.9999978 / 1.0 |
| (c) T=16 continuing (b): o vs HF chunk / fla rec | 4.9e-4 / 3.1e-5 | 4.27e-3 / 7.5e-5 | 0.9999909 / 0.999999997 |
| (c) S[1024] vs HF chunk / fla recurrent | 6.0e-4 / 5.4e-6 | 2.05e-3 / 6.8e-6 | 0.9999979 / 1.0 |
| (d) calls T = 700,2,1,3,16,302: o / S vs fla rec | 2.4e-4 / 5.4e-6 | 1.43e-4 / 6.8e-6 | 0.99999999 / 1.0 |
| (e) single launch vs 3 launches, T = 1,2,3,4,5,8,16: o, S, conv | bitwise equal (21 checks) | | |
| (f) rollback, (T, a) = (2,1) (4,1) (4,3) (8,5) (16,1) (16,2) (16,9) (16,15): shadow == old state, o[0:a] == direct step, replay == direct step for copies / out of place / device count, n = T no-op, n = 0, T = 64 with a = 40 through the 3-launch path | bitwise equal (101 checks) | | |
| (g) fa, b of the projection launch vs exactly rounded sums | 0 differences | | |
| (g) f inside vs f given, T = 1, 4, 16: o and S | 0 differences | | |
| (g) projection launch + step, 8x T=1 + T=16: o / S vs fla recurrent | 1.2e-4 / 8.4e-5 | 9.2e-4 / 2.0e-4 | 0.9999996 / 0.99999998 |

Limits: vs fla recurrent o NRMSE <= 3e-3, S <= 1e-4 (1e-3 in (g)); vs the HF chunk golden NRMSE <= 2e-2, cos >= 0.9998.
(g) is looser on S because the goldens were made with torch's b_proj GEMM, which is only bf16-accurate for a
12-row matrix (86 of 192 values differ from the exactly rounded sums, NRMSE 3.1e-3); ours are exact.

### Timing

All in a CUDA graph holding the calls of 69 layers, every layer with its own state (55 MB > 24 MB L2: every state
comes from DRAM), fastest of 30 launches on an idle GPU, us per layer call. Repeatability about +-0.5 us.

KDA core only (step inputs hot, parameters shared):

| us per layer, T = | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| step, in place (default dispatch) | 10.0 | 11.0 | 11.9 | 13.8 | 16.5 |
| step, in place + shadow copies | 13.3 | 13.4 | 15.0 | 16.0 | 19.8 |
| step, out of place (A -> B) | 10.2 | 11.1 | 12.0 | 13.6 | 16.7 |
| replay, state only, a = T | 9.6 | 9.8 | 10.5 | 13.2 | 15.9 |
| single launch forced | 9.9 | 10.9 | 13.2 | 17.6 | 26.3 |
| 3 launches forced | 11.6 | 11.3 | 11.9 | 13.8 | 16.5 |
| stage 1 (3 launches, before the load batching) | 15.4 | | | | |

Replay (state only, shadow -> state) for a = 1..15: 9.5 9.8 10.0 10.5 11.6 12.0 12.5 13.1 13.3 13.6 14.1 14.5 14.8
15.3 15.6 us per layer (0.65-1.1 ms for the 69 layers). Replay node with a device count that says "all accepted":
1.0 us per layer.

Projections + core, every layer with its own cold f_a / b / f_b weights, conv weights, dt_bias and state
(3.2 MB per layer), fastest of 40 interleaved launches:

| us per layer, T = | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| projections: cuBLAS x3 (fa, f, b) | 26.2 | 60.8 | 22.5 | 24.0 | 24.5 |
| projections: `k31_bf16_linear2` (fa, b), one launch | 17.1 | 18.0 | 18.9 | 21.7 | 28.0 |
| cuBLAS x3 + `k31_kda_forward` with 3 launches (the host before stage 2b) | 40.9 | 73.1 | 36.1 | 38.1 | 41.2 |
| `k31_bf16_linear2` + `k31_kda_step` with f inside (default dispatch) | **31.3** | **33.1** | 35.4 | 39.6 | 50.4 |
| same + L2 hints for S / conv / params in the projection launch | 31.8 | 33.6 | 35.7 | 38.8 | 51.6 |

So: T <= 4 use the projection launch + f inside (T = 1: -9.6 us per layer = -0.66 ms per token over 69 layers;
T = 2: cuBLAS has a 60 us outlier at M = 2); T >= 8 the three cuBLAS GEMMs + f given are faster today. The cuBLAS
rows move by about +-5% between runs, ours by +-2%.

Per kernel, eager launches on one L2-warm state (`bench_kda`): prep 4.0, recur 5.2, norm 3.7 us at T=1 (each
includes about 3 us of launch); single launch 8.3 / 9.3 / 11.4 / 16.1 / 24.6 us at T = 1 / 2 / 4 / 8 / 16.
Registers per thread: single-launch kernels 110-128 (limit 128), prep 46 / 60, recur 122.

Prefill T=2048: 1.01 ms per layer-rank call (prep 0.32 + recur 0.60 + norm 0.05), about 70 ms per 2048-token prompt
over 69 layers; the recurrence runs at 0.295 us/token.

Recurrence at T=2048 in us/token (`bench_tpr.sh`). A = synchronous tile staging, two reduction rounds.
B = cp.async double buffer + merged reduction (current). C = warp-specialized fusion of prep into the scan (rejected).

| TPR (rows/block) | A, TT=16 | B, TT=8 | B, TT=12 | C, TT=12 |
|---|---|---|---|---|
| 4 (32) | 0.412 | 0.293 | **0.294** | 0.74 |
| 8 (16) | 0.435 | 0.323 | 0.315 | 0.65 |
| 16 (8) | 0.730 | - | 0.455 | 1.13 |
| 32 (4) | 1.105 | - | - | - |

## vs TensorFold (`gdn.cu`, `scan_rows.cu`)

What TensorFold does well:
- `gdn.cu` (gated delta net, scalar decay per head) keeps the state V-first `[head][v][k]`, a warp per R = 8 rows,
  and each lane holds 4 contiguous k (float4).
- It prefetches the next token's inputs into registers.
- Its `spread_sum` transposed butterfly reduces 2R partials at once and folds the deferred output reduction of
  token t-1 into the k·S reduction of token t.
- It has tree verification with state slots in shared memory, plus a replay kernel that commits the accepted path.
- `scan_rows.cu` (Mamba-2) uses 4 threads per row, 32 rows per block and 16-step shared tiles staged synchronously.

Adopted (re-derived, own code):
- The V-first float4 row layout.
- The pending-output merge, formulated for TPR-lane row groups: one xor exchange splits the two sums between
  half-groups, then log2(TPR)-1 levels, then one broadcast.
- 4 threads x 32 rows per block with shared token tiles.

Done differently, and why:
- **Per-channel decay.** KDA has a 128-vector exp(g) per token, not a scalar, so three 128-vectors per token are
  staged. exp, conv, L2 norm and the gate run once in a fully parallel prep pass, off the serial path.
- **Staging is overlapped.** cp.async double-buffered tiles replace scan_rows' synchronous staging and gdn's
  per-token global loads. Each tile is fetched once per block from L2.
- **GB10 decomposition.** 12 heads x 4 row-blocks = 48 blocks, one per SM. That beats 96 or 192 blocks, which
  multiply L2 re-staging and shuffle levels.
- **Self-contained exact math.** Conv, L2 norm, gate double rounding, beta and the gated norm are all included,
  with IEEE FP32 ops. TensorFold's GDN expects prepared inputs.
- **Fusing prep into the scan was measured and rejected.** Producer warps would redo the head-wide conv/norm/gate
  4-8x per head: 0.65-0.74 vs 0.29 us/token.

Numbers: the TensorFold kernels solve different recurrences (scalar-gate GDN, Mamba-2), so I made no direct A/B
run. The ablation above isolates the ideas. Synchronous staging (scan_rows-like) is 0.41 us/token; cp.async plus
the merged reduction (gdn-like) is 0.29 us/token, 1.4x faster on GB10.

Stage 2b (rollback, single launch), again read-only:

- TensorFold's `replay_kernel` rebuilds the committed state from a saved start state and the accepted rows, with a
  separate destination, and reads the accepted length per stream from device memory. Adopted as ideas: the replay is
  a state-only scan from the saved state into the live one, and the count can come from device memory, so the
  replay node is a fixed part of the graph.
- Different: TensorFold keeps the prepared per-token tensors (k, v, g, beta) of every layer for the replay; KDA's
  prepared inputs are three FP32 128-vectors per head and token (21.5 KB per row), so we keep the raw bf16 rows
  (9.5 KB per row) and redo conv / gate / L2 norm inside the same launch.
- Different: no shared-memory state slots / tree plan. For single-chain speculative drafting, a
  rejected suffix is handled by one replay; the old state comes for free from out-of-place stepping instead of a
  snapshot copy.
- gdn.cu loads the next token's inputs into registers while it works on the current one. On GB10 the same rule
  generalizes ("issue every load before the first use that could block it") and was worth more than the launch
  count: it is what brought the cold T=1 step from 15.4 to 9.8 us.

## Commands (node-6)

This tree syncs to its own copy `node-6:~/expertatlas/kimi31/engine-a2` (own build directory): `tools/kdock.sh` of the
integration tree `engine-int` syncs with `--delete` into `~/expertatlas/kimi31/engine`, which swaps the sources (and shares
`build/`) under a running build or test of this tree.

```
K31_NAME=k31-a2-gold  tests/kda/a2dock.sh 6 'python3 tests/kda/gen_golden.py --out /w/engine_golden/kda'
K31_NAME=k31-a2-test  tests/kda/a2dock.sh 6 'tests/kda/run_all.sh'      # build + KDA suite + linear suite (waits for an idle GPU)
K31_NAME=k31-a2-bench tests/kda/a2dock.sh 6 'tests/kda/run_bench.sh'    # per-kernel times, registers
K31_NAME=k31-a2-bench tests/kda/a2dock.sh 6 'tests/kda/bench_tpr.sh'    # KDA_TPR / KDA_TT variants of the prefill path
```

node-6 is shared with other tests; the timing tables keep the fastest of many launches and `idle.sh` waits for an
idle GPU first. Knobs for experiments: `k31_kda_fused_max`, `k31_kda_fused_max_state` (kda.cu).

## Known limitations / next steps

- Prefill is a sequential time loop, about 0.3 us/token for the recurrence. A chunked (WY / tensor-core)
  algorithm is the planned stage-2 optimization. prep at T=2048 is bandwidth-bound (writes 44 MB of FP32
  intermediates).
- Verify steps with T >= 3 take the 3-launch path: the single-launch kernel computes a head on one SM and costs
  about 1.1 us per extra token (3 launches: 0.3). A cold T=1 step is within 3 us of its DRAM traffic (6.7 us).
- The f_a / b projection launch is scalar and grows with M (17 us at M=1, 28 us at M=16; cuBLAS 23 / 21). For
  T >= 8 the three cuBLAS GEMMs + `f` given are faster today (tables above); a tensor-core inner loop in
  kernels/linear is the next step.
- No tree verification (one drafted chain). Single sequence (B = 1) only.
- Stage-1 ideas that did not survive measurement: prefetching S a layer ahead (the layer's own weight streams
  flush the L2), L2 hints from the projection launch (DRAM-bound already).
