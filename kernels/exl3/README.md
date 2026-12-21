# kernels/exl3 — EXL3 (module A1)

Own code. exllamav3 1.6.6 (`ref/exllamav3`) and the TensorFold-derived kernels of Expert Atlas were read as
references only; nothing is copied or ported (see "vs TensorFold" below for what was learned from them).

Files: `exl3.cu` (EXL3 matrices: reconstruct, linear, batch, one-launch linears, decode-once prefill linears),
`moe.cu` (device-side routed experts: decode, verify, prefill), `exl3_dev.cuh` (shared device helpers); tests in
`tests/exl3/` (`test_exl3.cu`, `test_ne.cu`, `test_moe.cu`, `test_pre.cu`, `bench_tf.cu`, probes `ipc_probe.cu`,
`lat_probe.cu`, `cluster_probe.cu`, `tma_probe.cu`, `occ_probe.cu`).

## Math

An EXL3 matrix W [k, n] (y = x W, x [M, k]) is stored as
`trellis int16 [k/16, n/16, 16K]`, `suh fp16 [k]`, `svh fp16 [n]` (+ an `mcg` int32 marker = codebook mcg).

    W = diag(suh) · H · W_hat · H · diag(svh)        H = block-diagonal 128x128 Sylvester Hadamard / sqrt(128)
    y = ((x ⊙ suh) H) · W_hat · H ⊙ svh

`W_hat` (the rotated-basis weights) is decoded from the trellis:

* tile (kb, nb) = rows 16kb.., cols 16nb.. of W_hat, 256 values, `16K` uint16 = `8K` uint32 words,
  word i = u16[2i] | u16[2i+1] << 16, the 256K-bit stream read **MSB first** across words.
* value p (0..255) = the 16-bit window ending at bit (p+1)K of the stream (circular: the tail-biting trellis).
* mcg codebook: `x = state * 0xCBAC1FED (mod 2^32); x = (x & 0x8fff8fff) ^ 0x3b603b60;`
  value = fp16(lo16(x)) + fp16(hi16(x)) (one fp16 RN add).
* position p of a tile, lane L = p / 8, j = p % 8: row = 2(L%4) + (j&1) + 8((j>>1)&1), col = L/4 + 8(j>>2) — lane L's
  8 values are exactly the mma.m16n8k16 B fragments (cols 0-7 and 8-15) of the tile. All 8 windows of a lane lie in
  the 64 stream bits ending at E = 8(L+1)K (7K + 16 <= 64 for K <= 6), i.e. in 2-3 words.

Bit-exact original-basis reconstruct = exllamav3 `get_weight_tensor()`: fp16 W_hat → fp32 `had @ w` (cuBLAS sgemm in
torch: a sequential FMA chain over j = 0..127 from 0, `had = ±fp32(1/sqrt(128))`) → fp16 → `* suh` (fp16 x fp16 in
fp32, one rounding) → the same on the right → `* svh`. `k31_exl3_reconstruct` reproduces exactly that chain
(sequential `fmaf`, same rounding points) — verified 0 mismatches on 7 real matrices, K = 2, 4, 5, 6.

## API (`include/k31.h`, EXL3 section)

| function | what |
|---|---|
| `k31_exl3_reconstruct(w, out, s)` | W fp16 [k, n], original basis, bit-exact with exllamav3 |
| `k31_exl3_reconstruct_rot(w, n0, nc, out, s)` | W_hat columns [n0, n0+nc) fp16 [k, nc] (rotated basis, exact codebook values) |
| `k31_exl3_workspace_bytes(w, M)` | 0 for M <= 64; M > 64: `M*k*2 + k*min(n,4096)*2` (256-aligned parts). Monotonic in M |
| `k31_exl3_linear(w, x, M, y, ws, s)` | y[M, n] fp32 = x[M, k] bf16 · W, any M >= 1 |
| `k31_exl3_linear_batch(items, count, k, n, K, s)` | many matrices of one shape in one launch (MoE decode), m <= 16 each |
| `k31_exl3_linear_bf16`, `k31_exl3_linear_multi`, `k31_exl3_gateup_situ` | one-launch decode / verify linears with bf16 / SiTU epilogues (stage 2b, section below) |
| `k31_exl3_set_cublas(handle)` | optional cuBLAS handle for the M > 64 path |
| `k31_exl3_prepare`, `k31_exl3_linear_pre` (+ `_prepared_bytes`, `_pre_workspace_bytes`) | prefill: W_hat decoded once, applied to any number of row chunks (section "Decode once" below) |
| `k31_moe_layer_init / _free`, `k31_moe_workspace_bytes / _min_bytes`, `k31_moe_experts_dev`, `k31_moe_prefetch` | routed experts of a MoE layer on the device (section "Routed experts" below) |

`k31_exl3_mat` is unchanged (host/fwd.cpp's calls stay valid). Added (new, additive): `k31_exl3_reconstruct_rot`,
`k31_exl3_set_cublas`, `k31_exl3_item` + `k31_exl3_linear_batch`.

Requirements: K in 1..6 (2, 4, 5, 6 verified; 1 and 3 untested — no such checkpoints), mcg = 1 (3INST / mul1 not
supported: K31_ERR_ARG), k and n multiples of 128, `trellis`, `suh`, `svh`, `x`, `y` **4-byte aligned** (the host
loader leaves tensors at file offsets, which are only 4-byte aligned — handled: TMA copies are widened to the
aligned-down 16-byte window and read at the misalignment offset), workspace 256-byte aligned (M > 64 only).
No device allocation, no synchronization. Deterministic (fixed summation order everywhere; split-K is reduced in
cluster-rank order). PDL: fused launches set programmatic stream serialization (the weight prefetch of a call
overlaps the previous kernel; x / y are touched only after `griddepcontrol.wait`); `K31_EXL3_PDL=0` disables.

## Paths of `k31_exl3_linear`

* **M <= 16: fused decode kernel** (one launch, no workspace, W never materialized).
  CTA = (matrix, NBC n blocks of 128 columns, one k split); grid = items × (n/128/NBC) × S; S <= 8 k splits form a
  thread-block **cluster** and are summed through DSMEM in rank order.
  * producer warp (1 thread): TMA bulk copies (`cp.async.bulk` + mbarrier `complete_tx`) of trellis rows into a ring
    of 2-4 slots of ~12 KB; when the CTA covers whole rows (n <= 512, e.g. the w1/w3 TP slices) a slot is **one
    contiguous copy of KG rows**.
  * consumer warps (NBC × WPN, 8; 12 for 3 whole-row n blocks at m <= 8): the input rotation `xh = fp16(H(x ⊙ suh))` of the split's k range into SMEM
    (warp FWHT, fp32), then warp (nbl, kq) takes k steps kq, kq+WPN, ... of every slot, decodes all 8 tiles of its
    n block (ILP 8) from SMEM words straight into registers and runs `mma.m16n8k16` with **W^T as A** (the decoded B
    fragments are W^T's A fragments as they stand) and **x^T as B** (n8 = token rows, ldmatrix from xh): one mma a tile
    for m <= 8, two for m <= 16. fp32 accumulation.
  * epilogue: warps of an n block summed in order into an fp32 [rows, 128] tile, cluster ranks summed in order,
    FWHT + `* svh / sqrt(128)`, fp32 y.
* **16 < M <= 64**: the fused kernel per 16 rows.
* **M > 64**: `xh = fp16(H(x ⊙ suh))` [M, k] → workspace; `W_hat` (4096-column chunks) → workspace; cuBLAS
  `GemmEx` fp16 × fp16 → fp32 y; then `y = H(y) ⊙ svh` in place.

## Accuracy

Metric: relative Frobenius error vs fp32 `x @ W_recon` (cuBLAS sgemm, pedantic fp32), `W_recon` = exllamav3
`get_weight_tensor()`. Ours: 4.4–4.7e-4 for every case and M (limit 1e-3); exllamav3's own forward: 5.0–6.3e-4.
Against the exact fp64 math (`((x ⊙ suh) H) W_hat H ⊙ svh`, M = 1): ours 2.0e-4, fp32 `x @ W_recon` itself 4.0–4.2e-4,
exllamav3 4.1–4.3e-4 — i.e. most of the 4.6e-4 is the fp16 rounding of W_recon, not ours. Our only rounding is
`xh` to fp16 (needed for the fp16 mma).

## Tests

    tools/kdock.sh 5 'tests/exl3/run.sh all'             # build + correctness (all goldens) + perf + layer
    tools/kdock.sh 5 'tests/exl3/quick.sh'               # small cases + perf + layer
    tools/kdock.sh 5 'make exl3-tf'                      # side-by-side with the TensorFold-derived kernels
    tools/kdock.sh 5 'tests/exl3/sweep.sh'               # plan sweeps (K31_EXL3_NBC / K31_EXL3_S / K31_EXL3_DBG=1)
    tools/kdock.sh 5 'make ne-run'                       # one-launch non-expert linears: bit regression + bitwise vs the sequences
    tools/kdock.sh 5 'tests/exl3/ne_perf.sh'             # their timing table (run on a free node)
    tools/kdock.sh 5 'make moe-run'                      # device MoE vs the host path, all 896 experts of L01 (decode + prefill)
    tools/kdock.sh 5 'tests/exl3/final.sh'               # everything of A1 (build, EXL3 goldens, layer batch, MoE)
    # stage 2c: A1's own remote tree (node-5:~/expertatlas/kimi31/engine_golden/exl3/src), so that a run never overwrites the
    # sources / objects the 8-rank engine runs from
    tests/exl3/a1dock.sh 'tests/exl3/final3.sh'          # build, bit regressions, every suite, all timing tables
    tests/exl3/a1dock.sh 'make pre-run'                  # decode-once prefill linears (bits, chunks, two streams, timings)
    tests/exl3/a1dock.sh 'tests/exl3/moe_phase.sh'       # MoE decode / verify: phases, engine-like (cold) timings
    tests/exl3/a1dock.sh 'tests/exl3/moe_prof.sh'        # where a CTA's time goes (%globaltimer stamps, -DMOE_PROF build)
    tests/exl3/a1dock.sh 'tests/exl3/ipc.sh 2'           # SM instruction throughput / the tile decode's cost
    # raw outputs of the stage 2c probes and of final3.sh: node-5:~/expertatlas/kimi31/engine_golden/exl3/stage2c/
    # goldens (exllamav3 1.6.6, real matrices) — already in node-5:~/expertatlas/kimi31/engine_golden/exl3/
    tools/kdock.sh 5 'python3 tests/exl3/gen_goldens.py /w/engine_golden/exl3'

`test_exl3 correct` prints, per case: reconstruct bit-exact (`mismatched 0`), decode(rot) bit-exact vs exllamav3's
inner reconstruct, linear rel_fro for M in {1, 2, 7, 16, 64, 2048}, misaligned-vs-aligned bitwise equality (M = 1, 16),
plus INFO lines (cuBLAS ref vs fp64 golden, exllamav3 forward, exact fp64 math). `perf`: M = 1 / 16 timings with
>= 512 MB of rotating trellis copies (every call L2-cold), stream and CUDA graph. `layer`: 16 experts × {w1, w3, w2}
TP slices of layer 1 (real), the host's 48-call sequence vs 2 batched launches, plus batch-vs-single agreement.

Cases (goldens): `e2_w1_tp` `e2_w3_tp9` [3584, 384], `e2_w2_tp` [384, 3584] (K = 2 TP slices), `e2_w1_whole`
[3584, 3072], `e2_w2_whole` [3072, 3584], `k4_q_tp` [7168, 1536], `k4_q_whole` / `k5_q_whole` [7168, 12288],
`k5_o_tp` [1536, 7168], `k6_head_tp` [7168, 2048] (lm_head column slice).

## Performance (GB10, node-5, L2-cold, M = 1)

Measured 2026-11-13 with `test_exl3 perf` / `layer` / `bench_tf` (CUDA-graph replay, >= 512 MB of rotating trellis
copies so every call reads DRAM; effective GB/s = trellis bytes / time; DRAM peak 268 GB/s with TMA).

| matrix | K | trellis | M = 1 | M = 16 |
|---|---|---|---|---|
| expert w1 TP slice [3584, 384] | 2 | 336 KB | 8.0 µs (43 GB/s) | 12.6 µs |
| expert w2 TP slice [384, 3584] | 2 | 336 KB | 5.9 µs (58 GB/s) | 10.0 µs |
| q_proj TP slice [7168, 1536] | 4 | 5.25 MB | 25–28 µs (199–217 GB/s) | 58 µs |
| o_proj TP slice [1536, 7168] | 5 | 6.6 MB | 34.9 µs (197 GB/s) | 63 µs |
| lm_head slice [7168, 2048] | 6 | 10.5 MB | 48.5 µs (227 GB/s) | 95 µs |
| whole expert w1 [3584, 3072] | 2 | 2.6 MB | 20.8 µs (132 GB/s) | 35 µs |

One layer's decode working set, 16 experts × {w1, w3 [3584, 384], w2 [384, 3584]} (real L01 TP slices, 15.8 MB):

| | M = 1 | M = 4 |
|---|---|---|
| 48 single `k31_exl3_linear` calls (host/fwd.cpp today) | 373 µs (44 GB/s) | 407 µs |
| `k31_exl3_linear_batch`: 32 × w1/w3, then 16 × w2 (2 launches) | **97 µs (170 GB/s)** | 104 µs |
|   of which w1 + w3 (10.5 MB, whole-row CTAs, 12 KB TMA slots) | 59 µs (186 GB/s) | 57 µs |
|   of which w2 (5.2 MB) | 41 µs (135 GB/s) | 50 µs |

Single small matrices are bound by launch + first TMA round trip + the cluster reduction (~5 µs), not bandwidth.
What limited bandwidth was the TMA copy size: 528-byte copies (one 8-tile row piece) top out near 150 GB/s;
whole-row slots (12 KB contiguous) reach ~200 GB/s (decode cost is hidden: skipping decode changes nothing).

## vs TensorFold

Read: Expert Atlas `glm53/ea_exl3_linear*.cu|cuh`, `ea_decode.cuh`, `ea_exl3_experts.cu`, `ea_grouped*.cuh`,
`ea_qmm_frag.cuh`, `ea_pe_*` (TensorFold 1.0.2 rewritten in better C). Measured both on node-5 with
`tests/exl3/bench_tf.cu` (their kernels compiled from a copy outside this tree, launched through their ABI; outputs
agree with ours to 2e-7, which validates the harness).

| test (M = 1, L2-cold, graph) | k31 | TensorFold-derived |
|---|---|---|
| K = 4 mcg [7168, 1536] | 25.4 µs (217 GB/s), 1 launch | 28.7 µs (192 GB/s), 2 launches (rot_in + linear), best of SK × WK |
| 16 × {w1, w3, w2} K = 2 | 96.7 µs, 2 launches, rotations in-kernel | 100.6 µs GEMVs only (+ rot_in / epilogues: 107.2 µs, 5 launches) |

Adopted as ideas (re-implemented): the **transposed walk** (decoded tile = W^T as the mma A operand, tokens as the
n8 B operand: one mma a tile up to 8 rows instead of two); **k-step-major warps** (a warp decodes the 8 tiles of a
k step against one x fragment: ILP 8, 1/8 of the x loads); 4-values-a-lane FWHT; fixed summation order everywhere
(deterministic results); xh in fp16 for the fp16 mma.

Done differently, and why:
* **TMA bulk copies into an mbarrier ring** (one producer warp) instead of 16-byte `ld.global.nc.v4` staged through
  registers and per-warp SMEM: no register cost for loads in flight, measured 268 vs 243 GB/s on GB10 (M0), and
  **whole-row slots** for n <= 512 (the TP expert slices) so a slot is one 12 KB contiguous copy. TensorFold's v4
  loads also need 16-byte-aligned trellis; ours handles the host loader's 4-byte alignment (aligned-down copies).
* **Input rotation inside the GEMV kernel** (per split, from bf16 x) instead of a separate rot_in launch + fp16 xh
  round trip through memory.
* **Split-K through a thread-block cluster + DSMEM** (<= 8 ranks, summed in rank order) instead of a global Z
  workspace + atomic counters (last block finishes) or separate epilogue kernels: no workspace, no counter state that
  must stay zero across calls, one launch.
* **PDL** on every fused launch: the next call's mbarrier setup and weight TMA overlap the previous kernel's tail.
* **Batch API over a host item array** (any matrices of one shape, own x / y / m each) instead of device-side expert
  grouping (pick → uids/members): k31's host knows the routing (fwd.cpp copies it), and TP8 slices make every expert
  one 336 KB matrix. TensorFold's device-side grouping is the better choice once routing stays on the GPU (CUDA graph
  of the whole step) — a stage-2 item.
* TensorFold's down projection fuses SwiGLU + the down input rotation into the gate/up epilogue, and the combine into
  the down epilogue; k31 keeps EXL3 generic (fp32 y) — fusing SiTU there is a possible next step.

Where TensorFold is still better: its grouped expert GEMV has no per-call host planning and can fuse the MoE epilogues;
our w2 batch (k = 384, many n blocks) reaches only ~135 GB/s (CTA imbalance / short CTAs), theirs is similar.

## One-launch linears with bf16 / multi / SiTU epilogues (stage 2b, `exl3.cu`)

For decode and verify (M <= 16 rows a launch; 16 < M <= 64 loops; more: `K31_ERR_ARG`, use `k31_exl3_linear`). No
workspace, deterministic, graph-capturable (same launch sequence for a given M).

| function | result | bitwise equal to |
|---|---|---|
| `k31_exl3_linear_bf16(w, x, M, out, ld_out, s)` | `out[M, n]` bf16 (row stride `ld_out` >= n, even) = bf16_rn(x W) | `k31_exl3_linear` + float->bf16 cast |
| `k31_exl3_linear_multi(w[], count, x, M, out[], ld_out, s)` | `count` matrices of one shape / K sharing x, own bf16 outputs, 4 a launch | `count` x (`k31_exl3_linear` + cast) |
| `k31_exl3_gateup_situ(wg, wu, x, M, out, s)` | `out[M, n]` bf16 = k31_situ(bf16_rn(x Wg), bf16_rn(x Wu)) | 2 x (`k31_exl3_linear` + cast) + `k31_situ` |

How the bits stay the same: an output's value depends only on the split plan (S splits, KC k steps a split, WPN warps
an n block) and on its own row; every launch above plans each matrix as `k31_exl3_linear` does alone and only changes
the epilogue (rounding, SiTU) and the grid (4 matrices = 4 x the CTAs). The fused kernel was generalized for this
(items with their own output pointer / row stride, epilogue modes, streamed input rotation, ring refills without a
producer warp) and checked against hashes of the pre-change `k31_exl3_linear` outputs on 19 real matrices x
M = 1, 2, 4, 8, 16 (`ne_dump check`, 95 / 95 equal).

* **multi**: nothing of the input rotation can be shared — suh(q) / suh(k) have the same signs but per-channel
  scale ratios in [0.905, 1.035] — so the four matrices are four items of one launch (384 CTAs for KDA q, k, v, g).
* **gate/up + SiTU**: two launches that stream side by side through PDL: the gate kernel waits for x, lets the up
  kernel start at once (`griddepcontrol.launch_dependents` right after its own wait) and writes bf16(x Wg) into `out`;
  the up kernel waits for the gate kernel only before its epilogue, where it replaces `out` by
  situ(out, bf16(x Wu)). One CTA holding both matrices (one launch) was measured too: 45 us instead of 33 us for the
  shared experts, because only one such CTA fits an SM. Without PDL (`K31_EXL3_PDL=0`) the pair runs back to back (49 us).
* **16 rows a launch** (also `k31_exl3_linear`, M = 9..16): the two-mma kernel needs ~120 registers a thread, so with
  a producer warp only one CTA an SM fits (64K registers an SM) — that was the 2x step from M = 8 to M = 16. Now
  that kernel has no producer warp (the warp that finishes a ring slot last refills it; bulk copies issued by 8
  lanes in one instruction) and the input rotation is streamed slab by slab (two 128-k buffers instead of the whole
  k range in SMEM): two CTAs an SM again. For M <= 8 the producer warp stays: measured faster (KDA q,k,v,g 122 vs
  129 us, latent up 12 vs 18 us).
* A row's bits do not depend on M or on the other rows wherever the split plan does not depend on M: all shapes of
  the engine except the layer-0 MLP and the head (their plan was tuned per M for SMEM; kept for bit equality).

### Measurements (node-5 = rank 1, real K5 / K6 TP slices, L2-cold: >= 512 MB of rotating trellis copies, CUDA graph, best of 3; `tests/exl3/ne_perf.sh` on a free node)

us a call (GB/s of trellis); "seq" = the sequence it replaces, same build (k31_exl3_linear + cast, + k31_situ).
Lower of two free-node runs; they agree within 3 % except three M = 8 / 16 cells of the 6.9 MB rows (up to 6 us apart):

| launch | trellis | M = 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| multi KDA q,k,v,g 4 x [7168, 1536] K5 | 27.5 MB | **123.6** (223) / seq 142.6 | 131.2 / 143.7 | 129.5 / 147.8 | 134.7 / 153.6 | 162.3 (170) / 180.3 |
| gate/up SiTU shared 2 x [7168, 768] K5 | 6.9 MB | **32.5** (212) / seq 52.3 | 32.9 / 52.7 | 34.0 / 58.2 | 35.2 / 61.1 | 42.1 / 74.2 |
| gate/up SiTU layer 0 2 x [7168, 4224] K5 | 37.8 MB | 181.6 (208) / seq 212.1 | 189.2 / 228.2 | 190.4 / 230.7 | 176.5 / 202.5 | 218.2 / 254.7 |
| bf16 MLA q_b [1536, 2304] K5 | 2.2 MB | 16.7 / seq 20.4 | 16.9 / 20.7 | 17.5 / 21.3 | 19.6 / 23.1 | 28.1 / 30.1 |
| bf16 MLA g [7168, 1536] K5 | 6.9 MB | 30.6 (225) / seq 35.9 | 30.6 / 36.9 | 31.9 / 37.1 | 33.9 / 39.5 | 40.3 / 42.9 |
| bf16 latent up [3584, 896] K5 | 2.0 MB | 13.5 / seq 17.8 | 13.7 / 17.9 | 13.2 / 19.1 | 15.8 / 20.8 | 22.3 / 27.3 |
| bf16 latent down [7168, 512] K5 | 2.3 MB | 14.9 / seq 16.3 | 15.4 / 16.5 | 16.4 / 18.6 | 17.8 / 20.6 | 24.9 / 26.9 |
| bf16 head [7168, 20480] K6 | 110 MB | 504.8 (218) / seq 509 | 525 / 514 | 530 / 511 | 542 / 549 | 956 (115) / 964 |
| fp32 KDA o_proj [1536, 7168] K5 (`k31_exl3_linear`) | 6.9 MB | 35.5 (194) | 35.8 | 37.9 | 41.6 | 57.6 |
| fp32 shared down [768, 7168] K5 | 3.4 MB | 20.1 | 20.2 | 21.7 | 23.1 | 31.4 |
| fp32 layer-0 down [4224, 7168] K5 | 18.9 MB | 94.8 (200) | 100.6 | 103.3 | 145.2 | 139.0 |

Before stage 2b the 16-row kernels ran one CTA an SM: KDA q,k,v,g as 4 x (linear + cast) took 275 us at M = 16
(now 162 in one launch), shared gate + up + SiTU 90 us (now 42), MLA g 67 us (now 40).

After the stage 2c decode change (same bits, `ne_perf.sh` rerun): multi q,k,v,g 123.9 / 155.8 us (M = 1 / 16), shared
gate/up 32.5 / 41.1, MLA g 30.4 / 39.3, latent up 12.2 / 21.2, latent down 14.7 / 24.2, head 481 / 900, o_proj
35.9 / 57.2 — the K5 matrices are memory-bound, so little changes.

### Integration (host/fwd.cpp, M <= 64; `lin()` keeps the BF16 GEMM / prefill fallbacks)

* `lin(..., y_f32 = 0)`: `if (M <= 64) return k31_exl3_linear_bf16(q, X, M, (BF16*)Y, N, E->s);` replaces
  `k31_exl3_linear` + `hk_f32_to_bf16` (MLA q_b, MLA g, latent up, latent down, head) — bitwise the same output.
* attention_kda: the four `lin()` of q, k, v, g ->
  `const k31_exl3_mat* w4[4] = {&l->nq[NQ_Q], &l->nq[NQ_K], &l->nq[NQ_V], &l->nq[NQ_G]}; BF16* o4[4] = {E->q, E->k, E->v, E->g};`
  `CK(k31_exl3_linear_multi(w4, 4, E->xn, M, o4, K31_A_R, E->s));`
* mlp_moe shared experts: `lin(sh_gate)`, `lin(sh_up)`, `k31_situ` ->
  `CK(k31_exl3_gateup_situ(&l->nq[NQ_SG], &l->nq[NQ_SU], E->xn, M, E->sa, E->s));` (E->sg / E->su are no longer written).
* mlp_dense: `CK(k31_exl3_gateup_situ(&l->nq[NQ_DG], &l->nq[NQ_DU], E->xn, M, E->sa, E->s));`
* o_proj, shared down, layer-0 down stay `k31_exl3_linear` (fp32 partial sums for the all-reduce).
* `k31_exl3_gateup_situ` is two launches whose second depends on the first through PDL only inside the call: keep them
  adjacent on the stream (they are, inside the function); graph capture keeps the programmatic dependency (tested).

### vs TensorFold (stage 2b)

TensorFold's linear kernel already has the two ideas the coordinator asked for, and they were adopted as ideas: several
layers of one input as "jobs" of one launch (their `ea_jobs`, 3 a launch; ours 4 items) and the output dtype decided
in the epilogue (their `y_dtype` + bias). Done differently: their gate / up of an MLP are two jobs whose SwiGLU runs
in a separate epilogue kernel over a split-K workspace; ours needs no workspace — the SiTU is the epilogue of the up
kernel, which reads the gate values the side-by-side gate kernel left in the output (PDL). Their kernels are
instantiated for 5 / 6-bit mul1 and 4-bit mcg, not 5-bit mcg, so they could not be timed on these K5 slices without
changing their code; the stage-1 comparison (K4: 25.4 us vs 28.7 us) is the closest measured point.

### What the hardware does (probes in tests/exl3: `tma_probe.cu`, `occ_probe.cu`, `cluster_probe.cu`)

* TMA bulk copies (pure streaming, one warp an SM): ~235-240 GB/s as soon as ~10 KB an SM are in flight, whatever
  the copy size (8 x 1.3 KB copies issued one after another by one thread: 235 GB/s); one 1.3 KB copy in flight at a
  time: 89 GB/s (0.7 us round trip). So small row pieces are fine; what limits a kernel is how many CTAs an SM hold.
* Occupancy is register-bound: 65536 registers an SM = ~24-28 warps at 72 registers, ~18 at 111. Two CTAs an SM of
  the one-mma kernel (9 warps, 72-80 registers) run at ~220 GB/s (K5, memory-bound: skipping decode + mma changes
  nothing); one CTA an SM tops out at ~150-170 GB/s even with 16 decoding warps.
* Thread-block clusters up to 12 CTAs launch (non-portable sizes 9..12 need the attribute); 13+ fail.
* An SM issues ~2.4 warp-instructions a cycle whatever the instruction (add, 32-bit multiply, 3-input logic, funnel
  shift, byte permute, fp16x2 add: 0.42-0.5 cycles each; `ipc_probe.cu`), an mma.m16n8k16 every 4 cycles next to
  them (it costs no instruction slot), and it is saturated from ~8-12 resident warps on. A decode kernel's compute
  speed is therefore its SASS instruction count a tile, not its occupancy: the K = 2 tile went from 53 to 43
  instructions (22.5 -> 16.9 SM cycles = 130 tiles/us an SM = 398 GB/s of K2 trellis) by (a) keeping the codebook's
  mask / xor constants in registers the compiler cannot fold (kernel arguments): one LOP3 instead of two, (b)
  extracting the 8 states with 3 shifts + 8 byte permutes instead of 7 shifts + 8 masks. Bitwise the same values.
* A clustered launch runs at most **two CTAs an SM** (96 at once) whatever the kernel's occupancy
  (`cudaOccupancyMaxActiveClusters` = 96 / cluster size; `cluster_probe conc`); plain launches reach 4 an SM with
  7-warp CTAs. Clusters of 8 or 3 x 64 CTAs therefore ran in two waves.
* Page translations: 2 MiB pages, the GPU keeps 8192..16384 of them (16-32 GiB), a miss costs 2.2-3.5 us and up to
  ~10-20 us when 100-200 CTAs miss at once; a finished walk serves every SM, and `prefetch.global.L2` /
  `cp.async.bulk.prefetch.L2` start it (`lat_probe.cu`). A decode step goes through ~100 GB of weights, so the
  non-expert matrices (the same ~3300 pages every token) stay known, the routed experts' pages do not.
* A small load issued behind the bulk-copy streams waits for everything in flight (96 CTAs x 24 KB of ring = 2.3 MB =
  ~9 us at 250 GB/s). So ring depth is latency for everybody else, and a CTA should ask for its scale vectors / input
  rows before its producer starts the stream.
* L2 prefetch of the trellis ahead of the bulk copies (rolling 48 KB a CTA, or w2 during gate/up) made the MoE slower
  (M = 1: 107 -> 121-128 us): total DRAM traffic is the same and the deeper queue delays the latency-critical loads.
  Bulk copies do read through L2 (with the decode switched off, a routing repeated every call streams the M = 1
  gate/up trellis in 21 us instead of 60).
* DRAM carries ~190-210 GB/s of mixed read + write traffic in these kernels (reads alone 235-250, writes ~196).
* `nvidia-smi` utilization keeps its last value when no process is left (96 % on an idle GPU): idle = power < 14 W.
* Another container on the node (the engine's own runs, RoCE tests) costs 30-50 % of the bandwidth: timings above
  are from runs during which no other container was up (checked from the host around every run).

## Decode once, apply to row chunks (prefill linears, `exl3.cu`)

For a prefill that runs its rows as several chunks (wavefront over the layers), the M > 64 path is split:

| function | what |
|---|---|
| `k31_exl3_prepared_bytes(w)` | `k * n * 2` (256-aligned): the decoded matrix |
| `k31_exl3_prepare(w, what, s)` | W_hat (rotated basis, fp16 [k, n]) once a matrix (= `k31_exl3_reconstruct_rot` of all columns) |
| `k31_exl3_pre_workspace_bytes(w, M, bf16)` | `M * k * 2` (+ `M * n * 4` for bf16 output) |
| `k31_exl3_linear_pre(w, what, x, M, y, bf16, ws, cublas, s)` | y[M, n] fp32 or bf16 = x W for any M >= 1: input rotation, cuBLAS fp16 GEMM (fp32 accumulation, the same 4096-column pieces as `k31_exl3_linear`), output rotation |

An apply call writes only its own workspace and y and takes its cuBLAS handle as an argument (0 = the module's), so
chunks can run on different streams at once (`test_pre`: two streams with their own handles == sequential, bitwise).
Bits: fp32 output == `k31_exl3_linear` (M > 64 path) bitwise, bf16 == bf16_rn of it; a row's bits do not depend on
its chunk (1 x 2016 == 4 x 504 bitwise) except for the layer-0 MLP gate / up (n = 4224: cuBLAS computes the
128-column remainder differently for another M, <= 4.4e-6 relative).

Measured (node-5, `make pre-run`, ms; "today" = `k31_exl3_linear`, which decodes in every call):

| matrix | fp16 | decode | apply M = 504 | 1008 | 2016 | decode + 4 x 504 | today 4 x 504 |
|---|---|---|---|---|---|---|---|
| KDA q / k / v / g [7168, 1536] K5 | 21 MB | 0.109 | 0.225 | 0.369 | 0.979 | 0.90 | 1.31 |
| KDA o [1536, 7168] K5 | 21 MB | 0.092 | 0.292 | 0.585 | 1.269 | 1.24 | 1.70 |
| shared gate / up [7168, 768] K5 | 10 MB | 0.049 | 0.165 | 0.229 | 0.483 | 0.60 | 0.86 |
| shared down [768, 7168] K5 | 10 MB | 0.039 | 0.198 | 0.452 | 1.014 | 0.86 | 1.06 |
| latent up [3584, 896] K5 | 6 MB | 0.027 | 0.093 | 0.141 | 0.296 | 0.34 | 0.51 |
| layer-0 gate / up [7168, 4224] K5 | 58 MB | 0.339 | 0.528 | 0.965 | 2.140 | 2.41 | 3.71 |
| head [7168, 20480] K6 | 280 MB | 1.786 | 2.431 | 4.223 | 8.974 | 11.47 | 17.09 |

Integration: per layer `k31_exl3_prepare` each matrix the wave needs into a scratch area (`prepared_bytes`; ~150 MB
for the 10 matrices of a KDA + MoE layer, 280 MB for the head), then `k31_exl3_linear_pre` per chunk instead of
`k31_exl3_linear` (same arguments plus `what`, the bf16 flag instead of the cast kernel, a workspace of
`pre_workspace_bytes`, the stream's cuBLAS handle).

The same split for the **routed experts** does not pay and was not built: a decoded cache of one layer's routed TP
slices is 6.9 GiB fp16; writing it takes 48 ms and reading it once (the least a chunk's GEMMs must do) 32 ms at
231 GB/s (`MOE_DECODE_COST=1 test_moe DIR prefill`), while decoding the 2-bit trellis again for a chunk reads 0.86 GiB
and costs 5.7 ms for 504 rows (below). Decoding is cheaper than reading the decoded weights. What a chunked prefill
pays per chunk and layer is the trellis stream itself (0.92 GB = 3.7 ms at 250 GB/s); see the measurements for the
alternatives.

## Routed experts on the device (`moe.cu`)

`k31_moe_experts_dev(L, lat, ridx, rw, M, y, ws, ws_bytes, s)`: one MoE layer's routed experts for this rank, any M.
`y[M, d]` fp32 (overwritten, the caller all-reduces it) = sum over slots k (slot order) of
`rw[m,k] * w2_e(bf16(situ(bf16(w1_e x_m), bf16(w3_e x_m))))`, `e = ridx[m,k]` — the host path's roundings (k31_situ
formula, bf16 w2 input, fp32 w2 output, slot-order fma combine). No host reads or syncs: routing, grouping, gathers,
SiTU and the combine run on the GPU; fixed grid sizes for a given M, so it is CUDA-graph capturable (tested: replays
with new routing written into the captured buffers give the same bits as direct calls). Deterministic.

`k31_moe_layer_init(L, mats, 896)` builds the device table (`k31_moe_expert`: trellis / suh / svh of w1, w3, w2) from
host/model.cpp's `k31_exl3_mat experts[896*3]` (w1, w2, w3 order), checks shapes / K / alignment; `k31_moe_layer_free`.
Workspace: `k31_moe_workspace_bytes(L, M)` (M x 16 x {2 x 384 bf16 + 3584 fp32 pair plane} + unit lists, + the
gate/up partials for M <= 2; 0.4 MB at M = 1, 4.1 MB at 16, 496 MB at 2048) or anything >=
`k31_moe_workspace_min_bytes(L, M)` (160 MB at 2048: the pair plane is then done in column chunks, same bits).
**Changed in stage 2c:** M = 1, 2 now need the same layout as M >= 3 (before: only the 25 / 49 KB of g13).

`k31_moe_prefetch(L, ridx, M, s)` (optional, new): one small launch that starts the page-table walks of the routed
experts' weights (and pulls their scale vectors into L2 for M <= 4). Call it as soon as ridx is final — right after
the router's top-k, before the shared experts / collectives. In the engine every routed expert's pages are unknown to
the GPU at its first load (see "What the hardware does"); `k31_moe_experts_dev` starts the walks in its first kernel
anyway, but then its first CTAs wait for them.

### One sequence for every M (no thread-block clusters)

| kernel | CTA | what |
|---|---|---|
| route | one | per-expert counts -> units = (expert, <= 8 of its routed pairs; prefill <= 64), member lists; starts the page walks of the routed experts |
| gate/up | (unit, w1 or w3, k split) | the members' latent rows gathered and rotated in SMEM; trellis through a TMA ring; one CTA a matrix finishes `g13[pair][w1 or w3] = bf16(..)`; with k splits it stores its fp32 partial sums |
| reduce (k splits only) | warp = (pair, matrix, n block) | splits added in order, rotated, scaled, rounded -> g13 |
| down | (unit, n group) | w2 on bf16(situ(g1, g3)) computed while loading; a warp owns an n block and stores its fp32 sums as they are (rotated basis) into the pair plane |
| combine | warp = (row, n block) | the 16 slots' plane rows rotated and scaled (= the w2 outputs), fma chain in slot order -> y |

Plans (48 SMs; a CTA of 12 consumer warps + producer fits twice an SM, of 6 + 1 four times, a down CTA three times):

| M | gate/up | down |
|---|---|---|
| 1 | 3 k splits x 32 GEMVs = 96 CTAs of 13 warps (2 an SM), + reduce | 16 units x 7 n groups of 4 blocks = 112 CTAs (3 an SM fit) |
| 2 | 3 k splits x 64 = 192 CTAs of 7 warps (4 an SM), + reduce | 32 x 4 n groups of 7 blocks = 128 CTAs |
| 3 | 96 CTAs of 13 warps | waves of 144 |
| 4..6 | <= 192 CTAs of 7 warps: one wave | waves of 144 |
| 7..16 | 13-warp CTAs, waves of 96 | waves of 144 |
| > 16 | prefill kernels below | |

A grid that fits the GPU runs as one wave; later waves put two CTAs on the SMs that got free first while others
idle, so the plans avoid partial waves where they can. The kernels overlap through PDL: with one CTA a GEMV the
gate/up grid lets the down CTAs start as soon as it has started itself — they take the SM slots it frees, read the
unit lists (older than gate/up), start their trellis streams and wait only before they read g13. For M <= 2 the
down grid is one wave and is launched on the empty GPU instead (spread evenly: ~10 us faster than packed).
Inside a CTA the consumers ask for their scales and first input rows before the producer warp starts the stream.

**Prefill (M > 16): units of up to 64 rows** (`moe_big_body`). A consumer warp owns one 16-column strip of the output
and 8 row-group accumulators; a tile is decoded once and multiplied into ceil(rows / 8) row groups (one mma each,
the walk is compiled for every group count: straight-line code). The rotated inputs sit in SMEM in the mma's
B-fragment order, so a lane loads its operand with one 8-byte load. gate/up: CTA = (unit, matrix), 24 strips = the
whole output, input rotation streamed slab by slab, lat lines prefetched two slabs ahead; down: CTA = unit,
situ + rotation once, 14 passes of 16 strips, every pass straight into the plane. With the whole plane in the
workspace gate/up and down run as **one launch** (blocks 3i, 3i+1 = gate/up of unit i, 3i+2 = down of unit i - 48,
which waits for the done count of its unit): alone gate/up is bound by the SMs' instruction rate and down by memory.

Numerics vs the host path (host/fwd.cpp mlp_moe with k31_exl3_linear_batch / per-expert k31_exl3_linear): the
w2 + combine part is bit-identical for M >= 2 (M = 1: 2.8e-7, the host batch plan sums in another warp order); ~0.1 %
of the SiTU outputs differ by one bf16 rounding where g1 / g3 are summed in another order than the host's plan
(M = 1: identical), y rel_fro <= 1.4e-4. Down and combine give the same bits for every M and chunking; gate/up's
fp32 sum order depends on the plan (M = 1, 2, 3, 4..6, 7..16 above), and for prefill it does not depend on M or on
the other rows at all: rows 504..1007 of a 2016-row call == a 504-row call on them, bitwise (tested).
Member order inside a unit comes from atomics in the route kernel; it cannot change a bit (per-pair arithmetic is
position-independent) — repeated runs are bitwise equal.

### Integration (host/fwd.cpp)

Unchanged call: `CK(k31_moe_experts_dev(&l->moe, E->lat, E->ridx, E->rw, M, E->y32, E->ws, E->ws_bytes, E->s));`
1. Workspace: `k31_moe_workspace_bytes(&l->moe, M)` grew for M = 1, 2 (0.4 / 0.8 MB); sizing by the largest M of
   the engine (>= 3) needs no change.
2. New, optional: `k31_moe_prefetch(&l->moe, E->ridx, M, E->s)` right after `k31_router_topk` (before the shared
   experts / the front collective). Worth 3-14 us a layer at M = 1..4, ~25 us at M = 8..16 (table below).
3. Prefill in chunks: every `k31_moe_experts_dev` call streams the routed experts' trellis again (0.92 GB a layer);
   4 x 504 rows cost 22.9 ms against 10.4 ms for 1 x 2016. A decoded cache is far slower (above). If the wavefront
   keeps its chunks, let the expert stage be the one place where the chunks of a layer meet: collect the front
   outputs of all chunks, one `k31_moe_experts_dev` over all rows (rows are bit-independent of the call they are in),
   then send the chunks' results as before.

### Measurements (node-5, layer-1 TP slices of all 896 experts, random routing, `test_moe`, free node)

Decode / verify, us a layer. "warm" = CUDA graph of 64 calls with different routings (the layer's 1 GB stays known to
the GPU's page tables); "cold" = as in the engine: the experts' page translations evicted before every call (40 GiB
scrub, the kernels' own state and buffers touched again), one call between two time stamps; "+ prefetch" = cold with
`k31_moe_prefetch` 30 us before the call. Before = stage 2 (warm).

| M | before (warm) | warm | cold | cold + prefetch | us a row (warm) | host path |
|---|---|---|---|---|---|---|
| 1 | 117 | 101.3 | 107.3 | 104.4 | 101 | 156 |
| 2 | 216 | 187.5 | 194.0 | 185.7 | 94 | 235 |
| 4 | 380-392 | 331.4 | 347.7 | 334.0 | 83 | 404 |
| 8 | 655-668 | 628.4 | 648.9 | 627.4 | 79 | 704 |
| 16 | 1446-1469 | 1115.8 | 1140.2 | 1114.1 | 70 | 1312 |

Where the time is (us, `moe_phase.sh`): M = 1 gate/up 62 + down 38; M = 16 gate/up 733 + down 389. The M = 1 call
moves 16.5 MB (66 us at 250 GB/s); gate/up streams at 234 GB/s once its loop runs, down is bound by the SMs'
instruction rate. M = 16 moves 230 MB at 206 GB/s.

Prefill (one call a layer, stream, best of 3; "before" = stage 2 units of 16 rows; reference = the engine's
per-expert loop, 25 / 57 / 78 / 116 ms). Phases from separate launches (`K31_MOE_ONLY`):

| rows | before | now | route + gate/up | down | combine |
|---|---|---|---|---|---|
| 48 | 3.3 ms | 2.51 ms | 1.59 | 0.93 | 0.02 |
| 504 | — (512: 7.6) | 5.72 ms | 2.90 | 2.08 | 0.63 |
| 1008 | — | 7.17 ms | 3.22 | 2.73 | 1.24 |
| 2016 | 21.7 ms | 10.39 ms | 4.42 | 4.00 | 2.50 |
| 2048 | 22.1 ms | 10.78 ms | 4.47 | 4.03 | 2.52 |

At 2016 rows the call moves ~2.0 GB through DRAM — 0.92 GB of trellis, 0.92 GB of pair plane (written by down, read
by the combine: what the slot-order combine costs when the experts are walked once), 0.1 GB of g13 — at ~190 GB/s.
gate/up alone is bound by the SMs (a CTA: 108 us of walk for 5 row groups), down by memory (plane stores 2.0 ms of
its 4.0); in one launch they overlap (10.4 instead of 10.9 ms).

### Prefill, stage 2f: real routing, per-chunk combine, slab hand-over, int8 plane (2026-11-14)

Record: NAS `Kimi-K3.1-Pro-EXL3-2bit-20261113/eval/engine_k31_moe_20261114/`. The engine's real routing
(`K31_RIDX_DUMP`) is far more skewed than the test routings: a 7,680-row call has 137 rows an expert on average, up
to 4,900 for one expert, ~2,400 units of <= 64 rows. On it (test_moe `MOE_RIDX_FILE` + `MOE_PROBE` / `MOE_ONECALL` /
`MOE_PLANE8CMP`, `tests/exl3/rr_probe.sh`): call 23 ms = gate/up 12 + down 6.7 + combine 5.2 (alone; the merged launch
overlaps ~1 ms). A gate/up CTA costs ~55 us (one decode of the matrix) + 1.25 us a row (tensor peak); gate/up is
bound by the instruction issue (~2 warp-instructions a cycle an SM on GB10; 2.44 G instructions a call, the 2-bit
decode ~40 a 16x16 tile, `tests/exl3/ipc_probe.cu` modes 13/14). New: `k31_moe_experts_dev16_split` +
`k31_moe_combine16_rows` (the combine by row ranges, same bits; the engine posts each chunk's sums right after its
combine, K31_MOE_SPLITC), `K31_MOE_XB3` (default 1: three gate/up slab buffers handed over by mbarriers, same bits,
-1.7 % a call), `k31_moe_layer.plane16 = 2` (int8 pair plane with an fp16 scale a pair and 16-column strip, opt-in
K31_MOE_PLANE8=1 in the engine: -1.1 ms a call, y differs by 0.47 % rms), `K31_MOE_BDN=24` (24-warp down, same bits,
no gain). The prefill CTA stamps of test_moe_prof (`MOE_PROFONLY=1 K31_MOE_NOMERGE=1`) now report by unit size.

### Empty slots (ridx < 0), 2026-11-16

For PEX (pendant expert nodes: some experts of a layer are computed on another node), a slot can say "no expert here":
`ridx[m, k] < 0`, any negative value. On a TP rank the PEX-owned experts' slots get -1 (their weights are not loaded
there); on a PEX node every slot of an expert the node does not own. All entry points accept it (`k31_moe_experts_dev`,
`_dev16`, `_dev16_split` + `k31_moe_combine16_rows`, `k31_moe_prefetch`; every M, plan and plane) on a layer with
`k31_moe_layer.skip = 1`, which `k31_moe_layer_init` sets by itself when the table has absent experts (both PEX cases);
`K31_MOE_SKIP=1` or the host can force it.

| kernel | empty slot |
|---|---|
| route, touch (`k31_moe_prefetch`) | not counted, no member of any unit, no page walk; the lists hold the valid pairs only (`nunits` may be 0) |
| gate/up, down (decode grouped kernels incl. k splits; prefill strip kernels K = 2 / 3, merged launch, grouped prefill; all planes) | unchanged: they only see units, and units hold valid pairs |
| reduce (M <= 2) | the pair's warps skip (no table read, no g13 row) |
| combine, skip = 1 (fp32 / fp16 / int8 plane, fp32 and bf16 outputs, `k31_moe_combine16_rows`) | reads neither the table entry, svh, rw nor the plane row; enters the chain as `fma(-0, +0, acc)` = acc |

* Result: bit-identical to the same call with rw = 0 on a valid expert (finite output) — strictly, the slot-order chain
  skips the slot (`fma(-0, +0, acc)` leaves every acc unchanged, -0 included; rw = +0 on a valid expert does the same
  except for acc = -0, which a chain from +0 reaches only by an underflow). A row without a valid slot gives +0 (bf16 +0).
  rw of an empty slot is never read (the test passes NaN there).
* Rows without a valid slot, experts without rows and a call without any valid slot are fine; the grid sizes still
  depend on M only (graph capture unchanged). PDL: with no unit at all no down CTA would ever wait, and the down grid
  could then complete before gate/up; so in that case one down CTA (non-merged launches) still waits, and the reduce
  warps of empty pairs wait too, which keeps the combine's wait transitive over the whole sequence.
* Tables: nothing reads `tab[e]` of an expert that no valid slot routes. `k31_moe_layer_init` accepts absent experts
  (all three trellis pointers null: zero entry, may only be routed as an empty slot; sets skip); the shape comes from
  the first present expert; no expert present or a partly present expert: `K31_ERR_ARG`.
* Why a flag: route, touch, reduce, gate/up and down accept empty slots at no cost (one compare a pair; every one of
  their 27 kernels keeps its registers and code). The combine does not: any per-slot validity test in it (predicated
  loads, stand-in addresses + selects, launch bounds) makes ptxas hoist all 16 slots' loads (int8 plane 64 -> 128
  registers: half the CTAs an SM, +4-7 % for an int8-plane prefill call; +1.5-2 us at decode M = 1, +3 us at M = 8).
  So the combine has two compiled versions: skip = 0 is the code of before (every slot must be valid), skip = 1 the one
  above. Layers without PEX run exactly the old code.
* Found on the way (affects the code of before too): the combine read the pair plane through `const __restrict__`
  pointers, i.e. invariant `ld.global.nc` loads, which the compiler may lift above `griddepcontrol.wait` (the asm's
  "memory" clobber does not order them). The builds of before happen to keep every plane load after the wait, but two
  trial variants of the combine got them before it: wrong, run-to-run different sums at decode M = 8 / 16. `pe` / `psc`
  are now plain pointers (same registers and timing). The same pattern (`__ldg` / restrict loads of the predecessor's
  output after the wait) exists in the reduce kernel (gp) and in the gate/up -> down hand-over (`MOE_ROT_LDG`, g13);
  their current SASS orders them after the wait, but nothing in the source enforces it.

Test `tests/exl3/test_moe_skip` (`make moe-skip-run`; no file data: a synthetic layer of all 896 experts at the real
TP8 shape d 3584 / i 384, K = 2 and 3, random trellis words and signed scales, one blob with an expert's tensors side
by side, odd experts 8 bytes off 16-byte alignment). Every case: random routing, then empty slots by a pattern — 0 %,
10 %, 50 %, 100 %, "rows" (25 % of the rows without any slot + 10 %), "pex-node" (only experts e % 8 == 3 kept),
"tp-rank" (those removed) — with indices -1 / -2 / -896 / INT_MIN / -7 and NaN weights; the reference call has the
original experts with rw = 0 there and runs with skip = 0 (so the 0 % cases compare the two combine versions too). The
call with empty slots runs with skip = 1 on a table in which every expert that no valid slot routes is zero (null
pointers; a read would fault), after a `k31_moe_prefetch` on it. Compared bitwise on the GPU (output buffers set to
NaN first): `_dev` (whole plane and column chunks), `_dev16` (y + three bf16 segments; bf16 only), `_dev16_split` +
`k31_moe_combine16_rows` (second half first); prefill with the fp32, fp16 and int8 planes; rows without a slot checked
for +0. M = 1, 2, 3, 8, 16, 17, 64, 2016, 7936, uniform routing and (M = 8, 16, 64, 2016) skewed routing (24 experts:
multi-unit experts); M = 64 and 2016 also with `K31_MOE_NOMERGE=1`, `K31_MOE_NOBIG=1`, `K31_MOE_RB=96`,
`K31_MOE_ROT=0`, `K31_MOE_X16=1`. `test_moe_skip small` under `compute-sanitizer --tool memcheck`.
`test_moe_skip perf [skip]`: timings + output hashes (the synthetic layer times like the real one: M = 1 100.6 us,
2016 rows 10.44 ms, against 101.3 / 10.39 for layer 1 above).

Results (node-8, 2026-11-16; raw logs in the agent's scratchpad `moeskip/`): **262 cases, 2520 compared calls, all
bitwise equal** (K = 2 and 3); memcheck on the small set: 0 errors (29 cases); the build of before fails the small set
(layer init refuses absent experts, then an illegal address), so the test sees the old behaviour. Timings,
`test_moe_skip perf` on the synthetic K = 2 layer, before / after alternated 3 times (min .. max; graph of 64 decode
calls, best of 5; prefill best of 5 x 3 calls); the output hashes of every configuration are the same before and after,
skip 0 and 1:

| | before | after, skip 0 | after, skip 1 | skip 1, 10 % empty | 50 % | PEX node (7 / 8 empty) |
|---|---|---|---|---|---|---|
| decode M = 1 | 100.4 .. 101.0 us | 100.3 .. 100.6 | 102.0 .. 102.3 | 95.2 | 69.2 | 45.3 |
| decode M = 8 | 625.8 .. 629.6 us | 624.6 .. 627.4 | 627.2 .. 629.0 | 595.3 | 379.0 | 133.3 |
| prefill 2016, fp32 plane | 10.38 .. 10.42 ms | 10.37 .. 10.39 | 10.35 .. 10.58 | 9.76 | 7.30 | 1.58 |
| prefill 2016, int8 plane | 7.21 .. 7.41 ms | 7.20 .. 7.46 | 7.51 .. 7.53 | 7.40 | 5.86 | 1.41 |
| prefill 7936, fp32 plane | 30.57 .. 30.59 ms | 30.46 .. 30.58 | 30.31 .. 30.55 | 27.75 | 17.49 | 5.21 |
| prefill 7936, int8 plane | 22.23 .. 22.45 ms (9 runs) | 22.30 .. 22.50 | 23.50 .. 23.70 | 21.30 | 14.11 | 5.11 |

(M = 2 / 16 in the logs: skip 0 = before; skip 1 +0 / +3 us.) A PEX layer (skip 1) without empty slots pays the
combine's check (decode +1.6 us at M = 1, int8-plane prefill +4-6 %); with the empty slots of a TP rank (1 / 8 of the
experts on PEX nodes: ~12 % of the slots) it is already faster than before.

### vs TensorFold (stage 2 / 2c)

TensorFold's prompt experts (ea_prompt_experts.cu: route / gate|up + SwiGLU + next rotation / down + red.add or a pair
plane + combine) and its grouped decode GEMV (ea_grouped*: device-side uid / member grouping) were the references.
Adopted ideas: a one-CTA route kernel (histogram, scan, unit list, scatter); units of an expert's routed pairs; the
pair plane + slot-order combine for determinism; the SiTU applied between gate/up and down without a separate pass.
Done differently: SiTU is computed while the down kernel loads its input rows; member order from atomics is harmless
by construction (per-pair arithmetic is position-independent); the plane holds rotated-basis sums and the combine
does the output rotation (down needs no epilogue or barrier); k splits are plain CTAs + a reduce kernel instead of
clusters or a Z workspace with counters (a clustered launch is limited to two CTAs an SM here); prefill units of 64
rows with strip-owning warps and B-fragment-ordered inputs instead of 16-row units; gate/up and down of different
units in one launch; the page walks of the routed experts started from the route kernel. Not taken over: their
plane-free `red.add` accumulation (its order depends on scheduling; k31 needs slot order).

## Routed experts with the checkpoint's MXFP4 weights (`moe_mx4.cuh`, `mx4_fmt.h`, 2026-11-19)

**State: written, compiled for sm_121a (CUDA 13.0 nvcc on an x86 host), not yet run on a GPU.** The checks that need
no GPU pass (below); `make mx4-run` is the first thing to run on a node.

A layer whose table is built with `k31_moe_layer_init_mx4` (`k31_moe_layer.fmt = K31_MOE_FMT_MX4`) runs every
`k31_moe_*` call on its own kernels; the EXL3 kernels are untouched (their PTX is identical before and after, all 54
entry points compared). What stays shared: the route kernel (units, members, page walks), the workspace layout and
sizes, the plane formats, the PEX multi-slice call, the entry points and their contracts.

* **Weights**: the checkpoint's bytes, reordered (`tools/mx4_pack.py`): a TP8 slice [N outputs][K inputs] is blocks
  [K / 32][N / 16] of 272 bytes = two 16 x 16 tiles (the lane's 4 bytes are its four `mma` A registers in order) + the
  block's 16 scale bytes. w1 / w3 and w2 slices are 731,136 bytes each (the checkpoint's bytes of the slice).
* **Decode**: a 256-entry table in SMEM (byte -> two bf16 with exponent fields 1..4 and a "non-zero" flag in bit 0)
  and one multiply-add with the scale: `p + (p & 0x00010001) * (((s - 2) << 7) - 1)`. Bit for bit the checkpoint's
  dequant for scale bytes 2..252 (`mx4_cpu lut`: 64,256 pairs); the pack tool rewrites scale-0 groups to zeros and
  refuses the other values.
* **Arithmetic**: `mma.m16n8k16` bf16 x bf16 -> fp32, latents and activations in bf16 as they are: the operands of the
  reference (`ref/ours/ep_lib.py`). No rotations and no scale vectors: gate/up stores bf16(sum) into g13 from the
  accumulators, down stores its sums into the pair plane in the output basis, the combine is the fma chain alone.
* **Kernels**: one strip-kernel pair for every M. Gate/up: CTA = (unit, w1 | w3), 24 strip warps + a producer, the
  members' latent rows gathered slab by slab into B-fragment order (two slab buffers), a TMA ring of 3 slots x 2 k
  steps (13 KB each). Down: CTA = unit, a = bf16(situ(g1, g3)) for the whole k range once, passes of 16 strips, ring
  4 slots x 2 k steps. Units: up to 16 rows at M <= 16 (an expert's rows are one unit), up to 64 above. The merged
  launch (gate/up and down CTAs side by side) for prefill with the whole plane, as for EXL3.
  72 registers each, dynamic SMEM 73.1 KB (gate/up, 64-row units) / 85.1 KB (down), 48.5 / 48.3 KB at M <= 16.
* **Host**: `K31_XMX=1` (`host/model.cpp`) loads `index.tp<rank>.mx4.json` for its layers (`K31_XMX_LAYERS=A-B`,
  `K31_XMX_INDEX=TAG`); those layers load no EXL3 experts. A PEX pack directory may hold MXFP4 layers
  (`L??.q<Q>.safetensors`) beside EXL3 ones (`L??.s<r>.safetensors`); `host/pex.cu` tells them apart by the files.
  Layers of both formats can run in one engine (the workspace is sized over all layers).
* **Not there**: a decode-size kernel (M = 1 uses the 25-warp strip CTAs: one an SM), k splits, the host path
  (`K31_MOE_DEV=0` is refused), whole experts on a PEX node (`K31_PEX_WHOLE=1` is refused), rounding the activations to
  MXFP8 (design section 3.7).

Tests:
* `make mx4-cpu` / `mx4_cpu files ...` (no GPU): the table decode against the dequant for every byte and scale; packed
  files against their source; the strip walks emulated lane by lane (ring bytes, table, B-fragment buffers, `mma`
  fragment layout, epilogue columns) against direct products, bit for bit, for units of 1 / 7 / 8 / 9 / 64 rows.
* `tools/mx4_pack.py selftest | check` (no GPU): round trip of the block order; sha256 of every packed tensor against
  its source slice.
* `make mx4-run` (GPU, `tests/exl3/test_mx4.cu`): exact gate/up sums on the tensor unit, y against a host reference,
  run-to-run and row / unit / chunk independence, plane formats, bf16 outputs, empty slots, the multi-slice call.

## Limits / next

* Stage 2b: with 16 rows and more than one n block a CTA (o_proj, layer-0 down, head) the reduction buffer still
  keeps the CTA at one an SM (o_proj 57.6 us at M = 16 vs 35.5 at M = 1; head 956 vs 505 us): summing the warps of an
  n block in rounds instead of parking all partials would fix it. The refactor grew the one-mma kernel from 56 to
  72-80 registers: 13-warp CTAs (the K2 expert slices of `k31_exl3_linear_batch`, no longer used by the engine) lost
  their second CTA an SM (layer set 104 us instead of 97).
* Device MoE, decode / verify: M = 1 is 101 us warm (104-107 in the engine), not the 90 us target; M = 2..8 are
  94 / 83 / 79 us a row, not 75 (M = 16: 70). What is left at M = 1: five kernels in a row (route 2.5 us, reduce and
  combine ~3 us each), gate/up bound by DRAM (11 MB, 47 us) while down is bound by the SMs (17 us), and the CTAs of a
  grid ending 5-10 us apart. The next step would be one persistent kernel that claims (unit, phase) work items, so
  that w2 of finished units is decoded under the gate/up stream of the others (the prefill's merged launch does this
  statically) — estimated 75-80 us.
* Prefill experts: 10.4 ms at 2016 rows (target <= 10), bound by DRAM traffic of which the pair plane is 46 %.
  A plane-free combine would need the experts walked in an order that fixes every row's summation order.
* `k31_exl3_linear_pre`: the 128-column remainder GEMM of n = 4224 (layer-0 gate / up) is not row-independent in
  cuBLAS (4.4e-6); `k31_exl3_prepare` is the plain `k31_exl3_reconstruct_rot` (0.1 ms for 21 MB, 1.8 ms for the head).
* The fused non-expert linears still use clusters (two CTAs an SM, their plans assume it) and were only given the
  cheaper decode (head 505 -> 481 us, latent up 13.5 -> 12.2 us at M = 1; the K5 matrices are memory-bound).
* Single small matrices are latency-bound (~5–7 µs for a 336 KB expert slice: launch + TMA round trip + cluster
  reduction); MoE decode should use `k31_exl3_linear_batch` (host/fwd.cpp currently calls 48 single linears a layer).
* M = 17..64 runs the fused kernel once per 16 rows (re-reads the trellis, from L2); prefill per expert with
  M > 64 materializes W_hat (fp16) in the workspace and uses cuBLAS.
* K = 1 and 3 compile but have no golden; codebooks 3INST / mul1 are not implemented.
