# kernels/common — row-wise and elementwise ops

Entry points: `include/k31.h` section "common". Test: `make common-run` (tests/common/test_common.cu, CPU references in
double with the HF rounding points; `tools/kdock.sh 4 make common-run`).

## Exact math (vs `ref/model/tiny-random/modeling_kimi_linear.py`)

| op | reference | ours |
|---|---|---|
| `k31_rmsnorm(_ld)` | `KimiRMSNorm`: `w * (x.float() * rsqrt(mean(x^2) + eps)).to(bf16)` | same; sum of squares fp32 (block tree), `rsqrtf`, then `bf16(w * bf16(x r))` |
| eps | input/post/res/final/latent norms `rms_norm_eps` 1e-5; **q_a_layernorm, kv_a_layernorm 1e-6** (class default) | caller passes eps (host/fwd.cpp: 1e-6 for the two MLA norms) |
| `k31_attn_res` | `_apply_attn_res`: sources `cat(blocks, prefix)`; `k = v rsqrt(mean v^2 + eps)`; `score = sum(k * (norm_w * proj_w))`; softmax fp32; `probs @ v` fp32 -> bf16 | `score_s = rsqrt(mean v_s^2 + eps) * sum(v_s * weff)` (same value, the rsqrt factored out of the sum), max-subtracted softmax with `expf`, `out = bf16(sum_s p_s v_s)` fp32 in source order |
| `k31_situ` | `SituAndMul(4, 25)`: `(4 tanh(g/4) * sigmoid(g)) * (25 tanh(u/25))` on fp32 of bf16 inputs, one bf16 rounding | identical order, `tanhf` / `expf` (no fast-math intrinsics) |
| `k31_router_topk` | `sigmoid(F.linear(x.float(), W.float()))`; choice = score + bias; `topk(16)`; `w = score / (sum + 1e-20)` * 1.0 | logits from the caller's strict-fp32 GEMM; warp per row, 16 rounds of a warp argmax (lowest id on a tie); weight sum in descending-choice order |
| `k31_mul_sigmoid` | `attn * g_proj(x).sigmoid()` (bf16 sigmoid, then the bf16 product) | `bf16(a * bf16(sigmoid(g)))` |
| add / cast / embed | bf16 tensor ops | exact |

Test results (node-4, 2026-11-13): rmsnorm (7168, 1536, 512/576 strided, 3584, M=1) bit-exact; situ (384, 4224,
768 fused) bit-exact; mul_sigmoid, add, cast, embed bit-exact; router ids exact, weight rel err <= 2.4e-7;
attn_res nb 0..8, 15: NRMSE <= 3.8e-5, every element within 1 bf16 ulp or 1e-4 abs (outputs near zero from
cancellation). Timing: rmsnorm M=2048 271 us (326 GB/s), M=1 4.3 us; attn_res M=2048 nb=8 2.98 ms (two passes over
the sources, 176 GB/s), M=1 19 us.

## vs TensorFold (`glm53/native_ops.cu`, `glue.cu`)

What TensorFold does well and we take as the stage-2 target:
- **Fusion into the consumer.** `tf_glm53_n_rmsrot_*` fuses residual add + RMSNorm + the EXL3 input rotation
  (suh sign/scale + Hadamard) of up to three EXL3 linears that read the normed row, so the GEMM never re-reads or
  rotates its input. For k31 the same idea applies twice: the latent all-gather output (input of every routed
  expert's w1/w3) and, once non-experts are EXL3 (stage 2), every input/post norm.
- **Fixed-shape entry points** (`rmsnorm_d6144`, `_d2048`): the row length is a compile-time constant, the loop is
  fully unrolled, the row stays in registers between the two passes (one global read instead of two). Our kernels
  read the row twice (second read from L2 at decode, from DRAM at prefill).

Where ours is better / different on purpose:
- `k31_attn_res` has no TensorFold counterpart (GLM-5.3 has plain residuals); the sources go into the kernel by value
  (16 pointers in a param struct) — no device pointer array to keep in sync, nothing to upload per call, graph-safe.
- One generic strided RMSNorm covers every K3.1 width (7168, 3584, 1536, 512-of-576) with bit-exact results; the
  fixed-shape variants come only where a profile shows the row ops matter (decode: 4 us per norm x ~280 per token
  is ~1.2 ms of the 40 ms budget, so they will).
- Router top-k is one warp per row with the 896 scores in registers (28 per lane) — no radix passes, no shared memory,
  no sort; TensorFold's `topk_keys*` families target the much larger DSA index top-k.

Stage-2 plan: (1) row in registers + fixed H = 7168 (one read); (2) attn_res fused with the following RMSNorm
(the mixed row is exactly the norm input); (3) residual add fused into attn_res's prefix read; (4) rotation fused
into the latent gather for the EXL3 experts.
