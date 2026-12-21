// k31.h: shared constants, POD types and extern "C" entry points of the k31 engine (GB10, Kimi-K3.1-Pro, TP8, EXL3).
// Better-C rules: plain structs, free functions, no templates/classes-with-methods/lambdas/exceptions/RTTI.
#pragma once
#include <stdint.h>
#include "k31_tree.h"
#include <stdio.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define K31_H        7168
#define K31_D        3584      // latent MoE width
#define K31_I        3072      // routed expert intermediate
#define K31_E        896
#define K31_TOPK     16
#define K31_HEADS    96
#define K31_HD       128
#define K31_TP       8
#define K31_HEADS_R  12        // heads per rank
#define K31_A_R      1536      // 12 heads x 128 per rank
#define K31_I_R      384       // expert intermediate per rank
#define K31_QLORA    1536
#define K31_KVLORA   512
#define K31_TAIL     64        // MLA "rope" part (NoPE in K3.1: no rotation)
#define K31_QHD      192       // MLA q/k head dim (128 nope + 64 tail)
#define K31_VHD      128
#define K31_VOCAB    163840
#define K31_VOCAB_R  20480
#define K31_LAYERS   93
#define K31_BLOCK    12        // attn_res block size
#define K31_EPS      1e-5f
#define K31_SITU_B   4.0f
#define K31_SITU_LB  25.0f
#define K31_KDA_LB   (-5.0f)   // gate_lower_bound

#define K31_OK 0
#define K31_ERR_ARG  (-1)
#define K31_ERR_CUDA (-2)

#define K31_CUDA(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); return K31_ERR_CUDA; } } while (0)

static inline int k31_is_mla(int L) { return L == 92 || (L % 4) == 3; }

// ------------------------------------------------------------------------------------------------ EXL3 (kernels/exl3)
// One EXL3 matrix W of shape [k, n] (exllamav3 convention: y = x W, x [M, k], y [M, n]).
typedef struct {
    const int16_t* trellis;   // [k/16, n/16, 16*K]
    const __half*  suh;       // [k]  input-side sign*scale
    const __half*  svh;       // [n]  output-side sign*scale
    int k, n, K;              // K = bits per weight (2..6)
    int mcg;                  // 1 = mcg codebook (all k31 checkpoints)
} k31_exl3_mat;

#ifdef __cplusplus
extern "C" {
#endif

// Reconstruct W in the original basis as fp16 [k, n] (bit-exact with exllamav3 LinearEXL3.get_weight_tensor()).
int k31_exl3_reconstruct(const k31_exl3_mat* w, __half* out, cudaStream_t stream);
// y[M, n] (fp32) = x[M, k] (bf16) * W. workspace: k31_exl3_workspace_bytes(w, M) bytes.
size_t k31_exl3_workspace_bytes(const k31_exl3_mat* w, int M);
int k31_exl3_linear(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, float* y, void* workspace, cudaStream_t stream);
// EXL3 notes (kernels/exl3/README.md): K 1..6, mcg only, k and n multiples of 128; trellis/suh/svh/x/y 4-byte aligned.
// M <= 64 needs no workspace (k31_exl3_workspace_bytes returns 0); M > 64 uses cuBLAS (handle created on first use).
// Rotated-basis W_hat columns [n0, n0 + nc) as fp16 [k, nc] (row stride nc); n0, nc multiples of 128, out 16-B aligned.
int k31_exl3_reconstruct_rot(const k31_exl3_mat* w, int n0, int nc, __half* out, cudaStream_t stream);
// Optional: the cuBLAS handle (cublasHandle_t) the M > 64 path uses instead of its own.
void k31_exl3_set_cublas(void* handle);
// Batched decode (e.g. all routed experts of a layer): `count` matrices of one shape [k, n] and bit width K, each with its
// own x [m, k] / y [m, n], m <= 16 (0 = skip). `items` is a host array (passed by value, 64 a launch); no workspace.
typedef struct {
    const int16_t* trellis;
    const __half* suh;
    const __half* svh;
    const __nv_bfloat16* x;
    float* y;
    int m;
} k31_exl3_item;
int k31_exl3_linear_batch(const k31_exl3_item* items, int count, int k, int n, int K, cudaStream_t stream);
// One-launch decode / verify linears with fused epilogues (M <= 16 rows a launch; 16 < M <= 64 loops, more: K31_ERR_ARG),
// no workspace, deterministic, a row's bits do not depend on the other rows. x [M, k] bf16, out 4-byte aligned.
// (a) out[M, n] bf16 (row stride ld_out >= n, even) = bf16_rn(x W): bit-equal to k31_exl3_linear + a float->bf16 cast.
int k31_exl3_linear_bf16(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, __nv_bfloat16* out, int ld_out,
                         cudaStream_t stream);
// (a2) y[M, n] fp32 += x W (1 <= M <= 64, row stride n): bit-equal to k31_exl3_linear into tmp + y += tmp.
int k31_exl3_linear_add(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, float* y, cudaStream_t stream);
// (b) `count` matrices of one shape / K sharing x (KDA q, k, v, g): out[j][M, n] bf16 = bf16_rn(x W_j), 4 a launch;
//     each bit-equal to (a) on w[j].
int k31_exl3_linear_multi(const k31_exl3_mat* const* w, int count, const __nv_bfloat16* x, int M,
                          __nv_bfloat16* const* out, int ld_out, cudaStream_t stream);
// (c) out[M, n] bf16 = k31_situ(bf16_rn(x Wg), bf16_rn(x Wu)): bit-equal to 2 x (a) + k31_situ. Two launches that stream
//     side by side (PDL: the up kernel starts with the gate kernel and waits for it only before its SiTU epilogue).
int k31_exl3_gateup_situ(const k31_exl3_mat* wg, const k31_exl3_mat* wu, const __nv_bfloat16* x, int M,
                         __nv_bfloat16* out, cudaStream_t stream);
// Prefill with the decode shared by several row chunks: k31_exl3_prepare reconstructs W_hat once (rotated basis, fp16
// [k, n], k31_exl3_prepared_bytes(w) bytes, 256-B aligned); k31_exl3_linear_pre applies it to x[M, k] (bf16), any M >= 1:
// y[M, n] fp32 (bf16 = 0) or bf16 (bf16 = 1, row stride n) = x W, the arithmetic of k31_exl3_linear's M > 64 path
// (input rotation, cuBLAS fp16 GEMM with fp32 accumulation, output rotation; bf16 = the same sums rounded once).
// An apply call writes only its own workspace (k31_exl3_pre_workspace_bytes(w, M, bf16) bytes, 256-B aligned) and y, so
// chunks may run on different streams at once; cublas = the cublasHandle_t to use (one a stream if several host
// threads call; 0 = the module's handle, see k31_exl3_set_cublas).
size_t k31_exl3_prepared_bytes(const k31_exl3_mat* w);
int k31_exl3_prepare(const k31_exl3_mat* w, __half* what, cudaStream_t stream);
size_t k31_exl3_pre_workspace_bytes(const k31_exl3_mat* w, int M, int bf16);
int k31_exl3_linear_pre(const k31_exl3_mat* w, const __half* what, const __nv_bfloat16* x, int M, void* y, int bf16,
                        void* workspace, void* cublas, cudaStream_t stream);
#define K31_EXL3_FOLD_API 1
// Prefill linears with the EXL3 rotations folded into the decoded matrix (kernels/exl3/fold.cu, README "Rotations
// folded into the matrix"). k31_exl3_fold_prepare decodes `count` matrices that share their input (the same k, any n
// and K) ONCE into ONE matrix in the ORIGINAL basis, W[k][n] row-major (row stride n = the sum of the matrices' n),
// matrix j in columns [off[j], off[j] + w[j]->n):
//     W = bf16( suh[r] * svh[c] / 128 * WHT2_128x128(W_hat)[r][c] )     (both Hadamards and both sign / scale vectors,
//     fp32 until the one rounding; fmt K31_FOLD_BF16) or the same rounded to fp16 (K31_FOLD_F16).
// k31_exl3_fold_apply then runs a row chunk as ONE plain GEMM, y[M][n] = x[M][k] W (cuBLAS, fp32 accumulation): no
// input / output rotation per chunk and matrix. y is fp32 (y_bf16 = 0) or bf16 (1: bf16 of the fp32 sum, the rounding
// point of k31_exl3_linear_pre), row stride ldy >= n; matrix j's outputs are columns [off[j], ..) of every row (the
// consumers take y + off[j] with row stride ldy: no copy). x: bf16 rows of stride ldx >= k.
//   K31_FOLD_BF16: no workspace (workspace may be 0), bf16 x bf16 GEMM straight into y.
//   K31_FOLD_F16:  workspace k31_exl3_fold_workspace_bytes(f, M, y_bf16) bytes (256-B aligned): x cast to fp16, and
//                  for bf16 output the fp32 sums.
// wf: k31_exl3_fold_bytes(w, count) bytes, 256-B aligned. cublas: the cublasHandle_t to use (one a stream if several
// host threads call; 0 = a handle owned by fold.cu). An apply call writes only y (and its workspace), so chunks may
// run on different streams at once. A row's bits do not depend on its chunk (the GEMM is issued in column pieces for
// which cuBLAS computes a row the same way for every M; tests/exl3/test_fold.cu checks it bitwise).
// Results differ from k31_exl3_linear_pre at rounding level (bf16 weights: ~1e-3 of the output RMS; fp16: ~1e-4).
// Requirements as for k31_exl3_prepare: mcg, K 1..6, k and n multiples of 128, trellis / suh / svh 4-byte aligned.
#define K31_FOLD_BF16 0
#define K31_FOLD_F16  1
#define K31_FOLD_MAX  8
typedef struct {
    int k, n;                 // input width, total output width (row stride of W)
    int count, fmt;           // matrices folded, K31_FOLD_BF16 / K31_FOLD_F16
    int off[K31_FOLD_MAX];    // first output column of matrix j
    int nj[K31_FOLD_MAX];     // its width
} k31_exl3_fold;
size_t k31_exl3_fold_bytes(const k31_exl3_mat* const* w, int count);
int k31_exl3_fold_prepare(const k31_exl3_mat* const* w, int count, int fmt, void* wf, k31_exl3_fold* f, cudaStream_t stream);
size_t k31_exl3_fold_workspace_bytes(const k31_exl3_fold* f, int M, int y_bf16);
int k31_exl3_fold_apply(const k31_exl3_fold* f, const void* wf, const __nv_bfloat16* x, int ldx, int M, void* y, int ldy,
                        int y_bf16, void* workspace, void* cublas, cudaStream_t stream);

// Device-side routed experts of one MoE layer, any M (decode / verify M <= 16, prefill above), graph-capturable for a
// fixed M, deterministic:
// y[M, d] fp32 (overwritten) = sum over slots k (slot order) of rw[m,k] * w2_e(situ(bf16(w1_e x), bf16(w3_e x))),
// e = ridx[m,k] (k31_router_topk output, device), x = lat[m] (bf16 [M, d]); this rank's TP slices (w1/w3 [d, i], w2 [i, d]).
// 5 launches (M <= 2), 4 (M <= 16), 3 (prefill with the whole pair plane); routing, grouping, gathers, SiTU and the slot
// combine run on the GPU; workspace >= k31_moe_workspace_min_bytes(L, M) (256-B aligned), k31_moe_workspace_bytes for
// speed (every M needs unit lists + the pair plane: 0.4 MB at M = 1, 4.1 MB at 16, 496 MB at 2048).
// A row's result does not depend on the other rows of a prefill call (M > 16): chunks of a prompt give the same bits.
// M <= 16384 rows a call (K31_ERR_ARG above); the workspace grows with M (fp32 plane: 0.23 MB a row).
// Empty slots: ridx[m,k] < 0 (any negative value) = no expert in this slot, in every call below
// (_dev, _dev16, _dev16_split + k31_moe_combine16_rows, k31_moe_prefetch, any M and plane) on a layer with skip = 1
// (automatic when its table has absent experts, see k31_moe_layer_init). The slot is skipped: its rw, table entry,
// weights and plane row are never read, and y (and the bf16 outputs) get exactly the bits of the same call with
// rw[m,k] = 0 on a valid expert (finite output); a row without a valid slot gives +0. Rows without a valid slot,
// experts without rows and calls without any valid slot are all fine; the launches stay the same (graph-capturable).
// With skip = 0 every slot must be valid (the combine of before; the other kernels accept empty slots either way).
typedef struct {                  // one expert (device table entry); index 0 = w1, 1 = w3, 2 = w2
    const int16_t* tr[3];
    const __half* suh[3];
    const __half* svh[3];
} k31_moe_expert;
// (ARQ v3.2) residual D1 pool + per-layer rtab descriptor for K=2 base + 1-bit D1 (trellis/sign) or Direct R1(1b)/R2(2b).
#define K31_ARQ_RC_NONE       0
#define K31_ARQ_RC_TRELLIS    1
#define K31_ARQ_RC_SIGN       2
#define K31_ARQ_RC_TRELLIS_R2 3   // Direct R1(1b) / R2(2b) in single rtab: bit 30 set => K=2 (2 consecutive pool slots)
#define K31_ARQ_RC_PAIR_TCQ   4   // ARQ v4.0: 1.250 bpw (40 B/tile, 320 B/k-row) 128-entry quad-sym half2 2D-Trellis (W=7, 32st)
#define K31_ARQ_SLOT_K2_FLAG  0x40000000
#define K31_ARQ_SLOT_MASK     0x3FFFFFFF
typedef struct {
    const uint32_t* d1;           // D1 tile pool [cap_slots][slot_words] (32 B / 16x16 tile, 8 n-tiles/block)
    const __half*   d1s;          // 2D scale pool [cap_slots][scale_stride_h] (fp16, >=16 B slot-aligned)
    int slot_words;               // uint32 words per slot (w1/w3: 14336, w2: 1536 for TP8)
    int scale_stride_h;           // fp16 stride per slot
    int cap_slots;                // allocated slot capacity
} k31_arq_pool;
typedef struct {
    int rc;                       // K31_ARQ_RC_NONE / _TRELLIS / _SIGN
    int gn;                       // 128, 16, or 1 (gk = 128 fixed)
    const int32_t* rtab[3];       // device [n_experts * nbr_j]: D1 slot index in pool, or -1 (no D1); j=0 w1, 1 w3, 2 w2
    const int32_t* rtab2[3];      // (ARQ Way 2) optional D2 slot index in same pool, or -1 (NULL = D2 disabled, 2/3-bit only)
    int nbr_gu;                   // output 128-col blocks of w1/w3 on this slice (3 for TP8)
    int nbr_dn;                   // output 128-col blocks of w2 (28 for d=3584)
    k31_arq_pool gu_pool;
    k31_arq_pool dn_pool;
} k31_arq_layer;
typedef struct {
    const k31_moe_expert* experts;   // device [n_experts]
    int n_experts, d, i, K;          // 896, 3584, 384 (TP8 slice), bits (2..4)
    int plane16;                     // prefill (M > 16) only: 1 = the pair plane holds fp16 instead of fp32 (half its DRAM
                                     // traffic and workspace; every pair's sums rounded to fp16 once, combine in fp32 as ever).
                                     // k31_moe_layer_init sets it from env K31_MOE_PLANE16 (default 0); the host may set it
                                     // afterwards, before it asks for workspace sizes. Decode / verify (M <= 16) ignore it.
                                     // 2 = int8 with an fp16 scale a pair and 16-column strip
                                     // 44 % fewer plane bytes, whole plane only
    int skip;                        // 1 = slots may be empty (ridx < 0): combine kernels that skip them.
                                     // k31_moe_layer_init sets it when an expert is absent or K31_MOE_SKIP > 0; the host
                                     // may set it. 0 = every slot valid: the combine of before (~2 us faster at M = 1)
    int fmt;                         // K31_MOE_FMT_EXL3 (0) or K31_MOE_FMT_MX4: the checkpoint's MXFP4 weights
                                     // as MX4T slices (kernels/exl3/mx4_fmt.h, k31_moe_layer_init_mx4). An MX4 table
                                     // entry has tr[j] = the slice of matrix j and suh[j] = svh[j] = tr[j] (no scale
                                     // vectors; nothing may read them as scales). K is then 4 (nominal).
    const uint8_t* exp_fmt;          // optional device [n_experts]: 0=EXL3, 1=GTCQ32, 2=absent, 4..8=CF8 K2
    int cf8_fi;                      // 0=zero-padded, 1=uint16 init_state right after tr[j]
    uint8_t cf8_k2_mask;             // bitmask of present K2 rates (bit k2-4 for k2 in 4..8)
    k31_arq_layer arq;               // (ARQ v3.2) zero-initialized = disabled (RC_NONE); set via k31_moe_layer_set_arq
} k31_moe_layer;
#define K31_MOE_FMT_EXL3       0
#define K31_MOE_FMT_MX4        1
// a layer whose table holds both forms, expert by expert: EXL3 entries
// (its K) and MXFP4 entries (MX4T slices: suh[j] = svh[j] = tr[j], as k31_moe_layer_init_mx4 makes them; that is how
// the kernels tell them apart). One call: one route, the EXL3 gate/up / down kernels on the EXL3 experts' units, the
// MXFP4 ones on the MXFP4 experts' units (each skips the other form's), one combine that takes every slot in its own
// form (EXL3: rotation and output scales; MXFP4: the plane as it is). The pair plane must be whole (workspace >=
// k31_moe_workspace_bytes). k31_moe_layer_init_mix builds it.
#define K31_MOE_FMT_MIX        2
// 1.500 bpw zero-SHFL Blackwell ALU trellis (48 B/tile = 12 u32, L=32 zero-padded).
// Works for any TP width (TP8 i=384, TP4 i=768, full i=3072). MIX_GTCQ32 mixes EXL3 (hot VRAM) + GTCQ32 (dyn/cold) in one layer.
#define K31_MOE_FMT_GTCQ32     3
#define K31_MOE_FMT_MIX_GTCQ32 4
// 0.0% EXL3 multi-rate (K2 in 4..8 -> 2.0..4.0 bpw) non-circular 8-ALU/pair CF8 + GTCQ32 1.50b cold.
#define K31_MOE_FMT_MIX_CF8     5
// 100% VRAM-resident 1-bit Cold (EXL3 K=1 mcg or GTCQ32 K2=2) + dynamic Hot EXL3-2 (+ ARQ R1/R2 3/4-bit).
#define K31_MOE_FMT_MIX_1B_EXL3 6
#define K31_MOE_FMT_MIX_1B_GTCQ 7
#define K31_MOE_FMT_GTCQ32_1B   8
#define K31_GTCQ32_1B_K         10
#define K31_GTCQ32_K            15
#define K31_GTCQ32_TILE_BYTES  48
#define K31_GTCQ32_SCALE       (1774.0f / 262144.0f)
#define K31_CF8_K_BASE         20
#define K31_CF8_K(k2_)         (K31_CF8_K_BASE + (k2_))
#define K31_CF8_MULTI_K        29  /* CTA-uniform fused multi-rate CF8 (K2 in 4..8 in one launch) */
#define K31_FSEL_CF8_ANY       10  /* fsel matching any exp_fmt in [4..8] */
#define K31_CF8_C1             0x50627349u
#define K31_CF8_INV_ALPHA      6.324555320336759f
#define K31_EXP_FMT_EXL3       0
#define K31_EXP_FMT_GTCQ32     1
#define K31_EXP_FMT_ABSENT     2
#define K31_EXP_FMT_CF8(k2_)   ((uint8_t)(k2_))  /* 4=2.0b, 5=2.5b, 6=3.0b, 7=3.5b, 8=4.0b */
// mats: host array [n_experts * 3] in host/model.cpp's order (w1, w2, w3 per expert); allocates the device table.
// An expert whose three trellis pointers are all null is absent (PEX: zero table entry, never read; it may
// only be routed as an empty slot, ridx < 0; sets skip = 1); the shape comes from the first present expert (none
// present: K31_ERR_ARG).
int k31_moe_layer_init(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts);
// the same table for MXFP4 experts: blobs = host array [n_experts * 3] in the same order (w1, w2, w3) of
// device pointers to the MX4T slices (tools/mx4_pack.py; w1 / w3 [i outputs][d inputs], w2 [d outputs][i inputs],
// (d / 32) * (i / 16) * 272 bytes each, 16-byte aligned); three null pointers = an absent expert. i = 384, d a multiple
// of 256 (K31_ERR_ARG otherwise). Every k31_moe_* call below then runs the MXFP4 kernels (kernels/exl3/moe_mx4.cuh):
// bf16 operands (the checkpoint's values exactly), fp32 sums, one strip-kernel pair for every M; the same contracts
// (workspace sizes, empty slots, plane formats, a row's bits independent of the other rows of the call).
int k31_moe_layer_init_mx4(k31_moe_layer* L, const uint8_t* const* blobs, int n_experts, int d, int i);
// K31_MOE_FMT_MIX: mats as k31_moe_layer_init (EXL3, one K), blobs as k31_moe_layer_init_mx4; an expert
// with its three blobs set is MXFP4, else with its trellises set EXL3, else absent. Both forms must be present
// (K31_ERR_ARG otherwise: use the single-form tables). i = 384, d a multiple of 256, as for MXFP4.
int k31_moe_layer_init_mix(k31_moe_layer* L, const k31_exl3_mat* mats, const uint8_t* const* blobs, int n_experts, int d, int i);
// ARQ-GTCQ32-ALU7 (1.500 bpw, K=15, 48 B/tile): pure layer or mixed EXL3 + GTCQ32 layer (supports dynamic updates).
int k31_moe_layer_init_gtcq32(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i);
int k31_moe_layer_init_mix_gtcq32(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int exl3_K);
// ARQ-GTCQ-CF8 (0.0% EXL3, K=24..28 -> 2.0..4.0 bpw) + GTCQ32 1.50b cold mixed layer (supports dynamic updates).
int k31_moe_layer_init_mix_cf8(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int cf8_fi);
// 1-bit Cold (cold_K=1 EXL3 K=1 mcg or cold_K=K31_GTCQ32_1B_K) + Hot EXL3-{2,3,4} (+ optional ARQ R1/R2 3/4-bit) mixed or pure 1-bit layer.
int k31_moe_layer_init_mix_1b(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int hot_K, int cold_K);
int k31_moe_layer_init_1b(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int cold_K);
int k31_exl3_dequant_k1(const uint32_t* packed, int k, int n, float* out_f32, cudaStream_t stream);
// Update `count` expert table entries (and optional exp_fmt bytes for MIX_GTCQ32 / MIX_CF8) asynchronously on `stream`.
int k31_moe_layer_update_experts(k31_moe_layer* L, const int32_t* ids, const k31_moe_expert* entries, const uint8_t* fmts,
                                 int count, cudaStream_t stream);
// Dequantize [k/16, n/16] ARQ-GTCQ32-ALU7 tiles (k2 in {2,3,4,6}) to rotated-basis fp32 [k, n] (0-ULP reference parity).
int k31_exl3_dequant_gtcq32(const uint32_t* packed, int k, int n, int k2, float* out_f32, cudaStream_t stream);
// Dequantize [k/16, n/16] ARQ-GTCQ-CF8 4-tile strips (k2 in {4..8}, L=14+k2/2) to rotated-basis fp32 [k, n] (0-ULP parity).
int k31_exl3_dequant_cf8(const uint32_t* packed, const uint16_t* init_st, int k, int n, int k2, float* out_f32, cudaStream_t stream);
// (ARQ v3.2) attach or detach an ARQ D1 residual layer descriptor on a K=2 EXL3 MoE layer (arq == 0 or arq->rc == 0 detaches).
int k31_moe_layer_set_arq(k31_moe_layer* L, const k31_arq_layer* arq);
// (ARQ v3.2, G0/A2 test) dequantize one 128-column ARQ block (nb = 0..n/128-1) in rotated basis as fp16 [k, 128]:
// out_rot = Q_L0 + S * D1 (with Method A __hfma2). d1_slot == 0 decodes L0 only.
int k31_exl3_dequant_arq_block(const k31_exl3_mat* w_l0, int nb, const uint32_t* d1_slot, const __half* d1s_slot,
                               int rc, int gn, __half* out_rot, cudaStream_t stream);
// the side stream (and its fork / join events) of stream s for the MXFP4 stage of K31_MOE_FMT_MIX calls on s,
// made now (outside any graph capture); else the first mixed call on s makes it
int k31_moe_mix_prepare(cudaStream_t s);
#define K31_MX4_SLICE_BYTES ((K31_D / 32) * (K31_I_R / 16) * 272)   // 731,136: an MX4T TP8 slice of w1, w3 or w2
void k31_moe_layer_free(k31_moe_layer* L);
size_t k31_moe_workspace_bytes(const k31_moe_layer* L, int M);       // fastest (whole pair plane; fp16 with plane16)
size_t k31_moe_workspace_min_bytes(const k31_moe_layer* L, int M);   // smallest accepted (pair plane in column chunks)
int k31_moe_experts_dev(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M,
                        float* y, void* ws, size_t ws_bytes, cudaStream_t stream);
// The same with the result as bf16 (prefill, M > 16): row m of y goes, as bf16 of the same fp32 sum
// (round to nearest even = hk_f32_to_bf16 of y, bit for bit), to base[s] + (m - row0[s]) * d for the segment s with
// row0[s] <= m < row0[s + 1] (row0[0] = 0, row0[n] = M; n <= 8): e.g. straight into the send areas of a wave's chunks.
// y = 0: no fp32 output. bases 16-byte aligned.
#define K31_MOE_Y16_MAX 8
typedef struct { int n; int row0[K31_MOE_Y16_MAX + 1]; __nv_bfloat16* base[K31_MOE_Y16_MAX]; } k31_moe_y16;
int k31_moe_experts_dev16(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M,
                          float* y, const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream);
// the same call without its combine when the workspace holds the whole pair plane (*deferred = 1; else the
// combine ran as usual and *deferred = 0): the caller then launches k31_moe_combine16_rows for row ranges of y16 (e.g. a
// chunk's rows, to post that chunk's sums before the others are combined) on the same stream, in any order. Same bits.
int k31_moe_experts_dev16_split(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M,
                                const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int* deferred);
int k31_moe_combine16_rows(const k31_moe_layer* L, const int32_t* ridx, const float* rw, int M, int m0, int m1,
                           const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream);
// n <= K31_MOE_MULTI_MAX slices of the same experts (the 8 TP slices a PEX node holds) with one routing,
// prefill (M > 16): one route (into ws[0]), the slices' gate/up and down on their own streams ss[r] (workspaces ws[r] of
// k31_moe_workspace_bytes(Ls[r], M) or more each; ws[0] also holds the routing), one combine on s0:
// y = ((y_0 + y_1) + ...) + y_{n-1} in fp32, y_s = slice s's output: the same bits as n k31_moe_experts_dev calls and
// their sum in slice order. evs: n + 1 events (fork, joins). Errors (K31_ERR_ARG) when the slices differ in shape / plane
// format / skip or a workspace is too small (callers then fall back to the separate calls).
#define K31_MOE_MULTI_MAX 8
int k31_moe_experts_multi(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                          int M, float* y, void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                          const cudaEvent_t* evs);
// the same for decode / verify (1 <= M <= 16): one route (into ws[0], touching the routed experts of every
// slice), the slices' gate/up and down on their streams ss[r] reading ws[0]'s lists (no copies: at decode nothing writes
// them), then comb = 1: one combine on s0 into y (as k31_moe_experts_multi); comb = 0: every slice's own combine into ys[r]
// on ss[r], joined to s0 (the caller sums them in slice order). The same bits as n k31_moe_experts_dev calls (and their sum).
int k31_moe_experts_multi_dec(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                              int M, float* y, float* const* ys, void* const* ws, size_t ws_bytes, const cudaStream_t* ss,
                              cudaStream_t s0, const cudaEvent_t* evs, int comb);
// Optional, as soon as ridx is known (right after the router's top-k, before the shared experts / collectives): starts
// the page-table walks of the routed experts' weights (and pulls their scale vectors into L2 for M <= 4). The GPU keeps
// the translations of only 8192..16384 2-MiB pages and a miss costs 2-3.5 us, so in the engine every routed expert is a
// miss at its first load. k31_moe_experts_dev starts the walks in its first kernel anyway; this call lets them run under
// other work. One small launch, no outputs. Empty slots (ridx < 0) touch nothing.
int k31_moe_prefetch(const k31_moe_layer* L, const int32_t* ridx, int M, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ KDA (kernels/kda)
// Per-rank KDA core for ONE sequence: T >= 1 new tokens continuing the carried state (T = prompt length at prefill,
// 1 at decode, 2..16 for a speculative verify), 12 heads/rank x 128. Exact math + rounding points: kernels/kda/README.md.
// Inputs = bf16 outputs of the rank's projections (caller, cuBLAS), row-major, channel c = head*128 + d:
//   q, k, v [T, 1536] (q_proj, k_proj, v_proj; BEFORE the short conv)   f [T, 1536] (f_b(f_a(x)))   b [T, 12] (b_proj)
//   g       [T, 1536] (g_proj, output gate)
// Params (rank slices, dtypes as in the checkpoint / TP8 slices):
//   conv_q/k/v [1536][4] f32 (= conv1d.weight [1536,1,4]), A_log [12] f32 (this rank's heads; 11-19: per head, the checkpoint's [128] = 96 heads + zeros), dt_bias [1536] f32,
//   o_norm_w [128] f32.
// State (in/out; the caller zeroes both for a new sequence):
//   conv_state [3][3][1536] bf16 = [q,k,v][tap][c]: raw projection inputs of the 3 most recent tokens, tap 0 = oldest
//   S [12][128][128] f32 = [head][v][k] (fla transpose_state_layout=True / state_v_first)
// Output: o [T, 1536] bf16 = gated RMSNorm of the attention output = input of o_proj.
// workspace: k31_kda_workspace_bytes(T) bytes, 256-byte aligned. Inputs must not alias o / workspace.
#define K31_KDA_CONV_ELEMS  (3 * 3 * K31_A_R)                  // bf16 elements of conv_state
#define K31_KDA_STATE_ELEMS (K31_HEADS_R * K31_HD * K31_HD)    // f32 elements of S
typedef struct {
    const float *conv_q, *conv_k, *conv_v;   // [1536][4]
    const float *A_log, *dt_bias;            // [12] (per local head), [1536]
    const float *o_norm_w;                   // [128]
} k31_kda_params;
int k31_kda_forward(const k31_kda_params* p, int T,
                    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                    const __nv_bfloat16* f, const __nv_bfloat16* b, const __nv_bfloat16* g,
                    __nv_bfloat16* conv_state, float* S, __nv_bfloat16* o, void* workspace, cudaStream_t stream);
size_t k31_kda_workspace_bytes(int T);
// General step (k31_kda_forward = step with f given, state in place, no copies). One launch (steps with T <= 2,
// state-only replays with T <= 8, any call with d_count) or three (the workspace is only used by the latter); a given
// (T, options) always produces the same launch sequence (graph-capturable), nothing is read on the host, results are
// deterministic and bitwise independent of the path and of which optional outputs are set.
//   f == NULL: the gate input is computed in the kernel, f = bf16(fa. fb_w^T), from fa [T][128] (f_a_proj output) and
//     fb_w = f_b_proj.weight rank slice [1536][128] bf16 (16-byte aligned).
//   State is read from (conv_in, S_in) and written to (conv_out, S_out); they may alias (in place). conv_prev / S_prev
//     (NULL = skip) receive a copy of the state BEFORE the call (written by the kernel that loads it; no extra read).
//   o == NULL: state only (no output, no gated norm; g unused): the cheap replay after a partial acceptance.
//   d_count (NULL = T tokens): device int n, read by the kernel (T <= 16 only): n >= T -> the call writes NOTHING,
//     else exactly the first n rows are processed (n <= 0: out = in). For a replay node that sits in the graph.
//   d_blk (NULL = rows 0 .. T-1, the batched decode's block descriptors, host/fwd.h mb_blk): device
//     int[2] {r0, n}, read by the kernels (T <= 16, not with d_count): the call is the n-row step of rows r0 .. r0+n-1
//     of the row-indexed inputs and output (q, k, v, f, fa, b, g, o are given at row 0), T = the launch bound (n <= T).
//     The path is chosen by T (both are bitwise equal), the results are those of the n-row call on the shifted
//     pointers; conv_prev / S_prev are written only when n >= 2 (n < 1: nothing is written). One graph node for any
//     (r0, n) of a step shape.
// Rollback recipes (T-token verify step, a < T accepted), bitwise equal to a direct a-token step:
//   copies:        step {in = out = state, prev = shadow};          replay {in = shadow, out = state, o = NULL, T = a}
//   out of place:  step {in = bufA, out = bufB (no copy at all)};   replay {in = bufA,   out = bufB,  o = NULL, T = a}
typedef struct {
    const __nv_bfloat16 *q, *k, *v;       // [T][1536]
    const __nv_bfloat16 *f;               // [T][1536], or NULL with fa + fb_w
    const __nv_bfloat16 *fa, *fb_w;       // [T][128], [1536][128]
    const __nv_bfloat16 *b, *g;           // [T][12], [T][1536]
    const __nv_bfloat16 *conv_in;         // state before the call
    const float *S_in;
    __nv_bfloat16 *conv_out;              // state after the call
    float *S_out;
    __nv_bfloat16 *conv_prev;             // optional copy of the state before the call
    float *S_prev;
    __nv_bfloat16 *o;                     // [T][1536] or NULL
    const int *d_count;                   // optional device token count
    const int *d_blk;                     // optional device block descriptor {r0, n}
} k31_kda_io;
int k31_kda_step(const k31_kda_params* p, int T, const k31_kda_io* io, void* workspace, cudaStream_t stream);
// SpecTree (M <= 16): d_tree == NULL or d_tree->active == 0 runs the linear step; d_tree->active == 1 gathers 4-tap conv
// history along d_tree->parent[] and branches recurrent states S through workspace (k31_kda_tree_workspace_bytes(T)).
size_t k31_kda_tree_workspace_bytes(int T);
int k31_kda_step_tree(const k31_kda_params* p, int T, const k31_kda_io* io, const k31_tree_dev* d_tree, void* workspace,
                      cudaStream_t stream);
int k31_kda_step_tree_dual(const k31_kda_params* p0, const k31_kda_params* p1, int T, const k31_kda_io* io0,
                           const k31_kda_io* io1, const k31_tree_dev* d_tree, void* ws0, void* ws1, cudaStream_t stream);
// L2 prefetch hints for a layer's next k31_kda_step: fills out[0..n) (n <= 8, returned) with the cold per-layer data it
// will read (S, conv_state, conv weights, dt_bias; S 0.77 MB dominates). Host-only helper for k31_lin2.pf.
// Measured: no gain when the hinting launch itself streams from DRAM (the f_a / b projection); only useful if the
// hint is issued while the GPU leaves the DRAM idle (kernels/kda/README.md).
typedef struct { const void* ptr; size_t bytes; } k31_pf_region;
int k31_kda_prefetch_regions(const k31_kda_params* p, const __nv_bfloat16* conv_state, const float* S, k31_pf_region* out);

// ------------------------------------------------------------------------------------------------ linear (kernels/linear)
// BF16 linear for a few rows: out[m][i] = bf16(sum_j x[m][j] * W[i][j]), 1 <= M <= 16, FP32 accumulation,
// W [n][k] bf16 row-major (torch Linear weight), one launch that streams W once (kernels/linear/README.md).
// x [M][k] bf16 with row stride ldx (elements, multiple of 8), out[m * ld_out + i]. x and W 16-byte aligned, k a
// multiple of 256. No workspace, never syncs, deterministic (fixed sum order: 99.98% of the outputs equal the exactly
// rounded sum, the rest is one bf16 step off; cublasGemmEx is further away, bf16-level for matrices with few rows).
// The first call sets the kernels' shared-memory attribute: make one call before capturing a graph.
int k31_bf16_linear(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* W, int M, int k, int n,
                    __nv_bfloat16* out, int ld_out, cudaStream_t stream);
// + KimiRMSNorm in the same launch: out = bf16(norm_w * bf16(y * rsqrt(mean_i(y^2) + eps))), y = bf16(x W^T)
// (q_a_proj + q_a_layernorm: eps 1e-6). n and ld_out multiples of 8, out and norm_w 16-byte aligned.
// d_sync: a device int the caller zeroes ONCE (the kernel leaves it 0 again); one per call that may run concurrently.
int k31_bf16_linear_rmsnorm(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* W, int M, int k, int n,
                            const __nv_bfloat16* norm_w, float eps, __nv_bfloat16* out, int ld_out, int* d_sync,
                            cudaStream_t stream);
// General form: two weights sharing x in one launch (KDA: f_a [128] + b [12]; MLA: q_a [1536] (+ norm) + kv_a [576]),
// optional epilogue on out0, optional L2 prefetch hints (<= 8 regions) issued when the kernel starts.
typedef struct {
    const __nv_bfloat16* x; int ldx;           // [M][k], row stride ldx
    int M, k;
    const __nv_bfloat16* W0; int n0;           // [n0][k]
    __nv_bfloat16* out0; int ld0;              // out0[m * ld0 + i]
    const __nv_bfloat16* W1; int n1;           // optional [n1][k] (n1 = 0: none)
    __nv_bfloat16* out1; int ld1;
    const __nv_bfloat16* norm_w; float eps;    // optional KimiRMSNorm on out0 (NULL: none)
    int* d_sync;                               // needed with norm_w
    const k31_pf_region* pf; int npf;          // optional prefetch hints
} k31_lin2;
int k31_bf16_linear2(const k31_lin2* a, cudaStream_t stream);
typedef struct {
    const __nv_bfloat16* x; int ldx;
    int M, k;
    const __nv_bfloat16* W0; int n0;
    __nv_bfloat16* out0; int ld0;
    const __nv_bfloat16* W1; int n1;
    __nv_bfloat16* out1; int ld1;
    const __nv_bfloat16* W2; int n2;
    __nv_bfloat16* out2; int ld2;
} k31_lin3;
int k31_bf16_linear3(const k31_lin3* a, cudaStream_t stream);
// Sets the kernels' shared-memory attributes (otherwise done by the first call); call it before capturing a graph.
int k31_linear_init(void);

// ------------------------------------------------------------------------------------------------ DSA (kernels/dsa)
// Indexer of the long-context phase (kv_len > 2048), per MLA layer; everything is replicated on every
// rank. Exact math, operation order, layouts, timings: kernels/dsa/README.md. All kernels: fixed launch sequence for
// a given M, the position comes from device memory (*d_pos = position of row 0; row m is position *d_pos + m), grids
// do not depend on the context length, no host reads, deterministic; a row's results do not depend on M.
#define K31_DSA_HEADS      32
#define K31_DSA_HD         128
#define K31_DSA_TOPK       2048
#define K31_DSA_PAGE       64                      // positions per key-cache page
#define K31_DSA_PAGE_BYTES 8448                    // [64][128] e4m3 codes, then [64] fp32 scales
#define K31_DSA_Q_BYTES    4224                    // one query row: [32][128] e4m3 codes + 32 fp32 gate weights (lane order)
#define K31_DSA_WS_SCORES  139264                  // debug: the fp32 scores of the last select are at ws + this, row stride Cmax rounded up to 64
typedef struct {
    const __nv_bfloat16* wk;                       // indexer.wk.weight [128][7168]
    const float *kn_w, *kn_b;                      // indexer.k_norm.weight / bias [128] as fp32
    const __nv_bfloat16* wg;                       // indexer.weights_proj.weight [32][7168] (all 32 heads)
    const __nv_bfloat16* wq;                       // indexer.wq_b.weight [4096][1536] (all 32 heads)
} k31_dsa_params;                                  // every pointer 16-byte aligned
// Key cache of one layer: position p lives in page p / 64 at slot p % 64; k31_dsa_cache_bytes(Cmax) bytes, 16-byte aligned.
size_t k31_dsa_cache_bytes(int Cmax);
// Workspace of one stream (shared by the calls below): k31_dsa_workspace_bytes(16, Cmax), 256-byte aligned. Nothing
// is kept in it between calls (its contents on entry do not matter); calls sharing it must be ordered (one stream).
size_t k31_dsa_workspace_bytes(int M, int Cmax);
int k31_dsa_init(void);                            // shared-memory attributes; call once before capturing a graph
// Pool cache: pm = device table of the caches' physical local pages, entry lp = the
// physical page of logical local page lp (64 rows); NULL = identity (no table). Writes whose page maps to zpage (the
// zero page) or outside the table are skipped and set bit 1 of *perr. One table for every layer's latent and index-key
// cache (set once per process; the table's contents may change between calls and graph launches).
int k31_dsa_set_pmap(const int* pm, int* perr, int zpage);
int k31_mla_set_pmap(const int* pm);
// K1: keys of the M <= 16 new rows from the layer input x [M][7168] (row stride ldx), stored at positions *d_pos + m
// (rows at or beyond Cmax are skipped). One launch. gates != NULL: also gates[M][32] = bf16(weights_proj . x) in the
// same pass over x (give them to k31_dsa_query). d_sync: a device int zeroed once by the caller (left at 0).
int k31_dsa_key_append(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, uint8_t* cache, const int* d_pos,
                       int Cmax, __nv_bfloat16* gates, void* ws, int* d_sync, cudaStream_t stream);
// K1's projection pass alone (M <= 16, no store): a [M][128] = the rows k31_dsa_key_append stores (give
// them to k31_dsa_key_store / _store_dcp: the same keys, bit for bit) and gates [M][32] (may be NULL) as it makes them.
// For a step whose rows have their own positions and tables (batched decode of several conversations).
int k31_dsa_key_proj(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, __nv_bfloat16* a,
                     __nv_bfloat16* gates, cudaStream_t stream);
// K1 for prefill chunks (any M): the caller makes a [M][128] = bf16(wk . x) (cuBLAS, row stride lda); norm + quantize + store.
int k31_dsa_key_store(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache, const int* d_pos,
                      int Cmax, cudaStream_t stream);
// K2: the query of M <= 16 rows from q_lora [M][1536] (the q_a_layernorm output) into qbuf [M][K31_DSA_Q_BYTES].
// gates [M][32] from k31_dsa_key_append, or NULL: computed here from x [M][7168] (one more launch).
int k31_dsa_query(const k31_dsa_params* p, const __nv_bfloat16* q_lora, int ldq, const __nv_bfloat16* x, int ldx,
                  const __nv_bfloat16* gates, int M, void* qbuf, void* ws, cudaStream_t stream);
// K2 epilogue alone (any M): u [M][4096] = bf16(wq_b . q_lora) and gates [M][32] = bf16(weights_proj . x) by the caller.
int k31_dsa_query_quant(const __nv_bfloat16* u, int ldu, const __nv_bfloat16* gates, int ldg, int M, void* qbuf,
                        cudaStream_t stream);
// K3: per row m (position pm = *d_pos + m) the top-2048 of the scores of positions 0 .. pm, ties: score descending,
// then position ascending. sel [M][2048] int32 in ascending position order, count [M] int32. Rows with pm + 1 <= 2048
// return 0 .. pm (count pm + 1, the rest -1). The keys of positions up to *d_pos + M - 1 must be in the cache.
// M <= 16, Cmax <= 2^24; 4 launches (scores, histogram, candidates + threshold, emit); needs k31_dsa_init().
int k31_dsa_select(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int32_t* sel, int32_t* count,
                   void* ws, cudaStream_t stream);
// SpecTree (M <= 16): masks positions [pos0, pos0 + M) by d_tree->anc_mask[m] when d_tree && d_tree->active.
int k31_dsa_select_tree(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax,
                        const k31_tree_dev* d_tree, int32_t* sel, int32_t* count, void* ws, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ MLA (kernels/mla)
// Full description: kernels/mla/README.md.
// Dense causal attention of ONE sequence, 12 heads/rank: T new query rows at positions [C-T, C) over C cached
// positions (1 <= T <= C). Row t attends positions 0 .. C-T+t. scale = 192^-0.5, scores and softmax fp32,
// probabilities rounded to bf16 for the P.V tensor-core product (fp32 accumulation), out bf16.
//   q [T, 12, 192] bf16 (per head: 128 nope, then 64 tail), k [C, 12, 192] bf16 (k_nope | tail), v [C, 12, 128] bf16
//   -> out [T, 12*128] bf16, head-major (out[t][h*128 + d], the o_proj input layout).
// workspace: k31_mla_workspace_bytes(T, C) bytes, 256-byte aligned; enough for EVERY call with T' <= T, C' <= C
// (allocate once with the maxima: (2048, 2048) -> 1.6 MB; only T <= 16 uses it). Never syncs, never allocates.
int k31_mla_attention(int T, int C, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                      __nv_bfloat16* out, void* workspace, cudaStream_t stream);
size_t k31_mla_workspace_bytes(int T, int C);

// Strided form: any row stride / head stride per operand (elements; multiples of 8, base pointers 16-byte aligned).
// The 192-dim key is read as two pieces: kn (128 nope dims) and kt (64 tail dims). kt_hs = 0 shares one tail row by
// all heads, which lets the engine attend straight from the projection outputs without building expanded keys:
//   kn = kvb (kv_b_proj out [C, 12*256]), kn_ld = 3072, kn_hs = 256;  v = kvb + 128, v_ld = 3072, v_hs = 256;
//   kt = kva + 512 (kv_a_proj_with_mqa out [C, 576]), kt_ld = 576, kt_hs = 0.
// (k31_mla_attention == q_ld 2304, q_hs 192; kn = k, kt = k + 128, both ld 2304, hs 192; v_ld 1536, v_hs 128.)
typedef struct {
    const __nv_bfloat16* q;  int q_ld, q_hs;    // q[t*q_ld + h*q_hs + d],      d < 192
    const __nv_bfloat16* kn; int kn_ld, kn_hs;  // k[p][h][d]      = kn[p*kn_ld + h*kn_hs + d],        d < 128
    const __nv_bfloat16* kt; int kt_ld, kt_hs;  // k[p][h][128+d]  = kt[p*kt_ld + h*kt_hs + d],        d < 64
    const __nv_bfloat16* v;  int v_ld, v_hs;    // v[p][h][d]      = v[p*v_ld + h*v_hs + d],           d < 128
    __nv_bfloat16* out;      int out_ld;        // out[t*out_ld + h*128 + d]
} k31_mla_args;
int k31_mla_attention_ex(const k31_mla_args* a, int T, int C, void* workspace, cudaStream_t stream);

// Absorbed decode / verify (T <= 16) over a LATENT cache (kernels/mla/mla_absorbed.cu; graph-safe: positions come from
// device memory, grids depend on T and the dense capacity only).
// Cache per MLA layer and rank: lat [Ccache][576] bf16, row p = [ kv_a_layernorm(kv_a[p, 0:512]) | kv_a[p, 512:576] ],
// any capacity (131072 rows = 151 MB per layer for 128K contexts).
// k31_mla_cache_append: rows p = *d_pos + m (m < M) from kva [M][576] (the kv_a_proj_with_mqa output) with the
// KimiRMSNorm op order (fp32 statistics, eps 1e-6 for kv_a_layernorm); Cmax = the cache capacity Ccache (rows
// p >= Cmax are skipped).
int k31_mla_cache_append(const __nv_bfloat16* kva, int M, const __nv_bfloat16* norm_w, float eps, const int* d_pos,
                         __nv_bfloat16* lat, int Cmax, cudaStream_t stream);
// k31_mla_decode_absorbed: T new rows at positions [C-T, C), C = *d_pos + T (append them first). Per head h,
//   q_lat = bf16(q_nope[h] . W_kb[h]), s[p] = (q_lat . lat[p][0:512] + q_tail[h] . lat[p][512:576]) * 192^-0.5,
//   causal softmax (fp32, bf16 weights), o_lat = sum_p w[p] lat[p][0:512] / sum_p w[p] (fp32),
//   out[t][h*128 + d] = bf16(W_vb[h][d] . o_lat)   with W_kb[h] = kvb_w rows [256h, 256h+128),
//   W_vb[h] = rows [256h+128, 256h+256) of the TP8 slice kv_b_proj.weight [3072][512].
// workspace: k31_mla_decode_workspace_bytes(Tmax, Cdense) bytes (256-aligned) serve every T <= Tmax; call it once
// before any graph capture (it also sets the attention kernels' shared-memory attribute).
// DENSE CAPACITY: the Cmax of k31_mla_dec_args / k31_mla_decode_workspace_bytes is NOT the cache size but the largest
// number of positions a dense call may see: its grid has ceil(Cmax / 64) key blocks (Cmax <= 8192), and the caller
// guarantees *d_pos + T <= Cmax for every dense call. With the DSA selection (K3.1: rows that see more than 2048
// positions use k31_mla_decode_absorbed_idx) pass Cmax = min(Ccache, 2048) = K31_MLA_TOPK; the cache itself may be
// larger. The same holds for the dense prefill (k31_mla_attention_ex over a kv_b expansion of cache rows [0, C),
// C <= 2048: its scratch and k31_mla_workspace_bytes are sized for 2048 rows).
typedef struct {
    const __nv_bfloat16* q;     int q_ld;   // q_b out [T][q_ld]; head h at h*192: 128 nope | 64 tail (q_ld >= 2304)
    const __nv_bfloat16* lat;               // latent cache [Cmax][576]
    const __nv_bfloat16* kvb_w;             // kv_b_proj.weight TP8 slice [3072][512] (12 x (128 k_nope | 128 v) rows)
    __nv_bfloat16* out;         int out_ld; // [T][out_ld], out[t*out_ld + h*128 + d] (o_proj input, before the gate)
    const int* d_pos;                       // device int: position of the first new row
    int Cmax;                               // dense capacity (grid size, see above): *d_pos + T <= Cmax <= 8192
} k31_mla_dec_args;
size_t k31_mla_decode_workspace_bytes(int T, int Cmax);
int k31_mla_decode_absorbed(const k31_mla_dec_args* a, int T, void* workspace, cudaStream_t stream);
// SpecTree (T <= 16): masks keys in [*d_pos, *d_pos + T) by d_tree->anc_mask[t] when d_tree && d_tree->active.
int k31_mla_decode_absorbed_tree(const k31_mla_dec_args* a, int T, const k31_tree_dev* d_tree, void* workspace,
                                 cudaStream_t stream);
// Optional early L2 staging (TMA bulk prefetch, fire and forget) of the kv_b slice (3 MB) and the cache rows
// [0, min(*d_pos + T, Cmax)): launch it on a side branch while the previous layer runs; the decode then reads from L2.
// (k31_mla_decode_absorbed itself prefetches the cache rows and W_vb at its start.)
int k31_mla_decode_prefetch(const k31_mla_dec_args* a, int T, cudaStream_t stream);

// Indexed attention for long contexts (DSA selection; kernels/mla/mla_absorbed.cu): the same absorbed MLA, but query
// row t attends ONLY the cache positions sel[t][0 .. count[t]) (softmax over the selected set; NoPE, scale 192^-0.5).
//   sel   [T][sel_ld] int32, sel_ld >= K31_MLA_TOPK: distinct positions of row t in slots [0, count[t]), ascending
//         for DRAM locality (any order gives the same set semantics); slots >= count[t] are ignored, and so is any
//         slot holding a negative position or one >= Ccap. A position named twice is weighted twice.
//   count [T] int32, 0 .. 2048 (a row with no valid slot yields zeros).
// sel / count are device memory written earlier in the same stream / graph (the select kernel). They must be final
// when the kernel launched just before the call completes (true for plain launches; the first kernel of the call
// waits for that kernel, the later ones start after it). The new rows must be in the cache (k31_mla_cache_append)
// if their own positions are selected. Work is fixed: 32 tiles of 64 keys per row, independent of the context length;
// no host reads, deterministic.
//   k31_mla_decode_absorbed_idx   T = 1..16 (decode / verify), 3 launches (T = 1) or 4. T = 1: 32 us cold from a
//                                 131072-row cache (16 us hot), i.e. the dense C = 2048 cost; T = 16: ~100 us.
//   k31_mla_prefill_absorbed_idx  any T >= 1 (prefill chunks beyond position 2048): tensor-core q absorption, one
//                                 block per row over its 32 tiles (no partials), tensor-core v projection; launched
//                                 in groups of 96 rows (3 launches each); 6.5 ms per 2048 rows for overlapping
//                                 neighbour selections. out must be 2-byte aligned, out_ld even.
//                                 Opt-in env K31_MLA_UNION=G (2..4): G neighbouring rows share one gather of the union
//                                 of their selections (G = 4: 3.4 ms per 2048 rows when clustered); results differ from
//                                 the per-row kernel at bf16-rounding level, unset = bit-identical. Lists must be
//                                 ascending (else that group runs per-row). kernels/mla/README.md, "Union gather".
// A row that sees <= 2048 positions may also go through these entries with the identity selection (the K3.1 rule
// selects everything then); the dense entries are faster for whole prefill chunks below position 2048.
// With sel[t] = 0 .. C-T+t and count[t] = C-T+t+1 (C <= 2048) the result of k31_mla_decode_absorbed_idx equals
// k31_mla_decode_absorbed bit for bit at T = 1. For T >= 2 (and in the prefill entry) a block folds several key tiles
// with an online softmax; the bf16 weights are then rounded against a different running maximum, so the result
// agrees with the dense kernel to the bf16-weight noise (NRMSE ~1e-3; both are ~2.5e-3 from exact fp32 attention).
// workspace: k31_mla_idx_workspace_bytes(Tmax) bytes (256-aligned) serve both entries for every T <= Tmax
// ((16) = 1.8 MB, (2048) = 3.7 MB); call it once before any graph capture (it sets kernel attributes).
#define K31_MLA_TOPK 2048
typedef struct {
    const __nv_bfloat16* q;     int q_ld;   // q_b out [T][q_ld]; head h at h*192: 128 nope | 64 tail (q_ld >= 2304)
    const __nv_bfloat16* lat;   int Ccap;   // latent cache [Ccap][576] (any capacity; positions >= Ccap are ignored)
    const __nv_bfloat16* kvb_w;             // kv_b_proj.weight TP8 slice [3072][512]
    __nv_bfloat16* out;         int out_ld; // [T][out_ld], out[t*out_ld + h*128 + d] (o_proj input, before the gate)
    const int32_t* sel;         int sel_ld; // [T][sel_ld] selected positions per row
    const int32_t* count;                   // [T] valid slots per row
} k31_mla_idx_args;
size_t k31_mla_idx_workspace_bytes(int T);
int k31_mla_decode_absorbed_idx(const k31_mla_idx_args* a, int T, void* workspace, cudaStream_t stream);
int k31_mla_prefill_absorbed_idx(const k31_mla_idx_args* a, int T, void* workspace, cudaStream_t stream);

// ------------------------------------------------------------------------------------------------ common (kernels/common)
// Exact op order vs the HF reference, tests and timing: kernels/common/README.md.
// All row-wise kernels: bf16 rows 16-byte aligned, n and row strides multiples of 8 elements.
// out[M, n] = bf16(w * bf16(x * rsqrt(mean(x^2) + eps)))   (KimiRMSNorm, x bf16, fp32 statistics)
// NOTE eps: input/post_attention/res norms use rms_norm_eps 1e-5, but q_a_layernorm / kv_a_layernorm are built
// with the class default eps 1e-6.
int k31_rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int n, float eps, __nv_bfloat16* out, cudaStream_t stream);
// strided form (e.g. kv_a_layernorm on the first 512 columns of the [C, 576] kv_a output: ldx 576)
int k31_rmsnorm_ld(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int M, int n, float eps,
                   __nv_bfloat16* out, int ldo, cudaStream_t stream);
// attn_res mix (_apply_attn_res), H = 7168: sources = blocks[0..nb-1] then prefix (0 <= nb <= 15). Per row and source:
// r_s = rsqrt(mean(v_s^2) + eps), score_s = r_s * sum_h v_s[h] * weff[h]; p = softmax_s(score) (fp32);
// out = bf16(sum_s p_s v_s) (fp32 accumulate in source order). blocks: HOST array of nb device pointers to [M, H].
int k31_attn_res(const __nv_bfloat16* const* blocks, int nb, const __nv_bfloat16* prefix, const float* weff,
                 int M, float eps, __nv_bfloat16* out, cudaStream_t stream);
// fused attn_res + RMSNorm: out = bf16(norm_w * bf16(mix * rsqrt(mean(mix^2) + eps_norm))), mix = the bf16 output of
// k31_attn_res (same scorer / eps_res). nb = 0: mix = prefix (plain RMSNorm). The mix itself is not written.
int k31_attn_res_norm(const __nv_bfloat16* const* blocks, int nb, const __nv_bfloat16* prefix, const float* weff, float eps_res,
                      const __nv_bfloat16* norm_w, float eps_norm, int M, __nv_bfloat16* out, cudaStream_t stream);
// Prefill form (any M >= 1; the engine uses it above 64 rows) that reads the block sources once: their statistics come
// from tables made when a snapshot is taken: n2[i] [M] = k31_rowsumsq(blocks[i]), dots[i] [M][2 J] fp32 = the bf16 GEMM
// of blocks[i] with the model's [2 J][H] bf16 matrix (rows 0..J-1 = bf16(weff_j), rows J..2J-1 = bf16(weff_j - hi));
// j = the column of this call's weff. n2, dots: HOST arrays of nb device pointers. Scores of the block sources differ
// from k31_attn_res_norm's in the last bits (another fp32 summation order), the rest is the same arithmetic.
int k31_rowsumsq(const __nv_bfloat16* x, int M, float* n2, cudaStream_t stream);
int k31_attn_res_norm_cached(const __nv_bfloat16* const* blocks, int nb, const float* const* n2, const float* const* dots, int J,
                             int j, const __nv_bfloat16* prefix, const float* weff, float eps_res, const __nv_bfloat16* norm_w,
                             float eps_norm, int M, __nv_bfloat16* out, cudaStream_t stream);
// weff[h] = fp32(norm_w[h]) * fp32(proj_w[h]) (exact), the attn_res scorer; once per layer at load time.
int k31_attn_res_weff(const __nv_bfloat16* norm_w, const __nv_bfloat16* proj_w, int H, float* weff, cudaStream_t stream);
// SiTU and mul: out = bf16(4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)), g/u bf16 [M, n] (row stride ld_in for each),
// out [M, n] contiguous. For a fused gate|up GEMM output [M, 2n]: g = buf, u = buf + n, ld_in = 2n.
int k31_situ(const __nv_bfloat16* g, const __nv_bfloat16* u, int M, int n, int ld_in, __nv_bfloat16* out, cudaStream_t stream);
// router (E = 896, top-16): scores = sigmoid(logits) fp32; choice = scores + bias; idx = top-16 of choice (sorted by
// choice descending, lower id first on a tie); w = scores[idx] / (sum + 1e-20) (routed_scaling 1.0).
// logits fp32 [M, 896] (strict fp32 GEMM, no TF32), bias fp32 [896], idx int32 [M, 16], w fp32 [M, 16].
int k31_router_topk(const float* logits, const float* bias, int M, int32_t* idx, float* w, cudaStream_t stream);
// the same with a pick log: log u16 [M, 16] = idx again (null: none). The kernels that write idx write it, so
// nothing is launched for it and a captured graph keeps its nodes. For the control panel (host/fwd.h K31_XLIVE).
int k31_router_topk_log(const float* logits, const float* bias, int M, int32_t* idx, float* w, uint16_t* log, cudaStream_t stream);
int k31_router_topk_logw(const float* logits, const float* bias, int M, int32_t* idx, float* w, uint16_t* log, uint16_t* wlog, cudaStream_t stream);
// The same selection from per-rank candidates (TP8 prefill): a rank's top-16 of its own experts (by the
// same choice value and tie rule) contains every one of its experts in the global top-16, so the ranks exchange
// 16 candidates (128 B a row) instead of 112 logits (448 B). Bit-identical idx / w to k31_router_topk on the gathered logits.
// cand_local: logits fp32 [M, 112] of experts e0 .. e0 + 111 (bias: the whole [896]) -> cand int2 [M, 16] {expert, logit bits}.
// cand_topk: cand_all int2 [world][M][16] (rank-major, as gathered) -> idx int32 [M, 16], w fp32 [M, 16].
int k31_router_cand_local(const float* logits, const float* bias, int e0, int M, void* cand, cudaStream_t stream);
int k31_router_cand_topk(const void* cand_all, const float* bias, int world, int M, int32_t* idx, float* w, cudaStream_t stream);
int k31_router_cand_topk_log(const void* cand_all, const float* bias, int world, int M, int32_t* idx, float* w, uint16_t* log,
                             cudaStream_t stream);
// router logits, strict fp32 (F.linear(x.float(), W.float()), no TF32): out[M, Er] fp32 = x[M, H] bf16 . W[Er, H] bf16 rows.
// H multiple of 1024, Er <= 112 and a multiple of 28 (this rank's 112 router rows). Deterministic.
int k31_router_logits(const __nv_bfloat16* x, const __nv_bfloat16* W, int M, int H, int Er, float* out, cudaStream_t stream);
// MLA output gate: out = bf16(a * bf16(sigmoid(g)))  (attn_output * g_proj(x).sigmoid()); out may alias a.
int k31_mul_sigmoid(const __nv_bfloat16* a, int lda, const __nv_bfloat16* g, int ldg, int M, int n,
                    __nv_bfloat16* out, int ldo, cudaStream_t stream);
// elementwise, n elements (any n): out = bf16(a + b);  out = bf16(a + bf16(b32));  out = bf16(x32)
int k31_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n, __nv_bfloat16* out, cudaStream_t stream);
int k31_add_bf16_f32(const __nv_bfloat16* a, const float* b, size_t n, __nv_bfloat16* out, cudaStream_t stream);
int k31_cast_f32_bf16(const float* x, size_t n, __nv_bfloat16* out, cudaStream_t stream);
// embedding gather of a (vocab-sliced) table: out[m] = table[ids[m] - lo] if lo <= ids[m] < lo + nrows, else zeros.
// table bf16 [nrows, H], ids int32 [M], out bf16 [M, H]. (Vocab-split ranks: sum the ranks' outputs, exact.)
int k31_embed(const __nv_bfloat16* table, int lo, int nrows, int H, const int32_t* ids, int M, __nv_bfloat16* out,
              cudaStream_t stream);

#ifdef __cplusplus
}
#endif
