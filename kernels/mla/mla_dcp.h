// mla_dcp.h: k31 MLA attention under decode context parallelism (DCP),
// module A3. Own code. Declarations to be merged into include/k31.h (MLA section) by the main session; implementation:
// kernels/mla/mla_absorbed.cu (the _lse entries) and kernels/mla/mla_dcp.cu (the merges). README: kernels/mla/README.md,
// section "DCP".
//
// Under DCP a member holds a local latent cache lat [cap_local][576] (rows = local indices of its own 64-position pages)
// and gets per query row the LOCAL part of the row's DSA selection: local row indices, ascending, count[t] of them
// (about 2048 / D, but anything from 0 to 2048: one member may hold all 2048 slots of a row). It runs the indexed
// attention for every head block of its group (one call per 12-head block, with that block's q columns and kv_b slice;
// k31_mla_idx_args with lat = the local cache, Ccap = cap_local, sel / count = the local lists) and the partials are
// merged across members with their log-sum-exps.
#pragma once
#include "k31.h"

#ifdef __cplusplus
extern "C" {
#endif

// k31_mla_decode_absorbed_idx_lse / k31_mla_prefill_absorbed_idx_lse: k31_mla_decode_absorbed_idx (T = 1..16) /
// k31_mla_prefill_absorbed_idx (any T, also the union gather K31_MLA_UNION) with two optional outputs:
//   lse [T][12] fp32 (NULL = not written): NATURAL log of the normalizer the kernel actually divided by,
//       lse[t][h] = (m + log2(L)) * ln 2, m = the row / head's final running max of the scores in the log2 domain
//       (s * 192^-0.5 * log2 e), L = the sum of the bf16-rounded weights 2^(s' - m) after the online rescaling (decode:
//       after the final split combine). So exp(lse) is the exact mass behind `out` (lse = ln sum_p exp(s_p) up to the bf16
//       rounding of the weights; s_p = (q_lat . lat[p][0:512] + q_tail . lat[p][512:576]) * 192^-0.5). Merge with exp
//       (k31_mla_dcp_merge), not exp2. Written for EVERY (row, head) by exactly one thread of the call (T = 1 fused
//       combine + v projection, T >= 2 split combine, one-split direct path, prefill per-row path, union path); a row
//       without keys (count 0, no valid slot, or an empty membership inside a union group): lse = -inf and out = 0.
//   out32 [T][a->out_ld] fp32 (NULL = off; comparison mode): the projected output in fp32 (the value before the bf16
//       rounding: bf16(out32) is bit for bit what the bf16 output would be); a->out is then not written (may be NULL).
//   out = the attention normalized over the row's set (as the plain entries).
// Work is proportional to the row's count: ceil(count / 64) key tiles a row (prefill: one block a row over its tiles;
// union: the union of the group's lists). The decode entry spreads the rows' tiles over its fixed grid by the largest
// count (tiles per block = ceil(max_t ceil(count[t] / 64) / blocks per row)); for full lists (count 2048) that is the
// plain entry's plan, so with full lists the output is bit-identical to k31_mla_decode_absorbed_idx. The prefill entry
// computes `out` bit-identically to k31_mla_prefill_absorbed_idx for any lists. Same workspace
// (k31_mla_idx_workspace_bytes), same launch-order and graph rules as the plain entries (sel / count final when the
// kernel launched just before the call completes: plain launch, no early trigger). lse / out32 4-byte aligned.
int k31_mla_decode_absorbed_idx_lse(const k31_mla_idx_args* a, float* lse, float* out32, int T, void* workspace,
                                    cudaStream_t stream);
int k31_mla_prefill_absorbed_idx_lse(const k31_mla_idx_args* a, float* lse, float* out32, int T, void* workspace,
                                     cudaStream_t stream);

// Multi-block form: one call for nb head blocks that share the latent cache and the selection (a member's D head-block
// calls of one layer). Block b uses q + b q_bs, kvb_w + b kvb_bs, out (or out32) + b out_bs, lse + b lse_bs (element
// strides; with the engine's buffers dq_all [D][M][2304], kvb_g [D][3072][512], dpart [D][M][1536], dlse [D][M][12]:
// q_bs = M 2304, kvb_bs = 3072 512, out_bs = M 1536, lse_bs = M 12). The result is bit for bit that of nb separate _lse
// calls (same kernels and plans per block). Decode: every launch covers all blocks (the blocks' kv_b slices are read in
// parallel; 3 / 4 launches per call instead of 3 / 4 per block); prefill: per chunk of rows the blocks run one after the
// other with ONE union build per chunk and the chunk's gathered rows still in the L2. Workspace:
// k31_mla_dcp_workspace_bytes(Tmax, nb) (decode needs one section per block; covers k31_mla_idx_workspace_bytes(Tmax)).
// q_bs even, kvb_bs a multiple of 8, strides >= 0; prefill with bf16 out: out_bs even.
#define K31_MLA_DCP_MAXB 16
typedef struct {
    k31_mla_idx_args a;                // head block 0's q / kvb_w / out; lat, Ccap, sel, sel_ld, count shared by all blocks
    int nb;                            // head blocks, 1 .. K31_MLA_DCP_MAXB
    long long q_bs, kvb_bs, out_bs;    // element strides between consecutive head blocks of q, kvb_w and out / out32
    float* lse;   long long lse_bs;    // optional (NULL): [T][12] per block
    float* out32;                      // optional (NULL): fp32 output per block instead of a.out (comparison mode)
} k31_mla_dcp_args;
size_t k31_mla_dcp_workspace_bytes(int T, int nb);
int k31_mla_decode_absorbed_idx_dcp(const k31_mla_dcp_args* d, int T, void* workspace, cudaStream_t stream);
int k31_mla_prefill_absorbed_idx_dcp(const k31_mla_dcp_args* d, int T, void* workspace, cudaStream_t stream);
int k31_mla_prefill_absorbed_idx_dcp2(const k31_mla_dcp_args* d0, const k31_mla_dcp_args* d1, int T, void* workspace,
                                      cudaStream_t stream);

// ---- Absorbed exchange for decode / verify (T = 1..16; README "DCP", "absorbed exchange"). A member needs only its
// OWN kv_b slice: the group exchanges absorbed queries and 512-wide latent partials instead of q_b rows and
// v-projected partials.
// (a) k31_mla_dcp_qabs: the own heads' absorption, qabs [T][12][576] bf16 = 13,824 B a row (row t, head h at
//     (12 t + h) 576: [ bf16(q_nope . W_kb[h]) (512) | q_tail (64) ]), exactly the plain decode entry's q_abs. q = q_b out
//     [T][q_ld], kvb_w = the own kv_b slice; qabs 16-byte aligned. One kernel, plain launch.
int k31_mla_dcp_qabs(const __nv_bfloat16* q, int q_ld, int T, const __nv_bfloat16* kvb_w, __nv_bfloat16* qabs,
                     cudaStream_t stream);
// (b) k31_mla_dcp_attn_core: the attention of nb head blocks over the member's local cache and lists, no kv_b reads.
//     Head block b: qabs + b qabs_bs (elements; [T][12][576] as (a) writes it; qabs_bs a multiple of 8, base 16-byte
//     aligned) -> its NORMALIZED latent partial o_lat [T][12][512] (row t, head h at (12 t + h) 512; bf16, or fp32 with
//     part_f32) at part + b part_bs, and lse [T][12] at lse + b lse_bs (the _lse definition: natural log of the kernel's
//     normalizer; a row without keys: o_lat = 0, lse = -inf). The plan and arithmetic are the _lse decode entry's
//     (count-driven tiles; that is the plain plan at T = 1 always and for any T when the call's largest count is
//     >= 1985), so with fp32 partials a block's o_lat is then bit for bit the plain call's o_lat over the same lists.
//     2 launches (attention + split combine; the first plain). Workspace k31_mla_dcp_workspace_bytes(Tmax, nb).
typedef struct {
    const __nv_bfloat16* qabs;  long long qabs_bs;   // [nb][T][12][576]
    const __nv_bfloat16* lat;   int Ccap;            // the local latent cache [cap_local][576]
    const int32_t* sel;         int sel_ld;          // local lists [T][sel_ld >= 2048], ascending
    const int32_t* count;                            // [T]
    int nb;                                          // head blocks 1 .. K31_MLA_DCP_MAXB (the group's D)
    void* part;  int part_f32;  long long part_bs;   // out: [nb][T][12][512] bf16 (part_f32 = 0) or fp32
    float* lse;                 long long lse_bs;    // out: [nb][T][12]
    // block descriptor (NULL: rows 0 .. T-1; the batched decode's blocks, host/fwd.h mb_blk): device int[2]
    // {r0, n}, read by the kernels: the call is the n-row call (n <= T, T = the launch bound) on rows r0 .. r0+n-1 of
    // qabs / sel / count / part / lse (given at row 0), with the plan of n rows (made on the device): bit for bit the
    // plain n-row call on the shifted pointers. Grids and workspace layout follow T (one graph node for any (r0, n)).
    const int32_t* blk;
    // Optional zero-copy Dual-Half TP4 DCP fields (0 = standard single-level contiguous head blocks):
    //   qabs_mbs (> 0): bf16 element stride between DCP members when each member block holds 2 halves at +0 and +qabs_bs.
    //   out_deinterleave (!= 0): combine writes head block hb to output slot (hb & 1) * (nb >> 1) + (hb >> 1).
    long long qabs_mbs;
    int out_deinterleave;
} k31_mla_dcp_core_args;
int k31_mla_dcp_attn_core(const k31_mla_dcp_core_args* a, int T, void* workspace, cudaStream_t stream);
// (c) k31_mla_dcp_merge_vproj: the owner's merge of the D members' partials of its heads (member m: part + m part_bs,
//     lse + m lse_bs; weights as k31_mla_dcp_merge, fp32 sums in member order, -inf members not read) followed by the
//     v projection with its own kv_b slice: out [T][out_ld] bf16, out[t * out_ld + h * 128 + d], the plain decode
//     entries' layout (o_proj input before the gate). One member holding all the slots of a (row, head), fp32 partials,
//     the plain plan (see (b)) -> the plain decode call's output bit for bit (T = 1: fused merge + projection in one
//     kernel with fused1's summation order, T >= 2: merge + the plain path's v projection kernel). part 4-byte (bf16) /
//     8-byte (fp32) aligned, part_bs even. Workspace (T >= 2): k31_mla_dcp_workspace_bytes(Tmax, D) (uses 12 T 512 fp32).
typedef struct {
    const void* part;  int part_f32;  long long part_bs;   // [D][T][12][512] bf16 / fp32
    const float* lse;                 long long lse_bs;    // [D][T][12]
    int D;                                                 // 1 .. 16
    const __nv_bfloat16* kvb_w;                            // the own kv_b slice [3072][512]
    __nv_bfloat16* out;               int out_ld;          // [T][out_ld], out_ld >= 1536
} k31_mla_dcp_vmerge_args;
int k31_mla_dcp_merge_vproj(const k31_mla_dcp_vmerge_args* a, int T, void* workspace, cudaStream_t stream);

// k31_mla_dcp_merge: D partial results of the same heads, member m's normalized over its set S_m with its lse:
//   parts [D][T][1536] bf16 (contiguous, 16-byte aligned), lses [D][T][12] fp32 (natural log, as above) ->
//   out[t * out_ld + h * 128 + d] = bf16( sum_{m = 0 .. D-1, in order} w_m * part_m[t][h * 128 + d] ),
//   w_m = exp(lse_m - M) / sum_k exp(lse_k - M) = exp(lse_m - LSE), M = max of the finite lse_m, LSE = M + ln sum (fp32).
// Members with lse = -inf weigh 0 and their part is not read; all members -inf -> out 0 (no -inf - -inf); exactly one
// finite member -> its part unchanged, bit for bit. Deterministic (fixed member order, no atomics). out 16-byte aligned,
// out_ld a multiple of 8, 1 <= D <= 16. One plain launch of T blocks.
// k31_mla_dcp_merge_f32: the same with fp32 parts [D][T][1536] (from out32; comparison mode: the bf16 rounding of the
// parts before the merge can be measured separately).
int k31_mla_dcp_merge(const __nv_bfloat16* parts, const float* lses, int D, int T, __nv_bfloat16* out, int out_ld,
                      cudaStream_t stream);
int k31_mla_dcp_merge_f32(const float* parts, const float* lses, int D, int T, __nv_bfloat16* out, int out_ld,
                          cudaStream_t stream);

#ifdef __cplusplus
}
#endif
