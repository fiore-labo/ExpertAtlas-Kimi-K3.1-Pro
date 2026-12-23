// hk.h: host-owned helper kernels (see hk.cu).
#pragma once
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#ifdef __cplusplus
extern "C" {
#endif
int hk_f32_to_bf16(const float* in, __nv_bfloat16* out, int64_t n, cudaStream_t s);
int hk_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t s);
int hk_bf16_add(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t s);
int hk_embed(const int32_t* ids, int M, const __nv_bfloat16* table, int row0, int rows, __nv_bfloat16* out, cudaStream_t s);
int hk_gather_cols(const __nv_bfloat16* src, int M, int w, int world, __nv_bfloat16* dst, cudaStream_t s);
int hk_gather_cols_f32(const float* src, int M, int w, int world, float* dst, cudaStream_t s);
int hk_mla_split(const __nv_bfloat16* kv, const __nv_bfloat16* kva, int M, __nv_bfloat16* K, __nv_bfloat16* V, cudaStream_t s);
int hk_mul_sigmoid(const __nv_bfloat16* a, const __nv_bfloat16* g, __nv_bfloat16* out, int64_t n, cudaStream_t s);
int hk_argmax(const __nv_bfloat16* logits, int M, int n, int id0, float* val, int32_t* idx, cudaStream_t s);
int hk_gather_rows(const __nv_bfloat16* src, const int32_t* rows, int n, int w, __nv_bfloat16* dst, cudaStream_t s);
// y [M, w] = per row, sum over its K slots of wgt * p[inv[slot]] (slot order; overwrites y). p rows grouped by expert.
// greedy head: per-rank argmax keys of the vocab slice (global ids id0 + i), then the pick over the all-gathered [W][M] keys
int hk_mask_special(__nv_bfloat16* logits, int M, int n, int id0, const uint8_t* xmask, cudaStream_t s);
int hk_argmax_key(const __nv_bfloat16* logits, int M, int n, int id0, unsigned long long* key, cudaStream_t s);
int hk_argmax_pick(const unsigned long long* keys, int M, int W, int32_t* next, cudaStream_t s);
// MoE layer residual: prefix = bf16(prefix + bf16(up + bf16(sh)))
int hk_moe_residual(__nv_bfloat16* prefix, const __nv_bfloat16* up, const float* sh, int64_t n, cudaStream_t s);
int hk_moe_residual_bf(__nv_bfloat16* prefix, const __nv_bfloat16* up, const __nv_bfloat16* sh, int64_t n, cudaStream_t s);   // sh already bf16
// unequal column shards: src = world slots of M * slot elements (slot r = rank r's packed [M][w[r]] rows) -> dst [M][sum w]
int hk_gather_cols_var(const __nv_bfloat16* src, int M, int slot, int world, const int* w, const int* off, __nv_bfloat16* dst, cudaStream_t s);
int hk_combine_slots(const float* p, const int32_t* inv, const float* wgt, int M, int K, int w, float* y, cudaStream_t s);
// y[rows[j]] += wgt[j] * p[j]: NOT atomic — rows must be distinct within one call (one expert's rows)
int hk_scatter_add_w(const float* p, const int32_t* rows, const float* wgt, int n, int w, float* y, cudaStream_t s);
// DCP: normed latent rows src [M][576] of positions *d_pos + m -> the local cache loc of member j of a
// group of D (page P = p / 64 lives on member P % D at local row (P / D) * 64 + p % 64; rows >= cap are skipped) and,
// for p < 2048, the dense copy dense [2048][576] (may be NULL)
int hk_dcp_scatter_rows(const __nv_bfloat16* src, int M, const int* d_pos, int D, int j, __nv_bfloat16* loc, int cap,
                        __nv_bfloat16* dense, cudaStream_t s);
// pool cache: the same with the local row through pm (the page table; pm = 0: as above); a row whose page maps to
// zpage or beyond is refused (bit 1 of *perr). D = 1 (j = 0) is the plain cache + the dense region.
// d_blk (NULL: rows 0 .. M - 1): device {r0, n}, the rows r0 .. r0 + n - 1 of src (n <= M, the launch
// bound) at positions *d_pos + 0 .. n - 1 (the batched decode's block descriptors, host/fwd.h mb_blk)
int hk_dcp_scatter_rows_pm(const __nv_bfloat16* src, int M, const int* d_pos, int D, int j, __nv_bfloat16* loc, int cap,
                           __nv_bfloat16* dense, const int* pm, int* perr, int zpage, const int* d_blk, cudaStream_t s);
#ifdef __cplusplus
}
#endif
