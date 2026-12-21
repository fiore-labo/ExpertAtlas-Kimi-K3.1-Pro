// fold.h: declarations of kernels/exl3/fold.cu (module A3, task G3). The block between the guards is the exact text
// for the EXL3 section of include/k31.h; once it is there this header is an empty include and can be removed.
#pragma once
#include "k31.h"

#ifndef K31_EXL3_FOLD_API
#define K31_EXL3_FOLD_API 1
#ifdef __cplusplus
extern "C" {
#endif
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
#ifdef __cplusplus
}
#endif
#endif
