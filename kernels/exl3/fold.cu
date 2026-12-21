// fold.cu: EXL3 prefill linears with the rotations folded into the decoded matrix (module A3, task G3). Own code.
// See kernels/exl3/README.md, section "Rotations folded into the matrix".
//
//   W = diag(suh) H W_hat H diag(svh)      (H = block-diagonal 128x128 Sylvester Hadamard / sqrt(128))
//
// k31_exl3_fold_prepare: one 128x128 tile a block of 256 threads: decode the tile's 64 trellis tiles into shared memory
// as fp32, Walsh-Hadamard transform of the columns in place, then of the rows in registers, where the result is scaled
// by suh[r] svh[c] / 128, rounded ONCE (bf16 or fp16) and stored as coalesced rows. Several matrices that share their
// input go into one [k][sum n] matrix (column ranges), so a row chunk is one GEMM.
// k31_exl3_fold_apply: y[M][n] = x[M][k] W by cuBLAS (bf16 x bf16 or fp16 x fp16, fp32 accumulation), fp32 or bf16 out.
#include "fold.h"
#include "exl3_dev.cuh"
#include <cublas_v2.h>
#include <string.h>

#define FOLD_ST    129                       // fp32 row stride of the SMEM tile: row and column walks hit 32 banks
#define FOLD_SMEM  (128 * FOLD_ST * 4)       // 66,048 B: one block per SM

// Test / benchmark knob: columns per GEMM call of k31_exl3_fold_apply (multiple of 128); 0 = all n columns in one call,
// the default: cuBLAS computes a row of a wide product the same way for every M >= 65, of a narrow one (a 128-column
// remainder piece, n < 1536) not (README "Numerics").
extern "C" { int k31_exl3_fold_nch = 0; }

// unscaled Walsh-Hadamard transform of 128 fp32 values, element lane + 32 j in v[j] of every lane
static __device__ __forceinline__ void fold_fwht128_t(float* v, int lane) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], h);
            v[j] = (lane & h) ? p - v[j] : v[j] + p;
        }
    }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
}

// one 128x128 tile (kb, nb) of matrix [k, n]: out[(128 kb + r) * ld + 128 nb + c], 16-bit elements (fmt)
static __device__ __forceinline__ void fold_tile_body(int K, const uint32_t* __restrict__ tr, const __half* __restrict__ suh,
                                                      const __half* __restrict__ svh, int n, uint16_t* __restrict__ out,
                                                      int ld, int fmt) {
    extern __shared__ __align__(16) float st[];        // [128][FOLD_ST]
    const int nb = blockIdx.x, kb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int TW = 8 * K, ntl = n >> 4;
    int i0, i1, i2, rem;
    exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
    // decode: warp = trellis tile column, 8 trellis tile rows
#pragma unroll 2
    for (int trow = 0; trow < 8; trow++) {
        const uint32_t* tw = tr + ((size_t)(kb * 8 + trow) * ntl + nb * 8 + warp) * TW;
        const uint32_t a = K > 2 ? __ldg(tw + i0) : 0u, b = __ldg(tw + i1), c = K != 4 ? __ldg(tw + i2) : 0u;
        uint32_t f[4];
        exl3_decode(K, a, b, c, rem, f, EXL3_MCG_AND, EXL3_MCG_XOR);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 v = exl3_h2f2(f[j]);
            st[(trow * 16 + exl3_vrow(lane, 2 * j)) * FOLD_ST + warp * 16 + exl3_vcol(lane, 2 * j)] = v.x;
            st[(trow * 16 + exl3_vrow(lane, 2 * j + 1)) * FOLD_ST + warp * 16 + exl3_vcol(lane, 2 * j + 1)] = v.y;
        }
    }
    __syncthreads();
    // columns (left Hadamard): a warp owns 16 columns, a lane the rows lane + 32 j
#pragma unroll 2
    for (int i = 0; i < 16; i++) {
        float* p = st + lane * FOLD_ST + warp + 8 * i;
        float v[4] = {p[0], p[32 * FOLD_ST], p[64 * FOLD_ST], p[96 * FOLD_ST]};
        fold_fwht128_t(v, lane);
        p[0] = v[0]; p[32 * FOLD_ST] = v[1]; p[64 * FOLD_ST] = v[2]; p[96 * FOLD_ST] = v[3];
    }
    __syncthreads();
    // rows (right Hadamard) in registers, scale, round once, coalesced store: a warp owns 16 rows, a lane 4 columns
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(svh + nb * 128 + 4 * lane);
    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
#pragma unroll 2
    for (int i = 0; i < 16; i++) {
        const int r = warp + 8 * i;
        const float* p = st + r * FOLD_ST + 4 * lane;
        float v[4] = {p[0], p[1], p[2], p[3]};
        exl3_fwht128(v, lane);
        const float su = __half2float(suh[kb * 128 + r]) * (1.0f / 128.0f);
        const float w0 = v[0] * su * s0.x, w1 = v[1] * su * s0.y, w2 = v[2] * su * s1.x, w3 = v[3] * su * s1.y;
        uint2 o;
        if (fmt == K31_FOLD_BF16) {
            __nv_bfloat162 q0 = __floats2bfloat162_rn(w0, w1), q1 = __floats2bfloat162_rn(w2, w3);
            o.x = *reinterpret_cast<uint32_t*>(&q0);
            o.y = *reinterpret_cast<uint32_t*>(&q1);
        } else {
            o.x = exl3_f2h2(w0, w1);
            o.y = exl3_f2h2(w2, w3);
        }
        *reinterpret_cast<uint2*>(out + (size_t)(kb * 128 + r) * ld + nb * 128 + 4 * lane) = o;
    }
}

#define FOLD_KERNEL(KK)                                                                                                 \
    __global__ void __launch_bounds__(256, 1) fold_k_tile_##KK(const uint32_t* __restrict__ tr, const __half* __restrict__ suh, \
                                                               const __half* __restrict__ svh, int n,                   \
                                                               uint16_t* __restrict__ out, int ld, int fmt) {           \
        fold_tile_body(KK, tr, suh, svh, n, out, ld, fmt);                                                              \
    }
FOLD_KERNEL(1) FOLD_KERNEL(2) FOLD_KERNEL(3) FOLD_KERNEL(4) FOLD_KERNEL(5) FOLD_KERNEL(6)
typedef void (*fold_tile_fn)(const uint32_t*, const __half*, const __half*, int, uint16_t*, int, int);
static const fold_tile_fn fold_tab[6] = {fold_k_tile_1, fold_k_tile_2, fold_k_tile_3, fold_k_tile_4, fold_k_tile_5, fold_k_tile_6};

// fp16 storage only: xh[M][k] fp16 = fp16(x) (x bf16, row stride ldx); grid (k / 128, ceil(M / 8)), block 256 (warp = row)
__global__ void __launch_bounds__(256) fold_k_x16(const __nv_bfloat16* __restrict__ x, int ldx, __half* __restrict__ xh, int M,
                                                  int k) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int c = blockIdx.x * 128 + 4 * lane;
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (size_t)r * ldx + c);
    const float2 a = exl3_b2f2(xp[0]), b = exl3_b2f2(xp[1]);
    uint32_t* op = reinterpret_cast<uint32_t*>(xh + (size_t)r * k + c);
    op[0] = exl3_f2h2(a.x, a.y);
    op[1] = exl3_f2h2(b.x, b.y);
}
// fp16 storage only: out[M][n] bf16 (row stride ld) = bf16_rn(y32); grid (n / 128, ceil(M / 8)), block 256
__global__ void __launch_bounds__(256) fold_k_y16(const float* __restrict__ y, int M, int n, __nv_bfloat16* __restrict__ out,
                                                  int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int c = blockIdx.x * 128 + 4 * lane;
    const float4 q = *reinterpret_cast<const float4*>(y + (size_t)r * n + c);
    __nv_bfloat162 q0 = __floats2bfloat162_rn(q.x, q.y), q1 = __floats2bfloat162_rn(q.z, q.w);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + (size_t)r * ld + c);
    op[0] = *reinterpret_cast<uint32_t*>(&q0);
    op[1] = *reinterpret_cast<uint32_t*>(&q1);
}

// ------------------------------------------------------------------------------------------------ host side
static cublasHandle_t fold_cublas = 0;
static int fold_smem_set[6];
static size_t fold_al(size_t b) { return (b + 255) & ~(size_t)255; }

static int fold_check(const k31_exl3_mat* w) {
    if (!w || !w->trellis || !w->suh || !w->svh) return K31_ERR_ARG;
    if (w->K < 1 || w->K > 6 || w->mcg != 1 || w->k <= 0 || w->n <= 0 || (w->k & 127) || (w->n & 127)) return K31_ERR_ARG;
    if (((uintptr_t)w->trellis & 3) || ((uintptr_t)w->suh & 3) || ((uintptr_t)w->svh & 3)) return K31_ERR_ARG;
    return K31_OK;
}

extern "C" size_t k31_exl3_fold_bytes(const k31_exl3_mat* const* w, int count) {
    if (!w || count < 1 || count > K31_FOLD_MAX || !w[0]) return 0;
    size_t n = 0;
    for (int j = 0; j < count; j++) {
        if (!w[j] || w[j]->k != w[0]->k) return 0;
        n += (size_t)w[j]->n;
    }
    return fold_al((size_t)w[0]->k * n * 2);
}

extern "C" int k31_exl3_fold_prepare(const k31_exl3_mat* const* w, int count, int fmt, void* wf, k31_exl3_fold* f,
                                     cudaStream_t stream) {
    if (!w || !wf || !f || count < 1 || count > K31_FOLD_MAX || ((uintptr_t)wf & 255)) return K31_ERR_ARG;
    if (fmt != K31_FOLD_BF16 && fmt != K31_FOLD_F16) return K31_ERR_ARG;
    int n = 0;
    for (int j = 0; j < count; j++) {
        const int e = fold_check(w[j]);
        if (e) return e;
        if (w[j]->k != w[0]->k) return K31_ERR_ARG;
        f->off[j] = n;
        f->nj[j] = w[j]->n;
        n += w[j]->n;
    }
    f->k = w[0]->k;
    f->n = n;
    f->count = count;
    f->fmt = fmt;
    for (int j = 0; j < count; j++) {
        const int K = w[j]->K;
        if (!fold_smem_set[K - 1]) {
            K31_CUDA(cudaFuncSetAttribute(fold_tab[K - 1], cudaFuncAttributeMaxDynamicSharedMemorySize, FOLD_SMEM));
            fold_smem_set[K - 1] = 1;
        }
        fold_tab[K - 1]<<<dim3(w[j]->n / 128, w[j]->k / 128), 256, FOLD_SMEM, stream>>>(
            reinterpret_cast<const uint32_t*>(w[j]->trellis), w[j]->suh, w[j]->svh, w[j]->n, (uint16_t*)wf + f->off[j], n, fmt);
        K31_CUDA(cudaGetLastError());
    }
    return K31_OK;
}

extern "C" size_t k31_exl3_fold_workspace_bytes(const k31_exl3_fold* f, int M, int y_bf16) {
    if (!f || M <= 0 || f->fmt != K31_FOLD_F16) return 0;
    return fold_al((size_t)M * f->k * 2) + (y_bf16 ? fold_al((size_t)M * f->n * 4) : 0);
}

extern "C" int k31_exl3_fold_apply(const k31_exl3_fold* f, const void* wf, const __nv_bfloat16* x, int ldx, int M, void* y,
                                   int ldy, int y_bf16, void* workspace, void* cublas, cudaStream_t stream) {
    if (!f || !wf || !x || !y || f->k <= 0 || f->n <= 0 || ldx < f->k || ldy < f->n) return K31_ERR_ARG;
    if (M <= 0) return K31_OK;
    if (((uintptr_t)wf & 15) || ((uintptr_t)x & 3) || ((uintptr_t)y & 3)) return K31_ERR_ARG;
    const int k = f->k, n = f->n, f16 = f->fmt == K31_FOLD_F16;
    if (f16 && (!workspace || ((uintptr_t)workspace & 255))) return K31_ERR_ARG;
    cublasHandle_t h = (cublasHandle_t)cublas;
    if (!h) {                                           // fold.cu's own handle: one host thread at a time
        if (!fold_cublas && cublasCreate(&fold_cublas) != CUBLAS_STATUS_SUCCESS) { fold_cublas = 0; return K31_ERR_CUDA; }
        h = fold_cublas;
    }
    if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) return K31_ERR_CUDA;
    const void* xin = x;
    int ldxin = ldx;
    void* yout = y;
    int ldyo = ldy;
    cudaDataType wt = CUDA_R_16BF, yt = y_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    if (f16) {
        __half* xh = (__half*)workspace;
        fold_k_x16<<<dim3(k / 128, (M + 7) / 8), 256, 0, stream>>>(x, ldx, xh, M, k);
        K31_CUDA(cudaGetLastError());
        xin = xh;
        ldxin = k;
        wt = CUDA_R_16F;
        yt = CUDA_R_32F;
        if (y_bf16) {
            yout = (char*)workspace + fold_al((size_t)M * k * 2);
            ldyo = n;
        }
    }
    const float one = 1.f, zero = 0.f;
    const int nch = k31_exl3_fold_nch > 0 ? k31_exl3_fold_nch : n;
    if (nch & 127) return K31_ERR_ARG;
    const size_t ysz = yt == CUDA_R_32F ? 4 : 2;
    for (int n0 = 0; n0 < n; n0 += nch) {
        const int nc = n - n0 < nch ? n - n0 : nch;
        // column-major: y^T (rows n0.. of [n, M], ld ldyo) = W^T (rows n0.. of [n, k], ld n) x^T ([k, M], ld ldxin)
        if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, nc, M, k, &one, (const char*)wf + (size_t)n0 * 2, wt, n, xin, wt, ldxin,
                         &zero, (char*)yout + (size_t)n0 * ysz, yt, ldyo, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
            CUBLAS_STATUS_SUCCESS)
            return K31_ERR_CUDA;
    }
    if (f16 && y_bf16) {
        fold_k_y16<<<dim3(n / 128, (M + 7) / 8), 256, 0, stream>>>((const float*)yout, M, n, (__nv_bfloat16*)y, ldy);
        K31_CUDA(cudaGetLastError());
    }
    return K31_OK;
}
