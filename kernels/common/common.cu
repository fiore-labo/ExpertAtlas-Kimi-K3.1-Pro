// common.cu: row-wise and elementwise kernels shared by all layers (RMSNorm, attn_res mix, SiTU, router top-k,
// MLA output gate, add / cast, embedding gather). Exact op order vs the HF reference: kernels/common/README.md.
// Precise libm (expf / tanhf), never the fast-math intrinsics: these ops feed the residual stream of 93 layers.
#include "k31.h"
#include <math.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

typedef __nv_bfloat16 BF;

#define CT 256   // threads per row block

static __device__ __forceinline__ float bf(BF x) { return __bfloat162float(x); }
static __device__ __forceinline__ BF tobf(float x) { return __float2bfloat16_rn(x); }

// 8 bf16 <-> 8 floats through one 16-byte access
static __device__ __forceinline__ void ld8(const BF* p, float* f) {
    uint4 u = *(const uint4*)p;
    const __nv_bfloat162* h = (const __nv_bfloat162*)&u;
#pragma unroll
    for (int i = 0; i < 4; i++) { float2 t = __bfloat1622float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
static __device__ __forceinline__ void st8(BF* p, const float* f) {
    uint4 u; __nv_bfloat162* h = (__nv_bfloat162*)&u;
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    *(uint4*)p = u;
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// block-wide sum of nv values per thread (all threads get the totals); red: shared [CT/32 * nv]. nv is a literal at
// every call site, so the loops unroll after inlining.
static __device__ __forceinline__ void block_sum(float* v, int nv, float* red) {
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < nv; i++) v[i] = warp_sum(v[i]);
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < nv; i++) red[w * nv + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < nv; i++) {
        float t = 0.0f;
        for (int j = 0; j < CT / 32; j++) t += red[j * nv + i];
        v[i] = t;
    }
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------ RMSNorm
// out = bf16(w * x * rsqrt(mean(x^2) + eps)), one rounding
__global__ void __launch_bounds__(CT) k_rmsnorm(const BF* x, int ldx, const BF* w, int n, float eps, BF* out, int ldo) {
    __shared__ float red[CT / 32];
    const BF* xr = x + (size_t)blockIdx.x * ldx;
    BF* orow = out + (size_t)blockIdx.x * ldo;
    float ss[1] = {0.0f};
    for (int c = threadIdx.x * 8; c < n; c += CT * 8) {
        float f[8]; ld8(xr + c, f);
#pragma unroll
        for (int i = 0; i < 8; i++) ss[0] += f[i] * f[i];
    }
    block_sum(ss, 1, red);
    float r = rsqrtf(ss[0] / (float)n + eps);
    for (int c = threadIdx.x * 8; c < n; c += CT * 8) {
        float f[8], g[8]; ld8(xr + c, f); ld8(w + c, g);
#pragma unroll
        for (int i = 0; i < 8; i++) f[i] = g[i] * (f[i] * r);       // one rounding, as SGLang
        st8(orow + c, f);
    }
}

extern "C" int k31_rmsnorm_ld(const BF* x, int ldx, const BF* w, int M, int n, float eps, BF* out, int ldo, cudaStream_t s) {
    if (M < 0 || n <= 0 || (n & 7) || (ldx & 7) || (ldo & 7)) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k_rmsnorm<<<M, CT, 0, s>>>(x, ldx, w, n, eps, out, ldo);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_rmsnorm(const BF* x, const BF* w, int M, int n, float eps, BF* out, cudaStream_t s) {
    return k31_rmsnorm_ld(x, n, w, M, n, eps, out, n, s);
}

// ------------------------------------------------------------------------------------------------ attn_res
// Sources (blocks then prefix) by value: no device pointer array, no extra copy per call.
#define AR_MAXS 16
typedef struct { const BF* p[AR_MAXS]; } k31_src16;

__global__ void __launch_bounds__(CT) k_attn_res(k31_src16 src, int S, const float* weff, float eps, BF* out) {
    __shared__ float red[CT / 32 * 2 * AR_MAXS];
    __shared__ float prob[AR_MAXS];
    const size_t row = (size_t)blockIdx.x * K31_H;
    float acc[2 * AR_MAXS];   // [s] = sum v^2, [AR_MAXS + s] = sum v * weff
#pragma unroll
    for (int i = 0; i < 2 * AR_MAXS; i++) acc[i] = 0.0f;
    for (int c = threadIdx.x * 8; c < K31_H; c += CT * 8) {
        float we[8];
        *(float4*)&we[0] = *(const float4*)(weff + c);
        *(float4*)&we[4] = *(const float4*)(weff + c + 4);
#pragma unroll
        for (int s = 0; s < AR_MAXS; s++) {
            if (s < S) {
                float f[8]; ld8(src.p[s] + row + c, f);
#pragma unroll
                for (int i = 0; i < 8; i++) { acc[s] += f[i] * f[i]; acc[AR_MAXS + s] += f[i] * we[i]; }
            }
        }
    }
    block_sum(acc, 2 * AR_MAXS, red);
    if (threadIdx.x == 0) {
        float sc[AR_MAXS], mx = -3.0e38f;
        for (int s = 0; s < S; s++) {
            sc[s] = rsqrtf(acc[s] / (float)K31_H + eps) * acc[AR_MAXS + s];
            mx = fmaxf(mx, sc[s]);
        }
        float den = 0.0f;
        for (int s = 0; s < S; s++) { sc[s] = expf(sc[s] - mx); den += sc[s]; }
        for (int s = 0; s < S; s++) prob[s] = sc[s] / den;
    }
    __syncthreads();
    for (int c = threadIdx.x * 8; c < K31_H; c += CT * 8) {
        float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < S; s++) {
            float f[8], p = prob[s]; ld8(src.p[s] + row + c, f);
#pragma unroll
            for (int i = 0; i < 8; i++) o[i] += p * f[i];
        }
        st8(out + row + c, o);
    }
}

extern "C" int k31_attn_res(const BF* const* blocks, int nb, const BF* prefix, const float* weff, int M, float eps,
                            BF* out, cudaStream_t s) {
    if (nb < 0 || nb > AR_MAXS - 1 || M < 0 || !prefix || !weff) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k31_src16 src;
    for (int i = 0; i < AR_MAXS; i++) src.p[i] = prefix;
    for (int i = 0; i < nb; i++) { if (!blocks[i]) return K31_ERR_ARG; src.p[i] = blocks[i]; }
    src.p[nb] = prefix;
    k_attn_res<<<M, CT, 0, s>>>(src, nb + 1, weff, eps, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

__global__ void k_weff(const BF* a, const BF* b, int n, float* w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = bf(a[i]) * bf(b[i]);
}
extern "C" int k31_attn_res_weff(const BF* norm_w, const BF* proj_w, int H, float* weff, cudaStream_t s) {
    if (H <= 0) return K31_ERR_ARG;
    k_weff<<<(H + 255) / 256, 256, 0, s>>>(norm_w, proj_w, H, weff);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ attn_res + RMSNorm
// out = KimiRMSNorm(_apply_attn_res(prefix, blocks)): the bf16 mix of k31_attn_res, then out = bf16(w * bf16(mix * r)),
// r = rsqrt(mean(mix^2) + eps_norm) over the bf16 mix (what k31_rmsnorm reads back). One block per row; nb = 0 gives
// prob 1 for the prefix, i.e. plain RMSNorm of the prefix (layer 0). M <= 16: 896 threads = one 8-wide chunk each;
// else 128 threads = 7 chunks each. Block-size generic code (blockDim.x warps), H = 7168.
#define ARN_CH (K31_H / 8)       // 896 chunks of 8
#define ARN_MAXC 7               // chunks per thread at 128 threads
static __device__ __forceinline__ void block_sum_n(float* v, int nv, float* red) {   // red: [32 * nv]
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
    for (int i = 0; i < nv; i++) v[i] = warp_sum(v[i]);
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < nv; i++) red[w * nv + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < nv; i++) { float t = 0.0f; for (int j = 0; j < nw; j++) t += red[j * nv + i]; v[i] = t; }
    __syncthreads();
}
__global__ void __launch_bounds__(128) k_attn_res_norm(k31_src16 src, int S, const float* weff, float eps_r,
                                                           const BF* nw, float eps_n, BF* out) {
    __shared__ float red[32 * 2 * AR_MAXS];
    __shared__ float prob[AR_MAXS];
    const size_t row = (size_t)blockIdx.x * K31_H;
    const int nt = blockDim.x;
    float acc[2 * AR_MAXS];
#pragma unroll
    for (int i = 0; i < 2 * AR_MAXS; i++) acc[i] = 0.0f;
    for (int ch = threadIdx.x; ch < ARN_CH; ch += nt) {
        int c = ch * 8; float we[8];
        *(float4*)&we[0] = *(const float4*)(weff + c);
        *(float4*)&we[4] = *(const float4*)(weff + c + 4);
#pragma unroll
        for (int s = 0; s < AR_MAXS; s++) {
            if (s < S) {
                float f[8]; ld8(src.p[s] + row + c, f);
#pragma unroll
                for (int i = 0; i < 8; i++) { acc[s] += f[i] * f[i]; acc[AR_MAXS + s] += f[i] * we[i]; }
            }
        }
    }
    block_sum_n(acc, 2 * AR_MAXS, red);
    if (threadIdx.x == 0) {
        float sc[AR_MAXS], mx = -3.0e38f;
        for (int s = 0; s < S; s++) { sc[s] = rsqrtf(acc[s] / (float)K31_H + eps_r) * acc[AR_MAXS + s]; mx = fmaxf(mx, sc[s]); }
        float den = 0.0f;
        for (int s = 0; s < S; s++) { sc[s] = expf(sc[s] - mx); den += sc[s]; }
        for (int s = 0; s < S; s++) prob[s] = sc[s] / den;
    }
    __syncthreads();
    float mix[ARN_MAXC][8], ss[1] = {0.0f};
#pragma unroll
    for (int q = 0; q < ARN_MAXC; q++) {
        int ch = threadIdx.x + q * nt;
        if (ch < ARN_CH) {
            int c = ch * 8;
            float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < S; s++) {
                float f[8], p = prob[s]; ld8(src.p[s] + row + c, f);
#pragma unroll
                for (int i = 0; i < 8; i++) o[i] += p * f[i];
            }
#pragma unroll
            for (int i = 0; i < 8; i++) { mix[q][i] = bf(tobf(o[i])); ss[0] += mix[q][i] * mix[q][i]; }
        }
    }
    block_sum_n(ss, 1, red);
    float r = rsqrtf(ss[0] / (float)K31_H + eps_n);
#pragma unroll
    for (int q = 0; q < ARN_MAXC; q++) {
        int ch = threadIdx.x + q * nt;
        if (ch < ARN_CH) {
            int c = ch * 8; float g[8]; ld8(nw + c, g);
#pragma unroll
            for (int i = 0; i < 8; i++) mix[q][i] = g[i] * (mix[q][i] * r);   // one rounding, as SGLang
            st8(out + row + c, mix[q]);
        }
    }
}
// Prefill form with cached block statistics (k31_attn_res_stats tables): the block snapshots do not change between
// the layers that use them, so their square sums and their dot products with every layer's weff are taken once when
// the snapshot is made; a call then reads the block sources only once (for the mix). Pass 1 reads the prefix alone and
// keeps it in registers. Scores of the block sources: rsqrt(n2 / H + eps) * (dot_hi + dot_lo) with the dots from two
// bf16 GEMMs (weff = hi + lo), i.e. another fp32 summation order than k_attn_res_norm's (last-bit differences in the
// scores); the prefix's score and everything after the softmax are computed exactly as there.
typedef struct { const float* n2[AR_MAXS]; const float* dot[AR_MAXS]; } k31_arstat16;
__global__ void __launch_bounds__(128) k_attn_res_norm_cached(k31_src16 src, k31_arstat16 st, int S, int J, int j, const float* weff,
                                                              float eps_r, const BF* nw, float eps_n, BF* out) {
    __shared__ float red[32 * 2];
    __shared__ float prob[AR_MAXS];
    const size_t row = (size_t)blockIdx.x * K31_H;
    const int nt = blockDim.x;
    float pf[ARN_MAXC][8], acc[2] = {0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < ARN_MAXC; q++) {
        int ch = threadIdx.x + q * nt;
        if (ch < ARN_CH) {
            int c = ch * 8; float we[8];
            *(float4*)&we[0] = *(const float4*)(weff + c);
            *(float4*)&we[4] = *(const float4*)(weff + c + 4);
            ld8(src.p[S - 1] + row + c, pf[q]);
#pragma unroll
            for (int i = 0; i < 8; i++) { acc[0] += pf[q][i] * pf[q][i]; acc[1] += pf[q][i] * we[i]; }
        }
    }
    block_sum_n(acc, 2, red);
    if (threadIdx.x == 0) {
        float sc[AR_MAXS], mx = -3.0e38f;
        for (int s = 0; s < S - 1; s++) {
            const float* d = st.dot[s] + (size_t)blockIdx.x * 2 * J;
            sc[s] = rsqrtf(st.n2[s][blockIdx.x] / (float)K31_H + eps_r) * (d[j] + d[J + j]); mx = fmaxf(mx, sc[s]);
        }
        sc[S - 1] = rsqrtf(acc[0] / (float)K31_H + eps_r) * acc[1]; mx = fmaxf(mx, sc[S - 1]);
        float den = 0.0f;
        for (int s = 0; s < S; s++) { sc[s] = expf(sc[s] - mx); den += sc[s]; }
        for (int s = 0; s < S; s++) prob[s] = sc[s] / den;
    }
    __syncthreads();
    float ss[1] = {0.0f};
#pragma unroll
    for (int q = 0; q < ARN_MAXC; q++) {
        int ch = threadIdx.x + q * nt;
        if (ch < ARN_CH) {
            int c = ch * 8;
            float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < S - 1; s++) {
                float f[8], p = prob[s]; ld8(src.p[s] + row + c, f);
#pragma unroll
                for (int i = 0; i < 8; i++) o[i] += p * f[i];
            }
            float pp = prob[S - 1];
#pragma unroll
            for (int i = 0; i < 8; i++) { o[i] += pp * pf[q][i]; pf[q][i] = bf(tobf(o[i])); ss[0] += pf[q][i] * pf[q][i]; }
        }
    }
    block_sum_n(ss, 1, red);
    float r = rsqrtf(ss[0] / (float)K31_H + eps_n);
#pragma unroll
    for (int q = 0; q < ARN_MAXC; q++) {
        int ch = threadIdx.x + q * nt;
        if (ch < ARN_CH) {
            int c = ch * 8; float g[8]; ld8(nw + c, g);
#pragma unroll
            for (int i = 0; i < 8; i++) pf[q][i] = g[i] * (pf[q][i] * r);   // one rounding, as SGLang
            st8(out + row + c, pf[q]);
        }
    }
}
// n2[m] = sum_h x[m, h]^2 in k_attn_res_norm's accumulation order (128 threads, chunks ascending)
__global__ void __launch_bounds__(128) k_rowsumsq(const BF* x, float* n2) {
    __shared__ float red[32];
    const size_t row = (size_t)blockIdx.x * K31_H;
    float acc[1] = {0.0f};
    for (int ch = threadIdx.x; ch < ARN_CH; ch += blockDim.x) {
        float f[8]; ld8(x + row + ch * 8, f);
#pragma unroll
        for (int i = 0; i < 8; i++) acc[0] += f[i] * f[i];
    }
    block_sum_n(acc, 1, red);
    if (threadIdx.x == 0) n2[blockIdx.x] = acc[0];
}

// M <= 64: a cluster of 8 blocks per row, block b covers chunks [112 b, 112 b + 112) (896 elements); the sources stay in
// registers (read once), partial sums are combined across the cluster through DSMEM in block-rank order, so all 8
// blocks compute identical probabilities and norm factors.
#define ARC_NB 8
#define ARC_CPB (ARN_CH / ARC_NB)   // 112 chunks per block
__global__ void __cluster_dims__(ARC_NB, 1, 1) __launch_bounds__(128)
k_attn_res_norm_cluster(k31_src16 src, int S, const float* weff, float eps_r, const BF* nw, float eps_n, BF* out) {
    cg::cluster_group cl = cg::this_cluster();
    __shared__ float wpart[4][2 * AR_MAXS];
    __shared__ float blk[2 * AR_MAXS + 1];     // this block's partials (2S scores, then the norm square sum)
    __shared__ float prob[AR_MAXS + 1];        // probabilities, then [AR_MAXS] = norm factor r
    const int t = threadIdx.x, w = t >> 5, l = t & 31;
    const int ch = blockIdx.x * ARC_CPB + t;
    const bool act = t < ARC_CPB;
    const size_t row = (size_t)blockIdx.y * K31_H;
    const int c = ch * 8;
    uint4 raw[AR_MAXS];
    float acc[2 * AR_MAXS];
#pragma unroll
    for (int i = 0; i < 2 * AR_MAXS; i++) acc[i] = 0.0f;
    if (act) {
#pragma unroll
        for (int s2 = 0; s2 < AR_MAXS; s2++) if (s2 < S) raw[s2] = *(const uint4*)(src.p[s2] + row + c);
        float we[8];
        *(float4*)&we[0] = *(const float4*)(weff + c);
        *(float4*)&we[4] = *(const float4*)(weff + c + 4);
#pragma unroll
        for (int s2 = 0; s2 < AR_MAXS; s2++) {
            if (s2 < S) {
                const __nv_bfloat162* h = (const __nv_bfloat162*)&raw[s2];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float2 f = __bfloat1622float2(h[i]);
                    acc[s2] += f.x * f.x; acc[s2] += f.y * f.y;
                    acc[AR_MAXS + s2] += f.x * we[2 * i]; acc[AR_MAXS + s2] += f.y * we[2 * i + 1];
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2 * AR_MAXS; i++) { float v = warp_sum(acc[i]); if (l == 0) wpart[w][i] = v; }
    __syncthreads();
    if (t < 2 * AR_MAXS) blk[t] = wpart[0][t] + wpart[1][t] + wpart[2][t] + wpart[3][t];
    cl.sync();
    __shared__ float tot[2 * AR_MAXS];
    if (t < 2 * AR_MAXS) {                         // one warp: value t summed over the 8 blocks in rank order
        float v[ARC_NB];
#pragma unroll
        for (int b = 0; b < ARC_NB; b++) v[b] = cl.map_shared_rank(blk, b)[t];
        float a = 0.0f;
#pragma unroll
        for (int b = 0; b < ARC_NB; b++) a += v[b];
        tot[t] = a;
    }
    __syncthreads();
    if (t == 0) {
        float sc[AR_MAXS], mx = -3.0e38f;
        for (int s2 = 0; s2 < S; s2++) { sc[s2] = rsqrtf(tot[s2] / (float)K31_H + eps_r) * tot[AR_MAXS + s2]; mx = fmaxf(mx, sc[s2]); }
        float den = 0.0f;
        for (int s2 = 0; s2 < S; s2++) { sc[s2] = expf(sc[s2] - mx); den += sc[s2]; }
        for (int s2 = 0; s2 < S; s2++) prob[s2] = sc[s2] / den;
    }
    cl.sync();                                     // every block has read the others' blk before it is reused
    float mix[8], ss = 0.0f;
    if (act) {
        float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s2 = 0; s2 < S; s2++) {
            float p = prob[s2];
            const __nv_bfloat162* h = (const __nv_bfloat162*)&raw[s2 < AR_MAXS ? s2 : 0];
#pragma unroll
            for (int i = 0; i < 4; i++) { float2 f = __bfloat1622float2(h[i]); o[2 * i] += p * f.x; o[2 * i + 1] += p * f.y; }
        }
#pragma unroll
        for (int i = 0; i < 8; i++) { mix[i] = bf(tobf(o[i])); ss += mix[i] * mix[i]; }
    }
    ss = warp_sum(ss);
    if (l == 0) wpart[w][0] = ss;
    __syncthreads();
    if (t == 0) blk[2 * AR_MAXS] = wpart[0][0] + wpart[1][0] + wpart[2][0] + wpart[3][0];
    cl.sync();
    if (t < 32) {                                  // one warp: lanes 0..7 fetch, lane 0 sums in rank order
        float v = t < ARC_NB ? cl.map_shared_rank(blk, t)[2 * AR_MAXS] : 0.0f;
        float a = 0.0f;
        for (int b = 0; b < ARC_NB; b++) a += __shfl_sync(0xffffffffu, v, b);
        if (t == 0) prob[AR_MAXS] = rsqrtf(a / (float)K31_H + eps_n);
    }
    cl.sync();                                     // remote reads done before any block exits
    if (act) {
        float r = prob[AR_MAXS], g[8]; ld8(nw + c, g);
#pragma unroll
        for (int i = 0; i < 8; i++) mix[i] = g[i] * (mix[i] * r);   // one rounding, as SGLang
        st8(out + row + c, mix);
    }
}
extern "C" int k31_attn_res_norm(const BF* const* blocks, int nb, const BF* prefix, const float* weff, float eps_res,
                                 const BF* norm_w, float eps_norm, int M, BF* out, cudaStream_t s) {
    if (nb < 0 || nb > AR_MAXS - 1 || M < 0 || !prefix || !weff || !norm_w) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k31_src16 src;
    for (int i = 0; i < AR_MAXS; i++) src.p[i] = prefix;
    for (int i = 0; i < nb; i++) { if (!blocks[i]) return K31_ERR_ARG; src.p[i] = blocks[i]; }
    src.p[nb] = prefix;
    if (M <= 64) k_attn_res_norm_cluster<<<dim3(ARC_NB, M), 128, 0, s>>>(src, nb + 1, weff, eps_res, norm_w, eps_norm, out);
    else k_attn_res_norm<<<M, 128, 0, s>>>(src, nb + 1, weff, eps_res, norm_w, eps_norm, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_rowsumsq(const BF* x, int M, float* n2, cudaStream_t s) {
    if (M < 0 || !x || !n2) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k_rowsumsq<<<M, 128, 0, s>>>(x, n2);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_attn_res_norm_cached(const BF* const* blocks, int nb, const float* const* n2, const float* const* dots, int J, int j,
                                        const BF* prefix, const float* weff, float eps_res, const BF* norm_w, float eps_norm, int M,
                                        BF* out, cudaStream_t s) {
    if (nb < 1 || nb > AR_MAXS - 1 || M < 1 || J < 1 || j < 0 || j >= J || !prefix || !weff || !norm_w || !n2 || !dots) return K31_ERR_ARG;
    k31_src16 src; k31_arstat16 st;
    for (int i = 0; i < AR_MAXS; i++) { src.p[i] = prefix; st.n2[i] = 0; st.dot[i] = 0; }
    for (int i = 0; i < nb; i++) {
        if (!blocks[i] || !n2[i] || !dots[i]) return K31_ERR_ARG;
        src.p[i] = blocks[i]; st.n2[i] = n2[i]; st.dot[i] = dots[i];
    }
    src.p[nb] = prefix;
    k_attn_res_norm_cached<<<M, 128, 0, s>>>(src, st, nb + 1, J, j, weff, eps_res, norm_w, eps_norm, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ SiTU
// SituAndMul(beta 4, linear_beta 25): ((4 tanh(g/4)) * sigmoid(g)) * (25 tanh(u/25)), fp32, one bf16 rounding.
static __device__ __forceinline__ float situ1(float g, float u) {
    float a = (K31_SITU_B * tanhf(g / K31_SITU_B)) * (1.0f / (1.0f + expf(-g)));
    return a * (K31_SITU_LB * tanhf(u / K31_SITU_LB));
}
__global__ void k_situ(const BF* g, const BF* u, int n, int ld_in, BF* out) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c >= n) return;
    size_t r = blockIdx.y;
    float fg[8], fu[8], o[8];
    ld8(g + r * ld_in + c, fg); ld8(u + r * ld_in + c, fu);
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = situ1(fg[i], fu[i]);
    st8(out + r * n + c, o);
}
extern "C" int k31_situ(const BF* g, const BF* u, int M, int n, int ld_in, BF* out, cudaStream_t s) {
    if (M < 0 || M > 65535 || n <= 0 || (n & 7) || (ld_in & 7)) return K31_ERR_ARG;
    if (!M) return K31_OK;
    dim3 grid((n / 8 + 127) / 128, M);
    k_situ<<<grid, 128, 0, s>>>(g, u, n, ld_in, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ router top-k
// One warp per row: lane l holds experts l, l+32, ..., l+32*27 in registers; 16 rounds of a warp argmax.
#define RT_PER (K31_E / 32)   // 28
__global__ void k_router(const float* logits, const float* bias, int M, int32_t* idx, float* w, uint16_t* lg, uint16_t* wlg) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= M) return;
    const float* lr = logits + (size_t)row * K31_E;
    float sc[RT_PER], ch[RT_PER];
#pragma unroll
    for (int i = 0; i < RT_PER; i++) {
        int e = l + 32 * i;
        sc[i] = 1.0f / (1.0f + expf(-lr[e]));
        ch[i] = sc[i] + bias[e];
    }
    float sel_sc = 0.0f, sum = 0.0f; int sel_id = 0;
    for (int k = 0; k < K31_TOPK; k++) {
        float bv = -INFINITY; int bi = 0x7fffffff; float bs = 0.0f;
#pragma unroll
        for (int i = 0; i < RT_PER; i++)
            if (ch[i] > bv) { bv = ch[i]; bi = l + 32 * i; bs = sc[i]; }   // ascending ids: first max = lowest id
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            float os = __shfl_xor_sync(0xffffffffu, bs, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if ((bi & 31) == l) {
            int wi = bi >> 5;
#pragma unroll
            for (int i = 0; i < RT_PER; i++) if (i == wi) ch[i] = -INFINITY;
        }
        if (l == k) { sel_id = bi; sel_sc = bs; }
        sum += bs;
    }
    if (l < K31_TOPK) {
        const float wf = sel_sc / (sum + 1e-20f);
        idx[(size_t)row * K31_TOPK + l] = sel_id;
        w[(size_t)row * K31_TOPK + l] = wf;
        if (lg)  lg[(size_t)row * K31_TOPK + l]  = (uint16_t)sel_id;      // the pick log (k31_router_topk_log)
        if (wlg) wlg[(size_t)row * K31_TOPK + l] = __half_as_ushort(__float2half(wf));
    }
}
// M <= 6: rank selection instead of 16 dependent argmax rounds. A cluster of 7 blocks per row; every block computes
// all 896 scores (same arithmetic as k_router), block b ranks its own 128 experts against all 896 (rank = number of
// experts with a larger choice value, or an equal one and a lower id), and an expert of rank r < 16 is output slot r.
// Block 0 collects the selected scores through DSMEM and normalizes in slot order: bit-identical to k_router.
#define RK_NB 7
__global__ void __cluster_dims__(RK_NB, 1, 1) __launch_bounds__(128)
k_router_rank(const float* logits, const float* bias, int32_t* idx, float* w, uint16_t* lg, uint16_t* wlg) {
    cg::cluster_group cl = cg::this_cluster();
    __shared__ __align__(16) float ch[K31_E];
    __shared__ float sc[K31_E];
    __shared__ float sel[K31_TOPK];
    const int t = threadIdx.x;
    const size_t row = blockIdx.y;
    const float* lr = logits + row * K31_E;
    for (int e = t; e < K31_E; e += 128) {
        float v = 1.0f / (1.0f + expf(-lr[e]));
        sc[e] = v; ch[e] = v + bias[e];
    }
    __syncthreads();
    const int e = blockIdx.x * 128 + t;
    const float c = ch[e];
    int r = 0;
#pragma unroll 4
    for (int j = 0; j < K31_E; j += 4) {
        float4 v = *(const float4*)&ch[j];
        r += (v.x > c) | ((v.x == c) & (j < e));
        r += (v.y > c) | ((v.y == c) & (j + 1 < e));
        r += (v.z > c) | ((v.z == c) & (j + 2 < e));
        r += (v.w > c) | ((v.w == c) & (j + 3 < e));
    }
    if (r < K31_TOPK) {
        idx[row * K31_TOPK + r] = e;
        if (lg) lg[row * K31_TOPK + r] = (uint16_t)e;
        cl.map_shared_rank(sel, 0)[r] = sc[e];
    }
    cl.sync();
    if (blockIdx.x == 0 && t < K31_TOPK) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < K31_TOPK; k++) sum += sel[k];
        const float wf = sel[t] / (sum + 1e-20f);
        w[row * K31_TOPK + t] = wf;
        if (wlg) wlg[row * K31_TOPK + t] = __half_as_ushort(__float2half(wf));
    }
}
// log (may be null): the picks again as u16 [M, 16], written by the same threads that write idx (no extra kernel, so a
// captured graph keeps its shape); the caller gives memory the host can read after the step (the control panel's pick log)
extern "C" int k31_router_topk_logw(const float* logits, const float* bias, int M, int32_t* idx, float* w, uint16_t* log, uint16_t* wlog, cudaStream_t s) {
    if (M < 0) return K31_ERR_ARG;
    if (!M) return K31_OK;
    if (M <= 6) k_router_rank<<<dim3(RK_NB, M), 128, 0, s>>>(logits, bias, idx, w, log, wlog);   // 7 M blocks <= 48 SMs: 10.7 vs 16.2 us at M = 1
    else k_router<<<(M + 3) / 4, 128, 0, s>>>(logits, bias, M, idx, w, log, wlog);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_router_topk_log(const float* logits, const float* bias, int M, int32_t* idx, float* w, uint16_t* log, cudaStream_t s) {
    return k31_router_topk_logw(logits, bias, M, idx, w, log, 0, s);
}
extern "C" int k31_router_topk(const float* logits, const float* bias, int M, int32_t* idx, float* w, cudaStream_t s) {
    return k31_router_topk_log(logits, bias, M, idx, w, 0, s);
}

// ---- router candidates (per-rank top-16, then the global top-16 of the 128): k31.h. One warp a row, 4 rows a block.
// The score / choice arithmetic and the tie rule (higher choice first, lower expert id on a tie) are k_router's, and
// the weights are normalized by the selected scores summed in selection order, as there: the same bits.
#define RC_LOC 4      // values a lane: 112 local experts (3.5 a lane), 128 candidates (4 a lane)
__global__ void k_router_cand_local(const float* logits, const float* bias, int e0, int M, int2* cand) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= M) return;
    const float* lr = logits + (size_t)row * 112;
    float ch[RC_LOC], lg[RC_LOC];
#pragma unroll
    for (int i = 0; i < RC_LOC; i++) {
        const int j = l + 32 * i;
        if (j < 112) { lg[i] = lr[j]; const float sc = 1.0f / (1.0f + expf(-lg[i])); ch[i] = sc + bias[e0 + j]; }
        else { lg[i] = 0.0f; ch[i] = -INFINITY; }
    }
    int2 mine = make_int2(0, 0);
    for (int k = 0; k < K31_TOPK; k++) {
        float bv = -INFINITY; int bi = 0x7fffffff; float bl = 0.0f;
#pragma unroll
        for (int i = 0; i < RC_LOC; i++) {
            const int e = e0 + l + 32 * i;
            if (ch[i] > bv) { bv = ch[i]; bi = e; bl = lg[i]; }      // ascending ids: first max = lowest id
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float ol = __shfl_xor_sync(0xffffffffu, bl, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
        }
        const int jw = bi - e0;
        if ((jw & 31) == l) {
#pragma unroll
            for (int i = 0; i < RC_LOC; i++) if (i == (jw >> 5)) ch[i] = -INFINITY;
        }
        if (l == k) mine = make_int2(bi, __float_as_int(bl));
    }
    if (l < K31_TOPK) cand[(size_t)row * K31_TOPK + l] = mine;
}
__global__ void k_router_cand_topk(const int2* cand_all, const float* bias, int world, int M, int32_t* idx, float* w, uint16_t* lg) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    if (row >= M) return;
    float sc[RC_LOC], ch[RC_LOC]; int id[RC_LOC];
#pragma unroll
    for (int i = 0; i < RC_LOC; i++) {
        const int c = l + 32 * i, r = c >> 4;      // candidate c: rank r, slot c & 15
        if (r < world) {
            const int2 v = cand_all[((size_t)r * M + row) * K31_TOPK + (c & 15)];
            id[i] = v.x; sc[i] = 1.0f / (1.0f + expf(-__int_as_float(v.y))); ch[i] = sc[i] + bias[v.x];
        } else { id[i] = 0x7fffffff; sc[i] = 0.0f; ch[i] = -INFINITY; }
    }
    float sel_sc = 0.0f, sum = 0.0f; int sel_id = 0;
    for (int k = 0; k < K31_TOPK; k++) {
        float bv = -INFINITY; int bi = 0x7fffffff; float bs = 0.0f; int bslot = -1;
#pragma unroll
        for (int i = 0; i < RC_LOC; i++)
            if (ch[i] > bv || (ch[i] == bv && id[i] < bi)) { bv = ch[i]; bi = id[i]; bs = sc[i]; bslot = i; }
        int bl = l;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const float os = __shfl_xor_sync(0xffffffffu, bs, o);
            const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; bl = ol; }
        }
        if (bl == l) {
#pragma unroll
            for (int i = 0; i < RC_LOC; i++) if (i == bslot) ch[i] = -INFINITY;
        }
        if (l == k) { sel_id = bi; sel_sc = bs; }
        sum += bs;
    }
    if (l < K31_TOPK) {
        idx[(size_t)row * K31_TOPK + l] = sel_id;
        w[(size_t)row * K31_TOPK + l] = sel_sc / (sum + 1e-20f);
        if (lg) lg[(size_t)row * K31_TOPK + l] = (uint16_t)sel_id;
    }
}
extern "C" int k31_router_cand_local(const float* logits, const float* bias, int e0, int M, void* cand, cudaStream_t s) {
    if (M < 0 || e0 < 0 || e0 + 112 > K31_E) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k_router_cand_local<<<(M + 3) / 4, 128, 0, s>>>(logits, bias, e0, M, (int2*)cand);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_router_cand_topk_log(const void* cand_all, const float* bias, int world, int M, int32_t* idx, float* w, uint16_t* log,
                                       cudaStream_t s) {
    if (M < 0 || world < 1 || world * K31_TOPK > 32 * RC_LOC || world * 112 != K31_E) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k_router_cand_topk<<<(M + 3) / 4, 128, 0, s>>>((const int2*)cand_all, bias, world, M, idx, w, log);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_router_cand_topk(const void* cand_all, const float* bias, int world, int M, int32_t* idx, float* w, cudaStream_t s) {
    return k31_router_cand_topk_log(cand_all, bias, world, M, idx, w, 0, s);
}

// ------------------------------------------------------------------------------------------------ router logits
// out[m][e] = sum_h fp32(x[m][h]) * fp32(W[e][h])  (= F.linear(x.float(), W.float()), strict fp32 FMA, no TF32).
// W bf16 [E_r, H] (this rank's router rows), x bf16 [M, H], out fp32 [M, E_r]. Both bf16->fp32 conversions are exact.
// M <= 16: one warp per expert row reads its W row once for all M token rows (decode / verify: W 1.6 MB per layer).
// M > 16: shared-memory tiles of 32 rows x all E_r experts x 32 k.
#define RL_MAXM 16
#define RL_KW 4            // small path: warps per expert row, each over H / RL_KW (fixed-order combine)
__global__ void __launch_bounds__(32 * RL_KW) k_router_logits_small(const BF* x, const BF* W, int M, int H, int Er, float* out) {
    __shared__ float part[RL_KW][RL_MAXM];
    int e = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    int hs = H / RL_KW, h0 = w * hs;
    float acc[RL_MAXM];
#pragma unroll
    for (int m = 0; m < RL_MAXM; m++) acc[m] = 0.0f;
    const BF* wr = W + (size_t)e * H;
    for (int c = h0 + l * 8; c < h0 + hs; c += 32 * 8) {
        float wv[8]; ld8(wr + c, wv);
#pragma unroll
        for (int m = 0; m < RL_MAXM; m++) {
            if (m < M) {
                float xv[8]; ld8(x + (size_t)m * H + c, xv);
#pragma unroll
                for (int i = 0; i < 8; i++) acc[m] = fmaf(xv[i], wv[i], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < RL_MAXM; m++) if (m < M) { float v = warp_sum(acc[m]); if (l == 0) part[w][m] = v; }
    __syncthreads();
    if (threadIdx.x < M) {
        float v = 0.0f;
        for (int q = 0; q < RL_KW; q++) v += part[q][threadIdx.x];
        out[(size_t)threadIdx.x * Er + e] = v;
    }
}
// tiled path: block = 32 token rows x 28 experts (grid.y = Er / 28), 128 threads, each 1 row x 7 experts, k tiles of 32
#define RL_BM 32
#define RL_BK 32
#define RL_EN 28
#define RL_EMAX 112
__global__ void __launch_bounds__(128) k_router_logits_tiled(const BF* x, const BF* W, int M, int H, int Er, float* out) {
    __shared__ float xs[RL_BM][RL_BK + 1];
    __shared__ float ws[RL_EN][RL_BK + 1];
    int m0 = blockIdx.x * RL_BM, e0 = blockIdx.y * RL_EN, t = threadIdx.x;
    int tm = t >> 2, te = t & 3;          // row m0 + tm, experts e0 + te + 4 j (j < 7)
    float acc[RL_EN / 4];
#pragma unroll
    for (int j = 0; j < RL_EN / 4; j++) acc[j] = 0.0f;
    for (int k0 = 0; k0 < H; k0 += RL_BK) {
        {   // x tile: 32 rows x 4 vec8 = 128 loads, one per thread
            int r = t >> 2, c = (t & 3) * 8; float f[8];
            if (m0 + r < M) ld8(x + (size_t)(m0 + r) * H + k0 + c, f); else { for (int q = 0; q < 8; q++) f[q] = 0.0f; }
            for (int q = 0; q < 8; q++) xs[r][c + q] = f[q];
        }
        if (t < RL_EN * 4) {   // W tile: 28 rows x 4 vec8
            int r = t >> 2, c = (t & 3) * 8; float f[8];
            ld8(W + (size_t)(e0 + r) * H + k0 + c, f);
            for (int q = 0; q < 8; q++) ws[r][c + q] = f[q];
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < RL_BK; kk++) {
            float xv = xs[tm][kk];
#pragma unroll
            for (int j = 0; j < RL_EN / 4; j++) acc[j] = fmaf(xv, ws[te + 4 * j][kk], acc[j]);
        }
        __syncthreads();
    }
    if (m0 + tm < M)
        for (int j = 0; j < RL_EN / 4; j++) out[(size_t)(m0 + tm) * Er + e0 + te + 4 * j] = acc[j];
}
extern "C" int k31_router_logits(const BF* x, const BF* W, int M, int H, int Er, float* out, cudaStream_t s) {
    if (M < 0 || H <= 0 || (H % (RL_BK * RL_KW * 8)) || Er <= 0 || Er > RL_EMAX || (Er % RL_EN)) return K31_ERR_ARG;
    if (!M) return K31_OK;
    if (M <= RL_MAXM) k_router_logits_small<<<Er, 32 * RL_KW, 0, s>>>(x, W, M, H, Er, out);
    else k_router_logits_tiled<<<dim3((M + RL_BM - 1) / RL_BM, Er / RL_EN), 128, 0, s>>>(x, W, M, H, Er, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ MLA output gate
// attn_output * g_proj(x).sigmoid(): sigmoid rounded to bf16 (bf16 tensor op), then the bf16 product.
__global__ void k_mul_sigmoid(const BF* a, int lda, const BF* g, int ldg, int n, BF* out, int ldo) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c >= n) return;
    size_t r = blockIdx.y;
    float fa[8], fg[8];
    ld8(a + r * lda + c, fa); ld8(g + r * ldg + c, fg);
#pragma unroll
    for (int i = 0; i < 8; i++) fa[i] = fa[i] * bf(tobf(1.0f / (1.0f + expf(-fg[i]))));
    st8(out + r * ldo + c, fa);
}
extern "C" int k31_mul_sigmoid(const BF* a, int lda, const BF* g, int ldg, int M, int n, BF* out, int ldo, cudaStream_t s) {
    if (M < 0 || M > 65535 || n <= 0 || (n & 7) || (lda & 7) || (ldg & 7) || (ldo & 7)) return K31_ERR_ARG;
    if (!M) return K31_OK;
    dim3 grid((n / 8 + 127) / 128, M);
    k_mul_sigmoid<<<grid, 128, 0, s>>>(a, lda, g, ldg, n, out, ldo);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ elementwise
__global__ void k_add(const BF* a, const BF* b, size_t n, BF* out) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = tobf(bf(a[i]) + bf(b[i]));
}
__global__ void k_add_f32(const BF* a, const float* b, size_t n, BF* out) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = tobf(bf(a[i]) + bf(tobf(b[i])));
}
__global__ void k_cast(const float* x, size_t n, BF* out) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = tobf(x[i]);
}
static unsigned ew_grid(size_t n) { size_t g = (n + 255) / 256; return (unsigned)(g > 4096 ? 4096 : (g ? g : 1)); }

extern "C" int k31_add_bf16(const BF* a, const BF* b, size_t n, BF* out, cudaStream_t s) {
    if (!n) return K31_OK;
    k_add<<<ew_grid(n), 256, 0, s>>>(a, b, n, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_add_bf16_f32(const BF* a, const float* b, size_t n, BF* out, cudaStream_t s) {
    if (!n) return K31_OK;
    k_add_f32<<<ew_grid(n), 256, 0, s>>>(a, b, n, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
extern "C" int k31_cast_f32_bf16(const float* x, size_t n, BF* out, cudaStream_t s) {
    if (!n) return K31_OK;
    k_cast<<<ew_grid(n), 256, 0, s>>>(x, n, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ embedding
__global__ void k_embed(const BF* table, int lo, int nrows, int H, const int32_t* ids, BF* out) {
    size_t m = blockIdx.x;
    int id = ids[m] - lo;
    BF* o = out + m * H;
    if (id >= 0 && id < nrows) {
        const uint4* t = (const uint4*)(table + (size_t)id * H);
        for (int c = threadIdx.x; c < H / 8; c += blockDim.x) ((uint4*)o)[c] = t[c];
    } else {
        for (int c = threadIdx.x; c < H / 8; c += blockDim.x) ((uint4*)o)[c] = make_uint4(0, 0, 0, 0);
    }
}
extern "C" int k31_embed(const BF* table, int lo, int nrows, int H, const int32_t* ids, int M, BF* out, cudaStream_t s) {
    if (M < 0 || H <= 0 || (H & 7)) return K31_ERR_ARG;
    if (!M) return K31_OK;
    k_embed<<<M, 128, 0, s>>>(table, lo, nrows, H, ids, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
