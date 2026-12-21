// dspark.cu: kernels of the DSpark draft model (kernels/dspark/dspark.h).
// Rounding follows the PyTorch speculators model definition:
// bf16 products / sums where torch keeps bf16 tensors, fp32 softmax and accumulations.
#include "dspark.h"
#include "k31_p12.h"
#include <math.h>

typedef __nv_bfloat16 BF;
static __device__ __forceinline__ float f(BF x) { return __bfloat162float(x); }
static __device__ __forceinline__ BF b16(float x) { return __float2bfloat16(x); }
static __device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }

// ---------------------------------------------------------------------------------------------------------- RoPE
// one warp a (row, head): lane i rotates the pair (i, i + 32) with the frequency index i
__global__ void k_dsp_rope(BF* x, int nh, int ld, const int* d_pos, float theta) {
    const int rh = blockIdx.x, r = rh / nh, h = rh - r * nh, i = threadIdx.x;
    BF* p = x + (size_t)r * ld + (size_t)h * K31_DSP_HD;
    const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)K31_DSP_HD);
    const float ang = (float)(*d_pos + r) * inv;
    float sn, cs; sincosf(ang, &sn, &cs);
    const float c = rb(cs), s = rb(sn);
    const float x1 = f(p[i]), x2 = f(p[i + 32]);
    const float o1 = rb(rb(x1 * c) + rb(-x2 * s)), o2 = rb(rb(x2 * c) + rb(x1 * s));
    __syncwarp();
    p[i] = b16(o1); p[i + 32] = b16(o2);
}
extern "C" int k31_dsp_rope(BF* x, int rows, int nh, int ld, const int* d_pos, float theta, cudaStream_t s) {
    if (rows <= 0 || nh <= 0) return 0;
    k_dsp_rope<<<rows * nh, 32, 0, s>>>(x, nh, ld, d_pos, theta);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ----------------------------------------------------------------------------------------------------- attention
#define DSP_AT 128
__global__ void __launch_bounds__(DSP_AT) k_dsp_attn(const BF* q, const BF* kb, const BF* vb, const BF* ring_k, const BF* ring_v,
                                                     int qh, int kvh, const int* d_pos, BF* out) {
    __shared__ float sq[K31_DSP_HD];
    __shared__ float sc[K31_DSP_WIN + K31_DSP_BLOCK + 1];
    __shared__ float red[DSP_AT];
    __shared__ float acc[2][K31_DSP_HD];
    const int qs = blockIdx.x / qh, h = blockIdx.x - qs * qh, g = h / (qh / kvh), t = threadIdx.x;
    const int p = *d_pos;
    const int lo = p + qs - K31_DSP_WIN + 1 > 0 ? p + qs - K31_DSP_WIN + 1 : 0;
    const int nr = p - lo, nk = nr + qs + 1;                 // ring keys lo .. p-1, then block slots 0 .. qs
    if (t < K31_DSP_HD) sq[t] = f(q[((size_t)qs * qh + h) * K31_DSP_HD + t]);
    __syncthreads();
    float mx = -INFINITY;
    for (int j = t; j < nk; j += DSP_AT) {
        const BF* kp = j < nr ? ring_k + ((size_t)((lo + j) % K31_DSP_WIN) * kvh + g) * K31_DSP_HD
                              : kb + ((size_t)(j - nr) * kvh + g) * K31_DSP_HD;
        float d = 0.f;
#pragma unroll 8
        for (int e = 0; e < K31_DSP_HD; e++) d += sq[e] * f(kp[e]);
        d *= 0.125f;                                          // 1 / sqrt(64)
        sc[j] = d; mx = d > mx ? d : mx;
    }
    red[t] = mx; __syncthreads();
    for (int o = DSP_AT / 2; o > 0; o >>= 1) { if (t < o) red[t] = red[t + o] > red[t] ? red[t + o] : red[t]; __syncthreads(); }
    mx = red[0]; __syncthreads();
    float sum = 0.f;
    for (int j = t; j < nk; j += DSP_AT) { const float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
    red[t] = sum; __syncthreads();
    for (int o = DSP_AT / 2; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    const float inv = 1.0f / red[0];
    // weighted values: thread t sums dimension t % 64 over the keys j = t / 64, t / 64 + 2, ..
    const int dd = t & (K31_DSP_HD - 1), half = t >> 6;
    float a = 0.f;
    for (int j = half; j < nk; j += 2) {
        const BF* vp = j < nr ? ring_v + ((size_t)((lo + j) % K31_DSP_WIN) * kvh + g) * K31_DSP_HD
                              : vb + ((size_t)(j - nr) * kvh + g) * K31_DSP_HD;
        a += sc[j] * f(vp[dd]);
    }
    acc[half][dd] = a; __syncthreads();
    if (t < K31_DSP_HD) out[((size_t)qs * qh + h) * K31_DSP_HD + t] = b16((acc[0][t] + acc[1][t]) * inv);
}
extern "C" int k31_dsp_attn_ex(const BF* q, const BF* kb, const BF* vb, const BF* ring_k, const BF* ring_v,
                               int BS, int qh, int kvh, const int* d_pos, BF* out, cudaStream_t s) {
    if (BS <= 0 || BS > K31_DSP_BLOCK || qh <= 0 || kvh <= 0 || (qh % kvh) != 0) return -1;
    k_dsp_attn<<<BS * qh, DSP_AT, 0, s>>>(q, kb, vb, ring_k, ring_v, qh, kvh, d_pos, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int k31_dsp_attn(const BF* q, const BF* kb, const BF* vb, const BF* ring_k, const BF* ring_v, int BS, const int* d_pos,
                            BF* out, cudaStream_t s) {
    return k31_dsp_attn_ex(q, kb, vb, ring_k, ring_v, BS, K31_DSP_QH, K31_DSP_KVH, d_pos, out, s);
}

// ------------------------------------------------------------------------------------------------------ KV store
__global__ void k_dsp_kv_store(const BF* k, const BF* v, int kvh, const int* d_count, const int* d_pos, BF* ring_k, BF* ring_v) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (r >= *d_count) return;
    const size_t slot = (size_t)((*d_pos + r) % K31_DSP_WIN), n = (size_t)kvh * K31_DSP_HD;
    for (size_t i = (size_t)t; i < n; i += (size_t)blockDim.x) {
        ring_k[slot * n + i] = k[(size_t)r * n + i];
        ring_v[slot * n + i] = v[(size_t)r * n + i];
    }
}
extern "C" int k31_dsp_kv_store_ex(const BF* k, const BF* v, int rows, int kvh, const int* d_count, const int* d_pos,
                                   BF* ring_k, BF* ring_v, cudaStream_t s) {
    if (rows <= 0) return 0;
    if (kvh <= 0) return -1;
    const int nth = (kvh * K31_DSP_HD <= 256) ? (kvh * K31_DSP_HD) : 256;
    k_dsp_kv_store<<<rows, nth, 0, s>>>(k, v, kvh, d_count, d_pos, ring_k, ring_v);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int k31_dsp_kv_store(const BF* k, const BF* v, int rows, const int* d_count, const int* d_pos, BF* ring_k, BF* ring_v,
                                cudaStream_t s) {
    return k31_dsp_kv_store_ex(k, v, rows, K31_DSP_KVH, d_count, d_pos, ring_k, ring_v, s);
}

__global__ void k_dsp_concat_cols_bf16(const BF* __restrict__ a, const BF* __restrict__ b, int M, int w0, int w1, BF* __restrict__ out) {
    const int tot = w0 + w1;
    const size_t n = (size_t)M * (size_t)tot;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int m = (int)(idx / (size_t)tot), c = (int)(idx % (size_t)tot);
    out[idx] = (c < w0) ? a[(size_t)m * w0 + c] : b[(size_t)m * w1 + (c - w0)];
}
extern "C" int k31_dsp_concat_cols_bf16(const BF* a, const BF* b, int M, int w0, int w1, BF* out, cudaStream_t s) {
    const size_t n = (size_t)M * (size_t)(w0 + w1);
    if (!n) return 0;
    k_dsp_concat_cols_bf16<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(a, b, M, w0, w1, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ---------------------------------------------------------------------------------------------------- SiLU * up
__global__ void k_dsp_silu_mul(const BF* g, const BF* u, size_t n, BF* out) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = f(g[i]);
    const float sl = rb(x / (1.0f + expf(-x)));
    out[i] = b16(sl * f(u[i]));
}
extern "C" int k31_dsp_silu_mul(const BF* g, const BF* u, int M, int n, BF* out, cudaStream_t s) {
    const size_t N = (size_t)M * n;
    if (N == 0) return 0;
    k_dsp_silu_mul<<<(unsigned)((N + 255) / 256), 256, 0, s>>>(g, u, N, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------------------------- Markov argmax
// the greedy key of hk.cu (value order, then the lower id)
static __device__ __forceinline__ unsigned long long am_key(float v, int id) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xffffffffu - (unsigned)id);
}
#define DSP_MR 512           // Markov rank
#define DSP_MW 8             // warps a block
#define DSP_MRW 8            // vocabulary rows a warp
// host/specsamp.h sv_mix / sv_hash; Gumbel of the 24 high bits in fp32 (tests/host/specsamp_test.cpp)
static __device__ __forceinline__ unsigned long long dsp_mix(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
static __device__ __forceinline__ float dsp_gumbel(unsigned long long seed, long long pos, int id) {
    const unsigned long long h = dsp_mix(seed ^ dsp_mix(((unsigned long long)pos << 20) ^ (unsigned long long)(unsigned)id ^ 0x5851f42d4c957f2dull));
    const float u = ((float)(unsigned)(h >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}
__global__ void __launch_bounds__(DSP_MW * 32) k_dsp_markov_key(const BF* logits, int nv, int id0, const BF* W2, const BF* W1,
                                                                const int32_t* d_prev, unsigned long long* key,
                                                                const k31_dsp_samp* d_samp, const int* d_pos, int slot, float* score) {
    __shared__ float pe[DSP_MR];
    __shared__ unsigned long long sb[DSP_MW];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const BF* w1 = W1 + (size_t)(*d_prev) * DSP_MR;
    for (int i = t; i < DSP_MR; i += blockDim.x) pe[i] = f(w1[i]);
    float tinv = 0.f; unsigned long long sd = 0; long long pp = 0; int keyed_target = 0;
    if (d_samp) { tinv = d_samp->tinv; sd = d_samp->seed; pp = (long long)(*d_pos) + slot + 1; keyed_target = d_samp->pad; }
    __syncthreads();
    unsigned long long best = 0;
    const int r0 = (blockIdx.x * DSP_MW + w) * DSP_MRW;
    for (int rr = 0; rr < DSP_MRW; rr++) {
        const int i = r0 + rr;
        if (i >= nv) break;
        const BF* row = W2 + (size_t)i * DSP_MR;
        float d = 0.f;
#pragma unroll
        for (int e = lane; e < DSP_MR; e += 32) d += f(row[e]) * pe[e];
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        const float v = f(logits[i]) + rb(d);
        if (score && lane == 0) score[i] = v;
        const float sc = (tinv > 0.f && !keyed_target) ? v * tinv + dsp_gumbel(sd, pp, id0 + i) : v;
        const unsigned long long k = am_key(sc, id0 + i);
        best = k > best ? k : best;
    }
    if (lane == 0) sb[w] = best;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < DSP_MW; i++) best = sb[i] > best ? sb[i] : best;
        best = sb[0] > best ? sb[0] : best;
        atomicMax(key, best);
    }
}
extern "C" int k31_dsp_markov_key(const BF* logits, int nv, int id0, const BF* W2, const BF* W1, const int32_t* d_prev,
                                  unsigned long long* key, const k31_dsp_samp* d_samp, const int* d_pos, int slot, float* score,
                                  cudaStream_t s) {
    if (nv <= 0 || (d_samp && !d_pos)) return -1;
    if (cudaMemsetAsync(key, 0, 8, s) != cudaSuccess) return -1;
    const int per = DSP_MW * DSP_MRW;
    k_dsp_markov_key<<<(nv + per - 1) / per, DSP_MW * 32, 0, s>>>(logits, nv, id0, W2, W1, d_prev, key, d_samp, d_pos, slot, score);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// --------------------------------------------------------------------------------------------------- confidence
__global__ void k_dsp_conf(const BF* h, const BF* W1, const int32_t* d_prev, const BF* w, const BF* b, float* out) {
    __shared__ float red[256];
    const int t = threadIdx.x, H = 7168;
    const BF* w1 = W1 + (size_t)(*d_prev) * DSP_MR;
    float d = 0.f;
    for (int i = t; i < H; i += 256) d += f(h[i]) * f(w[i]);
    for (int i = t; i < DSP_MR; i += 256) d += f(w1[i]) * f(w[H + i]);
    red[t] = d; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    if (t == 0) {
        const float z = rb(rb(red[0]) + f(b[0]));
        *out = 1.0f / (1.0f + expf(-z));
    }
}
extern "C" int k31_dsp_conf(const BF* h, const BF* W1, const int32_t* d_prev, const BF* w, const BF* b, float* out, cudaStream_t s) {
    k_dsp_conf<<<1, 256, 0, s>>>(h, W1, d_prev, w, b, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------------------------- aux capture
__global__ void k_dsp_aux_copy(const uint4* src, int r0, int j, const int* d_pos, const int* d_lo, const int* d_allw, int mine,
                               uint4* ring) {
    if (!mine && !*d_allw) return;
    const int r = blockIdx.x, pos = *d_pos + r0 + r;
    if (pos < *d_lo) return;
    const int W = 7168 * 2 / 16;                              // uint4 a row
    const uint4* a = src + (size_t)r * W;
    uint4* b = ring + ((size_t)(pos % K31_DSP_WIN) * 5 + j) * W;
    for (int i = threadIdx.x; i < W; i += blockDim.x) b[i] = a[i];
}
extern "C" int k31_dsp_aux_copy(const BF* src, int n, int r0, int j, const int* d_pos, const int* d_lo, const int* d_allw, int mine,
                                BF* ring, cudaStream_t s) {
    if (n <= 0) return 0;
    if (j < 0 || j >= 5) return -1;
    k_dsp_aux_copy<<<n, 128, 0, s>>>((const uint4*)src, r0, j, d_pos, d_lo, d_allw, mine, (uint4*)ring);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------- SpecTree multi-branch beam-tree
static __device__ __forceinline__ void dsp_top4_insert(unsigned long long* uk, float* rs, unsigned long long k, float v) {
    if (k <= uk[3]) return;
    int p = 3;
    while (p > 0 && k > uk[p - 1]) { uk[p] = uk[p - 1]; rs[p] = rs[p - 1]; p--; }
    uk[p] = k; rs[p] = v;
}
static __device__ __forceinline__ void dsp_lse_add(float* m, float* s, float x) {
    if (!(x > -INFINITY)) return;
    if (x > *m) {
        *s = (*m > -INFINITY) ? (*s * expf(*m - x) + 1.0f) : 1.0f;
        *m = x;
    } else {
        *s += expf(x - *m);
    }
}
static __device__ __forceinline__ void dsp_lse_merge(float* m, float* s, float m2, float s2) {
    if (!(m2 > -INFINITY) || !(s2 > 0.0f)) return;
    if (!(*m > -INFINITY) || !(*s > 0.0f)) { *m = m2; *s = s2; return; }
    if (m2 > *m) { *s = *s * expf(*m - m2) + s2; *m = m2; }
    else { *s += s2 * expf(m2 - *m); }
}

__global__ void k_dsp_conf_batch(const BF* h, const BF* W1, const int32_t* d_prev, const BF* w, const BF* b, float* out) {
    __shared__ float red[256];
    const int br = blockIdx.x, t = threadIdx.x, H = 7168;
    const int32_t prev = d_prev[br];
    if (prev < 0) {
        if (t == 0) out[br] = 0.0f;
        return;
    }
    const BF* w1 = W1 + (size_t)prev * DSP_MR;
    float d = 0.f;
    for (int i = t; i < H; i += 256) d += f(h[i]) * f(w[i]);
    for (int i = t; i < DSP_MR; i += 256) d += f(w1[i]) * f(w[H + i]);
    red[t] = d; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    if (t == 0) {
        const float z = rb(rb(red[0]) + f(b[0]));
        out[br] = 1.0f / (1.0f + expf(-z));
    }
}
extern "C" int k31_dsp_conf_batch(const BF* h, const BF* W1, const int32_t* d_prev, int nb, const BF* w, const BF* b,
                                  float* out, cudaStream_t s) {
    if (nb <= 0 || nb > K31_DSP_BEAM) return -1;
    k_dsp_conf_batch<<<nb, 256, 0, s>>>(h, W1, d_prev, w, b, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" size_t k31_dsp_beam_ws_bytes(int nv) {
    if (nv <= 0) return 0;
    const int per = DSP_MW * DSP_MRW;
    const int ncta = (nv + per - 1) / per;
    return ((size_t)ncta * K31_DSP_BEAM * sizeof(k31_dsp_shard_top) + 255) & ~(size_t)255;
}

// Stage 1: stream W2 [nv][512] ONCE across all nb <= 4 active parent branches, writing per-CTA top-4 + lse partials.
__global__ void __launch_bounds__(DSP_MW * 32) k_dsp_markov_beam_cta(
    const BF* __restrict__ logits, int nv, int id0, const BF* __restrict__ W2, const BF* __restrict__ W1,
    const int32_t* __restrict__ d_prev, int nb, const k31_dsp_samp* __restrict__ d_samp, const int* __restrict__ d_pos,
    int slot, float* __restrict__ qscore_out, k31_dsp_shard_top* __restrict__ part) {
    __shared__ float pe[K31_DSP_BEAM][DSP_MR];
    __shared__ k31_dsp_shard_top sw[DSP_MW][K31_DSP_BEAM];
    __shared__ int32_t sprev[K31_DSP_BEAM];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    if (t < K31_DSP_BEAM) sprev[t] = (t < nb) ? d_prev[t] : -1;
    __syncthreads();
    for (int b = 0; b < nb; b++) {
        const int32_t pv = sprev[b];
        if (pv >= 0) {
            const BF* w1 = W1 + (size_t)pv * DSP_MR;
            for (int i = t; i < DSP_MR; i += blockDim.x) pe[b][i] = f(w1[i]);
        } else {
            for (int i = t; i < DSP_MR; i += blockDim.x) pe[b][i] = 0.0f;
        }
    }
    float tinv = 0.f; unsigned long long sd = 0; long long pp = 0; int keyed_target = 0;
    if (d_samp) { tinv = d_samp->tinv; sd = d_samp->seed; pp = (long long)(*d_pos) + slot + 1; keyed_target = d_samp->pad; }
    __syncthreads();

    unsigned long long uk[4] = {0ull, 0ull, 0ull, 0ull};
    float rs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lm = -INFINITY, ls = 0.0f;

    const int r0 = (blockIdx.x * DSP_MW + w) * DSP_MRW;
    for (int rr = 0; rr < DSP_MRW; rr++) {
        const int i = r0 + rr;
        if (i >= nv) break;
        const uint4* row4 = (const uint4*)(W2 + (size_t)i * DSP_MR);
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if (nb == 1) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int idx4 = c * 32 + lane;
                const uint4 u = row4[idx4];
                const BF* bp = (const BF*)&u;
                const int base_e = idx4 * 8;
#pragma unroll
                for (int k = 0; k < 8; k++) d0 += f(bp[k]) * pe[0][base_e + k];
            }
            for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        } else {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int idx4 = c * 32 + lane;
                const uint4 u = row4[idx4];
                const BF* bp = (const BF*)&u;
                const int base_e = idx4 * 8;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const float rw = f(bp[k]);
                    const int e = base_e + k;
                    d0 += rw * pe[0][e]; d1 += rw * pe[1][e];
                    d2 += rw * pe[2][e]; d3 += rw * pe[3][e];
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
        }
        if (lane < nb) {
            const int b = lane;
            if (sprev[b] >= 0) {
                const float dv = (b == 0) ? d0 : ((b == 1) ? d1 : ((b == 2) ? d2 : d3));
                const float v = f(logits[i]) + rb(dv);
                if (qscore_out) qscore_out[(size_t)b * nv + i] = v;
                const float vs = (tinv > 0.f) ? (v * tinv) : v;
                dsp_lse_add(&lm, &ls, vs);
                float sc = v;
                if (tinv > 0.f && !keyed_target) {
                    const int qslot = (slot == 0) ? 0 : (1 + (slot - 1) * K31_DSP_BEAM + b);
                    const unsigned long long sdb = sd ^ ((unsigned long long)qslot * 0x9e3779b97f4a7c15ull);
                    sc = vs + dsp_gumbel(sdb, pp, id0 + i);
                }
                dsp_top4_insert(uk, rs, am_key(sc, id0 + i), v);
            }
        }
    }
    if (lane < nb) {
        const int b = lane;
#pragma unroll
        for (int j = 0; j < 4; j++) { sw[w][b].key[j] = uk[j]; sw[w][b].raw_sc[j] = rs[j]; }
        sw[w][b].lse_max = lm;
        sw[w][b].lse_sum = ls;
    }
    __syncthreads();
    if (w < nb && lane == 0) {
        const int b = w;
        unsigned long long bk[4] = {0ull, 0ull, 0ull, 0ull};
        float brs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float bm = -INFINITY, bs = 0.0f;
        for (int ww = 0; ww < DSP_MW; ww++) {
            dsp_lse_merge(&bm, &bs, sw[ww][b].lse_max, sw[ww][b].lse_sum);
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (sw[ww][b].key[j]) dsp_top4_insert(bk, brs, sw[ww][b].key[j], sw[ww][b].raw_sc[j]);
        }
        k31_dsp_shard_top* dst = part + (size_t)blockIdx.x * nb + b;
#pragma unroll
        for (int j = 0; j < 4; j++) { dst->key[j] = bk[j]; dst->raw_sc[j] = brs[j]; }
        dst->lse_max = bm; dst->lse_sum = bs; dst->pad[0] = 0.f; dst->pad[1] = 0.f;
    }
}

// Stage 2: deterministic 1-warp reduction over the ncta CTA partials for each branch b in [0, nb).
__global__ void __launch_bounds__(32) k_dsp_markov_beam_red(const k31_dsp_shard_top* __restrict__ part, int ncta, int nb,
                                                            k31_dsp_shard_top* __restrict__ out) {
    __shared__ k31_dsp_shard_top sl[32];
    const int b = blockIdx.x, lane = threadIdx.x;
    unsigned long long uk[4] = {0ull, 0ull, 0ull, 0ull};
    float rs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lm = -INFINITY, ls = 0.0f;
    for (int c = lane; c < ncta; c += 32) {
        const k31_dsp_shard_top& p = part[(size_t)c * nb + b];
        dsp_lse_merge(&lm, &ls, p.lse_max, p.lse_sum);
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (p.key[j]) dsp_top4_insert(uk, rs, p.key[j], p.raw_sc[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) { sl[lane].key[j] = uk[j]; sl[lane].raw_sc[j] = rs[j]; }
    sl[lane].lse_max = lm; sl[lane].lse_sum = ls;
    __syncwarp();
    if (lane == 0) {
        unsigned long long fk[4] = {0ull, 0ull, 0ull, 0ull};
        float frs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float fm = -INFINITY, fs = 0.0f;
        for (int l = 0; l < 32; l++) {
            dsp_lse_merge(&fm, &fs, sl[l].lse_max, sl[l].lse_sum);
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (sl[l].key[j]) dsp_top4_insert(fk, frs, sl[l].key[j], sl[l].raw_sc[j]);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) { out[b].key[j] = fk[j]; out[b].raw_sc[j] = frs[j]; }
        out[b].lse_max = fm; out[b].lse_sum = fs; out[b].pad[0] = 0.f; out[b].pad[1] = 0.f;
    }
}

extern "C" int k31_dsp_markov_beam(const BF* logits, int nv, int id0, const BF* W2, const BF* W1,
                                   const int32_t* d_prev, int nb, const k31_dsp_samp* d_samp, const int* d_pos, int slot,
                                   float* qscore_out, void* ws, k31_dsp_shard_top* out_shard, cudaStream_t s) {
    if (nv <= 0 || nb <= 0 || nb > K31_DSP_BEAM || !ws || !out_shard || (d_samp && !d_pos)) return -1;
    const int per = DSP_MW * DSP_MRW;
    const int ncta = (nv + per - 1) / per;
    k31_dsp_shard_top* part = (k31_dsp_shard_top*)ws;
    k_dsp_markov_beam_cta<<<ncta, DSP_MW * 32, 0, s>>>(logits, nv, id0, W2, W1, d_prev, nb, d_samp, d_pos, slot, qscore_out, part);
    k_dsp_markov_beam_red<<<nb, 32, 0, s>>>(part, ncta, nb, out_shard);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Deterministic 1-CTA global merge & next-beam selection (identical bits on every TP rank).
__global__ void __launch_bounds__(32) k_dsp_beam_pick(
    const k31_dsp_shard_top* __restrict__ gathered, int world, int nb, int slot, const k31_dsp_samp* __restrict__ d_samp,
    const int* __restrict__ d_pos,
    const int32_t* __restrict__ d_prev, const int32_t* __restrict__ d_pnode, const float* __restrict__ d_pcum,
    const float* __restrict__ d_conf, k31_dsp_cand* __restrict__ d_tcand, int cand_off,
    int32_t* __restrict__ d_next_prev, int32_t* __restrict__ d_next_pnode, float* __restrict__ d_next_pcum) {
    if (threadIdx.x != 0) return;
    const float tinv = d_samp ? d_samp->tinv : 0.0f;
    const int keyed_target = d_samp ? d_samp->pad : 0;
    const float scale = (tinv > 0.0f) ? tinv : 1.0f;
    const unsigned long long sd = d_samp ? d_samp->seed : 0ull;
    const long long pp = d_pos ? ((long long)(*d_pos) + slot + 1) : 0ll;
    for (int b = 0; b < nb; b++) {
        k31_dsp_cand* dst = d_tcand + cand_off + b * K31_DSP_TOPK;
        const int32_t pv = d_prev[b];
        if (pv < 0) {
            for (int j = 0; j < K31_DSP_TOPK; j++) {
                dst[j].tok = -1; dst[j].parent_cand = -1; dst[j].depth = slot + 1;
                dst[j].qslot = -1; dst[j].rank_in_par = j; dst[j].q_prob = 0.f; dst[j].cum_prob = 0.f; dst[j].pad = 0.f;
            }
            continue;
        }
        unsigned long long gk[4] = {0ull, 0ull, 0ull, 0ull};
        float grs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float gm = -INFINITY, gs = 0.0f;
        for (int r = 0; r < world; r++) {
            const k31_dsp_shard_top& sh = gathered[r * nb + b];
            dsp_lse_merge(&gm, &gs, sh.lse_max, sh.lse_sum);
            for (int j = 0; j < K31_DSP_TOPK; j++)
                if (sh.key[j]) dsp_top4_insert(gk, grs, sh.key[j], sh.raw_sc[j]);
        }
        const float lse = (gm > -INFINITY && gs > 0.0f) ? (gm + logf(gs)) : 0.0f;
        const float cf = fminf(fmaxf(d_conf[b], 0.0f), 0.995f);
        const float pcum = (slot == 0) ? 1.0f : d_pcum[b];
        const int32_t pnode = (slot == 0) ? -1 : d_pnode[b];
        const int32_t qslot = (slot == 0) ? 0 : (1 + (slot - 1) * K31_DSP_BEAM + b);
        float g_sc0 = -INFINITY;
        if (keyed_target && tinv > 0.0f && d_pos && gk[0]) {
            const int32_t gid0 = (int32_t)(0xffffffffu - (uint32_t)(gk[0] & 0xffffffffull));
            g_sc0 = grs[0] * scale + dsp_gumbel(sd, pp, gid0);
        }
        float q0 = 0.0f;
        for (int j = 0; j < K31_DSP_TOPK; j++) {
            if (!gk[j]) {
                dst[j].tok = -1; dst[j].parent_cand = pnode; dst[j].depth = slot + 1;
                dst[j].qslot = qslot; dst[j].rank_in_par = j; dst[j].q_prob = 0.f; dst[j].cum_prob = 0.f; dst[j].pad = 0.f;
                continue;
            }
            const int32_t gid = (int32_t)(0xffffffffu - (uint32_t)(gk[j] & 0xffffffffull));
            const float qp = (gm > -INFINITY && gs > 0.0f) ? expf(grs[j] * scale - lse) : 0.0f;
            if (j == 0) q0 = qp;
            float p_acc;
            if (j == 0) {
                p_acc = cf;
            } else if (keyed_target && tinv > 0.0f && d_pos) {
                const float r_rem = (1.0f - cf) * (qp / fmaxf(1.0f - q0, 1e-4f));
                const float r_rat = cf * (qp / fmaxf(q0, 1e-4f));
                p_acc = fminf(r_rem, r_rat);
                if (qp >= 0.08f) {
                    const float g_scj = grs[j] * scale + dsp_gumbel(sd, pp, gid);
                    if (g_scj > g_sc0) {
                        const float boost = ((j == 1) ? 0.62f : 0.42f) * cf;
                        if (boost > p_acc) p_acc = boost;
                    }
                }
            } else if (tinv > 0.0f) {
                // Under Gumbel-top-K (T > 0), tree inclusion must not post-select on the sampled child's q(D_j);
                // depend only on parent confidence cf and rank j so conditional distribution q_{-S} is exact.
                const float wj = (j == 1) ? 0.55f : ((j == 2) ? 0.25f : 0.12f);
                p_acc = (1.0f - cf) * cf * wj;
            } else {
                const float r_rem = (1.0f - cf) * (qp / fmaxf(1.0f - q0, 1e-4f));
                const float r_rat = cf * (qp / fmaxf(q0, 1e-4f));
                p_acc = fminf(r_rem, r_rat);
            }
            p_acc = fminf(fmaxf(p_acc, 0.0f), 0.995f);
            dst[j].tok = gid;
            dst[j].parent_cand = pnode;
            dst[j].depth = slot + 1;
            dst[j].qslot = qslot;
            dst[j].rank_in_par = j;
            dst[j].q_prob = qp;
            dst[j].cum_prob = pcum * p_acc;
            dst[j].pad = 0.f;
        }
    }
    if (d_next_prev && d_next_pnode && d_next_pcum) {
        const int ntot = nb * K31_DSP_TOPK;
        int used[16] = {0};
        for (int s = 0; s < K31_DSP_BEAM; s++) {
            int best = -1;
            float bv = 0.0f;
            for (int i = 0; i < ntot; i++) {
                if (used[i]) continue;
                const k31_dsp_cand& c = d_tcand[cand_off + i];
                if (c.tok >= 0 && c.cum_prob > bv) { bv = c.cum_prob; best = i; }
            }
            if (best >= 0) {
                used[best] = 1;
                d_next_prev[s] = d_tcand[cand_off + best].tok;
                d_next_pnode[s] = cand_off + best;
                d_next_pcum[s] = d_tcand[cand_off + best].cum_prob;
            } else {
                d_next_prev[s] = -1;
                d_next_pnode[s] = -1;
                d_next_pcum[s] = 0.0f;
            }
        }
    }
}

extern "C" int k31_dsp_beam_pick(const k31_dsp_shard_top* gathered, int world, int nb, int slot,
                                 const k31_dsp_samp* d_samp, const int* d_pos, const int32_t* d_prev, const int32_t* d_pnode,
                                 const float* d_pcum, const float* d_conf, k31_dsp_cand* d_tcand, int cand_off,
                                 int32_t* d_next_prev, int32_t* d_next_pnode, float* d_next_pcum, cudaStream_t s) {
    if (!gathered || world < 1 || nb < 1 || nb > K31_DSP_BEAM || !d_prev || !d_conf || !d_tcand) return -1;
    k_dsp_beam_pick<<<1, 32, 0, s>>>(gathered, world, nb, slot, d_samp, d_pos, d_prev, d_pnode, d_pcum, d_conf, d_tcand,
                                     cand_off, d_next_prev, d_next_pnode, d_next_pcum);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ------------------------------------------------------------------------------- Lossless 12-bit (P12) Markov W2 kernels
static __device__ __forceinline__ void dsp_p12_w8(const uint8_t* d, uint32_t b_raw, int lane, float* w) {
    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(d + lane * 8));
    const uint32_t hi = __ldg(reinterpret_cast<const unsigned int*>(d + 256 + lane * 4));
    const uint32_t b0 = (b_raw - 15u) << 23;
    uint32_t c[8];
    c[0] = lo.x; c[1] = lo.x >> 12; c[2] = (lo.x >> 24) | (lo.y << 8); c[3] = lo.y >> 4;
    c[4] = lo.y >> 16; c[5] = (lo.y >> 28) | (hi << 4); c[6] = hi >> 8; c[7] = hi >> 20;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        const uint32_t v = c[t];
        const uint32_t bits = (v & 0x780u) ? (b0 + ((v & 0x7ffu) << 16) + ((v & 0x800u) << 20)) : 0u;
        w[t] = __uint_as_float(bits);
    }
}

__global__ void __launch_bounds__(DSP_MW * 32) k_dsp_markov_key_p12(
    const BF* __restrict__ logits, int nv, int id0, k31_p12_mat W2, const BF* __restrict__ W1,
    const int32_t* __restrict__ d_prev, unsigned long long* __restrict__ key,
    const k31_dsp_samp* __restrict__ d_samp, const int* __restrict__ d_pos, int slot, float* __restrict__ score) {
    __shared__ float pe[DSP_MR];
    __shared__ unsigned long long sb[DSP_MW];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const BF* w1 = W1 + (size_t)(*d_prev) * DSP_MR;
    for (int i = t; i < DSP_MR; i += blockDim.x) pe[i] = f(w1[i]);
    float tinv = 0.f; unsigned long long sd = 0; long long pp = 0; int keyed_target = 0;
    if (d_samp) { tinv = d_samp->tinv; sd = d_samp->seed; pp = (long long)(*d_pos) + slot + 1; keyed_target = d_samp->pad; }
    __syncthreads();
    unsigned long long best = 0;
    const int r0 = (blockIdx.x * DSP_MW + w) * DSP_MRW;
    for (int rr = 0; rr < DSP_MRW; rr++) {
        const int i = r0 + rr;
        if (i >= nv) break;
        const uint8_t* rdat = W2.data + (size_t)i * 2 * K31_P12_CHUNK_B;
        const uint8_t* rbas = W2.base + (size_t)i * 2;
        float d = 0.f;
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float rw[8];
            dsp_p12_w8(rdat + c * K31_P12_CHUNK_B, (uint32_t)__ldg(rbas + c), lane, rw);
            const int base_e = c * 256 + lane * 8;
#pragma unroll
            for (int k = 0; k < 8; k++) d = fmaf(rw[k], pe[base_e + k], d);
        }
        const uint32_t e0 = __ldg(W2.exc_ptr + i), e1 = __ldg(W2.exc_ptr + i + 1);
        for (uint32_t ex = e0; ex < e1; ex++) {
            const uint32_t ev = __ldg(W2.exc + ex);
            const int col = (int)(ev & 0xffffu);
            if (((col >> 3) & 31) == lane) d = fmaf(__uint_as_float(ev & 0xffff0000u), pe[col], d);
        }
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        const float v = f(logits[i]) + rb(d);
        if (score && lane == 0) score[i] = v;
        const float sc = (tinv > 0.f && !keyed_target) ? v * tinv + dsp_gumbel(sd, pp, id0 + i) : v;
        const unsigned long long k = am_key(sc, id0 + i);
        best = k > best ? k : best;
    }
    if (lane == 0) sb[w] = best;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < DSP_MW; i++) best = sb[i] > best ? sb[i] : best;
        best = sb[0] > best ? sb[0] : best;
        atomicMax(key, best);
    }
}

extern "C" int k31_dsp_markov_key_p12(const BF* logits, int nv, int id0, const k31_p12_mat* W2, const BF* W1,
                                      const int32_t* d_prev, unsigned long long* key, const k31_dsp_samp* d_samp,
                                      const int* d_pos, int slot, float* score, cudaStream_t s) {
    if (nv <= 0 || !W2 || !W2->data || W2->k != DSP_MR || (d_samp && !d_pos)) return -1;
    if (cudaMemsetAsync(key, 0, 8, s) != cudaSuccess) return -1;
    const int per = DSP_MW * DSP_MRW;
    k_dsp_markov_key_p12<<<(nv + per - 1) / per, DSP_MW * 32, 0, s>>>(logits, nv, id0, *W2, W1, d_prev, key, d_samp, d_pos, slot, score);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

__global__ void __launch_bounds__(DSP_MW * 32) k_dsp_markov_beam_cta_p12(
    const BF* __restrict__ logits, int nv, int id0, k31_p12_mat W2, const BF* __restrict__ W1,
    const int32_t* __restrict__ d_prev, int nb, const k31_dsp_samp* __restrict__ d_samp, const int* __restrict__ d_pos,
    int slot, float* __restrict__ qscore_out, k31_dsp_shard_top* __restrict__ part) {
    __shared__ float pe[K31_DSP_BEAM][DSP_MR];
    __shared__ k31_dsp_shard_top sw[DSP_MW][K31_DSP_BEAM];
    __shared__ int32_t sprev[K31_DSP_BEAM];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    if (t < K31_DSP_BEAM) sprev[t] = (t < nb) ? d_prev[t] : -1;
    __syncthreads();
    for (int b = 0; b < nb; b++) {
        const int32_t pv = sprev[b];
        if (pv >= 0) {
            const BF* w1 = W1 + (size_t)pv * DSP_MR;
            for (int i = t; i < DSP_MR; i += blockDim.x) pe[b][i] = f(w1[i]);
        } else {
            for (int i = t; i < DSP_MR; i += blockDim.x) pe[b][i] = 0.0f;
        }
    }
    float tinv = 0.f; unsigned long long sd = 0; long long pp = 0; int keyed_target = 0;
    if (d_samp) { tinv = d_samp->tinv; sd = d_samp->seed; pp = (long long)(*d_pos) + slot + 1; keyed_target = d_samp->pad; }
    __syncthreads();

    unsigned long long uk[4] = {0ull, 0ull, 0ull, 0ull};
    float rs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float lm = -INFINITY, ls = 0.0f;

    const int r0 = (blockIdx.x * DSP_MW + w) * DSP_MRW;
    for (int rr = 0; rr < DSP_MRW; rr++) {
        const int i = r0 + rr;
        if (i >= nv) break;
        const uint8_t* rdat = W2.data + (size_t)i * 2 * K31_P12_CHUNK_B;
        const uint8_t* rbas = W2.base + (size_t)i * 2;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        if (nb == 1) {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                float rw[8];
                dsp_p12_w8(rdat + c * K31_P12_CHUNK_B, (uint32_t)__ldg(rbas + c), lane, rw);
                const int base_e = c * 256 + lane * 8;
#pragma unroll
                for (int k = 0; k < 8; k++) d0 = fmaf(rw[k], pe[0][base_e + k], d0);
            }
            const uint32_t e0 = __ldg(W2.exc_ptr + i), e1 = __ldg(W2.exc_ptr + i + 1);
            for (uint32_t ex = e0; ex < e1; ex++) {
                const uint32_t ev = __ldg(W2.exc + ex);
                const int col = (int)(ev & 0xffffu);
                if (((col >> 3) & 31) == lane) d0 = fmaf(__uint_as_float(ev & 0xffff0000u), pe[0][col], d0);
            }
            for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        } else {
#pragma unroll
            for (int c = 0; c < 2; c++) {
                float rw[8];
                dsp_p12_w8(rdat + c * K31_P12_CHUNK_B, (uint32_t)__ldg(rbas + c), lane, rw);
                const int base_e = c * 256 + lane * 8;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int e = base_e + k;
                    d0 = fmaf(rw[k], pe[0][e], d0); d1 = fmaf(rw[k], pe[1][e], d1);
                    d2 = fmaf(rw[k], pe[2][e], d2); d3 = fmaf(rw[k], pe[3][e], d3);
                }
            }
            const uint32_t e0 = __ldg(W2.exc_ptr + i), e1 = __ldg(W2.exc_ptr + i + 1);
            for (uint32_t ex = e0; ex < e1; ex++) {
                const uint32_t ev = __ldg(W2.exc + ex);
                const int col = (int)(ev & 0xffffu);
                if (((col >> 3) & 31) == lane) {
                    const float wv = __uint_as_float(ev & 0xffff0000u);
                    d0 = fmaf(wv, pe[0][col], d0); d1 = fmaf(wv, pe[1][col], d1);
                    d2 = fmaf(wv, pe[2][col], d2); d3 = fmaf(wv, pe[3][col], d3);
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, o);
                d1 += __shfl_xor_sync(0xffffffffu, d1, o);
                d2 += __shfl_xor_sync(0xffffffffu, d2, o);
                d3 += __shfl_xor_sync(0xffffffffu, d3, o);
            }
        }
        if (lane < nb) {
            const int b = lane;
            if (sprev[b] >= 0) {
                const float dv = (b == 0) ? d0 : ((b == 1) ? d1 : ((b == 2) ? d2 : d3));
                const float v = f(logits[i]) + rb(dv);
                if (qscore_out) qscore_out[(size_t)b * nv + i] = v;
                const float vs = (tinv > 0.f) ? (v * tinv) : v;
                dsp_lse_add(&lm, &ls, vs);
                float sc = v;
                if (tinv > 0.f && !keyed_target) {
                    const int qslot = (slot == 0) ? 0 : (1 + (slot - 1) * K31_DSP_BEAM + b);
                    const unsigned long long sdb = sd ^ ((unsigned long long)qslot * 0x9e3779b97f4a7c15ull);
                    sc = vs + dsp_gumbel(sdb, pp, id0 + i);
                }
                dsp_top4_insert(uk, rs, am_key(sc, id0 + i), v);
            }
        }
    }
    if (lane < nb) {
        const int b = lane;
#pragma unroll
        for (int j = 0; j < 4; j++) { sw[w][b].key[j] = uk[j]; sw[w][b].raw_sc[j] = rs[j]; }
        sw[w][b].lse_max = lm;
        sw[w][b].lse_sum = ls;
    }
    __syncthreads();
    if (w < nb && lane == 0) {
        const int b = w;
        unsigned long long bk[4] = {0ull, 0ull, 0ull, 0ull};
        float brs[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float bm = -INFINITY, bs = 0.0f;
        for (int ww = 0; ww < DSP_MW; ww++) {
            dsp_lse_merge(&bm, &bs, sw[ww][b].lse_max, sw[ww][b].lse_sum);
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (sw[ww][b].key[j]) dsp_top4_insert(bk, brs, sw[ww][b].key[j], sw[ww][b].raw_sc[j]);
        }
        k31_dsp_shard_top* dst = part + (size_t)blockIdx.x * nb + b;
#pragma unroll
        for (int j = 0; j < 4; j++) { dst->key[j] = bk[j]; dst->raw_sc[j] = brs[j]; }
        dst->lse_max = bm; dst->lse_sum = bs; dst->pad[0] = 0.f; dst->pad[1] = 0.f;
    }
}

extern "C" int k31_dsp_markov_beam_p12(const BF* logits, int nv, int id0, const k31_p12_mat* W2, const BF* W1,
                                       const int32_t* d_prev, int nb, const k31_dsp_samp* d_samp, const int* d_pos, int slot,
                                       float* qscore_out, void* ws, k31_dsp_shard_top* out_shard, cudaStream_t s) {
    if (nv <= 0 || !W2 || !W2->data || W2->k != DSP_MR || nb <= 0 || nb > K31_DSP_BEAM || !ws || !out_shard || (d_samp && !d_pos)) return -1;
    const int per = DSP_MW * DSP_MRW;
    const int ncta = (nv + per - 1) / per;
    k31_dsp_shard_top* part = (k31_dsp_shard_top*)ws;
    k_dsp_markov_beam_cta_p12<<<ncta, DSP_MW * 32, 0, s>>>(logits, nv, id0, *W2, W1, d_prev, nb, d_samp, d_pos, slot, qscore_out, part);
    k_dsp_markov_beam_red<<<nb, 32, 0, s>>>(part, ncta, nb, out_shard);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
