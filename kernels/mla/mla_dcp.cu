// mla_dcp.cu: k31 MLA under decode context parallelism (module A3): the merge of the members' partial attention outputs
// by their log-sum-exps. Own code. API and semantics: kernels/mla/mla_dcp.h; notes and numbers: README.md ("DCP").
#include "k31.h"
#include "mla_dcp.h"
#include <math.h>

typedef __nv_bfloat16 bf16;
#define NH   K31_HEADS_R       // 12
#define VW   (NH * 128)        // 1536 output columns of a row
#define MAXD 16

static __device__ __forceinline__ uint32_t pk_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(uint32_t*)&v;
}
static __device__ __forceinline__ float lo_bf(uint32_t u) { return __uint_as_float(u << 16); }
static __device__ __forceinline__ float hi_bf(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// grid (T), 192 threads: thread i owns the 8 output columns [8 i, 8 i + 8) of row t (head h = i / 16). Every thread of a
// head derives the members' weights from the D lse values itself: M = max of the finite ones, w_m = exp(lse_m - M) / S,
// S = sum_m exp(lse_m - M) (member order); out = bf16(sum_m w_m part_m) (fp32, member order). Members with lse = -inf
// weigh 0 and their part is not loaded; no finite member -> 0. f32: parts are fp32 (comparison mode), else bf16.
__global__ void __launch_bounds__(192) mla_dcp_merge_kernel(const void* __restrict__ parts, int f32,
                                                            const float* __restrict__ lses, int D, int T,
                                                            bf16* __restrict__ out, int out_ld) {
    const int t = blockIdx.x, i = threadIdx.x, h = i >> 4;
    float l[MAXD];
    float mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < MAXD; ++m) {
        l[m] = m < D ? lses[((size_t)m * T + t) * NH + h] : -INFINITY;
        mx = fmaxf(mx, l[m]);
    }
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    if (mx > -INFINITY) {
        float S = 0.0f;
#pragma unroll
        for (int m = 0; m < MAXD; ++m) S += l[m] > -INFINITY ? expf(l[m] - mx) : 0.0f;
        const float inv = 1.0f / S;                    // S >= 1 (the max member contributes exp(0) = 1)
#pragma unroll
        for (int m = 0; m < MAXD; ++m) {
            if (!(l[m] > -INFINITY)) continue;         // empty member (or m >= D): not read
            const float w = expf(l[m] - mx) * inv;     // one finite member: w = 1 exactly -> its part unchanged
            const size_t off = ((size_t)m * T + t) * VW + 8 * i;
            float v[8];
            if (f32) {
                const float4 a = *(const float4*)((const float*)parts + off), b = *(const float4*)((const float*)parts + off + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            } else {
                const uint4 u = *(const uint4*)((const bf16*)parts + off);
                v[0] = lo_bf(u.x); v[1] = hi_bf(u.x); v[2] = lo_bf(u.y); v[3] = hi_bf(u.y);
                v[4] = lo_bf(u.z); v[5] = hi_bf(u.z); v[6] = lo_bf(u.w); v[7] = hi_bf(u.w);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] = fmaf(w, v[k], acc[k]);
        }
    }
    *(uint4*)(out + (size_t)t * out_ld + 8 * i) =
        make_uint4(pk_bf16(acc[0], acc[1]), pk_bf16(acc[2], acc[3]), pk_bf16(acc[4], acc[5]), pk_bf16(acc[6], acc[7]));
}

static int merge(const void* parts, int f32, const float* lses, int D, int T, bf16* out, int out_ld, cudaStream_t stream) {
    if (T == 0) return K31_OK;
    if (!parts || !lses || !out || D < 1 || D > MAXD || T < 0 || out_ld < VW || (out_ld & 7)) return K31_ERR_ARG;
    if (((uintptr_t)parts & 15) || ((uintptr_t)out & 15) || ((uintptr_t)lses & 3)) return K31_ERR_ARG;
    mla_dcp_merge_kernel<<<T, 192, 0, stream>>>(parts, f32, lses, D, T, out, out_ld);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_mla_dcp_merge(const __nv_bfloat16* parts, const float* lses, int D, int T, __nv_bfloat16* out, int out_ld,
                                 cudaStream_t stream) {
    return merge(parts, 0, lses, D, T, out, out_ld, stream);
}
extern "C" int k31_mla_dcp_merge_f32(const float* parts, const float* lses, int D, int T, __nv_bfloat16* out, int out_ld,
                                     cudaStream_t stream) {
    return merge(parts, 1, lses, D, T, out, out_ld, stream);
}
