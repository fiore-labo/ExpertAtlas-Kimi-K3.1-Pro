// mla.cu: k31 MLA dense causal attention for one TP8 rank (12 heads), one sequence (A3). Own code.
// See kernels/mla/README.md for the math, layouts and the dispatch rule.
//
// Two tensor-core kernels (mma.sync m16n8k16 bf16 -> fp32, ldmatrix from padded shared-memory tiles, cp.async loads):
//   mla_prefill_kernel  T > 16: a block = 64 query rows (4 warps x 16) of one head, loops over 64-key tiles
//                       (FlashAttention-2 style online softmax in the log2 domain; next K tile loads during P.V,
//                       the V tile during Q.K^T). Blocks ordered heaviest (last query tile) first.
//   mla_split_kernel    T <= 16 (decode, small T): a block = one head, 16 query rows (padded), a range of
//                       64-key tiles; each warp owns 16 keys of every tile, the 4 warp partials are merged in shared
//                       memory, then either written as the final output (one split) or as an fp32 partial
//                       (m, l, o) to the workspace and merged by mla_combine_kernel.
#include "k31.h"
#include "mla_dev.cuh"
#include <math.h>

typedef __nv_bfloat16 bf16;

#define MLA_D      192            // q/k head dim (128 nope + 64 tail)
#define MLA_DN     128
#define MLA_DV     128
#define MLA_NH     K31_HEADS_R    // 12
#define BKV        64             // keys per tile
#define KS_LD      (MLA_D + 8)    // key-tile row stride in shared memory (elements): 400 B, ldmatrix conflict-free
#define VS_LD      (MLA_DV + 8)   // 272 B
#define KS_ELEMS   (BKV * KS_LD)
#define VS_ELEMS   (BKV * VS_LD)
#define SMEM_BYTES ((KS_ELEMS + VS_ELEMS) * 2)   // 43008 B: two blocks per SM
#ifndef MLA_PF_WARPS
#define MLA_PF_WARPS 4            // prefill: warps per block (4: two blocks per SM, 8: one)
#endif
#define PF_THREADS (32 * MLA_PF_WARPS)
#define PF_ROWS    (16 * MLA_PF_WARPS)   // prefill: query rows per block
#define PF_MINB    (MLA_PF_WARPS == 4 ? 2 : 1)
#ifndef MLA_BULK
#define MLA_BULK   0              // 1: tiles by cp.async.bulk row copies + mbarrier (measured slower, see README)
#endif
#define RED_LD     132            // split kernel: fp32 row stride of the per-warp partials in shared memory
#define MAX_SPLITS 64

// Tuning knobs (tests / benchmarks only, not for production use):
//   T <= k31_mla_split_max_t takes the split-KV kernel; the split count aims at k31_mla_split_target blocks.
extern "C" { int k31_mla_split_max_t = 16; int k31_mla_split_target = 192; }

// ------------------------------------------------------------------------------------------------ device helpers
// (smem_u32, cp16 / cp_commit / cp_wait*, ldsm4 / ldsm4t, mma16816, pack_bf16, bf_lo / bf_hi: mla_dev.cuh)

// A fragments of query rows r0 = row0 + g and r0 + 8 for the 12 k-steps, straight from global memory
// (a0: row r0 dims 16ks+2tq..+1, a1: row r0+8 same dims, a2/a3: dims +8; rows >= T are zeros)
static __device__ __forceinline__ void load_qfrag(const bf16* qh, int q_ld, int r0, int T, int tq, uint32_t (*qf)[4]) {
    const int r1 = r0 + 8;
    const bool ok0 = r0 < T, ok1 = r1 < T;
    const uint32_t* p0 = (const uint32_t*)(qh + (size_t)(ok0 ? r0 : 0) * q_ld) + tq;
    const uint32_t* p1 = (const uint32_t*)(qh + (size_t)(ok1 ? r1 : 0) * q_ld) + tq;
#pragma unroll
    for (int ks = 0; ks < 12; ++ks) {
        qf[ks][0] = ok0 ? __ldg(p0 + 8 * ks) : 0u;
        qf[ks][1] = ok1 ? __ldg(p1 + 8 * ks) : 0u;
        qf[ks][2] = ok0 ? __ldg(p0 + 8 * ks + 4) : 0u;
        qf[ks][3] = ok1 ? __ldg(p1 + 8 * ks + 4) : 0u;
    }
}
#if !MLA_BULK
// key positions [p0, p0 + 64) of one head (nope 128 from kn, tail 64 from kt) into a key tile (p >= C: zeros)
static __device__ __forceinline__ void load_k(const bf16* knh, int kn_ld, const bf16* kth, int kt_ld, int p0, int C,
                                              bf16* dst, int tid, int nthr) {
    for (int c = tid; c < BKV * 24; c += nthr) {
        const int r = c / 24, ch = c - r * 24, p = p0 + r, ok = p < C, pp = ok ? p : 0;
        const bf16* src = ch < 16 ? knh + (size_t)pp * kn_ld + ch * 8 : kth + (size_t)pp * kt_ld + (ch - 16) * 8;
        cp16(smem_u32(dst + r * KS_LD + ch * 8), src, ok ? 16 : 0);
    }
}
static __device__ __forceinline__ void load_v(const bf16* vh, int v_ld, int p0, int C, bf16* dst, int tid, int nthr) {
    for (int c = tid; c < BKV * 16; c += nthr) {
        const int r = c >> 4, ch = c & 15, p = p0 + r, ok = p < C;
        cp16(smem_u32(dst + r * VS_LD + ch * 8), vh + (size_t)(ok ? p : 0) * v_ld + ch * 8, ok ? 16 : 0);
    }
}

#else
// bulk (TMA engine) row copies completing on an mbarrier
static __device__ __forceinline__ void mbar_init(uint32_t bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
}
static __device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
static __device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\n"
                 "bra LAB_WAIT;\n"
                 "DONE:\n"
                 "}\n" ::"r"(bar), "r"(parity) : "memory");
}
static __device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
static __device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// key tile [p0, p0 + 64) of one head, one bulk copy per row (two when nope and tail are not adjacent), issued by
// warp 0; rows >= C are not written (their scores are masked)
static __device__ __forceinline__ void bulk_k(const bf16* knh, int kn_ld, const bf16* kth, int kt_ld, int contig, int p0,
                                              int C, bf16* Ks, uint32_t bar, int tid) {
    if (tid >= 32) return;
    const int nv = min(BKV, C - p0);
    if (tid == 0) mbar_expect(bar, (uint32_t)(nv * MLA_D * 2));
    __syncwarp();
    fence_proxy_async();
    for (int r = tid; r < nv; r += 32) {
        const size_t p = (size_t)(p0 + r);
        const uint32_t dst = smem_u32(Ks + r * KS_LD);
        if (contig) {
            bulk_g2s(dst, knh + p * kn_ld, MLA_D * 2, bar);
        } else {
            bulk_g2s(dst, knh + p * kn_ld, MLA_DN * 2, bar);
            bulk_g2s(dst + MLA_DN * 2, kth + p * kt_ld, (MLA_D - MLA_DN) * 2, bar);
        }
    }
}
// value tile [p0, p0 + 64): rows >= C are zeroed by all threads (their weight is 0, and 0 * garbage may be NaN)
static __device__ __forceinline__ void bulk_v(const bf16* vh, int v_ld, int p0, int C, bf16* Vs, uint32_t bar, int tid,
                                              int nthr) {
    const int nv = min(BKV, C - p0);
    for (int c = nv * 16 + tid; c < BKV * 16; c += nthr) *(uint4*)(Vs + (c >> 4) * VS_LD + (c & 15) * 8) = make_uint4(0, 0, 0, 0);
    if (tid >= 32) return;
    if (tid == 0) mbar_expect(bar, (uint32_t)(nv * MLA_DV * 2));
    __syncwarp();
    fence_proxy_async();
    for (int r = tid; r < nv; r += 32) bulk_g2s(smem_u32(Vs + r * VS_LD), vh + (size_t)(p0 + r) * v_ld, MLA_DV * 2, bar);
}

#endif

// Tile pipeline steps shared by both kernels (names of the kernels' locals). WAIT_K assumes the V tile issued after
// the K tile may still be in flight; WAIT_V waits for everything issued.
#if MLA_BULK
#define TILE_STATE                                                                                                    \
    __shared__ __align__(8) unsigned long long bars_[2];                                                              \
    const uint32_t bar_k = smem_u32(&bars_[0]), bar_v = smem_u32(&bars_[1]);                                          \
    uint32_t ph_k = 0, ph_v = 0;                                                                                      \
    if (tid == 0) {                                                                                                   \
        mbar_init(bar_k);                                                                                             \
        mbar_init(bar_v);                                                                                             \
        mbar_fence_init();                                                                                            \
    }                                                                                                                 \
    __syncthreads();
#define ISSUE_K(p0, nthr) bulk_k(knh, a.kn_ld, kth, a.kt_ld, contig, (p0), C, Ks, bar_k, tid)
#define ISSUE_V(p0, nthr) bulk_v(vh, a.v_ld, (p0), C, Vs, bar_v, tid, (nthr))
#define WAIT_K() do { mbar_wait(bar_k, ph_k); ph_k ^= 1u; } while (0)
#define WAIT_V() do { mbar_wait(bar_v, ph_v); ph_v ^= 1u; } while (0)
#define WAIT_END() do { } while (0)
#else
#define TILE_STATE (void)contig;
#define ISSUE_K(p0, nthr) do { load_k(knh, a.kn_ld, kth, a.kt_ld, (p0), C, Ks, tid, (nthr)); cp_commit(); } while (0)
#define ISSUE_V(p0, nthr) do { load_v(vh, a.v_ld, (p0), C, Vs, tid, (nthr)); cp_commit(); } while (0)
#define WAIT_K() cp_wait1()
#define WAIT_V() cp_wait0()
#define WAIT_END() cp_wait0()
#endif

// ------------------------------------------------------------------------------------------------ prefill kernel
// grid (ceil(T / PF_ROWS) * 12), PF_THREADS threads. Linear block b: head = b % 12 (adjacent blocks read the same key
// rows), query tile = last - b / 12 (heaviest causal tiles first).
__global__ void __launch_bounds__(PF_THREADS, PF_MINB) mla_prefill_kernel(k31_mla_args a, int T, int C, int nqt,
                                                                          float sl2, int contig) {
    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    bf16* Ks = (bf16*)smem;
    bf16* Vs = Ks + KS_ELEMS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x % MLA_NH, qt = nqt - 1 - blockIdx.x / MLA_NH;
    const int t0 = qt * PF_ROWS, P = C - T;
    const int pmax = P + min(T - 1, t0 + PF_ROWS - 1);
    const int ntiles = pmax / BKV + 1;
    const bf16* qh = a.q + (size_t)h * a.q_hs;
    const bf16* knh = a.kn + (size_t)h * a.kn_hs;
    const bf16* kth = a.kt + (size_t)h * a.kt_hs;
    const bf16* vh = a.v + (size_t)h * a.v_hs;

    TILE_STATE
    ISSUE_K(0, PF_THREADS);                                          // first key tile in flight ...
    uint32_t qf[12][4];                                              // ... while the queries go to registers
    load_qfrag(qh, a.q_ld, t0 + warp * 16 + g, T, tq, qf);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int wq = P + t0 + warp * 16;          // position of the warp's first query row
    const int qp0 = wq + g, qp1 = qp0 + 8;      // this thread's two query rows
    // ldmatrix addresses (thread-dependent parts)
    const int krow = (lane & 7) + (lane >> 4) * 8, kcol = ((lane >> 3) & 1) * 8;
    const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;

    for (int j = 0; j < ntiles; ++j) {
        const int kp0 = j * BKV;
        ISSUE_V(kp0, PF_THREADS);
        WAIT_K();                                // K(j) landed (V(j) may still be in flight)
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                ldsm4(b, smem_u32(Ks + (np * 16 + krow) * KS_LD + ks * 16 + kcol));
                mma16816(s[2 * np], qf[ks], b[0], b[1]);
                mma16816(s[2 * np + 1], qf[ks], b[2], b[3]);
            }
        }
        // scale to the log2 domain, causal / length mask
        const bool need_mask = (kp0 + BKV - 1 > wq) || (kp0 + BKV > C);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = s[nt][e] * sl2;
                if (need_mask) {
                    const int kp = kp0 + nt * 8 + tq * 2 + (e & 1), qp = e < 2 ? qp0 : qp1;
                    if (kp > qp || kp >= C) x = -INFINITY;
                }
                s[nt][e] = x;
            }
        }
        // online softmax
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0, mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        uint32_t pa[4][4];
        float rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            // the fp32 weights form the normalizer; P.V uses them rounded to bf16
            const float e0 = exp2f(s[2 * kk][0] - mu0), e1 = exp2f(s[2 * kk][1] - mu0), e2 = exp2f(s[2 * kk][2] - mu1), e3 = exp2f(s[2 * kk][3] - mu1);
            const float e4 = exp2f(s[2 * kk + 1][0] - mu0), e5 = exp2f(s[2 * kk + 1][1] - mu0), e6 = exp2f(s[2 * kk + 1][2] - mu1), e7 = exp2f(s[2 * kk + 1][3] - mu1);
            pa[kk][0] = pack_bf16(e0, e1);
            pa[kk][1] = pack_bf16(e2, e3);
            pa[kk][2] = pack_bf16(e4, e5);
            pa[kk][3] = pack_bf16(e6, e7);
            rs0 += (e0 + e1) + (e4 + e5);
            rs1 += (e2 + e3) + (e6 + e7);
        }
        l0 = l0 * al0 + rs0;
        l1 = l1 * al1 + rs1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= al0;
            o[i][1] *= al0;
            o[i][2] *= al1;
            o[i][3] *= al1;
        }
        WAIT_V();                                // V(j) landed
        __syncthreads();                         // every warp is done with K(j)
        if (j + 1 < ntiles) ISSUE_K(kp0 + BKV, PF_THREADS);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                ldsm4t(b, smem_u32(Vs + (kk * 16 + vrow) * VS_LD + dp * 16 + vcol));
                mma16816(o[2 * dp], pa[kk], b[0], b[1]);
                mma16816(o[2 * dp + 1], pa[kk], b[2], b[3]);
            }
        }
        __syncthreads();                         // every warp is done with V(j)
    }
    WAIT_END();
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int r0 = t0 + warp * 16 + g, r1 = r0 + 8;
    bf16* o0 = a.out + (size_t)r0 * a.out_ld + h * MLA_DV + tq * 2;
    bf16* o1 = a.out + (size_t)r1 * a.out_ld + h * MLA_DV + tq * 2;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (r0 < T) *(uint32_t*)(o0 + i * 8) = pack_bf16(o[i][0] * i0, o[i][1] * i0);
        if (r1 < T) *(uint32_t*)(o1 + i * 8) = pack_bf16(o[i][2] * i1, o[i][3] * i1);
    }
}

// ------------------------------------------------------------------------------------------------ split-KV kernel
// grid (12, nsplit, ceil(T / 16)), 128 threads. Block (h, s, grp): query rows [16 grp, 16 grp + 16) of head h over
// key tiles [s tps, (s + 1) tps) (clipped to the group's causal range); heads vary fastest, so the blocks running
// together read whole key rows. Warp w owns keys 16 w .. 16 w + 15 of every tile; the next tile's K loads during
// this tile's P.V, its V during the next Q.K^T. Workspace (nsplit > 1):
//   wo [nsplit][T][12][128] fp32 (unnormalized), wm / wl [nsplit][T][12] fp32 (log2-domain max, sum of weights).
__global__ void __launch_bounds__(128, 2) mla_split_kernel(k31_mla_args a, int T, int C, int tps, int nsplit, float sl2,
                                                           float* wo, float* wm, float* wl, int contig) {
    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    bf16* Ks = (bf16*)smem;
    bf16* Vs = Ks + KS_ELEMS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, split = blockIdx.y, t0 = blockIdx.z * 16, P = C - T;
    const int pmax = P + min(T - 1, t0 + 15);
    const int ntiles = pmax / BKV + 1;
    const int j0 = split * tps, j1 = min(ntiles, j0 + tps);
    if (j0 >= j1) return;                         // beyond this group's causal range (the combine skips it)
    const bf16* qh = a.q + (size_t)h * a.q_hs;
    const bf16* knh = a.kn + (size_t)h * a.kn_hs;
    const bf16* kth = a.kt + (size_t)h * a.kt_hs;
    const bf16* vh = a.v + (size_t)h * a.v_hs;

    TILE_STATE
    ISSUE_K(j0 * BKV, 128);
    ISSUE_V(j0 * BKV, 128);
    uint32_t qf[12][4];                           // every warp holds the same 16 query rows
    load_qfrag(qh, a.q_ld, t0 + g, T, tq, qf);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int qp0 = P + t0 + g, qp1 = qp0 + 8;
    const int krow = warp * 16 + (lane & 7) + (lane >> 4) * 8, kcol = ((lane >> 3) & 1) * 8;
    const int vrow = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;

    for (int j = j0; j < j1; ++j) {
        const int kp0 = j * BKV;
        WAIT_K();                                 // K(j) landed (V(j) may still be in flight)
        __syncthreads();
        float s[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 12; ++ks) {
            uint32_t b[4];
            ldsm4(b, smem_u32(Ks + krow * KS_LD + ks * 16 + kcol));
            mma16816(s[0], qf[ks], b[0], b[1]);
            mma16816(s[1], qf[ks], b[2], b[3]);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int kp = kp0 + warp * 16 + nt * 8 + tq * 2 + (e & 1), qp = e < 2 ? qp0 : qp1;
                s[nt][e] = (kp > qp || kp >= C) ? -INFINITY : s[nt][e] * sl2;
            }
        }
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0, mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        uint32_t pa[4];
        // the fp32 weights form the normalizer; P.V uses them rounded to bf16
        const float e0 = exp2f(s[0][0] - mu0), e1 = exp2f(s[0][1] - mu0), e2 = exp2f(s[0][2] - mu1), e3 = exp2f(s[0][3] - mu1);
        const float e4 = exp2f(s[1][0] - mu0), e5 = exp2f(s[1][1] - mu0), e6 = exp2f(s[1][2] - mu1), e7 = exp2f(s[1][3] - mu1);
        pa[0] = pack_bf16(e0, e1);
        pa[1] = pack_bf16(e2, e3);
        pa[2] = pack_bf16(e4, e5);
        pa[3] = pack_bf16(e6, e7);
        l0 = l0 * al0 + ((e0 + e1) + (e4 + e5));
        l1 = l1 * al1 + ((e2 + e3) + (e6 + e7));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= al0;
            o[i][1] *= al0;
            o[i][2] *= al1;
            o[i][3] *= al1;
        }
        WAIT_V();                                 // V(j) landed
        __syncthreads();                          // every warp is done with K(j)
        if (j + 1 < j1) ISSUE_K(kp0 + BKV, 128);
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            uint32_t b[4];
            ldsm4t(b, smem_u32(Vs + vrow * VS_LD + dp * 16 + vcol));
            mma16816(o[2 * dp], pa, b[0], b[1]);
            mma16816(o[2 * dp + 1], pa, b[2], b[3]);
        }
        __syncthreads();                          // every warp is done with V(j)
        if (j + 1 < j1) ISSUE_V(kp0 + BKV, 128);
    }
    WAIT_END();
    // merge the 4 warps' partials (shared memory reused as fp32)
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    float* ro = (float*)smem;                    // [4][16][RED_LD]
    float* rm = ro + 4 * 16 * RED_LD;            // [4][16]
    float* rl = rm + 4 * 16;                     // [4][16]
    {
        float* w0 = ro + (warp * 16 + g) * RED_LD + tq * 2;
        float* w1 = w0 + 8 * RED_LD;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            *(float2*)(w0 + i * 8) = make_float2(o[i][0], o[i][1]);
            *(float2*)(w1 + i * 8) = make_float2(o[i][2], o[i][3]);
        }
        if (tq == 0) {
            rm[warp * 16 + g] = m0;
            rm[warp * 16 + g + 8] = m1;
            rl[warp * 16 + g] = l0;
            rl[warp * 16 + g + 8] = l1;
        }
    }
    __syncthreads();
    const int d = tid;
    const int nr = min(16, T - t0);
    for (int r = 0; r < nr; ++r) {
        const int t = t0 + r;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, rm[w * 16 + r]);
        float L = 0.0f, O = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = rm[w * 16 + r];
            const float sc = mw == -INFINITY ? 0.0f : exp2f(mw - M);
            L += sc * rl[w * 16 + r];
            O += sc * ro[(w * 16 + r) * RED_LD + d];
        }
        if (nsplit == 1) {
            a.out[(size_t)t * a.out_ld + h * MLA_DV + d] = __float2bfloat16_rn(O / L);
        } else {
            const size_t row = ((size_t)split * T + t) * MLA_NH + h;
            wo[row * MLA_DV + d] = O;
            if (d == 0) {
                wm[row] = M;
                wl[row] = L;
            }
        }
    }
}

// grid (T, 12), 128 threads (one output dim each): merge the splits that hold keys of row t
// (s < ceil(tiles(t) / tps)); the per-split max / sum go through shared memory so every load is independent.
__global__ void __launch_bounds__(128) mla_combine_kernel(int T, int C, int tps, const float* wo, const float* wm,
                                                          const float* wl, bf16* out, int out_ld) {
    __shared__ float sm[MAX_SPLITS], sl[MAX_SPLITS], sw[MAX_SPLITS];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int ns = ((C - T + t) / BKV + 1 + tps - 1) / tps;
    if (d < ns) {
        const size_t row = ((size_t)d * T + t) * MLA_NH + h;
        sm[d] = wm[row];
        sl[d] = wl[row];
    }
    __syncthreads();
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, sm[s]);
    if (d < ns) sw[d] = sm[d] == -INFINITY ? 0.0f : exp2f(sm[d] - M);
    __syncthreads();
    float L = 0.0f, O = 0.0f;
#pragma unroll 8
    for (int s = 0; s < ns; ++s) {
        L += sw[s] * sl[s];
        O += sw[s] * wo[(((size_t)s * T + t) * MLA_NH + h) * MLA_DV + d];
    }
    out[(size_t)t * out_ld + h * MLA_DV + d] = __float2bfloat16_rn(O / L);
}

// ------------------------------------------------------------------------------------------------ host side
typedef struct { int ng, nsplit, tps; size_t off_m, off_l, bytes; } mla_plan;

static size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

static int split_cap(int ng, int nt) {
    int ns = k31_mla_split_target / (MLA_NH * ng);
    if (ns < 1) ns = 1;
    if (ns > MAX_SPLITS) ns = MAX_SPLITS;
    if (ns > nt) ns = nt;
    return ns;
}

static void make_plan(int T, int C, mla_plan* p) {
    const int ng = (T + 15) / 16, nt = (C - 1) / BKV + 1;
    int ns = split_cap(ng, nt);
    const int tps = (nt + ns - 1) / ns;
    ns = (nt + tps - 1) / tps;
    p->ng = ng;
    p->nsplit = ns;
    p->tps = tps;
    const size_t rows = (size_t)ns * T * MLA_NH;
    p->off_m = align256(rows * MLA_DV * sizeof(float));
    p->off_l = p->off_m + align256(rows * sizeof(float));
    p->bytes = ns > 1 ? p->off_l + align256(rows * sizeof(float)) : 0;
}

// Bytes that suffice for EVERY call with T' <= T and C' <= C (the engine sizes it once with its maxima): the split
// count of a call is at most split_cap(ceil(T' / 16), tiles(C)).
extern "C" size_t k31_mla_workspace_bytes(int T, int C) {
    if (T < 1 || C < 1) return 0;
    const int tmax = T < k31_mla_split_max_t ? T : k31_mla_split_max_t;
    const int nt = (C - 1) / BKV + 1;
    size_t best = 0;
    for (int t = 1; t <= tmax; ++t) {
        const int ns = split_cap((t + 15) / 16, nt);
        if (ns < 2) continue;
        const size_t rows = (size_t)ns * t * MLA_NH;
        const size_t b = align256(rows * MLA_DV * sizeof(float)) + 2 * align256(rows * sizeof(float));
        if (b > best) best = b;
    }
    return best;
}

static int al16(const void* p) { return ((uintptr_t)p & 15) == 0; }

extern "C" int k31_mla_attention_ex(const k31_mla_args* a, int T, int C, void* workspace, cudaStream_t stream) {
    if (!a || T < 1 || C < T) return K31_ERR_ARG;
    if (!al16(a->q) || !al16(a->kn) || !al16(a->kt) || !al16(a->v) || !al16(a->out)) return K31_ERR_ARG;
    if ((a->q_ld | a->q_hs | a->kn_ld | a->kn_hs | a->kt_ld | a->kt_hs | a->v_ld | a->v_hs) & 7) return K31_ERR_ARG;
    if (a->out_ld & 1) return K31_ERR_ARG;
    const float sl2 = (float)(1.0 / sqrt((double)MLA_D) * 1.4426950408889634);
    const int contig = a->kt == a->kn + MLA_DN && a->kt_ld == a->kn_ld && a->kt_hs == a->kn_hs;
    if (T > k31_mla_split_max_t) {
        const int nqt = (T + PF_ROWS - 1) / PF_ROWS;
        mla_prefill_kernel<<<nqt * MLA_NH, PF_THREADS, 0, stream>>>(*a, T, C, nqt, sl2, contig);
        K31_CUDA(cudaGetLastError());
        return K31_OK;
    }
    mla_plan p;
    make_plan(T, C, &p);
    float* wo = 0;
    float* wm = 0;
    float* wl = 0;
    if (p.nsplit > 1) {
        if (!workspace || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
        wo = (float*)workspace;
        wm = (float*)((char*)workspace + p.off_m);
        wl = (float*)((char*)workspace + p.off_l);
    }
    mla_split_kernel<<<dim3(MLA_NH, p.nsplit, p.ng), 128, 0, stream>>>(*a, T, C, p.tps, p.nsplit, sl2, wo, wm, wl, contig);
    K31_CUDA(cudaGetLastError());
    if (p.nsplit > 1) {
        mla_combine_kernel<<<dim3(T, MLA_NH), 128, 0, stream>>>(T, C, p.tps, wo, wm, wl, a->out, a->out_ld);
        K31_CUDA(cudaGetLastError());
    }
    return K31_OK;
}

extern "C" int k31_mla_attention(int T, int C, const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                                 __nv_bfloat16* out, void* workspace, cudaStream_t stream) {
    k31_mla_args a;
    a.q = q;
    a.q_ld = MLA_NH * MLA_D;
    a.q_hs = MLA_D;
    a.kn = k;
    a.kn_ld = MLA_NH * MLA_D;
    a.kn_hs = MLA_D;
    a.kt = k + MLA_DN;
    a.kt_ld = MLA_NH * MLA_D;
    a.kt_hs = MLA_D;
    a.v = v;
    a.v_ld = MLA_NH * MLA_DV;
    a.v_hs = MLA_DV;
    a.out = out;
    a.out_ld = MLA_NH * MLA_DV;
    return k31_mla_attention_ex(&a, T, C, workspace, stream);
}
