// moe.cu: device-side routed experts of one MoE layer (decode, verify and prefill), k31 module A1. Own code.
//
//   y[M, d] (fp32, overwritten) = sum over slots k (slot order) of rw[m, k] * w2_e(situ(w1_e x_m, w3_e x_m)),
//   e = ridx[m, k], x_m = lat[m] (bf16), roundings exactly as the host path: bf16(w1 x), bf16(w3 x) -> k31_situ formula
//   -> bf16 -> w2 (fp32 out) -> slot combine (fma chain from 0 in slot order). This rank's TP slice of every expert
//   (w1/w3 [d, i], w2 [i, d]).
//
// Everything runs on the GPU (no host reads, graph-capturable for a fixed M), deterministic. One sequence for every M:
//   route:   one CTA: units = an expert and up to 8 (decode / verify) or 64 (prefill) of its routed pairs ("members");
//            it also starts the page-table walks of the routed experts' weights (moe_touch).
//   gate/up: CTA = (unit, w1 | w3, k split): the members' latent rows gathered in the input rotation; one CTA a matrix
//            finishes g13[pair][w1 | w3] = bf16(result); with k splits (M <= 2: more CTAs than (unit, matrix) pairs, so
//            that every SM is busy) a CTA stores its fp32 partial sums and
//   reduce:  adds the splits in order, rotates, scales, rounds -> g13.
//   down:    CTA = (unit, n group): w2 of the unit's expert; input rows = bf16(situ(g1, g3)) computed while loading (the
//            k31_situ formula, so bit-identical to an ae buffer); a warp owns an n block and stores its fp32 sums as they
//            are (rotated basis) into the pair plane pe[pair][cols] (or a column chunk of it when the workspace is small).
//   combine: per (row, n block): the 16 slots' plane rows rotated and scaled (= the w2 outputs), y = fma chain in slot order.
// Prefill (M > 16, up to 16384 rows a call): units of up to 64 rows (moe_big_body; an expert with more rows is cut into
// its units evenly), gate/up and down in one launch; the plane may hold fp16 instead of fp32 (k31_moe_layer.plane16:
// half the plane traffic, every sum rounded once). K31_MOE_RB=96 | 112 selects larger units (kernels with 12 / 14 row
// groups of accumulators: measured slower except for evenly spread routing at ~4000 rows, see the README).
// Prefill gate/up rotates its inputs on the tensor unit (stage 2e): three rotation warps of a gate/up CTA compute
// x' = H128(x * suh) / sqrt(128) for two row groups at a time as H8 (x) H16: 8 mma (A = 16 rows of latents as fp16, B =
// +-suh: both exact in fp16, fp32 sums) and an 8-point transform in registers, a slab ahead of the 24 strip warps. The
// latents come from lat (bf16 -> fp16 in the rotation warps) or, for calls of MOE_X16_M rows and more, from a copy the
// route launch writes once as fp16 in mma-fragment order (x16): the same bits. K31_MOE_ROT=0: the strip warps rotate
// in fp32 registers as before (other fp32 summation order: the results differ at rounding level).
// The building block is one grouped EXL3 GEMV/GEMM kernel body (exl3_dev.cuh decode, TMA ring with a producer warp,
// transposed-walk mma, as in exl3.cu). No thread-block clusters: a clustered launch runs at most two CTAs an SM on this
// GPU whatever the kernel's occupancy (tests/exl3/cluster_probe.cu), plain launches three or four.
// The kernels overlap through PDL: a kernel lets its successor's CTAs start as soon as it has started itself; they take
// the SM slots it frees, read what older kernels wrote (unit lists), start their trellis streams and wait for the
// predecessor only before they read its output.
// Per-pair arithmetic does not depend on a pair's position inside its unit (mma keeps rows apart, sums run in fixed
// k / warp / split order), so the order of members inside a unit (atomics in moe_k_route) cannot change any bit; down and
// combine give the same bits for every M (one warp an n block), gate/up's fp32 sum order depends on the plan of M.
// Empty slots: ridx[m, k] < 0 means "no expert in this slot". Such a
// pair is no member of any unit (the route kernel and k31_moe_prefetch skip it) and the reduce kernel skips it: these
// paths accept empty slots always, and their code for valid slots is unchanged. The combine has two versions:
// k31_moe_layer.skip = 1 (set by k31_moe_layer_init when the table has absent experts) reads neither an empty slot's
// table entry, scale, weight nor plane row and enters it as fma(-0, +0, acc) = acc (exact for every acc, -0 included):
// the chain skips the slot, so y has the bits of the same call with rw = 0 on a valid expert (finite output), and a row
// without a valid slot gives +0. skip = 0 is the combine of before (every slot must be valid): the check costs ~2 us at
// M = 1 and ~6 % of an int8-plane prefill, whatever form it takes (the compiler then hoists all 16 slots' loads:
// 64 -> 128 registers). The grids keep their sizes (fixed by M: graph-capturable); a call without any valid slot has no
// unit at all, and one down CTA then still waits for its predecessor (PDL: the combine's wait must stay transitive).
// Nothing reads tab[e] of an expert that no valid slot routes: on a PEX node or for a TP rank's PEX-owned experts those
// entries are zero (absent experts).
// MXFP4 experts: a layer with fmt = K31_MOE_FMT_MX4 runs the kernels of moe_mx4.cuh (included below, before
// the entry points); the kernels in this file are EXL3 only and are not changed by it.
#include "k31.h"
#include "exl3_dev.cuh"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>

#define MOE_TOPK    16
#define MOE_RU      16                     // most pairs a unit (prefill; 8 for M <= 16)
#define MOE_THREADS ((EXL3_MAXCW + 1) * 32)
#define MOE_RT      1024                   // route kernel threads
#define MOE_YS      128                    // fp32 row stride of the partial rows
#define MOE_J       4                      // rotation jobs a warp loads at once
#define MOE_SMAX    3                      // most k splits of a gate/up GEMV (M <= 2; their partials live in the workspace)
#define MOE_RBMAX   112                    // most pairs a prefill unit (the large-unit strip kernels): 14 row groups of 8
#define MOE_RG      (MOE_RBMAX / 8)        // rows (one mma a group and tile); the unit size of a call is a.rb
#define MOE_RB_DEF  64                     // its default: 8 row groups, the standard strip kernels (K31_MOE_RB overrides)
#define MOE_BGU     24                     // prefill gate/up: consumer warps = 16-column strips of the output (all of n = 384)
#define MOE_BDN     16                     // prefill down: strips a pass over the output columns (column chunks of the plane)
#define MOE_BDN2    24                     // prefill down with the whole plane: 24 strip warps, passes of 24 strips
                                           // (224 = 9 x 24 + 8: the last pass is partial); K31_MOE_BDN=16 = the 16-warp plan
#define MOE_NR      3                      // prefill gate/up: rotation warps (24 + producer + 3 = 28 warps: still 72 registers)
#define MOE_X16_M   3072                   // prefill: calls of this many rows and more make the fp16 copy of the latents (x16)
#define MOE_MMAX    16384                  // most rows a call (pair indices are 32-bit; the fp32 pair plane is 3.8 GB there)

typedef struct {                           // plan of one grouped launch
    int k, n;                              // GEMV shape
    int S, KC, NBC, WPN, KG, NSL, full, ng;
    int nb_first;                          // first output n block of this launch (column chunk)
    int ldpe;                              // row stride (floats) of the pair-plane chunk
    int xs;                                // 1: input rotation streamed slab by slab (2 x 128-k buffers), else whole k range
    int nst;                               // prefill down: strips of this launch's column range (0: NBC x ng); a pass
                                           // that would go beyond it is partial (its warps beyond nst idle)
} moe_kp;

typedef struct moe_args {
    const k31_moe_expert* tab;             // device table [E]
    const __nv_bfloat16* lat;              // [M, d]
    __nv_bfloat16* g13;                    // [P, 2, i] bf16(w1 x), bf16(w3 x) (P = 16 M pairs, pair = m * 16 + k)
    float* gp;                             // [P, 2, S, i] rotated-basis partial sums of the k splits (gate/up, S > 1)
    float* pe;                             // [P, ldpe] down outputs (column chunk): rotated-basis sums, fp32 (fp16 if ph)
    const int4* units;                     // (expert, first member, members, 0)
    const int* nunits;
    const int32_t* members;                // pair indices grouped by expert
    int M;
    int umax;                              // CTAs are launched for this many units
    uint32_t ma, mx;                       // EXL3_MCG_AND / _XOR as run-time values (one LOP3 a codebook mask)
    int early;                             // 1: the next kernel's CTAs may start as soon as this grid has started (see moe_grp_body)
    int dbg;                               // K31_MOE_DBG probes: 1 = no decode / mma (memory only), 2 = no TMA (compute only), 4 = no plane stores (prefill),
                                           // prefill strip kernels: 8 = no input rotation (gate/up and down), 16 = no gate/up epilogue,
                                           // 32 = rotation warps: every member reads latent row 0 (no gather traffic)
#ifdef MOE_PROF
    unsigned long long* prof;              // [CTA][16] phase time stamps (tests/exl3: test_moe_prof)
#endif
    moe_kp kp;                             // the launch's plan (merged prefill launch: of its gate/up CTAs)
    moe_kp kp2;                            // merged prefill launch: the plan of its down CTAs
    int lag;                               // merged prefill launch: a unit's down CTA comes this many units after its gate/up CTAs
    int ph;                                // prefill: 1 = the pair plane holds fp16 (pe = __half [P, ldpe]), 0 = fp32, 2 = int8
                                           // (pe = int8 [P, d]) with one fp16 scale a pair and 16-column strip (psc [P, d / 16])
    __half* psc;                           // ph = 2: the scales (absmax / 127 of the strip's 16 values, as fp16)
    int rb;                                // prefill: most rows a unit (multiple of 8, <= MOE_RBMAX)
    int rot;                               // prefill gate/up: 1 = input rotation on the tensor unit by MOE_NR rotation warps (x16)
    int xb3;                               // rot = 1: three slab buffers handed over by mbarriers instead of two and a CTA
                                           // barrier a slab (strip warps drift up to two slabs apart; K31_MOE_XB3=0: the barrier)
    const uint2* x16;                      // [M, d / 4] the latents as fp16 in mma-fragment order (moe_k_route, rot = 1)
    int fsel;                              // 0 = every unit; 1 = only the units of EXL3 experts,
                                           // 2 = only those of MXFP4 experts (the others are skipped as if absent)
    int mxs_gu, mxs_dn;                    // MXFP4 decode split: CTAs a gate/up matrix, a down unit (0 / 1 = one)
} moe_args;

#define K31_ARQ_EXT_FLAG      0x20000000
#define K31_ARQ_EXT_SLOT_MASK 0x1FFFFFFF

struct moe_args_arq : moe_args {
    const uint8_t* exp_fmt;                // device [E]: 0=EXL3, 1=GTCQ32, 2=absent, 4..8=CF8 K2
    int cf8_fi;                            // 0=zero-padded, 1=uint16 init_state right after tr[j]
    int ef_part;                           // 1: route partitioned units into [0..nu0) Hot (fsel=1) and [nu0..nu0+nu1) Cold (fsel=2)
    // (ARQ v3.2 + Way 2 D2) residual D1/D2 pool & per-projection rtab/rtab2 (j=0 w1, 1 w3, 2 w2); arq_rc == 0 when disabled
    int arq_rc, arq_gn, arq_s2;
    const int32_t* rtab[3];
    const int32_t* rtab2[3];
    int nbr[3];
    const uint32_t* d1_pool[3];
    const __half* d1s_pool[3];
    const uint32_t* d1_ext[3];
    const __half* d1s_ext[3];
    int slot_words[3];
    int scale_stride[3];
};

// K31_MOE_FMT_MIX: an MXFP4 table entry has suh = tr (k31_moe_layer_init_mx4 / _mix); an absent (zero) entry
// counts as MXFP4 here, but no unit, reduce job or combine slot ever reads one
static __device__ __forceinline__ int moe_ent_mx(const k31_moe_expert* X) { return (const void*)X->suh[0] == (const void*)X->tr[0]; }
static __device__ __forceinline__ int moe_fsel_skip(const moe_args_arq& A, int e) {
    if (!A.fsel || !A.exp_fmt) return 0;
    const int f = (int)A.exp_fmt[e];
    if (A.fsel == K31_FSEL_CF8_ANY) return (f < 4 || f > 8);
    return f != (A.fsel - 1);
}

// Phase time stamps of a CTA (%globaltimer, ns), compiled only into tests/exl3's test_moe_prof (-DMOE_PROF)
#ifdef MOE_PROF
#define MOE_STAMP(A_, j_, cond_)                                                                                       \
    if ((A_).prof && (cond_)) {                                                                                        \
        unsigned long long t_;                                                                                         \
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                                         \
        (A_).prof[(size_t)blockIdx.x * 16 + (j_)] = t_;                                                                \
    }
#else
#define MOE_STAMP(A_, j_, cond_)
#endif

// SiTU exactly as kernels/common (k31_situ): fp32 of the bf16 inputs, one bf16 rounding of the result
static __device__ __forceinline__ float moe_situ(float g, float u) {
    float a = (K31_SITU_B * tanhf(g / K31_SITU_B)) * (1.0f / (1.0f + expf(-g)));
    return a * (K31_SITU_LB * tanhf(u / K31_SITU_LB));
}
static __device__ __forceinline__ float moe_bf(float x) { return __bfloat162float(__float2bfloat16(x)); }

static constexpr __host__ __device__ __forceinline__ int moe_is_cf8(int K) { return (K >= K31_CF8_K(4) && K <= K31_CF8_K(8)) || K == K31_CF8_MULTI_K; }
static constexpr __host__ __device__ __forceinline__ int moe_tb(int K) {
    if (K == K31_GTCQ32_K) return K31_GTCQ32_TILE_BYTES;
    if (K == K31_GTCQ32_1B_K) return 32;
    if (K == K31_CF8_MULTI_K) return 128; // max K2=8 (16*8 B/tile) for host SMEM sizing
    if (K >= K31_CF8_K(4) && K <= K31_CF8_K(8)) return 16 * (K - K31_CF8_K_BASE);
    return 32 * K;
}
static __device__ __forceinline__ exl3_cf8_map moe_cf8_map(int K, uint32_t lane) {
    switch (K) {
        case K31_CF8_K(4): return exl3_cf8_lane_map<4u>(lane);
        case K31_CF8_K(5): return exl3_cf8_lane_map<5u>(lane);
        case K31_CF8_K(6): return exl3_cf8_lane_map<6u>(lane);
        case K31_CF8_K(7): return exl3_cf8_lane_map<7u>(lane);
        case K31_CF8_K(8): return exl3_cf8_lane_map<8u>(lane);
        default: return exl3_cf8_map{0u, 0u};
    }
}
static __host__ __device__ __forceinline__ int moe_rp(int K, int n, int NBC, int full) {
    const int tb = moe_tb(K);
    return full ? (n / 16) * tb : NBC * 8 * tb + 16;
}
// SMEM: [mbar 128][ring NSL x (KG rows + 16)][xh: rows x XS (whole k range) or 2 x rows x 136 (streamed)][zero 16];
// after the loop [red CW x min(rows, 8)] partial rows (fp32, MOE_YS) from the start of the ring
static constexpr __host__ __device__ __forceinline__ int moe_arq_rb(int RC) {
    return (RC == K31_ARQ_RC_TRELLIS_R2) ? 512 : ((RC == K31_ARQ_RC_PAIR_TCQ) ? 320 : 256);
}
static __host__ __device__ __forceinline__ int moe_hb(const moe_kp* p, int K, int RC = 0, int gn = 128, int S2 = 0) {
    const int base = p->KG * moe_rp(K, p->n, p->NBC, p->full) + 16;
    if (!RC) return base;
    const int d1_rb = moe_arq_rb(RC);
    return base + p->NBC * p->KG * (d1_rb + (S2 ? 256 : 0)) + (gn == 1 ? p->NBC * 256 : 0);
}
static __host__ __device__ __forceinline__ int moe_d1s_bytes_g(const moe_kp* p, int RC, int gn, int S2 = 0) {
    if (!RC || gn == 1) return 0;
    const int nsl_max = (p->KC + 7) >> 3;
    const int per_blk = nsl_max * (gn == 16 ? 8 : 1);
    return (1 + S2) * (((p->NBC * per_blk * 2) + 15) & ~15);
}
static __host__ __device__ __forceinline__ int moe_smem_g(const moe_kp* p, int K, int m, int RC = 0, int gn = 128, int S2 = 0) {
    const int rm = m < 8 ? m : 8, CW = p->NBC * p->WPN;
    const int A = p->NSL * moe_hb(p, K, RC, gn, S2) + (p->xs ? 2 * m * 136 : m * (p->KC * 16 + 8)) * 2 + 16 + moe_d1s_bytes_g(p, RC, gn, S2);
    const int B = CW * rm * MOE_YS * 4;
    return EXL3_MBAR_B + (A > B ? A : B);
}

// finished gate/up output of one member row's 128 columns (4 a lane, rotated basis sums in v): rotate, * svh (svq = this
// lane's 4 scales, fp16), round to bf16 -> g13[pair][jm]
static __device__ __forceinline__ void moe_epi(const moe_args& A, int jm, int pair, int col, float* v, uint2 svq, int lane) {
    exl3_fwht128(v, lane);
    const float2 v10 = exl3_h2f2(svq.x), v11 = exl3_h2f2(svq.y);
    const float sv[4] = {v10.x, v10.y, v11.x, v11.y};
    __nv_bfloat16 o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) o[j] = __float2bfloat16(v[j] * EXL3_HS * sv[j]);
    *reinterpret_cast<uint2*>(A.g13 + ((size_t)pair * 2 + jm) * A.kp.n + col) = *reinterpret_cast<const uint2*>(o);
}

// ------------------------------------------------------------------------------------------------ input rotation
// One loaded rotation job (128 k of a row, 4 a lane; q = x words, g3 words (down), suh words) -> the rotated fp16 values
// 4 lane .. 4 lane + 3 as two half2 words: x = the lat row (gate/up) or bf16(situ(g1, g3)) exactly as k31_situ (down).
static __device__ __forceinline__ uint2 moe_rot(int DN, const uint2* q, int lane) {
    float2 x0 = exl3_b2f2(q[0].x), x1 = exl3_b2f2(q[0].y);
    if (DN) {
        const float2 u0 = exl3_b2f2(q[1].x), u1 = exl3_b2f2(q[1].y);
        x0.x = moe_bf(moe_situ(x0.x, u0.x)); x0.y = moe_bf(moe_situ(x0.y, u0.y));
        x1.x = moe_bf(moe_situ(x1.x, u1.x)); x1.y = moe_bf(moe_situ(x1.y, u1.y));
    }
    const float2 s0 = exl3_h2f2(q[2].x), s1 = exl3_h2f2(q[2].y);
    float vv[4] = {x0.x * s0.x, x0.y * s0.y, x1.x * s1.x, x1.y * s1.y};
    exl3_fwht128(vv, lane);
    return make_uint2(exl3_f2h2(vv[0] * EXL3_HS, vv[1] * EXL3_HS), exl3_f2h2(vv[2] * EXL3_HS, vv[3] * EXL3_HS));
}
// (macros over the kernel bodies' locals: lane, k, ks0, DN, A, X, jm, s_mp, XS)
// input rotation of member row r_, slab s_ (128 k): its loads into q_ (uint2 [3]: x words (gate/up: the lat row, the
// gather; down: g1), g3 words (down), suh words), then the rotation into dst_ (row stride XS, column offset co_);
// down: x = bf16(situ(g1, g3)) as k31_situ computes it
#define MOE_ROT_LD(r_, s_, q_)                                                                                         \
{                                                                                                                  \
    const int c = (ks0 >> 3) * 128 + (s_) * 128 + 4 * lane;                                                        \
    const uint32_t* xp = DN ? reinterpret_cast<const uint32_t*>(A.g13 + (size_t)s_mp[r_] * 2 * k + c)              \
                            : reinterpret_cast<const uint32_t*>(A.lat + (size_t)(s_mp[r_] / MOE_TOPK) * k + c);    \
    (q_)[0] = make_uint2(__ldg(xp), __ldg(xp + 1));                                                                \
    if (DN) {                                                                                                      \
        const uint32_t* up = reinterpret_cast<const uint32_t*>(A.g13 + (size_t)s_mp[r_] * 2 * k + k + c);          \
        (q_)[1] = make_uint2(__ldg(up), __ldg(up + 1));                                                            \
    }                                                                                                              \
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(X->suh[jm] + c);                                        \
    (q_)[2] = make_uint2(__ldg(sp), __ldg(sp + 1));                                                                \
}
#define MOE_ROT_LDS(s_, q_)                         /* the scales of slab s_ only */                                   \
{                                                                                                                  \
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(X->suh[jm] + (ks0 >> 3) * 128 + (s_) * 128 + 4 * lane); \
    (q_)[2] = make_uint2(__ldg(sp), __ldg(sp + 1));                                                                \
}
#define MOE_ROT_LDG(r_, s_, q_)                     /* down: g1, g3 of the pair (after the dependency wait) */         \
{                                                                                                                  \
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(A.g13 + (size_t)s_mp[r_] * 2 * k + (s_) * 128 + 4 * lane); \
    (q_)[0] = make_uint2(__ldg(xp), __ldg(xp + 1));                                                                \
    (q_)[1] = make_uint2(__ldg(xp + k / 2), __ldg(xp + k / 2 + 1));                                                \
}
#define MOE_ROT_DO(r_, q_, dst_, co_) *reinterpret_cast<uint2*>((dst_) + (r_) * XS + (co_) + 4 * lane) = moe_rot(DN, q_, lane);

// ------------------------------------------------------------------------------------------------ grouped GEMV / GEMM
// CTA = (unit, [w1 | w3], n group, k split). DN = 0: w1 or w3 on the members' lat rows -> g13 (bf16; S k splits: fp32
// partial sums -> gp); DN = 1: w2 on situ(g13) -> pe. G = 2: up to 16 member rows (two mma a tile).
// Warps: CW = NBC x WPN consumers (warp = n block x k residue) + one producer (TMA ring).
template <int RC, int HAS_EF>
struct moe_grp_sh {
    int ucount, e, m, skip, k2;
    int mp[MOE_RU];
    int rslot[8];
    int rslot2[8];
};
template <>
struct moe_grp_sh<0, 0> {
    int ucount, e, m;
    int mp[MOE_RU];
};

template <int K, int G, int DN, int RC = 0, int GN_FIXED = 0, int S2 = 0, int HAS_EF = 0, typename ArgsT>
static __device__ __forceinline__ void moe_grp_body(const ArgsT& A) {
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ moe_grp_sh<RC, HAS_EF> sh;
    int& s_ucount = sh.ucount;
    int& s_e = sh.e;
    int& s_m = sh.m;
    int (&s_mp)[MOE_RU] = sh.mp;
    int arq_gn = 128;
    if constexpr (RC != 0) arq_gn = GN_FIXED ? GN_FIXED : A.arq_gn;
    const moe_kp& Pk = A.kp;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = Pk.S, NG = Pk.ng;
    const int ul = blockIdx.x / (NG * S), ng = (blockIdx.x / S) % NG, split = blockIdx.x % S;
    const int u = DN ? ul : ul >> 1, jm = DN ? 2 : (ul & 1);   // gate/up: w1 and w3 of a unit are separate CTAs

    MOE_STAMP(A, 0, tid == 0)
    // gate/up waits for the route kernel (unit lists). A down CTA may start under the gate/up kernel: the unit lists are
    // older than that kernel, so it reads them and starts its trellis stream at once and waits only before g13.
    // A.early: the next kernel's CTAs take the SM slots this grid frees one by one (good when the next grid runs in waves
    // anyway); else they start together on an empty GPU (a one-wave grid is then spread evenly: M <= 2).
    if (!DN) exl3_griddep_wait();
    if (A.early) exl3_griddep_launch();
    if (tid < MOE_RU) {
        if constexpr (HAS_EF != 0) {
            const int2 nu2 = A.ef_part ? *reinterpret_cast<const int2*>(A.nunits) : make_int2(A.nunits[0], 0);
            const int u0 = (A.ef_part && A.fsel == 2) ? nu2.x : 0;
            const int nu = A.ef_part ? (A.fsel == 2 ? nu2.y : nu2.x) : nu2.x;
            int sk = 0;
            if (u < nu) {
                const int4 un = A.units[u0 + u];
                if (tid < un.z) s_mp[tid] = un.y >= 0 ? A.members[un.y + tid] : 0;
                if (tid == 0) {
                    s_e = un.x; s_m = un.z; sk = A.ef_part ? 0 : moe_fsel_skip(A, un.x);
                    sh.k2 = (K == K31_CF8_MULTI_K && A.exp_fmt) ? (int)A.exp_fmt[un.x] : 6;
                }
            }
            if (tid == 0) { s_ucount = nu; sh.skip = sk; }
        } else {
            const int nu = A.nunits[0];
            if (u < nu) {
                const int4 un = A.units[u];
                if (tid < un.z) s_mp[tid] = A.members[un.y + tid];
                if (tid == 0) { s_e = un.x; s_m = un.z; }
            }
            if (tid == 0) s_ucount = nu;
        }
    }
    __syncthreads();
    if constexpr (HAS_EF != 0) {
        if (u >= s_ucount || sh.skip) {
            if (DN && (s_ucount == 0 || sh.skip) && blockIdx.x == 0) exl3_griddep_wait();
            return;
        }
    } else {
        if (u >= s_ucount) {
            if (DN && s_ucount == 0 && blockIdx.x == 0) exl3_griddep_wait();
            return;
        }
    }
    MOE_STAMP(A, 2, tid == 0)
    const int m = s_m;
    const k31_moe_expert* X = A.tab + s_e;

    const int NBC = Pk.NBC, WPN = Pk.WPN, CW = NBC * WPN, KG = Pk.KG, NSL = Pk.NSL, KC = Pk.KC;
    const int k = Pk.k, n = Pk.n;
    const int nb0 = Pk.nb_first + ng * NBC;
    const int ks0 = split * KC, nk = min(KC, (k >> 4) - ks0), nslot = (nk + KG - 1) / KG;
    int eff_K = K, TB = 32 * K, rp = 0;
    const int ntl = n >> 4;
    if constexpr (HAS_EF != 0) {
        eff_K = (K == K31_CF8_MULTI_K) ? (K31_CF8_K_BASE + sh.k2) : K;
        TB = (K == K31_CF8_MULTI_K) ? (16 * sh.k2) : moe_tb(K);
        rp = (K == K31_CF8_MULTI_K) ? (Pk.full ? ntl * TB : NBC * 8 * TB + 16) : moe_rp(K, n, NBC, Pk.full);
    } else {
        rp = Pk.full ? ntl * TB : NBC * 8 * TB + 16;
    }
    const int SLB_L0 = KG * rp + 16;
    constexpr int r2_mode = (RC == K31_ARQ_RC_TRELLIS_R2);
    constexpr int d1_slot_rb = (RC == K31_ARQ_RC_TRELLIS_R2) ? 512 : ((RC == K31_ARQ_RC_PAIR_TCQ) ? 320 : 256);
    const int SLB_D1 = (RC != 0) ? (NBC * KG * d1_slot_rb) : 0;
    const int SLB_D2 = (RC != 0 && S2 != 0) ? (NBC * KG * 256) : 0;
    const int SLB_D1S = (RC != 0 && arq_gn == 1) ? (NBC * 256) : 0;
    const int SLB = (RC != 0) ? (SLB_L0 + SLB_D1 + SLB_D2 + SLB_D1S) : SLB_L0;
    const int16_t* T0 = X->tr[jm];
    const int mis0 = (int)((uintptr_t)T0 & 15);
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint64_t* empty = full + NSL;
    uint64_t* go = full + 15;                          // the consumers have issued their first loads (NSL <= 7)
    unsigned char* ring = sm + EXL3_MBAR_B;
    const int XSTR = Pk.xs, XS = XSTR ? 136 : KC * 16 + 8;
    __half* xh0 = reinterpret_cast<__half*>(ring + NSL * SLB);
    __half* xh1 = xh0 + m * XS;                       // second slab buffer (streamed rotation)
    __half* zrow = xh0 + (XSTR ? 2 : 1) * m * XS;
    __half* d1s_sm = zrow + 8;
    (void)r2_mode; (void)d1s_sm;
    const int rm = m < 8 ? m : 8;
    float* red = reinterpret_cast<float*>(ring);      // after the loop: [CW x rm rows] partials of the warps

    if constexpr (RC != 0) {
        if (tid < NBC) {
            sh.rslot[tid] = A.rtab[jm] ? A.rtab[jm][s_e * A.nbr[jm] + nb0 + tid] : -1;
            if constexpr (S2 != 0) sh.rslot2[tid] = A.rtab2[jm] ? A.rtab2[jm][s_e * A.nbr[jm] + nb0 + tid] : -1;
        }
    }
    if (tid == 0) {
        for (int s = 0; s < NSL; s++) { exl3_mbar_init(exl3_smem(full + s), 1); exl3_mbar_init(exl3_smem(empty + s), CW); }
        exl3_mbar_init(exl3_smem(go), CW);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    MOE_STAMP(A, 3, tid == 0)

    if (warp == CW) {
        if (lane == 0) {
            const char* g0 = reinterpret_cast<const char*>(T0) - mis0;
            exl3_mbar_wait(exl3_smem(go), 0u);
            int s = 0;
            uint32_t par = 1u;                         // phase of slot s's previous use
            for (int i = 0; i < nslot; i++) {
                if (i >= NSL) exl3_mbar_wait(exl3_smem(empty + s), par);
                const int rows = min(KG, nk - i * KG), kb = ks0 + i * KG;
                const int s_ = s;
                if (++s == NSL) { s = 0; par ^= 1u; }
                if (A.dbg & 2) { exl3_mbar_arrive(exl3_smem(full + s_)); continue; }
                if constexpr (RC == 0) {
                    if (Pk.full) {
                        const uint32_t c0 = (uint32_t)(rows * rp) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), c0);
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                    } else {
                        const uint32_t c0 = (uint32_t)(NBC * 8 * TB) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)rows * c0);
                        for (int q = 0; q < rows; q++)
                            exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + nb0 * 8) * TB, c0,
                                          exl3_smem(full + s_));
                    }
                } else {
                    uint32_t d1_bytes = 0u;
                    for (int vv = 0; vv < NBC; vv++) {
                        if (sh.rslot[vv] >= 0) {
                            const int rb = (r2_mode && (sh.rslot[vv] & K31_ARQ_SLOT_K2_FLAG)) ? 512 : (RC == K31_ARQ_RC_PAIR_TCQ ? 320 : 256);
                            d1_bytes += (uint32_t)(rows * rb);
                            if (arq_gn == 1) d1_bytes += 256u;
                        }
                        if constexpr (S2 != 0) if (sh.rslot2[vv] >= 0) d1_bytes += (uint32_t)(rows * 256);
                    }
                    if (Pk.full) {
                        const uint32_t c0 = (uint32_t)(rows * rp) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), c0 + d1_bytes);
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                    } else {
                        const uint32_t c0 = (uint32_t)(NBC * 8 * TB) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)rows * c0 + d1_bytes);
                        for (int q = 0; q < rows; q++)
                            exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + nb0 * 8) * TB, c0,
                                          exl3_smem(full + s_));
                    }
                    if (d1_bytes > 0u) {
                        const int kg_slab = kb >> 3;
                        for (int vv = 0; vv < NBC; vv++) {
                            const int rv = sh.rslot[vv];
                            if (rv >= 0) {
                                const int is_ext = (rv & K31_ARQ_EXT_FLAG) != 0;
                                const int rs = r2_mode ? (rv & K31_ARQ_EXT_SLOT_MASK) : (rv & ~K31_ARQ_EXT_FLAG);
                                const int rb = (r2_mode && (rv & K31_ARQ_SLOT_K2_FLAG)) ? 512 : (RC == K31_ARQ_RC_PAIR_TCQ ? 320 : 256);
                                const uint32_t* dp_b = is_ext ? A.d1_ext[jm] : A.d1_pool[jm];
                                const char* d1p = reinterpret_cast<const char*>(dp_b + (size_t)rs * (size_t)A.slot_words[jm]) + (size_t)kb * rb;
                                exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + vv * KG * d1_slot_rb), d1p, (uint32_t)(rows * rb), exl3_smem(full + s_));
                                if (arq_gn == 1) {
                                    const __half* sp_b = is_ext ? A.d1s_ext[jm] : A.d1s_pool[jm];
                                    const char* dsp = reinterpret_cast<const char*>(sp_b + (size_t)rs * (size_t)A.scale_stride[jm] + (size_t)kg_slab * 128);
                                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + SLB_D1 + SLB_D2 + vv * 256), dsp, 256u, exl3_smem(full + s_));
                                }
                            }
                            if constexpr (S2 != 0) {
                                const int rs2 = sh.rslot2[vv];
                                if (rs2 >= 0) {
                                    const char* d2p = reinterpret_cast<const char*>(A.d1_pool[jm] + (size_t)rs2 * (size_t)A.slot_words[jm]) + (size_t)kb * 256;
                                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + SLB_D1 + vv * KG * 256), d2p, (uint32_t)(rows * 256), exl3_smem(full + s_));
                                }
                            }
                        }
                    }
                }
            }
            MOE_STAMP(A, 7, true)
        }
        return;
    }
    const int v = warp / WPN, kq = warp - v * WPN;      // n block of this warp, its k residue
    const int nsl = nk >> 3;
    const bool fin = !DN && S == 1;                     // gate/up CTA that finishes its rows (else: partial sums of a k split)
    uint2 svq = make_uint2(0u, 0u);
    if (fin) {
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(X->svh[jm] + (nb0 + v) * 128 + 4 * lane);
        svq.x = __ldg(p1); svq.y = __ldg(p1 + 1);
    }
    const int njob = XSTR ? m : m * nsl;
    int d1s_per_blk = 0;
    __half* d2s_sm = d1s_sm;
    (void)d1s_per_blk; (void)d2s_sm;
    if constexpr (RC != 0) {
        d1s_per_blk = (arq_gn != 1) ? (nsl * (arq_gn == 16 ? 8 : 1)) : 0;
        const int d2s_off_h = (S2 != 0 && arq_gn != 1) ? ((NBC * d1s_per_blk + 7) & ~7) : 0;
        d2s_sm = d1s_sm + d2s_off_h;
        if (arq_gn != 1 && kq == 0) {
            const int kg0 = ks0 >> 3;
            const int stride_g = (arq_gn == 16) ? 8 : 1;
            if (sh.rslot[v] >= 0) {
                const int rv_ = sh.rslot[v];
                const int is_ext = (rv_ & K31_ARQ_EXT_FLAG) != 0;
                const int rs = r2_mode ? (rv_ & K31_ARQ_EXT_SLOT_MASK) : (rv_ & ~K31_ARQ_EXT_FLAG);
                const __half* sp_b = is_ext ? A.d1s_ext[jm] : A.d1s_pool[jm];
                const __half* src = sp_b + (size_t)rs * (size_t)A.scale_stride[jm] + (size_t)kg0 * stride_g;
                __half* dst = d1s_sm + v * d1s_per_blk;
                for (int idx = lane; idx < d1s_per_blk; idx += 32) dst[idx] = __ldg(src + idx);
            }
            if constexpr (S2 != 0) if (sh.rslot2[v] >= 0) {
                const int rs2 = sh.rslot2[v];
                const __half* src2 = A.d1s_pool[jm] + (size_t)rs2 * (size_t)A.scale_stride[jm] + (size_t)kg0 * stride_g;
                __half* dst2 = d2s_sm + v * d1s_per_blk;
                for (int idx = lane; idx < d1s_per_blk; idx += 32) dst2[idx] = __ldg(src2 + idx);
            }
        }
    }
    {
        uint2 jq[MOE_J][3];
#pragma unroll
        for (int j = 0; j < MOE_J; j++) {
            const int p = warp + j * CW;
            if (p < njob) {
                const int r = XSTR ? p : p / nsl, sb = XSTR ? 0 : p - r * nsl;
                if (DN) MOE_ROT_LDS(sb, jq[j]) else MOE_ROT_LD(r, sb, jq[j])
            }
        }
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
        if (DN) {
            exl3_griddep_wait();
            MOE_STAMP(A, 1, tid == 0)
#pragma unroll
            for (int j = 0; j < MOE_J; j++) {
                const int p = warp + j * CW;
                if (p < njob) { const int r = p / nsl, sb = p - r * nsl; MOE_ROT_LDG(r, sb, jq[j]) }
            }
        }
#pragma unroll
        for (int j = 0; j < MOE_J; j++) {
            const int p = warp + j * CW;
            if (p < njob) { const int r = XSTR ? p : p / nsl, sb = XSTR ? 0 : p - r * nsl; MOE_ROT_DO(r, jq[j], xh0, sb * 128) }
        }
    }
    for (int p = warp + MOE_J * CW; p < njob; p += CW) {
        const int r = XSTR ? p : p / nsl, sb = XSTR ? 0 : p - r * nsl;
        uint2 q1[3];
        MOE_ROT_LD(r, sb, q1)
        MOE_ROT_DO(r, q1, xh0, sb * 128)
    }
    if (tid == 0) *reinterpret_cast<uint4*>(zrow) = make_uint4(0u, 0u, 0u, 0u);
    exl3_bar_cons(CW * 32);
    MOE_STAMP(A, 4, tid == 0)

    // ---------------- main loop: slabs of 128 k, ring slots of KG trellis rows, this warp's rows q = kq (mod WPN)
    int i0 = 0, i1 = 0, i2 = 0, rem = 0;
    if constexpr (K != K31_GTCQ32_K && K != K31_GTCQ32_1B_K && !moe_is_cf8(K)) exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
    const exl3_gtcq32_map gmap = (K == K31_GTCQ32_K) ? exl3_gtcq32_lane_map(3u, (uint32_t)lane)
                               : ((K == K31_GTCQ32_1B_K) ? exl3_gtcq32_lane_map(2u, (uint32_t)lane) : exl3_gtcq32_map{0u, 0u});
    const exl3_cf8_map cmap = moe_is_cf8(K) ? moe_cf8_map(eff_K, (uint32_t)lane) : exl3_cf8_map{0u, 0u};
    const uint16_t* cf8_init_base = 0;
    if constexpr (HAS_EF != 0 && moe_is_cf8(K)) {
        if (A.cf8_fi)
            cf8_init_base = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(T0) + (size_t)(k >> 4) * (size_t)ntl * (size_t)TB);
    }
    int d1_i0 = 0, d1_i1 = 0, d1_i2 = 0, d1_rem = 0;
    int r2_i0 = 0, r2_i1 = 0, r2_i2 = 0, r2_rem = 0;
    if constexpr (RC != 0 && RC != K31_ARQ_RC_PAIR_TCQ) exl3_lane_map(1, lane, &d1_i0, &d1_i1, &d1_i2, &d1_rem);
    if constexpr (RC == K31_ARQ_RC_TRELLIS_R2) {
        if constexpr (K == 2) { r2_i1 = i1; r2_i2 = i2; r2_rem = rem; }
        else exl3_lane_map(2, lane, &r2_i0, &r2_i1, &r2_i2, &r2_rem);
    }
    (void)i0; (void)i1; (void)i2; (void)rem; (void)gmap; (void)cmap; (void)cf8_init_base;
    (void)d1_i0; (void)d1_i1; (void)d1_i2; (void)d1_rem; (void)r2_i0; (void)r2_i1; (void)r2_i2; (void)r2_rem;
    const int xr = (lane & 7) + ((lane >> 4) << 3);
    const bool xok = xr < m;
    const uint32_t xoff = (uint32_t)((xr * XS + ((lane >> 3) & 1) * 8) * 2);
    const uint32_t xb0s = xok ? exl3_smem(xh0) + xoff : exl3_smem(zrow), xb1s = xok ? exl3_smem(xh1) + xoff : exl3_smem(zrow);
    const uint32_t xstep = xok ? 32u : 0u;
    float acc[8][4], acc2[8][4];
#pragma unroll
    for (int t8 = 0; t8 < 8; t8++)
#pragma unroll
        for (int q = 0; q < 4; q++) { acc[t8][q] = 0.f; acc2[t8][q] = 0.f; }
    const int toff = mis0 + v * 8 * TB;
    bool has_d1 = false, is_r2 = false, has_d2 = false;
    if constexpr (RC != 0) {
        has_d1 = (sh.rslot[v] >= 0);
        is_r2 = (r2_mode && has_d1 && (sh.rslot[v] & K31_ARQ_SLOT_K2_FLAG) != 0);
        if constexpr (S2 != 0) has_d2 = (sh.rslot2[v] >= 0);
    }
    (void)has_d1; (void)is_r2; (void)has_d2;
    int s = 0;                                          // ring slot and its phase (KG divides 8: slots never straddle slabs)
    uint32_t par = 0u;
    for (int sl = 0; sl < nsl; sl++) {
        if (XSTR && sl + 1 < nsl) {
            __half* nb_ = (sl & 1) ? xh0 : xh1;
            for (int r = warp; r < m; r += CW) {
                uint2 q1[3];
                MOE_ROT_LD(r, sl + 1, q1)
                MOE_ROT_DO(r, q1, nb_, 0)
            }
        }
        __half2 s_blk128 = {};
        __half2 s2_blk128 = {};
        (void)s_blk128; (void)s2_blk128;
        if constexpr (RC != 0) {
            if (has_d1 && arq_gn == 128) s_blk128 = __half2half2(d1s_sm[v * d1s_per_blk + sl]);
            if constexpr (S2 != 0) if (has_d2) s2_blk128 = __half2half2(d2s_sm[v * d1s_per_blk + sl]);
        }
        const uint32_t xbs = XSTR ? ((sl & 1) ? xb1s : xb0s) : xb0s + (uint32_t)(sl * 8) * xstep;
        for (int qs = 0; qs < 8; qs += KG) {
            exl3_mbar_wait(exl3_smem(full + s), par);
            MOE_STAMP(A, 5, tid == 0 && sl == 0 && qs == 0)
            for (int q = kq; q < ((A.dbg & 1) ? 0 : KG); q += WPN) {
                const uint32_t xa = xbs + (uint32_t)(qs + q) * xstep;
                uint32_t xb[4];
                if (G == 1 || m <= 8) {                   // CTA-uniform: units of <= 8 members need one mma a tile
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(xb[0]), "=r"(xb[1]) : "r"(xa));
                    xb[2] = xb[3] = 0u;
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(xb[0]), "=r"(xb[1]), "=r"(xb[2]), "=r"(xb[3]) : "r"(xa));
                }
                const uint32_t* rw = reinterpret_cast<const uint32_t*>(ring + s * SLB + q * rp + toff);
                if constexpr (K == K31_GTCQ32_K) {
#pragma unroll
                    for (int t8 = 0; t8 < 8; t8++) {
                        const uint32_t* tw = rw + t8 * 12;
                        uint32_t wa[4];
                        exl3_gtcq32_decode_alu7_tile<3u>(tw, gmap, wa);
                        exl3_mma(acc[t8], wa, xb[0], xb[1]);
                        if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                    }
                } else if constexpr (K == K31_GTCQ32_1B_K) {
#pragma unroll
                    for (int t8 = 0; t8 < 8; t8++) {
                        const uint32_t* tw = rw + t8 * 8;
                        uint32_t wa[4];
                        exl3_gtcq32_decode_alu7_tile<2u>(tw, gmap, wa);
                        exl3_mma(acc[t8], wa, xb[0], xb[1]);
                        if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                    }
                } else if constexpr (moe_is_cf8(K)) {
                    uint32_t init0 = 0u, init1 = 0u;
                    if (cf8_init_base) {
                        const size_t k_row = (size_t)(ks0 + sl * 8 + qs + q);
                        const size_t strip0 = (size_t)((nb0 + v) * 2);
                        const uint16_t* ip = cf8_init_base + k_row * (size_t)(ntl >> 2) + strip0;
                        init0 = (uint32_t)__ldg(ip);
                        init1 = (uint32_t)__ldg(ip + 1);
                    }
#define MOE_CF8_T8_LOOP(K2C_)                                                               \
    do {                                                                                    \
        constexpr int WPTC_ = 4 * (K2C_);                                                   \
        _Pragma("unroll")                                                                   \
        for (int t8 = 0; t8 < 8; t8++) {                                                    \
            const uint32_t* tw = rw + t8 * WPTC_;                                           \
            const uint32_t p0 = (t8 == 0) ? init0 : ((t8 == 4) ? init1 : tw[-1]);           \
            uint32_t wa[4];                                                                 \
            exl3_cf8_decode_tile_strip<K2C_>(tw, p0, cmap, wa);                             \
            exl3_mma(acc[t8], wa, xb[0], xb[1]);                                            \
            if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);                      \
        }                                                                                   \
    } while (0)
                    switch (eff_K) {
                        case K31_CF8_K(4): MOE_CF8_T8_LOOP(4); break;
                        case K31_CF8_K(5): MOE_CF8_T8_LOOP(5); break;
                        case K31_CF8_K(6): MOE_CF8_T8_LOOP(6); break;
                        case K31_CF8_K(7): MOE_CF8_T8_LOOP(7); break;
                        case K31_CF8_K(8): MOE_CF8_T8_LOOP(8); break;
                    }
#undef MOE_CF8_T8_LOOP
                } else if constexpr (RC == 0) {
#pragma unroll
                    for (int t8 = 0; t8 < 8; t8++) {
                        const uint32_t* tw = rw + t8 * 8 * K;
                        const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                        uint32_t f[4];
                        exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                        const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                        exl3_mma(acc[t8], wa, xb[0], xb[1]);
                        if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                    }
                } else {
                    const uint32_t* d1_row = has_d1
                        ? reinterpret_cast<const uint32_t*>(ring + s * SLB + SLB_L0 + (r2_mode ? (v * KG * 512 + q * (is_r2 ? 512 : 256)) : ((v * KG + q) * d1_slot_rb)))
                        : 0;
                    const uint32_t* d2_row = (S2 != 0 && has_d2)
                        ? reinterpret_cast<const uint32_t*>(ring + s * SLB + SLB_L0 + SLB_D1 + (v * KG + q) * 256)
                        : 0;
                    const __half* d1s_ring = (has_d1 && arq_gn == 1)
                        ? reinterpret_cast<const __half*>(ring + s * SLB + SLB_L0 + SLB_D1 + SLB_D2 + v * 256)
                        : 0;
                    if (!has_d1 && !(S2 != 0 && has_d2)) {
#pragma unroll
                        for (int t8 = 0; t8 < 8; t8++) {
                            const uint32_t* tw = rw + t8 * 8 * K;
                            const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                            uint32_t f[4];
                            exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                            const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                            exl3_mma(acc[t8], wa, xb[0], xb[1]);
                            if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                        }
                    } else if constexpr (RC == K31_ARQ_RC_TRELLIS && S2 == 0) {
#pragma unroll
                        for (int t8 = 0; t8 < 8; t8++) {
                            const uint32_t* tw = rw + t8 * 8 * K;
                            const uint32_t* d1t = d1_row + t8 * 8;
                            const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                            const uint32_t d1_b = d1t[d1_i1], d1_c = d1t[d1_i2];
                            __half2 s0, s1;
                            if (arq_gn == 128) {
                                s0 = s_blk128; s1 = s_blk128;
                            } else if (arq_gn == 16) {
                                const __half2 h = __half2half2(d1s_sm[v * d1s_per_blk + sl * 8 + t8]);
                                s0 = h; s1 = h;
                            } else {
                                const int col0 = t8 * 16 + (lane >> 2);
                                s0 = __half2half2(d1s_ring[col0]);
                                s1 = __half2half2(d1s_ring[col0 + 8]);
                            }
                            uint32_t f[4];
                            exl3_decode_and_arq1(K, a, b, c, rem, d1_b, d1_c, d1_rem, s0, s1, f, A.mx);
                            const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                            exl3_mma(acc[t8], wa, xb[0], xb[1]);
                            if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                        }
                    } else if constexpr (RC == K31_ARQ_RC_PAIR_TCQ && S2 == 0) {
                        int pt_i1, pt_i2, pt_rem;
                        exl3_pair_tcq_lane_map(lane, &pt_i1, &pt_i2, &pt_rem);
                        const uint32_t pt_cb_h2 = exl3_pair_tcq_cb_load(lane);
#pragma unroll
                        for (int t8 = 0; t8 < 8; t8++) {
                            const uint32_t* tw = rw + t8 * 8 * K;
                            const uint32_t* d1t = d1_row + t8 * 10;
                            const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                            const uint32_t d1_b = d1t[pt_i1], d1_c = d1t[pt_i2];
                            uint32_t f[4];
                            exl3_decode_and_pair_tcq(K, a, b, c, rem, d1_b, d1_c, pt_rem, pt_cb_h2, s_blk128, s_blk128, f, A.mx);
                            const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                            exl3_mma(acc[t8], wa, xb[0], xb[1]);
                            if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                        }
                    } else if constexpr (RC == K31_ARQ_RC_TRELLIS_R2) {
                        if (is_r2) {
#pragma unroll
                            for (int t8 = 0; t8 < 8; t8++) {
                                const uint32_t* tw = rw + t8 * 8 * K;
                                const uint32_t* r2t = d1_row + t8 * 16;
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                const uint32_t r2_b = r2t[r2_i1], r2_c = r2t[r2_i2];
                                uint32_t f[4];
                                exl3_decode_and_arqr2(K, a, b, c, rem, r2_b, r2_c, r2_rem, s_blk128, f, A.mx);
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                                exl3_mma(acc[t8], wa, xb[0], xb[1]);
                                if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                            }
                        } else {
#pragma unroll
                            for (int t8 = 0; t8 < 8; t8++) {
                                const uint32_t* tw = rw + t8 * 8 * K;
                                const uint32_t* d1t = d1_row + t8 * 8;
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                const uint32_t d1_b = d1t[d1_i1], d1_c = d1t[d1_i2];
                                uint32_t f[4];
                                exl3_decode_and_arq1(K, a, b, c, rem, d1_b, d1_c, d1_rem, s_blk128, s_blk128, f, A.mx);
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                                exl3_mma(acc[t8], wa, xb[0], xb[1]);
                                if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                            }
                        }
                    } else {
#pragma unroll
                        for (int t8 = 0; t8 < 8; t8++) {
                            const uint32_t* tw = rw + t8 * 8 * K;
                            const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                            uint32_t f[4];
                            if (RC == K31_ARQ_RC_TRELLIS && has_d1) {
                                const uint32_t* d1t = d1_row + t8 * 8;
                                __half2 s0, s1;
                                if (arq_gn == 128) {
                                    s0 = s_blk128; s1 = s_blk128;
                                } else if (arq_gn == 16) {
                                    const __half2 h = __half2half2(d1s_sm[v * d1s_per_blk + sl * 8 + t8]);
                                    s0 = h; s1 = h;
                                } else {
                                    const int col0 = t8 * 16 + (lane >> 2);
                                    s0 = __half2half2(d1s_ring[col0]);
                                    s1 = __half2half2(d1s_ring[col0 + 8]);
                                }
                                exl3_decode_and_arq1(K, a, b, c, rem, d1t[d1_i1], d1t[d1_i2], d1_rem, s0, s1, f, A.mx);
                            } else {
                                exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                                if (has_d1) {
                                    __half2 s0, s1;
                                    if (arq_gn == 128) {
                                        s0 = s_blk128; s1 = s_blk128;
                                    } else if (arq_gn == 16) {
                                        const __half2 h = __half2half2(d1s_sm[v * d1s_per_blk + sl * 8 + t8]);
                                        s0 = h; s1 = h;
                                    } else {
                                        const int col0 = t8 * 16 + (lane >> 2);
                                        s0 = __half2half2(d1s_ring[col0]);
                                        s1 = __half2half2(d1s_ring[col0 + 8]);
                                    }
                                    exl3_arq_apply_tile_smem_map(RC, d1_row + t8 * 8, d1_i1, d1_i2, d1_rem, lane, A.mx, s0, s1, f);
                                }
                            }
                            if constexpr (S2 != 0) if (has_d2) {
                                exl3_arq_apply_tile_smem_map(RC, d2_row + t8 * 8, d1_i1, d1_i2, d1_rem, lane, A.mx, s2_blk128, s2_blk128, f);
                            }
                            const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
                            exl3_mma(acc[t8], wa, xb[0], xb[1]);
                            if (G == 2 && m > 8) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) exl3_mbar_arrive(exl3_smem(empty + s));
            if (++s == NSL) { s = 0; par ^= 1u; }
        }
        if (XSTR) exl3_bar_cons(CW * 32);              // slab sl read by all, slab sl + 1 rotated
    }
    MOE_STAMP(A, 6, tid == 0)
    if (!A.early) exl3_griddep_launch();
    const int g = lane >> 2, t = lane & 3;
    if (DN) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            if (h < G) {
                const int r0 = h * 8 + 2 * t;
                float* p0 = A.pe + (size_t)s_mp[r0 < m ? r0 : 0] * Pk.ldpe + (nb0 - Pk.nb_first + v) * 128 + g;
                float* p1 = A.pe + (size_t)s_mp[r0 + 1 < m ? r0 + 1 : 0] * Pk.ldpe + (nb0 - Pk.nb_first + v) * 128 + g;
#pragma unroll
                for (int t8 = 0; t8 < 8; t8++) {
                    const float* a4 = h ? acc2[t8] : acc[t8];
                    if constexpr (K == K31_GTCQ32_K || K == K31_GTCQ32_1B_K || moe_is_cf8(K)) {
                        constexpr float gsc = (K == K31_GTCQ32_K || K == K31_GTCQ32_1B_K) ? EXL3_GTCQ32_SCALE : EXL3_CF8_INV_ALPHA;
                        if (r0 < m) { p0[t8 * 16] = a4[0] * gsc; p0[t8 * 16 + 8] = a4[2] * gsc; }
                        if (r0 + 1 < m) { p1[t8 * 16] = a4[1] * gsc; p1[t8 * 16 + 8] = a4[3] * gsc; }
                    } else {
                        if (r0 < m) { p0[t8 * 16] = a4[0]; p0[t8 * 16 + 8] = a4[2]; }
                        if (r0 + 1 < m) { p1[t8 * 16] = a4[1]; p1[t8 * 16 + 8] = a4[3]; }
                    }
                }
            }
        }
        MOE_STAMP(A, 10, tid == 0)
        return;
    }
    exl3_bar_cons(CW * 32);
#pragma unroll
    for (int h = 0; h < 2; h++) {
        if (h < G) {
            const int rows = min(8, m - h * 8);
            if (rows > 0) {
#pragma unroll
                for (int t8 = 0; t8 < 8; t8++)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int r = 2 * t + (q & 1);
                        if (r < rows) red[(warp * rm + r) * MOE_YS + t8 * 16 + g + (q >> 1) * 8] = h ? acc2[t8][q] : acc[t8][q];
                    }
            }
            exl3_bar_cons(CW * 32);
            for (int r = kq; r < rows; r += WPN) {
                float vv[4] = {0.f, 0.f, 0.f, 0.f};
                for (int q = 0; q < WPN; q++) {
                    const float4 uq = *reinterpret_cast<const float4*>(red + ((v * WPN + q) * rm + r) * MOE_YS + 4 * lane);
                    vv[0] += uq.x; vv[1] += uq.y; vv[2] += uq.z; vv[3] += uq.w;
                }
                if constexpr (K == K31_GTCQ32_K || K == K31_GTCQ32_1B_K || moe_is_cf8(K)) {
                    constexpr float gsc = (K == K31_GTCQ32_K || K == K31_GTCQ32_1B_K) ? EXL3_GTCQ32_SCALE : EXL3_CF8_INV_ALPHA;
                    vv[0] *= gsc; vv[1] *= gsc; vv[2] *= gsc; vv[3] *= gsc;
                }
                const int pair = s_mp[h * 8 + r], col = (nb0 + v) * 128 + 4 * lane;
                if (fin) moe_epi(A, jm, pair, col, vv, svq, lane);
                else *reinterpret_cast<float4*>(A.gp + (((size_t)pair * 2 + jm) * S + split) * n + col) = make_float4(vv[0], vv[1], vv[2], vv[3]);
            }
            if (h + 1 < G) exl3_bar_cons(CW * 32);
        }
    }
    MOE_STAMP(A, 10, tid == 0)
}

// ------------------------------------------------------------------------------------------------ prefill units
// Units of up to 64 rows of one expert: a tile is decoded once and multiplied into up to 8 row groups (8 rows = one mma
// each). A consumer warp owns one 16-column strip of the output (acc[row group][4]) and walks the trellis rows of its
// strip. The rotated inputs sit in SMEM in the mma's B-fragment order, [row group][k step][lane][2 words] (word w of lane L
// = row L / 4 of the group, k = 2 (L % 4) + 8 w + {0, 1}), so a lane gets its operand with one 8-byte load; rows are
// padded with zeros to whole groups.
//   gate/up: CTA = (unit, w1 | w3): NTC = n/16 strips at once, the input rotation of the members' latent rows streamed slab
//            by slab; after the walk, 8 rows at a time through SMEM: rotate, * svh, bf16 -> g13.
//   down:    CTA = unit: situ(g13) rotated once for all rows (whole k range in SMEM), then passes of NTC strips over the
//            output columns; a pass's sums go straight into the pair plane (rotated basis), no barrier.
// A row's sums run over k in order inside one warp, whatever the unit: its bits do not depend on the other rows or on M.
struct moe_bw_base {                       // what the pure non-ARQ walk needs of its CTA (exact mx4opt layout)
    const k31_moe_expert* X;
    const int* mp;                         // the unit's members (pairs)
    uint64_t *full, *empty;
    const unsigned char* ring;
    unsigned char *xh0, *xh1;              // input buffers (gate/up: two slabs; down: xh0 = the whole k range)
    uint64_t *xfull, *xempty;              // xb3: slab buffer b = xh0 + b xbs ready (rotation warps) / read (strip warps)
    int m, jm, NTC, NP, NSL, SLB, rp, toff, nsl, NQ, k, ldpe, ph, nbar, norot, xb3, xbs, nst;
};

struct moe_bw_arq : moe_bw_base {
    const int* s_rslot;                    // ARQ: [nb_tot] rslot per 128-col block in this CTA's column range
    const int* s_rslot2;                   // ARQ Way 2 (S2=1): [nb_tot] stage-2 (D2) rslot per 128-col block
    const __half* d1s_sm;                  // ARQ: gn=128/16 stage-1 scales in SMEM
    const __half* d2s_sm;                  // ARQ Way 2 (S2=1): gn=128/16 stage-2 scales in SMEM
    int SLB_L0, SLB_D1, SLB_D2, e, tc0;
};

template <int RC> struct moe_bw_sel { typedef moe_bw_arq type; };
template <> struct moe_bw_sel<0> { typedef moe_bw_base type; };

// store of a rotated job (row r_, 4 k a lane) into the fragment-order buffer buf_ whose k steps start at q0_ of NQ a group
#define MOE_ROT_F(r_, q_, buf_, q0_)                                                                                   \
    {                                                                                                                  \
        const uint2 o = moe_rot(DN, q_, lane);                                                                         \
        uint32_t* w = reinterpret_cast<uint32_t*>(buf_) +                                                              \
                      (((((r_) >> 3) * NQ + (q0_) + (lane >> 2)) * 32 + ((r_) & 7) * 4 + (lane & 1) * 2) * 2 + ((lane & 3) >> 1)); \
        w[0] = o.x; w[2] = o.y;                                                                                        \
    }

// the walk for units of GN row groups (GN a literal at every call: straight-line code, GN loads + mma a tile)
// and ring slots of KGC trellis rows (4, or 8 = a whole slab, also literals)
template <int K, int DN, int GN, int KGC, int RC = 0, int S2 = 0, int GN_S = 0, typename ArgsT, typename BwT>
static __device__ __forceinline__ void moe_big_walk(const ArgsT& A, const BwT& W, float acc[MOE_RG][4]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const k31_moe_expert* X = W.X;
    const int* s_mp = W.mp;
    const int m = W.m, jm = W.jm, NTC = W.NTC, NSL = W.NSL, NQ = W.NQ, k = W.k, ks0 = 0;
    int arq_gn = 128;
    if constexpr (RC != 0) arq_gn = (GN_S != 0) ? GN_S : A.arq_gn;
    int i0, i1, i2, rem;
    exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
    const int gl = lane >> 2, t = lane & 3;
    const int bl = warp >> 3, nt_in_blk = warp & 7;
    int d1s_per_blk = 0;
    if constexpr (RC != 0) d1s_per_blk = (arq_gn != 1) ? (W.nsl * (arq_gn == 16 ? 8 : 1)) : 0;
    (void)arq_gn; (void)ks0; (void)bl; (void)nt_in_blk; (void)d1s_per_blk; (void)X; (void)jm;
    int s = 0;
    uint32_t par = 0u;
    for (int pass = 0; pass < W.NP; pass++) {
        const int act = !DN || pass * NTC + warp < W.nst;     // down: this warp has a strip in this pass
        int b_idx = 0;
        bool has_d1 = false, is_r2 = false, has_d2 = false;
        if constexpr (RC != 0) {
            b_idx = ((pass * NTC) >> 3) + bl;
            has_d1 = (act && W.s_rslot[b_idx] >= 0);
            is_r2 = (RC == K31_ARQ_RC_TRELLIS_R2 && has_d1 && (W.s_rslot[b_idx] & K31_ARQ_SLOT_K2_FLAG) != 0);
            if constexpr (S2 != 0) has_d2 = (act && W.s_rslot2[b_idx] >= 0);
        }
        (void)b_idx; (void)has_d1; (void)is_r2; (void)has_d2;
        for (int sl = 0; sl < W.nsl; sl++) {
            if (!DN && sl + 1 < W.nsl && !W.norot) {    // gate/up: the next slab into the other buffer
                unsigned char* nb_ = (sl & 1) ? W.xh0 : W.xh1;
                for (int r = warp; r < m; r += NTC) {
                    if (sl + 2 < W.nsl && (lane & 15) == 0)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(A.lat + (size_t)(s_mp[r] / MOE_TOPK) * k + (sl + 2) * 128 + 4 * lane) : "memory");
                    uint2 q1[3];
                    MOE_ROT_LD(r, sl + 1, q1)
                    MOE_ROT_F(r, q1, nb_, 0)
                }
            }
            __half2 s_slab = {};
            __half2 s2_slab = {};
            (void)s_slab; (void)s2_slab;
            if constexpr (RC != 0) {
                if (arq_gn != 1) {
                    const int soff = (arq_gn == 16) ? (b_idx * d1s_per_blk + sl * 8 + nt_in_blk) : (b_idx * d1s_per_blk + sl);
                    if (has_d1) s_slab = __half2half2(W.d1s_sm[soff]);
                    if constexpr (S2 != 0) if (has_d2) s2_slab = __half2half2(W.d2s_sm[soff]);
                }
            }
            if (!DN && W.xb3) exl3_mbar_wait(exl3_smem(W.xfull + sl % 3), (uint32_t)((sl / 3) & 1));   // slab sl rotated
            const unsigned char* xs_ = (DN ? W.xh0 + sl * 8 * 256 : W.xb3 ? W.xh0 + (sl % 3) * W.xbs : ((sl & 1) ? W.xh1 : W.xh0)) + lane * 8;
            for (int qs = 0; qs < 8; qs += KGC) {
                exl3_mbar_wait(exl3_smem(W.full + s), par);
                if (!(A.dbg & 1) && act) {
                    const uint32_t* tw0 = reinterpret_cast<const uint32_t*>(W.ring + s * W.SLB + W.toff);
                    if constexpr (RC == 0) {
#pragma unroll
                        for (int q = 0; q < KGC; q++) {
                            const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                            const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                            uint32_t f[4];
                            exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                            const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                            for (int g8 = 0; g8 < GN; g8++) {
                                const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                exl3_mma(acc[g8], wa, xq.x, xq.y);
                            }
                        }
                    } else {
                        __half2 s0_r = s_slab, s1_r = s_slab;
                        if (has_d1 && arq_gn == 1) {
                            const __half* d1s_ring = reinterpret_cast<const __half*>(W.ring + s * W.SLB + W.SLB_L0 + W.SLB_D1 + W.SLB_D2 + bl * 256);
                            const int col0 = nt_in_blk * 16 + gl;
                            s0_r = __half2half2(d1s_ring[col0]);
                            s1_r = __half2half2(d1s_ring[col0 + 8]);
                        }
                        if (!has_d1 && !(S2 != 0 && has_d2)) {
#pragma unroll
                            for (int q = 0; q < KGC; q++) {
                                const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                uint32_t f[4];
                                exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                for (int g8 = 0; g8 < GN; g8++) {
                                    const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                    exl3_mma(acc[g8], wa, xq.x, xq.y);
                                }
                            }
                        } else if constexpr (RC == K31_ARQ_RC_TRELLIS && S2 == 0) {
                            int d1_i0, d1_i1, d1_i2, d1_rem;
                            exl3_lane_map(1, lane, &d1_i0, &d1_i1, &d1_i2, &d1_rem);
                            const unsigned char* d1_base = W.ring + s * W.SLB + W.SLB_L0 + bl * KGC * 256;
#pragma unroll
                            for (int q = 0; q < KGC; q++) {
                                const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                const uint32_t* d1_tile = reinterpret_cast<const uint32_t*>(d1_base + q * 256) + nt_in_blk * 8;
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                const uint32_t d1_b = d1_tile[d1_i1], d1_c = d1_tile[d1_i2];
                                uint32_t f[4];
                                exl3_decode_and_arq1(K, a, b, c, rem, d1_b, d1_c, d1_rem, s0_r, s1_r, f, A.mx);
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                for (int g8 = 0; g8 < GN; g8++) {
                                    const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                    exl3_mma(acc[g8], wa, xq.x, xq.y);
                                }
                            }
                        } else if constexpr (RC == K31_ARQ_RC_PAIR_TCQ && S2 == 0) {
                            int pt_i1, pt_i2, pt_rem;
                            exl3_pair_tcq_lane_map(lane, &pt_i1, &pt_i2, &pt_rem);
                            const uint32_t pt_cb_h2 = exl3_pair_tcq_cb_load(lane);
                            const unsigned char* d1_base = W.ring + s * W.SLB + W.SLB_L0 + bl * KGC * 320;
#pragma unroll
                            for (int q = 0; q < KGC; q++) {
                                const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                const uint32_t* d1_tile = reinterpret_cast<const uint32_t*>(d1_base + q * 320) + nt_in_blk * 10;
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                const uint32_t d1_b = d1_tile[pt_i1], d1_c = d1_tile[pt_i2];
                                uint32_t f[4];
                                exl3_decode_and_pair_tcq(K, a, b, c, rem, d1_b, d1_c, pt_rem, pt_cb_h2, s0_r, s1_r, f, A.mx);
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                for (int g8 = 0; g8 < GN; g8++) {
                                    const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                    exl3_mma(acc[g8], wa, xq.x, xq.y);
                                }
                            }
                        } else if constexpr (RC == K31_ARQ_RC_TRELLIS_R2) {
                            const unsigned char* rbase0 = W.ring + s * W.SLB + W.SLB_L0 + bl * KGC * 512;
                            if (is_r2) {
                                int r2_i0 = 0, r2_i1 = i1, r2_i2 = i2, r2_rem = rem;
                                if constexpr (K != 2) exl3_lane_map(2, lane, &r2_i0, &r2_i1, &r2_i2, &r2_rem);
#pragma unroll
                                for (int q = 0; q < KGC; q++) {
                                    const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                    const uint32_t* r2_tile = reinterpret_cast<const uint32_t*>(rbase0 + q * 512) + nt_in_blk * 16;
                                    const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                    const uint32_t r2_b = r2_tile[r2_i1], r2_c = r2_tile[r2_i2];
                                    uint32_t f[4];
                                    exl3_decode_and_arqr2(K, a, b, c, rem, r2_b, r2_c, r2_rem, s0_r, f, A.mx);
                                    const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                    for (int g8 = 0; g8 < GN; g8++) {
                                        const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                        exl3_mma(acc[g8], wa, xq.x, xq.y);
                                    }
                                }
                            } else {
                                int d1_i0, d1_i1, d1_i2, d1_rem;
                                exl3_lane_map(1, lane, &d1_i0, &d1_i1, &d1_i2, &d1_rem);
#pragma unroll
                                for (int q = 0; q < KGC; q++) {
                                    const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                    const uint32_t* d1_tile = reinterpret_cast<const uint32_t*>(rbase0 + q * 256) + nt_in_blk * 8;
                                    const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                    const uint32_t d1_b = d1_tile[d1_i1], d1_c = d1_tile[d1_i2];
                                    uint32_t f[4];
                                    exl3_decode_and_arq1(K, a, b, c, rem, d1_b, d1_c, d1_rem, s0_r, s1_r, f, A.mx);
                                    const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                    for (int g8 = 0; g8 < GN; g8++) {
                                        const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                        exl3_mma(acc[g8], wa, xq.x, xq.y);
                                    }
                                }
                            }
                        } else {
                            int d1_i0, d1_i1, d1_i2, d1_rem;
                            exl3_lane_map(1, lane, &d1_i0, &d1_i1, &d1_i2, &d1_rem);
#pragma unroll
                            for (int q = 0; q < KGC; q++) {
                                const uint32_t* tw = reinterpret_cast<const uint32_t*>(reinterpret_cast<const unsigned char*>(tw0) + q * W.rp);
                                const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                                uint32_t f[4];
                                if (RC == K31_ARQ_RC_TRELLIS && has_d1) {
                                    const uint32_t* d1_tile = reinterpret_cast<const uint32_t*>(W.ring + s * W.SLB + W.SLB_L0 + (bl * KGC + q) * 256) + nt_in_blk * 8;
                                    exl3_decode_and_arq1(K, a, b, c, rem, d1_tile[d1_i1], d1_tile[d1_i2], d1_rem, s0_r, s1_r, f, A.mx);
                                } else {
                                    exl3_decode(K, a, b, c, rem, f, A.ma, A.mx);
                                    if (has_d1) {
                                        const uint32_t* d1_tile = reinterpret_cast<const uint32_t*>(W.ring + s * W.SLB + W.SLB_L0 + (bl * KGC + q) * 256) + nt_in_blk * 8;
                                        exl3_arq_apply_tile_smem_map(RC, d1_tile, d1_i1, d1_i2, d1_rem, lane, A.mx, s0_r, s1_r, f);
                                    }
                                }
                                if constexpr (S2 != 0) if (has_d2) {
                                    const uint32_t* d2_tile = reinterpret_cast<const uint32_t*>(W.ring + s * W.SLB + W.SLB_L0 + W.SLB_D1 + (bl * KGC + q) * 256) + nt_in_blk * 8;
                                    exl3_arq_apply_tile_smem_map(RC, d2_tile, d1_i1, d1_i2, d1_rem, lane, A.mx, s2_slab, s2_slab, f);
                                }
                                const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};
#pragma unroll
                                for (int g8 = 0; g8 < GN; g8++) {
                                    const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + qs + q) * 256);
                                    exl3_mma(acc[g8], wa, xq.x, xq.y);
                                }
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) exl3_mbar_arrive(exl3_smem(W.empty + s));
                if (++s == NSL) { s = 0; par ^= 1u; }
            }
            if (!DN && W.xb3) { __syncwarp(); if (lane == 0) exl3_mbar_arrive(exl3_smem(W.xempty + sl % 3)); }   // slab sl read
            else if (!DN) exl3_bar_cons(W.nbar);       // slab sl read by all, slab sl + 1 rotated
        }
        if (DN && act) {
            // this pass's strip of every member row -> the pair plane (rotated basis); the accumulators start over
            const int cb = (pass * NTC + warp) * 16 + gl;
#pragma unroll
            for (int g8 = 0; g8 < GN; g8++) {
                const int r0 = g8 * 8 + 2 * t;
                // (one branch a pass and row group on the plane's type, outside the tile loop)
                if (W.ph == 2) {                        // int8 plane: q = rn(v / s), s = fp16(absmax / 127) of the row's strip
                    float a0 = fmaxf(fabsf(acc[g8][0]), fabsf(acc[g8][2])), a1 = fmaxf(fabsf(acc[g8][1]), fabsf(acc[g8][3]));
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) { a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o)); a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o)); }
                    const __half h0 = __float2half(a0 * (1.f / 127.f)), h1 = __float2half(a1 * (1.f / 127.f));
                    const float s0 = __half2float(h0), s1 = __half2float(h1);
                    const float i0 = s0 > 0.f ? 1.f / s0 : 0.f, i1 = s1 > 0.f ? 1.f / s1 : 0.f;
                    signed char* bp = reinterpret_cast<signed char*>(A.pe);
                    const int strip = (cb - gl) >> 4;
                    if (r0 < m && !(A.dbg & 4)) {
                        signed char* p0 = bp + (size_t)s_mp[r0] * W.ldpe + cb;
                        p0[0] = (signed char)max(-127, min(127, __float2int_rn(acc[g8][0] * i0)));
                        p0[8] = (signed char)max(-127, min(127, __float2int_rn(acc[g8][2] * i0)));
                        if (gl == 0) A.psc[(size_t)s_mp[r0] * (W.ldpe >> 4) + strip] = h0;
                    }
                    if (r0 + 1 < m && !(A.dbg & 4)) {
                        signed char* p1 = bp + (size_t)s_mp[r0 + 1] * W.ldpe + cb;
                        p1[0] = (signed char)max(-127, min(127, __float2int_rn(acc[g8][1] * i1)));
                        p1[8] = (signed char)max(-127, min(127, __float2int_rn(acc[g8][3] * i1)));
                        if (gl == 0) A.psc[(size_t)s_mp[r0 + 1] * (W.ldpe >> 4) + strip] = h1;
                    }
                } else if (W.ph) {                      // fp16 plane: every sum rounded to nearest once
                    __half* hp = reinterpret_cast<__half*>(A.pe);
                    if (r0 < m && !(A.dbg & 4)) { __half* p0 = hp + (size_t)s_mp[r0] * W.ldpe + cb; p0[0] = __float2half(acc[g8][0]); p0[8] = __float2half(acc[g8][2]); }
                    if (r0 + 1 < m && !(A.dbg & 4)) { __half* p1 = hp + (size_t)s_mp[r0 + 1] * W.ldpe + cb; p1[0] = __float2half(acc[g8][1]); p1[8] = __float2half(acc[g8][3]); }
                } else {
                    if (r0 < m && !(A.dbg & 4)) { float* p0 = A.pe + (size_t)s_mp[r0] * W.ldpe + cb; p0[0] = acc[g8][0]; p0[8] = acc[g8][2]; }
                    if (r0 + 1 < m && !(A.dbg & 4)) { float* p1 = A.pe + (size_t)s_mp[r0 + 1] * W.ldpe + cb; p1[0] = acc[g8][1]; p1[8] = acc[g8][3]; }
                }
                acc[g8][0] = 0.f; acc[g8][1] = 0.f; acc[g8][2] = 0.f; acc[g8][3] = 0.f;
            }
        }
    }
}

template <int RC, int HAS_EF>
struct moe_big_sh {
    int ucount, u0, e, m, skip, has_d1;
    int mp[MOE_RBMAX];
    int rslot[32];
    int rslot2[32];
};
template <>
struct moe_big_sh<0, 0> {
    int ucount, e, m;
    int mp[MOE_RBMAX];
};

template <int K, int DN, int MG, int RG, int RC = 0, int S2 = 0, int GN_S = 0, int HAS_EF = 0, typename ArgsT>
static __device__ __forceinline__ void moe_big_body(const ArgsT& A, const moe_kp& Pk, int u, int jm) {
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ moe_big_sh<RC, HAS_EF> sh;
    int& s_ucount = sh.ucount;
    int& s_e = sh.e;
    int& s_m = sh.m;
    int (&s_mp)[MOE_RBMAX] = sh.mp;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int arq_gn = 128;
    if constexpr (RC != 0) arq_gn = (GN_S != 0) ? GN_S : A.arq_gn;
    MOE_STAMP(A, 0, tid == 0)
    if (!MG) {
        if (!DN) exl3_griddep_wait();                  // as moe_grp_body: a down CTA waits only before g13
        exl3_griddep_launch();
    }
    if (tid < MOE_RBMAX) {
        if constexpr (HAS_EF != 0) {
            const int2 nu2 = A.ef_part ? *reinterpret_cast<const int2*>(A.nunits) : make_int2(A.nunits[0], 0);
            const int u0 = (A.ef_part && A.fsel == 2) ? nu2.x : 0;
            const int nu = A.ef_part ? (A.fsel == 2 ? nu2.y : nu2.x) : nu2.x;
            int sk = 0;
            if (u >= 0 && u < nu) {
                const int4 un = A.units[u0 + u];
                if (tid < un.z) s_mp[tid] = A.members[un.y + tid];
                if (tid == 0) { s_e = un.x; s_m = un.z; sk = A.ef_part ? 0 : moe_fsel_skip(A, un.x); }
            }
            if (tid == 0) { s_ucount = nu; sh.u0 = u0; sh.skip = sk; if constexpr (RC != 0) sh.has_d1 = 0; }
        } else {
            const int nu = A.nunits[0];
            if (u >= 0 && u < nu) {
                const int4 un = A.units[u];
                if (tid < un.z) s_mp[tid] = A.members[un.y + tid];
                if (tid == 0) { s_e = un.x; s_m = un.z; }
            }
            if (tid == 0) { s_ucount = nu; if constexpr (RC != 0) sh.has_d1 = 0; }
        }
    }
    __syncthreads();
    if constexpr (HAS_EF != 0) {
        if (u < 0 || u >= s_ucount || sh.skip) {
            if (DN && !MG && (s_ucount == 0 || sh.skip) && blockIdx.x == 0) exl3_griddep_wait();
            return;
        }
    } else {
        if (u < 0 || u >= s_ucount) {
            if (DN && !MG && s_ucount == 0 && blockIdx.x == 0) exl3_griddep_wait();
            return;
        }
    }
    MOE_STAMP(A, 2, tid == 0)
#ifdef MOE_PROF
    if (A.prof && tid == 0) A.prof[(size_t)blockIdx.x * 16 + 15] = (unsigned long long)s_m;    // the unit's rows
#endif
    const int m = s_m, G = (m + 7) >> 3;                // row groups
    int uw = u;
    if constexpr (HAS_EF != 0) uw = sh.u0 + u;
    const k31_moe_expert* X = A.tab + s_e;
    const int NTC = Pk.NBC, NP = Pk.ng, KG = Pk.KG, NSL = Pk.NSL, k = Pk.k, n = Pk.n;
    const int nk = k >> 4, nsl = nk >> 3, TB = 32 * K, ntl = n >> 4, ks0 = 0;
    const int NQ = DN ? nk : 8;                         // k steps a row group of an input buffer
    const int tc0 = Pk.nb_first * 8;                    // first strip of this launch (column chunk)
    const int nst_tot = DN ? (Pk.nst > 0 ? Pk.nst : NTC * NP) : ntl;
    const int nb_tot = (nst_tot + 7) >> 3;
    const int nb_pass = NTC >> 3;
    const int rp = Pk.full ? ntl * TB : NTC * TB + 16;
    const int SLB_L0 = KG * rp + 16;
    constexpr int r2_mode = (RC == K31_ARQ_RC_TRELLIS_R2);
    constexpr int d1_slot_rb = moe_arq_rb(RC);
    const int SLB_D1 = (RC != 0) ? (nb_pass * KG * d1_slot_rb) : 0;
    const int SLB_D2 = (RC != 0 && S2 != 0) ? (nb_pass * KG * 256) : 0;
    const int SLB_D1S = (RC != 0 && arq_gn == 1) ? (nb_pass * 256) : 0;
    const int SLB = (RC != 0) ? (SLB_L0 + SLB_D1 + SLB_D2 + SLB_D1S) : SLB_L0;
    const int16_t* T0 = X->tr[jm];
    const int mis0 = (int)((uintptr_t)T0 & 15);
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint64_t* empty = full + NSL;
    uint64_t* go = full + 15;
    uint64_t* xfull = full + 8;                         // xb3 (gate/up, rotation warps; NSL <= 4): [3] ready, [3] read
    uint64_t* xempty = full + 11;
    const int xb3 = !DN && A.rot && A.xb3;
    unsigned char* ring = sm + EXL3_MBAR_B;
    unsigned char* xh0 = ring + NSL * SLB;              // [G][NQ][32 lanes][8 B]
    unsigned char* xh1 = xh0 + G * NQ * 256;            // gate/up: the second slab buffer
    __half* d1s_sm = reinterpret_cast<__half*>(xh0 + (DN ? 1 : (xb3 ? 3 : 2)) * G * NQ * 256);
    __half* d2s_sm = d1s_sm;
    float* red = reinterpret_cast<float*>(ring);        // gate/up, after the walk: [8 rows][n] sums of a row group
    (void)ks0; (void)nb_tot; (void)r2_mode; (void)d1s_sm; (void)d2s_sm;
    if constexpr (RC != 0) {
        const int d1s_per_blk_b = (arq_gn != 1) ? (nsl * (arq_gn == 16 ? 8 : 1)) : 0;
        const int d2s_off_hb = (S2 != 0 && arq_gn != 1) ? ((nb_tot * d1s_per_blk_b + 7) & ~7) : 0;
        d2s_sm = d1s_sm + d2s_off_hb;
        if (tid < nb_tot) {
            const int rv = A.rtab[jm] ? A.rtab[jm][s_e * A.nbr[jm] + (tc0 >> 3) + tid] : -1;
            sh.rslot[tid] = rv;
            if (rv >= 0) sh.has_d1 = 1;
            if constexpr (S2 != 0) {
                const int rv2 = A.rtab2[jm] ? A.rtab2[jm][s_e * A.nbr[jm] + (tc0 >> 3) + tid] : -1;
                sh.rslot2[tid] = rv2;
                if (rv2 >= 0) sh.has_d1 = 1;
            }
        }
    }
    if (tid == 0) {
        for (int s = 0; s < NSL; s++) { exl3_mbar_init(exl3_smem(full + s), 1); exl3_mbar_init(exl3_smem(empty + s), NTC); }
        exl3_mbar_init(exl3_smem(go), NTC + ((!DN && A.rot) ? MOE_NR : 0));
        if (xb3) for (int b = 0; b < 3; b++) { exl3_mbar_init(exl3_smem(xfull + b), MOE_NR); exl3_mbar_init(exl3_smem(xempty + b), NTC); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (warp == NTC) {
        if (lane == 0) {
            const char* g0 = reinterpret_cast<const char*>(T0) - mis0;
            exl3_mbar_wait(exl3_smem(go), 0u);
            const int spp = (nk + KG - 1) / KG;         // ring slots a pass
            int s = 0, pass = 0, kb = 0;
            uint32_t par = 1u;
            for (int i = 0; i < NP * spp; i++) {
                if (i >= NSL) exl3_mbar_wait(exl3_smem(empty + s), par);
                const int rows = min(KG, nk - kb), s_ = s;
                if (++s == NSL) { s = 0; par ^= 1u; }
                if (A.dbg & 2) {
                    exl3_mbar_arrive(exl3_smem(full + s_));
                } else if constexpr (RC == 0) {
                    if (Pk.full) {
                        const uint32_t c0 = (uint32_t)(rows * rp) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), c0);
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                    } else {
                        const int sp_ = min(NTC, nst_tot - pass * NTC);
                        const uint32_t c0 = (uint32_t)(sp_ * TB) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)rows * c0);
                        for (int q = 0; q < rows; q++)
                            exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + tc0 + pass * NTC) * TB, c0,
                                          exl3_smem(full + s_));
                    }
                } else {
                    const int sp_ = Pk.full ? ntl : min(NTC, nst_tot - pass * NTC);
                    const int nb_this = (sp_ + 7) >> 3;
                    const int b_base = (pass * NTC) >> 3;
                    uint32_t d1_bytes = 0u;
                    if (sh.has_d1) {
                        for (int bl = 0; bl < nb_this; bl++) {
                            if (sh.rslot[b_base + bl] >= 0) {
                                const int rb = (r2_mode && (sh.rslot[b_base + bl] & K31_ARQ_SLOT_K2_FLAG)) ? 512 : (RC == K31_ARQ_RC_PAIR_TCQ ? 320 : 256);
                                d1_bytes += (uint32_t)(rows * rb);
                                if (arq_gn == 1) d1_bytes += 256u;
                            }
                            if constexpr (S2 != 0) if (sh.rslot2[b_base + bl] >= 0) d1_bytes += (uint32_t)(rows * 256);
                        }
                    }
                    if (Pk.full) {
                        const uint32_t c0 = (uint32_t)(rows * rp) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), c0 + d1_bytes);
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                    } else {
                        const uint32_t c0 = (uint32_t)(sp_ * TB) + (mis0 ? 16u : 0u);
                        exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)rows * c0 + d1_bytes);
                        for (int q = 0; q < rows; q++)
                            exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + tc0 + pass * NTC) * TB, c0,
                                          exl3_smem(full + s_));
                    }
                    if (d1_bytes > 0u) {
                        const int kg_slab = kb >> 3;
                        for (int bl = 0; bl < nb_this; bl++) {
                            const int rv = sh.rslot[b_base + bl];
                            if (rv >= 0) {
                                const int is_ext = (rv & K31_ARQ_EXT_FLAG) != 0;
                                const int rs = r2_mode ? (rv & K31_ARQ_EXT_SLOT_MASK) : (rv & ~K31_ARQ_EXT_FLAG);
                                const int rb = (r2_mode && (rv & K31_ARQ_SLOT_K2_FLAG)) ? 512 : (RC == K31_ARQ_RC_PAIR_TCQ ? 320 : 256);
                                const uint32_t* dp_b = is_ext ? A.d1_ext[jm] : A.d1_pool[jm];
                                const char* d1p = reinterpret_cast<const char*>(dp_b + (size_t)rs * (size_t)A.slot_words[jm]) + (size_t)kb * rb;
                                exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + bl * KG * d1_slot_rb), d1p, (uint32_t)(rows * rb), exl3_smem(full + s_));
                                if (arq_gn == 1) {
                                    const __half* sp_b = is_ext ? A.d1s_ext[jm] : A.d1s_pool[jm];
                                    const char* dsp = reinterpret_cast<const char*>(sp_b + (size_t)rs * (size_t)A.scale_stride[jm] + (size_t)kg_slab * 128);
                                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + SLB_D1 + SLB_D2 + bl * 256), dsp, 256u, exl3_smem(full + s_));
                                }
                            }
                            if constexpr (S2 != 0) {
                                const int rs2 = sh.rslot2[b_base + bl];
                                if (rs2 >= 0) {
                                    const char* d2p = reinterpret_cast<const char*>(A.d1_pool[jm] + (size_t)rs2 * (size_t)A.slot_words[jm]) + (size_t)kb * 256;
                                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + SLB_L0 + SLB_D1 + bl * KG * 256), d2p, (uint32_t)(rows * 256), exl3_smem(full + s_));
                                }
                            }
                        }
                    }
                }
                kb += KG;
                if (kb >= nk) { kb = 0; pass++; }
            }
        }
        return;
    }
    const int rotw = !DN && A.rot;                      // gate/up: the rotation warps make the mma operands
    const int norot = (A.dbg & 8) || rotw;              // the consumers do no input rotation
    const int NBAR = (NTC + (rotw ? MOE_NR : 0)) * 32;  // threads at the slab barriers
    if (!DN && warp > NTC) {
        const int g = lane >> 2, t = lane & 3, j0 = warp - NTC - 1;
        const uint32_t m0 = ((__popc((2 * t) & g) & 1) ? 0x8000u : 0u) | ((__popc((2 * t + 1) & g) & 1) ? 0x80000000u : 0u);
        const int nh = 2 * ((G + 1) >> 1);              // half jobs a slab
        const uint32_t* su = reinterpret_cast<const uint32_t*>(X->suh[jm]);
        const char* xbase = A.x16 ? reinterpret_cast<const char*>(A.x16) : reinterpret_cast<const char*>(A.lat);
#define MOE_XROW(r_) ((A.dbg & 32) ? 0 : s_mp[r_] / MOE_TOPK)      /* probe 32: every member reads row 0 (no gather traffic) */
#define MOE_X16_PF(sl_)                                                                                                \
        if (t < 2 && (sl_) < nsl && !(A.dbg & 8))                                                                      \
            for (int hj = j0; hj < nh; hj += MOE_NR)                                                                   \
                if (!(hj & 1)) {                                                                                       \
                    const int ra = (hj >> 1) * 16 + g, rb_ = ra + 8;                                                   \
                    if (ra < m) asm volatile("prefetch.global.L2 [%0];" :: "l"(xbase + ((size_t)MOE_XROW(ra) * k + (sl_) * 128 + 64 * t) * 2) : "memory"); \
                    if (rb_ < m) asm volatile("prefetch.global.L2 [%0];" :: "l"(xbase + ((size_t)MOE_XROW(rb_) * k + (sl_) * 128 + 64 * t) * 2) : "memory"); \
                }
        MOE_X16_PF(0)
        MOE_X16_PF(1)
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
        const int xbs = G * NQ * 256;
        for (int sl = 0; sl <= nsl; sl++) {             // slab sl -> xh0 / xh1 while the consumers walk slab sl - 1
            if (xb3 && sl == nsl) break;                // (xb3: no closing barrier)
            MOE_X16_PF(sl + 2)
            if (xb3 && sl >= 3) exl3_mbar_wait(exl3_smem(xempty + sl % 3), (uint32_t)(((sl / 3) - 1) & 1));   // slab sl - 3 read by all
            if (sl < nsl && !(A.dbg & 8)) {
                unsigned char* buf = xb3 ? xh0 + (sl % 3) * xbs : (sl & 1) ? xh1 : xh0;
                for (int hj = j0; hj < nh; hj += MOE_NR) {
                    const int jp = hj >> 1, h = hj & 1, ga = 2 * jp, gb = ga + 1;
                    const int ra = ga * 8 + g, rb_ = gb * 8 + g;
                    const char* xa = xbase + ((size_t)MOE_XROW(ra < m ? ra : 0) * k + sl * 128) * 2;
                    const char* xb = xbase + ((size_t)MOE_XROW(rb_ < m ? rb_ : 0) * k + sl * 128) * 2;
                    const uint32_t ka = ra < m ? 0xffffffffu : 0u, kb = rb_ < m ? 0xffffffffu : 0u;
                    const uint32_t m1 = h ? m0 ^ 0x80008000u : m0;
                    const uint32_t* sp0 = su + sl * 64 + t;
                    float D[8][4];
                    if (A.x16) {
#pragma unroll
                        for (int ko = 0; ko < 8; ko++) {
                            const unsigned long long ea = __ldg(reinterpret_cast<const unsigned long long*>(xa + (ko * 4 + t) * 8));
                            const unsigned long long eb = __ldg(reinterpret_cast<const unsigned long long*>(xb + (ko * 4 + t) * 8));
                            const uint32_t aw[4] = {(uint32_t)ea & ka, (uint32_t)eb & kb, (uint32_t)(ea >> 32) & ka, (uint32_t)(eb >> 32) & kb};
                            D[ko][0] = 0.f; D[ko][1] = 0.f; D[ko][2] = 0.f; D[ko][3] = 0.f;
                            exl3_mma(D[ko], aw, __ldg(sp0 + ko * 8) ^ m0, __ldg(sp0 + ko * 8 + 4) ^ m1);
                        }
                    } else {
#pragma unroll
                        for (int ko = 0; ko < 8; ko++) {
                            const uint32_t* qa = reinterpret_cast<const uint32_t*>(xa + (ko * 16 + 2 * t) * 2);
                            const uint32_t* qb = reinterpret_cast<const uint32_t*>(xb + (ko * 16 + 2 * t) * 2);
                            const float2 fa0 = exl3_b2f2(__ldg(qa)), fa1 = exl3_b2f2(__ldg(qa + 4));
                            const float2 fb0 = exl3_b2f2(__ldg(qb)), fb1 = exl3_b2f2(__ldg(qb + 4));
                            const uint32_t aw[4] = {exl3_f2h2(fa0.x, fa0.y) & ka, exl3_f2h2(fb0.x, fb0.y) & kb,
                                                    exl3_f2h2(fa1.x, fa1.y) & ka, exl3_f2h2(fb1.x, fb1.y) & kb};
                            D[ko][0] = 0.f; D[ko][1] = 0.f; D[ko][2] = 0.f; D[ko][3] = 0.f;
                            exl3_mma(D[ko], aw, __ldg(sp0 + ko * 8) ^ m0, __ldg(sp0 + ko * 8 + 4) ^ m1);
                        }
                    }
#pragma unroll
                    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
                        for (int ko = 0; ko < 8; ko++)
                            if (!(ko & st)) {
#pragma unroll
                                for (int q = 0; q < 4; q++) { const float x_ = D[ko][q], y_ = D[ko + st][q]; D[ko][q] = x_ + y_; D[ko + st][q] = x_ - y_; }
                            }
#pragma unroll
                    for (int io = 0; io < 8; io++) {
                        *reinterpret_cast<uint32_t*>(buf + ((ga * NQ + io) * 32 + lane) * 8 + 4 * h) = exl3_f2h2(D[io][0] * EXL3_HS, D[io][1] * EXL3_HS);
                        if (gb < G) *reinterpret_cast<uint32_t*>(buf + ((gb * NQ + io) * 32 + lane) * 8 + 4 * h) = exl3_f2h2(D[io][2] * EXL3_HS, D[io][3] * EXL3_HS);
                    }
                }
            }
            if (xb3) { __syncwarp(); if (lane == 0) exl3_mbar_arrive(exl3_smem(xfull + sl % 3)); }   // slab sl ready
            else exl3_bar_cons(NBAR);                   // the consumers' barriers: before the walk, then one a slab
        }
#undef MOE_X16_PF
#undef MOE_XROW
        return;
    }
    // ---------------- consumers. Zero operands for the rows that pad the last group
    if (!rotw) {
        const int mrem = m - (G - 1) * 8, nb_ = DN ? 1 : 2;
        for (int j = tid; j < nb_ * NQ * 32; j += NTC * 32) {
            const int bq = j >> 5, L = j & 31;
            if ((L >> 2) >= mrem) *reinterpret_cast<uint2*>((bq >= NQ ? xh1 : xh0) + (((G - 1) * NQ + (bq >= NQ ? bq - NQ : bq)) * 32 + L) * 8) = make_uint2(0u, 0u);
        }
    }
    const int NBK = n >> 7;
    uint2 svq = make_uint2(0u, 0u);
    if (!DN) {
        if (tid == 0) {
            const char* su = reinterpret_cast<const char*>(X->suh[jm]);
            const int ua = (int)((uintptr_t)su & 15);
            exl3_prefetch_l2(su - ua, (uint32_t)((k * 2 + ua) & ~15));
        }
        if ((lane & 15) == 0 && !norot)
            for (int r = warp; r < m; r += NTC)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(A.lat + (size_t)(s_mp[r] / MOE_TOPK) * k + 128 + 4 * lane) : "memory");
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(X->svh[jm] + (warp % NBK) * 128 + 4 * lane);
        svq.x = __ldg(p1); svq.y = __ldg(p1 + 1);
    }
    const int njob = DN ? m * nsl : m;
    if constexpr (RC != 0) {
        if (sh.has_d1 && arq_gn != 1) {
            const int per_blk = nsl * (arq_gn == 16 ? 8 : 1);
            const int tot_d1s = nb_tot * per_blk;
            for (int idx = tid; idx < tot_d1s; idx += NTC * 32) {
                const int b = idx / per_blk, off = idx - b * per_blk;
                const int rv = sh.rslot[b];
                const int is_ext = (rv >= 0 && (rv & K31_ARQ_EXT_FLAG) != 0);
                const int rs = (rv >= 0) ? (r2_mode ? (rv & K31_ARQ_EXT_SLOT_MASK) : (rv & ~K31_ARQ_EXT_FLAG)) : -1;
                const __half* sp_b = is_ext ? A.d1s_ext[jm] : A.d1s_pool[jm];
                d1s_sm[idx] = (rs >= 0 && sp_b) ? __ldg(sp_b + (size_t)rs * (size_t)A.scale_stride[jm] + off) : __float2half(0.f);
                if constexpr (S2 != 0) {
                    const int rs2 = sh.rslot2[b];
                    d2s_sm[idx] = (rs2 >= 0) ? __ldg(A.d1s_pool[jm] + (size_t)rs2 * (size_t)A.scale_stride[jm] + off) : __float2half(0.f);
                }
            }
            if (xb3) exl3_bar_cons(NTC * 32);
        }
    }
    {
        uint2 jq[MOE_J][3];
#pragma unroll
        for (int j = 0; j < MOE_J; j++) {
            const int p = warp + j * NTC;
            if (p < njob && !norot) {
                const int r = DN ? p / nsl : p, sb = DN ? p - r * nsl : 0;
                if (DN) MOE_ROT_LDS(sb, jq[j]) else MOE_ROT_LD(r, sb, jq[j])
            }
        }
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
        if (DN) {
            if (MG) {
                if (tid == 0) { while (atomicAdd(const_cast<int*>(&A.units[uw].w), 0) < 2) { } }
                exl3_bar_cons(NTC * 32);
            } else exl3_griddep_wait();
#pragma unroll
            for (int j = 0; j < MOE_J; j++) {
                const int p = warp + j * NTC;
                if (p < njob && !norot) { const int r = p / nsl, sb = p - r * nsl; MOE_ROT_LDG(r, sb, jq[j]) }
            }
        }
#pragma unroll
        for (int j = 0; j < MOE_J; j++) {
            const int p = warp + j * NTC;
            if (p < njob && !norot) { const int r = DN ? p / nsl : p, sb = DN ? p - r * nsl : 0; MOE_ROT_F(r, jq[j], xh0, sb * 8) }
        }
    }
    for (int p = warp + MOE_J * NTC; p < njob && !norot; p += NTC) {
        const int r = DN ? p / nsl : p, sb = DN ? p - r * nsl : 0;
        uint2 q1[3];
        MOE_ROT_LD(r, sb, q1)
        MOE_ROT_F(r, q1, xh0, sb * 8)
    }
    if (!xb3) exl3_bar_cons(NBAR);                      // (xb3: the walk waits for each slab's mbarrier)
    MOE_STAMP(A, 4, tid == 0)

    // ---------------- the walk (specialized by the number of row groups)
    float acc[MOE_RG][4];
#pragma unroll
    for (int g8 = 0; g8 < RG; g8++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[g8][q] = 0.f;
    typename moe_bw_sel<RC>::type W;
    W.X = X; W.mp = s_mp; W.full = full; W.empty = empty; W.ring = ring; W.xh0 = xh0; W.xh1 = xh1;
    W.m = m; W.jm = jm; W.NTC = NTC; W.NP = NP; W.NSL = NSL; W.SLB = SLB;
    W.rp = rp; W.toff = mis0 + warp * TB; W.nsl = nsl; W.NQ = NQ; W.k = k;
    W.ldpe = Pk.ldpe; W.ph = A.ph; W.nbar = NBAR; W.norot = norot;
    W.xfull = xfull; W.xempty = xempty; W.xb3 = xb3; W.xbs = G * NQ * 256;
    W.nst = Pk.nst > 0 ? Pk.nst : NTC * NP;
    if constexpr (RC != 0) {
        W.s_rslot = sh.rslot; W.s_rslot2 = sh.rslot2; W.d1s_sm = d1s_sm; W.d2s_sm = d2s_sm;
        W.SLB_L0 = SLB_L0; W.SLB_D1 = SLB_D1; W.SLB_D2 = SLB_D2;
        W.e = s_e; W.tc0 = tc0;
    }
#define MOE_WALK(GN_)                                                                                                  \
    if constexpr (RG > 8 && DN != 0) {                                                                                 \
        if (KG != 8) moe_big_walk<K, 1, GN_, 4, RC, S2, GN_S>(A, W, acc);                                              \
        else moe_big_walk<K, 1, GN_, 8, RC, S2, GN_S>(A, W, acc);                                                      \
    } else if constexpr (DN == 0 && RC == 0) {                                                                         \
        if (KG == 8) moe_big_walk<K, 0, GN_, 8, 0, 0, 0>(A, W, acc); /* K31_MOE_KGB=8 (non-ARQ) */                     \
        else moe_big_walk<K, 0, GN_, 4, 0, 0, 0>(A, W, acc);                                                           \
    } else {                                                                                                           \
        moe_big_walk<K, DN, GN_, (DN ? 8 : 4), RC, S2, GN_S>(A, W, acc);                                               \
    }
    if (RG <= 8 || G <= 8) {
        switch (G) {
            case 1: MOE_WALK(1) break;
            case 2: MOE_WALK(2) break;
            case 3: MOE_WALK(3) break;
            case 4: MOE_WALK(4) break;
            case 5: MOE_WALK(5) break;
            case 6: MOE_WALK(6) break;
            case 7: MOE_WALK(7) break;
            default: MOE_WALK(8) break;
        }
    } else {
        switch (G) {
            case 9: MOE_WALK(9) break;
            case 10: MOE_WALK(10) break;
            case 11: MOE_WALK(11) break;
            case 12: MOE_WALK(12) break;
            case 13: MOE_WALK(13) break;
            default: MOE_WALK(14) break;
        }
    }
#undef MOE_WALK
    MOE_STAMP(A, 6, tid == 0)
    if (DN) return;
    // ---------------- gate/up: a row group at a time through SMEM ([8 rows][n], the ring is free): rotate, * svh, bf16
    const int gl = lane >> 2, t = lane & 3;
    exl3_bar_cons(NTC * 32);
#pragma unroll
    for (int g8 = 0; g8 < RG; g8++) {
        if (g8 < G && !(A.dbg & 16)) {
            float* r0 = red + (2 * t) * n + warp * 16 + gl;
            r0[0] = acc[g8][0]; r0[n] = acc[g8][1]; r0[8] = acc[g8][2]; r0[n + 8] = acc[g8][3];
            exl3_bar_cons(NTC * 32);
            for (int j = warp; j < 8 * NBK; j += NTC) {
                const int row8 = j / NBK, nb = j - row8 * NBK, r = g8 * 8 + row8;
                if (r < m) {
                    const float4 uq = *reinterpret_cast<const float4*>(red + row8 * n + nb * 128 + 4 * lane);
                    float vv[4] = {uq.x, uq.y, uq.z, uq.w};
                    uint2 sv = svq;
                    if (j != warp) {
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(X->svh[jm] + nb * 128 + 4 * lane);
                        sv.x = __ldg(p1); sv.y = __ldg(p1 + 1);
                    }
                    moe_epi(A, jm, s_mp[r], nb * 128 + 4 * lane, vv, sv, lane);
                }
            }
            exl3_bar_cons(NTC * 32);
        }
    }
    if (MG) {                                           // g13 of this (unit, matrix) is complete and visible: count it
        __threadfence();
        exl3_bar_cons(NTC * 32);
        if (tid == 0) atomicAdd(const_cast<int*>(&A.units[uw].w), 1);
    }
    MOE_STAMP(A, 10, tid == 0)
}

// ------------------------------------------------------------------------------------------------ route / reduce / combine
// The GPU keeps the translations of 8192..16384 2-MiB pages and a miss costs 2-3.5 us (the walk; many at once queue up
// to ~10 us; once done every SM knows the page; a prefetch starts the walk too: tests/exl3/lat_probe.cu). A decode step
// goes through ~100 GB of weights, so the pages of a routed expert are always misses. moe_touch asks for one line of the
// first and of the last page of each of an expert's three trellises as soon as the routing is known, so that the walks run
// while the unit lists are built and the CTAs start; vec: also the scale vectors (suh / svh) -> L2.
static __device__ __forceinline__ void moe_touch(const k31_moe_expert* X, int tb13, int tb2, int d, int i, int vec) {
    if (moe_ent_mx(X)) { tb13 = tb2 = (d >> 5) * (i >> 4) * 272; vec = 0; }
    // the expert's 9 tensors usually lie together (1 MB of one file): one line a 2-MiB page of their span; else two a trellis
    uintptr_t lo = ~(uintptr_t)0, hi = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const uintptr_t t = (uintptr_t)X->tr[j], u = (uintptr_t)X->suh[j], v = (uintptr_t)X->svh[j];
        const uintptr_t te = t + (j < 2 ? tb13 : tb2) - 64, ue = u + (j < 2 ? d : i) * 2 - 2, ve = v + (j < 2 ? i : d) * 2 - 2;
        lo = min(lo, min(t, min(u, v)));
        hi = max(hi, max(te, max(ue, ve)));
    }
    if (hi - lo <= ((uintptr_t)8 << 20)) {
        for (uintptr_t a = lo; a < hi; a += (uintptr_t)2 << 20) asm volatile("prefetch.global.L2 [%0];" :: "l"(a) : "memory");
        asm volatile("prefetch.global.L2 [%0];" :: "l"(hi) : "memory");
    } else {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const char* t = reinterpret_cast<const char*>(X->tr[j]);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t) : "memory");
            asm volatile("prefetch.global.L2 [%0];" :: "l"(t + (j < 2 ? tb13 : tb2) - 64) : "memory");
        }
    }
    if (vec) {
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const char* u = reinterpret_cast<const char*>(X->suh[j]);
            const char* v = reinterpret_cast<const char*>(X->svh[j]);
            const int ub = (j < 2 ? d : i) * 2, vb = (j < 2 ? i : d) * 2;
            const int ua = (int)((uintptr_t)u & 15), va = (int)((uintptr_t)v & 15);
            exl3_prefetch_l2(u - ua, (uint32_t)((ub + ua) & ~15));
            exl3_prefetch_l2(v - va, (uint32_t)((vb + va) & ~15));
        }
    }
}
// (ARQ GB10 opt) TLB page-walk + L2 scale prefetch descriptor for routed experts' resident D1/R2 pool slots.
struct moe_arq_ext_entry {
    const k31_moe_expert* key;
    const uint32_t* gu_d1;
    const __half*   gu_d1s;
    const uint32_t* dn_d1;
    const __half*   dn_d1s;
};
static moe_arq_ext_entry g_moe_arq_ext[256] = {};
static pthread_mutex_t g_moe_arq_ext_mu = PTHREAD_MUTEX_INITIALIZER;

extern "C" void k31_moe_set_arq_ext_pool(const k31_moe_layer* L, const uint32_t* gu_d1, const __half* gu_d1s,
                                         const uint32_t* dn_d1, const __half* dn_d1s) {
    if (!L || !L->experts) return;
    pthread_mutex_lock(&g_moe_arq_ext_mu);
    int free_i = -1;
    for (int i = 0; i < 256; i++) {
        if (g_moe_arq_ext[i].key == L->experts) {
            g_moe_arq_ext[i] = {gu_d1 ? L->experts : nullptr, gu_d1, gu_d1s, dn_d1, dn_d1s};
            pthread_mutex_unlock(&g_moe_arq_ext_mu);
            return;
        }
        if (free_i < 0 && !g_moe_arq_ext[i].key) free_i = i;
    }
    if (free_i >= 0 && gu_d1) g_moe_arq_ext[free_i] = {L->experts, gu_d1, gu_d1s, dn_d1, dn_d1s};
    pthread_mutex_unlock(&g_moe_arq_ext_mu);
}
static void moe_lookup_arq_ext(const k31_moe_layer* L, const uint32_t* d1_out[3], const __half* d1s_out[3]) {
    d1_out[0] = d1_out[1] = d1_out[2] = nullptr;
    d1s_out[0] = d1s_out[1] = d1s_out[2] = nullptr;
    if (!L || !L->experts) return;
    for (int i = 0; i < 256; i++) {
        if (g_moe_arq_ext[i].key == L->experts) {
            d1_out[0] = d1_out[1] = g_moe_arq_ext[i].gu_d1;
            d1_out[2] = g_moe_arq_ext[i].dn_d1;
            d1s_out[0] = d1s_out[1] = g_moe_arq_ext[i].gu_d1s;
            d1s_out[2] = g_moe_arq_ext[i].dn_d1s;
            return;
        }
    }
}

typedef struct {
    int rc;
    int nbr[3];
    const int32_t* rtab[3];
    const int32_t* rtab2[3];
    const uint32_t* d1_pool[3];
    const __half* d1s_pool[3];
    const uint32_t* d1_ext[3];
    const __half* d1s_ext[3];
    int slot_words[3];
    int scale_stride[3];
} moe_arq_touch;
static void moe_fill_arq_touch(const k31_moe_layer* L, moe_arq_touch* q) {
    memset(q, 0, sizeof *q);
    if (!L || (L->K != 2 && L->K != 3) || L->arq.rc == K31_ARQ_RC_NONE) return;
    q->rc = L->arq.rc;
    q->nbr[0] = q->nbr[1] = L->arq.nbr_gu; q->nbr[2] = L->arq.nbr_dn;
    for (int j = 0; j < 3; j++) { q->rtab[j] = L->arq.rtab[j]; q->rtab2[j] = L->arq.rtab2[j]; }
    q->d1_pool[0] = q->d1_pool[1] = L->arq.gu_pool.d1;   q->d1_pool[2] = L->arq.dn_pool.d1;
    q->d1s_pool[0] = q->d1s_pool[1] = L->arq.gu_pool.d1s; q->d1s_pool[2] = L->arq.dn_pool.d1s;
    moe_lookup_arq_ext(L, q->d1_ext, q->d1s_ext);
    q->slot_words[0] = q->slot_words[1] = L->arq.gu_pool.slot_words;     q->slot_words[2] = L->arq.dn_pool.slot_words;
    q->scale_stride[0] = q->scale_stride[1] = L->arq.gu_pool.scale_stride_h; q->scale_stride[2] = L->arq.dn_pool.scale_stride_h;
}
static __device__ __forceinline__ void moe_touch_arq(const moe_arq_touch& Q, int e, int vec) {
    if (Q.rc == K31_ARQ_RC_NONE) return;
    const int r2_mode = (Q.rc == K31_ARQ_RC_TRELLIS_R2);
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const int32_t* rt = Q.rtab[j];
        if (!rt || Q.slot_words[j] <= 0) continue;
        const int nb = Q.nbr[j];
        const int base = e * nb;
        const int rv0 = __ldg(rt + base);
        const int rv1 = (nb > 1) ? __ldg(rt + base + nb - 1) : rv0;
        if (rv0 < 0 && rv1 < 0) continue;
        const size_t sw_b = (size_t)Q.slot_words[j] * 4;
        const int r0 = (rv0 >= 0) ? rv0 : rv1;
        const int r1 = (rv1 >= 0) ? rv1 : rv0;
        const int ext0 = (r0 & K31_ARQ_EXT_FLAG) != 0;
        const uint32_t* dp = ext0 ? Q.d1_ext[j] : Q.d1_pool[j];
        const __half* sp = ext0 ? Q.d1s_ext[j] : Q.d1s_pool[j];
        if (!dp) continue;
        const int rs0 = r2_mode ? (r0 & K31_ARQ_EXT_SLOT_MASK) : (r0 & ~K31_ARQ_EXT_FLAG);
        const int rs1 = r2_mode ? (r1 & K31_ARQ_EXT_SLOT_MASK) : (r1 & ~K31_ARQ_EXT_FLAG);
        const size_t m1 = (r2_mode && (r1 & K31_ARQ_SLOT_K2_FLAG)) ? 2u : 1u;
        const uintptr_t p0 = (uintptr_t)dp + (size_t)rs0 * sw_b;
        const uintptr_t p1 = (uintptr_t)dp + (size_t)rs1 * sw_b + m1 * sw_b - 64;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p0) : "memory");
        if ((p0 >> 21) != (p1 >> 21)) asm volatile("prefetch.global.L2 [%0];" :: "l"(p1) : "memory");
        if (vec && sp && Q.scale_stride[j] > 0) {
            const size_t ss_b = (size_t)Q.scale_stride[j] * 2;
            const uintptr_t s0 = (uintptr_t)sp + (size_t)min(rs0, rs1) * ss_b;
            const uintptr_t s1 = (uintptr_t)sp + (size_t)(max(rs0, rs1) + 1) * ss_b;
            const uintptr_t sa = s0 & ~(uintptr_t)15;
            const size_t len = (s1 - sa) & ~(size_t)15u;
            if (len > 0 && len <= 65536u) exl3_prefetch_l2((const void*)sa, (uint32_t)len);
            else asm volatile("prefetch.global.L2 [%0];" :: "l"(s0) : "memory");
        }
        const int32_t* rt2 = Q.rtab2[j];
        if (rt2) {
            const int q0 = __ldg(rt2 + base);
            const int q1 = (nb > 1) ? __ldg(rt2 + base + nb - 1) : q0;
            if (q0 >= 0 || q1 >= 0) {
                const int qs0 = (q0 >= 0) ? q0 : q1, qs1 = (q1 >= 0) ? q1 : q0;
                const uintptr_t qp0 = (uintptr_t)dp + (size_t)qs0 * sw_b;
                const uintptr_t qp1 = (uintptr_t)dp + (size_t)qs1 * sw_b + sw_b - 64;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(qp0) : "memory");
                if ((qp0 >> 21) != (qp1 >> 21)) asm volatile("prefetch.global.L2 [%0];" :: "l"(qp1) : "memory");
            }
        }
    }
}
// k31_moe_prefetch: moe_touch for every expert in ridx (one CTA; empty slots, ridx < 0, touch nothing)
__global__ void __launch_bounds__(MOE_RT) moe_k_touch(const int32_t* __restrict__ ridx, int P, int E, const k31_moe_expert* __restrict__ tab,
                                                      int tb13, int tb2, int d, int i, int vec) {
    __shared__ uint32_t bm[(K31_E + 31) / 32];
    const int tid = threadIdx.x;
    exl3_griddep_wait();
    for (int w = tid; w < (E + 31) / 32; w += MOE_RT) bm[w] = 0u;
    __syncthreads();
    for (int p = tid; p < P; p += MOE_RT) { const int e = ridx[p]; if (e >= 0) atomicOr(&bm[e >> 5], 1u << (e & 31)); }
    __syncthreads();
    if (tid < E && ((bm[tid >> 5] >> (tid & 31)) & 1u)) moe_touch(tab + tid, tb13, tb2, d, i, vec);
    exl3_griddep_launch();
}
__global__ void __launch_bounds__(MOE_RT) moe_k_touch_arq(const int32_t* __restrict__ ridx, int P, int E, const k31_moe_expert* __restrict__ tab,
                                                          int tb13, int tb2, int d, int i, int vec, const __grid_constant__ moe_arq_touch aq) {
    __shared__ uint32_t bm[(K31_E + 31) / 32];
    const int tid = threadIdx.x;
    exl3_griddep_wait();
    for (int w = tid; w < (E + 31) / 32; w += MOE_RT) bm[w] = 0u;
    __syncthreads();
    for (int p = tid; p < P; p += MOE_RT) { const int e = ridx[p]; if (e >= 0) atomicOr(&bm[e >> 5], 1u << (e & 31)); }
    __syncthreads();
    if (tid < E && ((bm[tid >> 5] >> (tid & 31)) & 1u)) {
        moe_touch(tab + tid, tb13, tb2, d, i, vec);
        moe_touch_arq(aq, tid, vec);
    }
    exl3_griddep_launch();
}

// One CTA: per-expert counts, units of <= ru members, member lists grouped by expert. Member order inside an expert
// comes from atomics (it cannot change any result bit, see the file comment). Empty slots (ridx < 0) are no members:
// the lists hold the valid pairs only (nunits may be 0).
// bal (prefill strip kernels): an expert with more than ru members is cut into its ceil(c / ru) units evenly (in row
// groups of 8) instead of full units + a remainder: the remainder's CTA would decode the whole trellis for a few rows
// while the full units are bound by their mma count.
// ws ints: [E] counts / cursors scratch in SMEM only; units [umax] int4; nunits [1]; members [P].
// Blocks 1.. (prefill with A.rot): x16[row][d / 4] = the latents as fp16, 4 a lane in the order of an mma fragment
// (k = 16 q + 2 t, + 1, + 8, + 9 for lane 4 q + t of a slab): the operands of the rotation warps (moe_big_body).
// the tables whose routed experts the route touches (k31_moe_experts_multi_dec: the n slices)
typedef struct { const k31_moe_expert* tab[K31_MOE_MULTI_MAX]; int n; } moe_tabs;
typedef struct { const k31_moe_expert* tab[K31_MOE_MULTI_MAX]; moe_arq_touch arq[K31_MOE_MULTI_MAX]; int n; } moe_tabs_arq;
static __device__ __forceinline__ void moe_route_body(const int32_t* __restrict__ ridx, int P, int E, int ru, int bal, int4* __restrict__ units,
                                                      int* __restrict__ nunits, int32_t* __restrict__ members,
                                                      const k31_moe_expert* __restrict__ tab, int tb13, int tb2, int d, int i, int vec,
                                                      const __nv_bfloat16* __restrict__ lat, uint2* __restrict__ x16, int M, int touch,
                                                      const moe_arq_touch* aq = 0, const uint8_t* __restrict__ exp_fmt = 0) {
    __shared__ int cnt[K31_E], off[K31_E], cur[K31_E];
    __shared__ int wsum[3][MOE_RT / 32], s_nu0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int bal_on = bal & 1, mix_on = (bal >> 1) & 1, ef_on = (bal >> 2) & 1;
    exl3_griddep_wait();
    if (blockIdx.x) {
        const int nslk = d >> 7, njob = M * nslk, nw = (gridDim.x - 1) * (MOE_RT / 32);
        for (int j = (blockIdx.x - 1) * (MOE_RT / 32) + warp; j < njob; j += nw) {
            const int row = j / nslk, sl = j - row * nslk;
            const uint32_t* src = reinterpret_cast<const uint32_t*>(lat + (size_t)row * d + sl * 128 + (lane >> 2) * 16 + 2 * (lane & 3));
            const float2 a = exl3_b2f2(__ldg(src)), b = exl3_b2f2(__ldg(src + 4));
            x16[(size_t)row * (d >> 2) + sl * 32 + lane] = make_uint2(exl3_f2h2(a.x, a.y), exl3_f2h2(b.x, b.y));
        }
        exl3_griddep_launch();
        return;
    }
    for (int e = tid; e < E; e += MOE_RT) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int p = tid; p < P; p += MOE_RT) { const int e = ridx[p]; if (e >= 0) atomicAdd(&cnt[e], 1); }
    __syncthreads();
    // exclusive scans of counts and of units an expert (one element a thread, E <= 1024); mix_on / ef_on partitions
    // Hot [0..nu0) and Cold [nu0..nu0+nu1) contiguously so neither stage skips holes or loses merged lag
    const int c = tid < E ? cnt[tid] : 0, nu = (c + ru - 1) / ru;
    if (c > 0 && touch) {
        moe_touch(tab + tid, tb13, tb2, d, i, vec);       // the page walks of the routed experts start here
        if (aq) moe_touch_arq(*aq, tid, vec);
    }
    int nu0 = nu, nu1 = 0;
    if (nu > 0) {
        if (mix_on) {
            const int xm_ = moe_ent_mx(tab + tid);
            nu0 = xm_ ? 0 : nu;
            nu1 = xm_ ? nu : 0;
        } else if (ef_on && exp_fmt) {
            const int fe = (int)exp_fmt[tid];
            nu0 = (fe == 0) ? nu : 0;
            nu1 = (fe == 1) ? nu : 0;
        }
    }
    const int xm = (nu1 > 0);
    const int nu_emit = nu0 + nu1;
    int a = c, b0 = nu0, b1 = nu1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int xa = __shfl_up_sync(0xffffffffu, a, o);
        const int xb0 = __shfl_up_sync(0xffffffffu, b0, o);
        const int xb1 = __shfl_up_sync(0xffffffffu, b1, o);
        if (lane >= o) { a += xa; b0 += xb0; b1 += xb1; }
    }
    if (lane == 31) { wsum[0][warp] = a; wsum[1][warp] = b0; wsum[2][warp] = b1; }
    __syncthreads();
    if (warp == 0) {
        int x = wsum[0][lane], y0 = wsum[1][lane], y1 = wsum[2][lane];
        const int x0 = x, y0_ = y0, y1_ = y1;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int xx = __shfl_up_sync(0xffffffffu, x, o);
            const int yy0 = __shfl_up_sync(0xffffffffu, y0, o);
            const int yy1 = __shfl_up_sync(0xffffffffu, y1, o);
            if (lane >= o) { x += xx; y0 += yy0; y1 += yy1; }
        }
        wsum[0][lane] = x - x0; wsum[1][lane] = y0 - y0_; wsum[2][lane] = y1 - y1_;
        if (lane == 31) { s_nu0 = y0; nunits[0] = y0; nunits[1] = y1; }
    }
    __syncthreads();
    if (tid < E) {
        const int o0 = wsum[0][warp] + a - c;
        off[tid] = o0;
        const int uo = xm ? (s_nu0 + wsum[2][warp] + b1 - nu1) : (wsum[1][warp] + b0 - nu0);
        const int g = (c + 7) >> 3, gb = nu ? g / nu : 0, gx = g - gb * nu;      // bal: gb (+ 1 for the first gx units) groups a unit
        for (int j = 0; j < nu_emit; j++) {
            const int st = bal_on ? 8 * (j * gb + min(j, gx)) : j * ru;
            const int ln = bal_on ? min(8 * (gb + (j < gx ? 1 : 0)), c - st) : min(ru, c - st);
            units[uo + j] = make_int4(tid, o0 + st, ln, 0);
        }
    }
    __syncthreads();
    for (int p = tid; p < P; p += MOE_RT) {
        const int e = ridx[p];
        if (e >= 0) members[off[e] + atomicAdd(&cur[e], 1)] = p;
    }
    exl3_griddep_launch();
}
__global__ void __launch_bounds__(MOE_RT) moe_k_route(const int32_t* __restrict__ ridx, int P, int E, int ru, int bal, int4* __restrict__ units,
                                                      int* __restrict__ nunits, int32_t* __restrict__ members,
                                                      const k31_moe_expert* __restrict__ tab, int tb13, int tb2, int d, int i, int vec,
                                                      const __nv_bfloat16* __restrict__ lat, uint2* __restrict__ x16, int M,
                                                      const uint8_t* __restrict__ exp_fmt) {
    moe_route_body(ridx, P, E, ru, bal, units, nunits, members, tab, tb13, tb2, d, i, vec, lat, x16, M, 1, 0, exp_fmt);
}
__global__ void __launch_bounds__(MOE_RT) moe_k_route_arq(const int32_t* __restrict__ ridx, int P, int E, int ru, int bal, int4* __restrict__ units,
                                                          int* __restrict__ nunits, int32_t* __restrict__ members,
                                                          const k31_moe_expert* __restrict__ tab, int tb13, int tb2, int d, int i, int vec,
                                                          const __nv_bfloat16* __restrict__ lat, uint2* __restrict__ x16, int M,
                                                          const __grid_constant__ moe_arq_touch aq, const uint8_t* __restrict__ exp_fmt) {
    moe_route_body(ridx, P, E, ru, bal, units, nunits, members, tab, tb13, tb2, d, i, vec, lat, x16, M, 1, &aq, exp_fmt);
}
__global__ void __launch_bounds__(MOE_RT) moe_k_route_n(const int32_t* __restrict__ ridx, int P, int E, int ru, int bal, int4* __restrict__ units,
                                                        int* __restrict__ nunits, int32_t* __restrict__ members,
                                                        const k31_moe_expert* __restrict__ tab, int tb13, int tb2, int d, int i, int vec,
                                                        const __nv_bfloat16* __restrict__ lat, uint2* __restrict__ x16, int M,
                                                        const __grid_constant__ moe_tabs tt, const uint8_t* __restrict__ exp_fmt) {
    // block 0: the lists (no touches); block 1 + r: the page walks of table r's routed experts, a thread an expert, as
    // each slice's own route did on its own SM (st1 of 20261204-pexload: all of them in block 0's threads made a Pendant's
    // 1-row request 11-33 us slower). Decode only: no x16 blocks
    if (blockIdx.x) {
        __shared__ uint32_t bm[(K31_E + 31) / 32];
        const int tid = threadIdx.x;
        exl3_griddep_wait();
        for (int w = tid; w < (E + 31) / 32; w += MOE_RT) bm[w] = 0u;
        __syncthreads();
        for (int p = tid; p < P; p += MOE_RT) { const int e = ridx[p]; if (e >= 0) atomicOr(&bm[e >> 5], 1u << (e & 31)); }
        __syncthreads();
        if (blockIdx.x <= tt.n && tid < E && ((bm[tid >> 5] >> (tid & 31)) & 1u)) moe_touch(tt.tab[blockIdx.x - 1] + tid, tb13, tb2, d, i, vec);
        exl3_griddep_launch();
        return;
    }
    moe_route_body(ridx, P, E, ru, bal, units, nunits, members, tab, tb13, tb2, d, i, vec, lat, x16, M, 0, 0, exp_fmt);
}
__global__ void __launch_bounds__(MOE_RT) moe_k_route_n_arq(const int32_t* __restrict__ ridx, int P, int E, int ru, int bal, int4* __restrict__ units,
                                                            int* __restrict__ nunits, int32_t* __restrict__ members,
                                                            const k31_moe_expert* __restrict__ tab, int tb13, int tb2, int d, int i, int vec,
                                                            const __nv_bfloat16* __restrict__ lat, uint2* __restrict__ x16, int M,
                                                            const __grid_constant__ moe_tabs_arq tt, const uint8_t* __restrict__ exp_fmt) {
    if (blockIdx.x) {
        __shared__ uint32_t bm[(K31_E + 31) / 32];
        const int tid = threadIdx.x;
        exl3_griddep_wait();
        for (int w = tid; w < (E + 31) / 32; w += MOE_RT) bm[w] = 0u;
        __syncthreads();
        for (int p = tid; p < P; p += MOE_RT) { const int e = ridx[p]; if (e >= 0) atomicOr(&bm[e >> 5], 1u << (e & 31)); }
        __syncthreads();
        if (blockIdx.x <= tt.n && tid < E && ((bm[tid >> 5] >> (tid & 31)) & 1u)) {
            moe_touch(tt.tab[blockIdx.x - 1] + tid, tb13, tb2, d, i, vec);
            moe_touch_arq(tt.arq[blockIdx.x - 1], tid, vec);
        }
        exl3_griddep_launch();
        return;
    }
    moe_route_body(ridx, P, E, ru, bal, units, nunits, members, tab, tb13, tb2, d, i, vec, lat, x16, M, 0, 0, exp_fmt);
}
// set by k31_moe_experts_multi_dec around its route call (the calling thread's launches only)
static thread_local const moe_tabs* moe_rt_tt = 0;
static thread_local const moe_tabs_arq* moe_rt_tt_arq = 0;
static thread_local int moe_pf_reuse_x16 = 0;
static thread_local int moe_pf_n_act = 0;
static thread_local int moe_pf_act_pairs = -1;

// gate/up with k splits: g13[pair][jm] = bf16(H(sum of the splits' partial sums, split order) / sqrt(128) * svh);
// one warp a (pair, matrix, n block), block 256
template <int HAS_EF>
static __device__ __forceinline__ void moe_reduce_body(const float* __restrict__ gp, int S, int n, int P,
                                                       const k31_moe_expert* __restrict__ tab, const int32_t* __restrict__ ridx,
                                                       __nv_bfloat16* __restrict__ g13, int fsel, const uint8_t* __restrict__ exp_fmt) {
    const int lane = threadIdx.x & 31, nbk = n >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= P * 2 * nbk) return;
    const int pj = job / nbk, nb = job - pj * nbk, jm = pj & 1;
    const int e = ridx[pj >> 1];
    // an empty slot has no partials and no g13 row (nothing reads it); its warp still waits, so that this grid cannot
    // complete before gate/up when every slot of the call is empty
    // an MXFP4 expert's pair: its g13 row comes from the MXFP4 gate/up kernel
    if constexpr (HAS_EF != 0) {
        if (e < 0 || (fsel && (exp_fmt ? ((fsel == K31_FSEL_CF8_ANY) ? ((int)exp_fmt[e] < 4 || (int)exp_fmt[e] > 8) : ((int)exp_fmt[e] != (fsel - 1))) : moe_ent_mx(tab + e)))) { exl3_griddep_wait(); return; }
    } else {
        (void)exp_fmt;
        if (e < 0 || (fsel && moe_ent_mx(tab + e))) { exl3_griddep_wait(); return; }
    }
    // the scales first (cold), then the partials (written by the kernel this one waits for)
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[jm] + nb * 128 + 4 * lane);
    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
    const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
    exl3_griddep_wait();
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    const float* src = gp + (size_t)pj * S * n + nb * 128 + 4 * lane;
    for (int q = 0; q < S; q++) {
        const float4 u = *reinterpret_cast<const float4*>(src + (size_t)q * n);
        v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
    }
    exl3_fwht128(v, lane);
    __nv_bfloat16 o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) o[j] = __float2bfloat16(v[j] * EXL3_HS * sv[j]);
    *reinterpret_cast<uint2*>(g13 + (size_t)pj * n + nb * 128 + 4 * lane) = *reinterpret_cast<const uint2*>(o);
    exl3_griddep_launch();
}
__global__ void __launch_bounds__(256) moe_k_reduce(const float* __restrict__ gp, int S, int n, int P,
                                                    const k31_moe_expert* __restrict__ tab, const int32_t* __restrict__ ridx,
                                                    __nv_bfloat16* __restrict__ g13, int fsel) {
    moe_reduce_body<0>(gp, S, n, P, tab, ridx, g13, fsel, 0);
}
__global__ void __launch_bounds__(256) moe_k_reduce_ef(const float* __restrict__ gp, int S, int n, int P,
                                                       const k31_moe_expert* __restrict__ tab, const int32_t* __restrict__ ridx,
                                                       __nv_bfloat16* __restrict__ g13, int fsel, const uint8_t* __restrict__ exp_fmt) {
    moe_reduce_body<1>(gp, S, n, P, tab, ridx, g13, fsel, exp_fmt);
}

// y[m][cols of n block nb] = fma chain from 0 over the slots q = 0..15 (slot order) of rw[m][q] * pe, pe = the down output
// of pair (m, q) = H(its plane sums) / sqrt(128) * svh2 of the pair's expert. One warp a (row, n block), block 256.
// pe: [P][ldpe] rotated-basis sums of the columns [c0, c0 + nc) of d; PH = 1: stored as fp16 (prefill option), else fp32.
// pe / psc are read without __restrict__ (no invariant loads): the down kernel's sums must be read after the PDL wait,
// and only the "memory" clobber of exl3_griddep_wait keeps them there (with restrict-qualified pointers the compiler may
// lift ld.global.nc above it, producing wrong sums at decode M = 8 / 16).
// SK (k31_moe_layer.skip): 1 = slots may be empty (ridx < 0); 0 = every slot valid (an
// empty-slot check in this kernel costs ~2 us at M = 1 and 6 % of the int8-plane prefill combine, see the README).
// MIX: a slot whose expert is MXFP4 (moe_ent_mx) takes its plane row as it is (the MXFP4
// combine's step, moe_mx4.cuh), the others as here; one chain over the 16 slots in slot order, as for one form
static __device__ __forceinline__ void moe_combine_body(int PH, int OB, int SK, const float* pe, const __half* psc, int ldpe, const float* __restrict__ rw,
                                                        const int32_t* __restrict__ ridx, const k31_moe_expert* __restrict__ tab,
                                                        int c0, int nc, int d, int M, float* __restrict__ y, const k31_moe_y16* yb, int m0,
                                                        int MIX = 0) {
    // rows m0 .. m0 + M - 1 (k31_moe_combine16_rows: one segment of the call's rows; else m0 = 0 and M = the call's rows)
    const int lane = threadIdx.x & 31, nbk = nc >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = m0 + job / nbk, col = (job - (m - m0) * nbk) * 128 + 4 * lane;
    // the scales and weights of the 16 slots first (they do not depend on the down kernel), then its sums.
    // SK: an empty slot (warp-uniform: one row a warp) reads nothing (no table entry, scale, weight or plane row): its
    // plane value and scale are +0 and its weight -0, so the chain's step is fma(-0, +0, acc) = acc exactly (also for
    // acc = -0)
    uint2 sq[MOE_TOPK];
    float wq[MOE_TOPK];
    uint32_t vm = 0xffffu;                              // slots with an expert
    uint32_t xm = 0u;                                   // (MIX) slots with an MXFP4 expert (warp-uniform: one row a warp)
    if (!SK) {
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) {
            const k31_moe_expert* X = tab + ridx[m * MOE_TOPK + q];
            if (MIX && moe_ent_mx(X)) { xm |= 1u << q; sq[q] = make_uint2(0u, 0u); }
            else {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(X->svh[2] + c0 + col);
                sq[q] = make_uint2(__ldg(sp), __ldg(sp + 1));
            }
            wq[q] = rw[m * MOE_TOPK + q];
        }
    } else {
        vm = 0u;
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) {
            const int e = ridx[m * MOE_TOPK + q];
            sq[q] = make_uint2(0u, 0u);
            wq[q] = -0.f;
            if (e >= 0) {
                if (MIX && moe_ent_mx(tab + e)) xm |= 1u << q;
                else {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + c0 + col);
                    sq[q] = make_uint2(__ldg(sp), __ldg(sp + 1));
                }
                wq[q] = rw[m * MOE_TOPK + q];
                vm |= 1u << q;
            }
        }
    }
    exl3_griddep_wait();
    float4 pv[MOE_TOPK];
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) {
        if (SK && !((vm >> q) & 1u)) pv[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        else if (PH == 2) {    // int8 plane: 4 values and their strip's scale (4 lanes share it)
            const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
            pv[q] = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                                sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
        } else if (PH) {
            const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            const float2 a = exl3_h2f2(hq.x), b = exl3_h2f2(hq.y);
            pv[q] = make_float4(a.x, a.y, b.x, b.y);
        } else pv[q] = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) {
        if (MIX && ((xm >> q) & 1u)) {                   // an MXFP4 expert: the plane holds its down output (output basis)
            acc[0] = fmaf(wq[q], pv[q].x, acc[0]); acc[1] = fmaf(wq[q], pv[q].y, acc[1]);
            acc[2] = fmaf(wq[q], pv[q].z, acc[2]); acc[3] = fmaf(wq[q], pv[q].w, acc[3]);
            continue;
        }
        float v[4] = {pv[q].x, pv[q].y, pv[q].z, pv[q].w};
        exl3_fwht128(v, lane);
        const float2 s0 = exl3_h2f2(sq[q].x), s1 = exl3_h2f2(sq[q].y);
        const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float pj = v[j] * EXL3_HS * sv[j];     // the pair's down output (fp32), as the host path's w2 produces it
            acc[j] = fmaf(wq[q], pj, acc[j]);
        }
    }
    if (y) {
        float* yo = y + (size_t)m * d + c0 + col;
        yo[0] = acc[0]; yo[1] = acc[1]; yo[2] = acc[2]; yo[3] = acc[3];
    }
    if (OB) {      // bf16 of the same sums (cvt.rn = __float2bfloat16_rn of hk_f32_to_bf16) into the row's segment
        int sg = 0;
#pragma unroll
        for (int q = 1; q < K31_MOE_Y16_MAX; q++) sg += (q < yb->n && m >= yb->row0[q]) ? 1 : 0;
        uint32_t lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(acc[1]), "f"(acc[0]));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(acc[3]), "f"(acc[2]));
        *reinterpret_cast<uint2*>(yb->base[sg] + (size_t)(m - yb->row0[sg]) * d + c0 + col) = make_uint2(lo, hi);
    }
    exl3_griddep_launch();
}
// kernel parameters (all combine kernels): pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y [, yb, m0]
#define MOE_CMB(NAME_, PH_, SK_)                                                                                       \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y) {                                               \
        moe_combine_body(PH_, 0, SK_, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, 0, 0);                            \
    }
MOE_CMB(moe_k_combine, 0, 0)
MOE_CMB(moe_k_combine16, 1, 0)
MOE_CMB(moe_k_combine8, 2, 0)
MOE_CMB(moe_k_combine_s, 0, 1)
MOE_CMB(moe_k_combine16_s, 1, 1)
MOE_CMB(moe_k_combine8_s, 2, 1)
#undef MOE_CMB
// bf16 output (k31_moe_experts_dev16): y may be 0
#define MOE_CMB_B(NAME_, PH_, SK_)                                                                                     \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y, const __grid_constant__ k31_moe_y16 yb, int m0) { \
        moe_combine_body(PH_, 1, SK_, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, &yb, m0);                         \
    }
MOE_CMB_B(moe_k_combine_b, 0, 0)
MOE_CMB_B(moe_k_combine16_b, 1, 0)
MOE_CMB_B(moe_k_combine8_b, 2, 0)
MOE_CMB_B(moe_k_combine_bs, 0, 1)
MOE_CMB_B(moe_k_combine16_bs, 1, 1)
MOE_CMB_B(moe_k_combine8_bs, 2, 1)
// [skip][bf16 output][plane format]
static const void* const moe_cmb_fn[2][2][3] = {
    {{(const void*)moe_k_combine, (const void*)moe_k_combine16, (const void*)moe_k_combine8},
     {(const void*)moe_k_combine_b, (const void*)moe_k_combine16_b, (const void*)moe_k_combine8_b}},
    {{(const void*)moe_k_combine_s, (const void*)moe_k_combine16_s, (const void*)moe_k_combine8_s},
     {(const void*)moe_k_combine_bs, (const void*)moe_k_combine16_bs, (const void*)moe_k_combine8_bs}}};
#undef MOE_CMB_B
// K31_MOE_FMT_MIX: the same kernels taking every slot in its expert's form (one launch, the same parameters)
#define MOE_CMBX(NAME_, PH_, SK_)                                                                                      \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y) {                                               \
        moe_combine_body(PH_, 0, SK_, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, 0, 0, 1);                         \
    }
#define MOE_CMBX_B(NAME_, PH_, SK_)                                                                                    \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y, const __grid_constant__ k31_moe_y16 yb, int m0) { \
        moe_combine_body(PH_, 1, SK_, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, &yb, m0, 1);                      \
    }
MOE_CMBX(moe_k_combine_x, 0, 0)
MOE_CMBX(moe_k_combine16_x, 1, 0)
MOE_CMBX(moe_k_combine8_x, 2, 0)
MOE_CMBX(moe_k_combine_sx, 0, 1)
MOE_CMBX(moe_k_combine16_sx, 1, 1)
MOE_CMBX(moe_k_combine8_sx, 2, 1)
MOE_CMBX_B(moe_k_combine_bx, 0, 0)
MOE_CMBX_B(moe_k_combine16_bx, 1, 0)
MOE_CMBX_B(moe_k_combine8_bx, 2, 0)
MOE_CMBX_B(moe_k_combine_bsx, 0, 1)
MOE_CMBX_B(moe_k_combine16_bsx, 1, 1)
MOE_CMBX_B(moe_k_combine8_bsx, 2, 1)
#undef MOE_CMBX
#undef MOE_CMBX_B
static const void* const moe_mix_cmb_fn[2][2][3] = {      // [skip][bf16 output][plane format]
    {{(const void*)moe_k_combine_x, (const void*)moe_k_combine16_x, (const void*)moe_k_combine8_x},
     {(const void*)moe_k_combine_bx, (const void*)moe_k_combine16_bx, (const void*)moe_k_combine8_bx}},
    {{(const void*)moe_k_combine_sx, (const void*)moe_k_combine16_sx, (const void*)moe_k_combine8_sx},
     {(const void*)moe_k_combine_bsx, (const void*)moe_k_combine16_bsx, (const void*)moe_k_combine8_bsx}}};

// Own-slots skip combine for single-slice prefill (K31_MOE_SKIPZ, default 1): walks only slots with ridx >= 0 in ascending q
// order (empty slots were fma(-0, +0, acc) = acc exactly, as moe_k_combine_multi_z), keeping registers ~42 (6 CTAs/SM instead
// of 2 CTAs/SM at 128 registers) and skipping empty PEX slots' FWHT + FMA work.
static __device__ __forceinline__ void moe_combine_z_body(int PH, int OB, const float* pe, const __half* psc, int ldpe,
                                                          const float* __restrict__ rw, const int32_t* __restrict__ ridx,
                                                          const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,
                                                          float* __restrict__ y, const k31_moe_y16* yb, int m0, int MIX) {
    const int lane = threadIdx.x & 31, nbk = nc >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = m0 + job / nbk, col = (job - (m - m0) * nbk) * 128 + 4 * lane;
    uint32_t am = 0;
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) am |= (ridx[m * MOE_TOPK + q] >= 0 ? 1u : 0u) << q;
    exl3_griddep_wait();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t mk = am; mk; mk &= mk - 1) {
        const int q = __ffs(mk) - 1, e = ridx[m * MOE_TOPK + q];
        const float w = rw[m * MOE_TOPK + q];
        const int xq = MIX && moe_ent_mx(tab + e);
        uint2 sq = make_uint2(0u, 0u);
        if (!xq) {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + c0 + col);
            sq = make_uint2(__ldg(sp), __ldg(sp + 1));
        }
        float4 pv;
        if (PH == 2) {
            const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
            pv = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                             sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
        } else if (PH) {
            const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            const float2 a2 = exl3_h2f2(hq.x), b2 = exl3_h2f2(hq.y);
            pv = make_float4(a2.x, a2.y, b2.x, b2.y);
        } else pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
        if (MIX && xq) {
            acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
            acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
            continue;
        }
        float v[4] = {pv.x, pv.y, pv.z, pv.w};
        exl3_fwht128(v, lane);
        const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
        const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float pj = v[j] * EXL3_HS * sv[j];
            acc[j] = fmaf(w, pj, acc[j]);
        }
    }
    if (y) {
        float* yo = y + (size_t)m * d + c0 + col;
        yo[0] = acc[0]; yo[1] = acc[1]; yo[2] = acc[2]; yo[3] = acc[3];
    }
    if (OB) {
        int sg = 0;
#pragma unroll
        for (int q = 1; q < K31_MOE_Y16_MAX; q++) sg += (q < yb->n && m >= yb->row0[q]) ? 1 : 0;
        uint32_t lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(acc[1]), "f"(acc[0]));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(acc[3]), "f"(acc[2]));
        *reinterpret_cast<uint2*>(yb->base[sg] + (size_t)(m - yb->row0[sg]) * d + c0 + col) = make_uint2(lo, hi);
    }
    exl3_griddep_launch();
}
#define MOE_CMBZ(NAME_, PH_, MIX_)                                                                                     \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y) {                                               \
        moe_combine_z_body(PH_, 0, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, 0, 0, MIX_);                          \
    }
#define MOE_CMBZ_B(NAME_, PH_, MIX_)                                                                                   \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y, const __grid_constant__ k31_moe_y16 yb, int m0) { \
        moe_combine_z_body(PH_, 1, pe, psc, ldpe, rw, ridx, tab, c0, nc, d, M, y, &yb, m0, MIX_);                       \
    }
MOE_CMBZ(moe_k_combine_sz, 0, 0)
MOE_CMBZ(moe_k_combine16_sz, 1, 0)
MOE_CMBZ(moe_k_combine8_sz, 2, 0)
MOE_CMBZ_B(moe_k_combine_bsz, 0, 0)
MOE_CMBZ_B(moe_k_combine16_bsz, 1, 0)
MOE_CMBZ_B(moe_k_combine8_bsz, 2, 0)
MOE_CMBZ(moe_k_combine_szx, 0, 1)
MOE_CMBZ(moe_k_combine16_szx, 1, 1)
MOE_CMBZ(moe_k_combine8_szx, 2, 1)
MOE_CMBZ_B(moe_k_combine_bszx, 0, 1)
MOE_CMBZ_B(moe_k_combine16_bszx, 1, 1)
MOE_CMBZ_B(moe_k_combine8_bszx, 2, 1)
#undef MOE_CMBZ
#undef MOE_CMBZ_B
static const void* const moe_cmb_fz_fn[2][3] = {          // [bf16 output][plane format]
    {(const void*)moe_k_combine_sz, (const void*)moe_k_combine16_sz, (const void*)moe_k_combine8_sz},
    {(const void*)moe_k_combine_bsz, (const void*)moe_k_combine16_bsz, (const void*)moe_k_combine8_bsz}};
static const void* const moe_mix_cmb_fz_fn[2][3] = {      // [bf16 output][plane format]
    {(const void*)moe_k_combine_szx, (const void*)moe_k_combine16_szx, (const void*)moe_k_combine8_szx},
    {(const void*)moe_k_combine_bszx, (const void*)moe_k_combine16_bszx, (const void*)moe_k_combine8_bszx}};

// the combine of n slices of the same experts (the TP slices a PEX node holds; one routing):
// y[m][c] = ((y_0 + y_1) + ...) + y_{n-1}, y_s = slice s's combine with its own plane, scales and table, each computed
// exactly as moe_combine_body does (slot order, the same fma chain; empty slots skip): the same bits as n calls of
// k31_moe_experts_dev and their sum in slice order (pex_k_sum8). Whole planes (ldpe = d), fp32 output only.
typedef struct { const float* pe[K31_MOE_MULTI_MAX]; const __half* psc[K31_MOE_MULTI_MAX]; const k31_moe_expert* tab[K31_MOE_MULTI_MAX]; int n; } moe_multi;
// MIX: an MXFP4 expert's slot takes its plane row as it is (mx4_k_combine_multi's step)
template <int PH, int SK, int MIX = 0>
__global__ void __launch_bounds__(256) moe_k_combine_multi(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                           const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, nbk = d >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    int eq[MOE_TOPK];
    float wq[MOE_TOPK];
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) { eq[q] = ridx[m * MOE_TOPK + q]; wq[q] = SK && eq[q] < 0 ? -0.f : rw[m * MOE_TOPK + q]; }
    exl3_griddep_wait();
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sl = 0; sl < mm.n; sl++) {
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) {
            const int e = eq[q];
            uint2 sq = make_uint2(0u, 0u);
            float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
            int xq = 0;
            if (!SK || e >= 0) {
                xq = MIX && moe_ent_mx(tab + e);
                if (!xq) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                    sq = make_uint2(__ldg(sp), __ldg(sp + 1));
                }
                if (PH == 2) {
                    const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                    const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
                    pv = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                                     sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
                } else if (PH) {
                    const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                    const float2 a2 = exl3_h2f2(hq.x), b2 = exl3_h2f2(hq.y);
                    pv = make_float4(a2.x, a2.y, b2.x, b2.y);
                } else pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            }
            if (MIX && xq) {
                acc[0] = fmaf(wq[q], pv.x, acc[0]); acc[1] = fmaf(wq[q], pv.y, acc[1]);
                acc[2] = fmaf(wq[q], pv.z, acc[2]); acc[3] = fmaf(wq[q], pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(wq[q], pj, acc[j]);
            }
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    float* yo = y + (size_t)m * d + col;
    *reinterpret_cast<float4*>(yo) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    exl3_griddep_launch();
}
template <int PH, int SK, int MIX = 0>
__global__ void __launch_bounds__(256) moe_k_combine_multi_ex(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                              const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y,
                                                              const float* __restrict__ y_add, __nv_bfloat16* __restrict__ y_bf16,
                                                              __nv_bfloat16* __restrict__ y_bf16_1, int m_split) {
    const int lane = threadIdx.x & 31, nbk = d >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    int eq[MOE_TOPK];
    float wq[MOE_TOPK];
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) { eq[q] = ridx[m * MOE_TOPK + q]; wq[q] = SK && eq[q] < 0 ? -0.f : rw[m * MOE_TOPK + q]; }
    exl3_griddep_wait();
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sl = 0; sl < mm.n; sl++) {
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) {
            const int e = eq[q];
            uint2 sq = make_uint2(0u, 0u);
            float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
            int xq = 0;
            if (!SK || e >= 0) {
                xq = MIX && moe_ent_mx(tab + e);
                if (!xq) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                    sq = make_uint2(__ldg(sp), __ldg(sp + 1));
                }
                if (PH == 2) {
                    const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                    const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
                    pv = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                                     sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
                } else if (PH) {
                    const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                    const float2 a2 = exl3_h2f2(hq.x), b2 = exl3_h2f2(hq.y);
                    pv = make_float4(a2.x, a2.y, b2.x, b2.y);
                } else pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            }
            if (MIX && xq) {
                acc[0] = fmaf(wq[q], pv.x, acc[0]); acc[1] = fmaf(wq[q], pv.y, acc[1]);
                acc[2] = fmaf(wq[q], pv.z, acc[2]); acc[3] = fmaf(wq[q], pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(wq[q], pj, acc[j]);
            }
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    if (y_add) {
        const float4 a0 = *reinterpret_cast<const float4*>(y_add + (size_t)m * d + col);
        tot[0] += a0.x; tot[1] += a0.y; tot[2] += a0.z; tot[3] += a0.w;
    }
    if (y) {
        *reinterpret_cast<float4*>(y + (size_t)m * d + col) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    }
    if (y_bf16 || y_bf16_1) {
        __nv_bfloat16* dst = (y_bf16_1 && m >= m_split) ? (y_bf16_1 + (size_t)(m - m_split) * d + col)
                                                        : (y_bf16 + (size_t)m * d + col);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(tot[0], tot[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(tot[2], tot[3]);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    exl3_griddep_launch();
}
// decode (k31_moe_experts_multi_dec, fp32 plane): a block a (row, 128 columns), warp s
// = slice s's sum over the row's own slots (ascending q, as moe_k_combine_multi_z), then warp 0 adds the slices in slice
// order: the same bits as moe_k_combine_multi_z (and the full walk), the slices side by side instead of one after another
// in a warp (st2: one warp over the 8 slices made a 3-expert request 13 us slower than the 8 combines + sum8)
template <int MIX>
__global__ void __launch_bounds__(256) moe_k_combine_dec(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                         const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y) {
    __shared__ float4 part[K31_MOE_MULTI_MAX][32];
    const int lane = threadIdx.x & 31, sl = threadIdx.x >> 5, nbk = d >> 7, job = blockIdx.x;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    uint32_t am = 0;
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) am |= (ridx[m * MOE_TOPK + q] >= 0 ? 1u : 0u) << q;
    exl3_griddep_wait();
    if (sl < mm.n) {
        const float* pe = mm.pe[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t mk = am; mk; mk &= mk - 1) {
            const int q = __ffs(mk) - 1, e = ridx[m * MOE_TOPK + q];
            const float w = rw[m * MOE_TOPK + q];
            const int xq = MIX && moe_ent_mx(tab + e);
            uint2 sq = make_uint2(0u, 0u);
            if (!xq) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                sq = make_uint2(__ldg(sp), __ldg(sp + 1));
            }
            const float4 pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            if (MIX && xq) {
                acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
                acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(w, pj, acc[j]);
            }
        }
        part[sl][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();
    if (sl == 0) {
        float4 t = part[0][lane];
        for (int r = 1; r < mm.n; r++) { const float4 a = part[r][lane]; t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w; }
        *reinterpret_cast<float4*>(y + (size_t)m * d + col) = t;
    }
    exl3_griddep_launch();
}

// TP4 Dual-Half (mm.n == 2) decode combine: 4 (row, 128-col) blocks per 256-thread CTA (2 warps per block = 100% warp occupancy,
// 4x fewer CTAs), exact same ascending-q fmaf + FWHT + (Half 0 + Half 1) sum order as moe_k_combine_dec (0 ULP bit-identical).
template <int MIX>
__global__ void __launch_bounds__(256) moe_k_combine_dec_n2(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                            const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y) {
    __shared__ float4 part[4][2][32];
    const int lane = threadIdx.x & 31, sl = (threadIdx.x >> 5) & 1, pair = threadIdx.x >> 6;
    const int nbk = d >> 7, n_jobs = M * nbk, job = (int)blockIdx.x * 4 + pair;
    exl3_griddep_wait();
    if (job < n_jobs) {
        const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
        uint32_t am = 0;
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) am |= (ridx[m * MOE_TOPK + q] >= 0 ? 1u : 0u) << q;
        const float* pe = mm.pe[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t mk = am; mk; mk &= mk - 1) {
            const int q = __ffs(mk) - 1, e = ridx[m * MOE_TOPK + q];
            const float w = rw[m * MOE_TOPK + q];
            const int xq = MIX && moe_ent_mx(tab + e);
            uint2 sq = make_uint2(0u, 0u);
            if (!xq) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                sq = make_uint2(__ldg(sp), __ldg(sp + 1));
            }
            const float4 pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            if (MIX && xq) {
                acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
                acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(w, pj, acc[j]);
            }
        }
        part[pair][sl][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();
    if (job < n_jobs && sl == 0) {
        float4 t = part[pair][0][lane];
        const float4 a = part[pair][1][lane];
        t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w;
        const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane;
        *reinterpret_cast<float4*>(y + (size_t)m * d + col) = t;
    }
    exl3_griddep_launch();
}
// K31_MOE_SKIPZ: the skip variant of moe_k_combine_multi over the row's own slots only (ascending q, as the full walk:
// same order of the fma chain, the empty slots' steps were the identity), per slice
template <int PH, int MIX = 0>
__global__ void __launch_bounds__(256) moe_k_combine_multi_z(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                             const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, nbk = d >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    uint32_t am = 0;                                    // the row's slots with an expert of this node (warp-uniform)
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) am |= (ridx[m * MOE_TOPK + q] >= 0 ? 1u : 0u) << q;
    exl3_griddep_wait();
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sl = 0; sl < mm.n; sl++) {
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t mk = am; mk; mk &= mk - 1) {
            const int q = __ffs(mk) - 1, e = ridx[m * MOE_TOPK + q];
            const float w = rw[m * MOE_TOPK + q];
            const int xq = MIX && moe_ent_mx(tab + e);
            uint2 sq = make_uint2(0u, 0u);
            if (!xq) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                sq = make_uint2(__ldg(sp), __ldg(sp + 1));
            }
            float4 pv;
            if (PH == 2) {
                const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
                pv = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                                 sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
            } else if (PH) {
                const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                const float2 a2 = exl3_h2f2(hq.x), b2 = exl3_h2f2(hq.y);
                pv = make_float4(a2.x, a2.y, b2.x, b2.y);
            } else pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            if (MIX && xq) {
                acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
                acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(w, pj, acc[j]);
            }
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    float* yo = y + (size_t)m * d + col;
    *reinterpret_cast<float4*>(yo) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    exl3_griddep_launch();
}
template <int PH, int MIX = 0>
__global__ void __launch_bounds__(256) moe_k_combine_multi_z_ex(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                                const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y,
                                                                const float* __restrict__ y_add, __nv_bfloat16* __restrict__ y_bf16,
                                                                __nv_bfloat16* __restrict__ y_bf16_1, int m_split) {
    const int lane = threadIdx.x & 31, nbk = d >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    uint32_t am = 0;
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) am |= (ridx[m * MOE_TOPK + q] >= 0 ? 1u : 0u) << q;
    exl3_griddep_wait();
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sl = 0; sl < mm.n; sl++) {
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl]; const k31_moe_expert* __restrict__ tab = mm.tab[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t mk = am; mk; mk &= mk - 1) {
            const int q = __ffs(mk) - 1, e = ridx[m * MOE_TOPK + q];
            const float w = rw[m * MOE_TOPK + q];
            const int xq = MIX && moe_ent_mx(tab + e);
            uint2 sq = make_uint2(0u, 0u);
            if (!xq) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(tab[e].svh[2] + col);
                sq = make_uint2(__ldg(sp), __ldg(sp + 1));
            }
            float4 pv;
            if (PH == 2) {
                const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                const float sc = __half2float(psc[(size_t)(m * MOE_TOPK + q) * (ldpe >> 4) + (col >> 4)]);
                pv = make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                                 sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
            } else if (PH) {
                const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + (size_t)(m * MOE_TOPK + q) * ldpe + col);
                const float2 a2 = exl3_h2f2(hq.x), b2 = exl3_h2f2(hq.y);
                pv = make_float4(a2.x, a2.y, b2.x, b2.y);
            } else pv = *reinterpret_cast<const float4*>(pe + (size_t)(m * MOE_TOPK + q) * ldpe + col);
            if (MIX && xq) {
                acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
                acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
                continue;
            }
            float v[4] = {pv.x, pv.y, pv.z, pv.w};
            exl3_fwht128(v, lane);
            const float2 s0 = exl3_h2f2(sq.x), s1 = exl3_h2f2(sq.y);
            const float sv[4] = {s0.x, s0.y, s1.x, s1.y};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float pj = v[j] * EXL3_HS * sv[j];
                acc[j] = fmaf(w, pj, acc[j]);
            }
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    if (y_add) {
        const float4 a0 = *reinterpret_cast<const float4*>(y_add + (size_t)m * d + col);
        tot[0] += a0.x; tot[1] += a0.y; tot[2] += a0.z; tot[3] += a0.w;
    }
    if (y) {
        *reinterpret_cast<float4*>(y + (size_t)m * d + col) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    }
    if (y_bf16 || y_bf16_1) {
        __nv_bfloat16* dst = (y_bf16_1 && m >= m_split) ? (y_bf16_1 + (size_t)(m - m_split) * d + col)
                                                        : (y_bf16 + (size_t)m * d + col);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(tot[0], tot[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(tot[2], tot[3]);
        *reinterpret_cast<uint2*>(dst) =
            make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    }
    exl3_griddep_launch();
}

#define MOE_GRP(KK, GG, DN)                                                                                            \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_##KK##_##GG##_##DN(const __grid_constant__ moe_args a) { \
        moe_grp_body<KK, GG, DN>(a);                                                                                   \
    }
#define MOE_KERNELS(KK) MOE_GRP(KK, 1, 0) MOE_GRP(KK, 2, 0) MOE_GRP(KK, 1, 1) MOE_GRP(KK, 2, 1)
MOE_KERNELS(2)
MOE_KERNELS(3)
MOE_KERNELS(4)

#define MOE_BIG(KK, RG, SUF)                                                                                           \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_##KK##_0##SUF(const __grid_constant__ moe_args a) { \
        moe_big_body<KK, 0, 0, RG>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);                                          \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_##KK##_1##SUF(const __grid_constant__ moe_args a) { \
        moe_big_body<KK, 1, 0, RG>(a, a.kp, blockIdx.x, 2);                                                            \
    }                                                                                                                  \
    /* merged: blocks 3 i + {0, 1} = gate/up of unit i (w1, w3), 3 i + 2 = down of unit i - lag */                     \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_##KK##SUF(const __grid_constant__ moe_args a) { \
        const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;                                                          \
        exl3_griddep_wait();                                                                                           \
        exl3_griddep_launch();                                                                                         \
        if (t < 2) moe_big_body<KK, 0, 1, RG>(a, a.kp, i, t);                                                          \
        else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<KK, 1, 1, RG>(a, a.kp2, i - a.lag, 2);              \
    }
// the model's experts are K = 2, K = 3 for the layers of the 3-bit overlay and K = 4
// for the 4-bit overlay: units up to 64
// rows, and the large-unit kernels (K31_MOE_RB > 64). K = 4 with 64-row units and 16 down strips needs 98,496 / 98,864
// bytes of dynamic SMEM (gate/up / down) of the 101,376 a CTA may take; larger units or 24 down strips do not fit (moe_big
// refuses them: K31_MOE_RB / K31_MOE_BDN stay at their defaults for K = 4)
MOE_BIG(1, 8, )
MOE_BIG(1, MOE_RG, L)
MOE_BIG(2, 8, )
MOE_BIG(2, MOE_RG, L)
MOE_BIG(3, 8, )
MOE_BIG(3, MOE_RG, L)
MOE_BIG(4, 8, )
MOE_BIG(4, MOE_RG, L)

// exp_fmt-aware EXL3 wrappers for MIX_GTCQ32 / MIX_CF8 EXL3 stage (L->exp_fmt != nullptr, RC = 0)
#define MOE_GRP_EF(KK, GG, DN)                                                                                         \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_ef_##KK##_##GG##_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<KK, GG, DN, 0, 0, 0, 1>(a);                                                                       \
    }
#define MOE_KERNELS_EF(KK) MOE_GRP_EF(KK, 1, 0) MOE_GRP_EF(KK, 2, 0) MOE_GRP_EF(KK, 1, 1) MOE_GRP_EF(KK, 2, 1)
MOE_KERNELS_EF(2)
MOE_KERNELS_EF(3)
MOE_KERNELS_EF(4)

#define MOE_BIG_EF(KK, RG, SUF)                                                                                        \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_ef_##KK##_0##SUF(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<KK, 0, 0, RG, 0, 0, 0, 1>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);                              \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_ef_##KK##_1##SUF(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<KK, 1, 0, RG, 0, 0, 0, 1>(a, a.kp, blockIdx.x, 2);                                                \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_ef_##KK##SUF(const __grid_constant__ moe_args_arq a) { \
        const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;                                                          \
        exl3_griddep_wait();                                                                                           \
        exl3_griddep_launch();                                                                                         \
        if (t < 2) moe_big_body<KK, 0, 1, RG, 0, 0, 0, 1>(a, a.kp, i, t);                                              \
        else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<KK, 1, 1, RG, 0, 0, 0, 1>(a, a.kp2, i - a.lag, 2);   \
    }
MOE_BIG_EF(1, 8, )
MOE_BIG_EF(1, MOE_RG, L)
MOE_BIG_EF(2, 8, )
MOE_BIG_EF(2, MOE_RG, L)
MOE_BIG_EF(3, 8, )
MOE_BIG_EF(3, MOE_RG, L)
MOE_BIG_EF(4, 8, )
MOE_BIG_EF(4, MOE_RG, L)

// (ARQ v3.2) Specialized K=2 RC kernels (RC=1 trellis, RC=2 sign); RC=0 kernels above are untouched (C1).
// G=1 kernels enforce 2 CTAs/SM (__launch_bounds__(MOE_THREADS, 2)) matching Indep K=3 occupancy (<=72 regs),
// with a dedicated gn=128 fast path (no gn branch or d1s ring in inner loop).
#define MOE_GRP_ARQ_G1(RC_, DN)                                                                                        \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_arq_##RC_##_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<2, 1, DN, RC_, 0, 0, 1>(a);                                                                       \
    }                                                                                                                  \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_arq128_##RC_##_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<2, 1, DN, RC_, 128, 0, 1>(a);                                                                     \
    }
#define MOE_GRP_ARQ_G2(RC_, DN)                                                                                        \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_arq_##RC_##_2_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<2, 2, DN, RC_, 0, 0, 1>(a);                                                                       \
    }
#define MOE_KERNELS_ARQ(RC_) MOE_GRP_ARQ_G1(RC_, 0) MOE_GRP_ARQ_G2(RC_, 0) MOE_GRP_ARQ_G1(RC_, 1) MOE_GRP_ARQ_G2(RC_, 1)
MOE_KERNELS_ARQ(1)
MOE_KERNELS_ARQ(2)

#define MOE_BIG_ARQ(RC_)                                                                                               \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_arq_##RC_##_0(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<2, 0, 0, 8, RC_, 0, 0, 1>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);                              \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_arq_##RC_##_1(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<2, 1, 0, 8, RC_, 0, 0, 1>(a, a.kp, blockIdx.x, 2);                                                \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_arq_##RC_(const __grid_constant__ moe_args_arq a) { \
        const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;                                                          \
        exl3_griddep_wait();                                                                                           \
        exl3_griddep_launch();                                                                                         \
        if (t < 2) moe_big_body<2, 0, 1, 8, RC_, 0, 0, 1>(a, a.kp, i, t);                                              \
        else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<2, 1, 1, 8, RC_, 0, 0, 1>(a, a.kp2, i - a.lag, 2);   \
    }
MOE_BIG_ARQ(1)
MOE_BIG_ARQ(2)

// (ARQ Way 2: L0 2-bit + D1 1-bit + D2 1-bit, RC=1 trellis, gn=128, S2=1)
#define MOE_GRP_ARQ2(DN)                                                                                               \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_arq2_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<2, 1, DN, K31_ARQ_RC_TRELLIS, 128, 1, 1>(a);                                                      \
    }                                                                                                                  \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_arq2_2_##DN(const __grid_constant__ moe_args_arq a) {    \
        moe_grp_body<2, 2, DN, K31_ARQ_RC_TRELLIS, 128, 1, 1>(a);                                                      \
    }
MOE_GRP_ARQ2(0)
MOE_GRP_ARQ2(1)

__global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_arq2_0(const __grid_constant__ moe_args_arq a) {
    moe_big_body<2, 0, 0, 8, K31_ARQ_RC_TRELLIS, 1, 128, 1>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);
}
__global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_arq2_1(const __grid_constant__ moe_args_arq a) {
    moe_big_body<2, 1, 0, 8, K31_ARQ_RC_TRELLIS, 1, 128, 1>(a, a.kp, blockIdx.x, 2);
}
__global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_arq2(const __grid_constant__ moe_args_arq a) {
    const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;
    exl3_griddep_wait();
    exl3_griddep_launch();
    if (t < 2) moe_big_body<2, 0, 1, 8, K31_ARQ_RC_TRELLIS, 1, 128, 1>(a, a.kp, i, t);
    else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<2, 1, 1, 8, K31_ARQ_RC_TRELLIS, 1, 128, 1>(a, a.kp2, i - a.lag, 2);
}

// (ARQ Direct R1/R2: L0 2-bit + R1(1b) OR R2(2b) in single rtab, 2 decodes / 2 TMAs, gn=128)
#define MOE_GRP_R2(DN)                                                                                                 \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_arqr2_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<2, 1, DN, K31_ARQ_RC_TRELLIS_R2, 128, 0, 1>(a);                                                   \
    }                                                                                                                  \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_arqr2_2_##DN(const __grid_constant__ moe_args_arq a) {   \
        moe_grp_body<2, 2, DN, K31_ARQ_RC_TRELLIS_R2, 128, 0, 1>(a);                                                   \
    }
MOE_GRP_R2(0)
MOE_GRP_R2(1)

__global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_arqr2_0(const __grid_constant__ moe_args_arq a) {
    moe_big_body<2, 0, 0, 8, K31_ARQ_RC_TRELLIS_R2, 0, 128, 1>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);
}
__global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_arqr2_1(const __grid_constant__ moe_args_arq a) {
    moe_big_body<2, 1, 0, 8, K31_ARQ_RC_TRELLIS_R2, 0, 128, 1>(a, a.kp, blockIdx.x, 2);
}
__global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_arqr2(const __grid_constant__ moe_args_arq a) {
    const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;
    exl3_griddep_wait();
    exl3_griddep_launch();
    if (t < 2) moe_big_body<2, 0, 1, 8, K31_ARQ_RC_TRELLIS_R2, 0, 128, 1>(a, a.kp, i, t);
    else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<2, 1, 1, 8, K31_ARQ_RC_TRELLIS_R2, 0, 128, 1>(a, a.kp2, i - a.lag, 2);
}

// (ARQ K=3 base: L0 3-bit + R1(1b) -> 3/4-bit fast path, AND L0 3-bit + Direct R1(1b)/R2(2b) -> 3/4/5-bit, gn=128)
#define MOE_GRP_K3_ARQ(NAME_, RC_, DN)                                                                                 \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_##NAME_##_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<3, 1, DN, RC_, 128, 0, 1>(a);                                                                     \
    }                                                                                                                  \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_##NAME_##_2_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<3, 2, DN, RC_, 128, 0, 1>(a);                                                                     \
    }
MOE_GRP_K3_ARQ(arq3, K31_ARQ_RC_TRELLIS, 0)
MOE_GRP_K3_ARQ(arq3, K31_ARQ_RC_TRELLIS, 1)
MOE_GRP_K3_ARQ(arqr2_k3, K31_ARQ_RC_TRELLIS_R2, 0)
MOE_GRP_K3_ARQ(arqr2_k3, K31_ARQ_RC_TRELLIS_R2, 1)
MOE_GRP_K3_ARQ(arqpt3, K31_ARQ_RC_PAIR_TCQ, 0)
MOE_GRP_K3_ARQ(arqpt3, K31_ARQ_RC_PAIR_TCQ, 1)

// ARQ-GTCQ32-ALU7 (1.500 bpw, K=15, 48 B/tile, zero-SHFL Blackwell ALU)
#define MOE_GRP_GTCQ32(DN)                                                                                             \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_gtcq32_1_##DN(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<K31_GTCQ32_K, 1, DN, 0, 0, 0, 1>(a);                                                              \
    }                                                                                                                  \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_gtcq32_2_##DN(const __grid_constant__ moe_args_arq a) {  \
        moe_grp_body<K31_GTCQ32_K, 2, DN, 0, 0, 0, 1>(a);                                                              \
    }
MOE_GRP_GTCQ32(0)
MOE_GRP_GTCQ32(1)

// 1.000 bpw Cold kernels (32 B/tile): EXL3 K=1 mcg & ARQ-GTCQ32-ALU7 K2=2
#define MOE_GRP_1B(NAME_, KK_, DN_) \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_##NAME_##_1_##DN_(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<KK_, 1, DN_, 0, 0, 0, 1>(a); \
    } \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_##NAME_##_2_##DN_(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<KK_, 2, DN_, 0, 0, 0, 1>(a); \
    }
MOE_GRP_1B(exl3k1, 1, 0)
MOE_GRP_1B(exl3k1, 1, 1)
MOE_GRP_1B(gtcq1b, K31_GTCQ32_1B_K, 0)
MOE_GRP_1B(gtcq1b, K31_GTCQ32_1B_K, 1)

__global__ void exl3_k_dequant_k1_t(const uint32_t* __restrict__ packed, int ntl, float* __restrict__ out) {
    const int kt = blockIdx.x, nt = blockIdx.y, lane = threadIdx.x;
    const uint32_t* tw = packed + ((size_t)kt * (size_t)ntl + (size_t)nt) * 8u;
    int i0, i1, i2, rem;
    exl3_lane_map(1, lane, &i0, &i1, &i2, &rem);
    uint32_t f[4];
    exl3_decode(1, 0u, tw[i1], tw[i2], rem, f, EXL3_MCG_AND, EXL3_MCG_XOR);
    const int g = lane >> 2, t = lane & 3, n = ntl * 16;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float2 fv = exl3_h2f2(f[q]);
        const int col = nt * 16 + g + 8 * (q >> 1);
        const int row = kt * 16 + 2 * t + 8 * (q & 1);
        out[(size_t)row * n + col] = fv.x;
        out[(size_t)(row + 1) * n + col] = fv.y;
    }
}

// ARQ-GTCQ-CF8 (0.0% EXL3, K2 in 4..8 -> 2.0..4.0 bpw, 8 ALU/pair, 0 SHFL, 0 LUT, non-circular)
#define MOE_GRP_CF8(K2_, DN_)                                                                                                   \
    __global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_cf8_##K2_##_1_##DN_(const __grid_constant__ moe_args_arq a) { \
        moe_grp_body<K31_CF8_K(K2_), 1, DN_, 0, 0, 0, 1>(a);                                                                    \
    }                                                                                                                           \
    __global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_cf8_##K2_##_2_##DN_(const __grid_constant__ moe_args_arq a) {    \
        moe_grp_body<K31_CF8_K(K2_), 2, DN_, 0, 0, 0, 1>(a);                                                                    \
    }
MOE_GRP_CF8(4, 0) MOE_GRP_CF8(4, 1)
MOE_GRP_CF8(5, 0) MOE_GRP_CF8(5, 1)
MOE_GRP_CF8(6, 0) MOE_GRP_CF8(6, 1)
MOE_GRP_CF8(7, 0) MOE_GRP_CF8(7, 1)
MOE_GRP_CF8(8, 0) MOE_GRP_CF8(8, 1)

// CTA-uniform fused multi-rate CF8 (all K2 in 4..8 in ONE launch, zero warp divergence!)
__global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_cf8_multi_1_0(const __grid_constant__ moe_args_arq a) {
    moe_grp_body<K31_CF8_MULTI_K, 1, 0, 0, 0, 0, 1>(a);
}
__global__ void __launch_bounds__(MOE_THREADS, 2) exl3_k_moeg_cf8_multi_1_1(const __grid_constant__ moe_args_arq a) {
    moe_grp_body<K31_CF8_MULTI_K, 1, 1, 0, 0, 0, 1>(a);
}
__global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_cf8_multi_2_0(const __grid_constant__ moe_args_arq a) {
    moe_grp_body<K31_CF8_MULTI_K, 2, 0, 0, 0, 0, 1>(a);
}
__global__ void __launch_bounds__(MOE_THREADS) exl3_k_moeg_cf8_multi_2_1(const __grid_constant__ moe_args_arq a) {
    moe_grp_body<K31_CF8_MULTI_K, 2, 1, 0, 0, 0, 1>(a);
}

// Dequantize [k/16, n/16] ARQ-GTCQ-CF8 4-tile strips (K2 in 4..8, L=14+K2/2) to rotated-basis fp32 [k, n].
template <uint32_t K2>
__global__ void exl3_k_dequant_cf8_t(const uint32_t* __restrict__ packed, const uint16_t* __restrict__ init_st,
                                     int ntl, float* __restrict__ out) {
    const int kt = blockIdx.x, nt = blockIdx.y, lane = threadIdx.x;
    constexpr uint32_t WPT = 4u * K2;
    const uint32_t* tw = packed + ((size_t)kt * (size_t)ntl + (size_t)nt) * WPT;
    uint32_t prefix_w = 0u;
    if ((nt & 3) == 0) {
        if (init_st) prefix_w = (uint32_t)init_st[(size_t)kt * (size_t)(ntl >> 2) + (size_t)(nt >> 2)];
    } else {
        prefix_w = tw[-1];
    }
    const exl3_cf8_map cmap = exl3_cf8_lane_map<K2>((uint32_t)lane);
    uint32_t wa[4];
    exl3_cf8_decode_tile_strip<K2>(tw, prefix_w, cmap, wa);
    const uint32_t f[4] = {wa[0], wa[2], wa[1], wa[3]};
    const int g = lane >> 2, t = lane & 3, n = ntl * 16;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float2 fv = exl3_h2f2(f[q]);
        const int col = nt * 16 + g + 8 * (q >> 1);
        const int row = kt * 16 + 2 * t + 8 * (q & 1);
        out[(size_t)row * n + col] = fv.x * EXL3_CF8_INV_ALPHA;
        out[(size_t)(row + 1) * n + col] = fv.y * EXL3_CF8_INV_ALPHA;
    }
}

// Dequantize [k/16, n/16] ARQ-GTCQ32-ALU7 tiles (k2 in {2,3,4,6}) to rotated-basis fp32 [k, n].
template <uint32_t K2>
__global__ void exl3_k_dequant_gtcq32_t(const uint32_t* __restrict__ packed, int ntl, float* __restrict__ out) {
    const int kt = blockIdx.x, nt = blockIdx.y, lane = threadIdx.x;
    const uint32_t* tw = packed + ((size_t)kt * (size_t)ntl + (size_t)nt) * (4u * K2);
    const exl3_gtcq32_map gmap = exl3_gtcq32_lane_map(K2, (uint32_t)lane);
    uint32_t wa[4];
    exl3_gtcq32_decode_alu7_tile<K2>(tw, gmap, wa);
    // wa = {f[0], f[2], f[1], f[3]} -> map back to f[q] = {wa[0], wa[2], wa[1], wa[3]}
    const uint32_t f[4] = {wa[0], wa[2], wa[1], wa[3]};
    const int g = lane >> 2, t = lane & 3, n = ntl * 16;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float2 fv = exl3_h2f2(f[q]);
        const int col = nt * 16 + g + 8 * (q >> 1);
        const int row = kt * 16 + 2 * t + 8 * (q & 1);
        out[(size_t)row * n + col] = fv.x * EXL3_GTCQ32_SCALE;
        out[(size_t)(row + 1) * n + col] = fv.y * EXL3_GTCQ32_SCALE;
    }
}

#define MOE_BIG_K3_ARQ(NAME_, RC_)                                                                                     \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moeb_##NAME_##_0(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<3, 0, 0, 8, RC_, 0, 128, 1>(a, a.kp, blockIdx.x >> 1, blockIdx.x & 1);                            \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) exl3_k_moeb_##NAME_##_1(const __grid_constant__ moe_args_arq a) { \
        moe_big_body<3, 1, 0, 8, RC_, 0, 128, 1>(a, a.kp, blockIdx.x, 2);                                             \
    }                                                                                                                  \
    __global__ void __launch_bounds__((MOE_BGU + 1 + MOE_NR) * 32, 1) exl3_k_moem_##NAME_(const __grid_constant__ moe_args_arq a) { \
        const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;                                                          \
        exl3_griddep_wait();                                                                                           \
        exl3_griddep_launch();                                                                                         \
        if (t < 2) moe_big_body<3, 0, 1, 8, RC_, 0, 128, 1>(a, a.kp, i, t);                                            \
        else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_big_body<3, 1, 1, 8, RC_, 0, 128, 1>(a, a.kp2, i - a.lag, 2); \
    }
MOE_BIG_K3_ARQ(arq3, K31_ARQ_RC_TRELLIS)
MOE_BIG_K3_ARQ(arqr2_k3, K31_ARQ_RC_TRELLIS_R2)
MOE_BIG_K3_ARQ(arqpt3, K31_ARQ_RC_PAIR_TCQ)

// (ARQ v3.2, G0/A2) Dequantize one 128-column block (nb) in rotated domain as fp16 [k, 128] (supports K=2 or K=3 base)
__global__ void exl3_k_dequant_arq_block(const uint32_t* __restrict__ T_l0, int K_l0, int ntl, int nb,
                                         const uint32_t* __restrict__ d1_slot, const __half* __restrict__ d1s_slot,
                                         int rc, int gn, uint32_t ma, uint32_t mx, __half* __restrict__ out) {
    const int kt = blockIdx.x, nt_in_blk = blockIdx.y, lane = threadIdx.x;
    const uint32_t* tw = T_l0 + ((size_t)kt * (size_t)ntl + (size_t)(nb * 8 + nt_in_blk)) * (8 * K_l0);
    int i0, i1, i2, rem;
    exl3_lane_map(K_l0, lane, &i0, &i1, &i2, &rem);
    uint32_t f[4];
    const uint32_t a = K_l0 > 2 ? __ldg(tw + i0) : 0u;
    exl3_decode(K_l0, a, __ldg(tw + i1), __ldg(tw + i2), rem, f, ma, mx);
    if (rc != K31_ARQ_RC_NONE && d1_slot)
        exl3_arq_apply_tile(rc, gn, d1_slot, d1s_slot, kt, nt_in_blk, lane, ma, mx, f);
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const __half2 h = *reinterpret_cast<const __half2*>(&f[q]);
        const int col = nt_in_blk * 16 + g + 8 * (q >> 1);
        const int row = kt * 16 + 2 * t + 8 * (q & 1);
        out[(size_t)row * 128 + col] = __low2half(h);
        out[(size_t)(row + 1) * 128 + col] = __high2half(h);
    }
}

typedef void (*moe_fn)(const moe_args);
typedef void (*moe_fn_arq)(const moe_args_arq);
#define MOE_ROW(KK) {{exl3_k_moeg_##KK##_1_0, exl3_k_moeg_##KK##_1_1}, {exl3_k_moeg_##KK##_2_0, exl3_k_moeg_##KK##_2_1}}
static const moe_fn moe_tabg[3][2][2] = {MOE_ROW(2), MOE_ROW(3), MOE_ROW(4)};   // [K-2][G-1][DN]
static const moe_fn moe_tabb[4][2][3] = {   // [K - 1][units <= 64 rows | larger][gate/up | down | merged]
    {{exl3_k_moeb_1_0, exl3_k_moeb_1_1, exl3_k_moem_1}, {exl3_k_moeb_1_0L, exl3_k_moeb_1_1L, exl3_k_moem_1L}},
    {{exl3_k_moeb_2_0, exl3_k_moeb_2_1, exl3_k_moem_2}, {exl3_k_moeb_2_0L, exl3_k_moeb_2_1L, exl3_k_moem_2L}},
    {{exl3_k_moeb_3_0, exl3_k_moeb_3_1, exl3_k_moem_3}, {exl3_k_moeb_3_0L, exl3_k_moeb_3_1L, exl3_k_moem_3L}},
    {{exl3_k_moeb_4_0, exl3_k_moeb_4_1, exl3_k_moem_4}, {exl3_k_moeb_4_0L, exl3_k_moeb_4_1L, exl3_k_moem_4L}}};
#define MOE_ROW_EF(KK) {{exl3_k_moeg_ef_##KK##_1_0, exl3_k_moeg_ef_##KK##_1_1}, {exl3_k_moeg_ef_##KK##_2_0, exl3_k_moeg_ef_##KK##_2_1}}
static const moe_fn_arq moe_tabg_ef[3][2][2] = {MOE_ROW_EF(2), MOE_ROW_EF(3), MOE_ROW_EF(4)};
static const moe_fn_arq moe_tabb_ef[4][2][3] = {
    {{exl3_k_moeb_ef_1_0, exl3_k_moeb_ef_1_1, exl3_k_moem_ef_1}, {exl3_k_moeb_ef_1_0L, exl3_k_moeb_ef_1_1L, exl3_k_moem_ef_1L}},
    {{exl3_k_moeb_ef_2_0, exl3_k_moeb_ef_2_1, exl3_k_moem_ef_2}, {exl3_k_moeb_ef_2_0L, exl3_k_moeb_ef_2_1L, exl3_k_moem_ef_2L}},
    {{exl3_k_moeb_ef_3_0, exl3_k_moeb_ef_3_1, exl3_k_moem_ef_3}, {exl3_k_moeb_ef_3_0L, exl3_k_moeb_ef_3_1L, exl3_k_moem_ef_3L}},
    {{exl3_k_moeb_ef_4_0, exl3_k_moeb_ef_4_1, exl3_k_moem_ef_4}, {exl3_k_moeb_ef_4_0L, exl3_k_moeb_ef_4_1L, exl3_k_moem_ef_4L}}};
#define MOE_ROW_ARQ(RC_) {{exl3_k_moeg_arq_##RC_##_1_0, exl3_k_moeg_arq_##RC_##_1_1}, {exl3_k_moeg_arq_##RC_##_2_0, exl3_k_moeg_arq_##RC_##_2_1}}
static const moe_fn_arq moe_tabg_arq[2][2][2] = {MOE_ROW_ARQ(1), MOE_ROW_ARQ(2)};    // [RC-1][G-1][DN]
static const moe_fn_arq moe_tabg_arq128[2][2] = {                                    // [RC-1][DN] (G=1, gn=128 fast path)
    {exl3_k_moeg_arq128_1_1_0, exl3_k_moeg_arq128_1_1_1},
    {exl3_k_moeg_arq128_2_1_0, exl3_k_moeg_arq128_2_1_1}};
static const moe_fn_arq moe_tabb_arq[2][3] = {                                       // [RC-1][gu | dn | merged]
    {exl3_k_moeb_arq_1_0, exl3_k_moeb_arq_1_1, exl3_k_moem_arq_1},
    {exl3_k_moeb_arq_2_0, exl3_k_moeb_arq_2_1, exl3_k_moem_arq_2}};
static const moe_fn_arq moe_tabg_arq2[2][2] = {                                      // [G-1][DN] (Way 2: L0+D1+D2, trellis, gn=128)
    {exl3_k_moeg_arq2_1_0, exl3_k_moeg_arq2_1_1},
    {exl3_k_moeg_arq2_2_0, exl3_k_moeg_arq2_2_1}};
static const moe_fn_arq moe_tabb_arq2[3] = {                                         // [gu | dn | merged]
    exl3_k_moeb_arq2_0, exl3_k_moeb_arq2_1, exl3_k_moem_arq2};
static const moe_fn_arq moe_tabg_arqr2[2][2] = {                                     // [G-1][DN] (Direct R1 1b / R2 2b, gn=128)
    {exl3_k_moeg_arqr2_1_0, exl3_k_moeg_arqr2_1_1},
    {exl3_k_moeg_arqr2_2_0, exl3_k_moeg_arqr2_2_1}};
static const moe_fn_arq moe_tabb_arqr2[3] = {                                        // [gu | dn | merged]
    exl3_k_moeb_arqr2_0, exl3_k_moeb_arqr2_1, exl3_k_moem_arqr2};
static const moe_fn_arq moe_tabg_arq3[2][2] = {                                      // [G-1][DN] (K=3 base + R1 1b, gn=128)
    {exl3_k_moeg_arq3_1_0, exl3_k_moeg_arq3_1_1},
    {exl3_k_moeg_arq3_2_0, exl3_k_moeg_arq3_2_1}};
static const moe_fn_arq moe_tabb_arq3[3] = {                                         // [gu | dn | merged]
    exl3_k_moeb_arq3_0, exl3_k_moeb_arq3_1, exl3_k_moem_arq3};
static const moe_fn_arq moe_tabg_arqr2_k3[2][2] = {                                  // [G-1][DN] (K=3 base + Direct R1/R2, gn=128)
    {exl3_k_moeg_arqr2_k3_1_0, exl3_k_moeg_arqr2_k3_1_1},
    {exl3_k_moeg_arqr2_k3_2_0, exl3_k_moeg_arqr2_k3_2_1}};
static const moe_fn_arq moe_tabb_arqr2_k3[3] = {                                     // [gu | dn | merged]
    exl3_k_moeb_arqr2_k3_0, exl3_k_moeb_arqr2_k3_1, exl3_k_moem_arqr2_k3};
static const moe_fn_arq moe_tabg_arqpt3[2][2] = {                                    // [G-1][DN] (K=3 base + PAIR_TCQ_128 1.25b, gn=128)
    {exl3_k_moeg_arqpt3_1_0, exl3_k_moeg_arqpt3_1_1},
    {exl3_k_moeg_arqpt3_2_0, exl3_k_moeg_arqpt3_2_1}};
static const moe_fn_arq moe_tabb_arqpt3[3] = {                                       // [gu | dn | merged]
    exl3_k_moeb_arqpt3_0, exl3_k_moeb_arqpt3_1, exl3_k_moem_arqpt3};
static const moe_fn_arq moe_tabg_gtcq32[2][2] = {                                    // [G-1][DN] (ARQ-GTCQ32-ALU7 1.500 bpw)
    {exl3_k_moeg_gtcq32_1_0, exl3_k_moeg_gtcq32_1_1},
    {exl3_k_moeg_gtcq32_2_0, exl3_k_moeg_gtcq32_2_1}};
static const moe_fn_arq moe_tabg_exl3k1[2][2] = {                                    // [G-1][DN] (EXL3 K=1 mcg 1.000 bpw)
    {exl3_k_moeg_exl3k1_1_0, exl3_k_moeg_exl3k1_1_1},
    {exl3_k_moeg_exl3k1_2_0, exl3_k_moeg_exl3k1_2_1}};
static const moe_fn_arq moe_tabg_gtcq1b[2][2] = {                                    // [G-1][DN] (ARQ-GTCQ32-ALU7 K2=2 1.000 bpw)
    {exl3_k_moeg_gtcq1b_1_0, exl3_k_moeg_gtcq1b_1_1},
    {exl3_k_moeg_gtcq1b_2_0, exl3_k_moeg_gtcq1b_2_1}};
#define MOE_ROW_CF8(K2_) {{exl3_k_moeg_cf8_##K2_##_1_0, exl3_k_moeg_cf8_##K2_##_1_1}, {exl3_k_moeg_cf8_##K2_##_2_0, exl3_k_moeg_cf8_##K2_##_2_1}}
static const moe_fn_arq moe_tabg_cf8[5][2][2] = {                                    // [K2-4][G-1][DN] (ARQ-GTCQ-CF8 2.0..4.0b)
    MOE_ROW_CF8(4), MOE_ROW_CF8(5), MOE_ROW_CF8(6), MOE_ROW_CF8(7), MOE_ROW_CF8(8)};
static const moe_fn_arq moe_tabg_cf8_multi[2][2] = {                                 // [G-1][DN] (Fused CTA-uniform K2=4..8)
    {exl3_k_moeg_cf8_multi_1_0, exl3_k_moeg_cf8_multi_1_1},
    {exl3_k_moeg_cf8_multi_2_0, exl3_k_moeg_cf8_multi_2_1}};

// ------------------------------------------------------------------------------------------------ host side
// An expert whose three trellis pointers are all null is absent
// its table entry stays zero, and it may only be routed as an empty slot (ridx < 0).
// The shape comes from the first present expert; a table without any is refused. L->skip = 1 (combine kernels that
// skip empty slots) when an expert is absent or env K31_MOE_SKIP > 0; the host may also set it.
extern "C" int k31_moe_layer_init(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    int e0 = 0;
    while (e0 < n_experts && !mats[e0 * 3].trellis && !mats[e0 * 3 + 1].trellis && !mats[e0 * 3 + 2].trellis) e0++;
    if (e0 == n_experts) return K31_ERR_ARG;
    const int d = mats[e0 * 3].k, i = mats[e0 * 3].n, K = mats[e0 * 3].K;
    if (K < 2 || K > 4 || (d & 127) || (i & 127) || i > 4096 || d > 8192) return K31_ERR_ARG;
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    if (!h) return K31_ERR_ARG;
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]};   // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { nabs++; continue; }        // absent: zero entry
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || q[j]->K != K ||
                q[j]->mcg != 1 || ((uintptr_t)q[j]->trellis & 3) || ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h);
                return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess) { free(h); return K31_ERR_CUDA; }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    free(h);
    if (ce != cudaSuccess) { cudaFree(dtab); return K31_ERR_CUDA; }
    L->experts = dtab; L->n_experts = n_experts; L->d = d; L->i = i; L->K = K;
    { const char* e = getenv("K31_MOE_PLANE16"); L->plane16 = e && atoi(e) > 0; }   // read once here; the host may set the field
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" void k31_moe_layer_free(k31_moe_layer* L) {
    if (L && L->experts) {
        k31_moe_set_arq_ext_pool(L, nullptr, nullptr, nullptr, nullptr);
        cudaFree((void*)L->experts);
    }
    if (L && L->exp_fmt) cudaFree((void*)L->exp_fmt);
    if (L) memset(L, 0, sizeof *L);
}

extern "C" int k31_moe_layer_set_arq(k31_moe_layer* L, const k31_arq_layer* arq) {
    if (!L || !L->experts) return K31_ERR_ARG;
    if (!arq || arq->rc == K31_ARQ_RC_NONE) {
        memset(&L->arq, 0, sizeof L->arq);
        return K31_OK;
    }
    if (L->K != 2 && L->K != 3) return K31_ERR_ARG;
    if (arq->rc != K31_ARQ_RC_TRELLIS && arq->rc != K31_ARQ_RC_SIGN && arq->rc != K31_ARQ_RC_TRELLIS_R2 && arq->rc != K31_ARQ_RC_PAIR_TCQ) return K31_ERR_ARG;
    if (arq->gn != 128 && arq->gn != 16 && arq->gn != 1) return K31_ERR_ARG;
    if (arq->nbr_gu != L->i / 128 || arq->nbr_dn != L->d / 128) return K31_ERR_ARG;
    const int has_s2 = (arq->rtab2[0] != 0 || arq->rtab2[1] != 0 || arq->rtab2[2] != 0);
    if (L->K == 3 && ((arq->rc != K31_ARQ_RC_TRELLIS && arq->rc != K31_ARQ_RC_TRELLIS_R2 && arq->rc != K31_ARQ_RC_PAIR_TCQ) || arq->gn != 128 || has_s2))
        return K31_ERR_ARG;
    if (arq->rc == K31_ARQ_RC_PAIR_TCQ && (L->K != 3 || arq->gn != 128 || has_s2)) return K31_ERR_ARG;
    if (arq->rc == K31_ARQ_RC_TRELLIS_R2 && (arq->gn != 128 || has_s2)) return K31_ERR_ARG;
    if (has_s2 && (arq->rc != K31_ARQ_RC_TRELLIS || arq->gn != 128 || !arq->rtab2[0] || !arq->rtab2[1] || !arq->rtab2[2]))
        return K31_ERR_ARG;
    L->arq = *arq;
    return K31_OK;
}

extern "C" int k31_exl3_dequant_arq_block(const k31_exl3_mat* w_l0, int nb, const uint32_t* d1_slot,
                                          const __half* d1s_slot, int rc, int gn, __half* out_rot,
                                          cudaStream_t stream) {
    if (!w_l0 || !w_l0->trellis || (w_l0->K != 2 && w_l0->K != 3) || w_l0->mcg != 1 || !out_rot) return K31_ERR_ARG;
    if ((w_l0->k & 127) || (w_l0->n & 127) || nb < 0 || nb >= w_l0->n / 128) return K31_ERR_ARG;
    if (rc != K31_ARQ_RC_NONE && rc != K31_ARQ_RC_TRELLIS && rc != K31_ARQ_RC_SIGN && rc != K31_ARQ_RC_PAIR_TCQ) return K31_ERR_ARG;
    if (rc != K31_ARQ_RC_NONE && d1_slot && (!d1s_slot || (gn != 128 && gn != 16 && gn != 1))) return K31_ERR_ARG;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(w_l0->trellis);
    exl3_k_dequant_arq_block<<<dim3((unsigned)(w_l0->k / 16), 8u, 1u), 32, 0, stream>>>(
        T, w_l0->K, w_l0->n / 16, nb, d1_slot, d1s_slot, rc, gn, EXL3_MCG_AND, EXL3_MCG_XOR, out_rot);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

static int moe_nsm = 0;
static int moe_pdl = -1;
// K31_MOE_SKIPZ (default 1): the PEX nodes' multi-slice combine (compact rows, most
// of the 16 slots belong to other nodes) walks the row's own slots only (moe_k_combine_multi_z): an empty slot's step is
// fma(-0, +0, acc) = acc exactly, so leaving its FWHT and FMAs out keeps the bits; the slots' ids and weights are read
// again inside the walk (no register arrays). 0 = the kernel of before. (A first try that skipped inside the unrolled
// loop raised its registers 128 -> 151: one CTA an SM instead of two, prefill 15 % slower, also with the switch off.)
static int moe_skipz = -1;
// K31_MX_SKIPZ (default 0 until it is measured on the fleet): the same for the MXFP4 experts
// (mx4_k_combine_multi_z, moe_mx4.cuh). Same bits; the gain is the empty slots' FMAs only (MXFP4 has no rotation).
static int moe_mx_skipz = -1;
static int moe_smax = 0;                       // most SMEM a CTA (opt-in)
static int moe_ov(const char* name) { const char* e = getenv(name); return e ? atoi(e) : 0; }
static void moe_init() {
    if (!moe_nsm) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&moe_nsm, cudaDevAttrMultiProcessorCount, dev);
        if (moe_nsm <= 0) moe_nsm = 48;
        cudaDeviceGetAttribute(&moe_smax, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (moe_smax <= 0) moe_smax = 96 * 1024;
    }
    if (moe_pdl < 0) { const char* e = getenv("K31_EXL3_PDL"); moe_pdl = (e && e[0] == '0') ? 0 : 1; }
    if (moe_skipz < 0) { const char* e = getenv("K31_MOE_SKIPZ"); moe_skipz = e ? atoi(e) > 0 : 1; }
    if (moe_mx_skipz < 0) { const char* e = getenv("K31_MX_SKIPZ"); moe_mx_skipz = e ? atoi(e) > 0 : 0; }
}
#ifdef MOE_PROF
#define MOE_PROF_CTAS 8192
static unsigned long long* moe_prof_dev = 0;   // [2 kernels (gate/up, down)][MOE_PROF_CTAS][16], set by the test
#endif

static size_t moe_al(size_t b) { return (b + 255) & ~(size_t)255; }
static int moe_umax(const k31_moe_layer* L, int M) {
    const int P = M * MOE_TOPK, used = P < L->n_experts ? P : L->n_experts;
    if (M <= 16) { const int u = used + P / 8; return P < u ? P : u; }
    return used + P / MOE_RU;
}
// n blocks a CTA of the down projection (CTA = unit x n group; 9-warp CTAs, three an SM): the smallest divisor of d/128
// (2..8) with which all CTAs run at once (4 for M = 1 at d = 3584: 16 x 7 CTAs), else the largest (7: 3.5 KB row pieces).
// Column chunks of the pair plane are multiples of it, so a chunked run uses the same plan (same bits).
static int moe_nbc_dn(const k31_moe_layer* L, int M) {
    moe_init();
    const int nb = L->d / 128, umax = moe_umax(L, M);
    if (moe_ov("K31_MOE_NBCD") > 0 && nb % moe_ov("K31_MOE_NBCD") == 0) return moe_ov("K31_MOE_NBCD");
    int big = 1;
    for (int dd = 2; dd <= 8; dd++) if (nb % dd == 0) big = dd;
    for (int dd = 2; dd <= 8; dd++) if (nb % dd == 0 && umax * (nb / dd) <= 3 * moe_nsm) return dd;
    return big;
}
// prefill with the strip kernels (moe_big_body)? They are built for a gate/up output of 24 strips and a down output of
// a multiple of 16 strips (the TP8 slices); other shapes use the grouped kernels with units of 16 rows
static int moe_bigshape(const k31_moe_layer* L) {
    if (L->fmt == K31_MOE_FMT_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_CF8 ||
        L->fmt == K31_MOE_FMT_MIX_1B_GTCQ || L->fmt == K31_MOE_FMT_GTCQ32_1B ||
        L->K == K31_GTCQ32_1B_K || moe_is_cf8(L->K)) return 0;
    if (L->exp_fmt != 0 && L->fmt != K31_MOE_FMT_MIX_1B_EXL3) return 0;
    // K31_MOE_NOBIG1=1 / NOBIG3=1 / NOBIG4=1: K = 1 / 3 / 4 layers on the grouped kernels (comparison)
    return ((L->K == 1 && !moe_ov("K31_MOE_NOBIG1")) || L->K == 2 ||
            (L->K == 3 && !moe_ov("K31_MOE_NOBIG3")) || (L->K == 4 && !moe_ov("K31_MOE_NOBIG4"))) &&
           L->i / 16 == MOE_BGU && L->d % (MOE_BDN * 16) == 0 && !moe_ov("K31_MOE_NOBIG");
}
// bytes of a pair-plane element: fp16 for the prefill strip kernels when the layer asks for it (L->plane16), else fp32
static size_t moe_esz(const k31_moe_layer* L, int M) { return M > 16 && L->plane16 && moe_bigshape(L) ? (L->plane16 == 2 ? 1 : 2) : 4; }
// plane format of a call: 0 = fp32, 1 = fp16, 2 = int8 + an fp16 scale a pair and 16-column strip (L->plane16 = 2,
// opt-in: every sum rounded to 1/127 of its strip's absmax; whole plane only)
static int moe_pfmt(const k31_moe_layer* L, int M) { const size_t e = moe_esz(L, M); return e == 4 ? 0 : e == 2 ? 1 : 2; }
static size_t moe_pbytes(const k31_moe_layer* L, int M, size_t P, int nc) {
    return moe_pfmt(L, M) == 2 ? moe_al(P * nc) + moe_al(P * (size_t)(nc / 16) * 2) : P * nc * moe_esz(L, M);
}
// the latents as fp16 for the rotation warps of the prefill strip kernels (x16): made for calls of MOE_X16_M rows and
// more (K31_MOE_X16 = 0 | 1: never | always); the workspace has room for it only then
static int moe_x16_on(int M) { const char* e = getenv("K31_MOE_X16"); return e ? atoi(e) > 0 : M >= MOE_X16_M; }
static size_t moe_x16_bytes(const k31_moe_layer* L, int M) {
    if (L->fmt == K31_MOE_FMT_MX4) return 0;         // the MXFP4 kernels read the bf16 latents themselves (no rotation)
    return M > 16 && moe_bigshape(L) && moe_x16_on(M) ? moe_al((size_t)M * L->d * 2) : 0;
}
// workspace layout: [g13 P x 2 x i bf16][units umax int4][nunits][members P int][gp P x 2 x MOE_SMAX x i fp32 (M <= 2)]
// [x16 M x d fp16 (prefill strip kernels, M >= MOE_X16_M)][pe P x ldpe fp32 | fp16]
static size_t moe_ws_fixed(const k31_moe_layer* L, int M) {
    const size_t P = (size_t)M * MOE_TOPK;
    return moe_al(P * L->i * 4) + moe_al((size_t)moe_umax(L, M) * 16) + 256 + moe_al(P * 4) +
           (M <= 2 ? moe_al(P * 2 * MOE_SMAX * L->i * 4) : 0) + moe_x16_bytes(L, M);
}

extern "C" size_t k31_moe_workspace_bytes(const k31_moe_layer* L, int M) {
    if (!L || M <= 0) return 0;
    return moe_ws_fixed(L, M) + moe_al(moe_pbytes(L, M, (size_t)M * MOE_TOPK, L->d));       // whole pair plane
}
extern "C" size_t k31_moe_workspace_min_bytes(const k31_moe_layer* L, int M) {
    if (!L || M <= 0) return 0;
    if (moe_pfmt(L, M) == 2) return k31_moe_workspace_bytes(L, M);                   // int8 plane: whole plane only
    return moe_ws_fixed(L, M) + moe_al((size_t)M * MOE_TOPK * moe_nbc_dn(L, M) * 128 * moe_esz(L, M));   // narrowest plane chunk
}

// plan of a grouped launch: [k, n] GEMV in S k splits (CTAs), nbc n blocks a CTA out of blocks [nb_first, nb_first + nb_cnt),
// cw consumer warps, ringb bytes of ring slots in flight a CTA
static void moe_plan(moe_kp* p, int K, int k, int n, int S, int nbc, int nb_first, int nb_cnt, int cw, int ringb,
                     int rc = 0, int gn = 128, int s2 = 0) {
    p->k = k; p->n = n; p->nb_first = nb_first;
    p->NBC = nbc; p->full = nb_first == 0 && nbc == n / 128;
    p->ng = nb_cnt / nbc;
    p->WPN = cw / nbc < 1 ? 1 : cw / nbc;
    const int ksl = k / 128, kc8 = (ksl + S - 1) / S;
    p->KC = kc8 * 8;
    p->S = (ksl + kc8 - 1) / kc8;
    // input rotation: the whole k range of a split up to 12 slabs (all loads in flight at once, no barrier a slab),
    // above that slab by slab (SMEM independent of the k range)
    p->xs = kc8 > 12 || moe_ov("K31_MOE_XS") > 0;
    const int rp = moe_rp(K, n, nbc, p->full) + (rc ? nbc * (moe_arq_rb(rc) + (s2 ? 256 : 0)) : 0);
    const int slot_target = moe_ov("K31_MOE_SLOT") > 0 ? moe_ov("K31_MOE_SLOT") : 6144;    // bytes a ring slot
    int kg = slot_target / rp < 1 ? 1 : slot_target / rp;
    if (kg < p->WPN) kg = p->WPN;                    // every warp of an n block has a row in every slot
    kg = kg >= 8 ? 8 : (kg >= 4 ? 4 : (kg >= 2 ? 2 : 1));            // divides 8: ring slots never straddle a slab
    p->KG = kg;
    const int slb = moe_hb(p, K, rc, gn, s2);
    p->NSL = ringb / slb < 2 ? 2 : (ringb / slb > 4 ? 4 : ringb / slb);
}

static int moe_launch(const void* fn, void** args, dim3 grid, int block, int smem, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3((unsigned)block, 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = moe_pdl ? 1 : 0;
    K31_CUDA(cudaLaunchKernelExC(&cfg, fn, args));
    return K31_OK;
}

static int moe_smem_ok(const void* fn, int smem) {
    // dynamic SMEM granted so far a kernel (the kernels also have static SMEM); a tiny table keyed by the function
    static const void* fns[128]; static int got[128]; static int nf = 0;
    if (smem <= 48 * 1024) return K31_OK;
    for (int j = 0; j < nf; j++) if (fns[j] == fn) {
        if (got[j] >= smem) return K31_OK;
        K31_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); got[j] = smem; return K31_OK;
    }
    K31_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    if (nf < 128) { fns[nf] = fn; got[nf] = smem; nf++; }
    return K31_OK;
}

static int moe_grouped(moe_args_arq* a, int K, int DN, int m, cudaStream_t s) {
    const moe_kp* p = &a->kp;
    const int G = m <= 8 ? 1 : 2;
    const int rc = (K == 2 || K == 3) ? a->arq_rc : 0;
    const int s2 = (rc != K31_ARQ_RC_NONE) ? a->arq_s2 : 0;
    const int pure = (rc == K31_ARQ_RC_NONE && !a->exp_fmt && K >= 2 && K <= 4);
    const void* fn = 0;
    if (pure) {
        fn = (const void*)moe_tabg[K - 2][G - 1][DN];
    } else if (K == K31_GTCQ32_K) {
        fn = (const void*)moe_tabg_gtcq32[G - 1][DN];
    } else if (K == 1) {
        fn = (const void*)moe_tabg_exl3k1[G - 1][DN];
    } else if (K == K31_GTCQ32_1B_K) {
        fn = (const void*)moe_tabg_gtcq1b[G - 1][DN];
    } else if (K == K31_CF8_MULTI_K) {
        fn = (const void*)moe_tabg_cf8_multi[G - 1][DN];
    } else if (moe_is_cf8(K)) {
        fn = (const void*)moe_tabg_cf8[K - K31_CF8_K(4)][G - 1][DN];
    } else if (rc == K31_ARQ_RC_NONE) {
        fn = (const void*)moe_tabg_ef[K - 2][G - 1][DN];
    } else if (K == 3) {
        fn = (rc == K31_ARQ_RC_PAIR_TCQ) ? (const void*)moe_tabg_arqpt3[G - 1][DN]
           : (rc == K31_ARQ_RC_TRELLIS_R2) ? (const void*)moe_tabg_arqr2_k3[G - 1][DN]
                                           : (const void*)moe_tabg_arq3[G - 1][DN];
    } else {
        fn = (rc == K31_ARQ_RC_TRELLIS_R2) ? (const void*)moe_tabg_arqr2[G - 1][DN]
           : s2 ? (const void*)moe_tabg_arq2[G - 1][DN]
                : ((G == 1 && a->arq_gn == 128) ? (const void*)moe_tabg_arq128[rc - 1][DN]
                                                : (const void*)moe_tabg_arq[rc - 1][G - 1][DN]);
    }
    const int smem = moe_smem_g(p, K, m, rc, a->arq_gn, s2), block = (p->NBC * p->WPN + 1) * 32, grid = a->umax * (DN ? 1 : 2) * p->ng * p->S;
    if (smem > 96 * 1024 || block > MOE_THREADS || p->NSL > 7 || (DN && (p->WPN != 1 || p->S != 1))) return K31_ERR_ARG;
    int e = moe_smem_ok(fn, smem);
    if (e) return e;
#ifdef MOE_PROF
    a->prof = moe_prof_dev ? moe_prof_dev + (size_t)(DN ? 1 : 0) * MOE_PROF_CTAS * 16 : 0;
#endif
    if (moe_ov("K31_MOE_VERBOSE")) {
        int occ = -1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block, (size_t)smem);
        fprintf(stderr, "moe %s M=%d units<=%d grid=%d block=%d smem=%d occ=%d/SM S=%d KC=%d NBC=%d WPN=%d KG=%d NSL=%d full=%d xs=%d ng=%d G=%d\n",
                DN ? "down" : "gate/up", a->M, a->umax, grid, block, smem, occ, p->S, p->KC, p->NBC, p->WPN, p->KG, p->NSL, p->full,
                p->xs, p->ng, G);
    }
    void* av[1] = {pure ? (void*)static_cast<moe_args*>(a) : (void*)a};
    return moe_launch(fn, av, dim3((unsigned)grid, 1, 1), block, smem, s);
}

// SMEM of the prefill kernels: [mbar 128][ring NSL x (KG rows + 16)][inputs in fragment order: 8 groups x k steps x 256 B,
// two 8-step slab buffers (gate/up) or one of the whole k range (down)]; gate/up after the walk: [8 rows][n] fp32 from
// the start of the ring
static int moe_smem_b(const moe_kp* p, int K, int DN, int rb, int nxb = 2, int rc = 0, int gn = 128, int s2 = 0) {
    const int rp = p->full ? (p->n / 16) * 32 * K : p->NBC * 32 * K + 16;
    const int nb_pass = p->NBC >> 3;
    const int slb = p->KG * rp + 16 + (rc ? (nb_pass * p->KG * (moe_arq_rb(rc) + (s2 ? 256 : 0)) + (gn == 1 ? nb_pass * 256 : 0)) : 0);
    const int nb_tot = DN ? (((p->nst > 0 ? p->nst : p->NBC * p->ng) + 7) >> 3) : (p->n >> 7);
    const int d1s_b = (rc && gn != 1) ? ((1 + s2) * (((nb_tot * (p->k >> 7) * (gn == 16 ? 8 : 1) * 2) + 15) & ~15)) : 0;
    const int A = p->NSL * slb + (rb / 8) * (DN ? p->k / 16 : nxb * 8) * 256 + d1s_b, B = DN ? 0 : 8 * p->n * 4;
    return EXL3_MBAR_B + (A > B ? A : B);
}
// ring of the down strip kernel: 3 slots of a whole slab (8 row pieces); where the input buffer of a unit above 96 rows
// leaves no room for them in the CTA's SMEM (99 KB on this GPU), slots of 4 pieces
static void moe_down_ring(moe_kp* p, int K, int rb, int rc = 0, int gn = 128, int s2 = 0) {
    p->KG = 8;
    p->NSL = moe_ov("K31_MOE_NSLD") > 0 ? moe_ov("K31_MOE_NSLD") : 3;
    if (moe_smem_b(p, K, 1, rb, 2, rc, gn, s2) > moe_smax && p->NSL > 2) p->NSL = 2;
    if (rb > 64 && moe_smem_b(p, K, 1, rb, 2, rc, gn, s2) > moe_smax) p->KG = 4;
}
// DN: 0 = gate/up launch, 1 = down launch, 2 = the merged launch (a->kp = gate/up plan, a->kp2 = down plan)
static int moe_big(moe_args_arq* a, int K, int DN, cudaStream_t s) {
    const moe_kp* p = &a->kp;
    if (K < 1 || K > 4) return K31_ERR_ARG;              // the strip kernels are compiled for K = 1, 2, 3 and 4
    const int lg = a->rb > 64;                           // the large-unit kernels
    const int rc = (K == 2 || K == 3) ? a->arq_rc : 0;
    const int s2 = (rc != K31_ARQ_RC_NONE) ? a->arq_s2 : 0;
    const int pure = (rc == K31_ARQ_RC_NONE && !a->exp_fmt);
    const void* fn = 0;
    if (pure) {
        fn = (const void*)moe_tabb[K - 1][lg][DN];
    } else if (rc == K31_ARQ_RC_NONE) {
        fn = (const void*)moe_tabb_ef[K - 1][lg][DN];
    } else if (K == 3) {
        fn = (rc == K31_ARQ_RC_PAIR_TCQ) ? (const void*)moe_tabb_arqpt3[DN]
           : (rc == K31_ARQ_RC_TRELLIS_R2) ? (const void*)moe_tabb_arqr2_k3[DN]
                                           : (const void*)moe_tabb_arq3[DN];
    } else {
        fn = (rc == K31_ARQ_RC_TRELLIS_R2) ? (const void*)moe_tabb_arqr2[DN]
           : s2 ? (const void*)moe_tabb_arq2[DN] : (const void*)moe_tabb_arq[rc - 1][DN];
    }
    int smem = moe_smem_b(p, K, DN == 1, a->rb, DN != 1 && a->rot && a->xb3 ? 3 : 2, rc, a->arq_gn, s2), block = (p->NBC + 1 + (DN != 1 && a->rot ? MOE_NR : 0)) * 32, grid = a->umax * (DN == 1 ? 1 : 2);
    if (p->NSL > 7 || (DN == 1 ? p->KG != 8 && !(lg && p->KG == 4) : p->KG != 4 && !(p->KG == 8 && !lg))) return K31_ERR_ARG;
    if (DN == 2) {
        const int sm2 = moe_smem_b(&a->kp2, K, 1, a->rb, 2, rc, a->arq_gn, s2);
        if (sm2 > smem) smem = sm2;
        if (a->kp2.NSL > 7 || (a->kp2.KG != 8 && !(lg && a->kp2.KG == 4)) || (a->kp2.NBC != MOE_BDN && a->kp2.NBC != MOE_BDN2) || p->NBC != MOE_BGU) return K31_ERR_ARG;
        grid = 3 * (a->umax + a->lag);
    }
    if (smem > moe_smax) return K31_ERR_ARG;
    int e = moe_smem_ok(fn, smem);
    if (e) return e;
#ifdef MOE_PROF
    a->prof = moe_prof_dev && DN < 2 && grid <= MOE_PROF_CTAS ? moe_prof_dev + (size_t)DN * MOE_PROF_CTAS * 16 : 0;
#endif
    if (moe_ov("K31_MOE_VERBOSE")) {
        int occ = -1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block, (size_t)smem);
        fprintf(stderr, "moe prefill %s M=%d rb=%d units<=%d grid=%d block=%d smem=%d occ=%d/SM strips=%d passes=%d KG=%d NSL=%d\n",
                DN == 2 ? "gate/up + down (merged)" : DN ? "down" : "gate/up", a->M, a->rb, a->umax, grid, block, smem, occ, p->NBC, p->ng,
                p->KG, p->NSL);
    }
    void* av[1] = {pure ? (void*)static_cast<moe_args*>(a) : (void*)a};
    return moe_launch(fn, av, dim3((unsigned)grid, 1, 1), block, smem, s);
}

// MXFP4 experts: strip kernels, combine and moe_experts_mx for layers with fmt = K31_MOE_FMT_MX4
#include "moe_mx4.cuh"

extern "C" int k31_moe_prefetch(const k31_moe_layer* L, const int32_t* ridx, int M, cudaStream_t stream) {
    if (!L || !L->experts || !ridx) return K31_ERR_ARG;
    if (M <= 0) return K31_OK;
    if (M > MOE_MMAX) return K31_ERR_ARG;
    moe_init();
    int tb_tile_pf = (L->fmt == K31_MOE_FMT_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_CF8)
                         ? K31_GTCQ32_TILE_BYTES
                         : ((L->fmt == K31_MOE_FMT_MIX_1B_EXL3 || L->fmt == K31_MOE_FMT_MIX_1B_GTCQ || L->fmt == K31_MOE_FMT_GTCQ32_1B ||
                             L->K == 1 || L->K == K31_GTCQ32_1B_K)
                                ? 32 : 32 * L->K);
    int P = M * MOE_TOPK, E = L->n_experts, tb = (L->d / 16) * (L->i / 16) * tb_tile_pf, d = L->d, i = L->i, vec = P <= 64;
    if (L->fmt == K31_MOE_FMT_MX4) { tb = (int)mx4_bytes(L->d, L->i); vec = 0; }       // MX4T slices, no scale vectors
    const k31_moe_expert* tab = L->experts;
    if (L->fmt != K31_MOE_FMT_MX4 && (L->K == 2 || L->K == 3) && L->arq.rc != K31_ARQ_RC_NONE) {
        moe_arq_touch aq;
        moe_fill_arq_touch(L, &aq);
        void* args[10] = {(void*)&ridx, &P, &E, (void*)&tab, &tb, &tb, &d, &i, &vec, (void*)&aq};
        return moe_launch((const void*)moe_k_touch_arq, args, dim3(1, 1, 1), MOE_RT, 0, stream);
    }
    void* args[9] = {(void*)&ridx, &P, &E, (void*)&tab, &tb, &tb, &d, &i, &vec};
    return moe_launch((const void*)moe_k_touch, args, dim3(1, 1, 1), MOE_RT, 0, stream);
}

extern "C" int k31_moe_experts_dev(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                   int M, float* y, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return k31_moe_experts_dev16(L, lat, ridx, rw, M, y, 0, ws, ws_bytes, stream);
}
static int moe_experts(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                       const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                       const void* wroute = 0, int phase = 0, int fsel = 0);
static int moe_experts_mix(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                           const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                           const void* wroute, int phase);
static int moe_experts_mix_gtcq(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                                const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                                const void* wroute, int phase);
static int moe_experts_mix_cf8(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                               const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                               const void* wroute, int phase);
static int moe_experts_mix_1b(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                              const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                              const void* wroute, int phase);
extern "C" int k31_moe_experts_dev16(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                     int M, float* y, const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream) {
    return moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0);
}
extern "C" int k31_moe_experts_dev16_split(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                           int M, const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int* deferred) {
    if (!y16 || !deferred) return K31_ERR_ARG;
    *deferred = 0;
    return moe_experts(L, lat, ridx, rw, M, 0, y16, ws, ws_bytes, stream, 1, deferred);
}
// the combine of rows [m0, m1) of a call made with k31_moe_experts_dev16_split (*deferred = 1): the same kernel and
// arithmetic as the call's own combine (a row's bits do not depend on the launch it is in); the stream must be the call's
extern "C" int k31_moe_combine16_rows(const k31_moe_layer* L, const int32_t* ridx, const float* rw, int M, int m0, int m1,
                                      const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (!L || !L->experts || !ridx || !rw || !y16 || !ws || M <= 16 || M > MOE_MMAX || m0 < 0 || m1 > M || m1 <= m0) return K31_ERR_ARG;
    if (ws_bytes < k31_moe_workspace_bytes(L, M)) return K31_ERR_ARG;          // the deferred form needs the whole plane
    moe_init();
    const int d = L->d;
    const int pf = moe_pfmt(L, M);
    const float* pec = (const float*)((char*)ws + moe_ws_fixed(L, M));
    const __half* psc = pf == 2 ? (const __half*)((const char*)pec + moe_al((size_t)M * MOE_TOPK * d)) : 0;
    int ld = d, c0_ = 0, nc_ = d, d_ = d, M_ = m1 - m0, m0_ = m0;
    const k31_moe_expert* tab = L->experts;
    float* y = 0;
    k31_moe_y16 yb_ = *y16;
    void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
    const int skz = L->skip && moe_skipz;
    const void* fn = L->fmt == K31_MOE_FMT_MX4 ? moe_mx_cmb_fn[L->skip ? 1 : 0][1][pf]
                   : L->fmt == K31_MOE_FMT_MIX ? (skz ? moe_mix_cmb_fz_fn[1][pf] : moe_mix_cmb_fn[L->skip ? 1 : 0][1][pf])
                   : (skz ? moe_cmb_fz_fn[1][pf] : moe_cmb_fn[L->skip ? 1 : 0][1][pf]);
    return moe_launch(fn, args, dim3((unsigned)((M_ * (d / 128) + 7) / 8), 1, 1), 256, 0, stream);
}
// phase: 0 = the whole call; 1 = the route only (units, members, x16 into ws); 2 = gate/up
// and down only, into this workspace's g13 / plane, with the route of the workspace `wroute` (same layer shape and M), no
// combine (k31_moe_experts_multi)
static int moe_experts(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                       const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                       const void* wroute, int phase, int fsel) {
    if (!L || !L->experts || !lat || !ridx || !rw || (!y && !y16 && !phase && !fsel)) return K31_ERR_ARG;
    if (phase >= 2 && !wroute) return K31_ERR_ARG;
    if (y16) {      // prefill only; segments cover [0, M) in order, 16-byte aligned bases
        if (M <= 16 || y16->n < 1 || y16->n > K31_MOE_Y16_MAX || y16->row0[0] != 0 || y16->row0[y16->n] != M) return K31_ERR_ARG;
        for (int s = 0; s < y16->n; s++)
            if (!y16->base[s] || ((uintptr_t)y16->base[s] & 15) || y16->row0[s + 1] <= y16->row0[s]) return K31_ERR_ARG;
    }
    if (M <= 0) return K31_OK;
    if (((L->K < 1 || L->K > 4) && L->K != K31_GTCQ32_K && L->K != K31_GTCQ32_1B_K && !moe_is_cf8(L->K)) || M > MOE_MMAX) return K31_ERR_ARG;
    if (!ws || ws_bytes < k31_moe_workspace_min_bytes(L, M) || ((uintptr_t)ws & 255) || ((uintptr_t)lat & 3) || ((uintptr_t)y & 3))
        return K31_ERR_ARG;
    moe_init();
    if (L->fmt == K31_MOE_FMT_MIX && !fsel)              // both forms in one table: moe_experts_mix
        return moe_experts_mix(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, defer, deferred, wroute, phase);
    if (L->fmt == K31_MOE_FMT_MIX_GTCQ32 && !fsel)       // mixed EXL3 + ARQ-GTCQ32-ALU7
        return moe_experts_mix_gtcq(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, defer, deferred, wroute, phase);
    if (L->fmt == K31_MOE_FMT_MIX_CF8 && !fsel)          // mixed multi-rate ARQ-GTCQ-CF8 + ARQ-GTCQ32-ALU7
        return moe_experts_mix_cf8(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, defer, deferred, wroute, phase);
    if ((L->fmt == K31_MOE_FMT_MIX_1B_EXL3 || L->fmt == K31_MOE_FMT_MIX_1B_GTCQ) && !fsel)
        return moe_experts_mix_1b(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, defer, deferred, wroute, phase);
    if (L->fmt == K31_MOE_FMT_MX4)                       // MXFP4 experts: their own kernels (moe_mx4.cuh)
        return moe_experts_mx(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, defer, deferred, wroute, phase);
    const int ef_part = (fsel & 0x100) ? 1 : 0;
    fsel &= 0xff;
    const int K = L->K, P = M * MOE_TOPK, d = L->d, i = L->i;
    const int has_arq = ((K == 2 || K == 3) && L->arq.rc != K31_ARQ_RC_NONE);
    const int need_arq_args = has_arq || L->exp_fmt != 0 || ef_part || K == 1 || K == K31_GTCQ32_K || K == K31_GTCQ32_1B_K || moe_is_cf8(K);
    moe_args_arq a;
    if (need_arq_args) {
        memset(&a, 0, sizeof(moe_args_arq));
        a.exp_fmt = L->exp_fmt;
        a.cf8_fi = L->cf8_fi;
        a.ef_part = ef_part;
    } else {
        memset(static_cast<moe_args*>(&a), 0, sizeof(moe_args));
        a.exp_fmt = 0;
        a.cf8_fi = 0;
        a.ef_part = 0;
        a.arq_rc = 0;
        a.arq_gn = 0;
        a.arq_s2 = 0;
    }
    a.fsel = fsel;                                       // (K31_MOE_FMT_MIX / MIX_GTCQ32 / MIX_CF8)
    a.tab = L->experts; a.lat = lat;
    a.M = M;
    a.dbg = moe_ov("K31_MOE_DBG");
    a.ma = EXL3_MCG_AND; a.mx = EXL3_MCG_XOR;
    if (has_arq) {
        a.arq_rc = L->arq.rc;
        a.arq_gn = L->arq.gn;
        a.arq_s2 = (K == 2 && L->arq.rtab2[0] != 0) ? 1 : 0;
        for (int j = 0; j < 3; j++) { a.rtab[j] = L->arq.rtab[j]; a.rtab2[j] = L->arq.rtab2[j]; }
        a.nbr[0] = a.nbr[1] = L->arq.nbr_gu; a.nbr[2] = L->arq.nbr_dn;
        a.d1_pool[0] = a.d1_pool[1] = L->arq.gu_pool.d1;   a.d1_pool[2] = L->arq.dn_pool.d1;
        a.d1s_pool[0] = a.d1s_pool[1] = L->arq.gu_pool.d1s; a.d1s_pool[2] = L->arq.dn_pool.d1s;
        moe_lookup_arq_ext(L, a.d1_ext, a.d1s_ext);
        a.slot_words[0] = a.slot_words[1] = L->arq.gu_pool.slot_words;     a.slot_words[2] = L->arq.dn_pool.slot_words;
        a.scale_stride[0] = a.scale_stride[1] = L->arq.gu_pool.scale_stride_h; a.scale_stride[2] = L->arq.dn_pool.scale_stride_h;
    } else {
        a.d1_ext[0] = a.d1_ext[1] = a.d1_ext[2] = nullptr;
        a.d1s_ext[0] = a.d1s_ext[1] = a.d1s_ext[2] = nullptr;
    }
    a.umax = moe_umax(L, M);
    char* w = (char*)ws;
    a.g13 = (__nv_bfloat16*)w;
    a.units = (const int4*)(w + moe_al((size_t)P * i * 4));
    a.nunits = (const int*)((const char*)a.units + moe_al((size_t)a.umax * 16));
    a.members = (const int32_t*)((const char*)a.nunits + 256);
    a.gp = (float*)((char*)a.members + moe_al((size_t)P * 4));
    // the route's lists. Phase 2: the members and x16 of the workspace `wroute` (read only), but the units and their count
    // from this workspace: k31_moe_experts_multi copies them there, because the merged gate/up + down launch counts a unit's
    // finished gate/up CTAs in units[u].w (a shared array would let one slice's down CTAs start on another slice's count)
    // decode (M <= 16, no merged launch: nothing writes units[u].w): phases 2 and 3 read the units and their
    // count from `wroute` too (k31_moe_experts_multi_dec: no copies). Phase 3 = phase 2 and this workspace's own combine
    const char* wr = phase >= 2 ? (const char*)wroute : w;
    if (phase >= 2) {
        const int4* un_r = (const int4*)(wr + moe_al((size_t)P * i * 4));
        a.members = (const int32_t*)((const char*)un_r + moe_al((size_t)a.umax * 16) + 256);
        if (M <= 16) { a.units = un_r; a.nunits = (const int*)((const char*)un_r + moe_al((size_t)a.umax * 16)); }
    }
    const int prefill = M > 16;
    // prefill: units of up to a.rb rows (64) with the strip kernels (moe_big_body) when the shapes fit them (gate/up output = 24
    // strips, down output a multiple of 16 strips); else units of 16 rows with the grouped kernels (two mma a tile).
    // decode / verify: 8 rows a unit (one mma a tile: the 72-register kernel, several CTAs an SM; an expert routed by more
    // than 8 of the <= 16 rows becomes two units)
    const int big = prefill && moe_bigshape(L);
    const size_t esz = moe_esz(L, M);                    // bytes of a pair-plane element (int8 plane: + its scales)
    a.ph = moe_pfmt(L, M);
    // unit size of the strip kernels: MOE_RB_DEF rows; K31_MOE_RB (multiple of 8, 8..MOE_RBMAX) overrides. It changes no
    // result bit (a row's sums do not depend on its unit), only how often a trellis is decoded and the SMEM of a CTA
    a.rb = MOE_RB_DEF;
    // input rotation of gate/up on the tensor unit (rotation warps + x16); K31_MOE_ROT=0: by the strip warps in fp32 as
    // before stage 2e (other roundings: y differs by ~1e-4 of a row's rms)
    { const char* e_ = getenv("K31_MOE_ROT"); a.rot = big && !(e_ && atoi(e_) == 0); }
    { const char* e_ = getenv("K31_MOE_XB3"); a.xb3 = a.rot && !(e_ && atoi(e_) == 0); }
    // the rotation warps' operands: from x16 (the latents once as fp16, written by the route launch: + 2 x 2 M d bytes
    // of DRAM traffic before gate/up starts, fewer instructions in the rotation warps) for calls of MOE_X16_M rows and
    // more, where the SMs bound the call; below, where DRAM bounds it, converted from lat on the fly. The same bits.
    // K31_MOE_X16 = 0 | 1: never | always.
    a.x16 = a.rot && moe_x16_bytes(L, M) ? (const uint2*)(wr + moe_ws_fixed(L, M) - moe_x16_bytes(L, M)) : 0;
    if (big) { const int rbo = moe_ov("K31_MOE_RB"); if (rbo >= 8 && rbo <= (a.arq_rc ? 64 : MOE_RBMAX) && rbo % 8 == 0) a.rb = rbo; }
    if (a.rb > 64) a.xb3 = 0;                            // three slab buffers of a large unit do not fit the CTA's SMEM
    if (K == 3 && a.arq_rc == K31_ARQ_RC_TRELLIS_R2) a.xb3 = 0; // K=3 + R2(2b) gate/up ring needs 2 slab buffers to fit 101 KB SMEM
    const int mrow = big ? a.rb : prefill ? MOE_RU : (M < 8 ? M : 8);
    if (big) a.umax = (P < L->n_experts ? P : L->n_experts) + P / a.rb;        // <= moe_umax: the lists fit the workspace
    if (prefill && moe_pf_n_act > 0 && moe_pf_act_pairs >= 0) {
        const int ru_b = big ? a.rb : MOE_RU;
        int ut = (moe_pf_act_pairs < moe_pf_n_act ? moe_pf_act_pairs : moe_pf_n_act) + moe_pf_act_pairs / ru_b;
        if (ut < 1) ut = 1;
        if (ut < a.umax) a.umax = ut;
    }
    int e;
    // --- route (unit lists); phase 2: made by the call of phase 1 (wroute)
    if (phase < 2) {
        static int compact_1b = -1;
        if (compact_1b < 0) { const char* v = getenv("K31_MOE_COMPACT_1B"); compact_1b = !(v && atoi(v) == 0); }
        const int want_ef_part = compact_1b && L->exp_fmt != 0 &&
            (L->fmt == K31_MOE_FMT_MIX_1B_EXL3 || L->fmt == K31_MOE_FMT_MIX_1B_GTCQ || L->fmt == K31_MOE_FMT_MIX_GTCQ32);
        int P_ = P, E_ = L->n_experts, ru_ = mrow;
        int bal_ = (big && !moe_ov("K31_MOE_NOBAL") ? 1 : 0) | (L->fmt == K31_MOE_FMT_MIX ? 2 : 0) | (want_ef_part ? 4 : 0), M_ = M;
        const __nv_bfloat16* lat_ = lat; uint2* x16_ = (uint2*)a.x16;
        const uint8_t* ef_rt = L->exp_fmt;
        // rot: + CTAs that write x16 (8 (row, slab) jobs a warp); skipped when caller guarantees ws[0]'s x16 is already populated
        const int skip_x16 = (moe_pf_reuse_x16 && a.x16 != 0);
        const int nx = (a.x16 && !skip_x16) ? (M * (d >> 7) + 8 * (MOE_RT / 32) - 1) / (8 * (MOE_RT / 32)) : 0;
        if (skip_x16) x16_ = 0;
        int4* un = (int4*)a.units; int* nu = (int*)a.nunits; int32_t* mem = (int32_t*)a.members;
        const k31_moe_expert* tab = L->experts;
        int tb_tile = (L->fmt == K31_MOE_FMT_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_GTCQ32 || L->fmt == K31_MOE_FMT_MIX_CF8)
                          ? K31_GTCQ32_TILE_BYTES
                          : ((L->fmt == K31_MOE_FMT_MIX_1B_EXL3 || L->fmt == K31_MOE_FMT_MIX_1B_GTCQ || L->fmt == K31_MOE_FMT_GTCQ32_1B ||
                              K == 1 || K == K31_GTCQ32_1B_K)
                                 ? 32 : 32 * K);
        int tb13 = (d / 16) * (i / 16) * tb_tile, tb2 = tb13, d_ = d, i_ = i, vec = P <= 64 && !moe_ov("K31_MOE_NOVEC");
        if ((moe_rt_tt || moe_rt_tt_arq) && nx) return K31_ERR_ARG; // route_n: decode only (its blocks past 0 touch, no x16)
        if (moe_rt_tt_arq) {
            void* args[19] = {(void*)&ridx, &P_, &E_, &ru_, &bal_, &un, &nu, &mem, (void*)&tab, &tb13, &tb2, &d_, &i_, &vec, (void*)&lat_, &x16_, &M_,
                              (void*)moe_rt_tt_arq, (void*)&ef_rt};
            e = moe_launch((const void*)moe_k_route_n_arq, args, dim3((unsigned)(1 + moe_rt_tt_arq->n), 1, 1), MOE_RT, 0, stream);
        } else if (moe_rt_tt) {
            void* args[19] = {(void*)&ridx, &P_, &E_, &ru_, &bal_, &un, &nu, &mem, (void*)&tab, &tb13, &tb2, &d_, &i_, &vec, (void*)&lat_, &x16_, &M_,
                              (void*)moe_rt_tt, (void*)&ef_rt};
            e = moe_launch((const void*)moe_k_route_n, args, dim3((unsigned)(1 + moe_rt_tt->n), 1, 1), MOE_RT, 0, stream);
        } else if (a.arq_rc != K31_ARQ_RC_NONE) {
            moe_arq_touch aq;
            moe_fill_arq_touch(L, &aq);
            void* args[19] = {(void*)&ridx, &P_, &E_, &ru_, &bal_, &un, &nu, &mem, (void*)&tab, &tb13, &tb2, &d_, &i_, &vec, (void*)&lat_, &x16_, &M_,
                              (void*)&aq, (void*)&ef_rt};
            e = moe_launch((const void*)moe_k_route_arq, args, dim3((unsigned)(1 + nx), 1, 1), MOE_RT, 0, stream);
        } else {
            void* args[18] = {(void*)&ridx, &P_, &E_, &ru_, &bal_, &un, &nu, &mem, (void*)&tab, &tb13, &tb2, &d_, &i_, &vec, (void*)&lat_, &x16_, &M_,
                              (void*)&ef_rt};
            e = moe_launch((const void*)moe_k_route, args, dim3((unsigned)(1 + nx), 1, 1), MOE_RT, 0, stream);
        }
        if (e) return e;
    }
    if (phase == 1) return K31_OK;
    // --- gate / up: nct = 2 umax GEMVs (unit, w1 | w3). CTAs that fit the GPU at once run as one wave (later waves pack
    // two CTAs on the SMs that got free first while others idle):
    //   3 nct <= 2 nsm (M = 1): 3 k splits, 12 consumer warps: two CTAs on every SM
    //   3 nct <= 4 nsm (M = 2): 3 k splits, 6 consumer warps: four CTAs on every SM
    //   nct <= 2 nsm (M = 3): one CTA a GEMV, 12 consumer warps
    //   nct <= 4 nsm (M = 4..6): one CTA a GEMV, 6 consumer warps: four CTAs fit an SM
    //   more: one CTA a GEMV, 12 consumer warps, waves of 2 nsm
    int s1 = 1, cw1 = EXL3_MAXCW;
    if (!prefill) {
        const int nct = 2 * a.umax;
        if (3 * nct <= 2 * moe_nsm) s1 = 3;
        else if (3 * nct <= 4 * moe_nsm) { s1 = 3; cw1 = 6; }
        else if (nct > 2 * moe_nsm && nct <= 4 * moe_nsm) cw1 = 6;
    }
    if (moe_ov("K31_MOE_S1") > 0) s1 = moe_ov("K31_MOE_S1");
    if (moe_ov("K31_MOE_CW1") > 0) cw1 = moe_ov("K31_MOE_CW1");
    if (M > 2 || s1 > MOE_SMAX) s1 = M > 2 ? 1 : MOE_SMAX;          // the workspace holds partials only for M <= 2
    // n blocks of 3 a CTA (n groups), so the CTA stays within MOE_THREADS;
    // i = 384 (the TP slices): 3 = all of them, the plan of before
    const int nbc1 = i / 128 > 3 ? 3 : i / 128;
    moe_plan(&a.kp, K, d, i, s1, nbc1, 0, i / 128, cw1, cw1 <= 6 ? 18480 : 49152, a.arq_rc, a.arq_gn, a.arq_s2);
    a.early = a.kp.S == 1 && !moe_ov("K31_MOE_NOEARLY");
    if (big) {                                           // whole trellis rows, 4 a ring slot, 4 slots in flight
        a.kp.NBC = MOE_BGU; a.kp.WPN = 1; a.kp.ng = 1; a.kp.KG = 4; a.kp.NSL = moe_ov("K31_MOE_NSLB") > 0 ? moe_ov("K31_MOE_NSLB") : 4;
        // K31_MOE_KGB=8: ring slots of a whole slab (8 trellis rows), 3 of them: half the slot
        // hand-shakes of the walk; 64-row units only (the large-unit kernels keep 4)
        if (moe_ov("K31_MOE_KGB") == 8 && a.rb <= 64 && !a.arq_rc) { a.kp.KG = 8; if (moe_ov("K31_MOE_NSLB") <= 0) a.kp.NSL = 3; }
        if (a.kp.NSL > 4) a.xb3 = 0;                     // the xb3 mbarriers sit at slots 8..13 (ring mbarriers: 0 .. 2 NSL - 1)
        a.kp.full = 1; a.kp.xs = 1;
        if (a.kp.NSL > 3 && moe_smem_b(&a.kp, K, 0, a.rb, a.rot && a.xb3 ? 3 : 2, a.arq_rc, a.arq_gn, a.arq_s2) > moe_smax)
            a.kp.NSL = 3;
    }
    const int only = moe_ov("K31_MOE_ONLY");             // debug: 1 = gate/up only, 2 = down + combine only, 3 = combine only
    // the pair plane: whole, or column chunks as the workspace allows
    char* pe0 = w + moe_ws_fixed(L, M);
    const size_t room = ws_bytes - moe_ws_fixed(L, M);
    const int nbc = moe_nbc_dn(L, M), gran = big ? MOE_BDN * 16 : nbc * 128;   // chunk granularity (columns a CTA / a pass)
    const int dn_w = moe_ov("K31_MOE_BDN") == MOE_BDN2 ? MOE_BDN2 : MOE_BDN;   // down strip warps with the whole plane (24: opt-in, no gain)
    int cc = d;                                          // columns a chunk (multiple of gran)
    if (a.ph == 2) { if (moe_pbytes(L, M, (size_t)P, d) > room) return K31_ERR_ARG; }     // int8 plane: whole plane only
    else {
        while ((size_t)P * cc * esz > room && cc > gran) cc = ((cc / 2 + gran - 1) / gran) * gran;
        if ((size_t)P * cc * esz > room) return K31_ERR_ARG;
    }
    a.pe = (float*)pe0;
    a.psc = a.ph == 2 ? (__half*)(pe0 + moe_al((size_t)P * d)) : 0;
    // prefill with the whole plane: gate/up and down in one launch. Alone, gate/up is bound by the SMs' instruction rate
    // (DRAM half idle) and down by memory (w2 + the plane; SMs half idle); side by side they fill both. A unit's down CTA
    // is launched `lag` units (three waves of 48 CTAs) after its gate/up CTAs and waits for their done count.
    const int merged = big && cc == d && !only && !moe_ov("K31_MOE_NOMERGE");
    if (phase >= 2 && (cc != d || only)) return K31_ERR_ARG;            // the multi-slice combine reads whole planes
    if (merged) {
        moe_plan(&a.kp2, K, i, d, 1, nbc, 0, d / 128, nbc, 49152, a.arq_rc, a.arq_gn, a.arq_s2);
        a.kp2.NBC = dn_w; a.kp2.WPN = 1; a.kp2.ng = (d / 16 + dn_w - 1) / dn_w; a.kp2.nst = d / 16; a.kp2.full = 0; a.kp2.xs = 0;
        moe_down_ring(&a.kp2, K, a.rb, a.arq_rc, a.arq_gn, a.arq_s2);
        a.kp2.ldpe = d;
        a.lag = moe_ov("K31_MOE_LAG") > 0 ? moe_ov("K31_MOE_LAG") : (fsel ? 32 : 48);
        e = moe_big(&a, K, 2, stream);
        if (e) return e;
    } else if (only != 2 && only != 3) {
        e = big ? moe_big(&a, K, 0, stream) : moe_grouped(&a, K, 0, mrow, stream);
        if (e) return e;
        if (a.kp.S > 1) {
            const float* gp = a.gp; int S_ = a.kp.S, n_ = i, P_ = P;
            const k31_moe_expert* tab = L->experts; __nv_bfloat16* g13 = a.g13;
            int fs_ = fsel;
            if (L->exp_fmt) {
                const uint8_t* ef_ = L->exp_fmt;
                void* args[9] = {(void*)&gp, &S_, &n_, &P_, (void*)&tab, (void*)&ridx, &g13, &fs_, (void*)&ef_};
                e = moe_launch((const void*)moe_k_reduce_ef, args, dim3((unsigned)((P * 2 * (i / 128) + 7) / 8), 1, 1), 256, 0, stream);
            } else {
                void* args[8] = {(void*)&gp, &S_, &n_, &P_, (void*)&tab, (void*)&ridx, &g13, &fs_};
                e = moe_launch((const void*)moe_k_reduce, args, dim3((unsigned)((P * 2 * (i / 128) + 7) / 8), 1, 1), 256, 0, stream);
            }
            if (e) return e;
        }
    }
    if (only == 1) return K31_OK;
    // --- down into the pair plane (unless merged above), each chunk followed by its combine
    for (int c0 = 0; c0 < d; c0 += cc) {
        const int nc = d - c0 < cc ? d - c0 : cc;
        if (!merged && only != 3) {
            moe_plan(&a.kp, K, i, d, 1, nbc, c0 / 128, nc / 128, nbc, 49152, a.arq_rc, a.arq_gn, a.arq_s2);     // one warp an n block: the same sums for every M
            a.kp.ldpe = nc;
            if (big) {                                   // passes of 16 strips, a slab (8 row pieces) a ring slot, 3 slots
                const int w_ = nc == d ? dn_w : MOE_BDN;      // column chunks: the 16-warp plan (chunks are multiples of 256)
                a.kp.NBC = w_; a.kp.WPN = 1; a.kp.ng = (nc / 16 + w_ - 1) / w_; a.kp.nst = nc / 16; a.kp.full = 0; a.kp.xs = 0;
                moe_down_ring(&a.kp, K, a.rb, a.arq_rc, a.arq_gn, a.arq_s2);
            }
            e = big ? moe_big(&a, K, 1, stream) : moe_grouped(&a, K, 1, mrow, stream);
            if (e) return e;
        }
        if (defer && y16 && !y && cc == d && only != 1) { *deferred = 1; return K31_OK; }   // the caller launches the combine by rows
        if (phase == 2 || fsel) return K31_OK;           // k31_moe_experts_multi / moe_experts_mix combine
        const float* pec = a.pe; const __half* psc = a.psc; int ld = nc, c0_ = c0, nc_ = nc, d_ = d, M_ = M, m0_ = 0;
        const k31_moe_expert* tab = L->experts;
        k31_moe_y16 yb_;
        if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
        void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
        const void* fn = (M > 16 && L->skip && moe_skipz) ? moe_cmb_fz_fn[y16 ? 1 : 0][a.ph]
                                                          : moe_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][a.ph];
        e = moe_launch(fn, args, dim3((unsigned)((M * (nc / 128) + 7) / 8), 1, 1), 256, 0, stream);
        if (e) return e;
    }
    return K31_OK;
}

// K31_MOE_FMT_MIX: one call for a table with both forms. One route (the
// EXL3 plan's units: <= 8 rows a unit at decode / verify, <= 64 in prefill; the MXFP4 kernels take units of up to 16 / 64
// rows, so they run on the same lists), the EXL3 experts' gate/up (+ the k-split reduce) and down (fsel 1, moe_experts),
// then the MXFP4 experts' gate/up and down on the same units, members and plane (fsel 2, moe_experts_mx phase 2), then one
// combine taking every slot in its own form (moe_mix_cmb_fn). The two forms' pairs are disjoint in g13 and the plane.
// PDL: every kernel waits for its predecessor before it reads what an earlier kernel wrote; a skipped CTA 0 of a down
// launch waits too (moe_grp_body), so the chain stays transitive. Whole pair plane only. Phases as moe_experts.
// The two stages side by side: after the route the MXFP4 stage runs on a side stream of the caller's stream
// (fork / join with events: graph-capturable, the side stream joins a capture through the fork event), the EXL3 stage on
// the caller's stream, the combine after the join. Measured at decode on the stream (12 nodes, 17,192 MXFP4 experts):
// one after the other 65.6 ms a 1-row step, all EXL3-3 61.1. K31_MOE_MIX_SIDE=0: one stream. k31_moe_mix_prepare(s)
// makes a stream's side stream and events outside any capture (else the first mixed call on it does).
struct moe_side { cudaStream_t p, s; cudaEvent_t fork, join; };
#define MOE_SIDES 256
static moe_side moe_sides[MOE_SIDES];
static int moe_nside = 0, moe_side_on = -1, moe_side_pf = -1;
static pthread_mutex_t moe_side_mu = PTHREAD_MUTEX_INITIALIZER;
static moe_side* moe_side_of(cudaStream_t p) {
    pthread_mutex_lock(&moe_side_mu);
    moe_side* r = 0;
    for (int j = 0; j < moe_nside; j++) if (moe_sides[j].p == p) { r = &moe_sides[j]; break; }
    if (!r && moe_nside < MOE_SIDES) {
        moe_side x; x.p = p;
        int lo = 0, hi = 0, pr = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamGetPriority(p, &pr) != cudaSuccess) pr = lo;
        if (cudaStreamCreateWithPriority(&x.s, cudaStreamNonBlocking, pr) == cudaSuccess &&
            cudaEventCreateWithFlags(&x.fork, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&x.join, cudaEventDisableTiming) == cudaSuccess) { moe_sides[moe_nside] = x; r = &moe_sides[moe_nside++]; }
    }
    pthread_mutex_unlock(&moe_side_mu);
    return r;
}
extern "C" int k31_moe_mix_prepare(cudaStream_t s) { return moe_side_of(s) ? K31_OK : K31_ERR_CUDA; }
static int moe_experts_mix(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                           const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                           const void* wroute, int phase) {
    if (ws_bytes < k31_moe_workspace_bytes(L, M) || moe_ov("K31_MOE_ONLY") || moe_ov("K31_MOE_RB")) return K31_ERR_ARG;
    if (moe_side_on < 0) { const char* v = getenv("K31_MOE_MIX_SIDE"); moe_side_on = !(v && atoi(v) == 0); }
    if (moe_side_pf < 0) { const char* v = getenv("K31_MOE_MIX_SIDE_PF"); moe_side_pf = v ? atoi(v) > 0 : 0; }
    int e;
    if (phase < 2) {                                     // the route, once (the EXL3 plan's units)
        e = moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, 0, 1, 1);
        if (e || phase == 1) return e;
    }
    const void* wr = phase >= 2 ? wroute : ws;           // the lists: this call's route or the multi-slice call's (phase 3: + the combine)
    const int use_side = M > 16 ? moe_side_pf : moe_side_on;
    moe_side* sd = use_side ? moe_side_of(stream) : 0;
    cudaStream_t s2 = stream;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->fork, stream));
        K31_CUDA(cudaStreamWaitEvent(sd->s, sd->fork, 0));
        s2 = sd->s;
    }
    e = moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, wr, 2, 1);          // EXL3 experts
    if (e) return e;
    e = moe_experts_mx(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, s2, 0, 0, wr, 2, 2);            // MXFP4 experts
    if (e) return e;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->join, sd->s));
        K31_CUDA(cudaStreamWaitEvent(stream, sd->join, 0));
    }
    if (phase == 2) return K31_OK;
    if (defer && y16 && !y) { *deferred = 1; return K31_OK; }                  // k31_moe_combine16_rows by rows
    const int d = L->d, pf = moe_pfmt(L, M);
    const float* pec = (const float*)((const char*)ws + moe_ws_fixed(L, M));
    const __half* psc = pf == 2 ? (const __half*)((const char*)pec + moe_al((size_t)M * MOE_TOPK * d)) : 0;
    int ld = d, c0_ = 0, nc_ = d, d_ = d, M_ = M, m0_ = 0;
    const k31_moe_expert* tab = L->experts;
    k31_moe_y16 yb_;
    if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
    void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
    const void* fn = (M > 16 && L->skip && moe_skipz) ? moe_mix_cmb_fz_fn[y16 ? 1 : 0][pf]
                                                      : moe_mix_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][pf];
    return moe_launch(fn, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, stream);
}
// K31_MOE_FMT_MIX table: EXL3 entries as k31_moe_layer_init, MXFP4 entries as k31_moe_layer_init_mx4
extern "C" int k31_moe_layer_init_mix(k31_moe_layer* L, const k31_exl3_mat* mats, const uint8_t* const* blobs, int n_experts, int d, int i) {
    if (!L || !mats || !blobs || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if (i / 16 != MOE_BGU || (i & 127) || d <= 0 || d % (MOE_BDN * 16) || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    if (!h) return K31_ERR_ARG;
    int nabs = 0, nmx = 0, nx3 = 0, K = 0;
    for (int e = 0; e < n_experts; e++) {
        const uint8_t* b[3] = {blobs[e * 3 + 0], blobs[e * 3 + 2], blobs[e * 3 + 1]};        // w1, w3, w2
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]};
        if (b[0] || b[1] || b[2]) {                                                           // MXFP4
            for (int j = 0; j < 3; j++) {
                if (!b[j] || ((uintptr_t)b[j] & 15) || q[j]->trellis) { free(h); return K31_ERR_ARG; }
                h[e].tr[j] = (const int16_t*)b[j]; h[e].suh[j] = (const __half*)b[j]; h[e].svh[j] = (const __half*)b[j];
            }
            nmx++;
        } else if (q[0]->trellis || q[1]->trellis || q[2]->trellis) {                         // EXL3
            for (int j = 0; j < 3; j++) {
                const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
                if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || (K && q[j]->K != K) ||
                    q[j]->K < 2 || q[j]->K > 4 || q[j]->mcg != 1 || ((uintptr_t)q[j]->trellis & 3) || ((uintptr_t)q[j]->suh & 3) ||
                    ((uintptr_t)q[j]->svh & 3) || (const void*)q[j]->suh == (const void*)q[j]->trellis) { free(h); return K31_ERR_ARG; }
                K = q[j]->K;
                h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
            }
            nx3++;
        } else nabs++;                                                                       // absent: zero entry
    }
    if (!nmx || !nx3) { free(h); return K31_ERR_ARG; }
    k31_moe_expert* dtab = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess) { free(h); return K31_ERR_CUDA; }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    free(h);
    if (ce != cudaSuccess) { cudaFree(dtab); return K31_ERR_CUDA; }
    L->experts = dtab; L->n_experts = n_experts; L->d = d; L->i = i; L->K = K;
    L->fmt = K31_MOE_FMT_MIX;
    { const char* e = getenv("K31_MOE_PLANE16"); L->plane16 = e && atoi(e) > 0; }
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

// K31_MOE_FMT_MIX_GTCQ32: one call for mixed EXL3 (hot VRAM) + ARQ-GTCQ32-ALU7 1.50b (dynamic/cold).
// One route, EXL3 stage (fsel=1) on stream + GTCQ32 stage (fsel=2) on side stream, one standard combine in exact slot order.
static int moe_experts_mix_gtcq(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                                const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                                const void* wroute, int phase) {
    if (ws_bytes < k31_moe_workspace_bytes(L, M) || moe_ov("K31_MOE_ONLY")) return K31_ERR_ARG;
    if (moe_side_on < 0) { const char* v = getenv("K31_MOE_MIX_SIDE"); moe_side_on = !(v && atoi(v) == 0); }
    int e;
    if (phase < 2) {
        e = moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, 0, 1, 1);
        if (e || phase == 1) return e;
    }
    const void* wr = phase >= 2 ? wroute : ws;
    moe_side* sd = moe_side_on ? moe_side_of(stream) : 0;
    cudaStream_t s2 = stream;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->fork, stream));
        K31_CUDA(cudaStreamWaitEvent(sd->s, sd->fork, 0));
        s2 = sd->s;
    }
    k31_moe_layer L_ex = *L;
    L_ex.fmt = K31_MOE_FMT_EXL3;
    k31_moe_layer L_gt = *L;
    L_gt.fmt = K31_MOE_FMT_GTCQ32;
    L_gt.K = K31_GTCQ32_K;
    memset(&L_gt.arq, 0, sizeof L_gt.arq);
    static int compact_gt = -1;
    if (compact_gt < 0) { const char* v = getenv("K31_MOE_COMPACT_1B"); compact_gt = !(v && atoi(v) == 0); }
    const int pflag_gt = (compact_gt && L->exp_fmt != 0) ? 0x100 : 0;
    e = moe_experts(&L_ex, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, wr, 2, 1 | pflag_gt);
    if (e) return e;
    e = moe_experts(&L_gt, lat, ridx, rw, M, y, y16, ws, ws_bytes, s2, 0, 0, wr, 2, 2 | pflag_gt);
    if (e) return e;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->join, sd->s));
        K31_CUDA(cudaStreamWaitEvent(stream, sd->join, 0));
    }
    if (phase == 2) return K31_OK;
    if (defer && y16 && !y) { *deferred = 1; return K31_OK; }
    const int d = L->d, pf = moe_pfmt(L, M);
    const float* pec = (const float*)((const char*)ws + moe_ws_fixed(L, M));
    const __half* psc = pf == 2 ? (const __half*)((const char*)pec + moe_al((size_t)M * MOE_TOPK * d)) : 0;
    int ld = d, c0_ = 0, nc_ = d, d_ = d, M_ = M, m0_ = 0;
    const k31_moe_expert* tab = L->experts;
    k31_moe_y16 yb_;
    if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
    void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
    const void* fn = moe_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][pf];
    return moe_launch(fn, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, stream);
}

// K31_MOE_FMT_MIX_CF8: 0.0% EXL3 mixed multi-rate ARQ-GTCQ-CF8 (K2 in 4..8) + Cold ARQ-GTCQ32-ALU7 (1.50b).
// One route, active CF8 rate stages on stream (descending K2: heaviest first) + GTCQ32 stage on side stream, one combine.
static int moe_experts_mix_cf8(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                               const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                               const void* wroute, int phase) {
    if (ws_bytes < k31_moe_workspace_bytes(L, M) || moe_ov("K31_MOE_ONLY")) return K31_ERR_ARG;
    if (moe_side_on < 0) { const char* v = getenv("K31_MOE_MIX_SIDE"); moe_side_on = !(v && atoi(v) == 0); }
    int e;
    if (phase < 2) {
        e = moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, 0, 1, 1);
        if (e || phase == 1) return e;
    }
    const void* wr = phase >= 2 ? wroute : ws;
    moe_side* sd = moe_side_on ? moe_side_of(stream) : 0;
    cudaStream_t s2 = stream;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->fork, stream));
        K31_CUDA(cudaStreamWaitEvent(sd->s, sd->fork, 0));
        s2 = sd->s;
    }
    // Cold GTCQ32 (1.50b) stage on side stream concurrently with Hot CF8 rate stages on main stream
    k31_moe_layer L_gt = *L;
    L_gt.fmt = K31_MOE_FMT_GTCQ32;
    L_gt.K = K31_GTCQ32_K;
    memset(&L_gt.arq, 0, sizeof L_gt.arq);
    e = moe_experts(&L_gt, lat, ridx, rw, M, y, y16, ws, ws_bytes, s2, 0, 0, wr, 2, K31_EXP_FMT_GTCQ32 + 1);
    if (e) return e;

    // Hot CF8 stage: single specialized launch if only 1 rate present, else ONE fused CTA-uniform multi-rate launch!
    if (L->cf8_k2_mask != 0u) {
        k31_moe_layer L_cf = *L;
        memset(&L_cf.arq, 0, sizeof L_cf.arq);
        const uint8_t msk = L->cf8_k2_mask;
        if ((msk & (uint8_t)(msk - 1u)) == 0u) {
            int k2 = 4;
            while (k2 < 8 && !(msk & (uint8_t)(1u << (k2 - 4)))) k2++;
            L_cf.K = K31_CF8_K(k2);
            e = moe_experts(&L_cf, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, wr, 2, (int)K31_EXP_FMT_CF8(k2) + 1);
        } else {
            L_cf.K = K31_CF8_MULTI_K;
            e = moe_experts(&L_cf, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, wr, 2, K31_FSEL_CF8_ANY);
        }
        if (e) return e;
    }
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->join, sd->s));
        K31_CUDA(cudaStreamWaitEvent(stream, sd->join, 0));
    }
    if (phase == 2) return K31_OK;
    if (defer && y16 && !y) { *deferred = 1; return K31_OK; }
    const int d = L->d, pf = moe_pfmt(L, M);
    const float* pec = (const float*)((const char*)ws + moe_ws_fixed(L, M));
    const __half* psc = pf == 2 ? (const __half*)((const char*)pec + moe_al((size_t)M * MOE_TOPK * d)) : 0;
    int ld = d, c0_ = 0, nc_ = d, d_ = d, M_ = M, m0_ = 0;
    const k31_moe_expert* tab = L->experts;
    k31_moe_y16 yb_;
    if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
    void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
    const void* fn = moe_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][pf];
    return moe_launch(fn, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, stream);
}

extern "C" int k31_moe_layer_init_mix_cf8(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int cf8_fi) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if ((d & 127) || (i & 127) || d <= 0 || i <= 0 || i > 4096 || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    uint8_t* hfmt = (uint8_t*)calloc((size_t)n_experts, sizeof(uint8_t));
    if (!h || !hfmt) { free(h); free(hfmt); return K31_ERR_ARG; }
    int nabs = 0;
    uint8_t k2_mask = 0u;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]}; // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { hfmt[e] = K31_EXP_FMT_ABSENT; nabs++; continue; }
        const int ke = q[0]->K;
        if (ke == K31_GTCQ32_K) {
            hfmt[e] = K31_EXP_FMT_GTCQ32;
        } else if (moe_is_cf8(ke)) {
            const int k2 = ke - K31_CF8_K_BASE;
            hfmt[e] = K31_EXP_FMT_CF8(k2);
            k2_mask |= (uint8_t)(1u << (k2 - 4));
        } else {
            free(h); free(hfmt); return K31_ERR_ARG;
        }
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || q[j]->K != ke ||
                ((uintptr_t)q[j]->trellis & 15) || ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h); free(hfmt); return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    uint8_t* dfmt = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess ||
        cudaMalloc((void**)&dfmt, (size_t)n_experts * sizeof(uint8_t)) != cudaSuccess) {
        if (dtab) cudaFree(dtab);
        if (dfmt) cudaFree(dfmt);
        free(h); free(hfmt); return K31_ERR_CUDA;
    }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaMemcpy(dfmt, hfmt, (size_t)n_experts * sizeof(uint8_t), cudaMemcpyHostToDevice);
    free(h); free(hfmt);
    if (ce != cudaSuccess) { cudaFree(dtab); cudaFree(dfmt); return K31_ERR_CUDA; }
    L->experts = dtab; L->exp_fmt = dfmt; L->n_experts = n_experts; L->d = d; L->i = i;
    L->K = K31_CF8_K(6); // nominal K (each stage dispatches its exact K=24..28 or 15)
    L->fmt = K31_MOE_FMT_MIX_CF8;
    L->cf8_fi = cf8_fi ? 1 : 0;
    L->cf8_k2_mask = k2_mask;
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" int k31_moe_layer_init_gtcq32(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if ((d & 127) || (i & 127) || d <= 0 || i <= 0 || i > 4096 || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    if (!h) return K31_ERR_ARG;
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]}; // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { nabs++; continue; }
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n ||
                q[j]->K != K31_GTCQ32_K || ((uintptr_t)q[j]->trellis & 15) || ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h); return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess) { free(h); return K31_ERR_CUDA; }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    free(h);
    if (ce != cudaSuccess) { cudaFree(dtab); return K31_ERR_CUDA; }
    L->experts = dtab; L->n_experts = n_experts; L->d = d; L->i = i; L->K = K31_GTCQ32_K;
    L->fmt = K31_MOE_FMT_GTCQ32;
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" int k31_moe_layer_init_mix_gtcq32(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int exl3_K) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if (exl3_K < 2 || exl3_K > 4 || (d & 127) || (i & 127) || d <= 0 || i <= 0 || i > 4096 || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    uint8_t* hfmt = (uint8_t*)calloc((size_t)n_experts, sizeof(uint8_t));
    if (!h || !hfmt) { free(h); free(hfmt); return K31_ERR_ARG; }
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]}; // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { hfmt[e] = K31_EXP_FMT_ABSENT; nabs++; continue; }
        const int ke = q[0]->K;
        if (ke != exl3_K && ke != K31_GTCQ32_K) { free(h); free(hfmt); return K31_ERR_ARG; }
        hfmt[e] = (ke == K31_GTCQ32_K) ? K31_EXP_FMT_GTCQ32 : K31_EXP_FMT_EXL3;
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            const uintptr_t tr_align = (ke == K31_GTCQ32_K) ? 15u : 3u;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || q[j]->K != ke ||
                (ke != K31_GTCQ32_K && q[j]->mcg != 1) || ((uintptr_t)q[j]->trellis & tr_align) ||
                ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h); free(hfmt); return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    uint8_t* dfmt = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess ||
        cudaMalloc((void**)&dfmt, (size_t)n_experts * sizeof(uint8_t)) != cudaSuccess) {
        if (dtab) cudaFree(dtab);
        if (dfmt) cudaFree(dfmt);
        free(h); free(hfmt); return K31_ERR_CUDA;
    }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaMemcpy(dfmt, hfmt, (size_t)n_experts * sizeof(uint8_t), cudaMemcpyHostToDevice);
    free(h); free(hfmt);
    if (ce != cudaSuccess) { cudaFree(dtab); cudaFree(dfmt); return K31_ERR_CUDA; }
    L->experts = dtab; L->exp_fmt = dfmt; L->n_experts = n_experts; L->d = d; L->i = i; L->K = exl3_K;
    L->fmt = K31_MOE_FMT_MIX_GTCQ32;
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" int k31_moe_layer_update_experts(k31_moe_layer* L, const int32_t* ids, const k31_moe_expert* entries,
                                            const uint8_t* fmts, int count, cudaStream_t stream) {
    if (!L || !L->experts || count < 0) return K31_ERR_ARG;
    if (count == 0) return K31_OK;
    if (!ids || !entries) return K31_ERR_ARG;
    k31_moe_expert* dtab = const_cast<k31_moe_expert*>(L->experts);
    uint8_t* dfmt = const_cast<uint8_t*>(L->exp_fmt);
    for (int idx = 0; idx < count; idx++) {
        const int e = ids[idx];
        if (e < 0 || e >= L->n_experts) return K31_ERR_ARG;
        K31_CUDA(cudaMemcpyAsync(dtab + e, entries + idx, sizeof(k31_moe_expert), cudaMemcpyHostToDevice, stream));
        if (dfmt && fmts) K31_CUDA(cudaMemcpyAsync(dfmt + e, fmts + idx, sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    }
    return K31_OK;
}

// Mixed Hot EXL3-{2,3,4} (+ optional ARQ R1/R2 3/4-bit, main stream) + Cold 1-bit (EXL3 K=1 mcg or GTCQ32 K2=2, side stream).
// 1 route, concurrent main+side fork-join, 1 combine in exact slot order, 100% CUDA Graph capturable!
static int moe_experts_mix_1b(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                              const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                              const void* wroute, int phase) {
    if (ws_bytes < k31_moe_workspace_bytes(L, M) || moe_ov("K31_MOE_ONLY")) return K31_ERR_ARG;
    if (moe_side_on < 0) { const char* v = getenv("K31_MOE_MIX_SIDE"); moe_side_on = !(v && atoi(v) == 0); }
    if (moe_side_pf < 0) { const char* v = getenv("K31_MOE_MIX_SIDE_PF"); moe_side_pf = v ? atoi(v) > 0 : 0; }
    int e;
    if (phase < 2) {
        e = moe_experts(L, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, 0, 1, 1);
        if (e || phase == 1) return e;
    }
    const void* wr = phase >= 2 ? wroute : ws;
    const int use_side = M > 16 ? moe_side_pf : moe_side_on;
    moe_side* sd = use_side ? moe_side_of(stream) : 0;
    cudaStream_t s2 = stream;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->fork, stream));
        K31_CUDA(cudaStreamWaitEvent(sd->s, sd->fork, 0));
        s2 = sd->s;
    }
    k31_moe_layer L_hot = *L;
    if (L->fmt != K31_MOE_FMT_MIX_1B_EXL3) L_hot.fmt = K31_MOE_FMT_EXL3; // preserves L_hot.K (2), L_hot.arq, and bigshape match!
    k31_moe_layer L_cold = *L;
    if (L->fmt == K31_MOE_FMT_MIX_1B_EXL3) {
        L_cold.fmt = K31_MOE_FMT_MIX_1B_EXL3;
        L_cold.K = 1;
    } else {
        L_cold.fmt = K31_MOE_FMT_GTCQ32_1B;
        L_cold.K = K31_GTCQ32_1B_K;
    }
    memset(&L_cold.arq, 0, sizeof L_cold.arq);
    static int compact_1b_s = -1;
    if (compact_1b_s < 0) { const char* v = getenv("K31_MOE_COMPACT_1B"); compact_1b_s = !(v && atoi(v) == 0); }
    const int pflag_1b = (compact_1b_s && L->exp_fmt != 0) ? 0x100 : 0;
    e = moe_experts(&L_hot, lat, ridx, rw, M, y, y16, ws, ws_bytes, stream, 0, 0, wr, 2, 1 | pflag_1b);
    if (e) return e;
    e = moe_experts(&L_cold, lat, ridx, rw, M, y, y16, ws, ws_bytes, s2, 0, 0, wr, 2, 2 | pflag_1b);
    if (e) return e;
    if (sd) {
        K31_CUDA(cudaEventRecord(sd->join, sd->s));
        K31_CUDA(cudaStreamWaitEvent(stream, sd->join, 0));
    }
    if (phase == 2) return K31_OK;
    if (defer && y16 && !y) { *deferred = 1; return K31_OK; }
    const int d = L->d, pf = moe_pfmt(L, M);
    const float* pec = (const float*)((const char*)ws + moe_ws_fixed(L, M));
    const __half* psc = pf == 2 ? (const __half*)((const char*)pec + moe_al((size_t)M * MOE_TOPK * d)) : 0;
    int ld = d, c0_ = 0, nc_ = d, d_ = d, M_ = M, m0_ = 0;
    const k31_moe_expert* tab = L->experts;
    k31_moe_y16 yb_;
    if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
    void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
    const void* fn = (M > 16 && L->skip && moe_skipz) ? moe_cmb_fz_fn[y16 ? 1 : 0][pf]
                                                      : moe_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][pf];
    return moe_launch(fn, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, stream);
}

extern "C" int k31_moe_layer_init_mix_1b(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int hot_K, int cold_K) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if (hot_K < 2 || hot_K > 4 || (cold_K != 1 && cold_K != K31_GTCQ32_1B_K)) return K31_ERR_ARG;
    if ((d & 127) || (i & 127) || d <= 0 || i <= 0 || i > 4096 || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    uint8_t* hfmt = (uint8_t*)calloc((size_t)n_experts, sizeof(uint8_t));
    if (!h || !hfmt) { free(h); free(hfmt); return K31_ERR_ARG; }
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]}; // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { hfmt[e] = K31_EXP_FMT_ABSENT; nabs++; continue; }
        const int ke = q[0]->K;
        if (ke != hot_K && ke != cold_K) { free(h); free(hfmt); return K31_ERR_ARG; }
        hfmt[e] = (ke == cold_K) ? K31_EXP_FMT_GTCQ32 : K31_EXP_FMT_EXL3;
        const uintptr_t tr_align = (ke == K31_GTCQ32_1B_K) ? 15u : 3u;
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || q[j]->K != ke ||
                (ke != K31_GTCQ32_1B_K && q[j]->mcg != 1) || ((uintptr_t)q[j]->trellis & tr_align) ||
                ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h); free(hfmt); return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    uint8_t* dfmt = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess ||
        cudaMalloc((void**)&dfmt, (size_t)n_experts * sizeof(uint8_t)) != cudaSuccess) {
        if (dtab) cudaFree(dtab);
        if (dfmt) cudaFree(dfmt);
        free(h); free(hfmt); return K31_ERR_CUDA;
    }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    if (ce == cudaSuccess) ce = cudaMemcpy(dfmt, hfmt, (size_t)n_experts * sizeof(uint8_t), cudaMemcpyHostToDevice);
    free(h); free(hfmt);
    if (ce != cudaSuccess) { cudaFree(dtab); cudaFree(dfmt); return K31_ERR_CUDA; }
    L->experts = dtab; L->exp_fmt = dfmt; L->n_experts = n_experts; L->d = d; L->i = i; L->K = hot_K;
    L->fmt = (cold_K == 1) ? K31_MOE_FMT_MIX_1B_EXL3 : K31_MOE_FMT_MIX_1B_GTCQ;
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" int k31_moe_layer_init_1b(k31_moe_layer* L, const k31_exl3_mat* mats, int n_experts, int d, int i, int cold_K) {
    if (!L || !mats || n_experts <= 0 || n_experts > K31_E || (cold_K != 1 && cold_K != K31_GTCQ32_1B_K)) return K31_ERR_ARG;
    if ((d & 127) || (i & 127) || d <= 0 || i <= 0 || i > 4096 || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    if (!h) return K31_ERR_ARG;
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const k31_exl3_mat* q[3] = {&mats[e * 3 + 0], &mats[e * 3 + 2], &mats[e * 3 + 1]}; // w1, w3, w2
        if (!q[0]->trellis && !q[1]->trellis && !q[2]->trellis) { nabs++; continue; }
        for (int j = 0; j < 3; j++) {
            const int want_k = j < 2 ? d : i, want_n = j < 2 ? i : d;
            if (!q[j]->trellis || !q[j]->suh || !q[j]->svh || q[j]->k != want_k || q[j]->n != want_n || q[j]->K != cold_K ||
                ((uintptr_t)q[j]->trellis & 3) || ((uintptr_t)q[j]->suh & 3) || ((uintptr_t)q[j]->svh & 3)) {
                free(h); return K31_ERR_ARG;
            }
            h[e].tr[j] = q[j]->trellis; h[e].suh[j] = q[j]->suh; h[e].svh[j] = q[j]->svh;
        }
    }
    k31_moe_expert* dtab = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess) { free(h); return K31_ERR_CUDA; }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    free(h);
    if (ce != cudaSuccess) { cudaFree(dtab); return K31_ERR_CUDA; }
    L->experts = dtab; L->n_experts = n_experts; L->d = d; L->i = i; L->K = cold_K;
    L->fmt = (cold_K == 1) ? K31_MOE_FMT_EXL3 : K31_MOE_FMT_GTCQ32_1B;
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

extern "C" int k31_exl3_dequant_k1(const uint32_t* packed, int k, int n, float* out_f32, cudaStream_t stream) {
    if (!packed || !out_f32 || k <= 0 || n <= 0 || (k & 15) || (n & 15)) return K31_ERR_ARG;
    const dim3 grid((unsigned)(k / 16), (unsigned)(n / 16), 1u);
    exl3_k_dequant_k1_t<<<grid, 32, 0, stream>>>(packed, n / 16, out_f32);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_exl3_dequant_gtcq32(const uint32_t* packed, int k, int n, int k2, float* out_f32, cudaStream_t stream) {
    if (!packed || !out_f32 || k <= 0 || n <= 0 || (k & 15) || (n & 15)) return K31_ERR_ARG;
    const dim3 grid((unsigned)(k / 16), (unsigned)(n / 16), 1u);
    const int ntl = n / 16;
    switch (k2) {
        case 2: exl3_k_dequant_gtcq32_t<2u><<<grid, 32, 0, stream>>>(packed, ntl, out_f32); break;
        case 3: exl3_k_dequant_gtcq32_t<3u><<<grid, 32, 0, stream>>>(packed, ntl, out_f32); break;
        case 4: exl3_k_dequant_gtcq32_t<4u><<<grid, 32, 0, stream>>>(packed, ntl, out_f32); break;
        case 6: exl3_k_dequant_gtcq32_t<6u><<<grid, 32, 0, stream>>>(packed, ntl, out_f32); break;
        default: return K31_ERR_ARG;
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_exl3_dequant_cf8(const uint32_t* packed, const uint16_t* init_st, int k, int n, int k2, float* out_f32, cudaStream_t stream) {
    if (!packed || !out_f32 || k <= 0 || n <= 0 || (k & 15) || (n & 63)) return K31_ERR_ARG;
    const dim3 grid((unsigned)(k / 16), (unsigned)(n / 16), 1u);
    const int ntl = n / 16;
    switch (k2) {
        case 4: exl3_k_dequant_cf8_t<4u><<<grid, 32, 0, stream>>>(packed, init_st, ntl, out_f32); break;
        case 5: exl3_k_dequant_cf8_t<5u><<<grid, 32, 0, stream>>>(packed, init_st, ntl, out_f32); break;
        case 6: exl3_k_dequant_cf8_t<6u><<<grid, 32, 0, stream>>>(packed, init_st, ntl, out_f32); break;
        case 7: exl3_k_dequant_cf8_t<7u><<<grid, 32, 0, stream>>>(packed, init_st, ntl, out_f32); break;
        case 8: exl3_k_dequant_cf8_t<8u><<<grid, 32, 0, stream>>>(packed, init_st, ntl, out_f32); break;
        default: return K31_ERR_ARG;
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
typedef struct { uint4* dst[K31_MOE_MULTI_MAX]; int n; } moe_bcast_u;
__global__ void __launch_bounds__(256) moe_k_bcast_units(const uint4* __restrict__ src, const __grid_constant__ moe_bcast_u b, size_t n16) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = src[i];
        for (int r = 0; r < b.n; r++) b.dst[r][i] = v;
    }
}
static int moe_multi_combine(const k31_moe_layer* const* Ls, int n, void* const* ws, int M, int pf, int sk, const float* rw, const int32_t* ridx,
                             float* y, cudaStream_t s0);
static int moe_multi_combine_ex(const k31_moe_layer* const* Ls, int n, void* const* ws, int M, int pf, int sk, const float* rw, const int32_t* ridx,
                                float* y, const float* y_add, __nv_bfloat16* y_bf16, __nv_bfloat16* y_bf16_1, int m_split, cudaStream_t s0) {
    if (!y_add && !y_bf16 && !y_bf16_1 && y) return moe_multi_combine(Ls, n, ws, M, pf, sk, rw, ridx, y, s0);
    const k31_moe_layer* L0 = Ls[0];
    if (L0->fmt == K31_MOE_FMT_MX4) return K31_ERR_ARG;
    const int is_mix = (L0->fmt == K31_MOE_FMT_MIX);
    moe_multi mm; memset(&mm, 0, sizeof mm);
    mm.n = n;
    const int d = L0->d;
    for (int r = 0; r < n; r++) {
        mm.pe[r] = (const float*)((const char*)ws[r] + moe_ws_fixed(Ls[r], M));
        mm.psc[r] = pf == 2 ? (const __half*)((const char*)mm.pe[r] + moe_al((size_t)M * MOE_TOPK * d)) : 0;
        mm.tab[r] = Ls[r]->experts;
    }
    int d_ = d, M_ = M, ms_ = m_split;
    void* args[10] = {(void*)&mm, (void*)&rw, (void*)&ridx, &d_, &M_, (void*)&y, (void*)&y_add, (void*)&y_bf16, (void*)&y_bf16_1, &ms_};
    static const void* const fn_ex[3][2] = {
        {(const void*)moe_k_combine_multi_ex<0, 0, 0>, (const void*)moe_k_combine_multi_ex<0, 1, 0>},
        {(const void*)moe_k_combine_multi_ex<1, 0, 0>, (const void*)moe_k_combine_multi_ex<1, 1, 0>},
        {(const void*)moe_k_combine_multi_ex<2, 0, 0>, (const void*)moe_k_combine_multi_ex<2, 1, 0>}};
    static const void* const fz_ex[3] = {
        (const void*)moe_k_combine_multi_z_ex<0, 0>,
        (const void*)moe_k_combine_multi_z_ex<1, 0>,
        (const void*)moe_k_combine_multi_z_ex<2, 0>};
    static const void* const fnx_ex[3][2] = {
        {(const void*)moe_k_combine_multi_ex<0, 0, 1>, (const void*)moe_k_combine_multi_ex<0, 1, 1>},
        {(const void*)moe_k_combine_multi_ex<1, 0, 1>, (const void*)moe_k_combine_multi_ex<1, 1, 1>},
        {(const void*)moe_k_combine_multi_ex<2, 0, 1>, (const void*)moe_k_combine_multi_ex<2, 1, 1>}};
    static const void* const fzx_ex[3] = {
        (const void*)moe_k_combine_multi_z_ex<0, 1>,
        (const void*)moe_k_combine_multi_z_ex<1, 1>,
        (const void*)moe_k_combine_multi_z_ex<2, 1>};
    const void* cf = is_mix ? ((sk && moe_skipz) ? fzx_ex[pf] : fnx_ex[pf][sk])
                            : ((sk && moe_skipz) ? fz_ex[pf] : fn_ex[pf][sk]);
    return moe_launch(cf, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, s0);
}
static int moe_experts_multi_run(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                 int M, float* y, const float* y_add, __nv_bfloat16* y_bf16, __nv_bfloat16* y_bf16_1, int m_split,
                                 void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0, const cudaEvent_t* evs,
                                 int mode = 0) {
    if (!Ls || n < 1 || n > K31_MOE_MULTI_MAX || !lat || !ridx || !rw || (mode != 1 && !y && !y_bf16 && !y_bf16_1) || !ws || !ss || !evs || M <= 16 || M > MOE_MMAX)
        return K31_ERR_ARG;
    if (((uintptr_t)y & 15) || ((uintptr_t)y_add & 15) || ((uintptr_t)y_bf16 & 7) || ((uintptr_t)y_bf16_1 & 7)) return K31_ERR_ARG;
    if (mode != 1 && (m_split < 0 || m_split > M || (m_split > 0 && !y_bf16 && !y) || (m_split < M && y_bf16 && !y_bf16_1))) return K31_ERR_ARG;
    moe_init();
    const k31_moe_layer* L0 = Ls[0];
    const int pf = moe_pfmt(L0, M), sk = L0->skip ? 1 : 0;
    for (int r = 0; r < n; r++) {
        const k31_moe_layer* L = Ls[r];
        if (!L || !L->experts || !ws[r] || L->K != L0->K || L->fmt != L0->fmt || L->d != L0->d || L->i != L0->i || L->n_experts != L0->n_experts ||
            moe_pfmt(L, M) != pf || (L->skip ? 1 : 0) != sk || ws_bytes < k31_moe_workspace_bytes(L, M)) return K31_ERR_ARG;
    }
    if (mode == 2) {
        return moe_multi_combine_ex(Ls, n, ws, M, pf, sk, rw, ridx, y, y_add, y_bf16, y_bf16_1, m_split, s0);
    }
    int e = moe_experts(L0, lat, ridx, rw, M, 0, 0, ws[0], ws_bytes, s0, 0, 0, 0, 1);           // the route (+ x16 unless reused), once!
    if (e) return e;
    if (n > 1) {
        // Broadcast units + nunits to slices 1..n-1 in one fused kernel (replaces 7 host cudaMemcpyAsync calls)
        const size_t uo = moe_al((size_t)M * MOE_TOPK * L0->i * 4), ub = moe_al((size_t)moe_umax(L0, M) * 16) + 256;
        moe_bcast_u bu; memset(&bu, 0, sizeof bu);
        for (int r = 1; r < n; r++) bu.dst[bu.n++] = (uint4*)((char*)ws[r] + uo);
        const size_t n16 = ub / 16;
        int nb = (int)((n16 + 255) / 256);
        if (nb < 1) nb = 1;
        if (nb > 64) nb = 64;
        moe_k_bcast_units<<<nb, 256, 0, s0>>>((const uint4*)((const char*)ws[0] + uo), bu, n16);
        if (cudaGetLastError() != cudaSuccess) return K31_ERR_CUDA;
    }
    int any_other = 0;
    for (int r = 0; r < n; r++) if (ss[r] != s0) any_other = 1;
    if (any_other && cudaEventRecord(evs[0], s0) != cudaSuccess) return K31_ERR_CUDA;
    for (int r = 0; r < n; r++) {
        if (ss[r] != s0 && cudaStreamWaitEvent(ss[r], evs[0], 0) != cudaSuccess) return K31_ERR_CUDA;
        e = moe_experts(Ls[r], lat, ridx, rw, M, 0, 0, ws[r], ws_bytes, ss[r], 0, 0, ws[0], 2);
        if (e) return e;
    }
    for (int r = 0; r < n; r++) {
        if (ss[r] != s0) {
            if (cudaEventRecord(evs[1 + r], ss[r]) != cudaSuccess || cudaStreamWaitEvent(s0, evs[1 + r], 0) != cudaSuccess) return K31_ERR_CUDA;
        }
    }
    if (mode == 1) return K31_OK;
    return moe_multi_combine_ex(Ls, n, ws, M, pf, sk, rw, ridx, y, y_add, y_bf16, y_bf16_1, m_split, s0);
}
extern "C" int k31_moe_can_reuse_x16(const k31_moe_layer* L_prev, const k31_moe_layer* L_cur, int M) {
    if (!L_prev || !L_cur || M <= 16 || M > MOE_MMAX) return 0;
    moe_init();
    const size_t xb0 = moe_x16_bytes(L_prev, M), xb1 = moe_x16_bytes(L_cur, M);
    return (xb0 > 0 && xb0 == xb1 && moe_ws_fixed(L_prev, M) == moe_ws_fixed(L_cur, M)) ? 1 : 0;
}
extern "C" int k31_moe_experts_multi_pf(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                        int M, float* y, const float* y_add, __nv_bfloat16* y_bf16, void* const* ws, size_t ws_bytes,
                                        const cudaStream_t* ss, cudaStream_t s0, const cudaEvent_t* evs,
                                        int mode, int reuse_x16, int n_act_exp, int act_pairs) {
    struct pf_tl_guard {
        pf_tl_guard(int rx, int ne, int np) { moe_pf_reuse_x16 = rx; moe_pf_n_act = ne; moe_pf_act_pairs = np; }
        ~pf_tl_guard() { moe_pf_reuse_x16 = 0; moe_pf_n_act = 0; moe_pf_act_pairs = -1; }
    } g(reuse_x16, n_act_exp, act_pairs);
    return moe_experts_multi_run(Ls, n, lat, ridx, rw, M, y, y_add, y_bf16, 0, M, ws, ws_bytes, ss, s0, evs, mode);
}
extern "C" int k31_moe_experts_multi_ex(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                        int M, float* y, const float* y_add, __nv_bfloat16* y_bf16, void* const* ws, size_t ws_bytes,
                                        const cudaStream_t* ss, cudaStream_t s0, const cudaEvent_t* evs) {
    return moe_experts_multi_run(Ls, n, lat, ridx, rw, M, y, y_add, y_bf16, 0, M, ws, ws_bytes, ss, s0, evs);
}
extern "C" int k31_moe_experts_multi_split2_bf16(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx,
                                                 const float* rw, int M, __nv_bfloat16* out0, int M0, __nv_bfloat16* out1,
                                                 void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                                 const cudaEvent_t* evs) {
    if (M0 <= 0) return moe_experts_multi_run(Ls, n, lat, ridx, rw, M, 0, 0, out1, 0, M, ws, ws_bytes, ss, s0, evs);
    if (M0 >= M) return moe_experts_multi_run(Ls, n, lat, ridx, rw, M, 0, 0, out0, 0, M, ws, ws_bytes, ss, s0, evs);
    return moe_experts_multi_run(Ls, n, lat, ridx, rw, M, 0, 0, out0, out1, M0, ws, ws_bytes, ss, s0, evs);
}
extern "C" int k31_moe_experts_multi(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                     int M, float* y, void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                     const cudaEvent_t* evs) {
    return k31_moe_experts_multi_ex(Ls, n, lat, ridx, rw, M, y, 0, 0, ws, ws_bytes, ss, s0, evs);
}
// one combine over the n slices' planes: y = ((y_0 + y_1) + ...) + y_{n-1}
static int moe_multi_combine(const k31_moe_layer* const* Ls, int n, void* const* ws, int M, int pf, int sk, const float* rw, const int32_t* ridx,
                             float* y, cudaStream_t s0) {
    const k31_moe_layer* L0 = Ls[0];
    moe_multi mm; memset(&mm, 0, sizeof mm);
    mm.n = n;
    const int d = L0->d;
    for (int r = 0; r < n; r++) {
        mm.pe[r] = (const float*)((const char*)ws[r] + moe_ws_fixed(Ls[r], M));
        mm.psc[r] = pf == 2 ? (const __half*)((const char*)mm.pe[r] + moe_al((size_t)M * MOE_TOPK * d)) : 0;
        mm.tab[r] = Ls[r]->experts;
    }
    int d_ = d, M_ = M;
    void* args[6] = {(void*)&mm, (void*)&rw, (void*)&ridx, &d_, &M_, (void*)&y};
    static const void* const fn[3][2] = {{(const void*)moe_k_combine_multi<0, 0>, (const void*)moe_k_combine_multi<0, 1>},
                                         {(const void*)moe_k_combine_multi<1, 0>, (const void*)moe_k_combine_multi<1, 1>},
                                         {(const void*)moe_k_combine_multi<2, 0>, (const void*)moe_k_combine_multi<2, 1>}};
    static const void* const fz[3] = {(const void*)moe_k_combine_multi_z<0>, (const void*)moe_k_combine_multi_z<1>, (const void*)moe_k_combine_multi_z<2>};
    static const void* const fnx[3][2] = {{(const void*)moe_k_combine_multi<0, 0, 1>, (const void*)moe_k_combine_multi<0, 1, 1>},
                                          {(const void*)moe_k_combine_multi<1, 0, 1>, (const void*)moe_k_combine_multi<1, 1, 1>},
                                          {(const void*)moe_k_combine_multi<2, 0, 1>, (const void*)moe_k_combine_multi<2, 1, 1>}};
    static const void* const fzx[3] = {(const void*)moe_k_combine_multi_z<0, 1>, (const void*)moe_k_combine_multi_z<1, 1>,
                                       (const void*)moe_k_combine_multi_z<2, 1>};
    const void* cf = L0->fmt == K31_MOE_FMT_MX4 ? (sk && moe_mx_skipz ? moe_mx_multi_fz[pf] : moe_mx_multi_fn[pf][sk])
                   : L0->fmt == K31_MOE_FMT_MIX ? (sk && moe_skipz ? fzx[pf] : fnx[pf][sk])
                   : sk && moe_skipz ? fz[pf] : fn[pf][sk];
    // decode, EXL3 / mixed tables, fp32 plane: the slices side by side (moe_k_combine_dec); K31_MOE_DCOMB=0:
    // the walk over the slices in a warp above (MXFP4 tables: always that)
    static int dcomb = -1; if (dcomb < 0) dcomb = !(getenv("K31_MOE_DCOMB") && atoi(getenv("K31_MOE_DCOMB")) == 0);
    static int dcomb_n2 = -1; if (dcomb_n2 < 0) dcomb_n2 = !(getenv("K31_MOE_DCOMB_N2") && atoi(getenv("K31_MOE_DCOMB_N2")) == 0);
    if (dcomb && M <= 16 && pf == 0 && L0->fmt != K31_MOE_FMT_MX4) {
        if (n == 2 && dcomb_n2) {
            return moe_launch(L0->fmt == K31_MOE_FMT_MIX ? (const void*)moe_k_combine_dec_n2<1> : (const void*)moe_k_combine_dec_n2<0>, args,
                              dim3((unsigned)((M * (d / 128) + 3) / 4), 1, 1), 256, 0, s0);
        }
        return moe_launch(L0->fmt == K31_MOE_FMT_MIX ? (const void*)moe_k_combine_dec<1> : (const void*)moe_k_combine_dec<0>, args,
                          dim3((unsigned)(M * (d / 128)), 1, 1), 256, 0, s0);
    }
    return moe_launch(cf, args, dim3((unsigned)((M * (d / 128) + 7) / 8), 1, 1), 256, 0, s0);
}

// decode (M <= 16): see include/k31.h
extern "C" int k31_moe_experts_multi_dec(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                         int M, float* y, float* const* ys, void* const* ws, size_t ws_bytes, const cudaStream_t* ss,
                                         cudaStream_t s0, const cudaEvent_t* evs, int comb) {
    if (!Ls || n < 1 || n > K31_MOE_MULTI_MAX || !lat || !ridx || !rw || !ws || !ss || !evs || M < 1 || M > 16) return K31_ERR_ARG;
    if (comb ? (!y || ((uintptr_t)y & 15)) : !ys) return K31_ERR_ARG;
    moe_init();
    const k31_moe_layer* L0 = Ls[0];
    const int pf = moe_pfmt(L0, M), sk = L0->skip ? 1 : 0;
    moe_tabs tt; memset(&tt, 0, sizeof tt); tt.n = n;
    moe_tabs_arq tta; memset(&tta, 0, sizeof tta); tta.n = n;
    int any_arq = 0;
    for (int r = 0; r < n; r++) {
        const k31_moe_layer* L = Ls[r];
        if (!L || !L->experts || !ws[r] || L->K != L0->K || L->fmt != L0->fmt || L->d != L0->d || L->i != L0->i || L->n_experts != L0->n_experts ||
            moe_pfmt(L, M) != pf || (L->skip ? 1 : 0) != sk || ws_bytes < k31_moe_workspace_bytes(L, M) || (!comb && !ys[r])) return K31_ERR_ARG;
        tt.tab[r] = L->experts;
        tta.tab[r] = L->experts;
        if (L->arq.rc != K31_ARQ_RC_NONE) {
            moe_fill_arq_touch(L, &tta.arq[r]);
            any_arq = 1;
        }
    }
    if (any_arq) moe_rt_tt_arq = &tta;
    else moe_rt_tt = &tt;                                // the route, once, touching every slice's routed experts
    int e = moe_experts(L0, lat, ridx, rw, M, 0, 0, ws[0], ws_bytes, s0, 0, 0, 0, 1);
    moe_rt_tt = 0;
    moe_rt_tt_arq = 0;
    if (e) return e;
    if (cudaEventRecord(evs[0], s0) != cudaSuccess) return K31_ERR_CUDA;
    for (int r = 0; r < n; r++) {                        // the slices on ws[0]'s lists (read only at decode)
        if (cudaStreamWaitEvent(ss[r], evs[0], 0) != cudaSuccess) return K31_ERR_CUDA;
        e = moe_experts(Ls[r], lat, ridx, rw, M, comb ? 0 : ys[r], 0, ws[r], ws_bytes, ss[r], 0, 0, ws[0], comb ? 2 : 3);
        if (e) return e;
        if (cudaEventRecord(evs[1 + r], ss[r]) != cudaSuccess || cudaStreamWaitEvent(s0, evs[1 + r], 0) != cudaSuccess) return K31_ERR_CUDA;
    }
    return comb ? moe_multi_combine(Ls, n, ws, M, pf, sk, rw, ridx, y, s0) : K31_OK;
}
