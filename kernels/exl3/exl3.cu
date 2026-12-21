// exl3.cu: EXL3 (exllamav3 1.6.6 format, codebook mcg) for k31 — trellis decode, reconstruct, linear y = x W.
// Own code (k31 module A1). Math: W = diag(suh) H W_hat H diag(svh), H = 128-block Sylvester Hadamard / sqrt(128),
// W_hat = rotated-basis weights decoded from the trellis. See kernels/exl3/README.md.
//
// Paths of k31_exl3_linear:
//   M <= 16      fused decode kernel: TMA bulk ring of trellis rows -> registers -> mcg decode -> mma (W^T as A,
//                x^T as B), input rotation done in the block, split-K over a thread-block cluster reduced through DSMEM,
//                output rotation + svh in the epilogue; no workspace, one launch, deterministic.
//   16 < M <= 64 the fused kernel once per 16 rows.
//   M > 64       xh = fp16(H(x*suh)) and W_hat (fp16, chunks of 4096 columns) into the workspace, cuBLAS fp16 GEMM
//                with fp32 accumulation into y, then y = H(y) * svh in place.
#include "k31.h"
#include <cublas_v2.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "exl3_dev.cuh"

// ============================================================================================ reconstruct (bit-exact)
// exllamav3 get_weight_tensor(): W_hat fp16 -> (had fp32 GEMM, sequential FMA over j) -> fp16 -> * suh -> fp16 ->
// (same on the right) -> fp16 -> * svh -> fp16. One 128x128 tile a block of 128 threads; the tile lives in SMEM.
#define EXL3_RO_ST 130    // half stride of the SMEM tile (conflict-free row and column walks)

// one Hadamard pass of thread-owned vector p[j * es] (j = 0..127), output i to p[i * es], scaled by sc[i]
static __device__ __forceinline__ void exl3_had_seq(__half* p, int es, const __half* sc) {
    float v[128];
#pragma unroll
    for (int j = 0; j < 128; j++) v[j] = __half2float(p[j * es]);
    const uint32_t hs = __float_as_uint(EXL3_HS);
#pragma unroll 1
    for (int i = 0; i < 128; i++) {
        const int a = i & 31, hb = i >> 5;
        uint32_t base = 0u;
        if (a & 1) base ^= 0xAAAAAAAAu;
        if (a & 2) base ^= 0xCCCCCCCCu;
        if (a & 4) base ^= 0xF0F0F0F0u;
        if (a & 8) base ^= 0xFF00FF00u;
        if (a & 16) base ^= 0xFFFF0000u;
        uint32_t m[4];
#pragma unroll
        for (int q = 0; q < 4; q++) m[q] = base ^ ((__popc(hb & q) & 1) ? 0xffffffffu : 0u);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 128; j++) {
            const uint32_t sb = (m[j >> 5] << (31 - (j & 31))) & 0x80000000u;
            acc = __fmaf_rn(__uint_as_float(hs ^ sb), v[j], acc);
        }
        const __half h = __float2half_rn(acc);
        p[i * es] = __float2half_rn(__half2float(h) * __half2float(sc[i]));
    }
}

static __device__ __forceinline__ void exl3_recon_orig_body(int K, const uint32_t* __restrict__ tr,
                                                            const __half* __restrict__ suh, const __half* __restrict__ svh,
                                                            int n, __half* __restrict__ out) {
    __shared__ __half ws[128 * EXL3_RO_ST];
    const int nb = blockIdx.x, kb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int TW = 8 * K, ntl = n >> 4;
    int i0, i1, i2, rem;
    exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
    for (int it = 0; it < 16; it++) {
        const int t = warp * 16 + it, trow = t >> 3, tcol = t & 7;
        const uint32_t* tw = tr + ((size_t)(kb * 8 + trow) * ntl + nb * 8 + tcol) * TW;
        const uint32_t a = K > 2 ? __ldg(tw + i0) : 0u, b = __ldg(tw + i1), c = K != 4 ? __ldg(tw + i2) : 0u;
        uint32_t f[4];
        exl3_decode(K, a, b, c, rem, f, EXL3_MCG_AND, EXL3_MCG_XOR);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const uint32_t v = f[j >> 1];
            const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
            ws[(trow * 16 + exl3_vrow(lane, j)) * EXL3_RO_ST + tcol * 16 + exl3_vcol(lane, j)] = __ushort_as_half(h);
        }
    }
    __syncthreads();
    exl3_had_seq(ws + tid, EXL3_RO_ST, suh + kb * 128);      // left: thread = column
    __syncthreads();
    exl3_had_seq(ws + tid * EXL3_RO_ST, 1, svh + nb * 128);  // right: thread = row
    __syncthreads();
    for (int r = 0; r < 128; r++) out[(size_t)(kb * 128 + r) * n + nb * 128 + tid] = ws[r * EXL3_RO_ST + tid];
}

// rotated-basis W_hat [k, nc] (columns n0..n0+nc of the matrix), row stride nc. Block 256 = 8 warps = one 16 x 128 strip.
static __device__ __forceinline__ void exl3_recon_rot_body(int K, const uint32_t* __restrict__ tr, int n, int n0, int nc,
                                                           __half* __restrict__ out) {
    __shared__ __align__(16) __half st[16 * 136];
    const int nb = blockIdx.x, kb = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int TW = 8 * K, ntl = n >> 4;
    int i0, i1, i2, rem;
    exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
    const uint32_t* tw = tr + ((size_t)kb * ntl + (n0 >> 4) + nb * 8 + warp) * TW;
    const uint32_t a = K > 2 ? __ldg(tw + i0) : 0u, b = __ldg(tw + i1), c = K != 4 ? __ldg(tw + i2) : 0u;
    uint32_t f[4];
    exl3_decode(K, a, b, c, rem, f, EXL3_MCG_AND, EXL3_MCG_XOR);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const uint32_t v = f[j >> 1];
        const unsigned short h = (j & 1) ? (unsigned short)(v >> 16) : (unsigned short)(v & 0xffffu);
        st[exl3_vrow(lane, j) * 136 + warp * 16 + exl3_vcol(lane, j)] = __ushort_as_half(h);
    }
    __syncthreads();
    const int r = tid >> 4, c8 = (tid & 15) * 8;
    *reinterpret_cast<uint4*>(out + (size_t)(kb * 16 + r) * nc + nb * 128 + c8) = *reinterpret_cast<const uint4*>(st + r * 136 + c8);
}

// xh[M, k] fp16 = fp16(H(x * suh)); grid (k/128, ceil(M/8)), block 256 (warp = row)
__global__ void __launch_bounds__(256) exl3_k_xin(const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh,
                                                  __half* __restrict__ xh, int M, int k) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int c = blockIdx.x * 128 + 4 * lane;
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + (size_t)r * k + c);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(suh + c);
    const float2 x0 = exl3_b2f2(xp[0]), x1 = exl3_b2f2(xp[1]), s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
    float v[4] = {x0.x * s0.x, x0.y * s0.y, x1.x * s1.x, x1.y * s1.y};
    exl3_fwht128(v, lane);
    uint32_t* op = reinterpret_cast<uint32_t*>(xh + (size_t)r * k + c);
    op[0] = exl3_f2h2(v[0] * EXL3_HS, v[1] * EXL3_HS);
    op[1] = exl3_f2h2(v[2] * EXL3_HS, v[3] * EXL3_HS);
}

// y[M, n] = H(y) * svh in place; grid (n/128, ceil(M/8)), block 256
__global__ void __launch_bounds__(256) exl3_k_yout(float* __restrict__ y, const __half* __restrict__ svh, int M, int n) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int c = blockIdx.x * 128 + 4 * lane;
    float* yp = y + (size_t)r * n + c;
    float v[4] = {yp[0], yp[1], yp[2], yp[3]};
    exl3_fwht128(v, lane);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(svh + c);
    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
    yp[0] = v[0] * EXL3_HS * s0.x; yp[1] = v[1] * EXL3_HS * s0.y; yp[2] = v[2] * EXL3_HS * s1.x; yp[3] = v[3] * EXL3_HS * s1.y;
}

// ============================================================================================ fused decode (M <= 16)
typedef struct {                  // one matrix (NM = 1) or gate / up pair (NM = 2) of a launch (72 bytes)
    const uint32_t* tr[2];        // trellis words (4-byte aligned)
    const __half* suh[2];
    const __half* svh[2];
    const __nv_bfloat16* x;       // [m, k]
    void* y;                      // [m, ldy]: fp32 (OUT 0) or bf16 (OUT 1, 2)
    int m, ldy;                   // rows, 0..16 (0: skip); row stride of y in elements
} exl3_item_d;
typedef struct {                  // shared by all matrices of a launch
    int k, n;                     // shape
    int S, KC;                    // split count (= cluster size), k steps a split (multiple of 8)
    int NBC, WPN;                 // n blocks (128 columns) a CTA, warps an n block: CW = NM * NBC * WPN consumer warps
    int KG, NSL;                  // k steps (trellis rows) a ring slot, ring slots
    int full;                     // 1: the CTA covers whole trellis rows (NBC = n / 128): one bulk copy a slot
    int upi;                      // CTAs an item = (n / 128 / NBC) * S
    int dbg;                      // debug: 1 = stream the trellis but skip decode / mma (K31_EXL3_DBG)
    int xs;                       // 1: input rotation streamed slab by slab (two 128-k buffers), else the whole k range
    int early;                    // 1: let the dependent (PDL) kernel start as soon as this one's inputs are ready
    uint32_t ma, mx;              // EXL3_MCG_AND / _XOR as run-time values (one LOP3 a codebook mask, see exl3_dev.cuh)
} exl3_lin_common;
#define EXL3_BMAX 64
#define EXL3_MULTI 8
typedef struct { exl3_lin_common c; exl3_item_d it[1]; } exl3_lin_args1;
typedef struct { exl3_lin_common c; exl3_item_d it[EXL3_MULTI]; } exl3_lin_args4;
typedef struct { exl3_lin_common c; exl3_item_d it[EXL3_BMAX]; } exl3_lin_argsb;

// SMEM of the fused kernel (host and device agree): [mbarriers 128 B][ring: NSL slots x NM matrices x KG trellis rows]
// [xh fp16: NM x m rows x (KC*16 + 8), or NM x 2 slabs x m rows x 136 when streamed][zero row];
// after the main loop [yp: NM*NBC*m fp32 rows of EXL3_YS][red: NBC*WPN*min(m, 8) rows] reuse it.
static __host__ __device__ __forceinline__ int exl3_xs(int KC) { return KC * 16 + 8; }      // xh row stride (halfs)
static __host__ __device__ __forceinline__ int exl3_rp(int K, int n, int NBC, int full) {    // SMEM pitch of a trellis row
    return full ? (n / 16) * 32 * K : NBC * 256 * K + 16;
}
static __host__ __device__ __forceinline__ int exl3_slb(int K, int n, int NBC, int full, int KG) {
    return KG * exl3_rp(K, n, NBC, full) + 16;
}
static __host__ __device__ __forceinline__ int exl3_fused_smem(int K, int m, int NM, const exl3_lin_common* c) {
    const int xb = c->xs ? 2 * m * 136 : m * exl3_xs(c->KC);
    const int a = c->NSL * NM * exl3_slb(K, c->n, c->NBC, c->full, c->KG) + NM * xb * 2 + 16;
    const int b = (NM * c->NBC * m + c->NBC * c->WPN * (m < 8 ? m : 8)) * EXL3_YS * 4;
    return EXL3_MBAR_B + (a > b ? a : b);
}
// the SMEM estimate the split plan was tuned with (whole-range rotation); kept so that plans, and with them every
// output bit, stay what they were before the rotation could be streamed
static __host__ __forceinline__ int exl3_plan_smem(int K, int m, const exl3_lin_common* c) {
    const int a = c->NSL * exl3_slb(K, c->n, c->NBC, c->full, c->KG) + m * exl3_xs(c->KC) * 2 + 16;
    const int b = (c->NBC * m + c->NBC * c->WPN * (m < 8 ? m : 8)) * EXL3_YS * 4;
    return EXL3_MBAR_B + (a > b ? a : b);
}

// SiTU exactly as kernels/common (k31_situ): fp32 of the bf16 inputs; the caller rounds the result to bf16 once
static __device__ __forceinline__ float exl3_situ(float g, float u) {
    float a = (K31_SITU_B * tanhf(g / K31_SITU_B)) * (1.0f / (1.0f + expf(-g)));
    return a * (K31_SITU_LB * tanhf(u / K31_SITU_LB));
}

// xh[4 * lane ..] (fp16) = (H(x * suh) / sqrt(128)) of one 128-k slab: this lane's 4 values of the warp's row
static __device__ __forceinline__ void exl3_rot4(const __nv_bfloat16* x, const __half* suh, __half* dst, int lane) {
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + 4 * lane);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(suh + 4 * lane);
    const float2 x0 = exl3_b2f2(__ldg(xp)), x1 = exl3_b2f2(__ldg(xp + 1));
    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
    float v[4] = {x0.x * s0.x, x0.y * s0.y, x1.x * s1.x, x1.y * s1.y};
    exl3_fwht128(v, lane);
    uint2 o;
    o.x = exl3_f2h2(v[0] * EXL3_HS, v[1] * EXL3_HS);
    o.y = exl3_f2h2(v[2] * EXL3_HS, v[3] * EXL3_HS);
    *reinterpret_cast<uint2*>(dst + 4 * lane) = o;
}

// TMA bulk copies of ring slot i (k steps i*KG .. of the split) of this CTA's n blocks, NM matrices: one copy a matrix
// when the CTA covers whole trellis rows, else one a row. Called by a whole warp: lane 0 announces the bytes, then every
// copy is issued by its own lane in one warp instruction (issuing bulk copies one after another from one thread is what
// limits a CTA that streams ~1 KB row pieces). Trellis that is only 4-byte aligned is copied from the aligned-down
// address (16 more bytes) and read at the misalignment offset.
static __device__ __forceinline__ void exl3_issue(int K, int NM, const exl3_lin_common& C, const exl3_item_d& A,
                                                  unsigned char* ring, uint64_t* full, int i, int ks0, int nk, int nb0, int lane) {
    const int NBC = C.NBC, KG = C.KG, TB = 32 * K, ntl = C.n >> 4;
    const int rp = exl3_rp(K, C.n, NBC, C.full), HB = exl3_slb(K, C.n, NBC, C.full, KG), SLB = NM * HB;
    const int j = NM > 1 ? (lane & 1) : 0;             // this lane's matrix
    const int mis = (int)((uintptr_t)A.tr[j] & 15), mis0 = (int)((uintptr_t)A.tr[0] & 15), mis1 = (int)((uintptr_t)A.tr[NM - 1] & 15);
    const char* g = reinterpret_cast<const char*>(A.tr[j]) - mis;
    const int s = i % C.NSL, rows = min(KG, nk - i * KG), kb = ks0 + i * KG;
    const uint32_t fb = exl3_smem(full + s);
    const uint32_t sl0 = mis0 ? 16u : 0u, sl1 = mis1 ? 16u : 0u, slj = mis ? 16u : 0u;
    if (C.full) {
        const uint32_t cb = (uint32_t)(rows * rp);
        if (lane == 0) exl3_mbar_expect(fb, NM > 1 ? 2u * cb + sl0 + sl1 : cb + sl0);
        if (lane < NM) exl3_bulk_g2s(exl3_smem(ring + s * SLB + j * HB), g + (size_t)kb * rp, cb + slj, fb);
    } else {
        const uint32_t cb = (uint32_t)(NBC * 8 * TB);
        if (lane == 0) exl3_mbar_expect(fb, (uint32_t)rows * (NM > 1 ? 2u * cb + sl0 + sl1 : cb + sl0));
        for (int c0 = 0; c0 < NM * rows; c0 += 32) {
            const int c = c0 + lane, q = NM > 1 ? c >> 1 : c;      // copy c: row q of matrix j
            if (c < NM * rows)
                exl3_bulk_g2s(exl3_smem(ring + s * SLB + j * HB + q * rp), g + ((size_t)(kb + q) * ntl + nb0 * 8) * TB, cb + slj, fb);
        }
    }
}

// G = 1: m <= 8 (one mma a tile), G = 2: m <= 16. NM matrices a CTA: every launch uses 1 (2 = a gate / up pair in one
// CTA with OUT 2 was measured: 45 us where two side-by-side launches take 33 us, one CTA an SM; not instantiated).
// OUT 0: fp32 y; 1: bf16 y = bf16_rn(fp32 result); 2: bf16 y = bf16_rn(situ(bf16_rn(x W0), bf16_rn(x W1)));
// 3: bf16 y = bf16_rn(situ(y, bf16_rn(x W))) with y = the gate values the previous (PDL) kernel left there. That
// kernel (C.early) lets this one start once its own inputs are ready, so the two stream side by side; this one waits
// for it only before the epilogue.
// A CTA computes NBC n blocks x one k split of its NM matrices. Warp w = (mat * NBC + nbl) * WPN + kq owns n
// block nbl of matrix mat and the k steps j = kq (mod WPN) of the split: all 8 tiles of each (ILP 8) against one x
// fragment. The WPN warps of an n block are summed in order (kq = 0, 1, ...), the splits in cluster-rank order.
// The trellis ring is refilled by a producer warp (G = 1) or by whichever warp finishes a slot last (G = 2, a counter a
// slot): a CTA is CW = NM * NBC * WPN decoding warps (+ 1), and two CTAs an SM fit with either kernel's registers.
// The value of an output depends only on (S, KC, WPN) and its own row: not on M, NBC, KG, NSL, NM, OUT or streaming.
static __device__ __forceinline__ void exl3_lin_body(int K, int G, int NM, int OUT, const exl3_lin_common& C,
                                                     const exl3_item_d& A, int local) {
    // PROD: a producer warp (index CW) refills the ring: fastest while two CTAs an SM fit (one-mma kernel
    // registers). The two-mma kernel (16 rows, ~120 registers) has no producer: with it only one CTA an SM would fit;
    // there the warp that finishes a slot last refills it.
    const bool PROD = G == 1;
    extern __shared__ __align__(16) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int S = C.S, KC = C.KC, m = A.m, k = C.k, n = C.n;
    if (m <= 0) return;                              // uniform over the item's clusters
    const int NBC = C.NBC, WPN = C.WPN, V = NM * NBC, CW = V * WPN, KG = C.KG, NSL = C.NSL;
    const int rank = S > 1 ? (int)exl3_cluster_rank() : 0;
    const int nb0 = (local / S) * NBC;               // first n block of this CTA
    const int ks0 = rank * KC;                       // first k step (16 rows) of this split
    const int nk = min(KC, (k >> 4) - ks0);          // multiple of 8, >= 8
    const int nslot = (nk + KG - 1) / KG, nsl = nk >> 3;
    const int TB = 32 * K;
    const int rp = exl3_rp(K, n, NBC, C.full), HB = exl3_slb(K, n, NBC, C.full, KG), SLB = NM * HB;
    const int mis0 = (int)((uintptr_t)A.tr[0] & 15), mis1 = (int)((uintptr_t)A.tr[NM - 1] & 15);
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);          // [NSL] mbarriers: slot data landed
    uint64_t* empty = full + NSL;                              // [NSL] mbarriers: slot read by all warps (PROD)
    int* done = reinterpret_cast<int*>(full + NSL);            // [NSL] warps that finished the slot's round (!PROD)
    unsigned char* ring = sm + EXL3_MBAR_B;
    __half* xh = reinterpret_cast<__half*>(ring + NSL * SLB);
    const int XSTR = C.xs, XS = XSTR ? 136 : exl3_xs(KC), XM = XSTR ? 2 * m : m;   // rows of xh a matrix
    __half* zrow = xh + NM * XM * XS;
    float* yp = reinterpret_cast<float*>(ring);       // after the main loop
    float* red = yp + V * m * EXL3_YS;
    const int rm = m < 8 ? m : 8;

    if (tid == 0) {
        for (int s = 0; s < NSL; s++) {
            exl3_mbar_init(exl3_smem(full + s), 1);
            if (PROD) exl3_mbar_init(exl3_smem(empty + s), CW); else done[s] = 0;
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (PROD && warp == CW) {
        // producer warp: slot i as soon as every warp has read what it held before (weights are static: no griddep wait)
        for (int i = 0; i < nslot; i++) {
            const int s = i % NSL;
            if (i >= NSL && lane == 0) exl3_mbar_wait(exl3_smem(empty + s), (uint32_t)((i / NSL - 1) & 1));
            __syncwarp();
            exl3_issue(K, NM, C, A, ring, full, i, ks0, nk, nb0, lane);
        }
    } else {
        // the first NSL slots when there is no producer
        if (!PROD && warp == 0)
            for (int i = 0; i < min(NSL, nslot); i++) exl3_issue(K, NM, C, A, ring, full, i, ks0, nk, nb0, lane);
        const int v = warp / WPN, kq = warp - v * WPN, mat = v / NBC, nbl = v - mat * NBC;
        // ---------------- consumers: input rotation xh = fp16(H(x * suh)) of this split's k range (or of its first slab)
        // x (and y) may belong to the previous kernel. OUT 3: the previous kernel (the gate of the pair) triggered this
        // launch after its own wait, so x is ready; its y is waited for before the epilogue.
        if (OUT != 3) exl3_griddep_wait();
        if (C.early) exl3_griddep_launch();
        const int kbase = (ks0 >> 3) * 128;
        if (C.dbg & 2) {
        } else if (XSTR) {
            for (int p = warp; p < NM * m; p += CW) {
                const int mt = p / m, r = p - mt * m;
                exl3_rot4(A.x + (size_t)r * k + kbase, A.suh[mt] + kbase, xh + (mt * 2 * m + r) * XS, lane);
            }
        } else {
            for (int p = warp; p < NM * m * nsl; p += CW) {
                const int mt = p / (m * nsl), q = p - mt * m * nsl, r = q / nsl, s = q - r * nsl;
                exl3_rot4(A.x + (size_t)r * k + kbase + s * 128, A.suh[mt] + kbase + s * 128, xh + (mt * m + r) * XS + s * 128, lane);
            }
        }
        if (tid == 0) *reinterpret_cast<uint4*>(zrow) = make_uint4(0u, 0u, 0u, 0u);
        exl3_bar_cons(CW * 32);

        // ---------------- main loop
        int i0, i1, i2, rem;
        exl3_lane_map(K, lane, &i0, &i1, &i2, &rem);
        const int xr = (lane & 7) + ((lane >> 4) << 3);              // ldmatrix row (token) of this lane
        const bool xok = xr < m;
        const uint32_t zadr = exl3_smem(zrow);
        const uint32_t xb0 = exl3_smem(xh + (mat * XM + xr) * XS + ((lane >> 3) & 1) * 8);   // slab buffer 0 / whole range
        const uint32_t xb1 = xb0 + (uint32_t)(m * XS * 2);                                      // slab buffer 1 (streamed)
        float acc[8][4], acc2[8][4];
#pragma unroll
        for (int t8 = 0; t8 < 8; t8++)
#pragma unroll
            for (int e = 0; e < 4; e++) { acc[t8][e] = 0.f; acc2[t8][e] = 0.f; }
        const int toff = mat * HB + (mat ? mis1 : mis0) + nbl * 8 * TB;
        int cur = -1;                                    // slab being read (streamed rotation)
        for (int i = 0; i < nslot; i++) {
            const int s = i % NSL;
            exl3_mbar_wait(exl3_smem(full + s), (uint32_t)((i / NSL) & 1));
            const int rows = min(KG, nk - i * KG);
            int q0 = (kq - i * KG) % WPN;                // first row of the slot with k step j = kq (mod WPN)
            if (q0 < 0) q0 += WPN;
            for (int q = q0; q < rows; q += WPN) {
                const int j = i * KG + q;                // k step of the split
                uint32_t xa;
                if (XSTR) {
                    const int sl = j >> 3;
                    if (sl != cur) {
                        // every warp has k steps in every slab: all of them pass here once a slab, in the same order
                        if (cur >= 0) exl3_bar_cons(CW * 32);   // slab cur read by all, slab sl rotated by all
                        cur = sl;
                        if (sl + 1 < nsl && !(C.dbg & 2))
                            for (int p = warp; p < NM * m; p += CW) {
                                const int mt = p / m, r = p - mt * m;
                                exl3_rot4(A.x + (size_t)r * k + kbase + (sl + 1) * 128, A.suh[mt] + kbase + (sl + 1) * 128,
                                          xh + ((mt * 2 + ((sl + 1) & 1)) * m + r) * XS, lane);
                            }
                    }
                    xa = xok ? ((sl & 1) ? xb1 : xb0) + (uint32_t)(j & 7) * 32u : zadr;
                } else {
                    xa = xok ? xb0 + (uint32_t)j * 32u : zadr;
                }
                uint32_t xb[4];
                if (G == 1) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(xb[0]), "=r"(xb[1]) : "r"(xa));
                    xb[2] = xb[3] = 0u;
                } else {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(xb[0]), "=r"(xb[1]), "=r"(xb[2]), "=r"(xb[3]) : "r"(xa));
                }
                const uint32_t* rw = reinterpret_cast<const uint32_t*>(ring + s * SLB + q * rp + toff);
                if (C.dbg & 1) { acc[0][0] += __uint_as_float(rw[lane] & 0x007fffffu); }
                else
#pragma unroll
                for (int t8 = 0; t8 < 8; t8++) {
                    const uint32_t* tw = rw + t8 * 8 * K;
                    const uint32_t a = K > 2 ? tw[i0] : 0u, b = tw[i1], c = K != 4 ? tw[i2] : 0u;
                    uint32_t f[4];
                    exl3_decode(K, a, b, c, rem, f, C.ma, C.mx);
                    const uint32_t wa[4] = {f[0], f[2], f[1], f[3]};   // W^T fragment: cols g / g+8, k 2t.. / 2t+8..
                    exl3_mma(acc[t8], wa, xb[0], xb[1]);
                    if (G == 2) exl3_mma(acc2[t8], wa, xb[2], xb[3]);
                }
            }
            __syncwarp();
            if (PROD) {
                if (lane == 0) exl3_mbar_arrive(exl3_smem(empty + s));
            } else {
                // the last warp to finish the slot refills it with the k steps NSL slots ahead
                int last = 0;
                if (lane == 0) last = atomicAdd(done + s, 1) == CW - 1;
                last = __shfl_sync(0xffffffffu, last, 0);
                if (last) {
                    if (lane == 0) done[s] = 0;
                    if (i + NSL < nslot) exl3_issue(K, NM, C, A, ring, full, i + NSL, ks0, nk, nb0, lane);
                }
            }
        }
        exl3_bar_cons(CW * 32);                          // ring and xh are dead: yp / red reuse them
        // acc[t8][e]: n col t8*16 + g (+8 for e >= 2), token row 2t + (e & 1) (+8 in acc2). Per matrix and 8-row half:
        // its warps park their partials in red, then the WPN warps of each n block are summed in order kq = 0, 1, ..
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            if (mt < NM) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    if (h < G) {
                        const int rows = min(8, m - h * 8);
                        if (mat == mt) {
                            const int wl = warp - mt * NBC * WPN;      // warp index inside the matrix
#pragma unroll
                            for (int t8 = 0; t8 < 8; t8++)
#pragma unroll
                                for (int e = 0; e < 4; e++) {
                                    const int r = 2 * t + (e & 1);
                                    if (r < rows) red[(wl * rm + r) * EXL3_YS + t8 * 16 + g + (e >> 1) * 8] = h ? acc2[t8][e] : acc[t8][e];
                                }
                        }
                        exl3_bar_cons(CW * 32);
                        for (int idx = tid; idx < NBC * rows * 128; idx += CW * 32) {
                            const int c = idx & 127, rr = idx >> 7, nb_ = rr / rows, r = rr - nb_ * rows;
                            float sum = 0.f;
                            for (int q = 0; q < WPN; q++) sum += red[((nb_ * WPN + q) * rm + r) * EXL3_YS + c];
                            yp[((mt * NBC + nb_) * m + h * 8 + r) * EXL3_YS + c] = sum;
                        }
                        exl3_bar_cons(CW * 32);
                    }
                }
            }
        }
    }
    if (!C.early) exl3_griddep_launch();               // the next kernel may start its prologue / weight prefetch
    if (OUT == 3) exl3_griddep_wait();                 // the gate values in y

    // ---------------- epilogue: sum the splits (cluster ranks in order), rotate, * svh, store y
    __syncwarp();
    if (S > 1) exl3_cluster_sync();
    if (warp < CW) {
        for (int p = rank + warp * S; p < NBC * m; p += CW * S) {
            const int nbl = p / m, r = p - nbl * m;
            const int col = (nb0 + nbl) * 128 + 4 * lane;
            float f[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                if (mt < NM) {
                    const float* src = yp + ((mt * NBC + nbl) * m + r) * EXL3_YS + 4 * lane;
                    float v[4];
                    if (S == 1) {
                        const float4 u = *reinterpret_cast<const float4*>(src);
                        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
                    } else {
                        v[0] = v[1] = v[2] = v[3] = 0.f;
                        for (int q = 0; q < S; q++) {
                            const float4 u = exl3_ld_dsmem4(src, (uint32_t)q);
                            v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
                        }
                    }
                    exl3_fwht128(v, lane);
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(A.svh[mt] + col);
                    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
                    f[mt][0] = v[0] * EXL3_HS * s0.x; f[mt][1] = v[1] * EXL3_HS * s0.y;
                    f[mt][2] = v[2] * EXL3_HS * s1.x; f[mt][3] = v[3] * EXL3_HS * s1.y;
                }
            }
            if (OUT == 0) {
                float* yo = static_cast<float*>(A.y) + (size_t)r * A.ldy + col;
                yo[0] = f[0][0]; yo[1] = f[0][1]; yo[2] = f[0][2]; yo[3] = f[0][3];
            } else if (OUT == 4) {
                float* yo = static_cast<float*>(A.y) + (size_t)r * A.ldy + col;
                const float4 u = *reinterpret_cast<const float4*>(yo);
                *reinterpret_cast<float4*>(yo) = make_float4(u.x + f[0][0], u.y + f[0][1], u.z + f[0][2], u.w + f[0][3]);
            } else {
                __nv_bfloat16* yo = static_cast<__nv_bfloat16*>(A.y) + (size_t)r * A.ldy + col;
                __nv_bfloat16 o[4];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    if (OUT == 1) o[j] = __float2bfloat16_rn(f[0][j]);
                    else if (OUT == 2) o[j] = __float2bfloat16_rn(exl3_situ(__bfloat162float(__float2bfloat16_rn(f[0][j])),
                                                                          __bfloat162float(__float2bfloat16_rn(f[NM - 1][j]))));
                    else o[j] = __float2bfloat16_rn(exl3_situ(__bfloat162float(yo[j]), __bfloat162float(__float2bfloat16_rn(f[0][j]))));
                }
                *reinterpret_cast<uint2*>(yo) = *reinterpret_cast<const uint2*>(o);
            }
        }
    }
    if (S > 1) exl3_cluster_sync();                    // keep this CTA's yp alive until every rank has read it
}

// ============================================================================================ kernel instances
// launch bounds: CW <= 12 warps a matrix with the one-mma kernel (G = 1), 8 with the two-mma kernel (G = 2)
#define EXL3_T1(NM) ((NM * EXL3_MAXCW + 1) * 32)     // + the producer warp
#define EXL3_T2(NM) (NM * 8 * 32)
// one item passed by value
#define EXL3_FUSED1(KK, NAME, NM, OUT)                                                                                 \
    __global__ void __launch_bounds__(EXL3_T1(NM)) exl3_k_##NAME##_##KK##_g1(const __grid_constant__ exl3_lin_args1 a) { \
        exl3_lin_body(KK, 1, NM, OUT, a.c, a.it[0], blockIdx.x);                                                       \
    }                                                                                                                  \
    __global__ void __launch_bounds__(EXL3_T2(NM)) exl3_k_##NAME##_##KK##_g2(const __grid_constant__ exl3_lin_args1 a) { \
        exl3_lin_body(KK, 2, NM, OUT, a.c, a.it[0], blockIdx.x);                                                       \
    }
// several items (ARGS): item = blockIdx.x / (CTAs an item)
#define EXL3_FUSEDN(KK, NAME, ARGS, OUT)                                                                               \
    __global__ void __launch_bounds__(EXL3_T1(1)) exl3_k_##NAME##_##KK##_g1(const __grid_constant__ ARGS a) {         \
        const int i = blockIdx.x / a.c.upi;                                                                            \
        exl3_lin_body(KK, 1, 1, OUT, a.c, a.it[i], blockIdx.x - i * a.c.upi);                                          \
    }                                                                                                                  \
    __global__ void __launch_bounds__(EXL3_T2(1)) exl3_k_##NAME##_##KK##_g2(const __grid_constant__ ARGS a) {         \
        const int i = blockIdx.x / a.c.upi;                                                                            \
        exl3_lin_body(KK, 2, 1, OUT, a.c, a.it[i], blockIdx.x - i * a.c.upi);                                          \
    }
#define EXL3_KERNELS(KK)                                                                                               \
    __global__ void __launch_bounds__(128) exl3_k_recon_orig_##KK(const uint32_t* tr, const __half* suh,             \
                                                                  const __half* svh, int n, __half* out) {           \
        exl3_recon_orig_body(KK, tr, suh, svh, n, out);                                                                \
    }                                                                                                                  \
    __global__ void __launch_bounds__(256) exl3_k_recon_rot_##KK(const uint32_t* tr, int n, int n0, int nc,          \
                                                                 __half* out) {                                       \
        exl3_recon_rot_body(KK, tr, n, n0, nc, out);                                                                   \
    }                                                                                                                  \
    EXL3_FUSED1(KK, lin, 1, 0)                      /* fp32 y, one matrix */                                           \
    EXL3_FUSEDN(KK, linb, exl3_lin_argsb, 0)        /* fp32 y, up to 64 matrices */                                    \
    EXL3_FUSED1(KK, lbf, 1, 1)                      /* bf16 y, one matrix */                                           \
    EXL3_FUSEDN(KK, lbf4, exl3_lin_args4, 1)        /* bf16 y, up to 8 matrices */                                     \
    EXL3_FUSED1(KK, lsu, 1, 3)                      /* up of a gate / up pair: SiTU with the gate values in y */       \
    EXL3_FUSED1(KK, lina, 1, 4)                     /* fp32 y += x W, one matrix */
EXL3_KERNELS(1)
EXL3_KERNELS(2)
EXL3_KERNELS(3)
EXL3_KERNELS(4)
EXL3_KERNELS(5)
EXL3_KERNELS(6)

typedef void (*exl3_recon_orig_fn)(const uint32_t*, const __half*, const __half*, int, __half*);
typedef void (*exl3_recon_rot_fn)(const uint32_t*, int, int, int, __half*);
static const exl3_recon_orig_fn exl3_tab_orig[6] = {exl3_k_recon_orig_1, exl3_k_recon_orig_2, exl3_k_recon_orig_3,
                                                     exl3_k_recon_orig_4, exl3_k_recon_orig_5, exl3_k_recon_orig_6};
static const exl3_recon_rot_fn exl3_tab_rot[6] = {exl3_k_recon_rot_1, exl3_k_recon_rot_2, exl3_k_recon_rot_3,
                                                   exl3_k_recon_rot_4, exl3_k_recon_rot_5, exl3_k_recon_rot_6};
// fused kernels: [kind][K - 1][G - 1]
#define EXL3_KIND_LIN     0
#define EXL3_KIND_LINB    1
#define EXL3_KIND_BF      2
#define EXL3_KIND_BF4     3
#define EXL3_KIND_SITU    4
#define EXL3_KIND_LIN_ADD 5
#define EXL3_ROW(NAME) {{(const void*)exl3_k_##NAME##_1_g1, (const void*)exl3_k_##NAME##_1_g2},                        \
                        {(const void*)exl3_k_##NAME##_2_g1, (const void*)exl3_k_##NAME##_2_g2},                        \
                        {(const void*)exl3_k_##NAME##_3_g1, (const void*)exl3_k_##NAME##_3_g2},                        \
                        {(const void*)exl3_k_##NAME##_4_g1, (const void*)exl3_k_##NAME##_4_g2},                        \
                        {(const void*)exl3_k_##NAME##_5_g1, (const void*)exl3_k_##NAME##_5_g2},                        \
                        {(const void*)exl3_k_##NAME##_6_g1, (const void*)exl3_k_##NAME##_6_g2}}
static const void* const exl3_tab_fused[6][6][2] = {EXL3_ROW(lin), EXL3_ROW(linb), EXL3_ROW(lbf), EXL3_ROW(lbf4), EXL3_ROW(lsu), EXL3_ROW(lina)};

// ============================================================================================ host side
static int exl3_nsm = 0;
static int exl3_pdl = -1;                       // programmatic dependent launch (K31_EXL3_PDL=0 disables)
static int exl3_smem_set[6][6][2];
static cublasHandle_t exl3_cublas = 0;

static int exl3_check(const k31_exl3_mat* w) {
    if (!w || !w->trellis || !w->suh || !w->svh) return K31_ERR_ARG;
    if (w->K < 1 || w->K > 6 || w->mcg != 1) return K31_ERR_ARG;
    if (w->k <= 0 || w->n <= 0 || (w->k & 127) || (w->n & 127)) return K31_ERR_ARG;
    if (((uintptr_t)w->trellis & 3) || ((uintptr_t)w->suh & 3) || ((uintptr_t)w->svh & 3)) return K31_ERR_ARG;
    return K31_OK;
}

// Plan of the fused kernel for `count` matrices [k, n] with up to m rows.
//  NBC (n blocks a CTA): the largest of {n/128 when n <= 512 (a ring slot is then one contiguous bulk copy), divisors
//       of n/128 up to 8} that still gives >= 2 CTAs an SM; bigger TMA copies run closer to DRAM bandwidth on GB10, more
//       CTAs hide latency for a single small matrix. WPN: ~12 consumer warps.
//  S: from ~2 waves of CTAs, <= 8 (cluster), grown until a CTA's SMEM fits 64 KB. KG / NSL: slots of ~12 KB, 2..4.
static void exl3_plan_nbc(int count, int k, int n, int K, int m, int NBC, int sov, exl3_lin_common* c) {
    const int nblk = n / 128, ksl = k / 128, smax = ksl < EXL3_MAXS ? ksl : EXL3_MAXS;
    c->k = k; c->n = n; c->NBC = NBC; c->full = NBC == nblk;
    // ~8 consumer warps (12 when 3 n blocks of whole rows at m <= 8)
    c->WPN = (m <= 8 && NBC == 3) ? 4 : (8 / NBC < 1 ? 1 : 8 / NBC);
    const int rp = exl3_rp(K, n, NBC, c->full);
    const int units = count * (nblk / NBC);
    int s = (2 * exl3_nsm + units - 1) / units;
    if (sov > 0) s = sov;
    if (s > smax) s = smax;
    if (s < 1) s = 1;
    for (;;) {
        const int kc8 = (ksl + s - 1) / s;
        c->KC = kc8 * 8;
        int kg = c->WPN * (12288 / (c->WPN * rp) < 1 ? 1 : 12288 / (c->WPN * rp));
        if (kg > c->KC) kg = c->KC;
        c->KG = kg;
        const int slb = exl3_slb(K, n, NBC, c->full, kg);
        c->NSL = 36864 / slb < 2 ? 2 : (36864 / slb > 4 ? 4 : 36864 / slb);
        if (s >= smax || exl3_plan_smem(K, m, c) <= 64 * 1024) break;
        s++;
    }
    c->S = (ksl + c->KC / 8 - 1) / (c->KC / 8);
    c->upi = (nblk / NBC) * c->S;
}

static void exl3_plan_make(int count, int k, int n, int K, int m, exl3_lin_common* c);
// plans are cached by (count, k, n, K, m): a decode step asks for the same few shapes thousands of times
typedef struct { int count, k, n, K, m; exl3_lin_common c; } exl3_plan_entry;
static exl3_plan_entry exl3_plans[128];
static int exl3_nplans = 0;
static void exl3_plan(int count, int k, int n, int K, int m, exl3_lin_common* c) {
    for (int i = 0; i < exl3_nplans; i++) {
        const exl3_plan_entry* e = &exl3_plans[i];
        if (e->count == count && e->k == k && e->n == n && e->K == K && e->m == m) { *c = e->c; return; }
    }
    exl3_plan_make(count, k, n, K, m, c);
    if (exl3_nplans < 128) {
        exl3_plan_entry* e = &exl3_plans[exl3_nplans++];
        e->count = count; e->k = k; e->n = n; e->K = K; e->m = m; e->c = *c;
    }
}
static void exl3_plan_make(int count, int k, int n, int K, int m, exl3_lin_common* c) {
    if (!exl3_nsm) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&exl3_nsm, cudaDevAttrMultiProcessorCount, dev);
        if (exl3_nsm <= 0) exl3_nsm = 48;
    }
    static int dbg = -1, nov = 0, sov = 0;
    if (dbg < 0) {
        const char* e = getenv("K31_EXL3_DBG"); dbg = e ? atoi(e) : 0;
        e = getenv("K31_EXL3_NBC"); nov = e ? atoi(e) : 0;
        e = getenv("K31_EXL3_S"); sov = e ? atoi(e) : 0;
    }
    const int nblk = n / 128;
    int best = 1;
    for (int d = 1; d <= (nblk <= 4 ? nblk : 8); d++) {
        if (nblk % d) continue;
        exl3_plan_nbc(count, k, n, K, m, d, sov, c);
        if (count * (nblk / d) * c->S >= 2 * exl3_nsm && exl3_plan_smem(K, m, c) <= 64 * 1024) best = d;
    }
    if (nov > 0 && nblk % nov == 0 && (nov <= 8 || nov == nblk)) best = nov;
    exl3_plan_nbc(count, k, n, K, m, best, sov, c);
    c->dbg = dbg;
    c->xs = 0;
    c->early = 0;
}

// Stream the input rotation (SMEM independent of the k range: 2 CTAs an SM also at m = 16) when a split has >= 3 slabs
// and there are rows enough to matter. Does not change any output bit.
static void exl3_set_xs(exl3_lin_common* c, int m, int NM) {
    static int xmin = -1;
    if (xmin < 0) { const char* e = getenv("K31_EXL3_XS"); xmin = e ? atoi(e) : 3; if (xmin == 0) xmin = 1 << 30; }
    c->xs = c->KC >= 24 && (m >= xmin || NM * m * exl3_xs(c->KC) * 2 > 8192);
    // debug: ring overrides (do not change output bits)
    static int kg = -1, nsl = 0;
    if (kg < 0) { const char* e = getenv("K31_EXL3_KG"); kg = e ? atoi(e) : 0; e = getenv("K31_EXL3_NSL"); nsl = e ? atoi(e) : 0; }
    if (kg > 0) c->KG = kg > c->KC ? c->KC : kg;
    if (nsl >= 2 && nsl <= 8) c->NSL = nsl;
}

// one launch of the fused kernel `kind` over nit items, all m <= mmax <= 16
static int exl3_launch(const exl3_lin_common* c, const exl3_item_d* it, int nit, int kind, int K, int mmax,
                       cudaStream_t stream) {
    if (exl3_pdl < 0) { const char* e = getenv("K31_EXL3_PDL"); exl3_pdl = (e && e[0] == '0') ? 0 : 1; }
    static int g2 = -1;                                 // debug: K31_EXL3_G2=1 runs the two-mma kernel for every m
    if (g2 < 0) { const char* e = getenv("K31_EXL3_G2"); g2 = e ? atoi(e) : 0; }
    const int G = (mmax <= 8 && !g2) ? 1 : 2, NM = 1;
    const int smem = exl3_fused_smem(K, mmax, NM, c);
    if (smem > 99 * 1024 || c->NBC * c->WPN > (G == 1 ? EXL3_MAXCW : 8)) return K31_ERR_ARG;
    const void* fn = exl3_tab_fused[kind][K - 1][G - 1];
    int* set = &exl3_smem_set[kind][K - 1][G - 1];
    if (smem > 48 * 1024 && smem > *set) {
        K31_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        *set = smem;
    }
    exl3_lin_args1 a1;
    exl3_lin_args4 a4;
    exl3_lin_argsb ab;
    void* args[1];
    exl3_lin_common cc = *c;
    cc.ma = EXL3_MCG_AND; cc.mx = EXL3_MCG_XOR;
    if (kind == EXL3_KIND_LINB) { memset(&ab, 0, sizeof ab); ab.c = cc; memcpy(ab.it, it, (size_t)nit * sizeof(exl3_item_d)); args[0] = &ab; }
    else if (kind == EXL3_KIND_BF4) { memset(&a4, 0, sizeof a4); a4.c = cc; memcpy(a4.it, it, (size_t)nit * sizeof(exl3_item_d)); args[0] = &a4; }
    else { a1.c = cc; a1.it[0] = it[0]; args[0] = &a1; }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(c->upi * nit), 1, 1);
    cfg.blockDim = dim3((unsigned)((NM * c->NBC * c->WPN + (G == 1 ? 1 : 0)) * 32), 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[2];
    int na = 0;
    if (c->S > 1) {
        at[na].id = cudaLaunchAttributeClusterDimension;
        at[na].val.clusterDim.x = (unsigned)c->S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
        na++;
    }
    if (exl3_pdl) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        na++;
    }
    cfg.attrs = at;
    cfg.numAttrs = (unsigned)na;
    static int verbose = -1;                            // debug: K31_EXL3_VERBOSE=1 prints every launch's plan
    if (verbose < 0) { const char* e = getenv("K31_EXL3_VERBOSE"); verbose = e ? atoi(e) : 0; }
    if (verbose) {
        int occ = -1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, (int)cfg.blockDim.x, (size_t)smem);
        fprintf(stderr, "exl3 kind=%d K=%d [%d,%d] m=%d items=%d grid=%d block=%d smem=%d occ=%d/SM S=%d KC=%d NBC=%d WPN=%d KG=%d NSL=%d full=%d xs=%d G=%d\n",
                kind, K, c->k, c->n, mmax, nit, c->upi * nit, (int)cfg.blockDim.x, smem, occ, c->S, c->KC, c->NBC, c->WPN, c->KG, c->NSL,
                c->full, c->xs, G);
    }
    K31_CUDA(cudaLaunchKernelExC(&cfg, fn, args));
    return K31_OK;
}

static void exl3_item_set(exl3_item_d* it, const k31_exl3_mat* w0, const k31_exl3_mat* w1, const __nv_bfloat16* x, void* y,
                          int m, int ldy) {
    it->tr[0] = reinterpret_cast<const uint32_t*>(w0->trellis); it->suh[0] = w0->suh; it->svh[0] = w0->svh;
    it->tr[1] = reinterpret_cast<const uint32_t*>(w1->trellis); it->suh[1] = w1->suh; it->svh[1] = w1->svh;
    it->x = x; it->y = y; it->m = m; it->ldy = ldy;
}

// one matrix, m <= 16 rows: fp32 y (kind LIN) or bf16 y (kind BF); the same split plan, so the same fp32 values
static int exl3_fused(const k31_exl3_mat* w, const __nv_bfloat16* x, int m, void* y, int ldy, int kind, cudaStream_t stream) {
    exl3_lin_common c;
    exl3_plan(1, w->k, w->n, w->K, m, &c);
    exl3_set_xs(&c, m, 1);
    exl3_item_d it;
    exl3_item_set(&it, w, w, x, y, m, ldy);
    return exl3_launch(&c, &it, 1, kind, w->K, m, stream);
}

extern "C" int k31_exl3_linear_batch(const k31_exl3_item* items, int count, int k, int n, int K, cudaStream_t stream) {
    if (count <= 0) return K31_OK;
    if (!items || K < 1 || K > 6 || k <= 0 || n <= 0 || (k & 127) || (n & 127)) return K31_ERR_ARG;
    for (int b0 = 0; b0 < count; b0 += EXL3_BMAX) {
        const int nb = count - b0 < EXL3_BMAX ? count - b0 : EXL3_BMAX;
        exl3_item_d it[EXL3_BMAX];
        int mmax = 0;
        for (int i = 0; i < nb; i++) {
            const k31_exl3_item* s = &items[b0 + i];
            if (s->m < 0 || s->m > EXL3_FUSED_M) return K31_ERR_ARG;
            if (s->m && (!s->trellis || !s->suh || !s->svh || !s->x || !s->y)) return K31_ERR_ARG;
            if (((uintptr_t)s->trellis & 3) || ((uintptr_t)s->suh & 3) || ((uintptr_t)s->svh & 3) || ((uintptr_t)s->x & 3) ||
                ((uintptr_t)s->y & 3)) return K31_ERR_ARG;
            it[i].tr[0] = it[i].tr[1] = reinterpret_cast<const uint32_t*>(s->trellis);
            it[i].suh[0] = it[i].suh[1] = s->suh; it[i].svh[0] = it[i].svh[1] = s->svh;
            it[i].x = s->x; it[i].y = s->y; it[i].m = s->m; it[i].ldy = n;
            if (s->m > mmax) mmax = s->m;
        }
        if (!mmax) continue;
        exl3_lin_common c;
        exl3_plan(nb, k, n, K, mmax, &c);
        exl3_set_xs(&c, mmax, 1);
        int e = exl3_launch(&c, it, nb, EXL3_KIND_LINB, K, mmax, stream);
        if (e) return e;
    }
    return K31_OK;
}

static size_t exl3_al(size_t b) { return (b + 255) & ~(size_t)255; }

extern "C" void k31_exl3_set_cublas(void* handle) { exl3_cublas = (cublasHandle_t)handle; }

extern "C" int k31_exl3_reconstruct(const k31_exl3_mat* w, __half* out, cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (!out) return K31_ERR_ARG;
    exl3_tab_orig[w->K - 1]<<<dim3(w->n / 128, w->k / 128), 128, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w->trellis), w->suh, w->svh, w->n, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_exl3_reconstruct_rot(const k31_exl3_mat* w, int n0, int nc, __half* out, cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (!out || n0 < 0 || nc <= 0 || (n0 & 127) || (nc & 127) || n0 + nc > w->n || ((uintptr_t)out & 15)) return K31_ERR_ARG;
    exl3_tab_rot[w->K - 1]<<<dim3(nc / 128, w->k / 16), 256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w->trellis), w->n, n0, nc, out);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" size_t k31_exl3_workspace_bytes(const k31_exl3_mat* w, int M) {
    if (!w || M <= EXL3_LOOP_M) return 0;
    const size_t nc = (size_t)(w->n < EXL3_NCH ? w->n : EXL3_NCH);
    return exl3_al((size_t)M * w->k * 2) + exl3_al((size_t)w->k * nc * 2);
}

extern "C" int k31_exl3_linear(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, float* y, void* workspace,
                               cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (M <= 0) return K31_OK;
    if (!x || !y || ((uintptr_t)x & 3) || ((uintptr_t)y & 3)) return K31_ERR_ARG;
    if (M <= EXL3_LOOP_M) {
        for (int r0 = 0; r0 < M; r0 += EXL3_FUSED_M) {
            const int m = M - r0 < EXL3_FUSED_M ? M - r0 : EXL3_FUSED_M;
            e = exl3_fused(w, x + (size_t)r0 * w->k, m, y + (size_t)r0 * w->n, w->n, EXL3_KIND_LIN, stream);
            if (e) return e;
        }
        return K31_OK;
    }
    if (!workspace || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
    if (!exl3_cublas) {
        if (cublasCreate(&exl3_cublas) != CUBLAS_STATUS_SUCCESS) { exl3_cublas = 0; return K31_ERR_CUDA; }
    }
    if (cublasSetStream(exl3_cublas, stream) != CUBLAS_STATUS_SUCCESS) return K31_ERR_CUDA;
    const int k = w->k, n = w->n;
    __half* xh = (__half*)workspace;
    __half* wr = (__half*)((char*)workspace + exl3_al((size_t)M * k * 2));
    exl3_k_xin<<<dim3(k / 128, (M + 7) / 8), 256, 0, stream>>>(x, w->suh, xh, M, k);
    K31_CUDA(cudaGetLastError());
    const float one = 1.f, zero = 0.f;
    for (int n0 = 0; n0 < n; n0 += EXL3_NCH) {
        const int nc = n - n0 < EXL3_NCH ? n - n0 : EXL3_NCH;
        e = k31_exl3_reconstruct_rot(w, n0, nc, wr, stream);
        if (e) return e;
        // row-major y[M, n] (cols n0..) = xh[M, k] @ W_hat[k, nc]  <=>  column-major y^T = W_hat^T xh^T
        if (cublasGemmEx(exl3_cublas, CUBLAS_OP_N, CUBLAS_OP_N, nc, M, k, &one, wr, CUDA_R_16F, nc, xh, CUDA_R_16F, k,
                         &zero, y + n0, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return K31_ERR_CUDA;
    }
    exl3_k_yout<<<dim3(n / 128, (M + 7) / 8), 256, 0, stream>>>(y, w->svh, M, n);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ============================================================================================ decode once, apply to row chunks
// Prefill: W_hat (rotated basis, fp16 [k, n]) reconstructed once a matrix (k31_exl3_prepare), then any number of row
// chunks multiplied by it (k31_exl3_linear_pre: input rotation, cuBLAS fp16 GEMM with fp32 accumulation in the same
// 4096-column pieces as k31_exl3_linear's M > 64 path, output rotation). An apply call owns everything it writes
// (workspace, y) and takes its cuBLAS handle as an argument, so chunks can run on different streams at the same time.

// out[M, n] bf16 (row stride ld) = bf16_rn(H(y) * svh), y = rotated-basis sums [M, n] fp32; grid (n/128, ceil(M/8)), block 256
__global__ void __launch_bounds__(256) exl3_k_yout_bf16(const float* __restrict__ y, const __half* __restrict__ svh, int M, int n,
                                                        __nv_bfloat16* __restrict__ out, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (r >= M) return;
    const int c = blockIdx.x * 128 + 4 * lane;
    const float4 q = *reinterpret_cast<const float4*>(y + (size_t)r * n + c);
    float v[4] = {q.x, q.y, q.z, q.w};
    exl3_fwht128(v, lane);
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(svh + c);
    const float2 s0 = exl3_h2f2(__ldg(sp)), s1 = exl3_h2f2(__ldg(sp + 1));
    __nv_bfloat16 o[4];
    o[0] = __float2bfloat16(v[0] * EXL3_HS * s0.x); o[1] = __float2bfloat16(v[1] * EXL3_HS * s0.y);
    o[2] = __float2bfloat16(v[2] * EXL3_HS * s1.x); o[3] = __float2bfloat16(v[3] * EXL3_HS * s1.y);
    *reinterpret_cast<uint2*>(out + (size_t)r * ld + c) = *reinterpret_cast<const uint2*>(o);
}

extern "C" size_t k31_exl3_prepared_bytes(const k31_exl3_mat* w) { return w ? exl3_al((size_t)w->k * w->n * 2) : 0; }

extern "C" int k31_exl3_prepare(const k31_exl3_mat* w, __half* what, cudaStream_t stream) {
    if (!w) return K31_ERR_ARG;
    return k31_exl3_reconstruct_rot(w, 0, w->n, what, stream);
}

extern "C" size_t k31_exl3_pre_workspace_bytes(const k31_exl3_mat* w, int M, int bf16) {
    if (!w || M <= 0) return 0;
    return exl3_al((size_t)M * w->k * 2) + (bf16 ? exl3_al((size_t)M * w->n * 4) : 0);
}

extern "C" int k31_exl3_linear_pre(const k31_exl3_mat* w, const __half* what, const __nv_bfloat16* x, int M, void* y, int bf16,
                                   void* workspace, void* cublas, cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (M <= 0) return K31_OK;
    if (!what || !x || !y || !workspace || ((uintptr_t)workspace & 255) || ((uintptr_t)what & 15) || ((uintptr_t)x & 3) ||
        ((uintptr_t)y & 3))
        return K31_ERR_ARG;
    cublasHandle_t h = (cublasHandle_t)cublas;
    if (!h) {                                           // the module's own handle: one host thread at a time
        if (!exl3_cublas && cublasCreate(&exl3_cublas) != CUBLAS_STATUS_SUCCESS) { exl3_cublas = 0; return K31_ERR_CUDA; }
        h = exl3_cublas;
    }
    if (cublasSetStream(h, stream) != CUBLAS_STATUS_SUCCESS) return K31_ERR_CUDA;
    const int k = w->k, n = w->n;
    __half* xh = (__half*)workspace;
    float* yt = bf16 ? (float*)((char*)workspace + exl3_al((size_t)M * k * 2)) : (float*)y;
    exl3_k_xin<<<dim3(k / 128, (M + 7) / 8), 256, 0, stream>>>(x, w->suh, xh, M, k);
    K31_CUDA(cudaGetLastError());
    const float one = 1.f, zero = 0.f;
    for (int n0 = 0; n0 < n; n0 += EXL3_NCH) {
        const int nc = n - n0 < EXL3_NCH ? n - n0 : EXL3_NCH;
        // column-major: yt^T (rows n0.., ld n) = W_hat^T (rows n0.. of an [n, k] matrix, ld n) xh^T
        if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, nc, M, k, &one, what + n0, CUDA_R_16F, n, xh, CUDA_R_16F, k, &zero,
                         yt + n0, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return K31_ERR_CUDA;
    }
    if (bf16) exl3_k_yout_bf16<<<dim3(n / 128, (M + 7) / 8), 256, 0, stream>>>(yt, w->svh, M, n, (__nv_bfloat16*)y, n);
    else exl3_k_yout<<<dim3(n / 128, (M + 7) / 8), 256, 0, stream>>>(yt, w->svh, M, n);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ============================================================================================ bf16 / multi / SiTU launches
// out[M, n] bf16 (row stride ld_out) = bf16_rn(x W): one launch a 16 rows, no workspace; bit-equal to k31_exl3_linear
// followed by a float -> bf16 cast (the same split plan, the rounding done in the epilogue).
extern "C" int k31_exl3_linear_bf16(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, __nv_bfloat16* out, int ld_out,
                                    cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (M <= 0) return K31_OK;
    if (M > EXL3_LOOP_M || !x || !out || ((uintptr_t)x & 3) || ((uintptr_t)out & 3) || ld_out < w->n || (ld_out & 1)) return K31_ERR_ARG;
    for (int r0 = 0; r0 < M; r0 += EXL3_FUSED_M) {
        const int m = M - r0 < EXL3_FUSED_M ? M - r0 : EXL3_FUSED_M;
        e = exl3_fused(w, x + (size_t)r0 * w->k, m, out + (size_t)r0 * ld_out, ld_out, EXL3_KIND_BF, stream);
        if (e) return e;
    }
    return K31_OK;
}

extern "C" int k31_exl3_linear_add(const k31_exl3_mat* w, const __nv_bfloat16* x, int M, float* y, cudaStream_t stream) {
    int e = exl3_check(w);
    if (e) return e;
    if (M <= 0) return K31_OK;
    if (M > EXL3_LOOP_M || !x || !y || ((uintptr_t)x & 3) || ((uintptr_t)y & 15)) return K31_ERR_ARG;
    for (int r0 = 0; r0 < M; r0 += EXL3_FUSED_M) {
        const int m = M - r0 < EXL3_FUSED_M ? M - r0 : EXL3_FUSED_M;
        e = exl3_fused(w, x + (size_t)r0 * w->k, m, y + (size_t)r0 * w->n, w->n, EXL3_KIND_LIN_ADD, stream);
        if (e) return e;
    }
    return K31_OK;
}

// `count` matrices of one shape and bit width sharing the input x: out[j][M, n] bf16 = bf16_rn(x W_j), 4 matrices a
// launch. Every matrix keeps the split plan it has alone, so each output is bit-equal to k31_exl3_linear_bf16(w[j]).
extern "C" int k31_exl3_linear_multi(const k31_exl3_mat* const* w, int count, const __nv_bfloat16* x, int M,
                                     __nv_bfloat16* const* out, int ld_out, cudaStream_t stream) {
    if (count <= 0 || M <= 0) return K31_OK;
    if (!w || !out || !x || M > EXL3_LOOP_M || ((uintptr_t)x & 3) || (ld_out & 1)) return K31_ERR_ARG;
    for (int j = 0; j < count; j++) {
        int e = exl3_check(w[j]);
        if (e) return e;
        if (w[j]->k != w[0]->k || w[j]->n != w[0]->n || w[j]->K != w[0]->K || !out[j] || ((uintptr_t)out[j] & 3)) return K31_ERR_ARG;
    }
    if (ld_out < w[0]->n) return K31_ERR_ARG;
    static int mplan = -1;                              // debug: K31_EXL3_MULTI_PLAN=1 plans the launch as a whole
    if (mplan < 0) { const char* ev = getenv("K31_EXL3_MULTI_PLAN"); mplan = ev ? atoi(ev) : 0; }
    const int k = w[0]->k, n = w[0]->n, K = w[0]->K;
    for (int r0 = 0; r0 < M; r0 += EXL3_FUSED_M) {
        const int m = M - r0 < EXL3_FUSED_M ? M - r0 : EXL3_FUSED_M;
        for (int j0 = 0; j0 < count; j0 += EXL3_MULTI) {
            const int nj = count - j0 < EXL3_MULTI ? count - j0 : EXL3_MULTI;
            exl3_lin_common c;
            exl3_plan(mplan ? nj : 1, k, n, K, m, &c);
            exl3_set_xs(&c, m, 1);
            exl3_item_d it[EXL3_MULTI];
            for (int j = 0; j < nj; j++)
                exl3_item_set(&it[j], w[j0 + j], w[j0 + j], x + (size_t)r0 * k, out[j0 + j] + (size_t)r0 * ld_out, m, ld_out);
            int e = exl3_launch(&c, it, nj, EXL3_KIND_BF4, K, m, stream);
            if (e) return e;
        }
    }
    return K31_OK;
}

// out[M, n] bf16 = bf16_rn(situ(bf16_rn(x Wg), bf16_rn(x Wu))) (the k31_situ formula). Both matrices keep the split plan
// they have alone, so the result is bit-equal to two k31_exl3_linear + casts + k31_situ.
extern "C" int k31_exl3_gateup_situ(const k31_exl3_mat* wg, const k31_exl3_mat* wu, const __nv_bfloat16* x, int M,
                                    __nv_bfloat16* out, cudaStream_t stream) {
    int e = exl3_check(wg);
    if (e) return e;
    e = exl3_check(wu);
    if (e) return e;
    if (M <= 0) return K31_OK;
    if (wg->k != wu->k || wg->n != wu->n || wg->K != wu->K || M > EXL3_LOOP_M || !x || !out || ((uintptr_t)x & 3) ||
        ((uintptr_t)out & 3)) return K31_ERR_ARG;
    const int k = wg->k, n = wg->n, K = wg->K;
    if (exl3_pdl < 0) { const char* ev = getenv("K31_EXL3_PDL"); exl3_pdl = (ev && ev[0] == '0') ? 0 : 1; }
    for (int r0 = 0; r0 < M; r0 += EXL3_FUSED_M) {
        const int m = M - r0 < EXL3_FUSED_M ? M - r0 : EXL3_FUSED_M;
        exl3_lin_common c;
        exl3_plan(1, k, n, K, m, &c);
        exl3_item_d it;
        // two launches that stream side by side (programmatic dependent launch): the gate kernel leaves bf16_rn(x Wg)
        // in out and lets the up kernel start as soon as x is ready; the up kernel waits for it only before its
        // epilogue, where it replaces out by situ(out, bf16_rn(x Wu)). Without PDL they simply run one after the other.
        exl3_set_xs(&c, m, 1);
        c.early = exl3_pdl ? 1 : 0;
        exl3_item_set(&it, wg, wg, x + (size_t)r0 * k, out + (size_t)r0 * n, m, n);
        e = exl3_launch(&c, &it, 1, EXL3_KIND_BF, K, m, stream);
        if (e) return e;
        c.early = 0;
        exl3_item_set(&it, wu, wu, x + (size_t)r0 * k, out + (size_t)r0 * n, m, n);
        e = exl3_launch(&c, &it, 1, EXL3_KIND_SITU, K, m, stream);
        if (e) return e;
    }
    return K31_OK;
}
