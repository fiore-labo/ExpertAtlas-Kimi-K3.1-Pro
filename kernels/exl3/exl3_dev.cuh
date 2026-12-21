// exl3_dev.cuh: device helpers shared by the EXL3 kernels (exl3.cu, moe.cu): trellis decode, FWHT, conversions,
// TMA / mbarrier / cluster / mma wrappers. Own code (module A1); see README.md for the format.
#pragma once
#include "k31.h"
#include <stdint.h>

#define EXL3_HS        0.08838834764831845f   // 1/sqrt(128) (fp32 rounding = torch's)
#define EXL3_MAXCW     12                     // max consumer warps of the fused kernel
#define EXL3_THREADS   ((EXL3_MAXCW + 1) * 32) // + 1 producer warp (TMA)
#define EXL3_MAXS      8                      // portable cluster size = max split-K
#define EXL3_YS        132                    // fp32 row stride of the partial tile
#define EXL3_FUSED_M   16
#define EXL3_LOOP_M    64
#define EXL3_MBAR_B    128                    // mbarrier area at the start of the fused kernels' SMEM
#define EXL3_NCH       4096                   // column chunk of the M > 64 path

// ============================================================================================ trellis decode
// Bitstream of a 16x16 tile: 256*K bits in 8*K uint32 words, word i = u16[2i] | u16[2i+1] << 16, read MSB first.
// Value p (0..255) is the 16-bit window ending at bit (p+1)*K (circular). Lane L of a warp owns values 8L..8L+7,
// which are exactly the mma B fragment (k rows 2(L%4)+{0,1,8,9}, n cols L/4 and L/4+8) of the tile.
// All 8 windows of a lane lie in the 64 bits ending at E = 8(L+1)K (7K + 16 <= 64 for K <= 6).

// word indices (i0, i1, i2) = (q-2, q-1, q) mod 8K, q = E/32, and rem = E % 32 of this lane
static __device__ __forceinline__ void exl3_lane_map(int K, int lane, int* i0, int* i1, int* i2, int* rem) {
    const int W = 8 * K, E = 8 * (lane + 1) * K, q = E >> 5;
    *rem = E & 31;
    *i2 = q >= W ? q - W : q;
    *i1 = q - 1 < 0 ? q - 1 + W : q - 1;
    *i0 = q - 2 < 0 ? q - 2 + W : q - 2;
}

// GB10 issues ~2.4 warp-instructions a cycle an SM whatever the instruction (add, multiply, logic, byte permute, fp16x2
// add; tests/exl3/ipc_probe.cu) and is saturated from ~12 warps an SM on, so the decode's speed is its SASS instruction
// count. Two things keep that count down:
//  * the codebook's mask and xor take one LOP3 instead of two when both constants sit in registers the compiler cannot
//    see through: callers pass ma / mx = EXL3_MCG_AND / EXL3_MCG_XOR read from their kernel arguments (a literal works
//    too, with two instructions);
//  * K = 2: the 8 states of a lane are 16-bit fields at even bit offsets of one 32-bit window; three shifts make every
//    field byte-aligned, then one byte permute each extracts it (11 instructions instead of 15 shift + mask ones).
#define EXL3_MCG_AND 0x8fff8fffu
#define EXL3_MCG_XOR 0x3b603b60u

// two mcg codebook values (16-bit states s0, s1) -> half2 bits (s0 in the low half); bit-exact with exllamav3.
// (the mask / xor are the same for both 16-bit halves, so they commute with the byte permutes)
static __device__ __forceinline__ uint32_t exl3_mcg2(uint32_t s0, uint32_t s1, uint32_t ma, uint32_t mx) {
    const uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
    const uint32_t lo = (__byte_perm(x0, x1, 0x5410) & ma) ^ mx, hi = (__byte_perm(x0, x1, 0x7632) & ma) ^ mx;
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

// a = word i0 (K > 2), b = word i1, c = word i2 (K != 4). f[0..3] = values (0,1) (2,3) (4,5) (6,7) as half2.
static __device__ __forceinline__ void exl3_decode(int K, uint32_t a, uint32_t b, uint32_t c, int rem, uint32_t* f, uint32_t ma,
                                                   uint32_t mx) {
    uint32_t s[8];
    if (K == 2) {
        const uint32_t v0 = __funnelshift_l(c, b, rem), v2 = v0 >> 2, v4 = v0 >> 4, v6 = v0 >> 6;
        // state j = bits [14 - 2j, 30 - 2j) of v0: bytes 1..2 (j < 4) or 0..1 of v0 >> (6 - 2 (j & 3))
        s[0] = __byte_perm(v6, 0u, 0x4421); s[4] = __byte_perm(v6, 0u, 0x4410);
        s[1] = __byte_perm(v4, 0u, 0x4421); s[5] = __byte_perm(v4, 0u, 0x4410);
        s[2] = __byte_perm(v2, 0u, 0x4421); s[6] = __byte_perm(v2, 0u, 0x4410);
        s[3] = __byte_perm(v0, 0u, 0x4421); s[7] = __byte_perm(v0, 0u, 0x4410);
    } else {
        uint32_t vhi, vlo;
        if (K < 2) { vhi = 0u; vlo = __funnelshift_l(c, b, rem); }
        else if (K == 4) { vhi = a; vlo = b; }
        else { vhi = __funnelshift_l(b, a, rem); vlo = __funnelshift_l(c, b, rem); }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int sh = (7 - j) * K;
            if (sh + 16 <= 32) s[j] = (vlo >> sh) & 0xffffu;
            else if (sh >= 32) s[j] = (vhi >> (sh - 32)) & 0xffffu;
            else s[j] = __funnelshift_r(vlo, vhi, sh) & 0xffffu;
        }
    }
    f[0] = exl3_mcg2(s[0], s[1], ma, mx);
    f[1] = exl3_mcg2(s[2], s[3], ma, mx);
    f[2] = exl3_mcg2(s[4], s[5], ma, mx);
    f[3] = exl3_mcg2(s[6], s[7], ma, mx);
}

// row / column inside the 16x16 tile of lane value j
static __device__ __forceinline__ int exl3_vrow(int lane, int j) { return 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1); }
static __device__ __forceinline__ int exl3_vcol(int lane, int j) { return (lane >> 2) + 8 * (j >> 2); }

// unscaled Walsh-Hadamard transform of 128 fp32 values, 4 consecutive a lane (element 4*lane + i)
static __device__ __forceinline__ void exl3_fwht128(float* v, int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], h);
            v[i] = (lane & h) ? p - v[i] : v[i] + p;
        }
    }
}

static __device__ __forceinline__ float2 exl3_h2f2(uint32_t u) {
    __half2 h = *reinterpret_cast<__half2*>(&u);
    return __half22float2(h);
}
static __device__ __forceinline__ float2 exl3_b2f2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
static __device__ __forceinline__ uint32_t exl3_f2h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

static __device__ __forceinline__ uint32_t exl3_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
static __device__ __forceinline__ void exl3_mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}
static __device__ __forceinline__ void exl3_mbar_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void exl3_mbar_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
static __device__ __forceinline__ void exl3_mbar_wait(uint32_t a, uint32_t parity) {
    asm volatile("{\n\t.reg .pred p;\n"
                 "EXL3_WAIT_%=:\n\t"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
                 "@!p bra EXL3_WAIT_%=;\n}" :: "r"(a), "r"(parity) : "memory");
}
static __device__ __forceinline__ void exl3_bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
static __device__ __forceinline__ void exl3_cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
static __device__ __forceinline__ uint32_t exl3_cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
static __device__ __forceinline__ float4 exl3_ld_dsmem4(const float* local, uint32_t rank) {
    uint32_t a = exl3_smem(local), ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
    float4 v;
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ra) : "memory");
    return v;
}
static __device__ __forceinline__ void exl3_bar_cons(int nthreads) {   // consumer warps only (named barrier 1)
    asm volatile("bar.sync 1, %0;" :: "r"(nthreads) : "memory");
}
static __device__ __forceinline__ void exl3_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void exl3_griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void exl3_griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// pull [p, p + bytes) from DRAM into L2 without waiting (bytes <= 64 KiB, p 16-byte aligned, bytes a multiple of 16)
static __device__ __forceinline__ void exl3_prefetch_l2(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

// ============================================================================================ ARQ v3.2 D1 helpers
// D1 sign codec (Decision 2, v3.2 #11): x >= 0 -> bit 0 (+1.0h = 0x3c00), x < 0 -> bit 1 (-1.0h = 0xbc00).
// Lane l reads byte l of the 32-byte tile for tensor-core values 8*l .. 8*l+7.
static __device__ __forceinline__ void exl3_arq_decode_sign(const uint32_t* __restrict__ tile, int lane, uint32_t* d) {
    const uint32_t b = (uint32_t)__ldg(reinterpret_cast<const uint8_t*>(tile) + lane);
    d[0] = ((b & 0x01u) << 15) | ((b & 0x02u) << 30) | 0x3c003c00u;
    d[1] = ((b & 0x04u) << 13) | ((b & 0x08u) << 28) | 0x3c003c00u;
    d[2] = ((b & 0x10u) << 11) | ((b & 0x20u) << 26) | 0x3c003c00u;
    d[3] = ((b & 0x40u) << 9)  | ((b & 0x80u) << 24) | 0x3c003c00u;
}

// D1 K=1 trellis mcg codec: 8 uint32 words (32 B) per 16x16 tile; reuses exl3_lane_map(1, ...) & exl3_decode(1, ...).
static __device__ __forceinline__ void exl3_arq_decode_trellis(const uint32_t* __restrict__ tile, int lane, uint32_t* d,
                                                               uint32_t ma, uint32_t mx) {
    int i0, i1, i2, rem;
    exl3_lane_map(1, lane, &i0, &i1, &i2, &rem);
    const uint32_t b = __ldg(tile + i1);
    const uint32_t c = __ldg(tile + i2);
    exl3_decode(1, 0u, b, c, rem, d, ma, mx);
}

// Fetch 2D fp16 scales for f[0..1] (col = nt_in_block*16 + g) and f[2..3] (col = nt_in_block*16 + g + 8).
// gk = 128 (8 k-tiles) -> k_group = kt_local >> 3.
static __device__ __forceinline__ void exl3_arq_load_scale(const __half* __restrict__ d1s_slot, int kt_local,
                                                           int nt_in_block, int lane, int gn,
                                                           __half2* s0, __half2* s1) {
    const int kg = kt_local >> 3;
    if (gn == 128) {
        const __half2 h = __half2half2(__ldg(d1s_slot + kg));
        *s0 = h; *s1 = h;
    } else if (gn == 16) {
        const __half2 h = __half2half2(__ldg(d1s_slot + kg * 8 + nt_in_block));
        *s0 = h; *s1 = h;
    } else {
        const int col0 = nt_in_block * 16 + (lane >> 2);
        *s0 = __half2half2(__ldg(d1s_slot + kg * 128 + col0));
        *s1 = __half2half2(__ldg(d1s_slot + kg * 128 + col0 + 8));
    }
}

// Apply ARQ D1 residual (Method A: __hfma2 in rotated fp16 tile fragments) onto decoded L0 fragments f[0..3].
// rc is a compile-time constant (K31_ARQ_RC_TRELLIS, K31_ARQ_RC_SIGN, or K31_ARQ_RC_PAIR_TCQ) inside specialized kernels.
static __device__ __forceinline__ uint32_t exl3_pair_tcq_cb_load(int lane);
static __device__ __forceinline__ void exl3_pair_tcq_lane_map(int lane, int* i1, int* i2, int* rem);
static __device__ __forceinline__ void exl3_arq_decode_pair_tcq(const uint32_t* __restrict__ tile, int lane, uint32_t* d);

static __device__ __forceinline__ void exl3_arq_apply_tile(int rc, int gn, const uint32_t* __restrict__ d1_slot,
                                                           const __half* __restrict__ d1s_slot, int kt_local,
                                                           int nt_in_block, int lane, uint32_t ma, uint32_t mx,
                                                           uint32_t* f) {
    const int tw_u32 = (rc == K31_ARQ_RC_PAIR_TCQ) ? 10 : 8;
    const uint32_t* tile = d1_slot + ((size_t)kt_local * 8 + nt_in_block) * tw_u32;
    uint32_t d[4];
    if (rc == K31_ARQ_RC_TRELLIS) exl3_arq_decode_trellis(tile, lane, d, ma, mx);
    else if (rc == K31_ARQ_RC_PAIR_TCQ) exl3_arq_decode_pair_tcq(tile, lane, d);
    else exl3_arq_decode_sign(tile, lane, d);
    __half2 s0, s1;
    exl3_arq_load_scale(d1s_slot, kt_local, nt_in_block, lane, gn, &s0, &s1);
    __half2 h0 = __hfma2(*reinterpret_cast<const __half2*>(&d[0]), s0, *reinterpret_cast<const __half2*>(&f[0]));
    __half2 h1 = __hfma2(*reinterpret_cast<const __half2*>(&d[1]), s0, *reinterpret_cast<const __half2*>(&f[1]));
    __half2 h2 = __hfma2(*reinterpret_cast<const __half2*>(&d[2]), s1, *reinterpret_cast<const __half2*>(&f[2]));
    __half2 h3 = __hfma2(*reinterpret_cast<const __half2*>(&d[3]), s1, *reinterpret_cast<const __half2*>(&f[3]));
    f[0] = *reinterpret_cast<const uint32_t*>(&h0);
    f[1] = *reinterpret_cast<const uint32_t*>(&h1);
    f[2] = *reinterpret_cast<const uint32_t*>(&h2);
    f[3] = *reinterpret_cast<const uint32_t*>(&h3);
}

// Single-LOP3 mcg2 helper for register-tight ARQ kernels: uses immediate EXL3_MCG_AND (0 regs) + 1 reg mx.
// Bit-exact with exl3_mcg2 (truth table (a & b) ^ c = (0xf0 & 0xcc) ^ 0xaa = 0x6a).
static __device__ __forceinline__ uint32_t exl3_mcg2_arq(uint32_t s0, uint32_t s1, uint32_t mx) {
    const uint32_t x0 = s0 * 0xCBAC1FEDu, x1 = s1 * 0xCBAC1FEDu;
    const uint32_t p0 = __byte_perm(x0, x1, 0x5410), p1 = __byte_perm(x0, x1, 0x7632);
    uint32_t lo, hi, r;
    asm("lop3.b32 %0, %1, 0x8fff8fff, %2, 0x6a;" : "=r"(lo) : "r"(p0), "r"(mx));
    asm("lop3.b32 %0, %1, 0x8fff8fff, %2, 0x6a;" : "=r"(hi) : "r"(p1), "r"(mx));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(lo), "r"(hi));
    return r;
}

static __device__ __forceinline__ uint32_t exl3_hfma2_u32(uint32_t d, __half2 s, uint32_t f) {
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&d), s, *reinterpret_cast<const __half2*>(&f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Extract pair q (values 2q, 2q+1) from pre-shifted L0 window (K=2 or K=3/4).
static __device__ __forceinline__ void exl3_extract_pair(int K, int q, uint32_t v0, uint32_t v2, uint32_t v4, uint32_t v6,
                                                         uint32_t vhi, uint32_t vlo, uint32_t* s0, uint32_t* s1) {
    if (K == 2) {
        const uint32_t sel = (q < 2) ? 0x4421u : 0x4410u;
        if ((q & 1) == 0) {
            *s0 = __byte_perm(v6, 0u, sel);
            *s1 = __byte_perm(v4, 0u, sel);
        } else {
            *s0 = __byte_perm(v2, 0u, sel);
            *s1 = __byte_perm(v0, 0u, sel);
        }
    } else {
        const int sh0 = (7 - 2 * q) * K, sh1 = (6 - 2 * q) * K;
        if (sh0 + 16 <= 32) *s0 = (vlo >> sh0) & 0xffffu;
        else if (sh0 >= 32) *s0 = (vhi >> (sh0 - 32)) & 0xffffu;
        else *s0 = __funnelshift_r(vlo, vhi, sh0) & 0xffffu;
        if (sh1 + 16 <= 32) *s1 = (vlo >> sh1) & 0xffffu;
        else if (sh1 >= 32) *s1 = (vhi >> (sh1 - 32)) & 0xffffu;
        else *s1 = __funnelshift_r(vlo, vhi, sh1) & 0xffffu;
    }
}

// Fused ILP decode of L0 (K=2/3) + R1 (K=1 mcg residual) with hoisted lane maps; bit-exact with exl3_decode + exl3_arq_apply_tile_smem.
static __device__ __forceinline__ void exl3_decode_and_arq1(int K, uint32_t a, uint32_t b, uint32_t c, int rem,
                                                            uint32_t d1_b, uint32_t d1_c, int d1_rem,
                                                            __half2 s0, __half2 s1, uint32_t* f, uint32_t mx) {
    uint32_t v0 = 0u, v2 = 0u, v4 = 0u, v6 = 0u, vhi = 0u, vlo = 0u;
    if (K == 2) {
        v0 = __funnelshift_l(c, b, rem); v2 = v0 >> 2; v4 = v0 >> 4; v6 = v0 >> 6;
    } else if (K == 4) {
        vhi = a; vlo = b;
    } else {
        vhi = __funnelshift_l(b, a, rem); vlo = __funnelshift_l(c, b, rem);
    }
    const uint32_t dvlo = __funnelshift_l(d1_c, d1_b, d1_rem);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        uint32_t ls0, ls1;
        exl3_extract_pair(K, q, v0, v2, v4, v6, vhi, vlo, &ls0, &ls1);
        const int rsh0 = 7 - 2 * q, rsh1 = 6 - 2 * q;
        const uint32_t rs0 = (dvlo >> rsh0) & 0xffffu;
        const uint32_t rs1 = (rsh1 > 0 ? (dvlo >> rsh1) : dvlo) & 0xffffu;
        const uint32_t lf = exl3_mcg2_arq(ls0, ls1, mx);
        const uint32_t rf = exl3_mcg2_arq(rs0, rs1, mx);
        f[q] = exl3_hfma2_u32(rf, (q < 2) ? s0 : s1, lf);
    }
}

// Fused ILP decode of L0 (K=2/3) + R2 (K=2 mcg residual) with hoisted lane maps; bit-exact with exl3_decode + exl3_arq_apply_r2_smem.
static __device__ __forceinline__ void exl3_decode_and_arqr2(int K, uint32_t a, uint32_t b, uint32_t c, int rem,
                                                             uint32_t r2_b, uint32_t r2_c, int r2_rem,
                                                             __half2 s_h2, uint32_t* f, uint32_t mx) {
    uint32_t v0 = 0u, v2 = 0u, v4 = 0u, v6 = 0u, vhi = 0u, vlo = 0u;
    if (K == 2) {
        v0 = __funnelshift_l(c, b, rem); v2 = v0 >> 2; v4 = v0 >> 4; v6 = v0 >> 6;
    } else if (K == 4) {
        vhi = a; vlo = b;
    } else {
        vhi = __funnelshift_l(b, a, rem); vlo = __funnelshift_l(c, b, rem);
    }
    const uint32_t rv0 = __funnelshift_l(r2_c, r2_b, r2_rem), rv2 = rv0 >> 2, rv4 = rv0 >> 4, rv6 = rv0 >> 6;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        uint32_t ls0, ls1, rs0, rs1;
        exl3_extract_pair(K, q, v0, v2, v4, v6, vhi, vlo, &ls0, &ls1);
        exl3_extract_pair(2, q, rv0, rv2, rv4, rv6, 0u, 0u, &rs0, &rs1);
        const uint32_t lf = exl3_mcg2_arq(ls0, ls1, mx);
        const uint32_t rf = exl3_mcg2_arq(rs0, rs1, mx);
        f[q] = exl3_hfma2_u32(rf, s_h2, lf);
    }
}

// Apply ARQ D1 residual from SMEM tile using precomputed (d1_i1, d1_i2, d1_rem) lane map (sign or trellis, e.g. S2 D2).
static __device__ __forceinline__ void exl3_arq_apply_tile_smem_map(int rc, const uint32_t* __restrict__ d1_tile,
                                                                    int d1_i1, int d1_i2, int d1_rem,
                                                                    int lane, uint32_t mx,
                                                                    __half2 s0, __half2 s1, uint32_t* f) {
    if (rc == K31_ARQ_RC_TRELLIS) {
        const uint32_t dvlo = __funnelshift_l(d1_tile[d1_i2], d1_tile[d1_i1], d1_rem);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int rsh0 = 7 - 2 * q, rsh1 = 6 - 2 * q;
            const uint32_t rs0 = (dvlo >> rsh0) & 0xffffu;
            const uint32_t rs1 = (rsh1 > 0 ? (dvlo >> rsh1) : dvlo) & 0xffffu;
            const uint32_t rf = exl3_mcg2_arq(rs0, rs1, mx);
            f[q] = exl3_hfma2_u32(rf, (q < 2) ? s0 : s1, f[q]);
        }
    } else {
        const uint32_t b = (uint32_t)reinterpret_cast<const uint8_t*>(d1_tile)[lane];
        const uint32_t d0 = ((b & 0x01u) << 15) | ((b & 0x02u) << 30) | 0x3c003c00u;
        const uint32_t d1 = ((b & 0x04u) << 13) | ((b & 0x08u) << 28) | 0x3c003c00u;
        const uint32_t d2 = ((b & 0x10u) << 11) | ((b & 0x20u) << 26) | 0x3c003c00u;
        const uint32_t d3 = ((b & 0x40u) << 9)  | ((b & 0x80u) << 24) | 0x3c003c00u;
        f[0] = exl3_hfma2_u32(d0, s0, f[0]);
        f[1] = exl3_hfma2_u32(d1, s0, f[1]);
        f[2] = exl3_hfma2_u32(d2, s1, f[2]);
        f[3] = exl3_hfma2_u32(d3, s1, f[3]);
    }
}

// Apply ARQ D1 residual from SMEM tile (TMA-streamed into ring; zero global loads in inner loop).
static __device__ __forceinline__ void exl3_arq_apply_tile_smem(int rc, const uint32_t* __restrict__ d1_tile,
                                                                int lane, uint32_t ma, uint32_t mx,
                                                                __half2 s0, __half2 s1, uint32_t* f) {
    int d1_i0 = 0, d1_i1 = 0, d1_i2 = 0, d1_rem = 0;
    if (rc == K31_ARQ_RC_TRELLIS) exl3_lane_map(1, lane, &d1_i0, &d1_i1, &d1_i2, &d1_rem);
    (void)ma;
    exl3_arq_apply_tile_smem_map(rc, d1_tile, d1_i1, d1_i2, d1_rem, lane, mx, s0, s1, f);
}

// Direct K=2 mcg residual tile (64 B = 16 u32) in SMEM, reusing caller's K=2 (i1, i2, rem), gn=128 scalar half2 scale.
static __device__ __forceinline__ void exl3_arq_apply_r2_smem(const uint32_t* __restrict__ r2_tile,
                                                              int i1, int i2, int rem,
                                                              uint32_t ma, uint32_t mx,
                                                              __half2 s_h2, uint32_t* f) {
    uint32_t d[4];
    exl3_decode(2, 0u, r2_tile[i1], r2_tile[i2], rem, d, ma, mx);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        f[q] = exl3_hfma2_u32(d[q], s_h2, f[q]);
    }
}

// Same for K!=2 base (e.g. K=3 base + R2 2-bit -> 5-bit): computes K=2 lane map locally.
static __device__ __forceinline__ void exl3_arq_apply_r2_smem_lane(const uint32_t* __restrict__ r2_tile,
                                                                   int lane, uint32_t ma, uint32_t mx,
                                                                   __half2 s_h2, uint32_t* f) {
    int r2_i0, r2_i1, r2_i2, r2_rem;
    exl3_lane_map(2, lane, &r2_i0, &r2_i1, &r2_i2, &r2_rem);
    exl3_arq_apply_r2_smem(r2_tile, r2_i1, r2_i2, r2_rem, ma, mx, s_h2, f);
}

// ============================================================================================ ARQ v4.0 RC_PAIR_TCQ_128
// 1.250 bpw (40 B/tile = 10 uint32, 320 B/k-row = 16B/64B TMA-aligned), W=7 (32-state) 128-entry quadrant-symmetric
// half2 2D-Trellis. Universal pure-Gaussian 32-entry half2 codebook (seed=505, val512 MSE=0.21969, -17.0% vs K=1 mcg).
// Decodes 4 half2 pairs in 23 pure sm_121a SASS instrs/tile (vs 50 for K=1 mcg) with 0 stack spills:
//   - 1 reg cb_h2 per lane hoisted outside loop -> hardware-masked SHFL.IDX(cb_h2, vs) (no & 31u needed)
//   - Exact 14-bit algebraic sign-flip identity (proven over all 16,384 vs in [0..16383]):
//       bit 15 of (vs * 0x02000400u) == (vs >> 5) & 1 (sx), bit 31 == (vs >> 6) & 1 (sy), zero bit overlap!
//       LOP3(0x78): raw ^ ((vs * 0x02000400u) & 0x80008000u)
static __device__ __constant__ uint32_t EXL3_PAIR_TCQ128_CB[32] = {
    0x3d2c3846u, 0xb8e03e2au, 0xb8a531c3u, 0xc03eb9b3u,
    0xb9c6bfb0u, 0x368f38e3u, 0xbd5f3854u, 0x3128b93du,
    0xb89035f6u, 0xbf083b6fu, 0xbd67bb2fu, 0x3c5f3786u,
    0xae3cb965u, 0x3e7eb602u, 0x35363597u, 0x3c8c3f0bu,
    0xb743391eu, 0x3a20b402u, 0xb788bde1u, 0x37b23c53u,
    0xb80d387bu, 0x3c58bcf5u, 0xb31bb906u, 0xbd6cb811u,
    0x3691be53u, 0x34423ad6u, 0x39143358u, 0xb57ab805u,
    0xbddfb8d9u, 0xb6663462u, 0x37433f2fu, 0x39a4b870u,
};

static __device__ __forceinline__ uint32_t exl3_pair_tcq_cb_load(int lane) {
    return EXL3_PAIR_TCQ128_CB[lane];
}

static __device__ __forceinline__ void exl3_pair_tcq_lane_map(int lane, int* i1, int* i2, int* rem) {
    const int bpos = lane * 10;
    *i1 = bpos >> 5;
    *i2 = (*i1 == 9) ? 0 : (*i1 + 1);
    *rem = bpos & 31;
}

static __device__ __forceinline__ uint32_t exl3_lop3_xor_and(uint32_t raw, uint32_t m, uint32_t mask) {
    uint32_t d;
    // a ^ (b & c): 0xF0 ^ (0xCC & 0xAA) = 0x78
    asm("lop3.b32 %0, %1, %2, %3, 0x78;" : "=r"(d) : "r"(raw), "r"(m), "r"(mask));
    return d;
}

static __device__ __forceinline__ void exl3_arq_decode_pair_tcq(const uint32_t* __restrict__ tile, int lane, uint32_t* d) {
    int i1, i2, rem;
    exl3_pair_tcq_lane_map(lane, &i1, &i2, &rem);
    const uint32_t cb_h2 = exl3_pair_tcq_cb_load(lane);
    const uint32_t vlo = __funnelshift_r(__ldg(tile + i1), __ldg(tile + i2), rem) & 0x3FFFu;
    const int sh[4] = {0, 2, 5, 7};
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint32_t vs = vlo >> sh[q];
        const uint32_t raw = __shfl_sync(0xffffffffu, cb_h2, vs);
        d[q] = exl3_lop3_xor_and(raw, vs * 0x02000400u, 0x80008000u);
    }
}

// Fused ILP decode of L0 (K=2/3) + R1 (RC_PAIR_TCQ_128, 1.250 bpw) with hoisted lane map and cb_h2 register.
static __device__ __forceinline__ void exl3_decode_and_pair_tcq(int K, uint32_t a, uint32_t b, uint32_t c, int rem,
                                                                uint32_t pt_b, uint32_t pt_c, int pt_rem,
                                                                uint32_t cb_h2, __half2 s0, __half2 s1,
                                                                uint32_t* f, uint32_t mx) {
    uint32_t v0 = 0u, v2 = 0u, v4 = 0u, v6 = 0u, vhi = 0u, vlo = 0u;
    if (K == 2) {
        v0 = __funnelshift_l(c, b, rem); v2 = v0 >> 2; v4 = v0 >> 4; v6 = v0 >> 6;
    } else if (K == 4) {
        vhi = a; vlo = b;
    } else {
        vhi = __funnelshift_l(b, a, rem); vlo = __funnelshift_l(c, b, rem);
    }
    const uint32_t pvlo = __funnelshift_r(pt_b, pt_c, pt_rem) & 0x3FFFu;
    const int sh[4] = {0, 2, 5, 7};
#pragma unroll
    for (int q = 0; q < 4; q++) {
        uint32_t ls0, ls1;
        exl3_extract_pair(K, q, v0, v2, v4, v6, vhi, vlo, &ls0, &ls1);
        const uint32_t vs = pvlo >> sh[q];
        const uint32_t raw = __shfl_sync(0xffffffffu, cb_h2, vs);
        const uint32_t lf = exl3_mcg2_arq(ls0, ls1, mx);
        const uint32_t rf = exl3_lop3_xor_and(raw, vs * 0x02000400u, 0x80008000u);
        f[q] = exl3_hfma2_u32(rf, (q < 2) ? s0 : s1, lf);
    }
}

// ============================================================================================ ARQ-GTCQ32-ALU7 (1.500 bpw)
// Zero-SHFL Blackwell sm_121a ALU-only L=32 sliding-window trellis decoder (unified K2 in {2, 3, 4, 6}).
// Bit-exact 0-ULP match to arq_gtcq32.cuh and libarq_gtcq32_encoder.so.
// 7 full-rate ALU instrs/pair (IMAD + SHF.R + IMAD + 2x DP4A + PRMT + HSUB2), 2-reg lane map, 0 branches, 0 masks.
#define EXL3_GTCQ32_C1    0x9E3779B1u
#define EXL3_GTCQ32_C2    0x85EBCA77u
#define EXL3_GTCQ32_SCALE (1774.0f / 262144.0f)

typedef struct {
    uint32_t i0;  // b0 >> 5 in [0..4*K2-1]
    uint32_t sh;  // b0 & 31 in [0..31]
} exl3_gtcq32_map;

static __device__ __forceinline__ exl3_gtcq32_map exl3_gtcq32_lane_map(uint32_t k2, uint32_t lane) {
    const uint32_t b0 = (4u * lane + 1u) * k2;
    exl3_gtcq32_map m = {b0 >> 5u, b0 & 31u};
    return m;
}

static __device__ __forceinline__ uint32_t exl3_gtcq32_shf_l(uint32_t lo, uint32_t hi, uint32_t shift) {
    uint32_t out;
    asm("shf.l.clamp.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

static __device__ __forceinline__ uint32_t exl3_gtcq32_rot16(uint32_t x) {
    uint32_t out;
    asm("shf.r.wrap.b32 %0, %1, %1, 16;" : "=r"(out) : "r"(x));
    return out;
}

static __device__ __forceinline__ uint32_t exl3_gtcq32_decode_alu7_pair(uint32_t w) {
    const uint32_t x1 = w * EXL3_GTCQ32_C1;
    const uint32_t r1 = exl3_gtcq32_rot16(x1);
    const uint32_t x2 = r1 * EXL3_GTCQ32_C2;
    uint32_t s0, s1, out;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(x1), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(x2), "r"(0x01010101u), "r"(0x6400u));
    const uint32_t sums = __byte_perm(s0, s1, 0x5410u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(sums), "r"(0x65FE65FEu));
    return out;
}

// Decode 16x16 tile directly into mma.m16n8k16 A-fragment order wa[0..3] = {f[0], f[2], f[1], f[3]}.
template <uint32_t K2>
static __device__ __forceinline__ void exl3_gtcq32_decode_alu7_tile(const uint32_t* __restrict__ tw,
                                                                     const exl3_gtcq32_map& m, uint32_t wa[4]) {
    constexpr uint32_t words = 4u * K2;
    const uint32_t i0 = m.i0;
    const uint32_t nz = (i0 > 0u);
    const uint32_t a  = tw[i0 - nz] & (0u - nz);
    const uint32_t b  = tw[i0];
    const uint32_t c  = tw[i0 + (i0 + 1u < words)];
    const uint32_t w0 = exl3_gtcq32_shf_l(b, a, m.sh);
    const uint32_t lo = exl3_gtcq32_shf_l(c, b, m.sh);
    const uint32_t w1 = exl3_gtcq32_shf_l(lo, w0, K2);
    const uint32_t w2 = exl3_gtcq32_shf_l(lo, w0, 2u * K2);
    const uint32_t w3 = exl3_gtcq32_shf_l(lo, w0, 3u * K2);
    wa[0] = exl3_gtcq32_decode_alu7_pair(w0);
    wa[2] = exl3_gtcq32_decode_alu7_pair(w1);
    wa[1] = exl3_gtcq32_decode_alu7_pair(w2);
    wa[3] = exl3_gtcq32_decode_alu7_pair(w3);
}

// ============================================================================================ ARQ-GTCQ-CF8 (2.0..4.0 bpw)
// 100% Original ARQ format (0.0% EXL3): non-circular L-bit sliding window over 4-tile (1024-weight) warp strips,
// unified 100%-SMEM ladder L(K2) = 14 + K2/2 -> {4:16, 5:16, 6:17, 7:17, 8:18}.
// 8 full-rate ALU instrs/pair (2xIMAD + 2xDP4A + PRMT + 2xHFMA2 + HMUL2; 0 SHFL, 0 LUT, 0 rot16, 0 FP16 overflow).
// Cornish-Fisher cubic parameters (a=0.931, b=0.025):
//   S*sqrt(b) = 0.0010697788 -> fp16 0x1461 | -1534*S*sqrt(b) = -1.6410407 -> fp16 0xBE91 | a = 0.931 -> fp16 0x3B73
#define EXL3_CF8_C1         0x50627349u
#define EXL3_CF8_S_ALPHA_H2 0x14611461u
#define EXL3_CF8_M_ALPHA_H2 0xBE91BE91u
#define EXL3_CF8_A_H2       0x3B733B73u
#define EXL3_CF8_INV_ALPHA  6.324555320336759f

typedef struct {
    uint32_t wi;
    uint32_t sh;
} exl3_cf8_map;

template <uint32_t K2>
static __device__ __forceinline__ exl3_cf8_map exl3_cf8_lane_map(uint32_t lane) {
    constexpr uint32_t L  = 14u + (K2 / 2u);
    constexpr uint32_t K0 = K2 / 2u;
    const uint32_t start0 = 32u + lane * (4u * K2) + K0 - L;
    exl3_cf8_map m = {start0 >> 5u, start0 & 31u};
    return m;
}

template <uint32_t L, uint32_t OFF>
static __device__ __forceinline__ uint32_t exl3_cf8_extract_l(uint32_t vhi, uint32_t vlo) {
    constexpr uint32_t MASK = (1u << L) - 1u;
    if constexpr (OFF == 0u) {
        return vhi >> (32u - L);
    } else if constexpr (OFF + L <= 32u) {
        return (vhi >> (32u - L - OFF)) & MASK;
    } else if constexpr (OFF >= 32u) {
        return (vlo >> (64u - L - OFF)) & MASK;
    } else {
        return exl3_gtcq32_shf_l(vlo, vhi, OFF) >> (32u - L);
    }
}

static __device__ __forceinline__ uint32_t exl3_cf8_decode_pair_h2(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * EXL3_CF8_C1;
    const uint32_t x1 = w1 * EXL3_CF8_C1;
    uint32_t s0, s1;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s0) : "r"(x0), "r"(0x01010101u), "r"(0x6400u));
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(s1) : "r"(x1), "r"(0x01010101u), "r"(0x6400u));
    const uint32_t sums = __byte_perm(s0, s1, 0x5410u);
    uint32_t u_s, poly, out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(u_s)  : "r"(sums), "r"(EXL3_CF8_S_ALPHA_H2), "r"(EXL3_CF8_M_ALPHA_H2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(poly) : "r"(u_s),  "r"(u_s),                 "r"(EXL3_CF8_A_H2));
    asm("mul.rn.f16x2 %0, %1, %2;"     : "=r"(out)  : "r"(u_s),  "r"(poly));
    return out;
}

// Decode one 16x16 CF8 tile directly from unpadded TMA SMEM `tw[0..4*K2-1]` into mma.m16n8k16 A-fragment `wa[0..3]`.
// `prefix_w` holds the 32 bits immediately preceding `tw[0]` (init_state for tile 0 of a 4-tile strip, else `tw[-1]`).
template <uint32_t K2>
static __device__ __forceinline__ void exl3_cf8_decode_tile_strip(
    const uint32_t* __restrict__ tw, uint32_t prefix_w, const exl3_cf8_map& m, uint32_t wa[4])
{
    constexpr uint32_t L    = 14u + (K2 / 2u);
    constexpr uint32_t K0   = K2 / 2u;
    constexpr uint32_t K1   = K2 - K0;
    constexpr uint32_t WPT  = 4u * K2;
    constexpr uint32_t SPAN = 3u * K2 + K1 + L;

    const uint32_t a   = (m.wi == 0u) ? prefix_w : tw[m.wi - 1u];
    const uint32_t b   = (m.wi < WPT) ? tw[m.wi] : 0u;
    const uint32_t vhi = exl3_gtcq32_shf_l(b, a, m.sh);
    uint32_t vlo = 0u;
    if constexpr (SPAN > 32u) {
        const uint32_t c = (m.wi + 1u < WPT) ? tw[m.wi + 1u] : 0u;
        vlo = exl3_gtcq32_shf_l(c, b, m.sh);
    }

    const uint32_t w0 = exl3_cf8_extract_l<L, 0u>(vhi, vlo);
    const uint32_t w1 = exl3_cf8_extract_l<L, K1>(vhi, vlo);
    const uint32_t w2 = exl3_cf8_extract_l<L, K2>(vhi, vlo);
    const uint32_t w3 = exl3_cf8_extract_l<L, K2 + K1>(vhi, vlo);
    const uint32_t w4 = exl3_cf8_extract_l<L, 2u * K2>(vhi, vlo);
    const uint32_t w5 = exl3_cf8_extract_l<L, 2u * K2 + K1>(vhi, vlo);
    const uint32_t w6 = exl3_cf8_extract_l<L, 3u * K2>(vhi, vlo);
    const uint32_t w7 = exl3_cf8_extract_l<L, 3u * K2 + K1>(vhi, vlo);

    wa[0] = exl3_cf8_decode_pair_h2(w0, w1);
    wa[2] = exl3_cf8_decode_pair_h2(w2, w3);
    wa[1] = exl3_cf8_decode_pair_h2(w4, w5);
    wa[3] = exl3_cf8_decode_pair_h2(w6, w7);
}
