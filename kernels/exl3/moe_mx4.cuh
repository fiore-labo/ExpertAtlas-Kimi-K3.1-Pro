// moe_mx4.cuh: routed experts with the checkpoint's MXFP4 weights (MX4T slices, mx4_fmt.h). Own code
// Part of moe.cu's translation unit (included there): it uses moe.cu's route kernel, argument structs, workspace
// layout, SiTU and launch helpers; the EXL3 kernels of moe.cu are not changed by it.
//
//   y[M, d] fp32 = sum over slots k (slot order) of rw[m, k] * w2_e(a_m,e),  a = bf16(situ(bf16(w1_e x_m), bf16(w3_e x_m)))
// with W = the checkpoint's weights exactly (every MXFP4 value is a bf16 value: mx4_fmt.h), x and a in bf16, fp32 sums
// on the tensor unit (mma.m16n8k16 bf16 x bf16 -> fp32): the operands of the reference (ref/ours/ep_lib.py
// experts_partial), which differs only in the order of the fp32 sums and in rounding each expert's output to bf16.
// No rotations and no scale vectors: gate/up stores bf16(sum) straight into g13, down stores its sums in the pair
// plane in the output basis, and the combine is the fma chain over the slots alone.
//
// One pair of strip kernels for every M (decode / verify units of up to 16 rows, prefill units of up to 64):
//   gate/up: CTA = (unit, w1 | w3): 24 strip warps (16 output columns each: all of i = 384) + a producer warp. The
//            members' latent rows are gathered slab by slab (128 inputs) into the mma's B-fragment order (two slab
//            buffers); the weights arrive through a TMA ring, slots of MX_KG k steps (a k step = 32 inputs of all 24
//            strips = 6528 contiguous bytes).
//   down:    CTA = unit: a = bf16(situ(g1, g3)) of all member rows once (whole k range in SMEM, the k31_situ
//            formula), then passes of 16 (24) strips over the d / 16 output strips; a pass's sums go into the pair plane.
//   merged:  (prefill with the whole plane) gate/up and down CTAs of different units side by side, as moe.cu's merged launch.
// A row's sums run over the inputs in order inside one warp, whatever its unit: its bits do not depend on the other
// rows of a call, on M, on the unit size or on the plane's column chunks. Deterministic.
// Empty slots (ridx < 0, PEX) are no members (the shared route kernel); the combine kernels skip them when
// k31_moe_layer.skip is set: the same contract as the EXL3 path.
#include "mx4_fmt.h"

#define MX_KG    2                         // k steps (32 inputs each) a ring slot: half a slab
#define MX_RB    64                        // most rows a unit (8 row groups: one mma a group and tile)
#define MX_RB_DEC 16                       // decode / verify (M <= 16): an expert's rows are one unit

// c[16 x 8] += a[16 x 16] * b[16 x 8], bf16 operands, fp32 accumulate
static __device__ __forceinline__ void mx4_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a lane's word of a tile (4 checkpoint bytes) -> its four A-fragment registers (bf16 x 2 each, exact).
// ka / kb = mx4_sk of the scales of the lane's two output rows (g and g + 8)
static __device__ __forceinline__ void mx4_dec(uint32_t w, const uint32_t* lut, uint32_t ka, uint32_t kb, uint32_t* a) {
    const uint32_t p0 = lut[w & 0xffu], p1 = lut[(w >> 8) & 0xffu], p2 = lut[(w >> 16) & 0xffu], p3 = lut[w >> 24];
    a[0] = mx4_scale(p0, ka); a[1] = mx4_scale(p1, kb); a[2] = mx4_scale(p2, ka); a[3] = mx4_scale(p3, kb);
}
// two fp32 -> bf16 x 2 (round to nearest even), lo in the low half
static __device__ __forceinline__ uint32_t mx4_f2b2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

typedef struct {                           // what the walk needs of its CTA
    const int* mp;                         // the unit's members (pairs)
    uint64_t *full, *empty;
    const unsigned char* ring;
    const uint32_t* lut;
    unsigned char *xh0, *xh1;              // input buffers (gate/up: two slabs; down: xh0 = the whole k range)
    int m, jm, NTC, NP, NSL, SLB, rp, nsl, NQ, k, ldpe, ph, nbar, nst;
    int so;                                // the CTA's first strip in the launch's column range
} moe_mxw;

// (macros over the kernel bodies' locals: lane, k, A, s_mp)
// gate/up: slab sl_ (128 inputs) of member row r_ -> the fragment-order buffer buf_ (8 k16 steps a row group)
#define MX_GATHER_LAT(r_, sl_, buf_)                                                                                   \
    {                                                                                                                  \
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(A.lat + (size_t)(s_mp[r_] / MOE_TOPK) * k + (sl_) * 128 + 4 * lane); \
        const uint32_t v0 = __ldg(xp), v1 = __ldg(xp + 1);                                                             \
        uint32_t* w = reinterpret_cast<uint32_t*>(buf_) + mx4_xword(r_, 4 * lane, 8);                                  \
        w[0] = v0; w[2] = v1;                                                                                          \
    }
// down: inputs sb_ * 128 + 4 lane .. + 3 of member row r_: a = bf16(situ(g1, g3)) (k31_situ's formula and rounding)
// -> buf_ (NQ k16 steps a row group). g13 is read with plain loads, after the wait for the kernel that wrote it.
#define MX_GATHER_ACT(r_, sb_, buf_, NQ_)                                                                              \
    {                                                                                                                  \
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(A.g13 + (size_t)s_mp[r_] * 2 * k + (sb_) * 128 + 4 * lane); \
        const float2 a0 = exl3_b2f2(xp[0]), a1 = exl3_b2f2(xp[1]);                                                     \
        const float2 u0 = exl3_b2f2(xp[k / 2]), u1 = exl3_b2f2(xp[k / 2 + 1]);                                         \
        uint32_t* w = reinterpret_cast<uint32_t*>(buf_) + mx4_xword(r_, (sb_) * 128 + 4 * lane, NQ_);                  \
        w[0] = mx4_f2b2(moe_situ(a0.x, u0.x), moe_situ(a0.y, u0.y));                                                   \
        w[2] = mx4_f2b2(moe_situ(a1.x, u1.x), moe_situ(a1.y, u1.y));                                                   \
    }

// the walk for units of GN row groups (GN a literal at every call: straight-line code, GN loads + mma a tile)
static __device__ __forceinline__ void moe_mx_walk(int DN, int GN, const moe_args& A, const moe_mxw& W, float (*acc)[4]) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int* s_mp = W.mp;
    const int m = W.m, NTC = W.NTC, NSL = W.NSL, NQ = W.NQ, k = W.k;
    const int gl = lane >> 2, t = lane & 3;
    int s = 0;
    uint32_t par = 0u;
    for (int pass = 0; pass < W.NP; pass++) {
        const int act = !DN || pass * NTC + warp < W.nst;     // down: this warp has a strip in this pass
        for (int sl = 0; sl < W.nsl; sl++) {
            if (!DN && sl + 1 < W.nsl) {                // gate/up: the next slab into the other buffer
                unsigned char* nb_ = (sl & 1) ? W.xh0 : W.xh1;
                for (int r = warp; r < m; r += NTC) {
                    // the lines of the slab after it (a load issued behind the weight stream waits for all in flight)
                    if (sl + 2 < W.nsl && (lane & 15) == 0)
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(A.lat + (size_t)(s_mp[r] / MOE_TOPK) * k + (sl + 2) * 128 + 4 * lane) : "memory");
                    MX_GATHER_LAT(r, sl + 1, nb_)
                }
            }
            // this lane's operands of row group 0, first k16 step of the slab
            const unsigned char* xs_ = (DN ? W.xh0 + sl * 8 * 256 : ((sl & 1) ? W.xh1 : W.xh0)) + lane * 8;
            for (int qs = 0; qs < 4; qs += MX_KG) {     // the slab's four k steps, MX_KG a ring slot
                exl3_mbar_wait(exl3_smem(W.full + s), par);
                if (!(A.dbg & 1) && act) {
                    const unsigned char* b0 = W.ring + s * W.SLB + warp * MX4_BLK;
#pragma unroll
                    for (int q = 0; q < MX_KG; q++) {
                        const unsigned char* b = b0 + q * W.rp;
                        const uint32_t sp = *reinterpret_cast<const uint16_t*>(b + 2 * MX4_TILE + 2 * gl);   // the scales of rows gl, gl + 8
                        const uint32_t ka = mx4_sk(sp & 0xffu), kb = mx4_sk(sp >> 8);
#pragma unroll
                        for (int tile = 0; tile < 2; tile++) {
                            uint32_t wa[4];
                            mx4_dec(*reinterpret_cast<const uint32_t*>(b + tile * MX4_TILE + 4 * lane), W.lut, ka, kb, wa);
#pragma unroll
                            for (int g8 = 0; g8 < GN; g8++) {
                                const uint2 xq = *reinterpret_cast<const uint2*>(xs_ + (g8 * NQ + 2 * (qs + q) + tile) * 256);
                                mx4_mma(acc[g8], wa, xq.x, xq.y);
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) exl3_mbar_arrive(exl3_smem(W.empty + s));
                if (++s == NSL) { s = 0; par ^= 1u; }
            }
            if (!DN) exl3_bar_cons(W.nbar);             // slab sl read by all, slab sl + 1 gathered
        }
        if (DN && act) {
            // this pass's strip of every member row -> the pair plane (output basis); the accumulators start over.
            // The plane formats are moe.cu's (fp32, fp16: every sum rounded once, int8 + an fp16 scale a row and strip)
            const int cb = (W.so + pass * NTC + warp) * 16 + gl;      // (+ the CTA's strip offset: decode split)
#pragma unroll
            for (int g8 = 0; g8 < GN; g8++) {
                const int r0 = g8 * 8 + 2 * t;
                if (W.ph == 2) {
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
                } else if (W.ph) {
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

// SMEM (dynamic): [mbarriers 128][decode table 1024][ring NSL x MX_KG k steps][inputs: row groups x k16 steps x 256 B,
// two slab buffers of 8 steps (gate/up) or one of the whole k range (down)]
// MG = 1: CTA of the merged launch: a gate/up CTA counts itself done in units[u].w, a down CTA waits for both of its unit.
// so / npl: this CTA's first strip in the launch's column range and its
// passes (decode split: the wrappers below; else 0 and Pk.ng). Down: a CTA = a run of passes of a unit (weights from strip
// tc0 + so, plane columns from 16 so); gate/up: a CTA = NTC strips of one matrix (Pk.full = 0, so = its first strip). Each
// output column is still one warp's sum over the whole k in the same order: the bits of the unsplit kernels.
static __device__ __forceinline__ void moe_mx_body(int DN, int MG, const moe_args& A, const moe_kp& Pk, int u, int jm, int so = 0, int npl = -1) {
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int s_ucount, s_u0, s_e, s_m;
    __shared__ int s_mp[MX_RB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (!MG) {
        if (!DN) exl3_griddep_wait();                  // gate/up waits for the route; a down CTA only before g13
        exl3_griddep_launch();
    }
    if (tid < MX_RB) {
        const int2 nu2 = *reinterpret_cast<const int2*>(A.nunits);
        const int u0 = A.fsel == 2 ? nu2.x : 0, nu = A.fsel == 2 ? nu2.y : nu2.x;
        if (u >= 0 && u < nu) {
            const int4 un = A.units[u0 + u];
            if (tid < un.z) s_mp[tid] = A.members[un.y + tid];
            if (tid == 0) { s_e = un.x; s_m = un.z; }
        }
        if (tid == 0) { s_ucount = nu; s_u0 = u0; }
    }
    __syncthreads();
    if (u < 0 || u >= s_ucount) {
        // a call without any MXFP4 unit: one down CTA still waits, so that this grid cannot complete before its predecessors
        if (DN && !MG && s_ucount == 0 && blockIdx.x == 0) exl3_griddep_wait();
        return;
    }
    const int m = s_m, G = (m + 7) >> 3, uw = s_u0 + u; // row groups, workspace unit slot
    const int NTC = Pk.NBC, NP = npl >= 0 ? npl : Pk.ng, NSL = Pk.NSL, k = Pk.k, n = Pk.n;
    const int nk = k >> 5, nsl = k >> 7, ntl = n >> 4;  // k steps (32 inputs), slabs (128 inputs), strips of the slice
    const int NQ = DN ? k >> 4 : 8;                     // k16 steps a row group of an input buffer
    const int tc0 = Pk.nb_first * 8;                    // first strip of this launch (column chunk)
    const int rp = (Pk.full ? ntl : NTC) * MX4_BLK, SLB = MX_KG * rp;
    const unsigned char* T0 = reinterpret_cast<const unsigned char*>(A.tab[s_e].tr[jm]);
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint64_t* empty = full + NSL;
    uint64_t* go = full + 15;                           // the consumers have issued their first loads (NSL <= 7)
    uint32_t* lut = reinterpret_cast<uint32_t*>(sm + EXL3_MBAR_B);
    unsigned char* ring = sm + EXL3_MBAR_B + MX4_LUT_BYTES;
    unsigned char* xh0 = ring + NSL * SLB;              // [G][NQ][32 lanes][8 B]
    unsigned char* xh1 = xh0 + G * NQ * 256;            // gate/up: the second slab buffer
    if (tid == 0) {
        for (int s = 0; s < NSL; s++) { exl3_mbar_init(exl3_smem(full + s), 1); exl3_mbar_init(exl3_smem(empty + s), NTC); }
        exl3_mbar_init(exl3_smem(go), NTC);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 256) lut[tid] = mx4_lut_entry((uint32_t)tid);
    __syncthreads();

    if (warp == NTC) {                                  // the producer: the unit's weights through the ring, in walk order
        if (lane == 0) {
            const char* g0 = reinterpret_cast<const char*>(T0);
            exl3_mbar_wait(exl3_smem(go), 0u);
            const int spp = nk / MX_KG;                 // ring slots a pass
            // strips from this CTA's first one to the end of the launch's range (down); gate/up: its NTC strips
            const int nst_ = DN ? (Pk.nst > 0 ? Pk.nst : NTC * Pk.ng) - so : NTC * NP;
            int s = 0, pass = 0, kb = 0;
            uint32_t par = 1u;
            for (int i = 0; i < NP * spp; i++) {
                if (i >= NSL) exl3_mbar_wait(exl3_smem(empty + s), par);
                const int s_ = s;
                if (++s == NSL) { s = 0; par ^= 1u; }
                if (A.dbg & 2) exl3_mbar_arrive(exl3_smem(full + s_));
                else if (Pk.full) {
                    const uint32_t c0 = (uint32_t)(MX_KG * rp);
                    exl3_mbar_expect(exl3_smem(full + s_), c0);
                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                } else {
                    const int sp_ = min(NTC, nst_ - pass * NTC);             // strips of this pass
                    const uint32_t c0 = (uint32_t)(sp_ * MX4_BLK);
                    exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)MX_KG * c0);
                    for (int q = 0; q < MX_KG; q++)
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + tc0 + so + pass * NTC) * MX4_BLK, c0,
                                      exl3_smem(full + s_));
                }
                kb += MX_KG;
                if (kb >= nk) { kb = 0; pass++; }
            }
        }
        return;
    }
    // ---------------- consumers. Zero operands for the rows that pad the last group
    const int NBAR = NTC * 32;
    {
        const int mrem = m - (G - 1) * 8, nb_ = DN ? 1 : 2;
        for (int j = tid; j < nb_ * NQ * 32; j += NTC * 32) {
            const int bq = j >> 5, L = j & 31;
            if ((L >> 2) >= mrem) *reinterpret_cast<uint2*>((bq >= NQ ? xh1 : xh0) + (((G - 1) * NQ + (bq >= NQ ? bq - NQ : bq)) * 32 + L) * 8) = make_uint2(0u, 0u);
        }
    }
    if (!DN) {
        // slab 0 of every member row, and the lines of slab 1 -> L2; then the producer may start
        for (int r = warp; r < m; r += NTC) {
            if ((lane & 15) == 0 && nsl > 1)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(A.lat + (size_t)(s_mp[r] / MOE_TOPK) * k + 128 + 4 * lane) : "memory");
            MX_GATHER_LAT(r, 0, xh0)
        }
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
    } else {
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go)); // the weight stream starts; g13 after the dependency wait
        if (MG) {
            // both gate/up CTAs of this unit have stored g13 (they were launched lag units = some waves earlier)
            if (tid == 0) { while (atomicAdd(const_cast<int*>(&A.units[uw].w), 0) < 2) { } }
            exl3_bar_cons(NBAR);
        } else exl3_griddep_wait();
        for (int p = warp; p < m * nsl; p += NTC) {
            const int r = p / nsl, sb = p - r * nsl;
            MX_GATHER_ACT(r, sb, xh0, NQ)
        }
    }
    exl3_bar_cons(NBAR);

    // ---------------- the walk (specialized by the number of row groups)
    float acc[8][4];
#pragma unroll
    for (int g8 = 0; g8 < 8; g8++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[g8][q] = 0.f;
    moe_mxw W;
    W.mp = s_mp; W.full = full; W.empty = empty; W.ring = ring; W.lut = lut; W.xh0 = xh0; W.xh1 = xh1;
    W.m = m; W.jm = jm; W.NTC = NTC; W.NP = NP; W.NSL = NSL; W.SLB = SLB; W.rp = rp; W.nsl = nsl; W.NQ = NQ; W.k = k;
    W.ldpe = Pk.ldpe; W.ph = A.ph; W.nbar = NBAR; W.so = so;
    W.nst = DN ? (Pk.nst > 0 ? Pk.nst : NTC * Pk.ng) - so : NTC * NP;      // (decode split) from this CTA's first strip
    switch (G) {
        case 1: moe_mx_walk(DN, 1, A, W, acc); break;
        case 2: moe_mx_walk(DN, 2, A, W, acc); break;
        case 3: moe_mx_walk(DN, 3, A, W, acc); break;
        case 4: moe_mx_walk(DN, 4, A, W, acc); break;
        case 5: moe_mx_walk(DN, 5, A, W, acc); break;
        case 6: moe_mx_walk(DN, 6, A, W, acc); break;
        case 7: moe_mx_walk(DN, 7, A, W, acc); break;
        default: moe_mx_walk(DN, 8, A, W, acc); break;
    }
    if (DN) return;
    // ---------------- gate/up: g13[pair][w1 | w3][this strip] = bf16(sum), straight from the accumulators
    {
        const int gl = lane >> 2, t = lane & 3, col = (so + warp) * 16 + gl;      // (+ the CTA's first strip: decode split)
#pragma unroll
        for (int g8 = 0; g8 < 8; g8++) {
            if (g8 < G && !(A.dbg & 16)) {
                const int r0 = g8 * 8 + 2 * t;
                if (r0 < m) {
                    __nv_bfloat16* o = A.g13 + ((size_t)s_mp[r0] * 2 + jm) * n + col;
                    o[0] = __float2bfloat16(acc[g8][0]); o[8] = __float2bfloat16(acc[g8][2]);
                }
                if (r0 + 1 < m) {
                    __nv_bfloat16* o = A.g13 + ((size_t)s_mp[r0 + 1] * 2 + jm) * n + col;
                    o[0] = __float2bfloat16(acc[g8][1]); o[8] = __float2bfloat16(acc[g8][3]);
                }
            }
        }
    }
    if (MG) {                                           // g13 of this (unit, matrix) is complete and visible: count it
        __threadfence();
        exl3_bar_cons(NBAR);
        if (tid == 0) atomicAdd(const_cast<int*>(&A.units[uw].w), 1);
    }
}

// Decode / verify (M <= 16) specialized for RG = 1 (<= 8 rows a unit) or 2 (<= 16 rows): 4 or 8 accumulators instead of 32,
// no G = 1..8 switch, zero stack spills, and 2 CTAs/SM for down (16 strip warps + producer = 544 threads).
template <int DN, int RG>
static __device__ __forceinline__ void moe_mx_dec_body(const moe_args& A, const moe_kp& Pk, int u, int jm, int so, int npl) {
    extern __shared__ __align__(16) unsigned char sm[];
    __shared__ int s_ucount, s_e, s_m;
    __shared__ int s_mp[RG * 8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (!DN) exl3_griddep_wait();
    exl3_griddep_launch();
    if (tid < RG * 8) {
        const int2 nu2 = *reinterpret_cast<const int2*>(A.nunits);
        const int u0 = A.fsel == 2 ? nu2.x : 0, nu = A.fsel == 2 ? nu2.y : nu2.x;
        if (u >= 0 && u < nu) {
            const int4 un = A.units[u0 + u];
            if (tid < un.z) s_mp[tid] = A.members[un.y + tid];
            if (tid == 0) { s_e = un.x; s_m = un.z; }
        }
        if (tid == 0) s_ucount = nu;
    }
    __syncthreads();
    if (u < 0 || u >= s_ucount) {
        if (DN && s_ucount == 0 && blockIdx.x == 0) exl3_griddep_wait();
        return;
    }
    const int m = s_m, G = RG == 1 ? 1 : ((m + 7) >> 3);
    const int NTC = Pk.NBC, NP = npl >= 0 ? npl : Pk.ng, NSL = Pk.NSL, k = Pk.k, n = Pk.n;
    const int nk = k >> 5, nsl = k >> 7, ntl = n >> 4;
    const int NQ = DN ? k >> 4 : 8;
    const int tc0 = Pk.nb_first * 8;
    const int rp = (Pk.full ? ntl : NTC) * MX4_BLK, SLB = MX_KG * rp;
    const unsigned char* T0 = reinterpret_cast<const unsigned char*>(A.tab[s_e].tr[jm]);
    uint64_t* full = reinterpret_cast<uint64_t*>(sm);
    uint64_t* empty = full + NSL;
    uint64_t* go = full + 15;
    uint32_t* lut = reinterpret_cast<uint32_t*>(sm + EXL3_MBAR_B);
    unsigned char* ring = sm + EXL3_MBAR_B + MX4_LUT_BYTES;
    unsigned char* xh0 = ring + NSL * SLB;
    unsigned char* xh1 = xh0 + G * NQ * 256;
    if (tid == 0) {
        for (int s = 0; s < NSL; s++) { exl3_mbar_init(exl3_smem(full + s), 1); exl3_mbar_init(exl3_smem(empty + s), NTC); }
        exl3_mbar_init(exl3_smem(go), NTC);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 256) lut[tid] = mx4_lut_entry((uint32_t)tid);
    __syncthreads();

    if (warp == NTC) {
        if (lane == 0) {
            const char* g0 = reinterpret_cast<const char*>(T0);
            exl3_mbar_wait(exl3_smem(go), 0u);
            const int spp = nk / MX_KG;
            const int nst_ = DN ? (Pk.nst > 0 ? Pk.nst : NTC * Pk.ng) - so : NTC * NP;
            int s = 0, pass = 0, kb = 0;
            uint32_t par = 1u;
            for (int i = 0; i < NP * spp; i++) {
                if (i >= NSL) exl3_mbar_wait(exl3_smem(empty + s), par);
                const int s_ = s;
                if (++s == NSL) { s = 0; par ^= 1u; }
                if (A.dbg & 2) exl3_mbar_arrive(exl3_smem(full + s_));
                else if (Pk.full) {
                    const uint32_t c0 = (uint32_t)(MX_KG * rp);
                    exl3_mbar_expect(exl3_smem(full + s_), c0);
                    exl3_bulk_g2s(exl3_smem(ring + s_ * SLB), g0 + (size_t)kb * rp, c0, exl3_smem(full + s_));
                } else {
                    const int sp_ = min(NTC, nst_ - pass * NTC);
                    const uint32_t c0 = (uint32_t)(sp_ * MX4_BLK);
                    exl3_mbar_expect(exl3_smem(full + s_), (uint32_t)MX_KG * c0);
                    for (int q = 0; q < MX_KG; q++)
                        exl3_bulk_g2s(exl3_smem(ring + s_ * SLB + q * rp), g0 + ((size_t)(kb + q) * ntl + tc0 + so + pass * NTC) * MX4_BLK, c0,
                                      exl3_smem(full + s_));
                }
                kb += MX_KG;
                if (kb >= nk) { kb = 0; pass++; }
            }
        }
        return;
    }
    const int NBAR = NTC * 32;
    {
        const int mrem = m - (G - 1) * 8, nb_ = DN ? 1 : 2;
        if (mrem < 8) {
            for (int j = tid; j < nb_ * NQ * 32; j += NTC * 32) {
                const int bq = j >> 5, L = j & 31;
                if ((L >> 2) >= mrem) *reinterpret_cast<uint2*>((bq >= NQ ? xh1 : xh0) + (((G - 1) * NQ + (bq >= NQ ? bq - NQ : bq)) * 32 + L) * 8) = make_uint2(0u, 0u);
            }
        }
    }
    if (!DN) {
        for (int r = warp; r < m; r += NTC) {
            if ((lane & 15) == 0 && nsl > 1)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(A.lat + (size_t)(s_mp[r] / MOE_TOPK) * k + 128 + 4 * lane) : "memory");
            MX_GATHER_LAT(r, 0, xh0)
        }
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
    } else {
        __syncwarp();
        if (lane == 0) exl3_mbar_arrive(exl3_smem(go));
        exl3_griddep_wait();
        for (int p = warp; p < m * nsl; p += NTC) {
            const int r = p / nsl, sb = p - r * nsl;
            MX_GATHER_ACT(r, sb, xh0, NQ)
        }
    }
    exl3_bar_cons(NBAR);

    float acc[RG][4];
#pragma unroll
    for (int g8 = 0; g8 < RG; g8++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[g8][q] = 0.f;
    moe_mxw W;
    W.mp = s_mp; W.full = full; W.empty = empty; W.ring = ring; W.lut = lut; W.xh0 = xh0; W.xh1 = xh1;
    W.m = m; W.jm = jm; W.NTC = NTC; W.NP = NP; W.NSL = NSL; W.SLB = SLB; W.rp = rp; W.nsl = nsl; W.NQ = NQ; W.k = k;
    W.ldpe = Pk.ldpe; W.ph = A.ph; W.nbar = NBAR; W.so = so;
    W.nst = DN ? (Pk.nst > 0 ? Pk.nst : NTC * Pk.ng) - so : NTC * NP;
    if (RG == 1 || G == 1) moe_mx_walk(DN, 1, A, W, acc);
    else moe_mx_walk(DN, 2, A, W, acc);
    if (DN) return;
    {
        const int gl = lane >> 2, t = lane & 3, col = (so + warp) * 16 + gl;
#pragma unroll
        for (int g8 = 0; g8 < RG; g8++) {
            if ((RG == 1 || g8 < G) && !(A.dbg & 16)) {
                const int r0 = g8 * 8 + 2 * t;
                if (r0 < m) {
                    __nv_bfloat16* o = A.g13 + ((size_t)s_mp[r0] * 2 + jm) * n + col;
                    o[0] = __float2bfloat16(acc[g8][0]); o[8] = __float2bfloat16(acc[g8][2]);
                }
                if (r0 + 1 < m) {
                    __nv_bfloat16* o = A.g13 + ((size_t)s_mp[r0 + 1] * 2 + jm) * n + col;
                    o[0] = __float2bfloat16(acc[g8][1]); o[8] = __float2bfloat16(acc[g8][3]);
                }
            }
        }
    }
}
#undef MX_GATHER_LAT
#undef MX_GATHER_ACT

// decode split (moe_experts_mx, M <= 16): gate/up a.mxs_gu CTAs a matrix (NTC = 24 / mxs_gu strips each,
// blocks 2 sg u + sg jm + g), down a.mxs_dn CTAs a unit (runs of passes, blocks sd u + g; g = 0 of unit 0 is block 0, which
// keeps the PDL wait of a skipped down CTA 0). 0 / 1 = one CTA as before.
__global__ void __launch_bounds__((MOE_BGU + 1) * 32, 1) mx4_k_moe_gu(const __grid_constant__ moe_args a) {
    const int sg = a.mxs_gu > 1 ? a.mxs_gu : 1, b = blockIdx.x, g = b % sg;
    moe_mx_body(0, 0, a, a.kp, b / (2 * sg), (b / sg) & 1, g * a.kp.NBC, 1);
}
__global__ void __launch_bounds__((MOE_BGU + 1) * 32, 1) mx4_k_moe_gu_d1(const __grid_constant__ moe_args a) {
    const int sg = a.mxs_gu > 1 ? a.mxs_gu : 1, b = blockIdx.x, g = b % sg;
    moe_mx_dec_body<0, 1>(a, a.kp, b / (2 * sg), (b / sg) & 1, g * a.kp.NBC, 1);
}
__global__ void __launch_bounds__((MOE_BGU + 1) * 32, 1) mx4_k_moe_gu_d2(const __grid_constant__ moe_args a) {
    const int sg = a.mxs_gu > 1 ? a.mxs_gu : 1, b = blockIdx.x, g = b % sg;
    moe_mx_dec_body<0, 2>(a, a.kp, b / (2 * sg), (b / sg) & 1, g * a.kp.NBC, 1);
}
__global__ void __launch_bounds__((MOE_BDN2 + 1) * 32, 1) mx4_k_moe_dn(const __grid_constant__ moe_args a) {
    const int sd = a.mxs_dn > 1 ? a.mxs_dn : 1, b = blockIdx.x, g = b % sd, np = a.kp.ng;
    const int p0 = g * np / sd, p1 = (g + 1) * np / sd;
    moe_mx_body(1, 0, a, a.kp, b / sd, 2, p0 * a.kp.NBC, p1 - p0);
}
__global__ void __launch_bounds__((MOE_BDN + 1) * 32, 2) mx4_k_moe_dn_d1(const __grid_constant__ moe_args a) {
    const int sd = a.mxs_dn > 1 ? a.mxs_dn : 1, b = blockIdx.x, g = b % sd, np = a.kp.ng;
    const int p0 = g * np / sd, p1 = (g + 1) * np / sd;
    moe_mx_dec_body<1, 1>(a, a.kp, b / sd, 2, p0 * a.kp.NBC, p1 - p0);
}
__global__ void __launch_bounds__((MOE_BDN + 1) * 32, 2) mx4_k_moe_dn_d2(const __grid_constant__ moe_args a) {
    const int sd = a.mxs_dn > 1 ? a.mxs_dn : 1, b = blockIdx.x, g = b % sd, np = a.kp.ng;
    const int p0 = g * np / sd, p1 = (g + 1) * np / sd;
    moe_mx_dec_body<1, 2>(a, a.kp, b / sd, 2, p0 * a.kp.NBC, p1 - p0);
}
// merged: blocks 3 i + {0, 1} = gate/up of unit i (w1, w3), 3 i + 2 = down of unit i - lag
__global__ void __launch_bounds__((MOE_BGU + 1) * 32, 1) mx4_k_moe_mg(const __grid_constant__ moe_args a) {
    const int i = blockIdx.x / 3, t = blockIdx.x - 3 * i;
    exl3_griddep_wait();
    exl3_griddep_launch();
    if (t < 2) moe_mx_body(0, 1, a, a.kp, i, t);
    else if (threadIdx.x < (a.kp2.NBC + 1) * 32) moe_mx_body(1, 1, a, a.kp2, i - a.lag, 2);
}

// ------------------------------------------------------------------------------------------------ combine
// y[m][cols of n block nb] = fma chain from 0 over the slots q = 0..15 (slot order) of rw[m][q] * pe[pair (m, q)]:
// moe.cu's combine without the rotation and the output scales (the plane holds the down outputs themselves).
// pe / psc are read without __restrict__, after the PDL wait (see moe_combine_body). SK = 1: an empty slot (ridx < 0)
// reads nothing and enters as fma(-0, +0, acc) = acc. One warp a (row, n block), block 256.
// The kernels keep the EXL3 combine kernels' parameter lists (tab is not used).
static __device__ __forceinline__ float4 mx4_plane4(int PH, const float* pe, const __half* psc, int ldpe, size_t pair, int col) {
    if (PH == 2) {
        const uint32_t qv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const signed char*>(pe) + pair * ldpe + col);
        const float sc = __half2float(psc[pair * (ldpe >> 4) + (col >> 4)]);
        return make_float4(sc * (float)(int)(signed char)(qv & 0xffu), sc * (float)(int)(signed char)((qv >> 8) & 0xffu),
                           sc * (float)(int)(signed char)((qv >> 16) & 0xffu), sc * (float)(int)(signed char)(qv >> 24));
    }
    if (PH) {
        const uint2 hq = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(pe) + pair * ldpe + col);
        const float2 a = exl3_h2f2(hq.x), b = exl3_h2f2(hq.y);
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return *reinterpret_cast<const float4*>(pe + pair * ldpe + col);
}
static __device__ __forceinline__ void moe_mx_combine_body(int PH, int OB, int SK, const float* pe, const __half* psc, int ldpe,
                                                           const float* __restrict__ rw, const int32_t* __restrict__ ridx,
                                                           int c0, int nc, int d, int M, float* __restrict__ y, const k31_moe_y16* yb, int m0) {
    const int lane = threadIdx.x & 31, nbk = nc >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = m0 + job / nbk, col = (job - (m - m0) * nbk) * 128 + 4 * lane;
    float wq[MOE_TOPK];
    uint32_t vm = 0xffffu;                              // slots with an expert (warp-uniform: one row a warp)
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) {
        if (SK && ridx[m * MOE_TOPK + q] < 0) { wq[q] = -0.f; vm &= ~(1u << q); }
        else wq[q] = rw[m * MOE_TOPK + q];
    }
    exl3_griddep_wait();
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) {
        float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (!SK || ((vm >> q) & 1u)) pv = mx4_plane4(PH, pe, psc, ldpe, (size_t)(m * MOE_TOPK + q), col);
        acc[0] = fmaf(wq[q], pv.x, acc[0]); acc[1] = fmaf(wq[q], pv.y, acc[1]);
        acc[2] = fmaf(wq[q], pv.z, acc[2]); acc[3] = fmaf(wq[q], pv.w, acc[3]);
    }
    if (y) {
        float* yo = y + (size_t)m * d + c0 + col;
        yo[0] = acc[0]; yo[1] = acc[1]; yo[2] = acc[2]; yo[3] = acc[3];
    }
    if (OB) {      // bf16 of the same sums into the row's segment (as moe_combine_body)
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
#define MX_CMB(NAME_, PH_, SK_)                                                                                        \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y) {                                               \
        moe_mx_combine_body(PH_, 0, SK_, pe, psc, ldpe, rw, ridx, c0, nc, d, M, y, 0, 0);                              \
    }
MX_CMB(mx4_k_combine, 0, 0)
MX_CMB(mx4_k_combine16, 1, 0)
MX_CMB(mx4_k_combine8, 2, 0)
MX_CMB(mx4_k_combine_s, 0, 1)
MX_CMB(mx4_k_combine16_s, 1, 1)
MX_CMB(mx4_k_combine8_s, 2, 1)
#undef MX_CMB
#define MX_CMB_B(NAME_, PH_, SK_)                                                                                      \
    __global__ void __launch_bounds__(256) NAME_(const float* pe, const __half* psc, int ldpe,                         \
                                                 const float* __restrict__ rw, const int32_t* __restrict__ ridx,       \
                                                 const k31_moe_expert* __restrict__ tab, int c0, int nc, int d, int M,  \
                                                 float* __restrict__ y, const __grid_constant__ k31_moe_y16 yb, int m0) { \
        moe_mx_combine_body(PH_, 1, SK_, pe, psc, ldpe, rw, ridx, c0, nc, d, M, y, &yb, m0);                           \
    }
MX_CMB_B(mx4_k_combine_b, 0, 0)
MX_CMB_B(mx4_k_combine16_b, 1, 0)
MX_CMB_B(mx4_k_combine8_b, 2, 0)
MX_CMB_B(mx4_k_combine_bs, 0, 1)
MX_CMB_B(mx4_k_combine16_bs, 1, 1)
MX_CMB_B(mx4_k_combine8_bs, 2, 1)
#undef MX_CMB_B
// [skip][bf16 output][plane format]
static const void* const moe_mx_cmb_fn[2][2][3] = {
    {{(const void*)mx4_k_combine, (const void*)mx4_k_combine16, (const void*)mx4_k_combine8},
     {(const void*)mx4_k_combine_b, (const void*)mx4_k_combine16_b, (const void*)mx4_k_combine8_b}},
    {{(const void*)mx4_k_combine_s, (const void*)mx4_k_combine16_s, (const void*)mx4_k_combine8_s},
     {(const void*)mx4_k_combine_bs, (const void*)mx4_k_combine16_bs, (const void*)mx4_k_combine8_bs}}};

// the combine of n slices of the same experts (a PEX node's 8 TP slices, one routing): y = ((y_0 + y_1) + ...) + y_{n-1},
// y_s = slice s's chain exactly as moe_mx_combine_body: the bits of n k31_moe_experts_dev calls summed in slice order
template <int PH, int SK>
__global__ void __launch_bounds__(256) mx4_k_combine_multi(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
                                                           const int32_t* __restrict__ ridx, int d, int M, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, nbk = d >> 7, job = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= M * nbk) return;
    const int m = job / nbk, col = (job - m * nbk) * 128 + 4 * lane, ldpe = d;
    float wq[MOE_TOPK];
    uint32_t vm = 0xffffu;
#pragma unroll
    for (int q = 0; q < MOE_TOPK; q++) {
        if (SK && ridx[m * MOE_TOPK + q] < 0) { wq[q] = -0.f; vm &= ~(1u << q); }
        else wq[q] = rw[m * MOE_TOPK + q];
    }
    exl3_griddep_wait();
    float tot[4] = {0.f, 0.f, 0.f, 0.f};
    for (int sl = 0; sl < mm.n; sl++) {
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < MOE_TOPK; q++) {
            float4 pv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (!SK || ((vm >> q) & 1u)) pv = mx4_plane4(PH, pe, psc, ldpe, (size_t)(m * MOE_TOPK + q), col);
            acc[0] = fmaf(wq[q], pv.x, acc[0]); acc[1] = fmaf(wq[q], pv.y, acc[1]);
            acc[2] = fmaf(wq[q], pv.z, acc[2]); acc[3] = fmaf(wq[q], pv.w, acc[3]);
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    *reinterpret_cast<float4*>(y + (size_t)m * d + col) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    exl3_griddep_launch();
}
static const void* const moe_mx_multi_fn[3][2] = {{(const void*)mx4_k_combine_multi<0, 0>, (const void*)mx4_k_combine_multi<0, 1>},
                                                  {(const void*)mx4_k_combine_multi<1, 0>, (const void*)mx4_k_combine_multi<1, 1>},
                                                  {(const void*)mx4_k_combine_multi<2, 0>, (const void*)mx4_k_combine_multi<2, 1>}};
// K31_MX_SKIPZ=1: the skip variant of mx4_k_combine_multi over the row's own slots only (ascending q: the
// order of the full walk, whose empty slots' steps are fma(-0, +0, acc) = acc exactly), per slice: the same bits. The
// MXFP4 twin of moe_k_combine_multi_z (a PEX node's compact rows: most of the 16 slots belong to other nodes; the full
// walk reads no plane for them but still runs their 4 FMAs a slice). The slots' weights are read inside the walk.
template <int PH>
__global__ void __launch_bounds__(256) mx4_k_combine_multi_z(const __grid_constant__ moe_multi mm, const float* __restrict__ rw,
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
        const float* pe = mm.pe[sl]; const __half* psc = mm.psc[sl];
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t mk = am; mk; mk &= mk - 1) {
            const int q = __ffs(mk) - 1;
            const float w = rw[m * MOE_TOPK + q];
            const float4 pv = mx4_plane4(PH, pe, psc, ldpe, (size_t)(m * MOE_TOPK + q), col);
            acc[0] = fmaf(w, pv.x, acc[0]); acc[1] = fmaf(w, pv.y, acc[1]);
            acc[2] = fmaf(w, pv.z, acc[2]); acc[3] = fmaf(w, pv.w, acc[3]);
        }
        if (sl == 0) { tot[0] = acc[0]; tot[1] = acc[1]; tot[2] = acc[2]; tot[3] = acc[3]; }
        else { tot[0] += acc[0]; tot[1] += acc[1]; tot[2] += acc[2]; tot[3] += acc[3]; }
    }
    *reinterpret_cast<float4*>(y + (size_t)m * d + col) = make_float4(tot[0], tot[1], tot[2], tot[3]);
    exl3_griddep_launch();
}
static const void* const moe_mx_multi_fz[3] = {(const void*)mx4_k_combine_multi_z<0>, (const void*)mx4_k_combine_multi_z<1>,
                                               (const void*)mx4_k_combine_multi_z<2>};

// ------------------------------------------------------------------------------------------------ host side
// blobs: host array [n_experts * 3] in host/model.cpp's order (w1, w2, w3 an expert) of device pointers to the MX4T
// slices (w1 / w3: [i outputs][d inputs], w2: [d outputs][i inputs]; mx4_bytes each, 16-byte aligned). An expert whose
// three pointers are null is absent (PEX), as in k31_moe_layer_init. The strip kernels are built for i = 384 (24
// gate/up strips) and d a multiple of 256.
extern "C" int k31_moe_layer_init_mx4(k31_moe_layer* L, const uint8_t* const* blobs, int n_experts, int d, int i) {
    if (!L || !blobs || n_experts <= 0 || n_experts > K31_E) return K31_ERR_ARG;
    if (i / 16 != MOE_BGU || (i & 127) || d <= 0 || d % (MOE_BDN * 16) || d > 8192) return K31_ERR_ARG;
    memset(L, 0, sizeof *L);
    k31_moe_expert* h = (k31_moe_expert*)calloc((size_t)n_experts, sizeof(k31_moe_expert));
    if (!h) return K31_ERR_ARG;
    int nabs = 0;
    for (int e = 0; e < n_experts; e++) {
        const uint8_t* q[3] = {blobs[e * 3 + 0], blobs[e * 3 + 2], blobs[e * 3 + 1]};   // w1, w3, w2
        if (!q[0] && !q[1] && !q[2]) { nabs++; continue; }                              // absent: zero entry
        for (int j = 0; j < 3; j++) {
            if (!q[j] || ((uintptr_t)q[j] & 15)) { free(h); return K31_ERR_ARG; }
            // no scale vectors: suh / svh point at the slice itself, so that moe_touch's page walks and L2 hints
            // (which take the span of an expert's nine pointers) stay inside the slices
            h[e].tr[j] = (const int16_t*)q[j]; h[e].suh[j] = (const __half*)q[j]; h[e].svh[j] = (const __half*)q[j];
        }
    }
    if (nabs == n_experts) { free(h); return K31_ERR_ARG; }
    k31_moe_expert* dtab = 0;
    if (cudaMalloc((void**)&dtab, (size_t)n_experts * sizeof(k31_moe_expert)) != cudaSuccess) { free(h); return K31_ERR_CUDA; }
    cudaError_t ce = cudaMemcpy(dtab, h, (size_t)n_experts * sizeof(k31_moe_expert), cudaMemcpyHostToDevice);
    free(h);
    if (ce != cudaSuccess) { cudaFree(dtab); return K31_ERR_CUDA; }
    L->experts = dtab; L->n_experts = n_experts; L->d = d; L->i = i;
    L->K = 4;                                           // nominal (4.25 bits a weight): moe.cu's workspace helpers take the K = 4 shapes
    L->fmt = K31_MOE_FMT_MX4;
    { const char* e = getenv("K31_MOE_PLANE16"); L->plane16 = e && atoi(e) > 0; }
    { const char* e = getenv("K31_MOE_SKIP"); L->skip = nabs > 0 || (e && atoi(e) > 0); }
    return K31_OK;
}

static int moe_mx_smem(const moe_kp* p, int DN, int rb) {
    const int rp = (p->full ? p->n / 16 : p->NBC) * MX4_BLK;
    return EXL3_MBAR_B + MX4_LUT_BYTES + p->NSL * MX_KG * rp + (rb / 8) * (DN ? p->k / 16 : 2 * 8) * 256;
}
// DN: 0 = gate/up launch, 1 = down launch, 2 = the merged launch (a->kp = gate/up plan, a->kp2 = down plan)
static int moe_mx_launch(moe_args* a, int DN, cudaStream_t s) {
    const moe_kp* p = &a->kp;
    const void* fn = DN == 0 ? (a->rb <= 8 ? (const void*)mx4_k_moe_gu_d1 : a->rb <= 16 ? (const void*)mx4_k_moe_gu_d2 : (const void*)mx4_k_moe_gu)
                   : DN == 1 ? (p->NBC == MOE_BDN && a->rb <= 8 ? (const void*)mx4_k_moe_dn_d1
                              : p->NBC == MOE_BDN && a->rb <= 16 ? (const void*)mx4_k_moe_dn_d2 : (const void*)mx4_k_moe_dn)
                   : (const void*)mx4_k_moe_mg;
    const int sg = DN == 0 && a->mxs_gu > 1 ? a->mxs_gu : 1, sd = DN == 1 && a->mxs_dn > 1 ? a->mxs_dn : 1;   // (decode split)
    int smem = moe_mx_smem(p, DN == 1, a->rb), block = (p->NBC + 1) * 32, grid = a->umax * (DN == 1 ? sd : 2 * sg);
    if (p->NSL < 2 || p->NSL > 7 || a->rb > MX_RB || (DN != 1 && p->NBC * sg != MOE_BGU) || (DN == 1 && p->NBC != MOE_BDN && p->NBC != MOE_BDN2) ||
        (DN == 2 && (sg > 1 || a->mxs_dn > 1)) || (sg > 1 && (p->full || p->NBC < 8)) || (DN == 1 && sd > p->ng))
        return K31_ERR_ARG;
    if (DN == 2) {
        const int s2 = moe_mx_smem(&a->kp2, 1, a->rb);
        if (s2 > smem) smem = s2;
        if (a->kp2.NSL < 2 || a->kp2.NSL > 7 || (a->kp2.NBC != MOE_BDN && a->kp2.NBC != MOE_BDN2)) return K31_ERR_ARG;
        grid = 3 * (a->umax + a->lag);
    }
    if (smem > moe_smax) return K31_ERR_ARG;
    int e = moe_smem_ok(fn, smem);
    if (e) return e;
    if (moe_ov("K31_MOE_VERBOSE")) {
        int occ = -1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, block, (size_t)smem);
        fprintf(stderr, "moe mx4 %s M=%d rb=%d units<=%d grid=%d block=%d smem=%d occ=%d/SM strips=%d passes=%d NSL=%d split=%d\n",
                DN == 2 ? "gate/up + down (merged)" : DN ? "down" : "gate/up", a->M, a->rb, a->umax, grid, block, smem, occ, p->NBC, p->ng, p->NSL, DN == 1 ? sd : sg);
    }
    void* av[1] = {(void*)a};
    return moe_launch(fn, av, dim3((unsigned)grid, 1, 1), block, smem, s);
}
// the down plan of the output columns [c0, c0 + nc): passes of w strip warps
static void moe_mx_plan_dn(moe_kp* p, int d, int i, int c0, int nc, int w) {
    memset(p, 0, sizeof *p);
    p->k = i; p->n = d; p->nb_first = c0 / 128; p->ldpe = nc;
    p->NBC = w; p->ng = (nc / 16 + w - 1) / w; p->nst = nc / 16; p->full = 0;
    // ring: 4 slots of two k steps (16 strips: 34.8 KB), 3 with 24 strip warps (39.2 KB): with the inputs of a 64-row
    // unit (49.2 KB) the CTA stays below the 99 KB a block may take
    p->NSL = moe_ov("K31_MX_NSLD") > 0 ? moe_ov("K31_MX_NSLD") : (w == MOE_BDN2 ? 3 : 4);
}

// moe_experts for an MX4 layer (the caller has checked the arguments, the workspace size and M): the same workspace
// layout, phases (PEX multi-slice calls), plane formats and column chunks as the EXL3 path
// fsel: 2 = the MXFP4 experts' units of a mixed table only (phase 2 on the
// mixed call's own route, no combine)
static int moe_experts_mx(const k31_moe_layer* L, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M, float* y,
                          const k31_moe_y16* y16, void* ws, size_t ws_bytes, cudaStream_t stream, int defer, int* deferred,
                          const void* wroute, int phase, int fsel = 0) {
    const int P = M * MOE_TOPK, d = L->d, i = L->i, prefill = M > 16;
    moe_args a;
    memset(&a, 0, sizeof a);
    a.tab = L->experts; a.lat = lat;
    a.fsel = fsel;
    a.M = M;
    a.dbg = moe_ov("K31_MOE_DBG");
    a.rb = prefill ? MX_RB : ((M <= 8 || fsel == 2) ? 8 : MX_RB_DEC);
    // decode / verify: an expert's <= 16 rows are one unit; prefill: units of <= 64 rows (<= moe_umax: the lists fit)
    a.umax = prefill ? (P < L->n_experts ? P : L->n_experts) + P / a.rb : moe_umax(L, M);
    char* w = (char*)ws;
    a.g13 = (__nv_bfloat16*)w;
    a.units = (const int4*)(w + moe_al((size_t)P * i * 4));
    a.nunits = (const int*)((const char*)a.units + moe_al((size_t)moe_umax(L, M) * 16));
    a.members = (const int32_t*)((const char*)a.nunits + 256);
    if (phase >= 2) {      // the members of the workspace `wroute`; the units and their count are this workspace's copy
        const int4* un_r = (const int4*)((const char*)wroute + moe_al((size_t)P * i * 4));
        a.members = (const int32_t*)((const char*)un_r + moe_al((size_t)moe_umax(L, M) * 16) + 256);
        // decode: wroute's units too (no merged launch: nothing writes units[u].w); phase 3: + the combine
        if (!prefill) { a.units = un_r; a.nunits = (const int*)((const char*)un_r + moe_al((size_t)moe_umax(L, M) * 16)); }
    }
    a.ph = moe_pfmt(L, M);
    const size_t esz = moe_esz(L, M);
    int e;
    if (phase < 2) {       // the route (moe.cu's kernel: units, members, page walks of the routed experts' slices)
        int P_ = P, E_ = L->n_experts, ru_ = a.rb, bal_ = prefill && !moe_ov("K31_MOE_NOBAL"), M_ = M;
        const __nv_bfloat16* lat_ = lat; uint2* x16_ = 0;
        int4* un = (int4*)a.units; int* nu = (int*)a.nunits; int32_t* mem = (int32_t*)a.members;
        const k31_moe_expert* tab = L->experts;
        int tb13 = (int)mx4_bytes(d, i), tb2 = (int)mx4_bytes(i, d), d_ = d, i_ = i, vec = 0;
        void* args[18] = {(void*)&ridx, &P_, &E_, &ru_, &bal_, &un, &nu, &mem, (void*)&tab, &tb13, &tb2, &d_, &i_, &vec, (void*)&lat_, &x16_, &M_,
                          (void*)moe_rt_tt};
        e = moe_launch(moe_rt_tt ? (const void*)moe_k_route_n : (const void*)moe_k_route, args, dim3((unsigned)(1 + (moe_rt_tt ? moe_rt_tt->n : 0)), 1, 1),
                       MOE_RT, 0, stream);
        if (e) return e;
    }
    if (phase == 1) return K31_OK;
    // gate/up: all 24 strips, whole k steps through the ring
    a.kp.k = d; a.kp.n = i; a.kp.NBC = MOE_BGU; a.kp.ng = 1; a.kp.full = 1;
    a.kp.NSL = moe_ov("K31_MX_NSLU") > 0 ? moe_ov("K31_MX_NSLU") : 3;
    // decode / verify (M <= 16): an expert's
    // gate/up in sg CTAs a matrix (24 / sg strips each, the ring's per-strip copies: Pk.full = 0) and its down in up to sd CTAs
    // (runs of passes); measured on 12 nodes before: 81 / 115 us a layer for a few experts against EXL3's 42 / 32 (nsys, 1 row).
    // K31_MX_SG (1, 2, 3; default 3) and K31_MX_SD (default by M: 14 / 7 / 4 / 2 for M <= 2 / 4 / 8 / 16; 1 = as before).
    if (!prefill) {
        const int sgo = (M <= 2 && moe_ov("K31_MX_SG1") > 0) ? moe_ov("K31_MX_SG1") : moe_ov("K31_MX_SG");
        int sg = sgo > 0 ? sgo : (fsel == 2 ? 2 : 3);
        if (sg != 1 && sg != 2 && sg != 3) sg = 3;
        a.mxs_gu = sg;
        if (sg > 1) { a.kp.NBC = MOE_BGU / sg; a.kp.full = 0; a.kp.nst = 0; a.kp.nb_first = 0; }
        const int sdo = (M <= 2 && moe_ov("K31_MX_SD1") > 0) ? moe_ov("K31_MX_SD1")
                      : (M <= 4 && moe_ov("K31_MX_SD4") > 0) ? moe_ov("K31_MX_SD4") : moe_ov("K31_MX_SD");
        a.mxs_dn = sdo > 0 ? sdo : (fsel == 2 ? (M <= 8 ? 3 : 2) : (M <= 2 ? 14 : M <= 4 ? 7 : M <= 8 ? 4 : 2));
    }
    const int only = moe_ov("K31_MOE_ONLY");             // debug: 1 = gate/up only, 2 = down + combine only, 3 = combine only
    // the pair plane: whole, or column chunks as the workspace allows (multiples of 256 columns: passes of 16 strips)
    char* pe0 = w + moe_ws_fixed(L, M);
    const size_t room = ws_bytes - moe_ws_fixed(L, M);
    const int gran = MOE_BDN * 16;
    const int dn_w = moe_ov("K31_MOE_BDN") == MOE_BDN2 ? MOE_BDN2 : MOE_BDN;
    int cc = d;
    if (a.ph == 2) { if (moe_pbytes(L, M, (size_t)P, d) > room) return K31_ERR_ARG; }     // int8 plane: whole plane only
    else {
        while ((size_t)P * cc * esz > room && cc > gran) cc = ((cc / 2 + gran - 1) / gran) * gran;
        if ((size_t)P * cc * esz > room) return K31_ERR_ARG;
    }
    a.pe = (float*)pe0;
    a.psc = a.ph == 2 ? (__half*)(pe0 + moe_al((size_t)P * d)) : 0;
    // prefill with the whole plane: gate/up and down CTAs side by side in one launch (K31_MOE_NOMERGE=1: two launches)
    const int merged = prefill && cc == d && !only && !moe_ov("K31_MOE_NOMERGE");
    if (phase >= 2 && (cc != d || only)) return K31_ERR_ARG;            // the multi-slice combine reads whole planes
    if (merged) {
        moe_mx_plan_dn(&a.kp2, d, i, 0, d, dn_w);
        a.lag = moe_ov("K31_MOE_LAG") > 0 ? moe_ov("K31_MOE_LAG") : (fsel ? 32 : 48);
        e = moe_mx_launch(&a, 2, stream);
        if (e) return e;
    } else if (only != 2 && only != 3) {
        e = moe_mx_launch(&a, 0, stream);
        if (e) return e;
    }
    if (only == 1) return K31_OK;
    for (int c0 = 0; c0 < d; c0 += cc) {
        const int nc = d - c0 < cc ? d - c0 : cc;
        if (!merged && only != 3) {
            moe_mx_plan_dn(&a.kp, d, i, c0, nc, nc == d ? dn_w : MOE_BDN);
            const int sd0 = a.mxs_dn;
            if (a.mxs_dn > a.kp.ng) a.mxs_dn = a.kp.ng;            // (decode split) at most a pass a CTA
            e = moe_mx_launch(&a, 1, stream);
            a.mxs_dn = sd0;
            if (e) return e;
        }
        if (defer && y16 && !y && cc == d && only != 1) { *deferred = 1; return K31_OK; }   // the caller launches the combine by rows
        if (phase == 2) return K31_OK;                   // k31_moe_experts_multi combines the slices
        const float* pec = a.pe; const __half* psc = a.psc; int ld = nc, c0_ = c0, nc_ = nc, d_ = d, M_ = M, m0_ = 0;
        const k31_moe_expert* tab = L->experts;
        k31_moe_y16 yb_;
        if (y16) yb_ = *y16; else memset(&yb_, 0, sizeof yb_);
        void* args[13] = {(void*)&pec, (void*)&psc, &ld, (void*)&rw, (void*)&ridx, (void*)&tab, &c0_, &nc_, &d_, &M_, (void*)&y, (void*)&yb_, &m0_};
        const void* fn = moe_mx_cmb_fn[L->skip ? 1 : 0][y16 ? 1 : 0][a.ph];
        e = moe_launch(fn, args, dim3((unsigned)((M * (nc / 128) + 7) / 8), 1, 1), 256, 0, stream);
        if (e) return e;
    }
    return K31_OK;
}
