// roce.cu: device side of the k31 RoCE collectives (host/roce.h; protocol in kernels/roce/README.md). sm_121a only.
// One kernel a collective. Every block: read the epoch (last completed sequence, device memory), stage its share of
// the input into the pinned send slot, help ring the doorbell (the last block to arrive writes the descriptor), wait
// for the peers' sequence flags, reduce / copy, and the last block to finish publishes the new epoch.
// The all-reduce sums in rank order 0..W-1 in fp32, so every element is computed the same way on every rank.
// Better C: POD structs, static free functions, the dtype / algorithm as literal int arguments; no templates.
#include "roce.h"
#include "k31_roce12.cuh"
#include <stdlib.h>
#include <string.h>

#define RT_THREADS 512
#define RT_CTR_STAGE1 4
#define RT_CTR_STAGE2 5
#define RT_CTR_TAIL   6

// ------------------------------------------------------------------------------------------------ memory access
static __device__ __forceinline__ uint32_t ld_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void st_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ uint32_t ld_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void st_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void st_release_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
static __device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
static __device__ __forceinline__ void fence_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
static __device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
static __device__ __forceinline__ uint4 ld_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// peer data written by the NIC: strong system-scope loads (never a stale L1 line)
static __device__ __forceinline__ uint4 ld_sys_v4(const void* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void st_v4(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

static __device__ __forceinline__ uint8_t* recv_slot(const k31_roce_dev* g, int src, uint32_t slot) {
    return g->recv + ((uint64_t)src * K31_ROCE_SLOTS + slot) * g->slot_bytes;
}

// ------------------------------------------------------------------------------------------------ protocol steps
// block prologue: 0 when the communicator is poisoned (the kernel then does nothing), else the next sequence
static __device__ __forceinline__ uint32_t begin(const k31_roce_dev* g) {
    __shared__ uint32_t sh_seq;
    if (threadIdx.x == 0) sh_seq = ld_gpu(g->dstate + 1) != 0 ? 0u : ld_gpu(g->dstate) + 1u;
    __syncthreads();
    return sh_seq;
}

// After this block's stores to the send slot: the last block of the grid publishes descriptor `seq`.
// Descriptor = two u64 words, each carrying seq in its low half (single-copy atomic), so the proxy needs no second
// fence: it takes the descriptor once both words show seq. Word a's release store orders the staged data before it.
static __device__ __forceinline__ void ring(const k31_roce_dev* g, uint32_t seq, uint32_t kind, uint32_t nbytes,
                                            uint32_t chunk, int ctr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        bool last = true;
        if (gridDim.x > 1) {
            fence_sys();
            const uint32_t prior = atomicAdd(g->dstate + ctr, 1u);
            last = prior == gridDim.x - 1;
            if (last) { atomicExch(g->dstate + ctr, 0u); fence_sys(); }
        }
        if (last) {
            if (g->trace) g->trace[(seq % K31_ROCE_TRACE_N) * 2] = gtimer();
            uint64_t* e = (uint64_t*)(g->ring + (seq % K31_ROCE_RING) * 4);
            st_release_sys_u64(e, ((uint64_t)nbytes << 32) | seq);
            st_relaxed_sys_u64(e + 1, ((uint64_t)((kind << 24) | (chunk >> 4)) << 32) | seq);
        }
    }
}

// the first failure of this communicator records itself (the proxy prints it, the host API reports it)
static __device__ void fail(const k31_roce_dev* g, uint32_t code, uint32_t seq, uint32_t missing, uint32_t tag,
                            uint64_t waited) {
    if (atomicCAS(g->dstate + 1, 0u, code) == 0u) {
        st_sys(g->err + 1, seq);
        st_sys(g->err + 2, missing);
        st_sys(g->err + 3, tag);
        st_sys(g->err + 4, (uint32_t)(waited / 1000000ull));
        st_sys(g->err + 5, (uint32_t)g->rank);
        fence_sys();
        st_sys(g->err, code);
    } else {
        st_gpu(g->dstate + 1, code);
    }
}

// L2 prefetch (TMA engine, fire and forget) of chunk ci of the hint list
static __device__ __forceinline__ void pf_chunk(const k31_roce_pf* pf, uint32_t ci) {
    uint32_t r = 0;
#pragma unroll
    for (uint32_t q = 1; q < K31_ROCE_PF_MAX; q++) r += (q < pf->count && ci >= pf->first[q]) ? 1u : 0u;
    const uint32_t off = (ci - pf->first[r]) * pf->chunk, left = pf->bytes[r] - off;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf->p[r] + off), "r"(left < pf->chunk ? left : pf->chunk) : "memory");
}

// Wait until every peer's flag for `slot` shows `seq` (warp 0 polls, one lane a peer). false on a timeout / abort.
// With hints (g->pf.count != 0): pf.threads threads of block 0 outside the polling warp request the hint chunks in
// order (thread j: chunks j, j + threads, ...; *pfc = its next chunk, kept across the waits of one kernel) until the
// polling warp has seen every flag: the wait itself never waits for a prefetch.
static __device__ __forceinline__ bool wait_flags(const k31_roce_dev* g, uint32_t slot, uint32_t seq, uint32_t tag, uint32_t* pfc) {
    __shared__ uint32_t sh_ok;
    __shared__ volatile uint32_t sh_arr;
    const bool hint = g->pf.count != 0 && blockIdx.x == 0;
    if (hint) {
        if (threadIdx.x == 0) sh_arr = 0;
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        const int stripes = g->stripes > 1 ? g->stripes : 1;
        const int nfl = g->world * stripes;
        const int lane = threadIdx.x;
        const int src = lane < nfl ? (lane % g->world) : 0;
        const bool need = lane < nfl && src != g->rank;
        const uint32_t* f = g->flags + slot * (K31_ROCE_FLAG_LINE / 4) + lane;
        bool ok = !need;
        uint32_t it = 0, stop = 0;
        const uint64_t t0 = gtimer();
        for (;;) {
            if (!ok) ok = ld_sys(f) == seq;
            if (__all_sync(0xffffffffu, ok)) break;
            if ((++it & 63u) == 0) {
                uint64_t waited = 0;
                if (lane == 0) {
                    waited = gtimer() - t0;
                    stop = ld_sys(g->abort_word) != 0 ? K31_ROCE_E_ABORT : waited > g->timeout_ns ? K31_ROCE_E_TIMEOUT : 0u;
                }
                stop = __shfl_sync(0xffffffffu, stop, 0);
                if (stop) {
                    uint32_t missing = __ballot_sync(0xffffffffu, !ok);
                    if (stripes > 1) {
                        uint32_t rm = 0;
                        for (int s = 0; s < stripes; s++) rm |= (missing >> (s * g->world)) & ((1u << g->world) - 1u);
                        missing = rm;
                    }
                    if (lane == 0) fail(g, stop, seq, missing, tag, waited);
                    break;
                }
            }
        }
        if (lane == 0) {
            if (hint) sh_arr = 1;
            if (!stop) fence_sys();
            if (g->trace && blockIdx.x == 0) g->trace[(seq % K31_ROCE_TRACE_N) * 2 + 1] = gtimer();
            sh_ok = stop == 0;
        }
    } else if (hint && threadIdx.x - 32 < g->pf.threads) {
        uint32_t ci = *pfc;
        const uint32_t nch = g->pf.first[g->pf.count];
        while (ci < nch && sh_arr == 0) {
            pf_chunk(&g->pf, ci);
            ci += g->pf.threads;
        }
        *pfc = ci;
    }
    __syncthreads();
    return sh_ok != 0;
}

// the last block to finish publishes the epoch
static __device__ __forceinline__ void tail(const k31_roce_dev* g, uint32_t seq) {
    __syncthreads();
    if (threadIdx.x == 0) {
        bool last = true;
        if (gridDim.x > 1) {
            __threadfence();
            last = atomicAdd(g->dstate + RT_CTR_TAIL, 1u) == gridDim.x - 1;
            if (last) atomicExch(g->dstate + RT_CTR_TAIL, 0u);
        }
        if (last) st_gpu(g->dstate, seq);
    }
}

// rank-order sum of one 16-byte pack (fp32 x4 or bf16 x8, fp32 accumulation); src s == rank reads `mine`
static __device__ __forceinline__ uint4 sum_pack(const int BF16, const k31_roce_dev* g, const uint8_t* mine,
                                                 uint32_t slot, uint64_t off) {
    uint4 w[K31_ROCE_MAX_WORLD];
#pragma unroll
    for (int s = 0; s < K31_ROCE_MAX_WORLD; s++)
        if (s < g->world) w[s] = s == g->rank ? ld_v4(mine) : ld_sys_v4(recv_slot(g, s, slot) + off);
    float acc[8];
#pragma unroll
    for (int s = 0; s < K31_ROCE_MAX_WORLD; s++) {
        if (s >= g->world) break;
        const uint32_t v[4] = {w[s].x, w[s].y, w[s].z, w[s].w};
        if (BF16) {
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float lo = __uint_as_float(v[q] << 16), hi = __uint_as_float(v[q] & 0xffff0000u);
                if (s == 0) { acc[2 * q] = lo; acc[2 * q + 1] = hi; }
                else { acc[2 * q] = __fadd_rn(acc[2 * q], lo); acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], hi); }
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; q++) acc[q] = s == 0 ? __uint_as_float(v[q]) : __fadd_rn(acc[q], __uint_as_float(v[q]));
        }
    }
    uint4 o;
    if (BF16) {
        o.x = pack_bf16x2(acc[0], acc[1]); o.y = pack_bf16x2(acc[2], acc[3]);
        o.z = pack_bf16x2(acc[4], acc[5]); o.w = pack_bf16x2(acc[6], acc[7]);
    } else {
        o.x = __float_as_uint(acc[0]); o.y = __float_as_uint(acc[1]);
        o.z = __float_as_uint(acc[2]); o.w = __float_as_uint(acc[3]);
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ all-reduce
static __device__ __forceinline__ void st_v2(void* p, uint2 v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
static __device__ __forceinline__ uint2 ld_sys_v2(const void* p) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}
// fp32 x4 -> bf16 x4 (round to nearest even once)
static __device__ __forceinline__ uint2 f32x4_bf16(uint4 v) {
    uint2 o;
    o.x = pack_bf16x2(__uint_as_float(v.x), __uint_as_float(v.y));
    o.y = pack_bf16x2(__uint_as_float(v.z), __uint_as_float(v.w));
    return o;
}
// PDL: wait for the previous kernel's memory before anything else (a no-op without the launch attribute). Our own
// dependents are released after the last wait (g.pdl = 1) or, with g.pdl & 2, right after the first doorbell.
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void pdl_release() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

static __device__ __forceinline__ uint2 ld_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
static __device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
// bf16 x4: bf16(a + b) per element (fp32 add of the two bf16 values, one rounding) = k31_add_bf16 / k_add
static __device__ __forceinline__ uint2 bf16x4_add(uint2 a, uint2 b) {
    uint2 o;
    o.x = pack_bf16x2(__fadd_rn(bf_lo(a.x), bf_lo(b.x)), __fadd_rn(bf_hi(a.x), bf_hi(b.x)));
    o.y = pack_bf16x2(__fadd_rn(bf_lo(a.y), bf_lo(b.y)), __fadd_rn(bf_hi(a.y), bf_hi(b.y)));
    return o;
}
// the output of one pack whose sum is the bf16 x4 `sum`: SET writes it, ADD writes bf16(out + sum) (the residual)
static __device__ __forceinline__ void put_bf16(uint8_t* out, uint32_t mode, uint2 sum) {
    st_v2(out, mode == K31_ROCE_ADD ? bf16x4_add(ld_v2(out), sum) : sum);
}

// All-reduce of one or two fp32 (or one bf16) buffers taken as one payload: pack i of the payload = pack i of segment
// 0 for i < P[0], else pack i - P[0] of segment 1. OUTB = 0: in place (fp32, or BF16 = 1: bf16 summed in fp32, rounded
// once). OUTB = 1: fp32 in, bf16 out per segment (out[s] [P][8 bytes]): the owner rounds its fp32 sum once, phase 2
// carries bf16 (half the bytes), and the output phase writes it (SET) or adds it to out (ADD: the residual epilogue
// prefix = bf16(prefix + bf16(sum))); the inputs are left unchanged.
// One-shot: everyone sends all packs to everyone, every rank sums all. Two-shot: chunk k = payload packs
// [k*cp, min(P, (k+1)*cp)) belongs to rank k; phase 1 scatters chunk k to rank k (seq), rank k sums it in rank order
// and broadcasts the sum (seq + 1). Same pack index -> same thread in stage and reduce (one-shot), so no block can
// overwrite a pack another block has yet to stage; two-shot never stages the own chunk it overwrites.
// Each thread loads its first pack before it reads the epoch (two DRAM latencies in parallel).
static __device__ __forceinline__ uint8_t* ar_in(const k31_roce_ar* a, uint32_t i) {
    return i < a->P[0] ? a->in[0] + (uint64_t)i * 16 : a->in[1] + (uint64_t)(i - a->P[0]) * 16;
}
static __device__ __forceinline__ uint8_t* ar_outp(const k31_roce_ar* a, uint32_t i, uint32_t* mode) {
    if (i < a->P[0]) { *mode = a->omode[0]; return a->out[0] + (uint64_t)i * 8; }
    *mode = a->omode[1];
    return a->out[1] + (uint64_t)(i - a->P[0]) * 8;
}
static __device__ __forceinline__ void ar_out(const k31_roce_ar* a, uint32_t i, uint2 sum) {
    uint32_t mode;
    uint8_t* o = ar_outp(a, i, &mode);
    put_bf16(o, mode, sum);
}
#define RT_UNROLL 4   // packs a thread loads before it stores any (independent DRAM / L2 latencies overlap)

static __device__ __forceinline__ void allreduce(const int BF16, const int OUTB, const int TWO, k31_roce_dev g,
                                                 k31_roce_ar a) {
    pdl_wait();
    uint32_t pfc = threadIdx.x >= 32 ? threadIdx.x - 32 : 0u;   // this thread's next hint chunk
    const uint32_t me = (uint32_t)g.rank, P = a.P[0] + a.P[1], cp = a.cp;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const uint32_t mine_lo = TWO ? me * cp : 0u;
    const uint32_t mine_n = TWO ? (P > mine_lo ? (P - mine_lo < cp ? P - mine_lo : cp) : 0u) : 0u;
    const bool pre_ok = idx < P && (!TWO || idx - mine_lo >= mine_n);
    uint4 pre = make_uint4(0u, 0u, 0u, 0u);
    if (pre_ok) pre = ld_v4(ar_in(&a, idx));
    const uint32_t seq0 = begin(&g);
    if (seq0 == 0) return;
    const uint32_t slot0 = seq0 & 1u;
    uint8_t* snd0 = g.send + (uint64_t)slot0 * g.slot_bytes;
    if (pre_ok) st_v4(snd0 + (uint64_t)idx * 16, pre);
    for (uint32_t i0 = idx + stride; i0 < P; i0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < P && (!TWO || i - mine_lo >= mine_n)) v[u] = ld_v4(ar_in(&a, i));
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < P && (!TWO || i - mine_lo >= mine_n)) st_v4(snd0 + (uint64_t)i * 16, v[u]);
        }
    }
    ring(&g, seq0, TWO ? K31_ROCE_DB_SCATTER : K31_ROCE_DB_BCAST, P * 16, TWO ? cp * 16 : 0u, RT_CTR_STAGE1);
    if (g.pdl & 2) pdl_release();                    // early release: the next PDL kernel's prologue overlaps the waits
    if (!wait_flags(&g, slot0, seq0, TWO ? 0x21u : 0x11u, &pfc)) return;
    if (!TWO) {
        if (!(g.pdl & 2)) pdl_release();
        for (uint32_t i = idx; i < P; i += stride) {
            uint8_t* in = ar_in(&a, i);
            const uint4 v = sum_pack(BF16, &g, in, slot0, (uint64_t)i * 16);
            if (OUTB) ar_out(&a, i, f32x4_bf16(v));
            else st_v4(in, v);
        }
        tail(&g, seq0);
        return;
    }
    const uint32_t seq1 = seq0 + 1, slot1 = seq1 & 1u;
    uint8_t* snd1 = g.send + (uint64_t)slot1 * g.slot_bytes;
    for (uint32_t j = idx; j < mine_n; j += stride) {
        uint8_t* in = ar_in(&a, mine_lo + j);
        const uint4 v = sum_pack(BF16, &g, in, slot0, (uint64_t)j * 16);
        if (OUTB) {
            const uint2 b = f32x4_bf16(v);
            st_v2(snd1 + (uint64_t)j * 8, b);
            ar_out(&a, mine_lo + j, b);
        } else {
            st_v4(snd1 + (uint64_t)j * 16, v);
            st_v4(in, v);
        }
    }
    ring(&g, seq1, K31_ROCE_DB_BCAST, mine_n * (OUTB ? 8u : 16u), 0u, RT_CTR_STAGE2);
    if (!wait_flags(&g, slot1, seq1, 0x22u, &pfc)) return;
    if (!(g.pdl & 2)) pdl_release();
    // the other ranks' chunks: payload pack t of chunk r = t / cp, loads of RT_UNROLL packs first
    for (uint32_t t0 = idx; t0 < P; t0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
        uint2 w[RT_UNROLL], o[RT_UNROLL];
        uint8_t* op[RT_UNROLL];
        uint32_t om[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, r = t / cp, j = t - r * cp;
            if (t >= P || r == me) continue;
            if (OUTB) {
                w[u] = ld_sys_v2(recv_slot(&g, (int)r, slot1) + (uint64_t)j * 8);
                op[u] = ar_outp(&a, t, &om[u]);
                if (om[u] == K31_ROCE_ADD) o[u] = ld_v2(op[u]);
            } else {
                v[u] = ld_sys_v4(recv_slot(&g, (int)r, slot1) + (uint64_t)j * 16);
            }
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, r = t / cp;
            if (t >= P || r == me) continue;
            if (OUTB) st_v2(op[u], om[u] == K31_ROCE_ADD ? bf16x4_add(o[u], w[u]) : w[u]);
            else st_v4(ar_in(&a, t), v[u]);
        }
    }
    tail(&g, seq1);
}

#define RT_AR(name, BF16, OUTB, TWO) \
    extern "C" __global__ void __launch_bounds__(RT_THREADS) name(k31_roce_dev g, k31_roce_ar a) { allreduce(BF16, OUTB, TWO, g, a); }
RT_AR(k31_roce_ar1_f32, 0, 0, 0)
RT_AR(k31_roce_ar2_f32, 0, 0, 1)
RT_AR(k31_roce_ar1_bf16, 1, 0, 0)
RT_AR(k31_roce_ar2_bf16, 1, 0, 1)
RT_AR(k31_roce_ar1_f32b, 0, 1, 0)
RT_AR(k31_roce_ar2_f32b, 0, 1, 1)

// ------------------------------------------------------------------------------------------------ all-gather
// local [rows][ru units] -> out[row][r][ru units]; unit = 16 or 4 bytes (U16 literal). rows = 1: ncclAllGather layout.
static __device__ __forceinline__ void allgather(const int U16, k31_roce_dev g, const uint8_t* local, uint8_t* out,
                                                 uint32_t rows, uint32_t ru) {
    pdl_wait();
    uint32_t pfc = threadIdx.x >= 32 ? threadIdx.x - 32 : 0u;   // this thread's next hint chunk
    const uint32_t me = (uint32_t)g.rank, unit = U16 ? 16u : 4u, n = rows * ru;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint4 pre = make_uint4(0u, 0u, 0u, 0u);
    if (idx < n) {
        if (U16) pre = ld_v4(local + (uint64_t)idx * 16);
        else pre.x = ((const uint32_t*)local)[idx];
    }
    const uint32_t seq = begin(&g);
    if (seq == 0) return;
    const uint32_t slot = seq & 1u;
    uint8_t* snd = g.send + (uint64_t)slot * g.slot_bytes;
    for (uint32_t i = idx; i < n; i += stride) {
        if (U16) st_v4(snd + (uint64_t)i * 16, i == idx ? pre : ld_v4(local + (uint64_t)i * 16));
        else ((uint32_t*)snd)[i] = i == idx ? pre.x : ((const uint32_t*)local)[i];
    }
    ring(&g, seq, K31_ROCE_DB_BCAST, n * unit, 0u, RT_CTR_STAGE1);
    if (g.pdl & 2) pdl_release();
    if (!wait_flags(&g, slot, seq, 0x31u, &pfc)) return;
    if (!(g.pdl & 2)) pdl_release();
    const uint32_t total = (uint32_t)g.world * n;
    for (uint32_t t0 = idx; t0 < total; t0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, r = t / n, k = t - r * n;
            if (t >= total) continue;
            if (U16) v[u] = r == me ? ld_v4(local + (uint64_t)k * 16) : ld_sys_v4(recv_slot(&g, (int)r, slot) + (uint64_t)k * 16);
            else v[u].x = r == me ? ((const uint32_t*)local)[k] : ld_sys((const uint32_t*)recv_slot(&g, (int)r, slot) + k);
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, r = t / n, k = t - r * n, row = k / ru, col = k - row * ru;
            if (t >= total) continue;
            const uint64_t dst = ((uint64_t)row * g.world + r) * ru + col;
            if (U16) st_v4(out + dst * 16, v[u]);
            else ((uint32_t*)out)[dst] = v[u].x;
        }
    }
    tail(&g, seq);
}

extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_ag16(k31_roce_dev g, const uint8_t* local, uint8_t* out, uint32_t rows, uint32_t ru) { allgather(1, g, local, out, rows, ru); }
extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_ag4(k31_roce_dev g, const uint8_t* local, uint8_t* out, uint32_t rows, uint32_t ru) { allgather(0, g, local, out, rows, ru); }

// ------------------------------------------------------------------------------------------------ all-to-all
// send_in [W][cp * 16] -> recv_out [W][cp * 16]: block p of send_in goes to rank p (via K31_ROCE_DB_SCATTER, including
// 2-hop split-opposite neighbor relays on ring4), block r of recv_out comes from rank r (r == rank reads send_in).
extern "C" __global__ void __launch_bounds__(RT_THREADS)
k31_roce_a2a16(k31_roce_dev g, const uint8_t* send_in, uint8_t* recv_out, uint32_t cp) {
    pdl_wait();
    uint32_t pfc = threadIdx.x >= 32 ? threadIdx.x - 32 : 0u;
    const uint32_t me = (uint32_t)g.rank, W = (uint32_t)g.world, P = W * cp;
    const uint32_t mine_lo = me * cp;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    const bool pre_ok = idx < P && (idx - mine_lo >= cp);
    uint4 pre = make_uint4(0u, 0u, 0u, 0u);
    if (pre_ok) pre = ld_v4(send_in + (uint64_t)idx * 16);
    const uint32_t seq = begin(&g);
    if (seq == 0) return;
    const uint32_t slot = seq & 1u;
    uint8_t* snd = g.send + (uint64_t)slot * g.slot_bytes;
    if (pre_ok) st_v4(snd + (uint64_t)idx * 16, pre);
    for (uint32_t i0 = idx + stride; i0 < P; i0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < P && (i - mine_lo >= cp)) v[u] = ld_v4(send_in + (uint64_t)i * 16);
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < P && (i - mine_lo >= cp)) st_v4(snd + (uint64_t)i * 16, v[u]);
        }
    }
    ring(&g, seq, K31_ROCE_DB_SCATTER, P * 16, cp * 16, RT_CTR_STAGE1);
    if (g.pdl & 2) pdl_release();
    if (!wait_flags(&g, slot, seq, 0x33u, &pfc)) return;
    if (!(g.pdl & 2)) pdl_release();
    for (uint32_t t0 = idx; t0 < P; t0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, r = t / cp, k = t - r * cp;
            if (t >= P) continue;
            v[u] = r == me ? ld_v4(send_in + (uint64_t)(mine_lo + k) * 16)
                           : ld_sys_v4(recv_slot(&g, (int)r, slot) + (uint64_t)k * 16);
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride;
            if (t >= P) continue;
            st_v4(recv_out + (uint64_t)t * 16, v[u]);
        }
    }
    tail(&g, seq);
}

// Two segments a row from every rank in one exchange (16-byte packs):
//   A: au packs a row and rank -> a_out[row][r][au]                       (column layout, e.g. the router logits)
//   B: rank r gives boff[r+1] - boff[r] packs a row -> b_out[row][boff[r] ..]   (rows of boff[W] packs, rank order)
// Payload of a rank = [A: rows x au][B: rows x its width]. Epilogue on B when `prefix` is set (bf16 values):
// prefix = bf16(prefix + bf16(b + sh)) element by element (the MoE residual: y = up + shared; prefix += y), b_out
// optional then.
static __device__ __forceinline__ uint4 bf16x8_res(uint4 pre, uint4 up, uint4 sh) {
    const uint2 y0 = bf16x4_add(make_uint2(up.x, up.y), make_uint2(sh.x, sh.y));
    const uint2 y1 = bf16x4_add(make_uint2(up.z, up.w), make_uint2(sh.z, sh.w));
    const uint2 o0 = bf16x4_add(make_uint2(pre.x, pre.y), y0), o1 = bf16x4_add(make_uint2(pre.z, pre.w), y1);
    return make_uint4(o0.x, o0.y, o1.x, o1.y);
}

extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_ag2_k(k31_roce_dev g, k31_roce_ag2 a) {
    pdl_wait();
    uint32_t pfc = threadIdx.x >= 32 ? threadIdx.x - 32 : 0u;   // this thread's next hint chunk
    const uint32_t me = (uint32_t)g.rank, W = (uint32_t)g.world, rows = a.rows, au = a.au;
    const uint32_t bme = a.boff[me + 1] - a.boff[me], btot = a.boff[W];
    const uint32_t na = rows * au, n = na + rows * bme;            // this rank's payload packs
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint4 pre = make_uint4(0u, 0u, 0u, 0u);
    if (idx < n) pre = ld_v4(idx < na ? a.a_local + (uint64_t)idx * 16 : a.b_local + (uint64_t)(idx - na) * 16);
    const uint32_t seq = begin(&g);
    if (seq == 0) return;
    const uint32_t slot = seq & 1u;
    uint8_t* snd = g.send + (uint64_t)slot * g.slot_bytes;
    for (uint32_t i = idx; i < n; i += stride)
        st_v4(snd + (uint64_t)i * 16, i == idx ? pre : ld_v4(i < na ? a.a_local + (uint64_t)i * 16 : a.b_local + (uint64_t)(i - na) * 16));
    ring(&g, seq, K31_ROCE_DB_BCAST, n * 16, 0u, RT_CTR_STAGE1);
    if (g.pdl & 2) pdl_release();
    if (!wait_flags(&g, slot, seq, 0x32u, &pfc)) return;
    if (!(g.pdl & 2)) pdl_release();
    const uint32_t ta = W * na, total = ta + rows * btot;
    for (uint32_t t0 = idx; t0 < total; t0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL], pv[RT_UNROLL], sv[RT_UNROLL];
        uint64_t dst[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride;
            if (t >= total) continue;
            if (t < ta) {
                const uint32_t r = t / na, k = t - r * na, row = k / au, col = k - row * au;
                v[u] = r == me ? ld_v4(a.a_local + (uint64_t)k * 16) : ld_sys_v4(recv_slot(&g, (int)r, slot) + (uint64_t)k * 16);
                dst[u] = (((uint64_t)row * W + r) * au + col) * 16;
            } else {
                const uint32_t x = t - ta, row = x / btot, c = x - row * btot;
                uint32_t r = 0;
#pragma unroll
                for (uint32_t q = 1; q < K31_ROCE_MAX_WORLD; q++) r += (q < W && c >= a.boff[q]) ? 1u : 0u;
                const uint32_t bw = a.boff[r + 1] - a.boff[r], k = row * bw + (c - a.boff[r]);
                v[u] = r == me ? ld_v4(a.b_local + (uint64_t)k * 16) : ld_sys_v4(recv_slot(&g, (int)r, slot) + (uint64_t)(na + k) * 16);
                dst[u] = (uint64_t)x * 16;
                if (a.prefix) { pv[u] = ld_v4(a.prefix + dst[u]); sv[u] = ld_v4(a.sh + dst[u]); }
            }
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride;
            if (t >= total) continue;
            if (t < ta) { st_v4(a.a_out + dst[u], v[u]); continue; }
            if (a.b_out) st_v4(a.b_out + dst[u], v[u]);
            if (a.prefix) st_v4(a.prefix + dst[u], bf16x8_res(pv[u], v[u], sv[u]));
        }
    }
    tail(&g, seq);
}

// ------------------------------------------------------------------------------------------------ trace calibration
// K31_ROCE_TRACE only: n GPU <-> CPU ping-pongs on pinned p: p[0] GPU seq, p[1] CPU ack; p[2 + 2i] GPU time of ping i,
// p[3 + 2i] GPU time it saw ack i. The host side (roce.cpp) records its times and derives the clock offset.
extern "C" __global__ void k31_roce_calib_k(uint64_t* p, int n) {
    for (int i = 1; i <= n; i++) {
        const uint64_t t = gtimer();
        st_release_sys_u64(p, (uint64_t)i);
        uint64_t a;
        do { asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(a) : "l"(p + 1) : "memory"); } while (a != (uint64_t)i);
        p[2 + 2 * i] = t;
        p[3 + 2 * i] = gtimer();
    }
}
extern "C" int k31_roce_dev_calib(uint64_t* p, int n, cudaStream_t s) {
    k31_roce_calib_k<<<1, 1, 0, s>>>(p, n);
    return cudaGetLastError() == cudaSuccess ? 0 : K31_ROCE_ERR_CUDA;
}

// ------------------------------------------------------------------------------------------------ asynchronous ops
// (host/roce.h) stage: copy into the slot's send area; post: ring the doorbell; take: wait for the slot's operation,
// then gather / reduce from the receive areas. All on one stream; between post and take the transfer needs no kernel.
// The slot's operation counter (device memory, a.aepoch) is the flag value; the proxy counts the same way.
// A slot has two receive halves and flag lines, used by the parity of the operation: a peer's operation k + 2 (which
// overwrites half k & 1) can only be posted after that peer took k + 1, i.e. after this rank posted k + 1, i.e. after
// this rank's take of k has finished reading (stream order). With one half a fast peer's next payload could land
// while a slow rank still reads the previous one (seen in the first test: wrong sums, then a deadlock on the flags).
#define RT_AGRID 48      // most blocks of a copy / reduce kernel: one an SM

// Wait until every peer's lane of the slot's flag line shows operation `op` (their data is here) and so does our own
// lane (the proxy sets it when the peers acknowledged our writes: the send area may be staged again). false on a
// timeout / abort (the communicator is poisoned).
static __device__ __forceinline__ bool await_slot(const k31_roce_dev* g, const uint32_t* line, uint32_t op, uint32_t tag) {
    __shared__ uint32_t sh_aok;
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const bool need = lane < g->world;
        const uint32_t* f = line + (need ? lane : 0);
        bool ok = !need;
        uint32_t it = 0, stop = 0;
        const uint64_t t0 = gtimer();
        for (;;) {
            if (!ok) ok = ld_sys(f) == op;
            if (__all_sync(0xffffffffu, ok)) break;
            if ((++it & 63u) == 0) {
                uint64_t waited = 0;
                if (lane == 0) {
                    waited = gtimer() - t0;
                    stop = ld_sys(g->abort_word) != 0 ? K31_ROCE_E_ABORT : waited > g->timeout_ns ? K31_ROCE_E_TIMEOUT : 0u;
                }
                stop = __shfl_sync(0xffffffffu, stop, 0);
                if (stop) {
                    const uint32_t missing = __ballot_sync(0xffffffffu, !ok);
                    if (lane == 0) fail(g, stop, op, missing, tag, waited);
                    break;
                }
            }
        }
        if (need && !stop) fence_sys();      // every polling lane: strong load of its flag, then its acquire fence
        if (lane == 0) sh_aok = stop == 0;
    }
    __syncthreads();
    return sh_aok != 0;
}
// the slot's current operation, 0 when the communicator is poisoned
static __device__ __forceinline__ uint32_t aop(const k31_roce_dev* g, const uint32_t* aepoch) {
    __shared__ uint32_t sh_op;
    if (threadIdx.x == 0) sh_op = ld_gpu(g->dstate + 1) != 0 ? 0u : ld_gpu(aepoch);
    __syncthreads();
    return sh_op;
}

// staging copy of 16-byte packs; every block ends with a system-scope fence, so a later post kernel's release store of
// the descriptor finds the bytes where the NIC reads them (the pattern of the one-kernel collectives' stage step)
extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_astage_k(const uint8_t* src, uint8_t* dst, uint32_t packs) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    for (uint32_t i0 = idx; i0 < packs; i0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < packs) v[u] = ld_v4(src + (uint64_t)i * 16);
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t i = i0 + u * stride;
            if (i < packs) st_v4(dst + (uint64_t)i * 16, v[u]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) fence_sys();
}

// one block: count the slot's operation, ring descriptor seq (kind = ABCAST / ASCATTER | slot), publish the epoch
extern "C" __global__ void k31_roce_apost_k(k31_roce_dev g, uint32_t* aepoch, uint32_t kind, uint32_t nbytes, uint32_t chunk) {
    const uint32_t seq = begin(&g);
    if (seq == 0) return;
    if (threadIdx.x == 0) {
        st_gpu(aepoch, ld_gpu(aepoch) + 1u);
        fence_sys();
    }
    ring(&g, seq, kind, nbytes, chunk, RT_CTR_STAGE1);
    tail(&g, seq + 1u);      // two sequence numbers a post: the parity seen by the one-kernel collectives is unchanged
}

// out[r - g0][k] (rank major, 16-byte packs; r = a.g0 .. a.g0 + a.gn - 1, the slot's group, default the world) = pack k
// (from byte src_off) of what rank r sent; r = this rank: mine (or untouched)
extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_atake_gather_k(k31_roce_dev g, k31_roce_aslot a, const uint8_t* mine,
                                                                                 uint8_t* out, uint32_t packs, uint64_t src_off) {
    const uint32_t op = aop(&g, a.aepoch);
    if (op == 0) return;
    if (!await_slot(&g, a.line + (op & 1u) * (K31_ROCE_FLAG_LINE / 4), op, 0x41u)) return;
    const uint8_t* rcv = a.recv + (uint64_t)(op & 1u) * (uint64_t)g.world * a.recv_bytes;
    const uint32_t me = (uint32_t)g.rank, total = a.gn * packs;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    for (uint32_t t0 = idx; t0 < total; t0 += RT_UNROLL * stride) {
        uint4 v[RT_UNROLL];
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, i = t / packs, r = a.g0 + i, k = t - i * packs;
            if (t >= total) continue;
            if (r == me) { if (mine) v[u] = ld_v4(mine + (uint64_t)k * 16); }
            else v[u] = ld_sys_v4(rcv + (uint64_t)r * a.recv_bytes + src_off + (uint64_t)k * 16);
        }
#pragma unroll
        for (int u = 0; u < RT_UNROLL; u++) {
            const uint32_t t = t0 + u * stride, i = t / packs, r = a.g0 + i, k = t - i * packs;
            if (t >= total || (r == me && !mine)) continue;
            st_v4(out + ((uint64_t)i * packs + k) * 16, v[u]);
        }
    }
}

// out pack i (8 bf16) = bf16 of the rank-order fp32 sum of the ranks' packs i (this rank: mine); mode ADD: + out
extern "C" __global__ void __launch_bounds__(RT_THREADS) k31_roce_atake_reduce_k(k31_roce_dev g, k31_roce_aslot a, const uint8_t* mine,
                                                                                 uint8_t* out, uint32_t packs, uint32_t mode) {
    const uint32_t op = aop(&g, a.aepoch);
    if (op == 0) return;
    if (!await_slot(&g, a.line + (op & 1u) * (K31_ROCE_FLAG_LINE / 4), op, 0x42u)) return;
    const uint8_t* rcv = a.recv + (uint64_t)(op & 1u) * (uint64_t)g.world * a.recv_bytes;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx; i < packs; i += stride) {
        uint4 w[K31_ROCE_MAX_WORLD];
#pragma unroll
        for (int s = 0; s < K31_ROCE_MAX_WORLD; s++)
            if (s < g.world) w[s] = s == g.rank ? ld_v4(mine + (uint64_t)i * 16) : ld_sys_v4(rcv + (uint64_t)s * a.recv_bytes + (uint64_t)i * 16);
        float acc[8];
#pragma unroll
        for (int s = 0; s < K31_ROCE_MAX_WORLD; s++) {
            if (s >= g.world) break;
            const uint32_t v[4] = {w[s].x, w[s].y, w[s].z, w[s].w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float lo = bf_lo(v[q]), hi = bf_hi(v[q]);
                if (s == 0) { acc[2 * q] = lo; acc[2 * q + 1] = hi; }
                else { acc[2 * q] = __fadd_rn(acc[2 * q], lo); acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], hi); }
            }
        }
        uint4 o;
        o.x = pack_bf16x2(acc[0], acc[1]); o.y = pack_bf16x2(acc[2], acc[3]);
        o.z = pack_bf16x2(acc[4], acc[5]); o.w = pack_bf16x2(acc[6], acc[7]);
        if (mode == K31_ROCE_ADD) {      // out = bf16(out + bf16(sum)): the residual add (= k31_add_bf16)
            const uint4 p = ld_v4(out + (uint64_t)i * 16);
            const uint2 lo2 = bf16x4_add(make_uint2(p.x, p.y), make_uint2(o.x, o.y));
            const uint2 hi2 = bf16x4_add(make_uint2(p.z, p.w), make_uint2(o.z, o.w));
            o = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        }
        st_v4(out + (uint64_t)i * 16, o);
    }
}

// ------------------------------------------------------------------------------------------------ launchers
// Blocks for `work` packs: one block (no inter-block counters / fences on the doorbell path) while a thread has at
// most 6 packs (the copy loops load RT_UNROLL packs at once), else about 1.5 packs a thread up to maxb (measured:
// kernels/roce/README.md, sweep).
static int nblocks(size_t work, int maxb) {
    if (work <= (size_t)6 * RT_THREADS) return 1;
    size_t b = (work + 767) / 768;
    if (b > (size_t)maxb) b = (size_t)maxb;
    return (int)b;
}

// plain launch, or with programmatic stream serialization (PDL) when g->pdl
static int launch(const k31_roce_dev* g, const void* fn, int blocks, void** args, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)blocks, 1, 1);
    cfg.blockDim = dim3(RT_THREADS, 1, 1);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    if (g->pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelExC(&cfg, fn, args) == cudaSuccess ? 0 : K31_ROCE_ERR_CUDA;
}

// one or two segments (seg[1].n = 0: one). mode 0: fp32 in place, 1: bf16 in place (one segment), 2: fp32 in, bf16 out
// with each segment's SET / ADD.
extern "C" int k31_roce_dev_allreduce(const k31_roce_dev* g, const k31_roce_seg* seg, int mode, int two_shot, int blocks,
                                      cudaStream_t s) {
    k31_roce_ar a;
    memset(&a, 0, sizeof a);
    size_t total = 0;
    for (int i = 0; i < 2; i++) {
        const size_t bytes = seg[i].n * (mode == 1 ? 2 : 4);
        if (!bytes) { if (i == 0) return K31_ROCE_ERR_ARG; continue; }
        if (bytes % 16 != 0 || ((uintptr_t)seg[i].in & 15) != 0) return K31_ROCE_ERR_ARG;
        if (mode == 2 && (!seg[i].out || ((uintptr_t)seg[i].out & 7) != 0 || seg[i].out == seg[i].in)) return K31_ROCE_ERR_ARG;
        if (mode != 2 && i == 1) return K31_ROCE_ERR_ARG;
        a.in[i] = (uint8_t*)seg[i].in;
        a.out[i] = (uint8_t*)seg[i].out;
        a.P[i] = (uint32_t)(bytes / 16);
        a.omode[i] = (uint32_t)seg[i].omode;
        total += bytes;
    }
    if (total > g->slot_bytes) return K31_ROCE_ERR_SIZE;
    const uint32_t P = a.P[0] + a.P[1];
    a.cp = two_shot ? (P + (uint32_t)g->world - 1) / (uint32_t)g->world : 0u;
    const int b = nblocks(two_shot ? P - (P < a.cp ? P : a.cp) : P, blocks);
    k31_roce_dev gg = *g;
    void* args[2] = {&gg, &a};
    const void* fn = mode == 0 ? (two_shot ? (const void*)k31_roce_ar2_f32 : (const void*)k31_roce_ar1_f32)
                   : mode == 1 ? (two_shot ? (const void*)k31_roce_ar2_bf16 : (const void*)k31_roce_ar1_bf16)
                               : (two_shot ? (const void*)k31_roce_ar2_f32b : (const void*)k31_roce_ar1_f32b);
    return launch(g, fn, b, args, s);
}

extern "C" int k31_roce_dev_allgather2(const k31_roce_dev* g, const k31_roce_ag2* a, int blocks, cudaStream_t s) {
    const uint32_t W = (uint32_t)g->world, me = (uint32_t)g->rank;
    const uint64_t mine = (uint64_t)a->rows * (a->au + a->boff[me + 1] - a->boff[me]) * 16;
    if (mine == 0 || a->rows == 0) return K31_ROCE_ERR_ARG;
    for (uint32_t r = 0; r < W; r++)                               // every rank's payload fits a slot
        if ((uint64_t)a->rows * (a->au + a->boff[r + 1] - a->boff[r]) * 16 > g->slot_bytes) return K31_ROCE_ERR_SIZE;
    const int b = nblocks(((size_t)W * a->rows * a->au + (size_t)a->rows * a->boff[W]) / 2, blocks);
    k31_roce_dev gg = *g;
    k31_roce_ag2 aa = *a;
    void* args[2] = {&gg, &aa};
    return launch(g, (const void*)k31_roce_ag2_k, b, args, s);
}

extern "C" int k31_roce_dev_allgather(const k31_roce_dev* g, const void* local, void* out, size_t rows, size_t row_bytes,
                                      int blocks, cudaStream_t s) {
    const size_t bytes = rows * row_bytes;
    if (bytes == 0 || row_bytes % 4 != 0 || bytes > g->slot_bytes || (((uintptr_t)local | (uintptr_t)out) & 3) != 0)
        return K31_ROCE_ERR_ARG;
    const int u16 = row_bytes % 16 == 0 && (((uintptr_t)local | (uintptr_t)out) & 15) == 0;
    uint32_t ru = (uint32_t)(row_bytes / (u16 ? 16 : 4)), r32 = (uint32_t)rows;
    const int b = nblocks((size_t)g->world * rows * ru / 2, blocks);
    k31_roce_dev gg = *g;
    const uint8_t* pl = (const uint8_t*)local;
    uint8_t* po = (uint8_t*)out;
    void* args[5] = {&gg, &pl, &po, &r32, &ru};
    return launch(g, u16 ? (const void*)k31_roce_ag16 : (const void*)k31_roce_ag4, b, args, s);
}

extern "C" int k31_roce_dev_alltoall(const k31_roce_dev* g, const void* send, void* out, size_t bytes_per_peer,
                                     int blocks, cudaStream_t s) {
    const size_t total = (size_t)g->world * bytes_per_peer;
    if (!send || !out || send == out || bytes_per_peer == 0 || bytes_per_peer % 16 != 0 ||
        bytes_per_peer >= ((size_t)1 << 28) || (((uintptr_t)send | (uintptr_t)out) & 15) != 0)
        return K31_ROCE_ERR_ARG;
    if (total > g->slot_bytes) return K31_ROCE_ERR_SIZE;
    uint32_t cp = (uint32_t)(bytes_per_peer / 16);
    const int b = nblocks(total / 16, blocks);
    k31_roce_dev gg = *g;
    const uint8_t* ps = (const uint8_t*)send;
    uint8_t* po = (uint8_t*)out;
    void* args[4] = {&gg, &ps, &po, &cp};
    return launch(g, (const void*)k31_roce_a2a16, b, args, s);
}

// ---- asynchronous operations: plain launches (no PDL attribute: they rely on stream order)
static int alaunch(const void* fn, int blocks, int threads, void** args, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)blocks, 1, 1);
    cfg.blockDim = dim3((unsigned)threads, 1, 1);
    cfg.stream = s;
    return cudaLaunchKernelExC(&cfg, fn, args) == cudaSuccess ? 0 : K31_ROCE_ERR_CUDA;
}
static int agrid(size_t packs) {      // about 4 packs a thread and pass, at most one block an SM
    size_t b = (packs + (size_t)4 * RT_THREADS - 1) / ((size_t)4 * RT_THREADS);
    return (int)(b < 1 ? 1 : b > RT_AGRID ? RT_AGRID : b);
}
extern "C" int k31_roce_dev_astage(const uint8_t* src, uint8_t* dst, size_t bytes, cudaStream_t s) {
    if (bytes == 0 || bytes % 16 != 0 || bytes > ((size_t)1 << 35) || (((uintptr_t)src | (uintptr_t)dst) & 15) != 0) return K31_ROCE_ERR_ARG;
    uint32_t packs = (uint32_t)(bytes / 16);
    void* args[3] = {&src, &dst, &packs};
    return alaunch((const void*)k31_roce_astage_k, agrid(packs), RT_THREADS, args, s);
}
extern "C" int k31_roce_dev_apost(const k31_roce_dev* g, const k31_roce_aslot* a, uint32_t kind, uint32_t nbytes, uint32_t chunk,
                                  cudaStream_t s) {
    k31_roce_dev gg = *g;
    gg.pf.count = 0;
    uint32_t* ep = a->aepoch;
    void* args[5] = {&gg, &ep, &kind, &nbytes, &chunk};
    return alaunch((const void*)k31_roce_apost_k, 1, 32, args, s);
}
extern "C" int k31_roce_dev_atake_gather(const k31_roce_dev* g, const k31_roce_aslot* a, size_t src_off, const void* mine, void* out,
                                         size_t bytes, cudaStream_t s) {
    if (bytes == 0 || bytes % 16 != 0 || src_off % 16 != 0 || src_off + bytes > a->recv_bytes ||
        (((uintptr_t)mine | (uintptr_t)out) & 15) != 0 || (uint64_t)g->world * (bytes / 16) > 0xffffffffull)
        return K31_ROCE_ERR_ARG;
    k31_roce_dev gg = *g;
    gg.pf.count = 0;
    k31_roce_aslot aa = *a;
    const uint8_t* pm = (const uint8_t*)mine;
    uint8_t* po = (uint8_t*)out;
    uint32_t packs = (uint32_t)(bytes / 16);
    uint64_t so = src_off;
    void* args[6] = {&gg, &aa, &pm, &po, &packs, &so};
    return alaunch((const void*)k31_roce_atake_gather_k, agrid((size_t)a->gn * packs), RT_THREADS, args, s);
}
extern "C" int k31_roce_dev_atake_reduce(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine, void* out, size_t n,
                                         int mode, cudaStream_t s) {
    const size_t bytes = n * 2;
    if (n == 0 || bytes % 16 != 0 || bytes > a->recv_bytes || !mine || (((uintptr_t)mine | (uintptr_t)out) & 15) != 0) return K31_ROCE_ERR_ARG;
    k31_roce_dev gg = *g;
    gg.pf.count = 0;
    k31_roce_aslot aa = *a;
    const uint8_t* pm = (const uint8_t*)mine;
    uint8_t* po = (uint8_t*)out;
    uint32_t packs = (uint32_t)(bytes / 16), m = (uint32_t)mode;
    void* args[6] = {&gg, &aa, &pm, &po, &packs, &m};
    return alaunch((const void*)k31_roce_atake_reduce_k, agrid((size_t)2 * packs), RT_THREADS, args, s);
}

// ------------------------------------------------------------------------------------------------ ROCE12 lossless 12-bit async ops
extern "C" __global__ void k31_roce_p12_init_k(uint8_t* send_base, uint32_t n_slices, uint32_t stride_bytes,
                                               uint32_t G, int skip_rank) {
    const int p = (int)threadIdx.x;
    if (p < (int)n_slices && p != skip_rank) {
        roce12_hdr* h = reinterpret_cast<roce12_hdr*>(send_base + (size_t)p * stride_bytes);
        h->wire_bytes = ROCE12_HDR_B + G * ROCE12_BLK_P12_B;
        h->spill_cnt = 0u;
        h->mode = 0u;
        h->magic = ROCE12_MAGIC;
    }
}

extern "C" __global__ void __launch_bounds__(256)
k31_roce_pack_p12_k(const void* src, __nv_bfloat16* own_bf16, uint8_t* send_base,
                    uint32_t n_slices, uint32_t G, uint32_t stride_bytes, uint32_t max_spills,
                    int me, int scatter, int from_f32) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t warp_stride = (gridDim.x * blockDim.x) >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    const uint32_t total_blks = n_slices * G;
    for (uint32_t idx = warp_id; idx < total_blks; idx += warp_stride) {
        const uint32_t p = scatter ? (idx / G) : 0u;
        const uint32_t b = scatter ? (idx - p * G) : idx;
        if (scatter && (int)p == me && !from_f32) continue;
        uint4 u;
        const size_t elem_off = ((size_t)p * G + b) * ROCE12_BLK_ELEMS + (size_t)lane * 8;
        if (from_f32) {
            const float* fp = reinterpret_cast<const float*>(src) + elem_off;
            const float4 f0 = *reinterpret_cast<const float4*>(fp);
            const float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
            u.x = pack_bf16x2(f0.x, f0.y);
            u.y = pack_bf16x2(f0.z, f0.w);
            u.z = pack_bf16x2(f1.x, f1.y);
            u.w = pack_bf16x2(f1.z, f1.w);
            if (scatter && (int)p == me) {
                st_v4(own_bf16 + elem_off, u);
                continue;
            }
        } else {
            u = ld_v4(reinterpret_cast<const uint8_t*>(src) + elem_off * 2);
        }
        roce12_pack_blk256(u, send_base + (size_t)p * stride_bytes, b, G, max_spills, lane);
    }
    __syncthreads();
    if (threadIdx.x == 0) fence_sys();
}

extern "C" __global__ void __launch_bounds__(256)
k31_roce_apost_p12_k(k31_roce_dev g, uint32_t* aepoch, uint8_t* send_base, const void* src,
                     int from_f32, uint32_t slot, int scatter, uint32_t n_slices,
                     uint32_t G, uint32_t stride_bytes) {
    const uint32_t raw_bytes = G * ROCE12_BLK_RAW_B;
    for (uint32_t p = 0; p < n_slices; p++) {
        if (scatter && (int)p == g.rank) continue;
        uint8_t* sl = send_base + (size_t)p * stride_bytes;
        roce12_hdr* h = reinterpret_cast<roce12_hdr*>(sl);
        if (h->mode == 1u) {
            const uint32_t packs = raw_bytes / 16u;
            uint8_t* dst = sl + ROCE12_HDR_B;
            for (uint32_t i = threadIdx.x; i < packs; i += blockDim.x) {
                uint4 u;
                const size_t eoff = (size_t)p * G * ROCE12_BLK_ELEMS + (size_t)i * 8;
                if (from_f32) {
                    const float* fp = reinterpret_cast<const float*>(src) + eoff;
                    const float4 f0 = *reinterpret_cast<const float4*>(fp);
                    const float4 f1 = *reinterpret_cast<const float4*>(fp + 4);
                    u.x = pack_bf16x2(f0.x, f0.y);
                    u.y = pack_bf16x2(f0.z, f0.w);
                    u.z = pack_bf16x2(f1.x, f1.y);
                    u.w = pack_bf16x2(f1.z, f1.w);
                } else {
                    u = ld_v4(reinterpret_cast<const uint8_t*>(src) + eoff * 2);
                }
                st_v4(dst + (size_t)i * 16, u);
            }
            __syncthreads();
            if (threadIdx.x == 0) h->wire_bytes = ROCE12_HDR_B + raw_bytes;
        }
    }
    __syncthreads();
    const uint32_t seq = begin(&g);
    if (seq == 0) return;
    uint32_t nbytes = 0u, chunk = 0u, kind = 0u;
    if (scatter) {
        kind = K31_ROCE_DB_ABCAST | K31_ROCE_DB_ASCATTER | slot;
        nbytes = n_slices * stride_bytes;
        chunk = stride_bytes;
    } else {
        kind = K31_ROCE_DB_ABCAST | slot;
        nbytes = reinterpret_cast<const roce12_hdr*>(send_base)->wire_bytes;
        chunk = 0u;
    }
    if (threadIdx.x == 0) {
        st_gpu(aepoch, ld_gpu(aepoch) + 1u);
        fence_sys();
    }
    ring(&g, seq, kind, nbytes, chunk, RT_CTR_STAGE1);
    tail(&g, seq + 1u);
}

static __device__ __forceinline__ uint4 roce12_load_peer8(const uint8_t* rslice, uint32_t b, uint32_t G, int lane) {
    const uint32_t mode = ld_sys(reinterpret_cast<const uint32_t*>(rslice + 8));
    if (mode == 1u) {
        return ld_sys_v4(rslice + ROCE12_HDR_B + (size_t)b * ROCE12_BLK_RAW_B + (size_t)lane * 16);
    }
    const uint8_t* blk = rslice + ROCE12_HDR_B + (size_t)b * ROCE12_BLK_P12_B;
    const uint4 tr0 = ld_sys_v4(blk + 384);
    const uint4 tr1 = ld_sys_v4(blk + 400);
    const uint32_t n_exc = tr0.z & 0xffu;
    if (n_exc == 0xffu) {
        const uint32_t sp = tr1.w >> 16;
        return ld_sys_v4(rslice + ROCE12_HDR_B + (size_t)G * ROCE12_BLK_P12_B + (size_t)sp * ROCE12_BLK_RAW_B + (size_t)lane * 16);
    }
    const uint2 lo = ld_sys_v2(blk + lane * 8);
    const uint32_t hi = ld_sys(reinterpret_cast<const uint32_t*>(blk + 256 + lane * 4));
    const uint32_t grp = (uint32_t)(lane >> 2);
    const uint32_t B = ((grp < 4u ? tr0.x : tr0.y) >> ((grp & 3u) * 8u)) & 0xffu;
    uint4 u = roce12_decode8(lo, hi, B);
    if (n_exc) u = roce12_patch8(u, lane, n_exc, tr0, tr1);
    return u;
}

extern "C" __global__ void __launch_bounds__(RT_THREADS)
k31_roce_atake_gather_p12_k(k31_roce_dev g, k31_roce_aslot a, const uint8_t* mine_bf16,
                            uint8_t* out_bf16, uint32_t G) {
    const uint32_t op = aop(&g, a.aepoch);
    if (op == 0) return;
    if (!await_slot(&g, a.line + (op & 1u) * (K31_ROCE_FLAG_LINE / 4), op, 0x45u)) return;
    const uint8_t* rcv = a.recv + (uint64_t)(op & 1u) * (uint64_t)g.world * a.recv_bytes;
    const uint32_t me = (uint32_t)g.rank, total_blks = a.gn * G;
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t warp_stride = (gridDim.x * blockDim.x) >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    for (uint32_t t = warp_id; t < total_blks; t += warp_stride) {
        const uint32_t i = t / G, r = a.g0 + i, b = t - i * G;
        if (r == me && !mine_bf16) continue;
        const uint4 u = (r == me)
            ? ld_v4(mine_bf16 + (size_t)b * ROCE12_BLK_RAW_B + (size_t)lane * 16)
            : roce12_load_peer8(rcv + (uint64_t)r * a.recv_bytes, b, G, lane);
        st_v4(out_bf16 + ((size_t)i * G + b) * ROCE12_BLK_RAW_B + (size_t)lane * 16, u);
    }
}

extern "C" __global__ void __launch_bounds__(RT_THREADS)
k31_roce_atake_reduce_p12_k(k31_roce_dev g, k31_roce_aslot a, const uint8_t* mine_bf16,
                            uint8_t* out_bf16, uint32_t G, uint32_t mode) {
    const uint32_t op = aop(&g, a.aepoch);
    if (op == 0) return;
    if (!await_slot(&g, a.line + (op & 1u) * (K31_ROCE_FLAG_LINE / 4), op, 0x46u)) return;
    const uint8_t* rcv = a.recv + (uint64_t)(op & 1u) * (uint64_t)g.world * a.recv_bytes;
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t warp_stride = (gridDim.x * blockDim.x) >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    for (uint32_t b = warp_id; b < G; b += warp_stride) {
        float acc[8];
#pragma unroll
        for (int s = 0; s < K31_ROCE_MAX_WORLD; s++) {
            if (s >= g.world) break;
            const uint4 w = (s == g.rank)
                ? ld_v4(mine_bf16 + (size_t)b * ROCE12_BLK_RAW_B + (size_t)lane * 16)
                : roce12_load_peer8(rcv + (uint64_t)s * a.recv_bytes, b, G, lane);
            const uint32_t v[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float lo = bf_lo(v[q]), hi = bf_hi(v[q]);
                if (s == 0) { acc[2 * q] = lo; acc[2 * q + 1] = hi; }
                else { acc[2 * q] = __fadd_rn(acc[2 * q], lo); acc[2 * q + 1] = __fadd_rn(acc[2 * q + 1], hi); }
            }
        }
        uint4 o;
        o.x = pack_bf16x2(acc[0], acc[1]); o.y = pack_bf16x2(acc[2], acc[3]);
        o.z = pack_bf16x2(acc[4], acc[5]); o.w = pack_bf16x2(acc[6], acc[7]);
        uint8_t* dst = out_bf16 + (size_t)b * ROCE12_BLK_RAW_B + (size_t)lane * 16;
        if (mode == K31_ROCE_ADD) {
            const uint4 p = ld_v4(dst);
            const uint2 lo2 = bf16x4_add(make_uint2(p.x, p.y), make_uint2(o.x, o.y));
            const uint2 hi2 = bf16x4_add(make_uint2(p.z, p.w), make_uint2(o.z, o.w));
            o = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
        }
        st_v4(dst, o);
    }
}

extern "C" int k31_roce_dev_post_p12(const k31_roce_dev* g, const k31_roce_aslot* a, int slot, int scatter,
                                     const void* src, __nv_bfloat16* own_bf16, int from_f32,
                                     size_t raw_chunk, cudaStream_t s) {
    if (!src || raw_chunk == 0 || (raw_chunk % ROCE12_BLK_RAW_B) != 0 || (((uintptr_t)src | (uintptr_t)a->send) & 15) != 0)
        return K31_ROCE_ERR_ARG;
    if (from_f32 && (!own_bf16 || ((uintptr_t)own_bf16 & 15) != 0)) return K31_ROCE_ERR_ARG;
    const uint32_t G = (uint32_t)(raw_chunk / ROCE12_BLK_RAW_B);
    const uint32_t stride_bytes = (uint32_t)(raw_chunk + ROCE12_SLICE_PAD);
    if ((size_t)stride_bytes > a->recv_bytes) return K31_ROCE_ERR_SIZE;
    const uint32_t n_slices = scatter ? (uint32_t)g->world : 1u;
    const uint32_t base_wb = ROCE12_HDR_B + G * ROCE12_BLK_P12_B;
    const uint32_t max_spills = stride_bytes > base_wb ? (stride_bytes - base_wb) / ROCE12_BLK_RAW_B : 0u;
    uint8_t* snd = a->send;
    int skip_r = scatter ? g->rank : -1;
    {
        void* args[5] = {&snd, (void*)&n_slices, (void*)&stride_bytes, (void*)&G, &skip_r};
        if (alaunch((const void*)k31_roce_p12_init_k, 1, 32, args, s)) return K31_ROCE_ERR_CUDA;
    }
    {
        int me = g->rank, sc = scatter, ff = from_f32;
        int blks = (int)((n_slices * G + 31u) / 32u);
        if (blks < 1) blks = 1;
        if (blks > RT_AGRID) blks = RT_AGRID;
        void* args[10] = {(void*)&src, &own_bf16, &snd, (void*)&n_slices, (void*)&G,
                          (void*)&stride_bytes, (void*)&max_spills, &me, &sc, &ff};
        if (alaunch((const void*)k31_roce_pack_p12_k, blks, 256, args, s)) return K31_ROCE_ERR_CUDA;
    }
    {
        k31_roce_dev gg = *g;
        gg.pf.count = 0;
        uint32_t* ep = a->aepoch;
        uint32_t sl = (uint32_t)slot;
        int sc = scatter, ff = from_f32;
        void* args[10] = {&gg, &ep, &snd, (void*)&src, &ff, &sl, &sc, (void*)&n_slices, (void*)&G, (void*)&stride_bytes};
        return alaunch((const void*)k31_roce_apost_p12_k, 1, 256, args, s);
    }
}

extern "C" int k31_roce_dev_take_gather_p12(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine_bf16,
                                            void* out_bf16, size_t raw_chunk, cudaStream_t s) {
    if (raw_chunk == 0 || (raw_chunk % ROCE12_BLK_RAW_B) != 0 || raw_chunk + ROCE12_HDR_B > a->recv_bytes ||
        (((uintptr_t)mine_bf16 | (uintptr_t)out_bf16) & 15) != 0)
        return K31_ROCE_ERR_ARG;
    k31_roce_dev gg = *g;
    gg.pf.count = 0;
    k31_roce_aslot aa = *a;
    const uint8_t* pm = (const uint8_t*)mine_bf16;
    uint8_t* po = (uint8_t*)out_bf16;
    uint32_t G = (uint32_t)(raw_chunk / ROCE12_BLK_RAW_B);
    void* args[5] = {&gg, &aa, &pm, &po, &G};
    return alaunch((const void*)k31_roce_atake_gather_p12_k, agrid((size_t)a->gn * G * 32), RT_THREADS, args, s);
}

extern "C" int k31_roce_dev_take_reduce_p12(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine_bf16,
                                            void* out_bf16, size_t chunk_elems, int mode, cudaStream_t s) {
    const size_t raw_chunk = chunk_elems * 2;
    if (chunk_elems == 0 || (raw_chunk % ROCE12_BLK_RAW_B) != 0 || raw_chunk + ROCE12_HDR_B > a->recv_bytes ||
        !mine_bf16 || (((uintptr_t)mine_bf16 | (uintptr_t)out_bf16) & 15) != 0)
        return K31_ROCE_ERR_ARG;
    k31_roce_dev gg = *g;
    gg.pf.count = 0;
    k31_roce_aslot aa = *a;
    const uint8_t* pm = (const uint8_t*)mine_bf16;
    uint8_t* po = (uint8_t*)out_bf16;
    uint32_t G = (uint32_t)(raw_chunk / ROCE12_BLK_RAW_B), m = (uint32_t)mode;
    void* args[6] = {&gg, &aa, &pm, &po, &G, &m};
    return alaunch((const void*)k31_roce_atake_reduce_p12_k, agrid((size_t)2 * G * 32), RT_THREADS, args, s);
}

__global__ void k_roce12_selftest(const uint16_t* src, uint8_t* sl, uint16_t* dst, uint32_t G, uint32_t max_spills) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 0 && lane == 0) {
        roce12_hdr* h = reinterpret_cast<roce12_hdr*>(sl);
        h->wire_bytes = ROCE12_HDR_B + G * ROCE12_BLK_P12_B;
        h->spill_cnt = 0u;
        h->mode = 0u;
        h->magic = ROCE12_MAGIC;
    }
    __syncthreads();
    for (uint32_t b = 0; b < G; b++) {
        const uint4 u = ld_v4(src + (size_t)b * 256 + lane * 8);
        roce12_pack_blk256(u, sl, b, G, max_spills, lane);
        __syncwarp();
    }
    fence_sys();
    __syncthreads();
    for (uint32_t b = 0; b < G; b++) {
        const uint4 out_u = roce12_load_peer8(sl, b, G, lane);
        st_v4(dst + (size_t)b * 256 + lane * 8, out_u);
    }
}

extern "C" int k31_roce_p12_selftest(cudaStream_t s) {
    const uint32_t G = 16;   // 16 x 256 BF16 = 8192 B raw, max_spills = (16 * 96 + 48) / 512 = 3 spill blocks
    const size_t n_el = (size_t)G * 256, b_raw = n_el * 2, b_sl = b_raw + ROCE12_SLICE_PAD;
    uint16_t* h_in = (uint16_t*)calloc(2 * n_el, sizeof(uint16_t));
    if (!h_in) return -1;
    uint16_t* h_out = h_in + n_el;
    uint32_t rng = 0x87654321u;
    for (size_t i = 256; i < n_el; i++) {
        rng = rng * 1664525u + 1013904223u;
        h_in[i] = (uint16_t)(((rng >> 31) << 15) | ((121u + ((rng >> 16) % 9u)) << 7) | ((rng >> 8) & 0x7fu));
    }
    // Block 2: 7 inline exceptions (-0.0, subnormals, tiny values)
    for (int k = 0; k < 7; k++) h_in[2 * 256 + k * 31] = (uint16_t)(k == 0 ? 0x8000u : (0x0010u + k));
    // Block 5: 24 exceptions (> 7 -> triggers spill block!)
    for (int k = 0; k < 24; k++) h_in[5 * 256 + k * 10] = (uint16_t)(k == 0 ? 0x7f80u : (0x0001u + k));
    void* d = 0;
    if (cudaMalloc(&d, 2 * b_raw + b_sl) != cudaSuccess) { free(h_in); return -1; }
    cudaMemsetAsync(d, 0, 2 * b_raw + b_sl, s);
    uint16_t* d_in = (uint16_t*)d;
    uint16_t* d_out = (uint16_t*)((char*)d + b_raw);
    uint8_t* d_sl = (uint8_t*)((char*)d + 2 * b_raw);
    const uint32_t max_spills = (uint32_t)((b_sl - (ROCE12_HDR_B + G * ROCE12_BLK_P12_B)) / ROCE12_BLK_RAW_B);
    int rc = -1;
    if (cudaMemcpyAsync(d_in, h_in, b_raw, cudaMemcpyHostToDevice, s) == cudaSuccess) {
        k_roce12_selftest<<<1, 32, 0, s>>>(d_in, d_sl, d_out, G, max_spills);
        if (cudaMemcpyAsync(h_out, d_out, b_raw, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
            cudaStreamSynchronize(s) == cudaSuccess) {
            if (memcmp(h_in, h_out, b_raw) == 0) rc = 0;
        }
    }
    cudaFree(d);
    free(h_in);
    return rc;
}
