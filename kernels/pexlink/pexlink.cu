// pexlink.cu: device side of the PEX link (host/pexlink.h; protocol in kernels/pexlink/README.md). sm_121a only.
// Three kernels:
//   send (client request / server response): read the link state (sequence, poison, call order), copy the payload
//     into the pinned send area unless the producer wrote it there, the last block rings the doorbell (one u64
//     {seq | bytes << 32} with a system-scope release store) and publishes the new sequence in device memory;
//   recv_add (client): one lane a block polls the response flag line (rail 0 flag, header, rail 1 flag when the
//     response was split), then y += response in fp32, the last block marks the response consumed and clears the
//     header / progress words; large responses are streamed: each block takes chunks (in arrival order over the
//     rails) and adds a chunk as soon as its rail's progress word (or flag) covers it;
//   wait_req (server, optional): one lane polls the request flag, then counts the request as taken (pinned word, the
//     same counter the host wait_req uses) and copies its size next to it.
// Every wait checks %globaltimer against the timeout, the proxy's abort word and the poison word every 64 polls; a
// failure records itself once (error record in pinned memory, poison in device memory) and every later kernel of the
// link returns at once. Better C: POD structs, static free functions, no templates.
#include "pexlink.h"
#include <string.h>

#define PX_THREADS 512
#define PX_UNROLL  4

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
// data written by the NIC: strong system-scope loads (never a stale cached line)
static __device__ __forceinline__ uint4 ld_sys_v4(const void* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void st_v4(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void pdl_release() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// the sequence after s (0 is never used: it means "nothing yet" / "poisoned")
static __device__ __forceinline__ uint32_t nxt(uint32_t s) { return s + 1u == 0u ? 1u : s + 1u; }

// the first failure of the link records itself (the host API reports it, the proxy prints it)
static __device__ void fail(const k31_pex_dev* g, uint32_t code, uint32_t seq, uint32_t tag, uint64_t waited, uint32_t detail) {
    if (atomicCAS(g->dstate + 1, 0u, code) == 0u) {
        st_sys(g->err + 1, seq);
        st_sys(g->err + 2, tag);
        st_sys(g->err + 3, (uint32_t)(waited / 1000000ull));
        st_sys(g->err + 4, detail);
        fence_sys();
        st_sys(g->err, code);
    }
}

// Wait (one thread) until message `seq` has fully arrived in the incoming flag line: rail-0 flag == seq, then the
// header's rail count, then (two rails) rail-1 flag == seq. Ends with an acquire fence. 0 = ok, else the stop code
// (the failure is recorded). timeout_ns == 0: no timeout (abort / poison only).
static __device__ uint32_t wait_msg(const k31_pex_dev* g, uint32_t seq, uint64_t timeout_ns, uint32_t tag) {
    const uint32_t* f = g->flag;
    bool ok0 = false;
    uint32_t rails = 1, it = 0;
    const uint64_t t0 = gtimer();
    for (;;) {
        if (!ok0 && ld_sys(f + K31_PEX_FL_FLAG0) == seq) {
            fence_sys();
            rails = (ld_sys(f + K31_PEX_FL_HDR) >> 22) & 3u;
            ok0 = true;
        }
        if (ok0 && (rails < 2 || ld_sys(f + K31_PEX_FL_FLAG1) == seq)) break;
        if ((++it & 63u) == 0) {
            const uint64_t waited = gtimer() - t0;
            const uint32_t stop = ld_sys(g->abort_word) != 0 ? K31_PEX_E_ABORT
                                : (timeout_ns && waited > timeout_ns) ? K31_PEX_E_TIMEOUT
                                : ld_gpu(g->dstate + 1) != 0 ? 0xffffffffu : 0u;
            if (stop) {
                if (stop != 0xffffffffu) fail(g, stop, seq, tag, waited, ok0 ? 1u : 0u);
                return stop;
            }
        }
    }
    fence_sys();
    return 0;
}

// ------------------------------------------------------------------------------------------------ send
// Payload copy src -> dst (16-byte packs, PX_UNROLL loads before the stores; then the tail bytes).
static __device__ __forceinline__ void copy_payload(const uint8_t* src, uint8_t* dst, uint64_t bytes) {
    const uint64_t packs = bytes / 16, idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i0 = idx; i0 < packs; i0 += PX_UNROLL * stride) {
        uint4 v[PX_UNROLL];
#pragma unroll
        for (int u = 0; u < PX_UNROLL; u++) {
            const uint64_t i = i0 + u * stride;
            if (i < packs) v[u] = ld_v4(src + i * 16);
        }
#pragma unroll
        for (int u = 0; u < PX_UNROLL; u++) {
            const uint64_t i = i0 + u * stride;
            if (i < packs) st_v4(dst + i * 16, v[u]);
        }
    }
    const uint64_t tail = bytes - packs * 16;
    if (idx < tail) dst[packs * 16 + idx] = src[packs * 16 + idx];
}

// server = 0 (client): seq = last + 1, only when the previous response was consumed. server = 1: seq = the request
// taken last (consumed counter, pinned), only when it has not been answered yet.
// cond: device word; 0 = this message is not sent (no sequence step, no doorbell), the matching
// recv_add with the same word does not wait either. cond == 0 pointer: always sent.
extern "C" __global__ void __launch_bounds__(PX_THREADS) k31_pex_send_k(k31_pex_dev g, const uint8_t* src, uint64_t bytes, uint32_t server,
                                                                       const uint32_t* cond) {
    pdl_wait();
    __shared__ uint32_t sh_seq;
    if (threadIdx.x == 0) {
        uint32_t seq = 0;
        if (!(cond && ld_gpu(cond) == 0u) && ld_gpu(g.dstate + 1) == 0 && ld_sys(g.abort_word) == 0) {
            const uint32_t last = ld_gpu(g.dstate);
            if (server) {
                const uint32_t c = ld_sys(g.consumed);
                if (c != 0 && c == nxt(last)) seq = c;
                else if (blockIdx.x == 0) fail(&g, K31_PEX_E_PROTO, c, 0x51u, 0, last);
            } else {
                const uint32_t got = ld_gpu(g.dstate + 4);
                if (got == last) seq = nxt(last);
                else if (blockIdx.x == 0) fail(&g, K31_PEX_E_PROTO, nxt(last), 0x52u, 0, got);
            }
        }
        sh_seq = seq;
        if (seq && g.trace && blockIdx.x == 0) g.trace[(seq % K31_PEX_TRACE_N) * 4] = gtimer();
    }
    __syncthreads();
    const uint32_t seq = sh_seq;
    if (seq == 0) return;
    if (src != g.send) copy_payload(src, g.send, bytes);
    // the last block to arrive rings: its release store orders every block's staged bytes before the descriptor
    __syncthreads();
    if (threadIdx.x == 0) {
        bool last = true;
        if (gridDim.x > 1) {
            fence_sys();
            last = atomicAdd(g.dstate + 2, 1u) == gridDim.x - 1;
            if (last) { atomicExch(g.dstate + 2, 0u); fence_sys(); }
        }
        if (last) {
            st_release_sys_u64(g.ring + (seq % K31_PEX_RING), ((uint64_t)bytes << 32) | seq);
            st_gpu(g.dstate, seq);
            if (g.trace) g.trace[(seq % K31_PEX_TRACE_N) * 4 + 1] = gtimer();
        }
    }
    pdl_release();
}

// ------------------------------------------------------------------------------------------------ recv_add
// periodic stop check of a wait: abort word, timeout (0 = none), poison (another block failed: 0xffffffff, unrecorded)
static __device__ uint32_t stop_of(const k31_pex_dev* g, uint64_t t0, uint32_t seq, uint32_t tag, uint32_t detail) {
    const uint64_t waited = gtimer() - t0;
    const uint32_t stop = ld_sys(g->abort_word) != 0 ? K31_PEX_E_ABORT
                        : (g->timeout_ns && waited > g->timeout_ns) ? K31_PEX_E_TIMEOUT
                        : ld_gpu(g->dstate + 1) != 0 ? 0xffffffffu : 0u;
    if (stop && stop != 0xffffffffu) fail(g, stop, seq, tag, waited, detail);
    return stop;
}

// y[e] += res[e] for the elements e in [e0, e1) (16-byte packs, then a scalar tail)
static __device__ __forceinline__ void add_range(float* y, const uint8_t* res, uint64_t e0, uint64_t e1, uint64_t idx, uint64_t stride) {
    const uint64_t p0 = (e0 + 3) / 4, p1 = e1 / 4;
    for (uint64_t i0 = p0 + idx; i0 < p1; i0 += PX_UNROLL * stride) {
        uint4 r[PX_UNROLL], v[PX_UNROLL];
#pragma unroll
        for (int u = 0; u < PX_UNROLL; u++) {
            const uint64_t i = i0 + u * stride;
            if (i < p1) { r[u] = ld_sys_v4(res + i * 16); v[u] = ld_v4(y + i * 4); }
        }
#pragma unroll
        for (int u = 0; u < PX_UNROLL; u++) {
            const uint64_t i = i0 + u * stride;
            if (i >= p1) continue;
            uint4 o;
            o.x = __float_as_uint(__fadd_rn(__uint_as_float(v[u].x), __uint_as_float(r[u].x)));
            o.y = __float_as_uint(__fadd_rn(__uint_as_float(v[u].y), __uint_as_float(r[u].y)));
            o.z = __float_as_uint(__fadd_rn(__uint_as_float(v[u].z), __uint_as_float(r[u].z)));
            o.w = __float_as_uint(__fadd_rn(__uint_as_float(v[u].w), __uint_as_float(r[u].w)));
            st_v4(y + i * 4, o);
        }
    }
    // elements outside whole packs: [e0, 4 * p0) and [4 * p1, e1)
    const uint64_t h0 = 4 * p0 < e1 ? 4 * p0 : e1;
    for (uint64_t e = e0 + idx; e < h0; e += stride) y[e] = __fadd_rn(y[e], __uint_as_float(ld_sys((const uint32_t*)res + e)));
    for (uint64_t e = (4 * p1 > h0 ? 4 * p1 : h0) + idx; e < e1; e += stride) y[e] = __fadd_rn(y[e], __uint_as_float(ld_sys((const uint32_t*)res + e)));
}

// y[e] += float(res bf16 [e]) for the elements e in [e0, e1) (16-byte packs of 8, then scalar ends)
static __device__ __forceinline__ uint32_t ld_sys_u16(const void* p) {
    unsigned short v;
    asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
static __device__ __forceinline__ void add_range_bf16(float* y, const uint8_t* res, uint64_t e0, uint64_t e1, uint64_t idx, uint64_t stride) {
    const uint64_t p0 = (e0 + 7) / 8, p1 = e1 / 8;
    for (uint64_t i = p0 + idx; i < p1; i += stride) {
        const uint4 r = ld_sys_v4(res + i * 16);
        uint4 a = ld_v4(y + i * 8), c = ld_v4(y + i * 8 + 4);
        a.x = __float_as_uint(__fadd_rn(__uint_as_float(a.x), bf_lo(r.x)));
        a.y = __float_as_uint(__fadd_rn(__uint_as_float(a.y), bf_hi(r.x)));
        a.z = __float_as_uint(__fadd_rn(__uint_as_float(a.z), bf_lo(r.y)));
        a.w = __float_as_uint(__fadd_rn(__uint_as_float(a.w), bf_hi(r.y)));
        c.x = __float_as_uint(__fadd_rn(__uint_as_float(c.x), bf_lo(r.z)));
        c.y = __float_as_uint(__fadd_rn(__uint_as_float(c.y), bf_hi(r.z)));
        c.z = __float_as_uint(__fadd_rn(__uint_as_float(c.z), bf_lo(r.w)));
        c.w = __float_as_uint(__fadd_rn(__uint_as_float(c.w), bf_hi(r.w)));
        st_v4(y + i * 8, a); st_v4(y + i * 8 + 4, c);
    }
    const uint64_t h0 = 8 * p0 < e1 ? 8 * p0 : e1;
    for (uint64_t e = e0 + idx; e < h0; e += stride) y[e] = __fadd_rn(y[e], bf_lo(ld_sys_u16(res + 2 * e)));
    for (uint64_t e = (8 * p1 > h0 ? 8 * p1 : h0) + idx; e < e1; e += stride) y[e] = __fadd_rn(y[e], bf_lo(ld_sys_u16(res + 2 * e)));
}

// the same with a row map: response element e (rows of D) adds into
// y[rmap[e / D] * D + e % D] (the compact PEX rows straight into their rows of the wave: no zeroed fp32 copy, no second
// scatter pass). A pack of 8 never crosses a row (D % 8 == 0). Each response row goes to a different row of y.
static __device__ __forceinline__ float* map_row(float* y, const int32_t* rmap, uint64_t e, uint32_t D) {
    const uint64_t r = e / D;
    return y + (uint64_t)rmap[r] * D + (e - r * D);
}
static __device__ __forceinline__ void add_range_bf16_map(float* y, const int32_t* rmap, uint32_t D, const uint8_t* res, uint64_t e0, uint64_t e1,
                                                          uint64_t idx, uint64_t stride) {
    const uint64_t p0 = (e0 + 7) / 8, p1 = e1 / 8;
    for (uint64_t i = p0 + idx; i < p1; i += stride) {
        const uint4 r = ld_sys_v4(res + i * 16);
        float* yy = map_row(y, rmap, i * 8, D);
        uint4 a = ld_v4(yy), c = ld_v4(yy + 4);
        a.x = __float_as_uint(__fadd_rn(__uint_as_float(a.x), bf_lo(r.x)));
        a.y = __float_as_uint(__fadd_rn(__uint_as_float(a.y), bf_hi(r.x)));
        a.z = __float_as_uint(__fadd_rn(__uint_as_float(a.z), bf_lo(r.y)));
        a.w = __float_as_uint(__fadd_rn(__uint_as_float(a.w), bf_hi(r.y)));
        c.x = __float_as_uint(__fadd_rn(__uint_as_float(c.x), bf_lo(r.z)));
        c.y = __float_as_uint(__fadd_rn(__uint_as_float(c.y), bf_hi(r.z)));
        c.z = __float_as_uint(__fadd_rn(__uint_as_float(c.z), bf_lo(r.w)));
        c.w = __float_as_uint(__fadd_rn(__uint_as_float(c.w), bf_hi(r.w)));
        st_v4(yy, a); st_v4(yy + 4, c);
    }
    const uint64_t h0 = 8 * p0 < e1 ? 8 * p0 : e1;
    for (uint64_t e = e0 + idx; e < h0; e += stride) { float* yy = map_row(y, rmap, e, D); *yy = __fadd_rn(*yy, bf_lo(ld_sys_u16(res + 2 * e))); }
    for (uint64_t e = (8 * p1 > h0 ? 8 * p1 : h0) + idx; e < e1; e += stride) { float* yy = map_row(y, rmap, e, D); *yy = __fadd_rn(*yy, bf_lo(ld_sys_u16(res + 2 * e))); }
}

// Streaming recv_add: chunk j (in arrival order: rail 0, rail 1, rail 0, ...) -> byte range [*lo, *hi), rail *r
static __device__ __forceinline__ void chunk_of(uint64_t j, uint64_t bytes, uint64_t half, uint64_t C, int* r, uint64_t* lo, uint64_t* hi) {
    const uint64_t len1 = bytes - half, nc0 = (half + C - 1) / C, nc1 = (len1 + C - 1) / C, m = nc0 < nc1 ? nc0 : nc1;
    uint64_t k;
    if (j < 2 * m) { *r = (int)(j & 1); k = j >> 1; }
    else { *r = nc0 > nc1 ? 0 : 1; k = m + (j - 2 * m); }
    const uint64_t base = *r ? half : 0, end = *r ? bytes : half;
    *lo = base + k * C;
    *hi = *lo + C < end ? *lo + C : end;
}

extern "C" __global__ void __launch_bounds__(PX_THREADS) k31_pex_recv_add_k(k31_pex_dev g, float* y, uint64_t n, uint32_t stream,
                                                                           const uint32_t* cond, uint32_t esz, const int32_t* rmap, uint32_t D) {
    pdl_wait();
    __shared__ uint32_t sh_seq, sh_rails;
    __shared__ uint64_t sh_half;
    if (threadIdx.x == 0) {
        uint32_t seq = 0, rails = 1;
        uint64_t half = n * esz;
        if (!(cond && ld_gpu(cond) == 0u) && ld_gpu(g.dstate + 1) == 0) {
            const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
            if (last != 0 && got != last) seq = last;
            else if (blockIdx.x == 0) fail(&g, K31_PEX_E_PROTO, last, 0x63u, 0, got);
        }
        if (seq && !stream && wait_msg(&g, seq, g.timeout_ns, 0x61u) != 0) seq = 0;
        if (seq && stream) {         // the header (written first on rail 0) of this response: its 8-bit tag
            const uint64_t t0 = gtimer();
            uint32_t h = 0, it = 0;
            while (((h = ld_sys(g.flag + K31_PEX_FL_HDR)) >> 24) != (seq & 0xffu))
                if ((++it & 63u) == 0 && stop_of(&g, t0, seq, 0x61u, 0)) { seq = 0; break; }
            if (seq) {
                fence_sys();
                rails = (h >> 22) & 3u;
                if (rails == 2) half = (uint64_t)(h & 0x3fffffu) << 12;
            }
        }
        if (seq) {
            const uint32_t b = ld_sys(g.flag + K31_PEX_FL_BYTES);
            if ((uint64_t)b != n * esz || half > n * esz) {
                if (blockIdx.x == 0) fail(&g, K31_PEX_E_SIZE, seq, 0x62u, 0, b);
                seq = 0;
            }
        }
        if (seq && !stream && g.trace && blockIdx.x == 0) g.trace[(seq % K31_PEX_TRACE_N) * 4 + 2] = gtimer();
        sh_seq = seq; sh_rails = rails; sh_half = half;
    }
    __syncthreads();
    const uint32_t seq = sh_seq;
    if (seq == 0) return;
    const uint8_t* res = g.recv;
    if (!stream) {
        pdl_release();
        if (esz == 2 && rmap) add_range_bf16_map(y, rmap, D, res, 0, n, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
        else if (esz == 2) add_range_bf16(y, res, 0, n, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
        else add_range(y, res, 0, n, (uint64_t)blockIdx.x * blockDim.x + threadIdx.x, (uint64_t)gridDim.x * blockDim.x);
    } else {
        // chunks in arrival order; a chunk is ready when its rail's progress covers it or the rail's flag is in
        const uint64_t bytes = n * esz, half = sh_half, C = g.chunk;
        const uint64_t nch = (half + C - 1) / C + (bytes - half + C - 1) / C;
        __shared__ uint32_t sh_ok;
        for (uint64_t j = blockIdx.x; j < nch; j += gridDim.x) {
            int r; uint64_t lo, hi;
            chunk_of(j, bytes, half, C, &r, &lo, &hi);
            if (threadIdx.x == 0) {
                const uint32_t* prog = g.flag + (r ? K31_PEX_FL_PROG1 : K31_PEX_FL_PROG0);
                const uint32_t* fl = g.flag + (r ? K31_PEX_FL_FLAG1 : K31_PEX_FL_FLAG0);
                const uint64_t need = hi - (r ? half : 0);
                const uint64_t t0 = gtimer();
                uint32_t ok = 1, it = 0;
                while ((uint64_t)ld_sys(prog) < need && ld_sys(fl) != seq)
                    if ((++it & 63u) == 0 && stop_of(&g, t0, seq, 0x61u, (uint32_t)j)) { ok = 0; break; }
                if (ok) fence_sys();
                if (ok && j == nch - 1 && g.trace) g.trace[(seq % K31_PEX_TRACE_N) * 4 + 2] = gtimer();
                sh_ok = ok;
            }
            __syncthreads();
            if (!sh_ok) return;
            if (esz == 2 && rmap) add_range_bf16_map(y, rmap, D, res, lo / 2, hi / 2, threadIdx.x, blockDim.x);
            else if (esz == 2) add_range_bf16(y, res, lo / 2, hi / 2, threadIdx.x, blockDim.x);
            else add_range(y, res, lo / 4, hi / 4, threadIdx.x, blockDim.x);
            __syncthreads();
        }
        pdl_release();
    }
    // the last block to finish marks the response consumed (every block has read the state by then) and, after a
    // response with progress words, clears them for the next one (every write of this response has landed)
    __syncthreads();
    if (threadIdx.x == 0) {
        bool last = true;
        if (gridDim.x > 1) {
            __threadfence();
            last = atomicAdd(g.dstate + 3, 1u) == gridDim.x - 1;
            if (last) atomicExch(g.dstate + 3, 0u);
        }
        if (last) {
            if (n * esz >= K31_PEX_PROGRESS_MIN) {
                if (stream) {                   // both rails' flags (a chunk of each rail has waited for its own already)
                    const uint64_t t0 = gtimer();
                    uint32_t it = 0;
                    while (ld_sys(g.flag + K31_PEX_FL_FLAG0) != seq || (sh_rails == 2 && ld_sys(g.flag + K31_PEX_FL_FLAG1) != seq))
                        if ((++it & 63u) == 0 && stop_of(&g, t0, seq, 0x61u, 0xffffu)) return;
                }
                st_sys(g.flag + K31_PEX_FL_PROG0, 0u);
                st_sys(g.flag + K31_PEX_FL_PROG1, 0u);
                fence_sys();
            }
            st_gpu(g.dstate + 4, seq);
            if (g.trace) g.trace[(seq % K31_PEX_TRACE_N) * 4 + 3] = gtimer();
        }
    }
}

// ------------------------------------------------------------------------------------------------ wait_only / mark_done (client)
extern "C" __global__ void k31_pex_recv_wait_k(k31_pex_dev g, uint64_t bytes) {
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) != 0) return;
        const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
        if (last == 0 || got == last) { fail(&g, K31_PEX_E_PROTO, last, 0x63u, 0, got); return; }
        if (wait_msg(&g, last, g.timeout_ns, 0x61u) != 0) return;
        const uint32_t b = ld_sys(g.flag + K31_PEX_FL_BYTES);
        if ((uint64_t)b != bytes) { fail(&g, K31_PEX_E_SIZE, last, 0x62u, 0, b); return; }
        if (g.trace) g.trace[(last % K31_PEX_TRACE_N) * 4 + 2] = gtimer();
    }
}

extern "C" __global__ void k31_pex_recv_done_k(k31_pex_dev g, uint64_t bytes) {
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) != 0) return;
        const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
        if (last == 0 || got == last) { fail(&g, K31_PEX_E_PROTO, last, 0x63u, 0, got); return; }
        if (bytes >= K31_PEX_PROGRESS_MIN) {
            st_sys(g.flag + K31_PEX_FL_PROG0, 0u);
            st_sys(g.flag + K31_PEX_FL_PROG1, 0u);
            fence_sys();
        }
        st_gpu(g.dstate + 4, last);
        if (g.trace) g.trace[(last % K31_PEX_TRACE_N) * 4 + 3] = gtimer();
    }
}

// ------------------------------------------------------------------------------------------------ wait_req (server)
// One block of 32 threads: take the next request on the GPU (consumed[0] = its sequence, consumed[1] = its size).
extern "C" __global__ void k31_pex_wait_req_k(k31_pex_dev g) {
    pdl_wait();
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) != 0) return;
        const uint32_t want = nxt(ld_sys(g.consumed));
        if (wait_msg(&g, want, g.dev_wait_ns, 0x71u) != 0) return;
        if (g.trace) g.trace[(want % K31_PEX_TRACE_N) * 4 + 2] = gtimer();
        const uint32_t b = ld_sys(g.flag + K31_PEX_FL_BYTES);
        if ((uint64_t)b > g.recv_max) { fail(&g, K31_PEX_E_SIZE, want, 0x72u, 0, b); return; }
        st_sys(g.consumed + 1, b);
        fence_sys();
        st_sys(g.consumed, want);
        fence_sys();
        if (g.trace) g.trace[(want % K31_PEX_TRACE_N) * 4 + 3] = gtimer();
    }
    __syncthreads();
    pdl_release();
}

// ------------------------------------------------------------------------------------------------ launchers
// Blocks for `packs` 16-byte packs: one block while a thread has at most 6 packs (no inter-block counters / fences on
// the doorbell path), else about 1.5 packs a thread and pass up to maxb (the policy of kernels/roce).
static int nblocks(uint64_t packs, int maxb) {
    if (packs <= (uint64_t)6 * PX_THREADS) return 1;
    uint64_t b = (packs + 767) / 768;
    if (b > (uint64_t)maxb) b = (uint64_t)maxb;
    return (int)b;
}

// plain launch, or with programmatic stream serialization (PDL) when g->pdl
static int launch(const k31_pex_dev* g, const void* fn, int blocks, int threads, void** args, cudaStream_t s) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)blocks, 1, 1);
    cfg.blockDim = dim3((unsigned)threads, 1, 1);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    if (g->pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelExC(&cfg, fn, args) == cudaSuccess ? 0 : K31_PEX_ERR_CUDA;
}

extern "C" int k31_pex_dev_send(const k31_pex_dev* g, const void* src, size_t bytes, int server, int blocks, cudaStream_t s,
                                const uint32_t* cond) {
    if (bytes > g->send_max || bytes > 0xffffffffull || (bytes && !src) || ((uintptr_t)src & 15) != 0) return K31_PEX_ERR_ARG;
    k31_pex_dev gg = *g;
    const uint8_t* p = (const uint8_t*)src;
    if (!p) p = gg.send;
    uint64_t b = bytes;
    uint32_t sv = (uint32_t)server;
    void* args[5] = {&gg, &p, &b, &sv, &cond};
    const int nb = p == gg.send ? 1 : nblocks((bytes + 15) / 16, blocks);
    return launch(g, (const void*)k31_pex_send_k, nb, PX_THREADS, args, s);
}

// esz: bytes an element of the response, 4 = fp32, 2 = bf16 (added to the fp32 y all the same)
extern "C" int k31_pex_dev_recv_add_e(const k31_pex_dev* g, float* y, size_t n, uint32_t esz, int blocks, cudaStream_t s, const uint32_t* cond) {
    return k31_pex_dev_recv_add_map(g, y, n, esz, 0, 0, blocks, s, cond);
}
// rmap (bf16 only): response row r of D elements adds into row rmap[r] of y (see add_range_bf16_map)
extern "C" int k31_pex_dev_recv_add_map(const k31_pex_dev* g, float* y, size_t n, uint32_t esz, const int32_t* rmap, uint32_t D, int blocks,
                                        cudaStream_t s, const uint32_t* cond) {
    if ((esz != 4 && esz != 2) || n * esz > g->recv_max || (n && !y) || ((uintptr_t)y & 15) != 0) return K31_PEX_ERR_ARG;
    if (rmap && (esz != 2 || D == 0 || D % 8 != 0 || n % D != 0)) return K31_PEX_ERR_ARG;
    k31_pex_dev gg = *g;
    uint64_t nn = n;
    const uint64_t bytes = (uint64_t)n * esz;
    uint32_t stream = bytes >= g->stream_min && bytes >= K31_PEX_PROGRESS_MIN && bytes > g->chunk;
    int nb = nblocks((n + 3) / 4, blocks);
    if (stream) {
        const uint64_t nch = (bytes + g->chunk - 1) / g->chunk + 1;
        nb = nch < (uint64_t)blocks ? (int)nch : blocks;
    }
    void* args[8] = {&gg, &y, &nn, &stream, &cond, &esz, (void*)&rmap, &D};
    return launch(g, (const void*)k31_pex_recv_add_k, nb, PX_THREADS, args, s);
}
extern "C" int k31_pex_dev_recv_add(const k31_pex_dev* g, float* y, size_t n, int blocks, cudaStream_t s, const uint32_t* cond) {
    return k31_pex_dev_recv_add_e(g, y, n, 4, blocks, s, cond);
}

extern "C" int k31_pex_dev_recv_wait(const k31_pex_dev* g, size_t bytes, cudaStream_t s) {
    if (bytes > g->recv_max) return K31_PEX_ERR_ARG;
    k31_pex_recv_wait_k<<<1, 32, 0, s>>>(*g, (uint64_t)bytes);
    return cudaGetLastError() == cudaSuccess ? 0 : K31_PEX_ERR_CUDA;
}

extern "C" int k31_pex_dev_recv_done(const k31_pex_dev* g, size_t bytes, cudaStream_t s) {
    if (bytes > g->recv_max) return K31_PEX_ERR_ARG;
    k31_pex_recv_done_k<<<1, 32, 0, s>>>(*g, (uint64_t)bytes);
    return cudaGetLastError() == cudaSuccess ? 0 : K31_PEX_ERR_CUDA;
}

extern "C" __global__ void __launch_bounds__(PX_THREADS) k31_pex_send_dyn_k(k31_pex_dev g, const int32_t* __restrict__ cnt_d,
                                                                            uint64_t hdr_bytes, uint64_t row_bytes) {
    pdl_wait();
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) == 0 && ld_sys(g.abort_word) == 0) {
            const int c = *cnt_d > 0 ? *cnt_d : 0;
            const uint64_t bytes = hdr_bytes + (uint64_t)c * row_bytes;
            const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
            if (bytes == 0 || bytes > g.send_max) {
                fail(&g, K31_PEX_E_SIZE, nxt(last), 0x53u, 0, (uint32_t)bytes);
            } else if (got != last) {
                fail(&g, K31_PEX_E_PROTO, nxt(last), 0x52u, 0, got);
            } else {
                const uint32_t seq = nxt(last);
                if (g.trace) g.trace[(seq % K31_PEX_TRACE_N) * 4] = gtimer();
                fence_sys();
                st_release_sys_u64(g.ring + (seq % K31_PEX_RING), (bytes << 32) | seq);
                st_gpu(g.dstate, seq);
                if (g.trace) g.trace[(seq % K31_PEX_TRACE_N) * 4 + 1] = gtimer();
            }
        }
    }
    __syncthreads();
    pdl_release();
}

extern "C" __global__ void k31_pex_recv_wait_dyn_k(k31_pex_dev g, const int32_t* __restrict__ cnt_d, uint64_t row_bytes, uint64_t extra_bytes) {
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) != 0) return;
        const int c = *cnt_d > 0 ? *cnt_d : 0;
        const uint64_t bytes = (uint64_t)c * row_bytes + extra_bytes;
        const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
        if (last == 0 || got == last) { fail(&g, K31_PEX_E_PROTO, last, 0x63u, 0, got); return; }
        if (wait_msg(&g, last, g.timeout_ns, 0x61u) != 0) return;
        const uint32_t b = ld_sys(g.flag + K31_PEX_FL_BYTES);
        if ((uint64_t)b != bytes) { fail(&g, K31_PEX_E_SIZE, last, 0x62u, 0, b); return; }
        if (g.trace) g.trace[(last % K31_PEX_TRACE_N) * 4 + 2] = gtimer();
    }
}

extern "C" __global__ void k31_pex_recv_done_dyn_k(k31_pex_dev g, const int32_t* __restrict__ cnt_d, uint64_t row_bytes, uint64_t extra_bytes) {
    if (threadIdx.x == 0) {
        if (ld_gpu(g.dstate + 1) != 0) return;
        const int c = *cnt_d > 0 ? *cnt_d : 0;
        const uint64_t bytes = (uint64_t)c * row_bytes + extra_bytes;
        const uint32_t last = ld_gpu(g.dstate), got = ld_gpu(g.dstate + 4);
        if (last == 0 || got == last) { fail(&g, K31_PEX_E_PROTO, last, 0x63u, 0, got); return; }
        if (bytes >= K31_PEX_PROGRESS_MIN) {
            st_sys(g.flag + K31_PEX_FL_PROG0, 0u);
            st_sys(g.flag + K31_PEX_FL_PROG1, 0u);
            fence_sys();
        }
        st_gpu(g.dstate + 4, last);
        if (g.trace) g.trace[(last % K31_PEX_TRACE_N) * 4 + 3] = gtimer();
    }
}

extern "C" int k31_pex_dev_send_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t hdr_bytes, size_t row_bytes, cudaStream_t s) {
    if (!cnt_d || hdr_bytes == 0 || hdr_bytes > g->send_max) return K31_PEX_ERR_ARG;
    k31_pex_dev gg = *g;
    uint64_t hb = hdr_bytes, rb = row_bytes;
    void* args[4] = {&gg, (void*)&cnt_d, &hb, &rb};
    return launch(g, (const void*)k31_pex_send_dyn_k, 1, PX_THREADS, args, s);
}

extern "C" int k31_pex_dev_recv_wait_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s) {
    if (!cnt_d) return K31_PEX_ERR_ARG;
    k31_pex_recv_wait_dyn_k<<<1, 32, 0, s>>>(*g, cnt_d, (uint64_t)row_bytes, (uint64_t)extra_bytes);
    return cudaGetLastError() == cudaSuccess ? 0 : K31_PEX_ERR_CUDA;
}

extern "C" int k31_pex_dev_recv_done_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s) {
    if (!cnt_d) return K31_PEX_ERR_ARG;
    k31_pex_recv_done_dyn_k<<<1, 32, 0, s>>>(*g, cnt_d, (uint64_t)row_bytes, (uint64_t)extra_bytes);
    return cudaGetLastError() == cudaSuccess ? 0 : K31_PEX_ERR_CUDA;
}

extern "C" int k31_pex_dev_wait_req(const k31_pex_dev* g, cudaStream_t s) {
    k31_pex_dev gg = *g;
    void* args[1] = {&gg};
    return launch(g, (const void*)k31_pex_wait_req_k, 1, 32, args, s);
}
