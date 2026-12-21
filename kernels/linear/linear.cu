// linear.cu: BF16 linear for a few rows, out[m][i] = bf16(sum_j x[m][j] * W[i][j]), 1 <= M <= 16, FP32 accumulation.
// One launch streams the weight rows once from DRAM (L2 bulk prefetch a few KB ahead of 128-bit non-coherent loads).
// Up to two weight matrices can share the input (KDA f_a + b; MLA q_a + kv_a), with an optional KimiRMSNorm epilogue
// on the first output (the block that finishes last normalizes) and optional L2 prefetch hints for what runs next.
//
// Decomposition: a warp owns R (1, 2 or 4) consecutive weight rows; its 32 lanes split a 256-column chunk (8 columns =
// 16 B per lane, one coalesced 512-B load per row and chunk). x is staged per block as a raw bf16 tile [M][ct] in shared
// memory (one conflict-free 16-B read per lane and m). 64 KB hold all of x for M <= 4 (no tile switch at all); for
// larger M two tiles of ct columns (M * ct <= 16384 elements) are double-buffered with cp.async (the next tile loads
// while the current one is used) and all warps of a block walk the columns together.
// The weights come through 128-bit non-coherent loads issued D chunks ahead (D x 512 B per row in flight, in registers;
// D = 1, a D = 4 variant exists behind a knob). The D slots rotate with compile-time indices: a slot is read, then
// reloaded for chunk c + D. (Shifting the slots instead copies registers whose loads are still pending; the SM issues
// in order, so every copy waits for its load - that was slower than D = 1.) Measured: D = 4 and an L2 bulk prefetch
// of the rows (knob, off) gain nothing, not even for the 140-row KDA matrix; larger matrices run at the DRAM rate.
// Sum order (deterministic): per lane the columns in ascending order (one FMA chain per (row, m)), then the 32 lane
// partials by a xor-shuffle tree (16, 8, 4, 2, 1). The chains of G m's x R rows are interleaved column by column
// (G = 8 for R = 1, else 4): a dependent FMA follows 8-16 instructions later, which the in-order SM pipeline needs
// (back-to-back dependent FMAs ran 4-7x slower). Group slots beyond M re-read row M-1 (their sums are discarded).
#include "k31.h"
#include <cuda_pipeline.h>

#define LIN_FULL   0xffffffffu
#define LIN_MAXM   16
#define LIN_CHUNK  256                   // columns per chunk
#define LIN_MAXW   12                    // warps per block
#define LIN_TILE   32768                 // bf16 elements of x staged in shared memory (64 KB: one tile, or two halves)
#define LIN_NPF    8                     // prefetch hint regions

// Test / tuning knobs: rows per warp (0 = auto: 1, 2 or 4 by the number of rows), warps per block (0 = auto),
// weight L2 prefetch distance in chunks (512 B of a row each; 0 = off) and chunks per prefetch instruction.
// k31_lin_deep: chunks loaded ahead by the rows-per-warp-1 variant (1 or 4); -1 = default (1).
extern "C" { int k31_lin_rows_per_warp = 0; int k31_lin_warps = 0; int k31_lin_pf_ahead = 0; int k31_lin_pf_step = 2;
             int k31_lin_deep = -1; }

typedef struct {
    const __nv_bfloat16* x;
    const __nv_bfloat16 *W0, *W1, *W2;
    __nv_bfloat16 *out0, *out1, *out2;
    const __nv_bfloat16* norm_w;
    int* d_sync;
    k31_pf_region pf[LIN_NPF];
    float eps;
    int ldx, n0, n1, n2, ld0, ld1, ld2, npf, M, k, ct, pfa, pfs; // ct = tile columns
} lin_args;

static __device__ __forceinline__ float lin_bf(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ float lin_rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

static __device__ __forceinline__ float lin_warp_sum(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(LIN_FULL, x, o);
    return x;
}

// 128-bit non-coherent load (the weights are read-only)
static __device__ __forceinline__ uint4 lin_ld_nc(const __nv_bfloat16* p)
{
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// ask the L2 for [p, p + bytes) (bytes a multiple of 16; fire and forget)
static __device__ __forceinline__ void lin_prefetch(const void* p, uint32_t bytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void lin_unpack(uint4 w, float* x)
{
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}

// async copy of x tile t (columns [t*ct, t*ct + cols)) into buf [M][ct / 8]
static __device__ __forceinline__ void lin_stage(uint4* buf, const lin_args* a, int t)
{
    const int ct8 = a->ct / 8, c8 = min(a->ct, a->k - t * a->ct) / 8;
    for (int u = threadIdx.x; u < a->M * c8; u += blockDim.x) {
        const int m = u / c8, e = u % c8;
        __pipeline_memcpy_async(buf + (size_t)m * ct8 + e, a->x + (size_t)m * a->ldx + (size_t)t * a->ct + e * 8, 16);
    }
    __pipeline_commit();
}

// R = rows per warp (1, 2 or 4), D = chunks loaded ahead (1, 2 or 4): compile-time constants after inlining
static __device__ __forceinline__ void lin_body(const lin_args* a, const int R, const int D)
{
    extern __shared__ __align__(16) uint4 lin_sx[];       // 1 or 2 x [M][ct / 8] x tiles (8 bf16 each), then 1 int
    const int G = R == 1 ? 8 : 4;                         // m's per interleaved group
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nth = blockDim.x, WB = nth >> 5;
    const int M = a->M, k = a->k, ct8 = a->ct / 8, n01 = a->n0 + a->n1, ntot = n01 + a->n2, nchunk = k / LIN_CHUNK, cpt = a->ct / LIN_CHUNK;
    const int pfa = a->pfa, pfs = a->pfs;
    const int row0 = (blockIdx.x * WB + warp) * R;
    const int nr = min(R, ntot - row0);                   // rows of this warp (<= 0: none)
    const int ntile = (nchunk + cpt - 1) / cpt;
    const size_t tsz = (size_t)M * ct8;                   // uint4 per tile buffer
    int* sflag = reinterpret_cast<int*>(lin_sx + (ntile > 1 ? 2 : 1) * tsz);
    lin_stage(lin_sx, a, 0);

    // L2 hints for the caller's next kernel: every region is split evenly over the blocks
    if (tid < a->npf) {
        const size_t bytes = a->pf[tid].bytes & ~(size_t)15;
        const size_t slice = (bytes / gridDim.x + 15) & ~(size_t)15;
        size_t off = (size_t)blockIdx.x * slice;
        const size_t end = min(bytes, off + slice);
        for (; off < end; off += 65536)
            lin_prefetch((const char*)a->pf[tid].ptr + off, (uint32_t)min((size_t)65536, end - off));
    }

    const __nv_bfloat16* wr[4];
    uint4 wq[4][4];                                       // [slot][row]: slot c % D holds chunk c of the warp's rows
    float acc[4][LIN_MAXM];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int i = min(row0 + r, ntot - 1);
        wr[r] = i < a->n0 ? (a->W0 + (size_t)i * k)
              : (i < n01 ? (a->W1 + (size_t)(i - a->n0) * k)
                         : (a->W2 + (size_t)(i - n01) * k));
#pragma unroll
        for (int m = 0; m < LIN_MAXM; m++) acc[r][m] = 0.0f;
    }
    if (nr > 0) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r >= R) break;
            if (pfa > 0 && lane == r && r < nr) lin_prefetch(wr[r], (uint32_t)min(pfa, nchunk) * 512u);
#pragma unroll
            for (int dd = 0; dd < 4; dd++) {
                if (dd >= D) break;
                if (dd < nchunk) wq[dd][r] = lin_ld_nc(wr[r] + dd * LIN_CHUNK + lane * 8);
            }
        }
    }

    for (int c0 = 0; c0 < nchunk; c0 += D) {
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {                      // slot index = c % D, a compile-time constant
            if (sl >= D) break;
            const int c = c0 + sl;
            if (c >= nchunk) break;
            const int t = c / cpt;
            if (c % cpt == 0) {
                // tile t (staged one tile ago) becomes current; tile t+1 starts loading into the other buffer
                if (c > 0) __syncthreads();               // nobody reads tile t-1 any more
                if (t + 1 < ntile) {
                    lin_stage(lin_sx + (size_t)((t + 1) & 1) * tsz, a, t + 1);
                    __pipeline_wait_prior(1);
                } else {
                    __pipeline_wait_prior(0);
                }
                __syncthreads();
            }
            if (nr <= 0) continue;
            float w[4][8];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (r >= R) break;
                lin_unpack(wq[sl][r], w[r]);
                if (c + D < nchunk) wq[sl][r] = lin_ld_nc(wr[r] + (c + D) * LIN_CHUNK + lane * 8);
                if (pfa > 0 && (c % pfs) == 0 && c + pfa < nchunk && lane == r && r < nr)
                    lin_prefetch(wr[r] + (c + pfa) * LIN_CHUNK, (uint32_t)min(pfs, nchunk - c - pfa) * 512u);
            }
            const uint4* xt = lin_sx + (size_t)(t & 1) * tsz + (c % cpt) * 32 + lane;
#pragma unroll
            for (int mg = 0; mg < LIN_MAXM; mg += G) {
                if (mg < M) {
                    float xv[8][8];
#pragma unroll
                    for (int g = 0; g < G; g++) lin_unpack(xt[(size_t)min(mg + g, M - 1) * ct8], xv[g]);
#pragma unroll
                    for (int e = 0; e < 8; e++) {
#pragma unroll
                        for (int g = 0; g < G; g++) {
#pragma unroll
                            for (int r = 0; r < 4; r++) {
                                if (r >= R) break;
                                acc[r][mg + g] = fmaf(xv[g][e], w[r][e], acc[r][mg + g]);
                            }
                        }
                    }
                }
            }
        }
    }

    if (nr > 0) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r >= R) break;
            const int i = row0 + r;
            if (r < nr) {
                __nv_bfloat16* o = i < a->n0 ? (a->out0 + i)
                                 : (i < n01 ? (a->out1 + (i - a->n0))
                                            : (a->out2 + (i - n01)));
                const int ld = i < a->n0 ? a->ld0 : (i < n01 ? a->ld1 : a->ld2);
#pragma unroll
                for (int m = 0; m < LIN_MAXM; m++) {
                    if (m < M) {
                        const float v = lin_warp_sum(acc[r][m]);
                        if (lane == 0) o[(size_t)m * ld] = __float2bfloat16_rn(v);
                    }
                }
            }
        }
    }

    // KimiRMSNorm epilogue on out0: out = bf16(w * bf16(y * rsqrt(mean(y^2) + eps))), by the block that finishes last.
    // A warp owns whole rows m (m % WB == warp); lane partial sums of y^2 ascending in i, then the lane tree.
    if (a->norm_w) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int done = atomicAdd(a->d_sync, 1);
            *sflag = done == (int)gridDim.x - 1;
            if (*sflag) atomicExch(a->d_sync, 0);
        }
        __syncthreads();
        if (*sflag) {
            // n0 is a multiple of 8 (checked on the host). A lane owns the 8-element words u = lane, lane + 32, ...;
            // up to 8 words (n0 <= 2048) are loaded as one batch together with their norm weights, then used.
            const int n8 = a->n0 / 8;
            for (int m = warp; m < M; m += WB) {
                uint4* y4 = reinterpret_cast<uint4*>(a->out0 + (size_t)m * a->ld0);
                const uint4* g4 = reinterpret_cast<const uint4*>(a->norm_w);
                uint4 v[8], gw[8];
                float part = 0.0f;
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    v[b] = lane + 32 * b < n8 ? y4[lane + 32 * b] : make_uint4(0, 0, 0, 0);
                    gw[b] = lane + 32 * b < n8 ? g4[lane + 32 * b] : make_uint4(0, 0, 0, 0);
                }
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    float f[8];
                    lin_unpack(v[b], f);
#pragma unroll
                    for (int e = 0; e < 8; e++) part = fmaf(f[e], f[e], part);
                }
                for (int u = lane + 256; u < n8; u += 32) {       // rows longer than 2048 (not used by k31)
                    float f[8];
                    lin_unpack(y4[u], f);
#pragma unroll
                    for (int e = 0; e < 8; e++) part = fmaf(f[e], f[e], part);
                }
                const float rs = rsqrtf(lin_warp_sum(part) / (float)a->n0 + a->eps);
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    if (lane + 32 * b < n8) {
                        float f[8], g[8];
                        lin_unpack(v[b], f);
                        lin_unpack(gw[b], g);
                        __nv_bfloat162 o2[4];
#pragma unroll
                        for (int e = 0; e < 4; e++)
                            o2[e] = __floats2bfloat162_rn(g[2 * e] * (f[2 * e] * rs), g[2 * e + 1] * (f[2 * e + 1] * rs));   // one rounding, as SGLang
                        y4[lane + 32 * b] = *reinterpret_cast<uint4*>(o2);
                    }
                }
                for (int u = lane + 256; u < n8; u += 32) {
                    float f[8], g[8];
                    lin_unpack(y4[u], f);
                    lin_unpack(g4[u], g);
                    __nv_bfloat162 o2[4];
#pragma unroll
                    for (int e = 0; e < 4; e++)
                        o2[e] = __floats2bfloat162_rn(g[2 * e] * (f[2 * e] * rs), g[2 * e + 1] * (f[2 * e + 1] * rs));   // one rounding, as SGLang
                    y4[u] = *reinterpret_cast<uint4*>(o2);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32 * LIN_MAXW) lin_kernel_r1(lin_args a) { lin_body(&a, 1, 1); }
__global__ void __launch_bounds__(32 * LIN_MAXW) lin_kernel_r1d4(lin_args a) { lin_body(&a, 1, 4); }
__global__ void __launch_bounds__(32 * LIN_MAXW) lin_kernel_r2(lin_args a) { lin_body(&a, 2, 1); }
__global__ void __launch_bounds__(32 * LIN_MAXW) lin_kernel_r4(lin_args a) { lin_body(&a, 4, 1); }

static int lin_smem_set = 0;

// more than 48 KB of shared memory is opt-in, once per kernel
extern "C" int k31_linear_init(void)
{
    if (!lin_smem_set) {
        const int mx = LIN_TILE * 2 + 16;
        K31_CUDA(cudaFuncSetAttribute(lin_kernel_r1, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        K31_CUDA(cudaFuncSetAttribute(lin_kernel_r1d4, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        K31_CUDA(cudaFuncSetAttribute(lin_kernel_r2, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        K31_CUDA(cudaFuncSetAttribute(lin_kernel_r4, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        lin_smem_set = 1;
    }
    return K31_OK;
}

extern "C" int k31_bf16_linear2(const k31_lin2* p, cudaStream_t stream)
{
    if (!p || !p->x || !p->W0 || !p->out0 || p->n0 <= 0 || p->n1 < 0) return K31_ERR_ARG;
    if (p->M < 1 || p->M > LIN_MAXM || p->k < LIN_CHUNK || (p->k % LIN_CHUNK)) return K31_ERR_ARG;
    if ((p->ldx & 7) || p->ldx < p->k || p->ld0 < p->n0) return K31_ERR_ARG;
    if (p->n1 > 0 && (!p->W1 || !p->out1 || p->ld1 < p->n1)) return K31_ERR_ARG;
    if (((uintptr_t)p->x & 15) || ((uintptr_t)p->W0 & 15) || ((uintptr_t)p->W1 & 15)) return K31_ERR_ARG;
    if (p->norm_w && (!p->d_sync || (p->n0 & 7) || (p->ld0 & 7) || ((uintptr_t)p->out0 & 15) || ((uintptr_t)p->norm_w & 15)))
        return K31_ERR_ARG;
    if (p->npf < 0 || p->npf > LIN_NPF || (p->npf > 0 && !p->pf)) return K31_ERR_ARG;

    lin_args a;
    a.x = p->x; a.ldx = p->ldx; a.M = p->M; a.k = p->k;
    a.W0 = p->W0; a.n0 = p->n0; a.out0 = p->out0; a.ld0 = p->ld0;
    a.W1 = p->n1 > 0 ? p->W1 : p->W0; a.n1 = p->n1; a.out1 = p->out1; a.ld1 = p->ld1;
    a.W2 = p->W0; a.n2 = 0; a.out2 = 0; a.ld2 = 0;
    a.norm_w = p->norm_w; a.eps = p->eps; a.d_sync = p->d_sync;
    a.npf = p->npf;
    for (int i = 0; i < LIN_NPF; i++) { a.pf[i].ptr = 0; a.pf[i].bytes = 0; }
    for (int i = 0; i < p->npf; i++) a.pf[i] = p->pf[i];
    const int ntot = p->n0 + p->n1;
    int R = k31_lin_rows_per_warp;
    if (R != 1 && R != 2 && R != 4) R = ntot > 768 ? 4 : 1;   // measured: kv_a (576) best with 1, q_a (1536) with 4
    int ct = p->k;                                            // tile columns: all of x if it fits, else two half tiles
    if ((size_t)p->M * ct > LIN_TILE) ct = (LIN_TILE / 2 / p->M) / LIN_CHUNK * LIN_CHUNK;
    a.ct = ct;
    const int warps = (ntot + R - 1) / R;
    int WB = k31_lin_warps > 0 ? k31_lin_warps : (warps + 47) / 48;
    if (WB > LIN_MAXW) WB = LIN_MAXW;
    if (WB < 1) WB = 1;
    const int grid = (warps + WB - 1) / WB;
    a.pfa = k31_lin_pf_ahead < 0 ? 0 : k31_lin_pf_ahead;
    a.pfs = k31_lin_pf_step < 1 ? 1 : k31_lin_pf_step;
    const int deep = k31_lin_deep >= 0 ? k31_lin_deep : 1;    // more than 1 chunk ahead never gained (measured)
    const size_t smem = (size_t)(ct < p->k ? 2 : 1) * p->M * ct * sizeof(__nv_bfloat16) + 16;
    if (!lin_smem_set) { const int ir = k31_linear_init(); if (ir != K31_OK) return ir; }
    if (R == 1 && deep >= 4) lin_kernel_r1d4<<<grid, 32 * WB, smem, stream>>>(a);
    else if (R == 1) lin_kernel_r1<<<grid, 32 * WB, smem, stream>>>(a);
    else if (R == 2) lin_kernel_r2<<<grid, 32 * WB, smem, stream>>>(a);
    else lin_kernel_r4<<<grid, 32 * WB, smem, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_bf16_linear3(const k31_lin3* p, cudaStream_t stream)
{
    if (!p || !p->x || !p->W0 || !p->out0 || p->n0 <= 0 || p->n1 < 0 || p->n2 < 0) return K31_ERR_ARG;
    if (p->M < 1 || p->M > LIN_MAXM || p->k < LIN_CHUNK || (p->k % LIN_CHUNK)) return K31_ERR_ARG;
    if ((p->ldx & 7) || p->ldx < p->k || p->ld0 < p->n0) return K31_ERR_ARG;
    if (p->n1 > 0 && (!p->W1 || !p->out1 || p->ld1 < p->n1)) return K31_ERR_ARG;
    if (p->n2 > 0 && (!p->W2 || !p->out2 || p->ld2 < p->n2)) return K31_ERR_ARG;
    if (((uintptr_t)p->x & 15) || ((uintptr_t)p->W0 & 15) || ((uintptr_t)p->W1 & 15) || ((uintptr_t)p->W2 & 15))
        return K31_ERR_ARG;

    lin_args a;
    a.x = p->x; a.ldx = p->ldx; a.M = p->M; a.k = p->k;
    a.W0 = p->W0; a.n0 = p->n0; a.out0 = p->out0; a.ld0 = p->ld0;
    a.W1 = p->n1 > 0 ? p->W1 : p->W0; a.n1 = p->n1; a.out1 = p->out1; a.ld1 = p->ld1;
    a.W2 = p->n2 > 0 ? p->W2 : p->W0; a.n2 = p->n2; a.out2 = p->out2; a.ld2 = p->ld2;
    a.norm_w = 0; a.eps = 0.0f; a.d_sync = 0;
    a.npf = 0;
    for (int i = 0; i < LIN_NPF; i++) { a.pf[i].ptr = 0; a.pf[i].bytes = 0; }
    const int ntot = p->n0 + p->n1 + p->n2;
    int R = k31_lin_rows_per_warp;
    if (R != 1 && R != 2 && R != 4) R = ntot > 768 ? 4 : 1;
    int ct = p->k;
    if ((size_t)p->M * ct > LIN_TILE) ct = (LIN_TILE / 2 / p->M) / LIN_CHUNK * LIN_CHUNK;
    a.ct = ct;
    const int warps = (ntot + R - 1) / R;
    int WB = k31_lin_warps > 0 ? k31_lin_warps : (warps + 47) / 48;
    if (WB > LIN_MAXW) WB = LIN_MAXW;
    if (WB < 1) WB = 1;
    const int grid = (warps + WB - 1) / WB;
    a.pfa = k31_lin_pf_ahead < 0 ? 0 : k31_lin_pf_ahead;
    a.pfs = k31_lin_pf_step < 1 ? 1 : k31_lin_pf_step;
    const int deep = k31_lin_deep >= 0 ? k31_lin_deep : 1;
    const size_t smem = (size_t)(ct < p->k ? 2 : 1) * p->M * ct * sizeof(__nv_bfloat16) + 16;
    if (!lin_smem_set) { const int ir = k31_linear_init(); if (ir != K31_OK) return ir; }
    if (R == 1 && deep >= 4) lin_kernel_r1d4<<<grid, 32 * WB, smem, stream>>>(a);
    else if (R == 1) lin_kernel_r1<<<grid, 32 * WB, smem, stream>>>(a);
    else if (R == 2) lin_kernel_r2<<<grid, 32 * WB, smem, stream>>>(a);
    else lin_kernel_r4<<<grid, 32 * WB, smem, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_bf16_linear(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* W, int M, int k, int n,
                               __nv_bfloat16* out, int ld_out, cudaStream_t stream)
{
    k31_lin2 a;
    a.x = x; a.ldx = ldx; a.M = M; a.k = k; a.W0 = W; a.n0 = n; a.out0 = out; a.ld0 = ld_out;
    a.W1 = 0; a.n1 = 0; a.out1 = 0; a.ld1 = 0; a.norm_w = 0; a.eps = 0.0f; a.d_sync = 0; a.pf = 0; a.npf = 0;
    return k31_bf16_linear2(&a, stream);
}

extern "C" int k31_bf16_linear_rmsnorm(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* W, int M, int k, int n,
                                       const __nv_bfloat16* norm_w, float eps, __nv_bfloat16* out, int ld_out,
                                       int* d_sync, cudaStream_t stream)
{
    if (!norm_w) return K31_ERR_ARG;
    k31_lin2 a;
    a.x = x; a.ldx = ldx; a.M = M; a.k = k; a.W0 = W; a.n0 = n; a.out0 = out; a.ld0 = ld_out;
    a.W1 = 0; a.n1 = 0; a.out1 = 0; a.ld1 = 0; a.norm_w = norm_w; a.eps = eps; a.d_sync = d_sync; a.pf = 0; a.npf = 0;
    return k31_bf16_linear2(&a, stream);
}
