// p12.cu: linear for a few rows over a BF16 matrix held in the lossless 12-bit form P12 (include/k31_p12.h), and the
// unpack of such a matrix to plain bf16.
//
// k31_p12_linear is kernels/linear/linear.cu's lin_body with another weight stream: the same decomposition (a warp owns
// R = 1 or 4 consecutive weight rows, its 32 lanes split a 256-column chunk, 8 columns a lane), the same x staging
// (raw bf16 tile(s) in shared memory, double-buffered with cp.async for M > 4), the same interleaved FMA chains and
// the same lane tree. What differs:
//   - a lane's 8 weights of a chunk are 12 bytes (two loads: 8 B out of a 256-B run, 4 B out of a 128-B run) plus the
//     chunk's base byte, loaded one chunk ahead and kept in registers;
//   - the weights are built from their 12-bit codes (about 6 integer instructions a weight);
//   - after the walk, the row's exceptions (about 1 weight in 10^4) are added by the lane that owns their column;
//   - the output is bf16 or fp32.
// Sum order: see k31_p12.h (tests/linear/p12_ref.h is the host reference, bit for bit).
#include "k31.h"
#include "k31_p12.h"
#include <cuda_pipeline.h>

#define P12_FULL   0xffffffffu
#define P12_MAXW   12                    // warps per block
#define P12_TILE   32768                 // bf16 elements of x staged in shared memory (64 KB: one tile, or two halves)

// test / tuning knobs: rows per warp (0 = auto, see k31_p12_linear), warps per block (0 = auto)
extern "C" { int k31_p12_rows_per_warp = 0; int k31_p12_warps = 0; }

typedef struct {
    const __nv_bfloat16* x;
    const uint8_t* data;
    const uint8_t* base;
    const uint32_t* exc_ptr;
    const uint32_t* exc;
    void* out;
    int ldx, n, ld, M, k, ct, f32;       // ct = tile columns
} p12_args;

static __device__ __forceinline__ float p12_warp_sum(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(P12_FULL, x, o);
    return x;
}

// 8 bf16 of x (one 16-B word of the tile) as fp32
static __device__ __forceinline__ void p12_x8(uint4 w, float* x)
{
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}

// the lane's 8 codes (bits above 11 of c[t] belong to other codes: the users mask)
static __device__ __forceinline__ void p12_codes(uint2 lo, uint32_t hi, uint32_t* c)
{
    c[0] = lo.x; c[1] = lo.x >> 12; c[2] = (lo.x >> 24) | (lo.y << 8); c[3] = lo.y >> 4;
    c[4] = lo.y >> 16; c[5] = (lo.y >> 28) | (hi << 4); c[6] = hi >> 8; c[7] = hi >> 20;
}
// fp32 bits of code v in a group with b0 = (B - 15) << 23: sign | (B - 15 + e) | mantissa, or 0 for the escape (e = 0)
static __device__ __forceinline__ uint32_t p12_bits(uint32_t v, uint32_t b0)
{
    const uint32_t b = b0 + ((v & 0x7ffu) << 16) + ((v & 0x800u) << 20);
    return (v & 0x780u) ? b : 0u;
}
static __device__ __forceinline__ void p12_w8(uint2 lo, uint32_t hi, uint32_t b0, float* w)
{
    uint32_t c[8];
    p12_codes(lo, hi, c);
#pragma unroll
    for (int t = 0; t < 8; t++) w[t] = __uint_as_float(p12_bits(c[t], b0));
}

// async copy of x tile t (columns [t*ct, t*ct + cols)) into buf [M][ct / 8]
static __device__ __forceinline__ void p12_stage(uint4* buf, const p12_args* a, int t)
{
    const int ct8 = a->ct / 8, c8 = min(a->ct, a->k - t * a->ct) / 8;
    for (int u = threadIdx.x; u < a->M * c8; u += blockDim.x) {
        const int m = u / c8, e = u % c8;
        __pipeline_memcpy_async(buf + (size_t)m * ct8 + e, a->x + (size_t)m * a->ldx + (size_t)t * a->ct + e * 8, 16);
    }
    __pipeline_commit();
}

// R = rows per warp (1 or 4): a compile-time constant after inlining
static __device__ __forceinline__ void p12_body(const p12_args* a, const int R)
{
    extern __shared__ __align__(16) uint4 p12_sx[];       // 1 or 2 x [M][ct / 8] x tiles (8 bf16 each)
    const int G = R == 1 ? 8 : 4;                         // m's per interleaved group
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, WB = blockDim.x >> 5;
    const int M = a->M, k = a->k, ct8 = a->ct / 8, n = a->n, nchunk = k / K31_P12_CHUNK, cpt = a->ct / K31_P12_CHUNK;
    const int row0 = (blockIdx.x * WB + warp) * R;
    const int nr = min(R, n - row0);                      // rows of this warp (<= 0: none)
    const int ntile = (nchunk + cpt - 1) / cpt;
    const size_t tsz = (size_t)M * ct8;                   // uint4 per tile buffer
    p12_stage(p12_sx, a, 0);

    const uint8_t* wr[4];                                 // the rows' data and base bytes
    const uint8_t* br[4];
    uint2 wlo[4];                                         // the next chunk of the warp's rows (loaded one chunk ahead)
    uint32_t whi[4], wb[4];
    float acc[4][K31_P12_MAXM];
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int i = min(row0 + r, n - 1);
        wr[r] = a->data + (size_t)i * nchunk * K31_P12_CHUNK_B;
        br[r] = a->base + (size_t)i * nchunk;
        wlo[r] = make_uint2(0u, 0u); whi[r] = 0u; wb[r] = 15u;
#pragma unroll
        for (int m = 0; m < K31_P12_MAXM; m++) acc[r][m] = 0.0f;
    }
    if (nr > 0) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r >= R) break;
            wlo[r] = __ldg(reinterpret_cast<const uint2*>(wr[r] + lane * 8));
            whi[r] = __ldg(reinterpret_cast<const unsigned int*>(wr[r] + 256 + lane * 4));
            wb[r] = (uint32_t)__ldg(br[r]);
        }
    }

    for (int c = 0; c < nchunk; c++) {
        const int t = c / cpt;
        if (c % cpt == 0) {
            // tile t (staged one tile ago) becomes current; tile t+1 starts loading into the other buffer
            if (c > 0) __syncthreads();                   // nobody reads tile t-1 any more
            if (t + 1 < ntile) {
                p12_stage(p12_sx + (size_t)((t + 1) & 1) * tsz, a, t + 1);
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
            p12_w8(wlo[r], whi[r], (wb[r] - 15u) << 23, w[r]);
            if (c + 1 < nchunk) {
                const uint8_t* nx = wr[r] + (size_t)(c + 1) * K31_P12_CHUNK_B;
                wlo[r] = __ldg(reinterpret_cast<const uint2*>(nx + lane * 8));
                whi[r] = __ldg(reinterpret_cast<const unsigned int*>(nx + 256 + lane * 4));
                wb[r] = (uint32_t)__ldg(br[r] + c + 1);
            }
        }
        const uint4* xt = p12_sx + (size_t)(t & 1) * tsz + (c % cpt) * 32 + lane;
#pragma unroll
        for (int mg = 0; mg < K31_P12_MAXM; mg += G) {
            if (mg < M) {
                float xv[8][8];
#pragma unroll
                for (int g = 0; g < G; g++) p12_x8(xt[(size_t)min(mg + g, M - 1) * ct8], xv[g]);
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

    if (nr > 0) {
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (r >= R) break;
            if (r < nr) {
                const int i = row0 + r;
                // the row's exceptions: the lane that owns the column adds x * (the real weight), ascending column
                const uint32_t e0 = a->exc_ptr[i], e1 = a->exc_ptr[i + 1];
                for (uint32_t e = e0; e < e1; e++) {
                    const uint32_t ev = a->exc[e];
                    const int col = (int)(ev & 0xffffu);
                    if (((col >> 3) & 31) == lane) {
                        const float wv = __uint_as_float(ev & 0xffff0000u);
#pragma unroll
                        for (int m = 0; m < K31_P12_MAXM; m++) {
                            if (m < M) acc[r][m] = fmaf(__bfloat162float(a->x[(size_t)m * a->ldx + col]), wv, acc[r][m]);
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < K31_P12_MAXM; m++) {
                    if (m < M) {
                        const float v = p12_warp_sum(acc[r][m]);
                        if (lane == 0) {
                            if (a->f32) reinterpret_cast<float*>(a->out)[(size_t)m * a->ld + i] = v;
                            else reinterpret_cast<__nv_bfloat16*>(a->out)[(size_t)m * a->ld + i] = __float2bfloat16_rn(v);
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(32 * P12_MAXW) p12_kernel_r1(p12_args a) { p12_body(&a, 1); }
__global__ void __launch_bounds__(32 * P12_MAXW) p12_kernel_r4(p12_args a) { p12_body(&a, 4); }

// one warp a (row, chunk): the main walk's weights as bf16 into dst (an escape gives 0; p12_k_patch writes those)
__global__ void __launch_bounds__(256) p12_k_unpack(const uint8_t* __restrict__ data, const uint8_t* __restrict__ base, int n, int nchunk,
                                                    __nv_bfloat16* __restrict__ dst, int ld)
{
    const int lane = threadIdx.x & 31;
    const long long job = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (long long)n * nchunk) return;
    const int i = (int)(job / nchunk), c = (int)(job - (long long)i * nchunk);
    const uint8_t* d = data + (size_t)job * K31_P12_CHUNK_B;
    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(d + lane * 8));
    const uint32_t hi = __ldg(reinterpret_cast<const unsigned int*>(d + 256 + lane * 4));
    const uint32_t b0 = ((uint32_t)__ldg(base + job) - 15u) << 23;
    uint32_t cd[8], h[8];
    p12_codes(lo, hi, cd);
#pragma unroll
    for (int t = 0; t < 8; t++) h[t] = p12_bits(cd[t], b0) >> 16;
    *reinterpret_cast<uint4*>(dst + (size_t)i * ld + (size_t)c * K31_P12_CHUNK + lane * 8) =
        make_uint4(h[0] | (h[1] << 16), h[2] | (h[3] << 16), h[4] | (h[5] << 16), h[6] | (h[7] << 16));
}
// one thread a row: the row's exceptions (their bf16 bits) into dst
__global__ void __launch_bounds__(256) p12_k_patch(const uint32_t* __restrict__ exc_ptr, const uint32_t* __restrict__ exc, int n,
                                                   __nv_bfloat16* __restrict__ dst, int ld)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (uint32_t e = exc_ptr[i]; e < exc_ptr[i + 1]; e++) {
        const uint32_t ev = exc[e];
        reinterpret_cast<uint16_t*>(dst)[(size_t)i * ld + (ev & 0xffffu)] = (uint16_t)(ev >> 16);
    }
}

static int p12_smem_set = 0;

// more than 48 KB of shared memory is opt-in, once per kernel
extern "C" int k31_p12_init(void)
{
    if (!p12_smem_set) {
        const int mx = P12_TILE * 2 + 16;
        K31_CUDA(cudaFuncSetAttribute(p12_kernel_r1, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        K31_CUDA(cudaFuncSetAttribute(p12_kernel_r4, cudaFuncAttributeMaxDynamicSharedMemorySize, mx));
        p12_smem_set = 1;
    }
    return K31_OK;
}

static int p12_mat_ok(const k31_p12_mat* w)
{
    return w && w->data && w->base && w->exc_ptr && w->n > 0 && w->k >= K31_P12_CHUNK && (w->k % K31_P12_CHUNK) == 0 && w->k <= 65536 &&
           !((uintptr_t)w->data & 127) && !((uintptr_t)w->exc_ptr & 3) && !((uintptr_t)w->exc & 3) && (!w->n_exc || w->exc);
}

extern "C" int k31_p12_linear(const __nv_bfloat16* x, int ldx, const k31_p12_mat* w, int M, void* out, int ld_out, int out_f32,
                              cudaStream_t stream)
{
    if (!x || !out || !p12_mat_ok(w)) return K31_ERR_ARG;
    if (M < 1 || M > K31_P12_MAXM || (ldx & 7) || ldx < w->k || ld_out < w->n) return K31_ERR_ARG;
    if (((uintptr_t)x & 15) || ((uintptr_t)out & (out_f32 ? 3 : 1))) return K31_ERR_ARG;
    p12_args a;
    a.x = x; a.ldx = ldx; a.M = M; a.k = w->k; a.n = w->n;
    a.data = w->data; a.base = w->base; a.exc_ptr = w->exc_ptr; a.exc = w->exc;
    a.out = out; a.ld = ld_out; a.f32 = out_f32 ? 1 : 0;
    int R = k31_p12_rows_per_warp;
    // measured on GB10: 4 rows a warp win for long rows of many-row matrices
    // (q/k/v/g [1536,7168] at every M, the shared gate / up [768,7168] from M = 4); 1 row a warp for short rows
    // (o [7168,1536], shared down [7168,768], latent up [896,3584]) and few rows (latent down [448,7168]). The
    // bits do not depend on it.
    if (R != 1 && R != 4) R = (w->k >= 4096 && (w->n >= 1024 || (w->n >= 768 && M >= 4))) ? 4 : 1;
    int ct = w->k;                                            // tile columns: all of x if it fits, else two half tiles
    if ((size_t)M * ct > P12_TILE) ct = (P12_TILE / 2 / M) / K31_P12_CHUNK * K31_P12_CHUNK;
    a.ct = ct;
    const int warps = (w->n + R - 1) / R;
    int WB = k31_p12_warps > 0 ? k31_p12_warps : (warps + 47) / 48;
    if (WB > P12_MAXW) WB = P12_MAXW;
    if (WB < 1) WB = 1;
    const int grid = (warps + WB - 1) / WB;
    const size_t smem = (size_t)(ct < w->k ? 2 : 1) * M * ct * sizeof(__nv_bfloat16) + 16;
    if (!p12_smem_set) { const int ir = k31_p12_init(); if (ir != K31_OK) return ir; }
    if (R == 1) p12_kernel_r1<<<grid, 32 * WB, smem, stream>>>(a);
    else p12_kernel_r4<<<grid, 32 * WB, smem, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_p12_unpack(const k31_p12_mat* w, __nv_bfloat16* dst, int ld, cudaStream_t stream)
{
    if (!dst || !p12_mat_ok(w) || ld < w->k || (ld & 7) || ((uintptr_t)dst & 15)) return K31_ERR_ARG;
    const int nchunk = w->k / K31_P12_CHUNK;
    const long long jobs = (long long)w->n * nchunk;
    p12_k_unpack<<<(unsigned)((jobs + 7) / 8), 256, 0, stream>>>(w->data, w->base, w->n, nchunk, dst, ld);
    K31_CUDA(cudaGetLastError());
    if (w->n_exc) {
        p12_k_patch<<<(unsigned)((w->n + 255) / 256), 256, 0, stream>>>(w->exc_ptr, w->exc, w->n, dst, ld);
        K31_CUDA(cudaGetLastError());
    }
    return K31_OK;
}
