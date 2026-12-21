// dsa.cu: DSA indexer kernels of the long-context phase (GB10, sm_121a). Exact math, layouts, timings: README.md.
//   K1 k31_dsa_key_append   x -> index keys (128 e4m3 codes + fp32 scale per position) appended to the key cache
//      k31_dsa_key_store    the same epilogue for a caller-made a = bf16(wk . x) (prefill chunks, any M)
//   K2 k31_dsa_query        q_lora (+ gates or x) -> per-row FP8 query (32 heads x 128 codes) + gate weights
//      k31_dsa_query_quant  the same epilogue for a caller-made u = bf16(wq_b . q_lora) (any M)
//   K3 k31_dsa_select       scores of all visible positions (FP8 mma) and the exact top-2048 per row
//                           (4 launches: scores, level-1 histogram, candidates + threshold, emit)
//   DCP (dsa_dcp.h)         the same keys stored into a member's page shard (k31_dsa_key_store_dcp / _append_dcp),
//                           the local top-2048 of a member (k31_dsa_select_local: the K3 kernels on local indices),
//                           the exact merge of the members' lists (k31_dsa_select_merge) and the per-member filter of
//                           a selection (k31_dsa_sel_local)
// Every result is a deterministic function of the inputs with a fixed operation order (README "Exact arithmetic");
// a row's key / query / scores / selection do not depend on M or on the other rows of the call.
#include "k31.h"
#include "dsa_dcp.h"
#include <cuda_pipeline.h>
#include <string.h>

#define DSA_H     K31_H                       // 7168
#define DSA_HD    K31_DSA_HD                  // 128 index dims
#define DSA_NHD   K31_DSA_HEADS               // 32 index heads
#define DSA_TOPK  K31_DSA_TOPK                // 2048
#define DSA_PGB   K31_DSA_PAGE_BYTES          // 8448 = 64 x 128 codes + 64 x 4 scale bytes
#define DSA_QB    K31_DSA_Q_BYTES             // 4224 = 4096 query code bytes + 32 fp32 weights
#define DSA_FULL  0xffffffffu

// workspace layout (bytes): a [16][128] bf16 | gates [16][32] bf16 | u [16][4096] bf16 | scores [M][Cs] fp32 |
//   candidates [M][Cs] (key, position) | per-row selection state [M][DSA_META] u32
#define DSA_WS_A   0
#define DSA_WS_G   4096
#define DSA_WS_U   8192
#define DSA_WS_SC  K31_DSA_WS_SCORES          // 139264
#ifndef DSA_SB
#define DSA_SB     32                         // selection blocks per row (8 .. 32; tests build a variant with 8)
#endif
#define DSA_META   (4096 + 2 * DSA_SB + 16)   // u32 per row: level-1 histogram, gt count / output offset per block, control
#define DSA_M_GTC  4096
#define DSA_M_OFF  (4096 + DSA_SB)
#define DSA_M_CTL  (4096 + 2 * DSA_SB)        // [0] hist blocks done, [1] cand blocks done, [2] candidates, [3] b0, [4] n0, [5] T, [6] Pt

// Test builds only (make dsa-run-var): -DDSA_TEST_DELAY=n makes the warps of a block arrive staggered at every
// point where they write memory that other threads of the launch read (warp w is n * w iterations late; n < 0: the
// order reversed), so a missing barrier shows as a wrong result; -DDSA_TEST_DROP_BARRIER removes the one-block
// barrier of dsa_cand_kernel on purpose (checks (G) / (H) of test_dsa must then fail).
#ifdef DSA_TEST_DELAY
__device__ unsigned dsa_test_sink;                               // written so that the delay loop is not removed
static __device__ __noinline__ void dsa_test_delay(int n)
{
    unsigned x = threadIdx.x + 1u;
    for (int i = 0; i < n; i++) x = x * 1664525u + 1013904223u;
    if (n > 0) dsa_test_sink = x;
}
#define DSA_STAGGER dsa_test_delay((DSA_TEST_DELAY) > 0 ? (int)(threadIdx.x >> 5) * (DSA_TEST_DELAY) \
                                                        : max(0, 15 - (int)(threadIdx.x >> 5)) * -(DSA_TEST_DELAY));
#else
#define DSA_STAGGER
#endif

static __device__ __forceinline__ float dsa_bf(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ float dsa_rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// DCP page shards (README "DCP"): D = 2^ld members, page P = p / 64 is owned by member P % D, stored at local page P / D.
// D = 1 (ld = 0, own = 0) is the plain cache: local index = position.
// Number of positions in 0 .. min(p, cap - 1) that member `own` owns (D = 1: min(p + 1, cap), 0 if p < 0).
static __device__ __forceinline__ int dsa_nloc(int p, int cap, int ld, int own)
{
    p = min(p, cap - 1);
    if (p < 0) return 0;
    const int P = p >> 6, nf = P > own ? (P - own + (1 << ld) - 1) >> ld : 0;
    return (nf << 6) + ((P & ((1 << ld) - 1)) == own ? (p & 63) + 1 : 0);
}
// global position of local index l of member own
static __device__ __forceinline__ int dsa_lglob(int l, int ld, int own) { return ((((l >> 6) << ld) + own) << 6) | (l & 63); }

static __device__ __forceinline__ float dsa_warp_sum(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(DSA_FULL, x, o);
    return x;
}
static __device__ __forceinline__ float dsa_warp_max(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(DSA_FULL, x, o));
    return x;
}

// 128-bit non-coherent load (weights and the key cache are not written by the kernel that reads them)
static __device__ __forceinline__ uint4 dsa_ld_nc(const void* p)
{
    uint4 v;
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void dsa_unpack8(uint4 w, float* x)
{
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}
static __device__ __forceinline__ void dsa_unpack4(uint2 w, float* x)
{
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
}

// four fp32 -> four e4m3 codes (round to nearest even, saturating at +-448); byte i = code of x[i]
static __device__ __forceinline__ uint32_t dsa_e4m3x4(float x0, float x1, float x2, float x3)
{
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// ================================================================================================ K1: index keys
// Key of one position from a = bf16(wk . x) [128]; one warp, lane l holds a[4l .. 4l+3] as fp32 in e[].
//   mean, var: FP32 sums (lane: 4 terms in order; then the xor-shuffle tree 16, 8, 4, 2, 1), biased variance
//   k = bf16(((a - mean) * rstd) * w + b), rstd = 1 / sqrt(var + 1e-5)      (LayerNorm with bias, FP32)
//   scale = max(1e-4, max|k|) / 448 ; code = e4m3(k * (1 / scale))
// Stored at position pos of the page cache (skipped if pos is outside [0, Cmax)); DCP (ld > 0): only if member own
// owns the page, at local page (pos / 64) / D.
// pool cache (k31_dsa_set_pmap): logical local page -> physical page; NULL = identity
__device__ const int* g_dsa_pm = nullptr;
__device__ int* g_dsa_perr = nullptr;
__device__ int g_dsa_pz = 0;
static __device__ __forceinline__ int dsa_ppage(int lp) { const int* pm = g_dsa_pm; return pm ? __ldg(pm + lp) : lp; }
static __device__ __forceinline__ void dsa_key_finish(const float* e, float4 w, float4 b, uint8_t* cache, int pos,
                                                      int Cmax, int ld, int own, int lane)
{
    const float mean = dsa_warp_sum(((e[0] + e[1]) + e[2]) + e[3]) / (float)DSA_HD;
    float d[4], v = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) { d[i] = e[i] - mean; v = fmaf(d[i], d[i], v); }
    const float rstd = 1.0f / sqrtf(dsa_warp_sum(v) / (float)DSA_HD + K31_EPS);
    const float wv[4] = {w.x, w.y, w.z, w.w}, bv[4] = {b.x, b.y, b.z, b.w};
    float k[4], am = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        k[i] = dsa_rbf(__fadd_rn(__fmul_rn(__fmul_rn(d[i], rstd), wv[i]), bv[i]));
        am = fmaxf(am, fabsf(k[i]));
    }
    const float scale = fmaxf(1e-4f, dsa_warp_max(am)) / 448.0f, inv = 1.0f / scale;
    const uint32_t code = dsa_e4m3x4(__fmul_rn(k[0], inv), __fmul_rn(k[1], inv), __fmul_rn(k[2], inv), __fmul_rn(k[3], inv));
    if (pos >= 0 && pos < Cmax && ((pos >> 6) & ((1 << ld) - 1)) == own) {
        const int pp = dsa_ppage((pos >> 6) >> ld);
        if (g_dsa_pm && (pp < 0 || pp >= g_dsa_pz)) {      // the zero page or no page: refused
            if (lane == 0 && g_dsa_perr) atomicOr(g_dsa_perr, 1);
            return;
        }
        uint8_t* pg = cache + (size_t)pp * DSA_PGB;
        *reinterpret_cast<uint32_t*>(pg + (pos & 63) * DSA_HD + 4 * lane) = code;
        if (lane == 0) *reinterpret_cast<float*>(pg + 64 * DSA_HD + (pos & 63) * 4) = scale;
    }
}

// Key projection + epilogue in one launch. A block owns 4 weight rows (of wk, then of weights_proj when the gates
// are wanted); each row is streamed by 4 warps, one per column quarter (7 chunks of 256 columns = 3.5 KB each), so a
// decode call is 7 load rounds with 0.3 MB in flight instead of 28. x is staged in shared memory, 4 rows at a
// time (M > 4: the weights are streamed once per group of 4 rows; the later passes come from the L2).
//   a[m][row] = bf16((p0 + p1) + (p2 + p3)), p = column-quarter sums: per lane the columns in ascending order
//   (one FMA chain), then the lane tree 16, 8, 4, 2, 1.
// The block that finishes last (atomic counter) turns a[M][128] into keys: warp m = row m.
#define DSA_KB_ROWS  4
#define DSA_KB_PARTS 4
#define DSA_KB_NT    (32 * DSA_KB_ROWS * DSA_KB_PARTS)          // 512
#define DSA_KB_CH    (DSA_H / 256 / DSA_KB_PARTS)               // 7 chunks per quarter
#define DSA_KB_MG    4                                           // x rows per pass
#define DSA_KB_X8    (DSA_H / 8)                                 // uint4 per x row
#define DSA_KB_SMEM  (DSA_KB_MG * DSA_KB_X8 * 16 + DSA_KB_ROWS * DSA_KB_PARTS * DSA_KB_MG * 4 + 16)

typedef struct {
    const __nv_bfloat16* x;
    const __nv_bfloat16 *wk, *wg;              // wg = NULL: keys only
    const float *kn_w, *kn_b;
    __nv_bfloat16 *a, *gates;                  // a: scratch [16][128]; gates [M][32]
    uint8_t* cache;
    const int* d_pos;
    int* d_sync;
    int ldx, M, Cmax;
    int row0, keys;                            // first weight row of the grid (0, or 128: gates only), run the key epilogue
    int ld, own;                               // DCP: D = 2^ld, member own (0, 0: plain cache)
} dsa_key_args;

__global__ void __launch_bounds__(DSA_KB_NT, 1) dsa_key_kernel(dsa_key_args a)
{
    extern __shared__ __align__(16) uint4 dsa_sx[];              // [4][896] x rows, [4][4][4] partial sums, flag
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = warp / DSA_KB_PARTS, part = warp % DSA_KB_PARTS;
    const int row = a.row0 + blockIdx.x * DSA_KB_ROWS + r;       // 0..127: wk, 128..159: weights_proj
    float* spart = reinterpret_cast<float*>(dsa_sx + DSA_KB_MG * DSA_KB_X8);
    int* sflag = reinterpret_cast<int*>(spart + DSA_KB_ROWS * DSA_KB_PARTS * DSA_KB_MG);
    const __nv_bfloat16* wrow = (row < DSA_HD ? a.wk + (size_t)row * DSA_H : a.wg + (size_t)(row - DSA_HD) * DSA_H)
                                + part * DSA_KB_CH * 256 + lane * 8;

    for (int mg = 0; mg < a.M; mg += DSA_KB_MG) {
        const int nm = min(DSA_KB_MG, a.M - mg);
        for (int u = tid; u < nm * DSA_KB_X8; u += DSA_KB_NT) {
            const int m = u / DSA_KB_X8, e = u % DSA_KB_X8;
            __pipeline_memcpy_async(dsa_sx + m * DSA_KB_X8 + e, a.x + (size_t)(mg + m) * a.ldx + e * 8, 16);
        }
        __pipeline_commit();
        uint4 wn = dsa_ld_nc(wrow);                              // first chunk, issued before the wait
        __pipeline_wait_prior(0);
        __syncthreads();
        float acc[DSA_KB_MG];
#pragma unroll
        for (int g = 0; g < DSA_KB_MG; g++) acc[g] = 0.0f;
#pragma unroll 1
        for (int c = 0; c < DSA_KB_CH; c++) {
            float w[8], xv[DSA_KB_MG][8];
            dsa_unpack8(wn, w);
            if (c + 1 < DSA_KB_CH) wn = dsa_ld_nc(wrow + (c + 1) * 256);
            const uint4* xt = dsa_sx + (part * DSA_KB_CH + c) * 32 + lane;
#pragma unroll
            for (int g = 0; g < DSA_KB_MG; g++) dsa_unpack8(xt[g * DSA_KB_X8], xv[g]);   // rows >= nm: unused sums
#pragma unroll
            for (int e = 0; e < 8; e++) {
#pragma unroll
                for (int g = 0; g < DSA_KB_MG; g++) acc[g] = fmaf(xv[g][e], w[e], acc[g]);
            }
        }
        DSA_STAGGER
#pragma unroll
        for (int g = 0; g < DSA_KB_MG; g++) {
            const float v = dsa_warp_sum(acc[g]);
            if (lane == 0) spart[(r * DSA_KB_PARTS + part) * DSA_KB_MG + g] = v;
        }
        __syncthreads();
        DSA_STAGGER
        if (part == 0 && lane < nm) {                            // lane g writes row m = mg + g
            const float* q = spart + r * DSA_KB_PARTS * DSA_KB_MG + lane;
            const __nv_bfloat16 val = __float2bfloat16_rn((q[0] + q[DSA_KB_MG]) + (q[2 * DSA_KB_MG] + q[3 * DSA_KB_MG]));
            if (row < DSA_HD) a.a[(mg + lane) * DSA_HD + row] = val;
            else a.gates[(size_t)(mg + lane) * DSA_NHD + row - DSA_HD] = val;
        }
        __syncthreads();                                         // partials and the x rows are reused by the next pass
    }

    if (!a.keys) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int done = atomicAdd(a.d_sync, 1);
        *sflag = done == (int)gridDim.x - 1;
        if (*sflag) atomicExch(a.d_sync, 0);
    }
    __syncthreads();
    if (*sflag && warp < a.M) {
        float e[4];
        dsa_unpack4(*reinterpret_cast<const uint2*>(a.a + warp * DSA_HD + 4 * lane), e);
        const float4 w4 = reinterpret_cast<const float4*>(a.kn_w)[lane], b4 = reinterpret_cast<const float4*>(a.kn_b)[lane];
        const int pos = *a.d_pos + warp;
        dsa_key_finish(e, w4, b4, a.cache, pos, a.Cmax, a.ld, a.own, lane);
    }
}

// The epilogue alone: a [M][lda] bf16 made by the caller (prefill: cuBLAS GEMM). One warp per row, any M.
__global__ void __launch_bounds__(256) dsa_key_store_kernel(const __nv_bfloat16* a, int lda, int M, const float* kn_w,
                                                            const float* kn_b, uint8_t* cache, const int* d_pos, int Cmax,
                                                            int ld, int own, const int* d_blk)
{
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M) return;
    if (d_blk) {                                                 // block descriptor: rows r0 .. r0 + n - 1 of a
        if (m >= d_blk[1]) return;
        a += (size_t)d_blk[0] * lda;
    }
    float e[4];
    dsa_unpack4(*reinterpret_cast<const uint2*>(a + (size_t)m * lda + 4 * lane), e);
    const float4 w4 = reinterpret_cast<const float4*>(kn_w)[lane], b4 = reinterpret_cast<const float4*>(kn_b)[lane];
    dsa_key_finish(e, w4, b4, cache, *d_pos + m, Cmax, ld, own, lane);
}

// ================================================================================================ K2: query
// u [M][4096] bf16 (head h = columns 128h ..) and gates [M][32] bf16 -> qbuf row (4224 bytes):
//   s_q[h] = smallest power of two >= max(1e-4, max|u_h|) * (1/448)       (exact: the fp32 product, then its
//            binade ceiling)
//   Q[h][d] = e4m3(u_h[d] / s_q[h])                                        (division by a power of two: exact)
//   w[h] = fp32(bf16(gate[h] * 32^-0.5)) * s_q[h] * 128^-0.5              (two fp32 products, left to right)
// qbuf row: Q [32][128] code bytes in natural order, then the 32 weights in the order the score kernel's lanes read
// them: slot 8 t + 2 hg + u holds the weight of head 8 hg + 2 t + u (t < 4, hg < 4, u < 2).
// One block per row, one warp per head, lane l owns dims 4l .. 4l+3.
__global__ void __launch_bounds__(1024, 1) dsa_qquant_kernel(const __nv_bfloat16* u, int ldu, const __nv_bfloat16* gates,
                                                             int ldg, uint8_t* qbuf)
{
    const int m = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float e[4];
    dsa_unpack4(*reinterpret_cast<const uint2*>(u + (size_t)m * ldu + h * DSA_HD + 4 * lane), e);
    const float gate = lane == 0 ? dsa_bf(gates[(size_t)m * ldg + h]) : 0.0f;
    const float am = dsa_warp_max(fmaxf(fmaxf(fabsf(e[0]), fabsf(e[1])), fmaxf(fabsf(e[2]), fabsf(e[3]))));
    uint32_t tb = __float_as_uint(__fmul_rn(fmaxf(am, 1e-4f), 1.0f / 448.0f));
    if (tb & 0x007fffffu) tb = (tb & 0x7f800000u) + 0x00800000u;
    const float sq = __uint_as_float(tb), inv = 1.0f / sq;
    const uint32_t code = dsa_e4m3x4(__fmul_rn(e[0], inv), __fmul_rn(e[1], inv), __fmul_rn(e[2], inv), __fmul_rn(e[3], inv));
    uint8_t* q = qbuf + (size_t)m * DSA_QB;
    *reinterpret_cast<uint32_t*>(q + h * DSA_HD + 4 * lane) = code;
    if (lane == 0) {
        const float gs = dsa_rbf(__fmul_rn(gate, (float)0.17677669529663687));
        *reinterpret_cast<float*>(q + 4096 + 4 * (8 * ((h & 7) >> 1) + 2 * (h >> 3) + (h & 1))) =
            __fmul_rn(__fmul_rn(gs, sq), (float)0.08838834764831845);
    }
}

// ================================================================================================ K3: scores
// score[m][j] = (sum_h w[m][h] * relu(<Q[m][h], K[j]>)) * s_k[j] for every key j <= pos0 + M - 1 (rows that see more
// than 2048 positions only). A fixed grid of DSA_SC_NB x DSA_SC_WB warps; warp i owns a contiguous range of 16-key
// groups (computed from the position in device memory), so every warp streams sequentially through the key pages.
// FP8 mma m16n8k32 with A = 16 keys (rows), B = 8 heads (columns): lane (g, t) (g = lane / 4, t = lane % 4) holds
//   A: the code bytes of dims 32 t .. 32 t + 31 of keys g and g + 8 (4 non-coherent 16-byte loads per group),
//   B: the same 32 dims of head 8 hg + g for the head group hg (2 shared-memory loads per row and head group),
//   C: <key g, head 8 hg + 2t>, <key g, 8 hg + 2t + 1>, <key g + 8, 8 hg + 2t>, <key g + 8, 8 hg + 2t + 1>.
//   <Q[h], K[j]>: four mma steps with C carried through; step c covers the dims with (d % 32) / 8 == c (the lane's
//   words 2c and 2c + 1). The four head groups are four independent chains, issued interleaved.
//   head sum per lane and key: p = w * relu(d) for head 2t, then seven FMAs in the order 2t + 1, 8 + 2t, 9 + 2t,
//   16 + 2t, 17 + 2t, 24 + 2t, 25 + 2t; then the lane tree over t (xor 1, xor 2); score = p * s_k.
// The mma itself is ~15% of the kernel; relu + FMA (one instruction per 32 (head, key) pairs) and the operand loads
// are the rest, so the layout is chosen for few instructions per (row, 16 keys): 16 mma, 10 shared-memory loads,
// 32 relu / FMA, 8 for the tree, 4 for scale and store.
// The kernel also zeroes the per-row selection state of this call (histograms, counters).
// DCP (k31_dsa_select_local): the cache is a member's shard and key j is its local index j (the keys of positions
// beyond the last row's are scored but never read); rows that see <= 2048 positions globally are not scored.
#define DSA_SC_NB 48
#ifndef DSA_SC_WB
#define DSA_SC_WB 8
#endif

typedef struct {
    const uint8_t* qbuf;
    const uint8_t* cache;
    const int* d_pos;
    float* scores;                             // [M][Cs]
    uint4* meta;                               // [M][DSA_META] u32
    int M, Cs;                                 // Cs: row stride = (local) capacity rounded up to 64
    int Cg, ld, own;                           // global capacity rounded up to 64; DCP member (0, 0: plain cache)
    const int* d_blk;                          // block descriptor {r0, n} (k31_dsa_select_local_blk) or NULL
} dsa_score_args;

static __device__ __forceinline__ void dsa_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// the lane's operands of one 16-key group: dims 32t .. 32t+31 of keys g (ka) and g + 8 (kb), and the two key scales
typedef struct { uint4 ka0, ka1, kb0, kb1; float sa, sb; } dsa_kgroup;
static __device__ __forceinline__ dsa_kgroup dsa_kgroup_load(const uint8_t* cache, int gi, int g, int t)
{
    const uint8_t* pg = cache + (size_t)dsa_ppage(gi >> 2) * DSA_PGB;     // 4 groups per page (pool: through the table)
    const int slot = (gi & 3) * 16 + g;
    const uint8_t* kp = pg + slot * DSA_HD + 32 * t;
    dsa_kgroup k;
    k.ka0 = dsa_ld_nc(kp); k.ka1 = dsa_ld_nc(kp + 16);
    k.kb0 = dsa_ld_nc(kp + 8 * DSA_HD); k.kb1 = dsa_ld_nc(kp + 8 * DSA_HD + 16);
    const float* sp = reinterpret_cast<const float*>(pg + 64 * DSA_HD) + slot;
    k.sa = sp[0]; k.sb = sp[8];
    return k;
}

__global__ void __launch_bounds__(32 * DSA_SC_WB) dsa_score_kernel(dsa_score_args a)
{
    extern __shared__ __align__(16) uint4 dsa_sq[];              // [M][264]: the qbuf rows
    // blockIdx.y = the 16-row group of a batch (k31_dsa_select_local_batch; 0 for <= 16 rows): its rows,
    // queries, scores and meta; d_pos[group] = the position of its first row
    const int grp = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    int M = min(16, a.M - 16 * grp);
    if (a.d_blk) {                                               // block descriptor (one group): its n rows
        M = min(M, a.d_blk[1]);
        if (M < 1) return;
        a.qbuf += (size_t)a.d_blk[0] * DSA_QB;
    }
    a.qbuf += (size_t)grp * 16 * DSA_QB; a.scores += (size_t)grp * 16 * a.Cs; a.meta += (size_t)grp * 16 * (DSA_META / 4);
    const int pos0 = a.d_pos[grp], Ng = min(pos0 + M, a.Cg);
    if (Ng <= DSA_TOPK) return;                                  // no row sees more than 2048 positions
    const int N = dsa_nloc(Ng - 1, a.Cg, a.ld, a.own);           // keys (local indices) of the last row; D = 1: Ng
    if (N > a.Cs) __trap();                                      // a batch's row stride (sized on the host) too small
    for (int u = blockIdx.x * blockDim.x + tid; u < M * (DSA_META / 4); u += gridDim.x * blockDim.x) a.meta[u] = make_uint4(0, 0, 0, 0);
    for (int u = tid; u < M * (DSA_QB / 16); u += blockDim.x) __pipeline_memcpy_async(dsa_sq + u, a.qbuf + (size_t)u * 16, 16);
    __pipeline_commit();
    const int G = (N + 15) >> 4, NW = gridDim.x * DSA_SC_WB, wi = blockIdx.x * DSA_SC_WB + warp;
    const int g0 = (int)((long long)wi * G / NW), g1 = (int)((long long)(wi + 1) * G / NW);
    dsa_kgroup kn;
    if (g0 < g1) kn = dsa_kgroup_load(a.cache, g0, g, t);
    __pipeline_wait_prior(0);
    __syncthreads();
    const int m0 = max(0, DSA_TOPK - pos0);                      // rows below see <= 2048 positions
#pragma unroll 1
    for (int gi = g0; gi < g1; gi++) {
        const dsa_kgroup k = kn;
        if (gi + 1 < g1) kn = dsa_kgroup_load(a.cache, gi + 1, g, t);
        const uint32_t ka[8] = {k.ka0.x, k.ka0.y, k.ka0.z, k.ka0.w, k.ka1.x, k.ka1.y, k.ka1.z, k.ka1.w};
        const uint32_t kb[8] = {k.kb0.x, k.kb0.y, k.kb0.z, k.kb0.w, k.kb1.x, k.kb1.y, k.kb1.z, k.kb1.w};
#pragma unroll 1
        for (int m = m0; m < M; m++) {
            const uint4* q = dsa_sq + m * (DSA_QB / 16);
            uint32_t qw[4][8];
#pragma unroll
            for (int hg = 0; hg < 4; hg++) {
                const uint4 q0 = q[(8 * hg + g) * 8 + 2 * t], q1 = q[(8 * hg + g) * 8 + 2 * t + 1];
                qw[hg][0] = q0.x; qw[hg][1] = q0.y; qw[hg][2] = q0.z; qw[hg][3] = q0.w;
                qw[hg][4] = q1.x; qw[hg][5] = q1.y; qw[hg][6] = q1.z; qw[hg][7] = q1.w;
            }
            const float4 wa = reinterpret_cast<const float4*>(q)[256 + 2 * t], wb = reinterpret_cast<const float4*>(q)[256 + 2 * t + 1];
            const float w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            float c[4][4];
#pragma unroll
            for (int hg = 0; hg < 4; hg++) {
#pragma unroll
                for (int i = 0; i < 4; i++) c[hg][i] = 0.0f;
            }
#pragma unroll
            for (int st = 0; st < 4; st++) {
#pragma unroll
                for (int hg = 0; hg < 4; hg++)
                    dsa_mma(c[hg], ka[2 * st], kb[2 * st], ka[2 * st + 1], kb[2 * st + 1], qw[hg][2 * st], qw[hg][2 * st + 1]);
            }
            float pa = __fmul_rn(w[0], fmaxf(c[0][0], 0.0f)), pb = __fmul_rn(w[0], fmaxf(c[0][2], 0.0f));
            pa = fmaf(w[1], fmaxf(c[0][1], 0.0f), pa); pb = fmaf(w[1], fmaxf(c[0][3], 0.0f), pb);
#pragma unroll
            for (int hg = 1; hg < 4; hg++) {
                pa = fmaf(w[2 * hg], fmaxf(c[hg][0], 0.0f), pa); pb = fmaf(w[2 * hg], fmaxf(c[hg][2], 0.0f), pb);
                pa = fmaf(w[2 * hg + 1], fmaxf(c[hg][1], 0.0f), pa); pb = fmaf(w[2 * hg + 1], fmaxf(c[hg][3], 0.0f), pb);
            }
            pa += __shfl_xor_sync(DSA_FULL, pa, 1); pb += __shfl_xor_sync(DSA_FULL, pb, 1);
            pa += __shfl_xor_sync(DSA_FULL, pa, 2); pb += __shfl_xor_sync(DSA_FULL, pb, 2);
            if (t == 0) {
                float* srow = a.scores + (size_t)m * a.Cs + gi * 16 + g;
                srow[0] = __fmul_rn(pa, k.sa); srow[8] = __fmul_rn(pb, k.sb);
            }
        }
    }
}

// ================================================================================================ K3: selection
// Exact top-2048 of score[m][0 .. Nm-1] (Nm = position + 1) under "score descending, then position ascending",
// written in ascending position order. key = dsa_key32(score): order-preserving 32-bit image. Three launches with
// grid (DSA_SB, M) x 256 threads. A row uses NB = min(32, ceil(Nm / 4096)) of its blocks; a block owns a contiguous
// slice of the row's scores, a thread a contiguous run of it in chunks of 16 (the first chunk stays in registers, so
// rows up to 131072 positions are read once per kernel).
//   dsa_hist_kernel: block-local histogram of key bits 31..20 (shared-memory atomics), non-empty bins added to the
//     row's histogram in global memory; the block that finishes last (atomic counter) finds the bin b0 that holds the
//     2048-th largest key and how many elements of that bin are needed (n0).
//   dsa_cand_kernel: every block counts the elements of its slice above b0 and appends those inside b0 (key, position)
//     to the row's candidate list. The block that finishes last resolves the rest on the candidates alone: two more
//     histogram levels (bits 19..8, 7..0) give the threshold key T and the number of elements equal to T that are still
//     needed; if there are more of them, two histogram levels over their positions give the largest admitted position
//     Pt; then the selected count of every block and its output offset.
//   dsa_emit_kernel: element j is selected iff key > T, or key == T and j <= Pt; every block writes its selected
//     positions in order from its offset. Rows with Nm <= 2048 get 0 .. Nm-1 and -1 padding.
// The candidate list order depends on which block comes first, the results do not (histograms only).
typedef struct {
    const float* scores;                       // [M][Cs]
    uint2* cand;                               // [M][Cs] (key, position)
    uint32_t* meta;                            // [M][DSA_META]
    const int* d_pos;
    int32_t* sel;                              // k31_dsa_select: sel; local: cand_pos (global positions)
    int32_t* count;                            // count; local: cand_count
    uint32_t* ckey;                            // local: cand_key
    int Cs, Cmax;                              // Cs: (local) row stride, Cmax: the global capacity
    int ld, own;                               // DCP member (0, 0: plain cache); a row's Nm = its owned positions
    // output rows of a batch: row r goes to row (orow0 + r) of a member-major layout, orows rows a member,
    // member k's rows at sel / ckey + k * ostr, count + k * cstr (single call: orow0 = 0, orows = 1 << 30)
    int orow0, orows;
    long long ostr, cstr;
    // block descriptor {r0, n} (k31_dsa_select_local_blk) or NULL: rows n .. of the launch do nothing, the
    // output rows start at r0 (orow0 += r0)
    const int* d_blk;
    const k31_tree_dev* d_tree;                // optional SpecTree topology (M <= 16)
} dsa_sel_args;
// element offset of row m's output: member (orow0 + m) / orows at k * str, row (orow0 + m) % orows of width w in it
static __device__ __forceinline__ long long dsa_orow(const dsa_sel_args& a, int m, long long str, int w)
{
    const int rg = a.orow0 + m;
    return (long long)(rg / a.orows) * str + (long long)(rg % a.orows) * w;
}
// the position of row m of a call: d_pos[group] + row in group (= *d_pos + m for <= 16 rows)
#define DSA_ROWPOS(a, m) ((a).d_pos[(m) >> 4] + ((m) & 15))

static __device__ __forceinline__ bool dsa_tree_vis(int gp, int pos0, uint16_t anc)
{
    if (gp < pos0) return true;
    const int d = gp - pos0;
    return d < 16 && ((anc >> d) & 1u) != 0u;
}
static __device__ __forceinline__ int dsa_tree_nvis_glob(int pos0, int Cmax, uint16_t anc, uint32_t* vbits_out)
{
    const int p0 = min(max(pos0, 0), Cmax);
    uint32_t vb = 0u;
    if (pos0 >= 0 && pos0 < Cmax) {
        const int rem = Cmax - pos0;
        vb = rem >= 16 ? (uint32_t)anc : ((uint32_t)anc & ((1u << rem) - 1u));
    }
    if (vbits_out) *vbits_out = vb;
    return p0 + __popc(vb);
}
static __device__ __forceinline__ int dsa_tree_nvis_loc(int Nm, int pos0, int Cmax, int ld, int own, uint16_t anc)
{
    if (ld == 0) return dsa_tree_nvis_glob(pos0, Cmax, anc, 0);
    int drop = 0;
    for (int d = 0; d < 16; d++) {
        const int gp = pos0 + d;
        if (gp >= 0 && gp < Cmax && ((gp >> 6) & ((1 << ld) - 1)) == own) {
            const int li = (((gp >> 6) >> ld) << 6) | (gp & 63);
            if (li < Nm && !((anc >> d) & 1u)) drop++;
        }
    }
    return Nm - drop;
}
static __device__ __forceinline__ int32_t dsa_tree_dense_pos(int j, int pos0, int Cmax, uint32_t vbits)
{
    const int p0 = min(max(pos0, 0), Cmax);
    if (j < p0) return j;
    int k = j - p0;
    uint32_t m2 = vbits;
    while (k > 0 && m2) { m2 &= (m2 - 1u); k--; }
    return m2 ? (pos0 + (__ffs(m2) - 1)) : -1;
}

// order-preserving 32-bit image of a score (-0 counts as +0): a larger score has a larger key
static __device__ __forceinline__ uint32_t dsa_key32(float s)
{
    uint32_t b = __float_as_uint(s);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// The bin of hist[4096] (shared memory) that holds the need-th largest element, bins counted from the top:
// res[0] = bin, res[1] = need - (number of elements in higher bins). 256 threads, thread i owns bins 16i .. 16i+15.
// The caller synchronizes between the last write to hist and the call; res is valid for every thread on return.
static __device__ __forceinline__ void dsa_find(const uint32_t* hist, uint32_t need, uint32_t* wt, uint32_t* res)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint32_t hb[16], cnt = 0u;
#pragma unroll
    for (int b = 0; b < 16; b++) { hb[b] = hist[16 * tid + b]; cnt += hb[b]; }
    DSA_STAGGER
    uint32_t suf = cnt;                                          // inclusive suffix sum over the lanes of the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(DSA_FULL, suf, o);
        if (lane + o < 32) suf += y;
    }
    if (lane == 0) wt[warp] = suf;
    if (tid == 0) { res[0] = 0u; res[1] = 0u; }                  // the result if no bin qualifies (need = 0 or > total)
    __syncthreads();
    uint32_t above = suf - cnt;
    for (int w2 = warp + 1; w2 < 8; w2++) above += wt[w2];
    if (above < need && above + cnt >= need) {                   // exactly one thread
#pragma unroll
        for (int b = 15; b >= 0; b--) {
            if (above < need && above + hb[b] >= need) { res[0] = 16u * tid + b; res[1] = need - above; }
            above += hb[b];
        }
    }
    __syncthreads();
}

// exclusive prefix sum of x over the 256 threads of the block (ascending thread index), *totx = its block total,
// *toty = the block total of y. wt[16]: the caller synchronizes before wt is written again.
static __device__ __forceinline__ uint32_t dsa_prefix(uint32_t x, uint32_t y, uint32_t* wt, uint32_t* totx, uint32_t* toty)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    DSA_STAGGER
    uint32_t p = x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t z = __shfl_up_sync(DSA_FULL, p, o);
        if (lane >= o) p += z;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) y += __shfl_xor_sync(DSA_FULL, y, o);
    if (lane == 31) { wt[warp] = p; wt[8 + warp] = y; }
    __syncthreads();
    uint32_t before = p - x, tx = 0u, ty = 0u;
#pragma unroll
    for (int w2 = 0; w2 < 8; w2++) { if (w2 < warp) before += wt[w2]; tx += wt[w2]; ty += wt[8 + w2]; }
    *totx = tx; *toty = ty;
    return before;
}

// keys of the 16 scores of the quads q .. q+3 of a row (4 loads, issued together); returns the mask of the elements
// that exist (quad < qend, position < Nm). Element e is position 4 q + e.
static __device__ __forceinline__ uint32_t dsa_chunk(const float4* sc, int q, int qend, int Q4, int Nm, uint32_t* key,
                                                     bool tr = false, int ld = 0, int own = 0, int pos0 = 0, uint16_t anc = 0)
{
    float4 v[4];
#pragma unroll
    for (int b = 0; b < 4; b++) v[b] = sc[min(q + b, Q4 - 1)];
    uint32_t valid = 0u;
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const float f[4] = {v[b].x, v[b].y, v[b].z, v[b].w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            key[4 * b + i] = dsa_key32(f[i]);
            const int idx = 4 * (q + b) + i;
            if (q + b < qend && idx < Nm) {
                if (!tr || dsa_tree_vis(ld ? dsa_lglob(idx, ld, own) : idx, pos0, anc))
                    valid |= 1u << (4 * b + i);
            }
        }
    }
    return valid;
}

#ifndef DSA_QMIN_LOG
#define DSA_QMIN_LOG 10                        // a block gets at least 2^DSA_QMIN_LOG float4 (4096 scores)
#endif
// the row of the block, its length Nm, and the block's / thread's part of it in float4 units
#define DSA_SLICE_SETUP                                                                                 \
    const int tid = threadIdx.x, blk = blockIdx.x, m = blockIdx.y;                                      \
    const int Nm = dsa_nloc(DSA_ROWPOS(a, m), a.Cmax, a.ld, a.own);  /* D = 1: min(pos + 1, Cmax) */   \
    const bool tr_ = a.d_tree && a.d_tree->active;                                                      \
    const int pos0_ = tr_ ? a.d_pos[0] : 0;                                                             \
    const uint16_t anc_ = tr_ ? a.d_tree->anc_mask[m] : 0u;                                             \
    uint32_t vbits_ = 0u;                                                                               \
    const int Nvis_g_ = tr_ ? dsa_tree_nvis_glob(pos0_, a.Cmax, anc_, &vbits_) : 0;                     \
    const int Nvis_ = tr_ ? dsa_tree_nvis_loc(Nm, pos0_, a.Cmax, a.ld, a.own, anc_) : Nm;               \
    const float4* sc = reinterpret_cast<const float4*>(a.scores + (size_t)m * a.Cs);                    \
    uint32_t* meta = a.meta + (size_t)m * DSA_META;                                                     \
    const int Q4 = (Nm + 3) >> 2, NB = min(DSA_SB, (Q4 + (1 << DSA_QMIN_LOG) - 1) >> DSA_QMIN_LOG);     \
    const int QS = (Q4 + NB - 1) / NB, QT = (QS + 255) / 256;                                           \
    const int bq0 = min(Q4, blk * QS), bq1 = min(Q4, bq0 + QS);                                         \
    const int tq0 = min(bq1, bq0 + tid * QT), tq1 = min(bq1, tq0 + QT);

__global__ void __launch_bounds__(256) dsa_hist_kernel(dsa_sel_args a)
{
    __shared__ __align__(16) uint32_t hist[4096];
    __shared__ uint32_t wt[8], res[2], sflag;
    if (a.d_blk && (int)blockIdx.y >= a.d_blk[1]) return;       // past the descriptor's rows
    DSA_SLICE_SETUP
    const int Nchk = (a.ld > 0) ? Nm : Nvis_;
    if (Nchk <= DSA_TOPK || blk >= NB) return;
    uint4* h4 = reinterpret_cast<uint4*>(hist) + 4 * tid;        // the thread's 16 bins
#pragma unroll
    for (int b = 0; b < 4; b++) h4[b] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    DSA_STAGGER
#pragma unroll 1
    for (int q = tq0; q < tq1; q += 4) {
        uint32_t key[16];
        const uint32_t v = dsa_chunk(sc, q, tq1, Q4, Nm, key, tr_, a.ld, a.own, pos0_, anc_);
#pragma unroll
        for (int e = 0; e < 16; e++) if ((v >> e) & 1u) atomicAdd(&hist[key[e] >> 20], 1u);   // key >> 20 < 4096
    }
    __syncthreads();                                             // every path: the histogram is complete below
    if (NB > 1) {
        uint32_t hb[16];
#pragma unroll
        for (int b = 0; b < 16; b++) hb[b] = hist[16 * tid + b];
        DSA_STAGGER
#pragma unroll
        for (int b = 0; b < 16; b++) if (hb[b]) atomicAdd(meta + 16 * tid + b, hb[b]);
        __threadfence();
        __syncthreads();
        if (tid == 0) sflag = atomicAdd(meta + DSA_M_CTL, 1u) == (uint32_t)(NB - 1);
        __syncthreads();
        if (!sflag) return;
        uint4 g4[4];                                             // the last block of the row: the complete histogram
#pragma unroll
        for (int b = 0; b < 4; b++) g4[b] = reinterpret_cast<const uint4*>(meta)[4 * tid + b];
#pragma unroll
        for (int b = 0; b < 4; b++) h4[b] = g4[b];
        __syncthreads();
    }
    const uint32_t need_k = (uint32_t)min(DSA_TOPK, Nvis_);
    dsa_find(hist, need_k, wt, res);
    if (tid == 0) { meta[DSA_M_CTL + 3] = res[0]; meta[DSA_M_CTL + 4] = res[1]; }
}

// BODY over every candidate (key, pos) of the row, by the 256 threads of the finalizing block: the first 4096 from
// registers (cv), the rest in batches of 8 loads
#define DSA_CAND_ALL(BODY)                                                                              \
    DSA_STAGGER                                                                                         \
    for (int b_ = 0; b_ < 8; b_++) {                                                                    \
        const uint32_t ip_ = (uint32_t)b_ * 256u + (uint32_t)tid;                                       \
        if (2u * ip_ < c0) { const uint32_t key = cv[b_].x, pos = cv[b_].y; BODY }                      \
        if (2u * ip_ + 1u < c0) { const uint32_t key = cv[b_].z, pos = cv[b_].w; BODY }                 \
    }                                                                                                   \
    for (uint32_t base_ = 2048u; 2u * base_ < c0; base_ += 2048u) {                                     \
        uint4 v_[8];                                                                                    \
        for (int b_ = 0; b_ < 8; b_++) v_[b_] = c4[min(base_ + (uint32_t)b_ * 256u + (uint32_t)tid, pmax)]; \
        for (int b_ = 0; b_ < 8; b_++) {                                                                \
            const uint32_t ip_ = base_ + (uint32_t)b_ * 256u + (uint32_t)tid;                           \
            if (2u * ip_ < c0) { const uint32_t key = v_[b_].x, pos = v_[b_].y; BODY }                  \
            if (2u * ip_ + 1u < c0) { const uint32_t key = v_[b_].z, pos = v_[b_].w; BODY }             \
        }                                                                                               \
    }

__global__ void __launch_bounds__(256) dsa_cand_kernel(dsa_sel_args a)
{
    __shared__ __align__(16) uint32_t hist[2 * 4096];           // two histograms of 4096 bins: hist and hist3
    __shared__ uint32_t wt[16], res[2], sflag[2], scnt[DSA_SB], sgtc[DSA_SB];
    uint32_t* const hist3 = hist + 4096;
    if (a.d_blk && (int)blockIdx.y >= a.d_blk[1]) return;       // past the descriptor's rows
    DSA_SLICE_SETUP
    const int Nchk = (a.ld > 0) ? Nm : Nvis_;
    if (Nchk <= DSA_TOPK || blk >= NB) return;
    const uint32_t b0 = meta[DSA_M_CTL + 3], n0 = meta[DSA_M_CTL + 4];
    uint32_t k0[16];
    const uint32_t v0 = dsa_chunk(sc, tq0, tq1, Q4, Nm, k0, tr_, a.ld, a.own, pos0_, anc_);     // the first chunk stays in registers
    uint4* h4 = reinterpret_cast<uint4*>(hist) + 4 * tid;        // the thread's 16 bins of hist; h4 + 1024: of hist3
    DSA_STAGGER
#pragma unroll
    for (int b = 0; b < 4; b++) { h4[b] = make_uint4(0, 0, 0, 0); h4[1024 + b] = make_uint4(0, 0, 0, 0); }
    if (tid < DSA_SB) scnt[tid] = 0u;
    uint32_t mc = 0u, cg = 0u;                                   // mask of the chunk's elements in bin b0, count above b0
#pragma unroll
    for (int e = 0; e < 16; e++) {
        const uint32_t bin = k0[e] >> 20, ok = (v0 >> e) & 1u;
        cg += ok & (uint32_t)(bin > b0); mc |= (ok & (uint32_t)(bin == b0)) << e;
    }
    uint32_t cc = (uint32_t)__popc(mc);
#pragma unroll 1
    for (int q = tq0 + 4; q < tq1; q += 4) {
        uint32_t key[16];
        const uint32_t v = dsa_chunk(sc, q, tq1, Q4, Nm, key, tr_, a.ld, a.own, pos0_, anc_);
#pragma unroll
        for (int e = 0; e < 16; e++) {
            const uint32_t bin = key[e] >> 20, ok = (v >> e) & 1u;
            cg += ok & (uint32_t)(bin > b0); cc += ok & (uint32_t)(bin == b0);
        }
    }
    uint32_t tot_c, tot_g;
    const uint32_t before = dsa_prefix(cc, cg, wt, &tot_c, &tot_g);
    if (tid == 0) {
        // this block's part of the candidate list starts after the candidates of the blocks that came before; the
        // start is clamped so that the list cannot be left whatever the counter holds (tot_c <= Nm <= Cs)
        sflag[0] = min(atomicAdd(meta + DSA_M_CTL + 2, tot_c), (uint32_t)a.Cs - tot_c);
        meta[DSA_M_GTC + blk] = tot_g;
    }
    __syncthreads();
    uint2* cand = a.cand + (size_t)m * a.Cs;
    uint32_t wr = sflag[0] + before;
    DSA_STAGGER
#pragma unroll
    for (int e = 0; e < 16; e++) if ((mc >> e) & 1u) cand[wr++] = make_uint2(k0[e], (uint32_t)(4 * tq0 + e));
#pragma unroll 1
    for (int q = tq0 + 4; q < tq1; q += 4) {
        uint32_t key[16];
        const uint32_t v = dsa_chunk(sc, q, tq1, Q4, Nm, key, tr_, a.ld, a.own, pos0_, anc_);
#pragma unroll
        for (int e = 0; e < 16; e++) if (((v >> e) & 1u) && (key[e] >> 20) == b0) cand[wr++] = make_uint2(key[e], (uint32_t)(4 * q + e));
    }
    // Barrier between the candidate writes above and their readers below, on every path. One block per row
    // (Nm <= 4096): the readers are the other threads of this block. Several blocks: the block that finishes last
    // reads the candidates of all of them, so every block makes its writes visible (fence) before it counts itself.
    // (Without it a thread reads a slot before its writer: a stale candidate of an earlier call.)
    if (NB > 1) __threadfence();
#ifndef DSA_TEST_DROP_BARRIER
    __syncthreads();
#else
    if (NB > 1) __syncthreads();
#endif
    if (NB > 1) {
        if (tid == 0) sflag[1] = atomicAdd(meta + DSA_M_CTL + 1, 1u) == (uint32_t)(NB - 1);
        __syncthreads();
        if (!sflag[1]) return;
    }

    // the last block of the row: exact threshold and tie cut on the candidates. Everything read from the workspace
    // here is used so that no index can leave its array and no loop is longer than the row: the candidate count is
    // clamped to Nm, candidate loads to the list, histogram indices are masked, block indices clamped.
    const uint4* c4 = reinterpret_cast<const uint4*>(cand);
    const uint32_t pmax = (uint32_t)(a.Cs / 2 - 1);
    const uint32_t c0 = min(meta[DSA_M_CTL + 2], (uint32_t)Nm);
    uint4 cv[8];                                                 // the thread's share of the first 4096 candidates
#pragma unroll
    for (int b = 0; b < 8; b++) cv[b] = c4[min((uint32_t)b * 256u + (uint32_t)tid, pmax)];
    if (tid < DSA_SB) sgtc[tid] = meta[DSA_M_GTC + tid];
    DSA_CAND_ALL({ (void)pos; atomicAdd(&hist[(key >> 8) & 0xfffu], 1u); })
    __syncthreads();
    dsa_find(hist, n0, wt, res);
    const uint32_t b1 = res[0], n1 = res[1];
    DSA_CAND_ALL({ (void)pos; if (((key >> 8) & 0xfffu) == b1) atomicAdd(&hist3[key & 0xffu], 1u); })
    __syncthreads();
    dsa_find(hist3, n1, wt, res);
    const uint32_t b2 = res[0], n2 = res[1], T = (b0 << 20) | (b1 << 8) | b2, eqc = hist3[b2];
    uint32_t Pt = 0xffffffffu;
    if (eqc > n2) {                                              // more elements equal to T than needed: lowest positions
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; b++) { h4[b] = make_uint4(0, 0, 0, 0); h4[1024 + b] = make_uint4(0, 0, 0, 0); }
        __syncthreads();
        DSA_CAND_ALL({ if (key == T) atomicAdd(&hist[((0xffffffu - pos) >> 12) & 0xfffu], 1u); })   // pos < 2^24
        __syncthreads();
        dsa_find(hist, n2, wt, res);
        const uint32_t pa = res[0], na = res[1];
        DSA_CAND_ALL({ if (key == T && (((0xffffffu - pos) >> 12) & 0xfffu) == pa) atomicAdd(&hist3[(0xffffffu - pos) & 0xfffu], 1u); })
        __syncthreads();
        dsa_find(hist3, na, wt, res);
        Pt = 0xffffffu - ((pa << 12) | res[0]);
    }
    const uint32_t qs = (uint32_t)QS, bmax = (uint32_t)(NB - 1);
    DSA_CAND_ALL({ if (key > T || (key == T && pos <= Pt)) atomicAdd(&scnt[min((pos >> 2) / qs, bmax)], 1u); })
    __syncthreads();
    if (tid < NB) {
        uint32_t off = 0u;
        for (int b = 0; b < tid; b++) off += sgtc[b] + scnt[b];
        meta[DSA_M_OFF + tid] = off;
    }
    if (tid == 0) { meta[DSA_M_CTL + 5] = T; meta[DSA_M_CTL + 6] = Pt; }
}

// The emit step. local = 0 (k31_dsa_select): positions = indices, rows with Nm <= 2048 get 0 .. Nm-1 and -1 padding.
// local = 1 (k31_dsa_select_local): the same selection on the member's local indices, written as global positions with
// their keys (cand_pos, cand_key, cand_count). A row with Nm <= 2048 owned positions gets all of them, with the keys of
// their scores if the row is sparse globally (min(pos + 1, Cmax) > 2048: the score kernel scored it), else key 0.
static __device__ __forceinline__ void dsa_emit_body(const dsa_sel_args& a, const bool local)
{
    __shared__ uint32_t wt[16];
    DSA_SLICE_SETUP
    int32_t* sel = a.sel + dsa_orow(a, m, a.ostr, DSA_TOPK);
    uint32_t* ckey = local ? a.ckey + dsa_orow(a, m, a.ostr, DSA_TOPK) : (uint32_t*)0;
    int32_t* cnt = a.count + dsa_orow(a, m, a.cstr, 1);
    const int Nchk = local ? Nm : Nvis_;
    if (Nchk <= DSA_TOPK) {
        const int j = blk * (DSA_TOPK / DSA_SB) + tid;
        if (tid < DSA_TOPK / DSA_SB) {
            if (!local) {
                sel[j] = j < Nvis_ ? (tr_ ? dsa_tree_dense_pos(j, pos0_, a.Cmax, vbits_) : j) : -1;
            } else {
                const bool sparse = (tr_ ? Nvis_g_ : min(DSA_ROWPOS(a, m) + 1, a.Cmax)) > DSA_TOPK;
                const int gp = j < Nm ? dsa_lglob(j, a.ld, a.own) : -1;
                const bool ok = j < Nm && (!tr_ || dsa_tree_vis(gp, pos0_, anc_));
                sel[j] = ok ? gp : -1;
                ckey[j] = (ok && sparse) ? dsa_key32(a.scores[(size_t)m * a.Cs + j]) : 0u;
            }
        }
        if (blk == 0 && tid == 0) *cnt = local ? Nm : Nvis_;
        return;
    }
    if (blk >= NB) return;
    const uint32_t T = meta[DSA_M_CTL + 5], Pt = meta[DSA_M_CTL + 6], off0 = meta[DSA_M_OFF + blk];
    uint32_t k0[16];
    const uint32_t v0 = dsa_chunk(sc, tq0, tq1, Q4, Nm, k0, tr_, a.ld, a.own, pos0_, anc_);     // the first chunk stays in registers
    uint32_t ms = 0u;
#pragma unroll
    for (int e = 0; e < 16; e++)
        ms |= (((v0 >> e) & 1u) & (uint32_t)(k0[e] > T || (k0[e] == T && (uint32_t)(4 * tq0 + e) <= Pt))) << e;
    uint32_t cs = (uint32_t)__popc(ms);
#pragma unroll 1
    for (int q = tq0 + 4; q < tq1; q += 4) {
        uint32_t key[16];
        const uint32_t v = dsa_chunk(sc, q, tq1, Q4, Nm, key, tr_, a.ld, a.own, pos0_, anc_);
#pragma unroll
        for (int e = 0; e < 16; e++) cs += ((v >> e) & 1u) & (uint32_t)(key[e] > T || (key[e] == T && (uint32_t)(4 * q + e) <= Pt));
    }
    uint32_t tot, dummy;
    uint32_t wr = off0 + dsa_prefix(cs, 0u, wt, &tot, &dummy);   // exactly 2048 (or Nvis_) slots in total; writes are clamped
    const int emit_cnt = min(DSA_TOPK, Nvis_);
    if (tr_ && local && emit_cnt < DSA_TOPK) {
        const int jpad = emit_cnt + blk * (DSA_TOPK / DSA_SB) + tid;
        if (tid < DSA_TOPK / DSA_SB && jpad < DSA_TOPK) { sel[jpad] = -1; ckey[jpad] = 0u; }
    }
#define DSA_EMIT_ONE(L, KEY) { if (wr < (uint32_t)emit_cnt) { if (local) { sel[wr] = dsa_lglob((L), a.ld, a.own); ckey[wr] = (KEY); } else sel[wr] = (L); } wr++; }
#pragma unroll
    for (int e = 0; e < 16; e++) if ((ms >> e) & 1u) DSA_EMIT_ONE(4 * tq0 + e, k0[e])
#pragma unroll 1
    for (int q = tq0 + 4; q < tq1; q += 4) {
        uint32_t key[16];
        const uint32_t v = dsa_chunk(sc, q, tq1, Q4, Nm, key, tr_, a.ld, a.own, pos0_, anc_);
#pragma unroll
        for (int e = 0; e < 16; e++)
            if (((v >> e) & 1u) && (key[e] > T || (key[e] == T && (uint32_t)(4 * q + e) <= Pt))) DSA_EMIT_ONE(4 * q + e, key[e])
    }
#undef DSA_EMIT_ONE
    if (blk == 0 && tid == 0) *cnt = emit_cnt;
}
// block descriptor: false past its rows; else its output rows from r0 on
static __device__ __forceinline__ bool dsa_emit_blk(dsa_sel_args& a)
{
    if (!a.d_blk) return true;
    if ((int)blockIdx.y >= a.d_blk[1]) return false;
    a.orow0 += a.d_blk[0];
    return true;
}
__global__ void __launch_bounds__(256) dsa_emit_kernel(dsa_sel_args a) { if (dsa_emit_blk(a)) dsa_emit_body(a, false); }
__global__ void __launch_bounds__(256) dsa_emit_local_kernel(dsa_sel_args a) { if (dsa_emit_blk(a)) dsa_emit_body(a, true); }

// ================================================================================================ DCP: merge
// k31_dsa_select_merge: one block of 1024 threads per row; the D member lists of the row (D x 2048 slots, member k's
// list at ((k * ld_rows + m) * 2048), its count at k * ld_rows + m) are held in registers: thread t owns E = 2 D
// consecutive slots of one member (1024 / D threads per member, so a warp never spans two members).
// Order: key (dsa_key32 of the score) descending, then position ascending; positions of different members differ.
//   1. n = sum of the (clamped) counts. n <= 2048: all candidates are selected.
//   2. Lower bound: a full list (count 2048) has 2048 keys >= its smallest key lo_k, so no key below lo = max_k lo_k can
//      be among the 2048 largest. hi = the largest key.
//   3. Histogram levels of 4096 bins over [lo, hi] (bin = (key - lo) >> s, s = bit length of hi - lo minus 12; each
//      level narrows [lo, hi] to the bin that holds the 2048-th element, s drops by >= 12, so <= 3 levels) until that
//      bin holds <= DSA_MG_CAP elements (on real data usually after the first level). Keys above the bin are selected.
//      If the bin is small, its elements are ranked against each other (step 5); a bin of more than DSA_MG_CAP equal
//      keys T (s = 0) gets the tie cut of dsa_cand_kernel instead: two levels over the inverted position (bits 23..12,
//      11..0) give the largest admitted position Pt (selected: key > T, or key == T and pos <= Pt).
//   4. One pass over the slots appends the selected positions to S and the cut bin's (key, position) to U in shared
//      memory (warp-aggregated: one atomic per warp; order by warp arrival).
//   5. U ranked by (key desc, position asc): its best `need` are appended to S (2048 in total).
//   6. Output order: counting sort of S by bucket p >> sh (4096 buckets, sh = bit length of pos - 12, so a bucket spans
//      <= 2^sh positions), then each position's rank inside its bucket by comparison with the bucket's other entries.
//   Designs measured before (D = 8, M = 1, real candidates): all passes over the register slots (compaction, binary
//   search per member for the order) 25.8 us; levels until the bin has <= 64 + bucket sort over the slots 13.5 us;
//   this one: see README "DCP" timings.
// Rows with pos + 1 <= 2048 get 0 .. pos (their candidates are loaded with the others but not used). Everything read
// is clamped (counts to [0, 2048], list / output indices to 2048 / 512, buckets to 4095, positions masked to 24 bits
// for the tie histogram), the level loop has at most 3 rounds, the rank and bucket loops at most 512 / 2048 steps.
#define DSA_MG_NT 1024
#define DSA_MG_CAP 512                         // a cut bin of at most this many elements is ranked (else: one more level)
typedef struct {
    const int32_t* cpos;                       // member 0 base: [ld_rows][2048]
    const uint32_t* ckey;                      // member 0 base: [ld_rows][2048]
    const int32_t* ccnt;                       // member 0 base: [ld_rows]
    size_t pstr;                               // 4-byte word stride between members in cpos / ckey
    size_t cstr;                               // 4-byte word stride between members in ccnt
    int32_t* sel;                              // [M][2048]
    int32_t* count;                            // [M]
    const int* d_pos;
    int ldr;                                   // ld_rows (>= M)
    const int* d_blk;                          // block descriptor {r0, n} (k31_dsa_select_merge_blk) or NULL
    const k31_tree_dev* d_tree;                // optional SpecTree topology (M <= 16)
} dsa_merge_args;

// dsa_find for 1024 threads (thread i owns bins 4i .. 4i+3 of hist[4096]); res[2] = the elements of the found bin.
static __device__ __forceinline__ void dsa_find1k(const uint32_t* hist, uint32_t need, uint32_t* wt, uint32_t* res)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint4 h = reinterpret_cast<const uint4*>(hist)[tid];
    const uint32_t hb[4] = {h.x, h.y, h.z, h.w}, cnt = (h.x + h.y) + (h.z + h.w);
    DSA_STAGGER
    uint32_t suf = cnt;                                          // inclusive suffix sum over the lanes of the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_down_sync(DSA_FULL, suf, o);
        if (lane + o < 32) suf += y;
    }
    if (lane == 0) wt[warp] = suf;
    if (tid == 0) { res[0] = 0u; res[1] = 0u; res[2] = 0u; }     // the result if no bin qualifies
    __syncthreads();
    uint32_t above = suf - cnt;
#pragma unroll
    for (int w2 = 1; w2 < 32; w2++) { const uint32_t v = wt[w2]; if (w2 > warp) above += v; }   // 31 independent broadcast loads
    if (above < need && above + cnt >= need) {                   // exactly one thread
#pragma unroll
        for (int b = 3; b >= 0; b--) {
            if (above < need && above + hb[b] >= need) { res[0] = 4u * tid + b; res[1] = need - above; res[2] = hb[b]; }
            above += hb[b];
        }
    }
    __syncthreads();
}

// exclusive prefix sum of x over the 1024 threads (ascending thread index), *tot = the block total. wt[32]: the caller
// synchronizes before wt is written again.
static __device__ __forceinline__ uint32_t dsa_prefix1k(uint32_t x, uint32_t* wt, uint32_t* tot)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    DSA_STAGGER
    uint32_t p = x;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t z = __shfl_up_sync(DSA_FULL, p, o);
        if (lane >= o) p += z;
    }
    if (lane == 31) wt[warp] = p;
    __syncthreads();
    uint32_t before = p - x, t = 0u;
#pragma unroll
    for (int w2 = 0; w2 < 32; w2++) { const uint32_t v = wt[w2]; if (w2 < warp) before += v; t += v; }
    *tot = t;
    return before;
}

// offset of this thread's c entries in a list the whole block appends to (one atomic on *cnt per warp); every lane of
// the warp calls it. The list order depends on warp arrival (the merge sorts afterwards).
static __device__ __forceinline__ uint32_t dsa_wappend(uint32_t c, uint32_t* cnt, int lane)
{
    uint32_t p = c;                                              // inclusive prefix over the lanes
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t z = __shfl_up_sync(DSA_FULL, p, o);
        if (lane >= o) p += z;
    }
    uint32_t b = 0u;
    if (lane == 31 && p) b = atomicAdd(cnt, p);
    return __shfl_sync(DSA_FULL, b, 31) + p - c;
}

static __device__ __forceinline__ void dsa_merge_body(const dsa_merge_args& a, const int D)
{
    // hist: two level histograms of 4096 bins; after the cut: S [2048] selected positions (later the output) at 0,
    // the cut bin's keys / positions U [512] + [512] at 2048, then the bucket order tp [2048] at 2048, buckets bk at 4096
    __shared__ __align__(16) uint32_t hist[2 * 4096];
    __shared__ uint32_t wt[32], wt2[32], wmn[32], wmx[32], res[4], nS, nU;
    const int E = 2 * D, TPM = DSA_MG_NT / D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.x;
    const int k = tid / TPM, s0 = (tid % TPM) * E;              // member k, slots s0 .. s0 + E - 1
    // the candidate loads are issued before the position is read (they are in bounds for every row)
    int n = 0, ck = 0;
    uint32_t full = 0u;                                          // bit k2: member k2's list is full (2048)
#pragma unroll
    for (int k2 = 0; k2 < D; k2++) {
        const int c = min(max(a.ccnt[(size_t)k2 * a.cstr + m], 0), DSA_TOPK);
        n += c;
        full |= (uint32_t)(c == DSA_TOPK) << k2;
        if (k2 == k) ck = c;
    }
    uint32_t key[16], pos[16];
    {
        const size_t base = (size_t)k * a.pstr + (size_t)m * DSA_TOPK + s0;
        if (E >= 4) {
#pragma unroll
            for (int e = 0; e < E; e += 4) {
                const uint4 kv = dsa_ld_nc(a.ckey + base + e), pv = dsa_ld_nc(a.cpos + base + e);
                key[e] = kv.x; key[e + 1] = kv.y; key[e + 2] = kv.z; key[e + 3] = kv.w;
                pos[e] = pv.x; pos[e + 1] = pv.y; pos[e + 2] = pv.z; pos[e + 3] = pv.w;
            }
        } else {
            const uint2 kv = *reinterpret_cast<const uint2*>(a.ckey + base), pv = *reinterpret_cast<const uint2*>(a.cpos + base);
            key[0] = kv.x; key[1] = kv.y; pos[0] = pv.x; pos[1] = pv.y;
        }
    }
    const int pm = *a.d_pos + m;
    int32_t* sel = a.sel + (size_t)m * DSA_TOPK;
    const bool tr = a.d_tree && a.d_tree->active;
    if (tr) {
        uint32_t vbits = 0u;
        const int nvg = dsa_tree_nvis_glob(*a.d_pos, 1 << 24, a.d_tree->anc_mask[m], &vbits);
        if (nvg <= DSA_TOPK) {
            for (int i = tid; i < DSA_TOPK; i += DSA_MG_NT) sel[i] = i < nvg ? dsa_tree_dense_pos(i, *a.d_pos, 1 << 24, vbits) : -1;
            if (tid == 0) a.count[m] = max(nvg, 0);
            return;
        }
        full = 0u;
    } else if (pm + 1 <= DSA_TOPK) {                             // dense row (as k31_dsa_select): 0 .. pm
        for (int i = tid; i < DSA_TOPK; i += DSA_MG_NT) sel[i] = i <= pm ? i : -1;
        if (tid == 0) a.count[m] = max(pm + 1, 0);
        return;
    }
    uint32_t valid = 0u;
#pragma unroll
    for (int e = 0; e < E; e++) valid |= (uint32_t)(s0 + e < ck && (!tr || (int32_t)pos[e] >= 0)) << e;
    if (tr) {
        uint32_t tot_v = 0u;
        dsa_prefix1k((uint32_t)__popc(valid), wt, &tot_v);
        n = (int)tot_v;
        __syncthreads();
    }
    uint32_t* const S = hist;                                    // selected positions [2048], then the output
    uint32_t* const Uk = hist + 2048;                            // the cut bin's keys [512]
    uint32_t* const Up = hist + 2048 + DSA_MG_CAP;               // and positions [512]
    uint32_t* const tp = hist + 2048;                            // positions in bucket order [2048]
    uint32_t* const bk = hist + 4096;                            // buckets [4096]
#ifdef DSA_MG_STOP                                               // bench_dsa_dcp only: time the phases (1 .. 5)
    uint32_t dsa_x_ = valid;
#pragma unroll
    for (int e = 0; e < E; e++) dsa_x_ ^= key[e] + pos[e];
#define DSA_MG_AT(I, X) if (DSA_MG_STOP == (I)) { if ((dsa_x_ ^ (X)) == 0x12345u) sel[tid] = 0; return; }
#else
#define DSA_MG_AT(I, X)
#endif
    DSA_MG_AT(1, 0u)
    // smallest / largest valid key per warp (a warp lies inside one member's list); counters, histogram 0 zeroed
    uint32_t mn = 0xffffffffu, mx = 0u;
#pragma unroll
    for (int e = 0; e < E; e++) if ((valid >> e) & 1u) { mn = min(mn, key[e]); mx = max(mx, key[e]); }
    mn = __reduce_min_sync(DSA_FULL, mn); mx = __reduce_max_sync(DSA_FULL, mx);
    DSA_STAGGER
    if (lane == 0) { wmn[warp] = mn; wmx[warp] = mx; }
    if (tid == 0) { nS = 0u; nU = 0u; }
    reinterpret_cast<uint4*>(hist)[tid] = make_uint4(0, 0, 0, 0);
    __syncthreads();
    // the cut. mode 0: n <= 2048, all selected; mode 1: keys above hi selected, the keys in [lo, hi] (<= CAP of them)
    // ranked: the best `need` of them selected; mode 2: key > T, or key == T and pos <= Pt
    uint32_t lo = 0u, hi = 0xffffffffu, need = 0u, T = 0u, Pt = 0xffffffffu;
    int mode = 0;
    if (n > DSA_TOPK) {
        hi = 0u;
#pragma unroll 8
        for (int w2 = 0; w2 < 32; w2++) hi = max(hi, wmx[w2]);
#pragma unroll
        for (int k2 = 0; k2 < D; k2++) {
            if (!((full >> k2) & 1u)) continue;                  // not a full list: no bound
            uint32_t v = 0xffffffffu;
            for (int w2 = k2 * (TPM / 32); w2 < (k2 + 1) * (TPM / 32); w2++) v = min(v, wmn[w2]);
            lo = max(lo, v);
        }
        DSA_MG_AT(2, lo ^ hi)
        need = DSA_TOPK;
        uint32_t cb = 0u;
        int cur = 0;                                             // histogram of the current level (hist[cur] is zero)
        for (int lvl = 0; lvl < 3; lvl++) {                      // s drops by >= 12 per level: at most 3
            uint32_t* h = hist + cur * 4096;
            const uint32_t span = hi - lo;
            const int s = span < 4096u ? 0 : 20 - __clz(span);
            DSA_STAGGER
#pragma unroll
            for (int e = 0; e < E; e++)
                if (((valid >> e) & 1u) && key[e] - lo <= span) atomicAdd(&h[((key[e] - lo) >> s) & 0xfffu], 1u);
            __syncthreads();
            reinterpret_cast<uint4*>(hist + (cur ^ 1) * 4096)[tid] = make_uint4(0, 0, 0, 0);   // the next level's
            dsa_find1k(h, need, wt, res);
            const uint32_t nlo = lo + (res[0] << s), w = (1u << s) - 1u;
            need = res[1]; cb = res[2];
            hi = hi - nlo > w ? nlo + w : hi;
            lo = nlo;
            cur ^= 1;
            if (s == 0 || cb <= DSA_MG_CAP) break;
        }
        DSA_MG_AT(3, lo ^ hi ^ need ^ cb)
        if (cb <= DSA_MG_CAP) mode = 1;
        else {                                                   // > CAP keys equal to T = lo (s = 0): the lowest positions
            mode = 2;
            T = lo;
            if (cb > need) {
                uint32_t* h = hist + cur * 4096;
                DSA_STAGGER
#pragma unroll
                for (int e = 0; e < E; e++)
                    if (((valid >> e) & 1u) && key[e] == T) atomicAdd(&h[((0xffffffu - (pos[e] & 0xffffffu)) >> 12) & 0xfffu], 1u);
                __syncthreads();
                reinterpret_cast<uint4*>(hist + (cur ^ 1) * 4096)[tid] = make_uint4(0, 0, 0, 0);
                dsa_find1k(h, need, wt, res);
                const uint32_t pa = res[0], na = res[1];
                uint32_t* h2 = hist + (cur ^ 1) * 4096;
                DSA_STAGGER
#pragma unroll
                for (int e = 0; e < E; e++) {
                    const uint32_t ip = 0xffffffu - (pos[e] & 0xffffffu);
                    if (((valid >> e) & 1u) && key[e] == T && (ip >> 12) == pa) atomicAdd(&h2[ip & 0xfffu], 1u);
                }
                __syncthreads();
                dsa_find1k(h2, na, wt, res);
                Pt = 0xffffffu - ((pa << 12) | res[0]);
            }
        }
    }
    DSA_MG_AT(4, lo ^ hi ^ T ^ Pt ^ need)
    // one pass over the slots: selected positions to S, the cut bin to U (mode 1); the buckets zeroed
    {
        uint32_t ms = 0u, mu = 0u;
#pragma unroll
        for (int e = 0; e < E; e++) {
            const bool in = key[e] - lo <= hi - lo;              // mode 1: inside the cut bin
            const bool sl = mode == 0 || (mode == 1 ? key[e] > hi : key[e] > T || (key[e] == T && pos[e] <= Pt));
            ms |= (((valid >> e) & 1u) & (uint32_t)sl) << e;
            mu |= (((valid >> e) & 1u) & (uint32_t)(mode == 1 && in)) << e;
        }
        uint32_t bs = dsa_wappend((uint32_t)__popc(ms), &nS, lane), bu = dsa_wappend((uint32_t)__popc(mu), &nU, lane);
        DSA_STAGGER
        reinterpret_cast<uint4*>(bk)[tid] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int e = 0; e < E; e++) {
            if ((ms >> e) & 1u) { if (bs < DSA_TOPK) S[bs] = pos[e]; bs++; }
            if ((mu >> e) & 1u) { if (bu < DSA_MG_CAP) { Uk[bu] = key[e]; Up[bu] = pos[e]; } bu++; }
        }
    }
    __syncthreads();
    if (mode == 1) {                                             // rank the cut bin: its best `need` are selected
        const uint32_t nb = min(nU, (uint32_t)DSA_MG_CAP);
        uint32_t ki = 0u, pi = 0u, r = 0xffffffffu;
        if ((uint32_t)tid < nb) {
            ki = Uk[tid]; pi = Up[tid]; r = 0u;
#pragma unroll 4
            for (uint32_t i2 = 0; i2 < nb; i2++) { const uint32_t kj = Uk[i2], pj = Up[i2]; r += kj > ki || (kj == ki && pj < pi); }
        }
        const uint32_t ok = r < need;
        const uint32_t bs = dsa_wappend(ok, &nS, lane);
        DSA_STAGGER
        if (ok && bs < DSA_TOPK) S[bs] = pi;
        __syncthreads();
    }
    DSA_MG_AT(5, S[tid] ^ nS)
    // output order: counting sort of S by bucket p >> sh (4096 buckets of 2^sh positions, sh = bit length of pm - 12),
    // then each position's rank inside its bucket
    const uint32_t nt = min(nS, (uint32_t)DSA_TOPK);
    const int sh = max(0, 20 - __clz(pm));
    const uint32_t p0 = (uint32_t)tid < nt ? S[tid] : 0u, p1 = (uint32_t)tid + DSA_MG_NT < nt ? S[tid + DSA_MG_NT] : 0u;
    DSA_STAGGER
    if ((uint32_t)tid < nt) atomicAdd(&bk[min(p0 >> sh, 4095u)], 1u);
    if ((uint32_t)tid + DSA_MG_NT < nt) atomicAdd(&bk[min(p1 >> sh, 4095u)], 1u);
    __syncthreads();
    {
        const uint4 h = reinterpret_cast<const uint4*>(bk)[tid];    // thread t: buckets 4t .. 4t+3 (read and written by t only)
        uint32_t tot;
        const uint32_t b0 = dsa_prefix1k((h.x + h.y) + (h.z + h.w), wt2, &tot);
        reinterpret_cast<uint4*>(bk)[tid] = make_uint4(b0, b0 + h.x, b0 + h.x + h.y, b0 + h.x + h.y + h.z);
    }
    __syncthreads();
    DSA_STAGGER
    if ((uint32_t)tid < nt) { const uint32_t i = atomicAdd(&bk[min(p0 >> sh, 4095u)], 1u); if (i < DSA_TOPK) tp[i] = p0; }
    if ((uint32_t)tid + DSA_MG_NT < nt) { const uint32_t i = atomicAdd(&bk[min(p1 >> sh, 4095u)], 1u); if (i < DSA_TOPK) tp[i] = p1; }
#ifndef DSA_TEST_DROP_MERGE_BARRIER
    __syncthreads();                                             // bk[b] = end of bucket b, tp complete; S is free
#endif
    DSA_STAGGER
    for (uint32_t i = tid; i < nt; i += DSA_MG_NT) {
        const uint32_t p = tp[i], b = min(p >> sh, 4095u);
        const uint32_t e0 = b > 0u ? bk[b - 1u] : 0u, e1 = min(bk[b], nt);
        uint32_t r = e0;
        for (uint32_t i2 = e0; i2 < e1; i2++) r += tp[i2] < p;
        if (r < DSA_TOPK) S[r] = p;
    }
    __syncthreads();
    for (int i = tid; i < DSA_TOPK; i += DSA_MG_NT) sel[i] = (uint32_t)i < nt ? (int32_t)S[i] : -1;
    if (tid == 0) a.count[m] = (int32_t)nt;
}
#undef DSA_MG_AT
// block descriptor: false past its rows; else the candidates and outputs from row r0 on
static __device__ __forceinline__ bool dsa_merge_blk(dsa_merge_args& a)
{
    if (!a.d_blk) return true;
    if ((int)blockIdx.x >= a.d_blk[1]) return false;
    const int r0 = a.d_blk[0];
    a.cpos += (size_t)r0 * DSA_TOPK; a.ckey += (size_t)r0 * DSA_TOPK; a.ccnt += r0;
    a.sel += (size_t)r0 * DSA_TOPK; a.count += r0;
    return true;
}
__global__ void __launch_bounds__(DSA_MG_NT, 1) dsa_merge_kernel_1(dsa_merge_args a) { if (dsa_merge_blk(a)) dsa_merge_body(a, 1); }
__global__ void __launch_bounds__(DSA_MG_NT, 1) dsa_merge_kernel_2(dsa_merge_args a) { if (dsa_merge_blk(a)) dsa_merge_body(a, 2); }
__global__ void __launch_bounds__(DSA_MG_NT, 1) dsa_merge_kernel_4(dsa_merge_args a) { if (dsa_merge_blk(a)) dsa_merge_body(a, 4); }
__global__ void __launch_bounds__(DSA_MG_NT, 1) dsa_merge_kernel_8(dsa_merge_args a) { if (dsa_merge_blk(a)) dsa_merge_body(a, 8); }

// ================================================================================================ DCP: filter
// k31_dsa_sel_local: one block of 256 threads per row, thread t owns entries 8t .. 8t+7 of the row; the owned entries
// keep their order (block prefix sum), mapped to local indices; the rest of the 2048 slots is -1.
__global__ void __launch_bounds__(256) dsa_sel_local_kernel(const int32_t* sel, const int32_t* count, int sel_ld, int ld,
                                                            int own, int32_t* out, int32_t* outc)
{
    __shared__ uint32_t wt[16];
    const int tid = threadIdx.x, m = blockIdx.x;
    const int32_t* s = sel + (size_t)m * sel_ld;
    const int n = min(max(count[m], 0), DSA_TOPK);
    const int4 v0 = reinterpret_cast<const int4*>(s)[2 * tid], v1 = reinterpret_cast<const int4*>(s)[2 * tid + 1];
    const int p[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t fl = 0u;
#pragma unroll
    for (int e = 0; e < 8; e++) fl |= (uint32_t)(8 * tid + e < n && p[e] >= 0 && ((p[e] >> 6) & ((1 << ld) - 1)) == own) << e;
    uint32_t tot, dummy;
    uint32_t wr = dsa_prefix((uint32_t)__popc(fl), 0u, wt, &tot, &dummy);
    int32_t* o = out + (size_t)m * DSA_TOPK;
#pragma unroll
    for (int e = 0; e < 8; e++) if ((fl >> e) & 1u) { o[wr] = (((p[e] >> 6) >> ld) << 6) | (p[e] & 63); wr++; }
#pragma unroll
    for (int e = 0; e < 8; e++) if ((uint32_t)(8 * tid + e) >= tot) o[8 * tid + e] = -1;
    if (tid == 0) outc[m] = (int32_t)tot;
}

// ================================================================================================ host
static int dsa_cs(int Cmax) { return (Cmax + 63) & ~63; }
static int dsa_attr_set = 0;

extern "C" size_t k31_dsa_cache_bytes(int Cmax) { return Cmax <= 0 ? 0 : (size_t)(dsa_cs(Cmax) / 64) * DSA_PGB; }

extern "C" size_t k31_dsa_workspace_bytes(int M, int Cmax)
{
    if (M <= 0 || Cmax <= 0) return 0;
    return (((size_t)DSA_WS_SC + (size_t)M * dsa_cs(Cmax) * 12 + (size_t)M * DSA_META * 4) + 255) & ~(size_t)255;
}

extern "C" int k31_dsa_set_pmap(const int* pm, int* perr, int zpage)
{
    K31_CUDA(cudaMemcpyToSymbol(g_dsa_pm, &pm, sizeof pm));
    K31_CUDA(cudaMemcpyToSymbol(g_dsa_perr, &perr, sizeof perr));
    K31_CUDA(cudaMemcpyToSymbol(g_dsa_pz, &zpage, sizeof zpage));
    return 0;
}
extern "C" int k31_dsa_init(void)
{
    if (!dsa_attr_set) {
        K31_CUDA(cudaFuncSetAttribute(dsa_key_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_KB_SMEM));
        K31_CUDA(cudaFuncSetAttribute(dsa_score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * DSA_QB));
        dsa_attr_set = 1;
    }
    return k31_linear_init();
}

// DCP helpers: log2 D (-1 if D is not 1, 2, 4 or 8), local capacity (positions) of a member
static int dsa_lg(int D) { return D == 1 ? 0 : D == 2 ? 1 : D == 4 ? 2 : D == 8 ? 3 : -1; }
static int dsa_lcap(int Cmax, int D) { return (dsa_cs(Cmax) / 64 + D - 1) / D * 64; }

static int dsa_key_append_run(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, uint8_t* cache,
                              const int* d_pos, int Cmax, int ld, int own, __nv_bfloat16* gates, void* ws, int* d_sync,
                              cudaStream_t stream)
{
    if (!p || !p->wk || !p->kn_w || !p->kn_b || !x || !cache || !d_pos || !ws || !d_sync) return K31_ERR_ARG;
    if (M < 1 || M > 16 || Cmax < 1 || ldx < DSA_H || (ldx & 7) || (gates && !p->wg)) return K31_ERR_ARG;
    if (((uintptr_t)x & 15) || ((uintptr_t)p->wk & 15) || ((uintptr_t)p->wg & 15) || ((uintptr_t)p->kn_w & 15) ||
        ((uintptr_t)p->kn_b & 15) || ((uintptr_t)cache & 15) || ((uintptr_t)ws & 15)) return K31_ERR_ARG;
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    dsa_key_args a;
    a.x = x; a.wk = p->wk; a.wg = gates ? p->wg : (const __nv_bfloat16*)0; a.kn_w = p->kn_w; a.kn_b = p->kn_b;
    a.a = (__nv_bfloat16*)((char*)ws + DSA_WS_A); a.gates = gates; a.cache = cache; a.d_pos = d_pos; a.d_sync = d_sync;
    a.ldx = ldx; a.M = M; a.Cmax = Cmax; a.row0 = 0; a.keys = 1; a.ld = ld; a.own = own;
    dsa_key_kernel<<<(DSA_HD + (gates ? DSA_NHD : 0)) / DSA_KB_ROWS, DSA_KB_NT, DSA_KB_SMEM, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_dsa_key_proj(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, __nv_bfloat16* out,
                                __nv_bfloat16* gates, cudaStream_t stream)
{
    if (!p || !p->wk || !x || !out || M < 1 || M > 16 || ldx < DSA_H || (ldx & 7) || (gates && !p->wg)) return K31_ERR_ARG;
    if (((uintptr_t)x & 15) || ((uintptr_t)p->wk & 15) || ((uintptr_t)p->wg & 15) || ((uintptr_t)out & 15)) return K31_ERR_ARG;
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    dsa_key_args a; memset(&a, 0, sizeof a);
    a.x = x; a.wk = p->wk; a.wg = gates ? p->wg : (const __nv_bfloat16*)0; a.kn_w = p->kn_w; a.kn_b = p->kn_b;
    a.a = out; a.gates = gates; a.ldx = ldx; a.M = M; a.row0 = 0; a.keys = 0;
    dsa_key_kernel<<<(DSA_HD + (gates ? DSA_NHD : 0)) / DSA_KB_ROWS, DSA_KB_NT, DSA_KB_SMEM, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_dsa_key_append(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, uint8_t* cache,
                                  const int* d_pos, int Cmax, __nv_bfloat16* gates, void* ws, int* d_sync,
                                  cudaStream_t stream)
{
    return dsa_key_append_run(p, x, ldx, M, cache, d_pos, Cmax, 0, 0, gates, ws, d_sync, stream);
}

extern "C" int k31_dsa_key_append_dcp(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, uint8_t* cache,
                                      const int* d_pos, int Cmax, int D, int j, __nv_bfloat16* gates, void* ws, int* d_sync,
                                      cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (ld < 0 || j < 0 || j >= D) return K31_ERR_ARG;
    return dsa_key_append_run(p, x, ldx, M, cache, d_pos, Cmax, ld, j, gates, ws, d_sync, stream);
}

static int dsa_key_store_run(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                             const int* d_pos, int Cmax, int ld, int own, cudaStream_t stream, const int* d_blk = 0)
{
    if (!p || !p->kn_w || !p->kn_b || !a || !cache || !d_pos || M < 1 || Cmax < 1 || lda < DSA_HD || (lda & 3)) return K31_ERR_ARG;
    if (((uintptr_t)a & 7) || ((uintptr_t)p->kn_w & 15) || ((uintptr_t)p->kn_b & 15) || ((uintptr_t)cache & 15)) return K31_ERR_ARG;
    dsa_key_store_kernel<<<(M + 7) / 8, 256, 0, stream>>>(a, lda, M, p->kn_w, p->kn_b, cache, d_pos, Cmax, ld, own, d_blk);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_dsa_key_store(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                                 const int* d_pos, int Cmax, cudaStream_t stream)
{
    return dsa_key_store_run(p, a, lda, M, cache, d_pos, Cmax, 0, 0, stream);
}

extern "C" int k31_dsa_key_store_dcp(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                                     const int* d_pos, int Cmax, int D, int j, cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (ld < 0 || j < 0 || j >= D) return K31_ERR_ARG;
    return dsa_key_store_run(p, a, lda, M, cache, d_pos, Cmax, ld, j, stream);
}

extern "C" int k31_dsa_key_store_dcp_blk(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                                         const int* d_pos, int Cmax, int D, int j, const int* d_blk, cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (ld < 0 || j < 0 || j >= D || !d_blk) return K31_ERR_ARG;
    return dsa_key_store_run(p, a, lda, M, cache, d_pos, Cmax, ld, j, stream, d_blk);
}

extern "C" int k31_dsa_query_quant(const __nv_bfloat16* u, int ldu, const __nv_bfloat16* gates, int ldg, int M,
                                   void* qbuf, cudaStream_t stream)
{
    if (!u || !gates || !qbuf || M < 1 || ldu < DSA_NHD * DSA_HD || (ldu & 3) || ldg < DSA_NHD) return K31_ERR_ARG;
    if (((uintptr_t)u & 7) || ((uintptr_t)qbuf & 15)) return K31_ERR_ARG;
    dsa_qquant_kernel<<<M, 1024, 0, stream>>>(u, ldu, gates, ldg, (uint8_t*)qbuf);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_dsa_query(const k31_dsa_params* p, const __nv_bfloat16* q_lora, int ldq, const __nv_bfloat16* x,
                             int ldx, const __nv_bfloat16* gates, int M, void* qbuf, void* ws, cudaStream_t stream)
{
    if (!p || !p->wq || !q_lora || !qbuf || !ws || M < 1 || M > 16) return K31_ERR_ARG;
    if (!gates && (!x || !p->wg)) return K31_ERR_ARG;
    if (((uintptr_t)ws & 15) || ((uintptr_t)qbuf & 15)) return K31_ERR_ARG;
    __nv_bfloat16* u = (__nv_bfloat16*)((char*)ws + DSA_WS_U);
    int r;
    if (!gates) {
        // the gate rows of the key kernel alone (same arithmetic as the gates of k31_dsa_key_append)
        if (ldx < DSA_H || (ldx & 7) || ((uintptr_t)x & 15) || ((uintptr_t)p->wg & 15)) return K31_ERR_ARG;
        if (!dsa_attr_set) { r = k31_dsa_init(); if (r != K31_OK) return r; }
        __nv_bfloat16* gs = (__nv_bfloat16*)((char*)ws + DSA_WS_G);
        dsa_key_args a;
        memset(&a, 0, sizeof a);
        a.x = x; a.wk = p->wg; a.wg = p->wg; a.gates = gs; a.ldx = ldx; a.M = M; a.row0 = DSA_HD; a.keys = 0;
        dsa_key_kernel<<<DSA_NHD / DSA_KB_ROWS, DSA_KB_NT, DSA_KB_SMEM, stream>>>(a);
        gates = gs;
    }
    r = k31_bf16_linear(q_lora, ldq, p->wq, M, K31_QLORA, DSA_NHD * DSA_HD, u, DSA_NHD * DSA_HD, stream);
    if (r != K31_OK) return r;
    return k31_dsa_query_quant(u, DSA_NHD * DSA_HD, gates, DSA_NHD, M, qbuf, stream);
}

// the first `stages` launches of k31_dsa_select / k31_dsa_select_local (all 4 in the library; fewer in
// tests/dsa/bench_dsa*.cu). Plain select: ld = own = 0, ckey = NULL, local = 0. Local select: the workspace and the
// score rows are sized for the member's local capacity, Cmax stays the global capacity.
#define DSA_SEL_STAGES 4
static int dsa_select_run(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int ld, int own,
                          int32_t* sel, int32_t* count, uint32_t* ckey, void* ws, cudaStream_t stream, int stages, int local,
                          const int* d_blk = 0, const k31_tree_dev* d_tree = 0)
{
    const int Cs = dsa_lcap(Cmax, 1 << ld);                      // ld = 0: dsa_cs(Cmax)
    float* scores = (float*)((char*)ws + DSA_WS_SC);
    uint2* cand = (uint2*)((char*)scores + (size_t)M * Cs * 4);
    uint32_t* meta = (uint32_t*)((char*)cand + (size_t)M * Cs * 8);
    dsa_score_args sa;
    sa.qbuf = (const uint8_t*)qbuf; sa.cache = cache; sa.d_pos = d_pos; sa.scores = scores; sa.meta = (uint4*)meta; sa.M = M; sa.Cs = Cs;
    sa.Cg = dsa_cs(Cmax); sa.ld = ld; sa.own = own; sa.d_blk = d_blk;
    dsa_sel_args la;
    la.scores = scores; la.cand = cand; la.meta = meta; la.d_pos = d_pos; la.sel = sel; la.count = count; la.ckey = ckey;
    la.Cs = Cs; la.Cmax = Cmax; la.ld = ld; la.own = own;
    la.orow0 = 0; la.orows = 1 << 30; la.ostr = 0; la.cstr = 0; la.d_blk = d_blk;
    la.d_tree = (M >= 3 && !d_blk) ? d_tree : 0;
    if (stages > 0) dsa_score_kernel<<<DSA_SC_NB, 32 * DSA_SC_WB, (size_t)M * DSA_QB, stream>>>(sa);
    if (stages > 1) dsa_hist_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
    if (stages > 2) dsa_cand_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
    if (stages > 3) {
        if (local) dsa_emit_local_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
        else dsa_emit_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
static int dsa_select_stages(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int32_t* sel,
                             int32_t* count, void* ws, cudaStream_t stream, int stages)
{
    return dsa_select_run(qbuf, M, cache, d_pos, Cmax, 0, 0, sel, count, (uint32_t*)0, ws, stream, stages, 0);
}

extern "C" int k31_dsa_select_tree(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax,
                                   const k31_tree_dev* d_tree, int32_t* sel, int32_t* count, void* ws,
                                   cudaStream_t stream)
{
    if (!qbuf || !cache || !d_pos || !sel || !count || !ws || M < 1 || M > 16 || Cmax < 1 || Cmax > (1 << 24)) return K31_ERR_ARG;
    if (((uintptr_t)qbuf & 15) || ((uintptr_t)cache & 15) || ((uintptr_t)ws & 15)) return K31_ERR_ARG;
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    return dsa_select_run(qbuf, M, cache, d_pos, Cmax, 0, 0, sel, count, (uint32_t*)0, ws, stream, DSA_SEL_STAGES, 0, 0, d_tree);
}

extern "C" int k31_dsa_select(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int32_t* sel,
                              int32_t* count, void* ws, cudaStream_t stream)
{
    (void)dsa_select_stages;
    return k31_dsa_select_tree(qbuf, M, cache, d_pos, Cmax, 0, sel, count, ws, stream);
}

// ------------------------------------------------------------------------------------------------ DCP (dsa_dcp.h)
extern "C" size_t k31_dsa_cache_bytes_dcp(int Cmax, int D)
{
    if (Cmax <= 0 || dsa_lg(D) < 0) return 0;
    return (size_t)(dsa_lcap(Cmax, D) / 64) * DSA_PGB;
}

extern "C" size_t k31_dsa_workspace_bytes_dcp(int M, int Cmax, int D)
{
    if (M <= 0 || Cmax <= 0 || dsa_lg(D) < 0) return 0;
    return k31_dsa_workspace_bytes(M, dsa_lcap(Cmax, D));
}

extern "C" int k31_dsa_select_local_tree(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D, int j,
                                         const k31_tree_dev* d_tree, int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count,
                                         void* ws, cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (!qbuf || !cache || !d_pos || !cand_pos || !cand_key || !cand_count || !ws || M < 1 || M > 16 || Cmax < 1 ||
        Cmax > (1 << 24) || ld < 0 || j < 0 || j >= D) return K31_ERR_ARG;
    if (((uintptr_t)qbuf & 15) || ((uintptr_t)cache & 15) || ((uintptr_t)ws & 15) || ((uintptr_t)cand_pos & 3) ||
        ((uintptr_t)cand_key & 3)) return K31_ERR_ARG;
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    return dsa_select_run(qbuf, M, cache, d_pos, Cmax, ld, j, cand_pos, cand_count, cand_key, ws, stream, DSA_SEL_STAGES, 1, 0, d_tree);
}

extern "C" int k31_dsa_select_local(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D, int j,
                                    int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count, void* ws, cudaStream_t stream)
{
    return k31_dsa_select_local_tree(qbuf, M, cache, d_pos, Cmax, D, j, 0, cand_pos, cand_key, cand_count, ws, stream);
}

extern "C" int k31_dsa_select_local_blk(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D,
                                        int j, int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count, const int* d_blk,
                                        void* ws, cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (!qbuf || !cache || !d_pos || !cand_pos || !cand_key || !cand_count || !ws || !d_blk || M < 1 || M > 16 || Cmax < 1 ||
        Cmax > (1 << 24) || ld < 0 || j < 0 || j >= D) return K31_ERR_ARG;
    if (((uintptr_t)qbuf & 15) || ((uintptr_t)cache & 15) || ((uintptr_t)ws & 15) || ((uintptr_t)cand_pos & 3) ||
        ((uintptr_t)cand_key & 3)) return K31_ERR_ARG;
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    return dsa_select_run(qbuf, M, cache, d_pos, Cmax, ld, j, cand_pos, cand_count, cand_key, ws, stream, DSA_SEL_STAGES, 1, d_blk);
}

// host copy of dsa_nloc (owned positions 0 .. p of member own, D = 1 << ld)
static int dsa_nloc_h(int p, int cap, int ld, int own)
{
    p = p < cap - 1 ? p : cap - 1;
    if (p < 0) return 0;
    const int P = p >> 6, nf = P > own ? (P - own + (1 << ld) - 1) >> ld : 0;
    return (nf << 6) + ((P & ((1 << ld) - 1)) == own ? (p & 63) + 1 : 0);
}

extern "C" int k31_dsa_select_local_rows(int pos_last, int Cmax, int D, int j, size_t ws_bytes)
{
    const int ld = dsa_lg(D);
    if (ld < 0 || Cmax < 1) return 0;
    long long cs = ((long long)dsa_nloc_h(pos_last, dsa_cs(Cmax), ld, j) + 63) & ~63LL;
    if (cs < 64) cs = 64;
    const long long per = 16 * (cs * 12 + (long long)DSA_META * 4);
    const long long room = (long long)ws_bytes - DSA_WS_SC - 256;
    return room < per ? 0 : (int)(room / per) * 16;
}

// bytes a row of a k31_dsa_select_local_batch actually touches in L2 between its kernels:
// dsa_score_kernel writes `scores` (4 B/key), while `cand` only receives items in the single 12-bit boundary bin b0 (<= DSA_TOPK)
extern "C" long long k31_dsa_select_local_row_bytes(int pos_last, int Cmax, int D, int j)
{
    const int ld = dsa_lg(D);
    if (ld < 0 || Cmax < 1) return 0;
    long long cs = ((long long)dsa_nloc_h(pos_last, dsa_cs(Cmax), ld, j) + 63) & ~63LL;
    if (cs < 64) cs = 64;
    return cs * 4 + (long long)DSA_TOPK * 8 + (long long)DSA_META * 4;
}

extern "C" int k31_dsa_select_local_batch(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int pos_last,
                                          int Cmax, int D, int j, int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count,
                                          int orow0, int orows, long long ostr, long long cstr, void* ws, size_t ws_bytes,
                                          cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (!qbuf || !cache || !d_pos || !cand_pos || !cand_key || !cand_count || !ws || M < 1 || Cmax < 1 || Cmax > (1 << 24) ||
        ld < 0 || j < 0 || j >= D || orow0 < 0 || orows < 1 || ostr < 0 || cstr < 0) return K31_ERR_ARG;
    if (((uintptr_t)qbuf & 15) || ((uintptr_t)cache & 15) || ((uintptr_t)ws & 15) || ((uintptr_t)cand_pos & 3) ||
        ((uintptr_t)cand_key & 3)) return K31_ERR_ARG;
    if (k31_dsa_select_local_rows(pos_last, Cmax, D, j, ws_bytes) < M) return K31_ERR_ARG;       // the workspace holds M rows
    if (!dsa_attr_set) { const int r = k31_dsa_init(); if (r != K31_OK) return r; }
    const int nloc_last = dsa_nloc_h(pos_last, Cmax, ld, j);
    int Cs = (dsa_nloc_h(pos_last, dsa_cs(Cmax), ld, j) + 63) & ~63;    // the batch's row stride: the owned keys of its last row
    if (Cs < 64) Cs = 64;
    const int Cl = dsa_lcap(Cmax, 1 << ld);
    if (Cs > Cl) Cs = Cl;
    float* scores = (float*)((char*)ws + DSA_WS_SC);
    uint2* cand = (uint2*)((char*)scores + (size_t)M * Cs * 4);
    uint32_t* meta = (uint32_t*)((char*)cand + (size_t)M * Cs * 8);
    dsa_score_args sa;
    sa.qbuf = (const uint8_t*)qbuf; sa.cache = cache; sa.d_pos = d_pos; sa.scores = scores; sa.meta = (uint4*)meta; sa.M = M; sa.Cs = Cs;
    sa.Cg = dsa_cs(Cmax); sa.ld = ld; sa.own = j; sa.d_blk = 0;
    dsa_sel_args la;
    la.scores = scores; la.cand = cand; la.meta = meta; la.d_pos = d_pos; la.sel = cand_pos; la.count = cand_count; la.ckey = cand_key;
    la.Cs = Cs; la.Cmax = Cmax; la.ld = ld; la.own = j;
    la.orow0 = orow0; la.orows = orows; la.ostr = ostr; la.cstr = cstr; la.d_blk = 0; la.d_tree = 0;
    const int ng = (M + 15) / 16;
    dsa_score_kernel<<<dim3(DSA_SC_NB, ng), 32 * DSA_SC_WB, (size_t)(M < 16 ? M : 16) * DSA_QB, stream>>>(sa);
    if (nloc_last > DSA_TOPK) {
        dsa_hist_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
        dsa_cand_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
    }
    dsa_emit_local_kernel<<<dim3(DSA_SB, M), 256, 0, stream>>>(la);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" size_t k31_dsa_bounds_bytes(int Cmax) { (void)Cmax; return 0; }
extern "C" int k31_dsa_enable_bounds(int npages) { (void)npages; return K31_OK; }

static int dsa_merge_run_strided(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count,
                                 size_t pstr, size_t cstr, int D, int M, int ld_rows, int32_t* sel, int32_t* count,
                                 const int* d_pos, const int* d_blk, const k31_tree_dev* d_tree, cudaStream_t stream)
{
    if (!cand_pos || !cand_key || !cand_count || !sel || !count || !d_pos || M < 1 || ld_rows < M || dsa_lg(D) < 0) return K31_ERR_ARG;
    if (((uintptr_t)cand_pos & 15) || ((uintptr_t)cand_key & 15) || (pstr & 3)) return K31_ERR_ARG;
    dsa_merge_args a;
    a.cpos = cand_pos; a.ckey = cand_key; a.ccnt = cand_count;
    a.pstr = pstr; a.cstr = cstr;
    a.sel = sel; a.count = count; a.d_pos = d_pos; a.ldr = ld_rows;
    a.d_blk = d_blk; a.d_tree = (M >= 3 && M <= 16 && !d_blk) ? d_tree : 0;
    if (D == 1) dsa_merge_kernel_1<<<M, DSA_MG_NT, 0, stream>>>(a);
    else if (D == 2) dsa_merge_kernel_2<<<M, DSA_MG_NT, 0, stream>>>(a);
    else if (D == 4) dsa_merge_kernel_4<<<M, DSA_MG_NT, 0, stream>>>(a);
    else dsa_merge_kernel_8<<<M, DSA_MG_NT, 0, stream>>>(a);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

static int dsa_merge_run(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D, int M,
                         int ld_rows, int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                         const k31_tree_dev* d_tree, cudaStream_t stream)
{
    return dsa_merge_run_strided(cand_pos, cand_key, cand_count, (size_t)ld_rows * DSA_TOPK, (size_t)ld_rows,
                                 D, M, ld_rows, sel, count, d_pos, d_blk, d_tree, stream);
}

static int dsa_merge_packed_run(const void* pack_r, size_t pack_stride_bytes, int D, int M, int ld_rows,
                                int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                                const k31_tree_dev* d_tree, cudaStream_t stream)
{
    if (!pack_r || ((uintptr_t)pack_r & 15) || (pack_stride_bytes & 15) || M < 1 || ld_rows < M) return K31_ERR_ARG;
    const size_t min_bytes = ((size_t)2 * ld_rows * DSA_TOPK + (size_t)ld_rows) * 4;
    if (pack_stride_bytes < min_bytes) return K31_ERR_ARG;
    const int32_t* cpos = (const int32_t*)pack_r;
    const uint32_t* ckey = (const uint32_t*)pack_r + (size_t)ld_rows * DSA_TOPK;
    const int32_t* ccnt = (const int32_t*)pack_r + (size_t)2 * ld_rows * DSA_TOPK;
    const size_t wstr = pack_stride_bytes >> 2;
    return dsa_merge_run_strided(cpos, ckey, ccnt, wstr, wstr, D, M, ld_rows, sel, count, d_pos, d_blk, d_tree, stream);
}

extern "C" int k31_dsa_select_merge_packed_tree(const void* pack_r, size_t pack_stride_bytes, int D, int M,
                                                const k31_tree_dev* d_tree, int32_t* sel, int32_t* count,
                                                const int* d_pos, void* ws, cudaStream_t stream)
{
    (void)ws;
    return dsa_merge_packed_run(pack_r, pack_stride_bytes, D, M, M, sel, count, d_pos, 0, d_tree, stream);
}

extern "C" int k31_dsa_select_merge_packed_ld(const void* pack_r, size_t pack_stride_bytes, int D, int M, int ld_rows,
                                              int32_t* sel, int32_t* count, const int* d_pos, void* ws,
                                              cudaStream_t stream)
{
    (void)ws;
    return dsa_merge_packed_run(pack_r, pack_stride_bytes, D, M, ld_rows, sel, count, d_pos, 0, 0, stream);
}

extern "C" int k31_dsa_select_merge_packed_blk(const void* pack_r, size_t pack_stride_bytes, int D, int M, int ld_rows,
                                               int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                                               cudaStream_t stream)
{
    if (!d_blk) return K31_ERR_ARG;
    return dsa_merge_packed_run(pack_r, pack_stride_bytes, D, M, ld_rows, sel, count, d_pos, d_blk, 0, stream);
}

extern "C" int k31_dsa_select_merge_ld(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D,
                                       int M, int ld_rows, int32_t* sel, int32_t* count, const int* d_pos, void* ws,
                                       cudaStream_t stream)
{
    (void)ws;
    return dsa_merge_run(cand_pos, cand_key, cand_count, D, M, ld_rows, sel, count, d_pos, 0, 0, stream);
}

extern "C" int k31_dsa_select_merge_blk(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D,
                                        int M, int ld_rows, int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                                        cudaStream_t stream)
{
    if (!d_blk) return K31_ERR_ARG;
    return dsa_merge_run(cand_pos, cand_key, cand_count, D, M, ld_rows, sel, count, d_pos, d_blk, 0, stream);
}

extern "C" int k31_dsa_select_merge_tree(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D,
                                         int M, const k31_tree_dev* d_tree, int32_t* sel, int32_t* count, const int* d_pos,
                                         void* ws, cudaStream_t stream)
{
    (void)ws;
    return dsa_merge_run(cand_pos, cand_key, cand_count, D, M, M, sel, count, d_pos, 0, d_tree, stream);
}

extern "C" int k31_dsa_select_merge(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D,
                                    int M, int32_t* sel, int32_t* count, const int* d_pos, void* ws, cudaStream_t stream)
{
    return dsa_merge_run(cand_pos, cand_key, cand_count, D, M, M, sel, count, d_pos, 0, 0, stream);
}

extern "C" int k31_dsa_sel_local(const int32_t* sel, const int32_t* count, int M, int sel_ld, int D, int j,
                                 int32_t* sel_local, int32_t* count_local, cudaStream_t stream)
{
    const int ld = dsa_lg(D);
    if (!sel || !count || !sel_local || !count_local || M < 1 || sel_ld < DSA_TOPK || (sel_ld & 3) || ld < 0 || j < 0 ||
        j >= D) return K31_ERR_ARG;
    if (((uintptr_t)sel & 15) || ((uintptr_t)sel_local & 15)) return K31_ERR_ARG;
    dsa_sel_local_kernel<<<M, 256, 0, stream>>>(sel, count, sel_ld, ld, j, sel_local, count_local);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}
