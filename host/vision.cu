// vision.cu: Native C++/CUDA MoonViT (27-layer) + PatchMergerV2 for Kimi-K3.1-Pro (sm_121a).
#include "vision.h"
#include "st.h"
#include "../kernels/mla/mla_dev.cuh"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

typedef __nv_bfloat16 BF16;

// Exact PyTorch nn.RMSNorm(1024, eps=None) fp32 machine epsilon vs projector_ln_eps = 1e-5
#define VIS_RMS_EPS   1.1920928955078125e-7f
#define PROJ_RMS_EPS  1e-5f

// Static workspace sizing: P_STATIC = 6144 patches (1536 visual tokens) -> 93 MiB static scratch
#define VIS_P_STATIC  6144
#define VIS_TILE_P    4096
#define VIS_TILE_V    2048

struct vis_block_w {
    const BF16* norm0;   // [1024]
    const BF16* wqkv;    // [4608, 1024] -> Q [0..1535], K [1536..3071], V [3072..4607]
    const BF16* wo;      // [1024, 1536]
    const BF16* norm1;   // [1024]
    const BF16* fc0;     // [4096, 1024]
    const BF16* fc1;     // [1024, 4096]
};

struct vis_patch_coord {
    int16_t row;
    int16_t col;
};

struct vis_qtile_desc {
    int32_t seg_s0;    // start patch index of this image in d_kv
    int32_t seg_len;   // total patches (t*h*w) of this image
    int32_t q_local0;  // start row in Q_tile [0 .. M_q)
    int32_t q_rows;    // valid query rows in this 64-row tile (1 .. 64)
};

struct k31_vision {
    cublasHandle_t cb;
    int own_cb;
    void* d_weights;
    size_t weight_bytes;

    const BF16* patch_proj;      // [1024, 588]
    const BF16* pos_emb;         // [64, 64, 1024]
    vis_block_w blk[K31_VIS_LAYERS];
    const BF16* final_norm;      // [1024]
    const BF16* proj0;           // [4096, 4096]
    const BF16* proj2;           // [7168, 4096]
    const BF16* post_norm;       // [7168]

    // Static workspace (~94 MiB)
    void* d_ws;
    size_t ws_bytes;
    BF16* d_x;                   // [VIS_P_STATIC, 1024]  (12 MiB)
    BF16* d_xn;                  // [VIS_P_STATIC, 1024]  (12 MiB)
    BF16* d_kv;                  // [VIS_P_STATIC, 3072]  (36 MiB)
    BF16* d_tile;                // [VIS_TILE_P, 4096]    (32 MiB)
    BF16* d_in_stage;            // [VIS_TILE_P, 588]     (~4.6 MiB, reused inside d_tile during patch_embed)
    vis_patch_coord* d_coords;   // [65536]               (256 KiB)
    vis_qtile_desc*  d_qtiles;   // [2048]                (32 KiB)
    int32_t*         d_merge_map;// [16384 * 4]           (256 KiB)

    void* h_pin;
    size_t pin_bytes;
};

static __device__ __forceinline__ float bf2f(BF16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ BF16  f2bf(float x) { return __float2bfloat16(x); }

// ------------------------------------------------------------------------------------------------ CUDA kernels

// 1. Bilinear interpolation (align_corners=False) of [64, 64, 1024] pos_emb added to X [P_img, 1024].
// Supports t >= 1 (for t == 1: pure 2D pos_emb; for t > 1: adds 1D sincos temporal pos_emb).
__global__ void k_vis_pos_interp_add(BF16* __restrict__ x, const BF16* __restrict__ pos64,
                                     int T, int H, int W) {
    const int p = blockIdx.x;   // 0 .. T*H*W - 1
    const int HW = H * W;
    const int frame = p / HW;
    const int rem = p - frame * HW;
    const int r = rem / W, c = rem - r * W;

    float wy0 = 1.0f, wy1 = 0.0f, wx0 = 1.0f, wx1 = 0.0f;
    int y0 = r, y1 = r, x0 = c, x1 = c;
    if (H != 64 || W != 64) {
        const float ry = ((float)r + 0.5f) * (64.0f / (float)H) - 0.5f;
        const float rx = ((float)c + 0.5f) * (64.0f / (float)W) - 0.5f;
        if (ry <= 0.0f) { y0 = 0; y1 = 0; wy1 = 0.0f; wy0 = 1.0f; }
        else if (ry >= 63.0f) { y0 = 63; y1 = 63; wy1 = 0.0f; wy0 = 1.0f; }
        else { y0 = (int)floorf(ry); y1 = y0 + 1; wy1 = ry - (float)y0; wy0 = 1.0f - wy1; }

        if (rx <= 0.0f) { x0 = 0; x1 = 0; wx1 = 0.0f; wx0 = 1.0f; }
        else if (rx >= 63.0f) { x0 = 63; x1 = 63; wx1 = 0.0f; wx0 = 1.0f; }
        else { x0 = (int)floorf(rx); x1 = x0 + 1; wx1 = rx - (float)x0; wx0 = 1.0f - wx1; }
    }

    const BF16* p00 = pos64 + ((y0 * 64 + x0) * K31_VIS_DIM);
    const BF16* p01 = pos64 + ((y0 * 64 + x1) * K31_VIS_DIM);
    const BF16* p10 = pos64 + ((y1 * 64 + x0) * K31_VIS_DIM);
    const BF16* p11 = pos64 + ((y1 * 64 + x1) * K31_VIS_DIM);
    BF16* row = x + (size_t)p * K31_VIS_DIM;

    for (int d = threadIdx.x; d < K31_VIS_DIM; d += blockDim.x) {
        float pe;
        if (H == 64 && W == 64) {
            pe = bf2f(p00[d]);
        } else {
            const float v0 = wx0 * bf2f(p00[d]) + wx1 * bf2f(p01[d]);
            const float v1 = wx0 * bf2f(p10[d]) + wx1 * bf2f(p11[d]);
            pe = bf2f(f2bf(wy0 * v0 + wy1 * v1));
        }
        if (T > 1) {
            const int half = K31_VIS_DIM / 2;
            const int k = d < half ? d : (d - half);
            const float omega = 1.0f / powf(10000.0f, (float)k / (float)half);
            const float ang = (float)frame * omega;
            pe += (d < half) ? sinf(ang) : cosf(ang);
        }
        row[d] = f2bf(bf2f(row[d]) + pe);
    }
}

// 2. Generic BF16 RMSNorm (1 block per row, 256 threads; supports in-place x == y).
__global__ void k_vis_rmsnorm(const BF16* x, const BF16* __restrict__ w,
                              BF16* y, int D, float eps) {
    __shared__ float ssum[8];
    const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const BF16* xr = x + (size_t)m * D;
    BF16* yr = y + (size_t)m * D;

    float acc = 0.0f;
    for (int j = tid; j < D; j += 256) {
        const float v = bf2f(xr[j]);
        acc += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) ssum[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? ssum[lane] : 0.0f;
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) ssum[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    const float rrms = ssum[0];
    for (int j = tid; j < D; j += 256) {
        yr[j] = f2bf(bf2f(xr[j]) * rrms * bf2f(w[j]));
    }
}

// 3. 2D Interleaved RoPE (Rope2DPosEmbRepeated, dim=128, theta=10000):
// For each head h in 0..11 and frequency index k in 0..31:
//   channels (4k+0, 4k+1) rotate by col * inv_freq[k]
//   channels (4k+2, 4k+3) rotate by row * inv_freq[k]
// Grid: (rows * 12), blockDim = 32 (lane k = 0..31 handles 4 channels 4k..4k+3).
__global__ void k_vis_rope2d(BF16* __restrict__ data, int ld_row,
                             const vis_patch_coord* __restrict__ coords) {
    const int rh = blockIdx.x;
    const int r = rh / K31_VIS_HEADS;
    const int h = rh - r * K31_VIS_HEADS;
    const int k = threadIdx.x;   // 0 .. 31

    const vis_patch_coord rc = coords[r];
    const float inv = 1.0f / powf(10000.0f, (float)(4 * k) / 128.0f);
    float sx, cx, sy, cy;
    sincosf((float)rc.col * inv, &sx, &cx);
    sincosf((float)rc.row * inv, &sy, &cy);

    BF16* p = data + (size_t)r * ld_row + h * K31_VIS_HD + 4 * k;
    const float x0 = bf2f(p[0]), x1 = bf2f(p[1]);
    const float y0 = bf2f(p[2]), y1 = bf2f(p[3]);
    p[0] = f2bf(x0 * cx - x1 * sx);
    p[1] = f2bf(x0 * sx + x1 * cx);
    p[2] = f2bf(y0 * cy - y1 * sy);
    p[3] = f2bf(y0 * sy + y1 * cy);
}

// 4. Online-Softmax Tensor Core FlashAttention-2 (sm_121a, 12 heads, head_dim = 128, non-causal per image segment).
// Based on kernels/mla/mla.cu mma16816 + cp.async pipeline (0 bytes attention score matrix).
#define VFA_BKV     64
#define VFA_LD      (K31_VIS_HD + 8)   // 136 BF16 elements (272 B, conflict-free ldmatrix)
#define VFA_ELEMS   (VFA_BKV * VFA_LD)
#define VFA_SMEM    (2 * VFA_ELEMS * 2) // 34,816 B -> 2 blocks/SM
#define VFA_WARPS   4
#define VFA_THREADS 128

static __device__ __forceinline__ void vfa_load_qfrag(const BF16* qh, int q_ld, int r0, int q_rows, int tq, uint32_t (*qf)[4]) {
    const int r1 = r0 + 8;
    const bool ok0 = r0 < q_rows, ok1 = r1 < q_rows;
    const uint32_t* p0 = (const uint32_t*)(qh + (size_t)(ok0 ? r0 : 0) * q_ld) + tq;
    const uint32_t* p1 = (const uint32_t*)(qh + (size_t)(ok1 ? r1 : 0) * q_ld) + tq;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qf[ks][0] = ok0 ? __ldg(p0 + 8 * ks) : 0u;
        qf[ks][1] = ok1 ? __ldg(p1 + 8 * ks) : 0u;
        qf[ks][2] = ok0 ? __ldg(p0 + 8 * ks + 4) : 0u;
        qf[ks][3] = ok1 ? __ldg(p1 + 8 * ks + 4) : 0u;
    }
}

static __device__ __forceinline__ void vfa_load_tile128(const BF16* src_h, int src_ld, int p0, int C,
                                                        BF16* dst_s, int tid) {
    // 64 rows * 16 chunks of 8 BF16 (16 B) = 1024 chunks across 128 threads (8 cp.async per thread)
#pragma unroll
    for (int c = tid; c < VFA_BKV * 16; c += VFA_THREADS) {
        const int r = c >> 4, ch = c & 15, p = p0 + r;
        const bool ok = p < C;
        cp16(smem_u32(dst_s + r * VFA_LD + ch * 8), src_h + (size_t)(ok ? p : 0) * src_ld + ch * 8, ok ? 16 : 0);
    }
}

__global__ void __launch_bounds__(VFA_THREADS, 2)
k_vis_fa2_hd128(const BF16* __restrict__ q_base, int q_ld,
                const BF16* __restrict__ kv_base, int kv_ld,
                BF16* __restrict__ out_base, int out_ld,
                const vis_qtile_desc* __restrict__ qtiles, float sl2) {
    __shared__ __align__(128) unsigned char smem[VFA_SMEM];
    BF16* Ks = (BF16*)smem;
    BF16* Vs = Ks + VFA_ELEMS;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x % K31_VIS_HEADS;
    const vis_qtile_desc td = qtiles[blockIdx.x / K31_VIS_HEADS];
    const int C = td.seg_len;
    const int q_rows = td.q_rows;
    const int ntiles = (C + VFA_BKV - 1) / VFA_BKV;

    const BF16* qh  = q_base   + (size_t)td.q_local0 * q_ld + h * K31_VIS_HD;
    const BF16* kh  = kv_base  + (size_t)td.seg_s0 * kv_ld  + h * K31_VIS_HD;
    const BF16* vh  = kv_base  + (size_t)td.seg_s0 * kv_ld  + K31_VIS_QKV + h * K31_VIS_HD;
    BF16*       outh = out_base + (size_t)td.q_local0 * out_ld + h * K31_VIS_HD;

    vfa_load_tile128(kh, kv_ld, 0, C, Ks, tid);
    cp_commit();

    uint32_t qf[8][4];
    vfa_load_qfrag(qh, q_ld, warp * 16 + g, q_rows, tq, qf);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const int krow = (lane & 7) + (lane >> 4) * 8, kcol = ((lane >> 3) & 1) * 8;
    const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;

    for (int j = 0; j < ntiles; ++j) {
        const int kp0 = j * VFA_BKV;
        vfa_load_tile128(vh, kv_ld, kp0, C, Vs, tid);
        cp_commit();
        cp_wait1();   // K(j) arrived
        __syncthreads();

        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                ldsm4(b, smem_u32(Ks + (np * 16 + krow) * VFA_LD + ks * 16 + kcol));
                mma16816(s[2 * np],     qf[ks], b[0], b[1]);
                mma16816(s[2 * np + 1], qf[ks], b[2], b[3]);
            }
        }

        const bool need_mask = (kp0 + VFA_BKV > C);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = s[nt][e] * sl2;
                if (need_mask) {
                    const int kp = kp0 + nt * 8 + tq * 2 + (e & 1);
                    if (kp >= C) x = -INFINITY;
                }
                s[nt][e] = x;
            }
        }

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
        m0 = mn0; m1 = mn1;

        uint32_t pa[4][4];
        float rs0 = 0.0f, rs1 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float e0 = exp2f(s[2 * kk][0] - mu0),     e1 = exp2f(s[2 * kk][1] - mu0);
            const float e2 = exp2f(s[2 * kk][2] - mu1),     e3 = exp2f(s[2 * kk][3] - mu1);
            const float e4 = exp2f(s[2 * kk + 1][0] - mu0), e5 = exp2f(s[2 * kk + 1][1] - mu0);
            const float e6 = exp2f(s[2 * kk + 1][2] - mu1), e7 = exp2f(s[2 * kk + 1][3] - mu1);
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
            o[i][0] *= al0; o[i][1] *= al0;
            o[i][2] *= al1; o[i][3] *= al1;
        }

        cp_wait0();   // V(j) arrived
        __syncthreads();
        if (j + 1 < ntiles) {
            vfa_load_tile128(kh, kv_ld, kp0 + VFA_BKV, C, Ks, tid);
            cp_commit();
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                ldsm4t(b, smem_u32(Vs + (kk * 16 + vrow) * VFA_LD + dp * 16 + vcol));
                mma16816(o[2 * dp],     pa[kk], b[0], b[1]);
                mma16816(o[2 * dp + 1], pa[kk], b[2], b[3]);
            }
        }
        __syncthreads();
    }
    cp_wait0();

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;

    const int r0 = warp * 16 + g, r1 = r0 + 8;
    BF16* o0 = outh + (size_t)r0 * out_ld + tq * 2;
    BF16* o1 = outh + (size_t)r1 * out_ld + tq * 2;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (r0 < q_rows) *(uint32_t*)(o0 + i * 8) = pack_bf16(o[i][0] * i0, o[i][1] * i0);
        if (r1 < q_rows) *(uint32_t*)(o1 + i * 8) = pack_bf16(o[i][2] * i1, o[i][3] * i1);
    }
}

// 5. Activations, residual add, and sd2_tpool 2x2 spatial merge (+ optional temporal mean).
__global__ void k_vis_add_bf16(BF16* __restrict__ dst, const BF16* __restrict__ add, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f2bf(bf2f(dst[i]) + bf2f(add[i]));
}

__global__ void k_vis_gelu_tanh(BF16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bf2f(x[i]);
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = f2bf(0.5f * v * (1.0f + tanhf(inner)));
    }
}

__global__ void k_vis_gelu_erf(BF16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = bf2f(x[i]);
        x[i] = f2bf(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// Each visual output token v in [0..N_vis) gathers 4 spatial patches (2r,2c), (2r,2c+1), (2r+1,2c), (2r+1,2c+1)
// (averaged over T frames if T > 1, encoded in merge_map[v*5 + 0..4] = {p00, p01, p10, p11, T | (HW << 16)}?
// Simpler: merge_map[v*4 + q] = base patch index for quadrant q in 0..3; T_stride stored per image or T=1 fast path!).
__global__ void k_vis_sd2_tpool_merge(const BF16* __restrict__ x, const int32_t* __restrict__ merge_idx4,
                                      int t_frames, int hw_stride, BF16* __restrict__ out4096) {
    const int v = blockIdx.x;   // 0 .. n_vis_img - 1
    BF16* dst = out4096 + (size_t)v * K31_VIS_MERGE_DIM;
    for (int j = threadIdx.x; j < K31_VIS_MERGE_DIM; j += blockDim.x) {
        const int q = j >> 10;          // 0..3
        const int d = j & 1023;         // 0..1023
        const int p0 = merge_idx4[v * 4 + q];
        if (t_frames <= 1) {
            dst[j] = x[(size_t)p0 * K31_VIS_DIM + d];
        } else {
            float acc = 0.0f;
            for (int tf = 0; tf < t_frames; ++tf)
                acc += bf2f(x[(size_t)(p0 + tf * hw_stride) * K31_VIS_DIM + d]);
            dst[j] = f2bf(acc / (float)t_frames);
        }
    }
}

// ------------------------------------------------------------------------------------------------ Host driver

int k31_vision_pick_rank(int world) {
    if (const char* e = getenv("K31_VISION_RANK")) {
        int r = atoi(e);
        if (r >= 0 && r < (world > 0 ? world : 1)) return r;
    }
    return (world > 1) ? 1 : 0;
}

static int vis_gemm_bf16(cublasHandle_t cb, const BF16* A_row, int ldx, int M, int K,
                         const BF16* W_row, int ldw, int N, BF16* Y_row, int ldy, cudaStream_t s) {
    const float one = 1.0f, zero = 0.0f;
    if (cublasSetStream(cb, s) != CUBLAS_STATUS_SUCCESS) return -1;
    // Row-major Y[M, N] = A[M, K] * W[N, K]^T  <=>  Col-major Y^T[N, M] = W^T[K, N]^T * A^T[K, M]
    cublasStatus_t st = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                                     N, M, K,
                                     &one,
                                     W_row, CUDA_R_16BF, ldw,
                                     A_row, CUDA_R_16BF, ldx,
                                     &zero,
                                     Y_row, CUDA_R_16BF, ldy,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}

static bool vis_validate_tensor(const st_file& f, const char* name,
                                int ndims, int64_t d0, int64_t d1 = 1, int64_t d2 = 1, int64_t d3 = 1) {
    auto it = f.tensors.find(name);
    if (it == f.tensors.end()) {
        fprintf(stderr, "[vision] missing tensor %s\n", name);
        return false;
    }
    const st_tensor& t = it->second;
    const int64_t want[4] = {d0, d1, d2, d3};
    bool ok = (t.dtype == "BF16" && (int)t.shape.size() == ndims);
    int64_t elems = 1;
    for (int i = 0; ok && i < ndims; ++i) {
        if (t.shape[(size_t)i] != want[i]) ok = false;
        elems *= want[i];
    }
    const int64_t need_bytes = elems * 2;
    if (!ok || t.begin < 0 || t.end < t.begin || t.end > f.data_bytes || (t.end - t.begin) != need_bytes) {
        fprintf(stderr, "[vision] tensor %s shape/dtype/range mismatch (got %s dims=%zu range=[%lld,%lld)/%lld)\n",
                name, t.dtype.c_str(), t.shape.size(), (long long)t.begin, (long long)t.end, (long long)f.data_bytes);
        return false;
    }
    return true;
}

static const BF16* vis_get_tensor(const st_file& f, const void* d_base, const char* name,
                                  int ndims, int64_t d0, int64_t d1 = 1, int64_t d2 = 1, int64_t d3 = 1) {
    if (!d_base || !vis_validate_tensor(f, name, ndims, d0, d1, d2, d3)) return 0;
    return (const BF16*)((const char*)d_base + f.tensors.find(name)->second.begin);
}

static int vis_check_header(const st_file& f) {
    if (!vis_validate_tensor(f, "vision_tower.patch_embed.proj.weight", 4, 1024, 3, 14, 14)) return -1;
    if (!vis_validate_tensor(f, "vision_tower.patch_embed.pos_emb.weight", 3, 64, 64, 1024)) return -1;
    if (!vis_validate_tensor(f, "vision_tower.encoder.final_layernorm.weight", 1, 1024)) return -1;
    if (!vis_validate_tensor(f, "mm_projector.proj.0.weight", 2, 4096, 4096)) return -1;
    if (!vis_validate_tensor(f, "mm_projector.proj.2.weight", 2, 7168, 4096)) return -1;
    if (!vis_validate_tensor(f, "mm_projector.post_norm.weight", 1, 7168)) return -1;
    for (int l = 0; l < K31_VIS_LAYERS; ++l) {
        char nm[96];
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.norm0.weight", l);
        if (!vis_validate_tensor(f, nm, 1, 1024)) return -1;
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.wqkv.weight", l);
        if (!vis_validate_tensor(f, nm, 2, 4608, 1024)) return -1;
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.wo.weight", l);
        if (!vis_validate_tensor(f, nm, 2, 1024, 1536)) return -1;
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.norm1.weight", l);
        if (!vis_validate_tensor(f, nm, 1, 1024)) return -1;
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.mlp.fc0.weight", l);
        if (!vis_validate_tensor(f, nm, 2, 4096, 1024)) return -1;
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.mlp.fc1.weight", l);
        if (!vis_validate_tensor(f, nm, 2, 1024, 4096)) return -1;
    }
    return 0;
}

int k31_vision_validate(const char* safetensors_path, size_t* out_weight_bytes) {
    if (!safetensors_path || !*safetensors_path) return -1;
    st_file f;
    if (st_open(safetensors_path, &f)) return -1;
    if (vis_check_header(f)) return -1;
    if (out_weight_bytes) *out_weight_bytes = (size_t)f.data_bytes;
    return 0;
}

k31_vision* k31_vision_load(const char* safetensors_path, cublasHandle_t cb) {
    if (!safetensors_path || !*safetensors_path) return 0;
    st_file f;
    if (st_open(safetensors_path, &f)) {
        fprintf(stderr, "[vision] cannot open %s\n", safetensors_path);
        return 0;
    }
    k31_vision* V = (k31_vision*)calloc(1, sizeof(k31_vision));
    if (!V) return 0;
    if (cb) {
        V->cb = cb;
        V->own_cb = 0;
    } else {
        if (cublasCreate(&V->cb) != CUBLAS_STATUS_SUCCESS) { free(V); return 0; }
        V->own_cb = 1;
    }

    V->pin_bytes = (size_t)16 << 20;
    if (cudaMallocHost(&V->h_pin, V->pin_bytes) != cudaSuccess) { k31_vision_free(V); return 0; }

    V->weight_bytes = (size_t)f.data_bytes;
    if (cudaMalloc(&V->d_weights, V->weight_bytes) != cudaSuccess) {
        fprintf(stderr, "[vision] cudaMalloc weights %.1f MiB failed\n", V->weight_bytes / (1024.0 * 1024.0));
        k31_vision_free(V);
        return 0;
    }
    if (st_load_data(&f, V->d_weights, V->h_pin, V->pin_bytes)) {
        fprintf(stderr, "[vision] st_load_data failed for %s\n", safetensors_path);
        k31_vision_free(V);
        return 0;
    }

    V->patch_proj = vis_get_tensor(f, V->d_weights, "vision_tower.patch_embed.proj.weight", 4, 1024, 3, 14, 14);
    V->pos_emb    = vis_get_tensor(f, V->d_weights, "vision_tower.patch_embed.pos_emb.weight", 3, 64, 64, 1024);
    V->final_norm = vis_get_tensor(f, V->d_weights, "vision_tower.encoder.final_layernorm.weight", 1, 1024);
    V->proj0      = vis_get_tensor(f, V->d_weights, "mm_projector.proj.0.weight", 2, 4096, 4096);
    V->proj2      = vis_get_tensor(f, V->d_weights, "mm_projector.proj.2.weight", 2, 7168, 4096);
    V->post_norm  = vis_get_tensor(f, V->d_weights, "mm_projector.post_norm.weight", 1, 7168);
    if (!V->patch_proj || !V->pos_emb || !V->final_norm || !V->proj0 || !V->proj2 || !V->post_norm) {
        k31_vision_free(V);
        return 0;
    }
    for (int l = 0; l < K31_VIS_LAYERS; ++l) {
        char nm[96];
        vis_block_w& b = V->blk[l];
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.norm0.weight", l);
        b.norm0 = vis_get_tensor(f, V->d_weights, nm, 1, 1024);
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.wqkv.weight", l);
        b.wqkv  = vis_get_tensor(f, V->d_weights, nm, 2, 4608, 1024);
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.wo.weight", l);
        b.wo    = vis_get_tensor(f, V->d_weights, nm, 2, 1024, 1536);
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.norm1.weight", l);
        b.norm1 = vis_get_tensor(f, V->d_weights, nm, 1, 1024);
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.mlp.fc0.weight", l);
        b.fc0   = vis_get_tensor(f, V->d_weights, nm, 2, 4096, 1024);
        snprintf(nm, sizeof nm, "vision_tower.encoder.blocks.%d.mlp.fc1.weight", l);
        b.fc1   = vis_get_tensor(f, V->d_weights, nm, 2, 1024, 4096);
        if (!b.norm0 || !b.wqkv || !b.wo || !b.norm1 || !b.fc0 || !b.fc1) {
            k31_vision_free(V);
            return 0;
        }
    }

    // Allocate static workspace: d_x (12 MiB) + d_xn (12 MiB) + d_kv (36 MiB) + d_tile (32 MiB) + metadata (544 KiB) = 92.53 MiB
    const size_t bx    = (size_t)VIS_P_STATIC * K31_VIS_DIM * sizeof(BF16);
    const size_t bxn   = (size_t)VIS_P_STATIC * K31_VIS_DIM * sizeof(BF16);
    const size_t bkv   = (size_t)VIS_P_STATIC * (2 * K31_VIS_QKV) * sizeof(BF16);
    const size_t btile = (size_t)VIS_TILE_P * K31_VIS_MLP * sizeof(BF16);
    const size_t bcrd  = (size_t)65536 * sizeof(vis_patch_coord);
    const size_t bqt   = (size_t)2048 * sizeof(vis_qtile_desc);
    const size_t bmrg  = (size_t)16384 * 4 * sizeof(int32_t);
    V->ws_bytes = bx + bxn + bkv + btile + bcrd + bqt + bmrg;
    if (cudaMalloc(&V->d_ws, V->ws_bytes) != cudaSuccess) {
        fprintf(stderr, "[vision] cudaMalloc workspace %.1f MiB failed\n", V->ws_bytes / (1024.0 * 1024.0));
        k31_vision_free(V);
        return 0;
    }
    char* p = (char*)V->d_ws;
    V->d_x         = (BF16*)p; p += bx;
    V->d_xn        = (BF16*)p; p += bxn;
    V->d_kv        = (BF16*)p; p += bkv;
    V->d_tile      = (BF16*)p; p += btile;
    V->d_in_stage  = V->d_tile; // reused during patch_embed before transformer layers run
    V->d_coords    = (vis_patch_coord*)p; p += bcrd;
    V->d_qtiles    = (vis_qtile_desc*)p;  p += bqt;
    V->d_merge_map = (int32_t*)p;         p += bmrg;

    return V;
}

void k31_vision_free(k31_vision* V) {
    if (!V) return;
    if (V->d_ws) cudaFree(V->d_ws);
    if (V->d_weights) cudaFree(V->d_weights);
    if (V->h_pin) cudaFreeHost(V->h_pin);
    if (V->own_cb && V->cb) cublasDestroy(V->cb);
    free(V);
}

// Encode a contiguous sub-batch of images imgs[0..nb-1] whose total patches P <= P_cap.
static int vis_encode_group(k31_vision* V, const BF16* patches_bf16, int patches_on_device,
                            const k31_vis_thw* imgs, int nb,
                            BF16* d_x, BF16* d_xn, BF16* d_kv,
                            BF16* d_out_vis, cudaStream_t s) {
    int total_p = 0, total_v = 0;
    for (int i = 0; i < nb; ++i) {
        const int t = imgs[i].t, h = imgs[i].h, w = imgs[i].w;
        if (t < 1 || t > 4 || h < 2 || h > 512 || (h & 1) || w < 2 || w > 512 || (w & 1)) {
            fprintf(stderr, "[vision] invalid grid_thw=(%d,%d,%d)\n", t, h, w);
            return -1;
        }
        total_p += t * h * w;
        total_v += (h / 2) * (w / 2);
    }
    if (total_p <= 0 || total_p > 65536) return -1;

    // 1. Patch projection: [total_p, 588] @ patch_proj^T -> d_x [total_p, 1024]
    if (patches_on_device) {
        if (vis_gemm_bf16(V->cb, patches_bf16, K31_VIS_PATCH_DIM, total_p, K31_VIS_PATCH_DIM,
                          V->patch_proj, K31_VIS_PATCH_DIM, K31_VIS_DIM, d_x, K31_VIS_DIM, s)) return -1;
    } else {
        for (int p0 = 0; p0 < total_p; p0 += VIS_TILE_P) {
            const int m = (total_p - p0 < VIS_TILE_P) ? (total_p - p0) : VIS_TILE_P;
            const size_t bytes = (size_t)m * K31_VIS_PATCH_DIM * sizeof(BF16);
            memcpy(V->h_pin, patches_bf16 + (size_t)p0 * K31_VIS_PATCH_DIM, bytes);
            if (cudaMemcpyAsync(V->d_in_stage, V->h_pin, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
            if (vis_gemm_bf16(V->cb, V->d_in_stage, K31_VIS_PATCH_DIM, m, K31_VIS_PATCH_DIM,
                              V->patch_proj, K31_VIS_PATCH_DIM, K31_VIS_DIM,
                              d_x + (size_t)p0 * K31_VIS_DIM, K31_VIS_DIM, s)) return -1;
            if (p0 + m < total_p) {
                if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
            }
        }
    }

    // 2. Add 2D (+ optional temporal) bilinear pos_emb per image & upload 2D RoPE coordinates + merge indices
    std::vector<vis_patch_coord> h_coords((size_t)total_p);
    std::vector<int32_t> h_merge((size_t)total_v * 4);
    int p_off = 0, v_off = 0;
    for (int i = 0; i < nb; ++i) {
        const int t = imgs[i].t, h = imgs[i].h, w = imgs[i].w;
        const int p_img = t * h * w;
        k_vis_pos_interp_add<<<p_img, 256, 0, s>>>(d_x + (size_t)p_off * K31_VIS_DIM, V->pos_emb, t, h, w);
        for (int tf = 0; tf < t; ++tf) {
            for (int r = 0; r < h; ++r) {
                for (int c = 0; c < w; ++c) {
                    vis_patch_coord& pc = h_coords[(size_t)(p_off + tf * h * w + r * w + c)];
                    pc.row = (int16_t)r;
                    pc.col = (int16_t)c;
                }
            }
        }
        const int nh = h / 2, nw = w / 2;
        for (int mr = 0; mr < nh; ++mr) {
            for (int mc = 0; mc < nw; ++mc) {
                const int mv = v_off + mr * nw + mc;
                h_merge[(size_t)mv * 4 + 0] = p_off + (2 * mr)     * w + (2 * mc);
                h_merge[(size_t)mv * 4 + 1] = p_off + (2 * mr)     * w + (2 * mc + 1);
                h_merge[(size_t)mv * 4 + 2] = p_off + (2 * mr + 1) * w + (2 * mc);
                h_merge[(size_t)mv * 4 + 3] = p_off + (2 * mr + 1) * w + (2 * mc + 1);
            }
        }
        p_off += p_img;
        v_off += nh * nw;
    }
    if (cudaMemcpyAsync(V->d_coords, h_coords.data(), (size_t)total_p * sizeof(vis_patch_coord),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
    if (cudaMemcpyAsync(V->d_merge_map, h_merge.data(), (size_t)total_v * 4 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;

    // Precompute Q-tile descriptors for each 4096-row Q chunk
    struct qchunk_plan {
        int p0, m, qt_off, qt_cnt;
    };
    std::vector<qchunk_plan> qplans;
    std::vector<vis_qtile_desc> all_qtiles;
    for (int qp0 = 0; qp0 < total_p; qp0 += VIS_TILE_P) {
        const int qm = (total_p - qp0 < VIS_TILE_P) ? (total_p - qp0) : VIS_TILE_P;
        const int qp1 = qp0 + qm;
        const int qt_off = (int)all_qtiles.size();
        int seg_s0 = 0;
        for (int i = 0; i < nb; ++i) {
            const int seg_len = imgs[i].t * imgs[i].h * imgs[i].w;
            const int seg_s1 = seg_s0 + seg_len;
            const int lo = qp0 > seg_s0 ? qp0 : seg_s0;
            const int hi = qp1 < seg_s1 ? qp1 : seg_s1;
            for (int qg = lo; qg < hi; qg += 64) {
                vis_qtile_desc td;
                td.seg_s0   = seg_s0;
                td.seg_len  = seg_len;
                td.q_local0 = qg - qp0;
                td.q_rows   = (hi - qg < 64) ? (hi - qg) : 64;
                all_qtiles.push_back(td);
            }
            seg_s0 = seg_s1;
        }
        qplans.push_back({qp0, qm, qt_off, (int)all_qtiles.size() - qt_off});
    }
    if (all_qtiles.size() > 2048) return -1;
    if (cudaMemcpyAsync(V->d_qtiles, all_qtiles.data(), all_qtiles.size() * sizeof(vis_qtile_desc),
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;

    // d_tile (32 MiB) sub-slices during Attention:
    //   d_q  [VIS_TILE_P, 1536] = 12 MiB
    //   d_ao [VIS_TILE_P, 1536] = 12 MiB
    //   d_wo [VIS_TILE_P, 1024] =  8 MiB  (total = 32 MiB)
    BF16* d_q  = V->d_tile;
    BF16* d_ao = d_q  + (size_t)VIS_TILE_P * K31_VIS_QKV;
    BF16* d_wo = d_ao + (size_t)VIS_TILE_P * K31_VIS_QKV;
    const float sl2 = (1.0f / sqrtf((float)K31_VIS_HD)) * 1.4426950408889634f;

    // 3. 27x MoonViT Encoder Blocks
    for (int l = 0; l < K31_VIS_LAYERS; ++l) {
        const vis_block_w& b = V->blk[l];
        const BF16* wq   = b.wqkv;
        const BF16* wkv  = b.wqkv + (size_t)K31_VIS_QKV * K31_VIS_DIM; // contiguous [3072, 1024] for K and V

        // 3a. norm0(d_x) -> d_xn [total_p, 1024]
        k_vis_rmsnorm<<<total_p, 256, 0, s>>>(d_x, b.norm0, d_xn, K31_VIS_DIM, VIS_RMS_EPS);

        // 3b. Project K & V for all patches in the group: d_xn [total_p, 1024] @ wkv^T -> d_kv [total_p, 3072]
        if (vis_gemm_bf16(V->cb, d_xn, K31_VIS_DIM, total_p, K31_VIS_DIM,
                          wkv, K31_VIS_DIM, 2 * K31_VIS_QKV, d_kv, 2 * K31_VIS_QKV, s)) return -1;
        // Apply 2D RoPE in-place on K (first 1536 cols of d_kv, row stride 3072)
        k_vis_rope2d<<<total_p * K31_VIS_HEADS, 32, 0, s>>>(d_kv, 2 * K31_VIS_QKV, V->d_coords);

        // 3c. Tile Q in chunks of <= 4096 rows -> 2D RoPE -> FlashAttention-2 -> wo -> residual add into d_x
        for (size_t ci = 0; ci < qplans.size(); ++ci) {
            const qchunk_plan& qp = qplans[ci];
            if (vis_gemm_bf16(V->cb, d_xn + (size_t)qp.p0 * K31_VIS_DIM, K31_VIS_DIM, qp.m, K31_VIS_DIM,
                              wq, K31_VIS_DIM, K31_VIS_QKV, d_q, K31_VIS_QKV, s)) return -1;
            k_vis_rope2d<<<qp.m * K31_VIS_HEADS, 32, 0, s>>>(d_q, K31_VIS_QKV, V->d_coords + qp.p0);

            k_vis_fa2_hd128<<<qp.qt_cnt * K31_VIS_HEADS, VFA_THREADS, 0, s>>>(
                d_q, K31_VIS_QKV, d_kv, 2 * K31_VIS_QKV, d_ao, K31_VIS_QKV,
                V->d_qtiles + qp.qt_off, sl2);

            if (vis_gemm_bf16(V->cb, d_ao, K31_VIS_QKV, qp.m, K31_VIS_QKV,
                              b.wo, K31_VIS_QKV, K31_VIS_DIM, d_wo, K31_VIS_DIM, s)) return -1;
            const int64_t nel = (int64_t)qp.m * K31_VIS_DIM;
            k_vis_add_bf16<<<(unsigned)((nel + 255) / 256), 256, 0, s>>>(d_x + (size_t)qp.p0 * K31_VIS_DIM, d_wo, nel);
        }

        // 3d. MLP in chunks of <= 4096 rows: norm1 -> fc0 -> gelu_pytorch_tanh -> fc1 -> residual add
        for (int p0 = 0; p0 < total_p; p0 += VIS_TILE_P) {
            const int m = (total_p - p0 < VIS_TILE_P) ? (total_p - p0) : VIS_TILE_P;
            k_vis_rmsnorm<<<m, 256, 0, s>>>(d_x + (size_t)p0 * K31_VIS_DIM, b.norm1, d_xn, K31_VIS_DIM, VIS_RMS_EPS);
            if (vis_gemm_bf16(V->cb, d_xn, K31_VIS_DIM, m, K31_VIS_DIM,
                              b.fc0, K31_VIS_DIM, K31_VIS_MLP, V->d_tile, K31_VIS_MLP, s)) return -1;
            const int64_t n_mid = (int64_t)m * K31_VIS_MLP;
            k_vis_gelu_tanh<<<(unsigned)((n_mid + 255) / 256), 256, 0, s>>>(V->d_tile, n_mid);
            if (vis_gemm_bf16(V->cb, V->d_tile, K31_VIS_MLP, m, K31_VIS_MLP,
                              b.fc1, K31_VIS_MLP, K31_VIS_DIM, d_xn, K31_VIS_DIM, s)) return -1;
            const int64_t n_out = (int64_t)m * K31_VIS_DIM;
            k_vis_add_bf16<<<(unsigned)((n_out + 255) / 256), 256, 0, s>>>(d_x + (size_t)p0 * K31_VIS_DIM, d_xn, n_out);
        }
    }

    // 4. Final encoder RMSNorm(1024, eps=VIS_RMS_EPS) -> d_xn [total_p, 1024]
    k_vis_rmsnorm<<<total_p, 256, 0, s>>>(d_x, V->final_norm, d_xn, K31_VIS_DIM, VIS_RMS_EPS);

    // 5. sd2_tpool 2x2 spatial (+ temporal) merge into d_kv [total_v, 4096]
    // Note: total_v * 4096 <= (total_p / 4) * 4096 = total_p * 1024 <= total_p * 3072 (always fits inside d_kv!)
    BF16* d_merged = d_kv;
    int v_cur = 0;
    for (int i = 0; i < nb; ++i) {
        const int t = imgs[i].t, h = imgs[i].h, w = imgs[i].w;
        const int nv = (h / 2) * (w / 2);
        k_vis_sd2_tpool_merge<<<nv, 256, 0, s>>>(
            d_xn, V->d_merge_map + (size_t)v_cur * 4, t, h * w,
            d_merged + (size_t)v_cur * K31_VIS_MERGE_DIM);
        v_cur += nv;
    }

    // 6. PatchMergerV2 in chunks of <= 2048 visual tokens:
    //    proj.0 [4096->4096] -> exact erf GELU -> proj.2 [4096->7168] -> post_norm RMSNorm(7168, eps=1e-5)
    for (int v0 = 0; v0 < total_v; v0 += VIS_TILE_V) {
        const int mv = (total_v - v0 < VIS_TILE_V) ? (total_v - v0) : VIS_TILE_V;
        if (vis_gemm_bf16(V->cb, d_merged + (size_t)v0 * K31_VIS_MERGE_DIM, K31_VIS_MERGE_DIM,
                          mv, K31_VIS_MERGE_DIM, V->proj0, K31_VIS_MERGE_DIM, K31_VIS_MERGE_DIM,
                          V->d_tile, K31_VIS_MERGE_DIM, s)) return -1;
        const int64_t n_act = (int64_t)mv * K31_VIS_MERGE_DIM;
        k_vis_gelu_erf<<<(unsigned)((n_act + 255) / 256), 256, 0, s>>>(V->d_tile, n_act);

        BF16* out_chunk = d_out_vis + (size_t)v0 * K31_VIS_OUT_DIM;
        if (vis_gemm_bf16(V->cb, V->d_tile, K31_VIS_MERGE_DIM, mv, K31_VIS_MERGE_DIM,
                          V->proj2, K31_VIS_MERGE_DIM, K31_VIS_OUT_DIM,
                          out_chunk, K31_VIS_OUT_DIM, s)) return -1;
        k_vis_rmsnorm<<<mv, 256, 0, s>>>(out_chunk, V->post_norm, out_chunk, K31_VIS_OUT_DIM, PROJ_RMS_EPS);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int k31_vision_encode(k31_vision* V, const BF16* patches_bf16, int patches_on_device,
                      const k31_vis_thw* imgs, int n_imgs, BF16* d_out_vis, cudaStream_t stream) {
    if (!V || !patches_bf16 || !imgs || n_imgs <= 0 || !d_out_vis) return -1;

    int i = 0;
    size_t p_consumed = 0, v_written = 0;
    while (i < n_imgs) {
        const int p_first = imgs[i].t * imgs[i].h * imgs[i].w;
        if (p_first <= 0 || p_first > 65536) {
            fprintf(stderr, "[vision] image %d patch count %d out of bounds (1..65536)\n", i, p_first);
            return -1;
        }
        if (p_first > VIS_P_STATIC) {
            // Single high-res image exceeding static 6144-patch arena: transient alloc for d_x, d_xn, d_kv
            const size_t bx  = (size_t)p_first * K31_VIS_DIM * sizeof(BF16);
            const size_t bkv = (size_t)p_first * (2 * K31_VIS_QKV) * sizeof(BF16);
            void* d_tmp = 0;
            if (cudaMalloc(&d_tmp, 2 * bx + bkv) != cudaSuccess) {
                fprintf(stderr, "[vision] transient high-res alloc (%d patches) failed\n", p_first);
                return -1;
            }
            BF16* tx  = (BF16*)d_tmp;
            BF16* txn = tx + (size_t)p_first * K31_VIS_DIM;
            BF16* tkv = txn + (size_t)p_first * K31_VIS_DIM;
            const int rc = vis_encode_group(
                V, patches_bf16 + p_consumed * K31_VIS_PATCH_DIM, patches_on_device,
                &imgs[i], 1, tx, txn, tkv, d_out_vis + v_written * K31_VIS_OUT_DIM, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_tmp);
            if (rc) return rc;
            p_consumed += (size_t)p_first;
            v_written  += (size_t)(imgs[i].h / 2) * (size_t)(imgs[i].w / 2);
            i += 1;
            continue;
        }

        // Pack as many consecutive images into the static VIS_P_STATIC workspace as fit
        int nb = 0, p_grp = 0, v_grp = 0;
        while (i + nb < n_imgs) {
            const int pi = imgs[i + nb].t * imgs[i + nb].h * imgs[i + nb].w;
            if (pi <= 0 || pi > 65536) return -1;
            if (p_grp + pi > VIS_P_STATIC) break;
            p_grp += pi;
            v_grp += (imgs[i + nb].h / 2) * (imgs[i + nb].w / 2);
            nb += 1;
        }
        const int rc = vis_encode_group(
            V, patches_bf16 + p_consumed * K31_VIS_PATCH_DIM, patches_on_device,
            &imgs[i], nb, V->d_x, V->d_xn, V->d_kv, d_out_vis + v_written * K31_VIS_OUT_DIM, stream);
        if (rc) return rc;
        if (i + nb < n_imgs && cudaStreamSynchronize(stream) != cudaSuccess) return -1;
        p_consumed += (size_t)p_grp;
        v_written  += (size_t)v_grp;
        i += nb;
    }
    return 0;
}
