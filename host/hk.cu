// hk.cu: small host-owned helper kernels of the k31 engine (casts, adds, embedding, column gather, MLA K/V split,
// output gate, argmax, MoE row gather / weighted scatter-add). Better C, extern "C".
#include "k31.h"
#include "hk.h"
#include "k31_mlat12.cuh"
#include <string.h>

#define BF __nv_bfloat16

__global__ void k_f32_to_bf16(const float* in, BF* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(in[i]);
}
__global__ void k_bf16_to_f32(const BF* in, float* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}
// torch bf16 + bf16: computed in fp32, rounded once
__global__ void k_bf16_add(const BF* a, const BF* b, BF* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}
__global__ void k_embed(const int32_t* ids, int M, const BF* table, int row0, int rows, BF* out) {
    int m = blockIdx.x;
    int id = ids[m] - row0;
    for (int h = threadIdx.x; h < K31_H; h += blockDim.x)
        out[(int64_t)m * K31_H + h] = (id >= 0 && id < rows) ? table[(int64_t)id * K31_H + h] : __float2bfloat16(0.0f);
}
// src: world blocks of [M, w] (rank-major, as ncclAllGather writes them) -> dst [M, world*w]
__global__ void k_gather_cols(const BF* src, int M, int w, int world, BF* dst) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n = (int64_t)M * w * world;
    if (i >= n) return;
    int r = (int)(i / ((int64_t)M * w)); int64_t rem = i % ((int64_t)M * w);
    int m = (int)(rem / w), c = (int)(rem % w);
    dst[(int64_t)m * w * world + (int64_t)r * w + c] = src[i];
}
__global__ void k_gather_cols_f32(const float* src, int M, int w, int world, float* dst) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n = (int64_t)M * w * world;
    if (i >= n) return;
    int r = (int)(i / ((int64_t)M * w)); int64_t rem = i % ((int64_t)M * w);
    int m = (int)(rem / w), c = (int)(rem % w);
    dst[(int64_t)m * w * world + (int64_t)r * w + c] = src[i];
}
// MLA: kv [M, 12, 256] (k_nope 128 | v 128 per head), kva [M, 576] (tail = cols 512..575) -> K [M,12,192], V [M,12,128]
__global__ void k_mla_split(const BF* kv, const BF* kva, int M, BF* K, BF* V) {
    int m = blockIdx.x;
    for (int i = threadIdx.x; i < K31_HEADS_R * 256; i += blockDim.x) {
        int h = i / 256, c = i % 256;
        BF x = kv[(int64_t)m * K31_HEADS_R * 256 + i];
        if (c < 128) K[((int64_t)m * K31_HEADS_R + h) * K31_QHD + c] = x;
        else V[((int64_t)m * K31_HEADS_R + h) * K31_VHD + (c - 128)] = x;
    }
    for (int i = threadIdx.x; i < K31_HEADS_R * K31_TAIL; i += blockDim.x) {
        int h = i / K31_TAIL, c = i % K31_TAIL;
        K[((int64_t)m * K31_HEADS_R + h) * K31_QHD + 128 + c] = kva[(int64_t)m * 576 + 512 + c];
    }
}
// MLA output gate as torch bf16: s = bf16(sigmoid(g)), out = bf16(a * s)
__global__ void k_mul_sigmoid(const BF* a, const BF* g, BF* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = __bfloat162float(__float2bfloat16(1.0f / (1.0f + __expf(-__bfloat162float(g[i])))));
    out[i] = __float2bfloat16(__bfloat162float(a[i]) * s);
}
// per row: max over n logits (bf16) -> (value, global id = row offset + index); lowest index wins ties
__global__ void k_argmax(const BF* logits, int M, int n, int id0, float* val, int32_t* idx) {
    int m = blockIdx.x;
    float best = -3.0e38f; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __bfloat162float(logits[(int64_t)m * n + i]);
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[threadIdx.x] = best; si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float v = sv[threadIdx.x + s]; int j = si[threadIdx.x + s];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && j < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = j; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { val[m] = sv[0]; idx[m] = id0 + si[0]; }
}
// rows: dst[j] = src[rows[j]] for width w (bf16)
__global__ void k_gather_rows(const BF* src, const int32_t* rows, int n, int w, BF* dst) {
    int j = blockIdx.x;
    if (j >= n) return;
    int r = rows[j];
    for (int c = threadIdx.x; c < w; c += blockDim.x) dst[(int64_t)j * w + c] = src[(int64_t)r * w + c];
}
// y[rows[j]] += wgt[j] * p[j]  (fp32, width w); rows are unique within one call (one expert hits a token once)
__global__ void k_scatter_add_w(const float* p, const int32_t* rows, const float* wgt, int n, int w, float* y) {
    int j = blockIdx.x;
    if (j >= n) return;
    int r = rows[j]; float s = wgt[j];
    for (int c = threadIdx.x; c < w; c += blockDim.x) y[(int64_t)r * w + c] += s * p[(int64_t)j * w + c];
}

// y[r][c] = sum_k wgt[r*K + k] * p[inv[r*K + k]][c], k = 0..K-1 in slot order (deterministic, no atomics; overwrites y)
__global__ void k_combine_slots(const float* p, const int32_t* inv, const float* wgt, int K, int w, float* y) {
    int r = blockIdx.x;
    const int32_t* iv = inv + (int64_t)r * K; const float* wr = wgt + (int64_t)r * K;
    for (int c = threadIdx.x; c < w; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += wr[k] * p[(int64_t)iv[k] * w + c];
        y[(int64_t)r * w + c] = acc;
    }
}

// prefix = bf16(prefix + bf16(up + bf16(sh)))
__global__ void k_moe_residual(BF* prefix, const BF* up, const float* sh, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = __bfloat162float(__float2bfloat16(__bfloat162float(up[i]) + __bfloat162float(__float2bfloat16(sh[i]))));
    prefix[i] = __float2bfloat16(__bfloat162float(prefix[i]) + y);
}

// XTML special-token logit mask on the slice [id0, id0 + n) for M <= 16 decode rows:
// xmask[r] == 0: off; 1: forbid all special ids 163584..163839; 2: allow <|close|> (163588) only;
// 3: allow <|sep|> (163589) only; 4: allow <|open|> (163587) only; 5: allow [EOS]/<|end_of_msg|>/<|close|>/<|sep|> only.
__global__ void k_mask_special(BF* logits, int n, int id0, const uint8_t* xmask) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const uint8_t m = xmask[r];
    if (!m) return;
    const int j = (163584 + tid) - id0;
    if (j < 0 || j >= n) return;
    int keep = 0;
    if      (m == 2) keep = (tid == 4);
    else if (m == 3) keep = (tid == 5);
    else if (m == 4) keep = (tid == 3);
    else if (m == 5) keep = (tid == 1 || tid == 2 || tid == 4 || tid == 5);
    if (!keep) ((uint16_t*)logits)[(int64_t)r * n + j] = 0xFF80u;
}

// argmax key: (order-preserving float bits << 32) | (0xffffffff - global id): the max key is the max value, lowest id on
// a tie, so a rank-gathered max over keys is the global greedy token (and needs one all-gather of 8 bytes per row).
static __device__ __forceinline__ unsigned long long am_key(float v, int id) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xffffffffu - (unsigned)id);
}
__global__ void k_argmax_key(const BF* logits, int n, int id0, unsigned long long* key) {
    int m = blockIdx.x;
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        unsigned long long k = am_key(__bfloat162float(logits[(int64_t)m * n + i]), id0 + i);
        best = k > best ? k : best;
    }
    for (int o = 16; o > 0; o >>= 1) { unsigned long long k = __shfl_xor_sync(0xffffffffu, best, o); best = k > best ? k : best; }
    __shared__ unsigned long long sw[32];
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++) best = sw[w] > best ? sw[w] : best;
        best = sw[0] > best ? sw[0] : best;
        key[m] = best;
    }
}
// keys [W][M] (all-gathered) -> next[m] = id of the max key over ranks
__global__ void k_argmax_pick(const unsigned long long* keys, int M, int W, int32_t* next) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    unsigned long long b = 0;
    for (int w = 0; w < W; w++) { unsigned long long k = keys[(int64_t)w * M + m]; b = k > b ? k : b; }
    next[m] = (int32_t)(0xffffffffu - (unsigned)(b & 0xffffffffu));
}

// prefix = bf16(prefix + bf16(up + sh)), sh already bf16 (the all-reduced shared-expert output)
__global__ void k_moe_residual_bf(BF* prefix, const BF* up, const BF* sh, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = __bfloat162float(__float2bfloat16(__bfloat162float(up[i]) + __bfloat162float(sh[i])));
    prefix[i] = __float2bfloat16(__bfloat162float(prefix[i]) + y);
}

// all-gathered column shards of unequal width: src = world slots of M * slot elements, slot r holding rank r's packed
// [M][w[r]] rows -> dst [M][sum w], rank r's columns at off[r]
struct hk_cols8 { int w[8], off[8]; };
__global__ void k_gather_cols_var(const BF* src, int M, int slot, int world, hk_cols8 c, int total, BF* dst) {
    int m = blockIdx.x;
    for (int j = threadIdx.x; j < total; j += blockDim.x) {
        int r = 0; while (r + 1 < world && j >= c.off[r + 1]) r++;
        dst[(int64_t)m * total + j] = src[(int64_t)r * M * slot + (int64_t)m * c.w[r] + (j - c.off[r])];
    }
}

static inline int nb(int64_t n, int t) { return (int)((n + t - 1) / t); }

extern "C" {
int hk_f32_to_bf16(const float* in, BF* out, int64_t n, cudaStream_t s) { k_f32_to_bf16<<<nb(n, 256), 256, 0, s>>>(in, out, n); return 0; }
int hk_bf16_to_f32(const BF* in, float* out, int64_t n, cudaStream_t s) { k_bf16_to_f32<<<nb(n, 256), 256, 0, s>>>(in, out, n); return 0; }
int hk_bf16_add(const BF* a, const BF* b, BF* out, int64_t n, cudaStream_t s) { k_bf16_add<<<nb(n, 256), 256, 0, s>>>(a, b, out, n); return 0; }
int hk_embed(const int32_t* ids, int M, const BF* table, int row0, int rows, BF* out, cudaStream_t s) { k_embed<<<M, 256, 0, s>>>(ids, M, table, row0, rows, out); return 0; }
int hk_gather_cols(const BF* src, int M, int w, int world, BF* dst, cudaStream_t s) { k_gather_cols<<<nb((int64_t)M * w * world, 256), 256, 0, s>>>(src, M, w, world, dst); return 0; }
int hk_gather_cols_f32(const float* src, int M, int w, int world, float* dst, cudaStream_t s) { k_gather_cols_f32<<<nb((int64_t)M * w * world, 256), 256, 0, s>>>(src, M, w, world, dst); return 0; }
int hk_mla_split(const BF* kv, const BF* kva, int M, BF* K, BF* V, cudaStream_t s) { k_mla_split<<<M, 256, 0, s>>>(kv, kva, M, K, V); return 0; }
int hk_mul_sigmoid(const BF* a, const BF* g, BF* out, int64_t n, cudaStream_t s) { k_mul_sigmoid<<<nb(n, 256), 256, 0, s>>>(a, g, out, n); return 0; }
int hk_argmax(const BF* logits, int M, int n, int id0, float* val, int32_t* idx, cudaStream_t s) { k_argmax<<<M, 256, 0, s>>>(logits, M, n, id0, val, idx); return 0; }
int hk_gather_rows(const BF* src, const int32_t* rows, int n, int w, BF* dst, cudaStream_t s) { if (n > 0) k_gather_rows<<<n, 256, 0, s>>>(src, rows, n, w, dst); return 0; }
int hk_mask_special(BF* logits, int M, int n, int id0, const uint8_t* xmask, cudaStream_t s) {
    if (M > 0 && M <= 16 && xmask && id0 + n > 163584 && id0 < 163840) k_mask_special<<<M, 256, 0, s>>>(logits, n, id0, xmask);
    return 0;
}
int hk_argmax_key(const BF* logits, int M, int n, int id0, unsigned long long* key, cudaStream_t s) { if (M > 0) k_argmax_key<<<M, 256, 0, s>>>(logits, n, id0, key); return 0; }
int hk_argmax_pick(const unsigned long long* keys, int M, int W, int32_t* next, cudaStream_t s) { if (M > 0) k_argmax_pick<<<(M + 127) / 128, 128, 0, s>>>(keys, M, W, next); return 0; }
int hk_moe_residual(BF* prefix, const BF* up, const float* sh, int64_t n, cudaStream_t s) { k_moe_residual<<<nb(n, 256), 256, 0, s>>>(prefix, up, sh, n); return 0; }
int hk_moe_residual_bf(BF* prefix, const BF* up, const BF* sh, int64_t n, cudaStream_t s) { k_moe_residual_bf<<<nb(n, 256), 256, 0, s>>>(prefix, up, sh, n); return 0; }
int hk_gather_cols_var(const BF* src, int M, int slot, int world, const int* w, const int* off, BF* dst, cudaStream_t s) {
    hk_cols8 c; int total = 0;
    for (int r = 0; r < 8; r++) { c.w[r] = r < world ? w[r] : 0; c.off[r] = r < world ? off[r] : 0; if (r < world) total += w[r]; }
    if (M > 0) k_gather_cols_var<<<M, 256, 0, s>>>(src, M, slot, world, c, total, dst);
    return 0;
}
int hk_combine_slots(const float* p, const int32_t* inv, const float* wgt, int M, int K, int w, float* y, cudaStream_t s) { if (M > 0) k_combine_slots<<<M, 256, 0, s>>>(p, inv, wgt, K, w, y); return 0; }
int hk_scatter_add_w(const float* p, const int32_t* rows, const float* wgt, int n, int w, float* y, cudaStream_t s) { if (n > 0) k_scatter_add_w<<<n, 256, 0, s>>>(p, rows, wgt, n, w, y); return 0; }
}

// DCP: see hk.h. One block a row, 72 16-byte words a row (or MLAT12 lossless 896-byte 12-bit row).
__device__ int g_hk_mlat12 = 0;
__device__ BF* g_hk_mlat12_spill = nullptr;
__device__ uint32_t* g_hk_mlat12_scnt = nullptr;

__global__ void k_dcp_scatter_rows(const BF* src, int M, const int* d_pos, int D, int j, BF* loc, int cap, BF* dense) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int p = *d_pos + m, P = p >> 6;
    const uint4* sr = reinterpret_cast<const uint4*>(src + (size_t)m * 576);
    const int own = P % D == j, lr = (P / D) * 64 + (p & 63);
    if (g_hk_mlat12) {
        if (dense && p < 2048) {
            for (int i = threadIdx.x; i < 72; i += blockDim.x)
                reinterpret_cast<uint4*>(dense + (size_t)p * 576)[i] = sr[i];
        }
        if (own && lr < cap && threadIdx.x < 32) {
            mlat12_pack_row_warp(src + (size_t)m * 576,
                                 reinterpret_cast<uint8_t*>(loc) + (size_t)lr * MLAT12_ROW_BYTES,
                                 threadIdx.x, g_hk_mlat12_spill, g_hk_mlat12_scnt);
        }
        return;
    }
    for (int i = threadIdx.x; i < 72; i += blockDim.x) {
        const uint4 v = sr[i];
        if (dense && p < 2048) reinterpret_cast<uint4*>(dense + (size_t)p * 576)[i] = v;
        if (own && lr < cap) reinterpret_cast<uint4*>(loc + (size_t)lr * 576)[i] = v;
    }
}
__global__ void k_dcp_scatter_rows_pm(const BF* src, int M, const int* d_pos, int D, int j, BF* loc, int cap, BF* dense,
                                      const int* pm, int* perr, int zpage, const int* blk) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (blk) {      // block descriptor {r0, n}: rows r0 .. r0 + n - 1 of src
        if (m >= blk[1]) return;
        src += (size_t)blk[0] * 576;
    }
    const int p = *d_pos + m, P = p >> 6;
    const uint4* sr = reinterpret_cast<const uint4*>(src + (size_t)m * 576);
    const int own = P % D == j, lp = P / D, lr = lp * 64 + (p & 63);
    int pr = lr;
    if (own && lr < cap && pm) {
        const int pp = pm[lp];
        if (pp < 0 || pp >= zpage) { if (threadIdx.x == 0 && perr) atomicOr(perr, 1); pr = -1; }
        else pr = pp * 64 + (p & 63);
    }
    if (g_hk_mlat12) {
        if (dense && p < 2048) {
            for (int i = threadIdx.x; i < 72; i += blockDim.x)
                reinterpret_cast<uint4*>(dense + (size_t)p * 576)[i] = sr[i];
        }
        if (own && lr < cap && pr >= 0 && threadIdx.x < 32) {
            mlat12_pack_row_warp(src + (size_t)m * 576,
                                 reinterpret_cast<uint8_t*>(loc) + (size_t)pr * MLAT12_ROW_BYTES,
                                 threadIdx.x, g_hk_mlat12_spill, g_hk_mlat12_scnt);
        }
        return;
    }
    for (int i = threadIdx.x; i < 72; i += blockDim.x) {
        const uint4 v = sr[i];
        if (dense && p < 2048) reinterpret_cast<uint4*>(dense + (size_t)p * 576)[i] = v;
        if (own && lr < cap && pr >= 0) reinterpret_cast<uint4*>(loc + (size_t)pr * 576)[i] = v;
    }
}
__global__ void k_mlat12_unpack_rows(const uint8_t* src, int nrows, BF* dst, const BF* spill_buf) {
    const int r = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    if (r >= nrows) return;
    mlat12_unpack_row_gmem(src + (size_t)r * MLAT12_ROW_BYTES, dst + (size_t)r * MLAT12_DIM,
                           threadIdx.x & 31, spill_buf);
}
__global__ void k_mlat12_selftest(const BF* src, uint8_t* packed, BF* out_g, BF* out_s, BF* spill, uint32_t* scnt, int nrows) {
    __shared__ __align__(128) BF sm[584];
    const int lane = threadIdx.x & 31;
    for (int r = 0; r < nrows; r++) {
        uint8_t* pk = packed + (size_t)r * MLAT12_ROW_BYTES;
        mlat12_pack_row_warp(src + (size_t)r * MLAT12_DIM, pk, lane, spill, scnt);
        __syncwarp();
        mlat12_unpack_row_gmem(pk, out_g + (size_t)r * MLAT12_DIM, lane, spill);
        uint8_t* sm_raw = reinterpret_cast<uint8_t*>(sm) + MLAT12_SMEM_OFF;
        for (int i = lane; i < MLAT12_ROW_BYTES / 16; i += 32)
            reinterpret_cast<uint4*>(sm_raw)[i] = reinterpret_cast<const uint4*>(pk)[i];
        __syncwarp();
        mlat12_unpack_row_smem(sm, lane, spill);
        __syncwarp();
        for (int i = lane; i < 72; i += 32)
            reinterpret_cast<uint4*>(out_s + (size_t)r * MLAT12_DIM)[i] = reinterpret_cast<const uint4*>(sm)[i];
        __syncwarp();
    }
}
extern "C" int hk_set_mlat12(int on, BF* spill_buf, uint32_t* spill_cnt) {
    if (cudaMemcpyToSymbol(g_hk_mlat12, &on, sizeof on) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbol(g_hk_mlat12_spill, &spill_buf, sizeof spill_buf) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbol(g_hk_mlat12_scnt, &spill_cnt, sizeof spill_cnt) != cudaSuccess) return -1;
    return 0;
}
extern "C" int hk_mlat12_unpack_rows(const void* src_mlat12, int nrows, BF* dst_bf16, cudaStream_t s) {
    if (nrows <= 0) return 0;
    if (!src_mlat12 || !dst_bf16) return -1;
    BF* sp = nullptr;
    if (cudaMemcpyFromSymbol(&sp, g_hk_mlat12_spill, sizeof sp) != cudaSuccess) return -1;
    k_mlat12_unpack_rows<<<(nrows + 3) / 4, 128, 0, s>>>((const uint8_t*)src_mlat12, nrows, dst_bf16, sp);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int hk_mlat12_selftest(cudaStream_t s) {
    const int N = 8;
    uint16_t h_in[N * MLAT12_DIM], h_og[N * MLAT12_DIM], h_os[N * MLAT12_DIM];
    memset(h_in, 0, sizeof h_in);
    // Row 0: all +0.0; Row 1: normal RMSNorm-like BF16 values; Row 2: 2 inline exceptions (-0.0 and tiny);
    // Row 3: 3 inline exceptions (subnormal, tiny, -0.0); Row 4: 16 exceptions (spill path, Inf/subnormals/outliers)
    uint32_t rng = 0x12345678u;
    for (int r = 1; r < N; r++) {
        for (int c = 0; c < MLAT12_DIM; c++) {
            rng = rng * 1664525u + 1013904223u;
            const uint32_t sgn = (rng >> 31) << 15;
            const uint32_t exp = 120u + ((rng >> 16) % 10u);
            const uint32_t man = (rng >> 8) & 0x7fu;
            h_in[r * MLAT12_DIM + c] = (uint16_t)(sgn | (exp << 7) | man);
        }
    }
    h_in[2 * MLAT12_DIM + 7] = 0x8000u;     // -0.0
    h_in[2 * MLAT12_DIM + 300] = 0x0111u;   // tiny normal far below B-14
    h_in[3 * MLAT12_DIM + 0] = 0x0042u;     // subnormal
    h_in[3 * MLAT12_DIM + 288] = 0x8000u;   // -0.0
    h_in[3 * MLAT12_DIM + 575] = 0x0255u;   // tiny normal
    for (int k = 0; k < 16; k++) h_in[4 * MLAT12_DIM + k * 33] = (uint16_t)(k == 0 ? 0x7f80u : (0x0001u + k));
    void* d = 0;
    const size_t b_in = sizeof h_in, b_pk = N * MLAT12_ROW_BYTES, b_sp = 16 * MLAT12_DIM * 2;
    if (cudaMalloc(&d, 3 * b_in + b_pk + b_sp + 16) != cudaSuccess) return -1;
    cudaMemsetAsync(d, 0, 3 * b_in + b_pk + b_sp + 16, s);
    BF* d_in = (BF*)d;
    BF* d_og = (BF*)((char*)d + b_in);
    BF* d_os = (BF*)((char*)d + 2 * b_in);
    uint8_t* d_pk = (uint8_t*)((char*)d + 3 * b_in);
    BF* d_sp = (BF*)((char*)d_pk + b_pk);
    uint32_t* d_cnt = (uint32_t*)((char*)d_sp + b_sp);
    int rc = -1;
    if (cudaMemcpyAsync(d_in, h_in, b_in, cudaMemcpyHostToDevice, s) == cudaSuccess) {
        k_mlat12_selftest<<<1, 32, 0, s>>>(d_in, d_pk, d_og, d_os, d_sp, d_cnt, N);
        if (cudaMemcpyAsync(h_og, d_og, b_in, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
            cudaMemcpyAsync(h_os, d_os, b_in, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
            cudaStreamSynchronize(s) == cudaSuccess) {
            if (memcmp(h_in, h_og, b_in) == 0 && memcmp(h_in, h_os, b_in) == 0) rc = 0;
        }
    }
    cudaFree(d);
    return rc;
}
extern "C" int hk_dcp_scatter_rows_pm(const BF* src, int M, const int* d_pos, int D, int j, BF* loc, int cap, BF* dense,
                                      const int* pm, int* perr, int zpage, const int* d_blk, cudaStream_t s) {
    if (M <= 0) return 0;
    if (!src || !d_pos || !loc || D < 1 || j < 0 || j >= D) return -1;
    k_dcp_scatter_rows_pm<<<M, 96, 0, s>>>(src, M, d_pos, D, j, loc, cap, dense, pm, perr, zpage, d_blk);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
extern "C" int hk_dcp_scatter_rows(const BF* src, int M, const int* d_pos, int D, int j, BF* loc, int cap, BF* dense, cudaStream_t s) {
    if (M <= 0) return 0;
    if (!src || !d_pos || !loc || D < 1 || j < 0 || j >= D) return -1;
    k_dcp_scatter_rows<<<M, 96, 0, s>>>(src, M, d_pos, D, j, loc, cap, dense);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

