// fwd.cpp: stage-1 TP8 forward (see fwd.h). Follows the HF reference decoder (_forward_attn_residual) op by op;
// v3 relaxation: each rank's expert partial outputs are weighted and summed in fp32 before the all-reduce
// (no per-expert bf16 cast, design v3 §2.1).
#include "pex.h"
#include "fwd.h"
#include "livemix.h"
#include "arq.h"
#include "tp4_cache.h"
#include "s8_tier.h"
int s8_tier_x1_prefill_forward(k31_model* m, int L, const BF16* lat,
                               const int32_t* d_ridx, const float* d_rw,
                               int M, float* d_y, float* d_y_h1_opt,
                               void* ws, size_t ws_bytes, cudaStream_t stream,
                               int (*on_io_inflight)(void*), void* io_ctx);
#include "hk.h"
#include "k31_mlat12.cuh"
#include "k31_roce12.cuh"
#include "cores.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "dcp_api.h"
#include <time.h>
#include <unistd.h>
extern int s8_tier_2pass_in_draft(void);
extern int s8_tier_2pass_overlap_active(void);
extern int s8_tier_2pass_prefetch_live_layers(k31_model* m, const uint16_t* xl_log, int M_rows, int L_lo, int L_hi, int max_new_ops);
static double now_ms() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

#define CK(x) do { int r_ = (x); if (r_) { fprintf(stderr, "[rank %d] %s failed (%d) at %s:%d\n", E->m->rank, #x, r_, __FILE__, __LINE__); return -1; } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "[rank %d] %s: %s at %s:%d\n", E->m->rank, #x, cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "[rank %d] %s: cublas %d at %s:%d\n", E->m->rank, #x, (int)s_, __FILE__, __LINE__); return -1; } } while (0)

volatile int k31_trace_L = -1;
int (*k31_aux_hook)(k31_engine* E, int L, int r0, int n, int own) = 0;
int (*k31_aux_hook_mb)(k31_engine* E, int L, int M) = 0;
const char* volatile k31_trace_op = "init";

const char* k31_prof_name[P_NCAT] = {"embed", "attn_res+norm", "attn proj GEMMs", "KDA/MLA core", "o_proj",
    "AR attn", "router GEMM", "AG router", "topk", "latent down", "AG latent", "host routing", "experts", "AR moe",
    "latent norm+up", "AG up", "shared experts", "AR shared", "adds/casts", "dense MLP", "AR dense", "head+argmax", "indexer key", "indexer select", "end",
    "wave decode+fold", "AG xn (own rows)", "MLA attention",
    "PEX request", "PEX wait+add"};      // the async wave's PEX layers: pex_eng_begin (counts, host sync, pack, post) / pex_eng_end
#define PS16(E) ((E)->sp && (E)->ps16_on)      // this step's partial sums are bf16 (fwd.h)
// slots of chunk c in an asynchronous wave (prefill_wave_async): attention / shared / dense sums, the own rows' normed
// input, the front gather, the indexer selections, the routed experts' sums
#define AS_N 5      // slots a chunk
#define AS_R(c) (AS_N * (c))
#define AS_X(c) (AS_N * (c) + 1)
#define AS_F(c) (AS_N * (c) + 2)
#define AS_S(c) (AS_N * (c) + 3)
#define AS_M(c) (AS_N * (c) + 4)
#define PM(c) do { k31_engine* PE_ = (E)->prof_root ? (E)->prof_root : (E); \
                    if (PE_->prof_on == 3) (E)->prof_cur = (c); \
                    else if (PE_->prof_on && PE_->prof_n < K31_PROF_CAP) { cudaEventRecord(PE_->prof_ev[PE_->prof_n], (E)->s); PE_->prof_cat[PE_->prof_n++] = (unsigned char)(c); } } while (0)

void eng_prof_print(k31_engine* E, const char* title) {
    if (!E->prof_on || !E->prof_calls) return;
    if (!title || !*title) { memset(E->prof_ms, 0, sizeof E->prof_ms); E->prof_host_ms = 0; E->prof_calls = 0; return; }
    double tot = 0; for (int i = 0; i < P_NCAT; i++) tot += E->prof_ms[i];
    fprintf(stderr, "PROF %s: %ld calls, GPU-stream %.2f ms/call (host routing CPU %.2f ms/call)\n", title, E->prof_calls,
            tot / E->prof_calls, E->prof_host_ms / E->prof_calls);
    if (E->prof_on == 3) fprintf(stderr, "PROF   (K31_PROF=3: collectives of the pipelined run on the collective stream; \"end\" = that stream idle inside a wave)\n");
    for (int i = 0; i < P_NCAT; i++) if (E->prof_ms[i] > 0)
        fprintf(stderr, "PROF   %-18s %8.3f ms  %5.1f %%\n", k31_prof_name[i], E->prof_ms[i] / E->prof_calls, 100 * E->prof_ms[i] / tot);
    memset(E->prof_ms, 0, sizeof E->prof_ms); E->prof_host_ms = 0; E->prof_calls = 0;
}

struct k31_rem_p12 {
    int on;
    k31_p12_mat ix_wq[K31_LAYERS];
    k31_p12_mat qa_split[K31_LAYERS];
    k31_p12_mat router[K31_LAYERS];
    void* blob_ix[K31_LAYERS];
    void* blob_qa[K31_LAYERS];
    void* blob_rt[K31_LAYERS];
};
static k31_rem_p12 g_rem_p12;

struct k31_mlat12_state {
    int on;
    BF16* spill_buf;
    uint32_t* spill_cnt;
};
static k31_mlat12_state g_mlat12;
static int g_roce_p12_mask = 0;   // bit 0: AS_X (xn bcast), bit 1: AS_R (attn/sh/dense RS), bit 2: AS_M (routed MoE RS)

static int rem_pack_p12_host(const uint16_t* h_bf, int n, int k, k31_p12_mat* out_p12, void** out_blob,
                             size_t* bf_acc, size_t* p12_acc, long long* exc_acc) {
    if (!h_bf || n <= 0 || k < K31_P12_CHUNK || (k % K31_P12_CHUNK) != 0 || k > 65536) return -1;
    const size_t nel = (size_t)n * (size_t)k;
    const long long pre_exc = k31_p12_count_exc(h_bf, n, k);
    if (pre_exc < 0) return -1;
    if ((size_t)pre_exc > nel / 500) return 1;
    std::vector<uint8_t> blob;
    size_t off[4] = {0, 0, 0, 0};
    uint32_t n_exc = 0;
    if (k31_p12_pack_blob(h_bf, n, k, 8, 1, &blob, off, &n_exc)) return -1;
    void* db = 0;
    if (cudaMalloc(&db, blob.size()) != cudaSuccess) return -1;
    if (cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(db);
        return -1;
    }
    uint8_t* bp = (uint8_t*)db;
    out_p12->data = bp + off[0];
    out_p12->base = bp + off[1];
    out_p12->exc_ptr = (const uint32_t*)(bp + off[2]);
    out_p12->exc = n_exc ? (const uint32_t*)(bp + off[3]) : 0;
    out_p12->n = n;
    out_p12->k = k;
    out_p12->n_exc = n_exc;
    *out_blob = db;
    if (bf_acc) *bf_acc += nel * 2;
    if (p12_acc) *p12_acc += blob.size();
    if (exc_acc) *exc_acc += (long long)n_exc;
    return 0;
}

static int fwd_dsa_query(k31_engine* E, const k31_layer* l, int L, int M) {
    const k31_p12_mat* wp = l->ix_wq_p12.data ? &l->ix_wq_p12 : ((g_rem_p12.on && g_rem_p12.ix_wq[L].data) ? &g_rem_p12.ix_wq[L] : 0);
    if (wp && E->ix_gates && E->ix_u) {
        CK(k31_p12_linear(E->qa_n, K31_QLORA, wp, M, E->ix_u, K31_DSA_HEADS * K31_DSA_HD, 0, E->s));
        return k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s);
    }
    return k31_dsa_query(&l->dsa, E->qa_n, K31_QLORA, E->xn, K31_H, E->ix_gates, M, E->ix_qbuf, E->ws, E->s);
}

static void* dalloc(size_t bytes) { void* p = 0; if (cudaMalloc(&p, bytes) != cudaSuccess) return 0; cudaMemset(p, 0, bytes); return p; }

// ---- TP4 (--world 4) dual-half helper kernels (all no-ops when world == 8)
static inline int is_tp4(const k31_engine* E) { return E->m->world == 4; }
__global__ void tp4_fwd_add_f32_k(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
__global__ void tp4_concat_cols_f32_k(const float* __restrict__ a, const float* __restrict__ b, int M, int w0, int w1, float* __restrict__ out) {
    const int tot = w0 + w1;
    const size_t n = (size_t)M * (size_t)tot;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int m = (int)(idx / (size_t)tot), c = (int)(idx % (size_t)tot);
    out[idx] = (c < w0) ? a[(size_t)m * w0 + c] : b[(size_t)m * w1 + (c - w0)];
}
__global__ void tp4_concat_cols_bf16_k(const BF16* __restrict__ a, const BF16* __restrict__ b, int M, int w0, int w1, BF16* __restrict__ out) {
    const int tot = w0 + w1;
    const size_t n = (size_t)M * (size_t)tot;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int m = (int)(idx / (size_t)tot), c = (int)(idx % (size_t)tot);
    out[idx] = (c < w0) ? a[(size_t)m * w0 + c] : b[(size_t)m * w1 + (c - w0)];
}
__global__ void tp4_max_u64_k(unsigned long long* __restrict__ dst, const unsigned long long* __restrict__ src, int M) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && src[m] > dst[m]) dst[m] = src[m];
}
static int tp4_add_f32(float* dst, const float* src, size_t n, cudaStream_t s) {
    if (!n) return 0;
    tp4_fwd_add_f32_k<<<(int)((n + 255) / 256), 256, 0, s>>>(dst, src, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
__global__ void tp4_add_f32_to_bf16_v4_k(const float* __restrict__ a, const float* __restrict__ b, BF16* __restrict__ out, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 va = reinterpret_cast<const float4*>(a)[i];
    const float4 vb = reinterpret_cast<const float4*>(b)[i];
    union { uint2 u; __nv_bfloat162 b2[2]; } pk;
    pk.b2[0] = __floats2bfloat162_rn(va.x + vb.x, va.y + vb.y);
    pk.b2[1] = __floats2bfloat162_rn(va.z + vb.z, va.w + vb.w);
    reinterpret_cast<uint2*>(out)[i] = pk.u;
}
static int tp4_add_f32_to_bf16(const float* a, const float* b, BF16* out, size_t n, cudaStream_t s) {
    if (!n) return 0;
    const size_t n4 = n >> 2;
    tp4_add_f32_to_bf16_v4_k<<<(int)((n4 + 255) / 256), 256, 0, s>>>(a, b, out, n4);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_concat_cols_f32(const float* a, const float* b, int M, int w0, int w1, float* out, cudaStream_t s) {
    const size_t n = (size_t)M * (size_t)(w0 + w1);
    if (!n) return 0;
    tp4_concat_cols_f32_k<<<(int)((n + 255) / 256), 256, 0, s>>>(a, b, M, w0, w1, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
__global__ void tp4_concat_cols_bf16_v8_k(const BF16* __restrict__ a, const BF16* __restrict__ b, int M, int w0_8, int w1_8, BF16* __restrict__ out) {
    const int tot8 = w0_8 + w1_8;
    const size_t n8 = (size_t)M * (size_t)tot8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const int m = (int)(idx / (size_t)tot8), c8 = (int)(idx % (size_t)tot8);
    const uint4* pa = reinterpret_cast<const uint4*>(a);
    const uint4* pb = reinterpret_cast<const uint4*>(b);
    uint4* po = reinterpret_cast<uint4*>(out);
    po[idx] = (c8 < w0_8) ? pa[(size_t)m * w0_8 + c8] : pb[(size_t)m * w1_8 + (c8 - w0_8)];
}
__global__ void tp4_split4_eq_bf16_v8_k(const BF16* __restrict__ src, int M, int w8,
                                        BF16* __restrict__ d0, BF16* __restrict__ d1,
                                        BF16* __restrict__ d2, BF16* __restrict__ d3) {
    const int tot8 = 4 * w8;
    const size_t n8 = (size_t)M * (size_t)tot8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const int m = (int)(idx / (size_t)tot8), c8 = (int)(idx % (size_t)tot8);
    const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
    const int q = c8 / w8, r = c8 - q * w8;
    uint4* dst = (q < 2) ? (q == 0 ? reinterpret_cast<uint4*>(d0) : reinterpret_cast<uint4*>(d1))
                         : (q == 2 ? reinterpret_cast<uint4*>(d2) : reinterpret_cast<uint4*>(d3));
    dst[(size_t)m * w8 + r] = v;
}
__global__ void tp4_split2_eq_bf16_v8_k(const BF16* __restrict__ src, int M, int w8,
                                        BF16* __restrict__ d0, BF16* __restrict__ d1) {
    const int tot8 = 2 * w8;
    const size_t n8 = (size_t)M * (size_t)tot8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const int m = (int)(idx / (size_t)tot8), c8 = (int)(idx % (size_t)tot8);
    const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
    if (c8 < w8) reinterpret_cast<uint4*>(d0)[(size_t)m * w8 + c8] = v;
    else         reinterpret_cast<uint4*>(d1)[(size_t)m * w8 + (c8 - w8)] = v;
}
__global__ void tp4_split4_var_bf16_v8_k(const BF16* __restrict__ src, int M, int w0_8, int w1_8, int w2_8, int w3_8,
                                         BF16* __restrict__ d0, BF16* __restrict__ d1, BF16* __restrict__ d2, BF16* __restrict__ d3) {
    const int w01_8 = w0_8 + w1_8, w012_8 = w01_8 + w2_8, tot8 = w012_8 + w3_8;
    const size_t n8 = (size_t)M * (size_t)tot8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const int m = (int)(idx / (size_t)tot8), c8 = (int)(idx % (size_t)tot8);
    const uint4 v = reinterpret_cast<const uint4*>(src)[idx];
    if (c8 < w0_8)                      reinterpret_cast<uint4*>(d0)[(size_t)m * w0_8 + c8] = v;
    else if (c8 < w01_8)                reinterpret_cast<uint4*>(d1)[(size_t)m * w1_8 + (c8 - w0_8)] = v;
    else if (c8 < w012_8)             { if (d2 && w2_8 > 0) reinterpret_cast<uint4*>(d2)[(size_t)m * w2_8 + (c8 - w01_8)] = v; }
    else if (d3 != nullptr && w3_8 > 0) reinterpret_cast<uint4*>(d3)[(size_t)m * w3_8 + (c8 - w012_8)] = v;
}
__global__ void tp4_split_fab_bf16_k(const BF16* __restrict__ src, int M,
                                     BF16* __restrict__ fa, BF16* __restrict__ b0, BF16* __restrict__ b1) {
    // 152 BF16 = 38 uint2 (4 BF16 each): 32 -> fa (128), 3 -> b0 (12), 3 -> b1 (12)
    const size_t n4 = (size_t)M * 38;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const int m = (int)(idx / 38), c4 = (int)(idx % 38);
    const uint2 v = reinterpret_cast<const uint2*>(src)[idx];
    if (c4 < 32)      reinterpret_cast<uint2*>(fa)[(size_t)m * 32 + c4] = v;
    else if (c4 < 35) reinterpret_cast<uint2*>(b0)[(size_t)m * 3 + (c4 - 32)] = v;
    else              reinterpret_cast<uint2*>(b1)[(size_t)m * 3 + (c4 - 35)] = v;
}
static int tp4_concat_cols_bf16(const BF16* a, const BF16* b, int M, int w0, int w1, BF16* out, cudaStream_t s) {
    const size_t n = (size_t)M * (size_t)(w0 + w1);
    if (!n) return 0;
    if (((w0 | w1) & 7) == 0 && (((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15) == 0) {
        const size_t n8 = n >> 3;
        tp4_concat_cols_bf16_v8_k<<<(int)((n8 + 255) / 256), 256, 0, s>>>(a, b, M, w0 >> 3, w1 >> 3, out);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }
    tp4_concat_cols_bf16_k<<<(int)((n + 255) / 256), 256, 0, s>>>(a, b, M, w0, w1, out);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_split4_eq_bf16(const BF16* src, int M, int w, BF16* d0, BF16* d1, BF16* d2, BF16* d3, cudaStream_t s) {
    const size_t n8 = (size_t)M * (size_t)(4 * (w >> 3));
    if (!n8) return 0;
    tp4_split4_eq_bf16_v8_k<<<(int)((n8 + 255) / 256), 256, 0, s>>>(src, M, w >> 3, d0, d1, d2, d3);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_split2_eq_bf16(const BF16* src, int M, int w, BF16* d0, BF16* d1, cudaStream_t s) {
    const size_t n8 = (size_t)M * (size_t)(2 * (w >> 3));
    if (!n8) return 0;
    tp4_split2_eq_bf16_v8_k<<<(int)((n8 + 255) / 256), 256, 0, s>>>(src, M, w >> 3, d0, d1);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_split4_var_bf16(const BF16* src, int M, int w0, int w1, int w2, int w3,
                               BF16* d0, BF16* d1, BF16* d2, BF16* d3, cudaStream_t s) {
    const size_t n8 = (size_t)M * (size_t)((w0 + w1 + w2 + w3) >> 3);
    if (!n8) return 0;
    tp4_split4_var_bf16_v8_k<<<(int)((n8 + 255) / 256), 256, 0, s>>>(src, M, w0 >> 3, w1 >> 3, w2 >> 3, w3 >> 3, d0, d1, d2, d3);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static inline int tp8_fast_on(void) {
    static int v = -1;
    if (v < 0) { const char* e = getenv("K31_TP8_FAST"); v = !(e && atoi(e) == 0); }
    return v;
}
__global__ void tp8_split_fab_bf16_k(const BF16* __restrict__ src, int M,
                                     BF16* __restrict__ fa, BF16* __restrict__ b0) {
    // 140 BF16 = 35 uint2 (4 BF16 each): 32 -> fa (128), 3 -> b0 (12)
    const size_t n4 = (size_t)M * 35;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const int m = (int)(idx / 35), c4 = (int)(idx % 35);
    const uint2 v = reinterpret_cast<const uint2*>(src)[idx];
    if (c4 < 32) reinterpret_cast<uint2*>(fa)[(size_t)m * 32 + c4] = v;
    else         reinterpret_cast<uint2*>(b0)[(size_t)m * 3 + (c4 - 32)] = v;
}
static int tp8_split_fab_bf16(const BF16* src, int M, BF16* fa, BF16* b0, cudaStream_t s) {
    const size_t n4 = (size_t)M * 35;
    if (!n4) return 0;
    tp8_split_fab_bf16_k<<<(int)((n4 + 255) / 256), 256, 0, s>>>(src, M, fa, b0);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_split_fab_bf16(const BF16* src, int M, BF16* fa, BF16* b0, BF16* b1, cudaStream_t s) {
    const size_t n4 = (size_t)M * 38;
    if (!n4) return 0;
    tp4_split_fab_bf16_k<<<(int)((n4 + 255) / 256), 256, 0, s>>>(src, M, fa, b0, b1);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
static int tp4_max_u64(unsigned long long* dst, const unsigned long long* src, int M, cudaStream_t s) {
    if (M <= 0) return 0;
    tp4_max_u64_k<<<(M + 127) / 128, 128, 0, s>>>(dst, src, M);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// Y[M, N] = X[M, K] W[N, K]^T  (bf16 in, fp32 accumulate, bf16 or fp32 out)
static int gemm(k31_engine* E, const BF16* X, int M, int K, const BF16* W, int N, void* Y, int y_f32) {
    float one = 1.0f, zero = 0.0f;
    CB(cublasSetStream(E->cb, E->s));           // the handle may have been used on another stream (EXL3 M > 64 path, chunks)
    CB(cublasGemmEx(E->cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero,
                    Y, y_f32 ? CUDA_R_32F : CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return 0;
}
static int gemm_ix_wq(k31_engine* E, const k31_layer* l, int M) {
    const int N = K31_DSA_HEADS * K31_DSA_HD, K = K31_QLORA;
    if (l->ix_wq) return gemm(E, E->qa_n, M, K, l->ix_wq, N, E->ix_u, 0);
    if (!l->ix_wq_p12.data) return -1;
    const size_t need_b = (size_t)N * (size_t)K * 2;
    BF16* wtmp = 0;
    if (E->ws && E->ws_bytes >= need_b) {
        wtmp = (BF16*)E->ws;
    } else {
        if (!E->p12_tmp) {
            const size_t cap = E->m->p12_max_bytes > need_b ? E->m->p12_max_bytes : need_b;
            E->p12_tmp = (BF16*)dalloc(cap);
            if (!E->p12_tmp) return -1;
        }
        wtmp = E->p12_tmp;
    }
    CK(k31_p12_unpack(&l->ix_wq_p12, wtmp, K, E->s));
    return gemm(E, E->qa_n, M, K, wtmp, N, E->ix_u, 0);
}
// strided BF16 GEMM: Y[M, N] (row stride ldy) = X[M, K] (row stride ldx) W[N, K]^T, bf16 out
static int gemm_ld(k31_engine* E, const BF16* X, int ldx, int M, int K, const BF16* W, int N, BF16* Y, int ldy) {
    float one = 1.0f, zero = 0.0f;
    CB(cublasSetStream(E->cb, E->s));
    CB(cublasGemmEx(E->cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx, &zero,
                    Y, CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return 0;
}
static int gemm_ld_f32(k31_engine* E, const BF16* X, int ldx, int M, int K, const BF16* W, int N, float* Y, int ldy) {
    float one = 1.0f, zero = 0.0f;
    CB(cublasSetStream(E->cb, E->s));
    CB(cublasGemmEx(E->cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx, &zero,
                    Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return 0;
}
// Zero-extra-VRAM EXL3 fold+GEMM using E->ws (free during all non-expert projections when fold_fmt == K31_FOLD_BF16)
static inline size_t ws_al256(size_t b) { return (b + 255u) & ~(size_t)255u; }
static inline int can_fold_ws_extra(const k31_engine* E, int M, const k31_exl3_mat* const* mats, int count, size_t extra_b) {
    if (!E || E->prep || M <= 64 || !E->fold_on || E->fold_fmt != K31_FOLD_BF16 || !E->ws) return 0;
    for (int i = 0; i < count; i++) if (!mats[i] || !mats[i]->trellis) return 0;
    const size_t by = k31_exl3_fold_bytes(mats, count);
    return by > 0 && ws_al256(by) + extra_b <= E->ws_bytes;
}
static inline int can_fold_ws(const k31_engine* E, int M, const k31_exl3_mat* const* mats, int count) {
    return can_fold_ws_extra(E, M, mats, count, 0);
}
static int lin_fold_ws(k31_engine* E, const k31_exl3_mat* const* mats, int count,
                       const BF16* X, int ldx, int M, void* Y, int ldy, int y_bf16) {
    k31_exl3_fold f;
    CK(k31_exl3_fold_prepare(mats, count, E->fold_fmt, E->ws, &f, E->s));
    CK(k31_exl3_fold_apply(&f, E->ws, X, ldx, M, Y, ldy, y_bf16, 0, (void*)E->cb, E->s));
    return 0;
}
static int lin_fold_ws_beta(k31_engine* E, const k31_exl3_mat* q,
                            const BF16* X, int ldx, int M, void* Y, int ldy, int y_bf16, float beta) {
    k31_exl3_fold f;
    CK(k31_exl3_fold_prepare(&q, 1, K31_FOLD_BF16, E->ws, &f, E->s));
    const float one = 1.0f;
    CB(cublasSetStream(E->cb, E->s));
    CB(cublasGemmEx(E->cb, CUBLAS_OP_N, CUBLAS_OP_N, f.n, M, f.k, &one, E->ws, CUDA_R_16BF, f.n,
                    X, CUDA_R_16BF, ldx, &beta, Y, y_bf16 ? CUDA_R_16BF : CUDA_R_32F, ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    return 0;
}
// Vertically stack two same-shape EXL3 matrices [k_half, N] into [2*k_half, N] in E->ws and run ONE GEMM on [X0 | X1]!
static inline int can_fold_vstack2_ws(const k31_engine* E, int M, const k31_exl3_mat* q0, const k31_exl3_mat* q1) {
    if (!E || E->prep || M <= 64 || !E->fold_on || E->fold_fmt != K31_FOLD_BF16 || !E->ws) return 0;
    if (!q0 || !q1 || !q0->trellis || !q1->trellis || q0->k != q1->k || q0->n != q1->n) return 0;
    const size_t hb = (size_t)q0->k * (size_t)q0->n * 2;
    return (hb & 255u) == 0 && 2 * hb <= E->ws_bytes;
}
static int lin_fold_vstack2_ws(k31_engine* E, const k31_exl3_mat* q0, const k31_exl3_mat* q1,
                               const BF16* X01, int ldx, int M, void* Y, int ldy, int y_bf16) {
    k31_exl3_fold f0, f1;
    const size_t hb = (size_t)q0->k * (size_t)q0->n * 2;
    CK(k31_exl3_fold_prepare(&q0, 1, K31_FOLD_BF16, E->ws, &f0, E->s));
    CK(k31_exl3_fold_prepare(&q1, 1, K31_FOLD_BF16, (char*)E->ws + hb, &f1, E->s));
    f0.k = 2 * q0->k;
    CK(k31_exl3_fold_apply(&f0, E->ws, X01, ldx, M, Y, ldy, y_bf16, 0, (void*)E->cb, E->s));
    return 0;
}

// Y[M, N] = X[M, K] W^T with the EXL3 overlay q when present (fp32 out; bf16 out = bf16 of the fp32 sum, the same
// rounding point as the BF16 GEMM), else the BF16 GEMM.
// apply the wave's prepared copy i of matrix q to a row chunk (fp32 or bf16 out): the decoded matrix in the rotated
// basis with the rotations per chunk, or (fold_on) the folded matrix as one plain GEMM
static int pre_apply(k31_engine* E, int i, const k31_exl3_mat* q, const BF16* X, int M, void* Y, int bf16) {
    k31_engine* P = E->prep;
    if (P->fold_on) {
        CK(k31_exl3_fold_apply(&P->prep_tab[i].f, P->prep_tab[i].what, X, q->k, M, Y, q->n, bf16, E->ws, (void*)E->cb, E->s));
        return 0;
    }
    CK(k31_exl3_linear_pre(q, P->prep_tab[i].what, X, M, Y, bf16, E->ws, (void*)E->cb, E->s));
    return 0;
}
// the wave's fused entry of `cnt` matrices starting with q (fuse_on, fold_on), or -1
static int prep_group(const k31_engine* E, const k31_exl3_mat* q, int cnt) {
    if (!E->prep || !E->prep->fold_on) return -1;
    for (int i = 0; i < E->prep->prep_n; i++) if (E->prep->prep_tab[i].w == q && E->prep->prep_tab[i].cnt == cnt) return i;
    return -1;
}
// K31_NE_P12: the lossless 12-bit form (include/k31_p12.h) of the BF16 non-expert matrix
// behind slot q (an entry of some layer's nq[] or lu_all[]), or 0. No table: the layer and the slot follow from q's
// address inside m->L.
static const k31_p12_mat* p12_of(const k31_model* m, const k31_exl3_mat* q) {
    if (!m->p12_on || !q) return 0;
    if (q == &m->head_q) return m->head_p12.data ? &m->head_p12 : 0;      // (K31_BF16_P12) a BF16 head
    const char* c = (const char*)q; const char* b = (const char*)m->L;
    if (c < b || c >= b + sizeof m->L) return 0;
    const k31_layer* l = &m->L[(size_t)(c - b) / sizeof(k31_layer)];
    const k31_p12_mat* p = 0;
    if (q >= l->nq && q < l->nq + NQ_N) p = &l->p12[q - l->nq];
    else if (q >= l->lu_all && q < l->lu_all + 8) p = &l->lu_p12[q - l->lu_all];
    return p && p->data ? p : 0;
}
static int lin(k31_engine* E, const BF16* X, int M, int K, const BF16* W, const k31_exl3_mat* q, int N, void* Y, int y_f32) {
    if (const k31_p12_mat* p = p12_of(E->m, q)) {
        if (p->k != K || p->n != N) { fprintf(stderr, "[rank %d] lin: P12 matrix [%d,%d] called as [%d,%d]\n", E->m->rank, p->n, p->k, N, K); return -1; }
        // In a prefill wave: the wave's unpacked copy (plain bf16 [n][k]) through the GEMM of before, for any number
        // of rows: the same bits as with plain BF16 weights. Else up to 16 rows (decode, verify, and a prefill's last
        // 1..7 rows): the kernel that reads the 12-bit form (k31_bf16_linear's sum order: rounding-level differences
        // from the GEMM); more rows outside a wave (short prompts, K31_PROF=1): unpacked for this call, then the GEMM.
        if (E->prep) for (int i = 0; i < E->prep->prep_n; i++) if (E->prep->prep_tab[i].w == q && E->prep->prep_tab[i].cnt == 1)
            return gemm(E, X, M, K, (const BF16*)E->prep->prep_tab[i].what, N, Y, y_f32);
        if (M <= K31_P12_MAXM) { CK(k31_p12_linear(X, K, p, M, Y, N, y_f32, E->s)); return 0; }
        if (M <= 3 * K31_P12_MAXM) {      // 17..48 rows outside a wave (a short prompt): blocks of up to 16 rows. Each block
            // streams the packed matrix once (0.75 of its bf16 size); unpack + GEMM below moves 2.75 times that size, so up
            // to 3 blocks are the cheaper way. A row's bits are the kernel's for any block (they do not depend on M).
            for (int m0 = 0; m0 < M; m0 += K31_P12_MAXM) {
                const int mb = M - m0 < K31_P12_MAXM ? M - m0 : K31_P12_MAXM;
                CK(k31_p12_linear(X + (size_t)m0 * K, K, p, mb, (char*)Y + (size_t)m0 * N * (y_f32 ? 4 : 2), N, y_f32, E->s));
            }
            return 0;
        }
        const int hd = q == &E->m->head_q;                  // the head: its own buffer (it is far larger than the others)
        BF16** tp = hd ? &E->p12_head_tmp : &E->p12_tmp;
        const size_t tb = hd ? (size_t)p->n * p->k * 2 : E->m->p12_max_bytes;
        int fresh = 0;
        if (!*tp) {
            *tp = (BF16*)dalloc(tb);
            if (!*tp) { fprintf(stderr, "[rank %d] lin: P12 unpack buffer (%zu MB) failed\n", E->m->rank, tb >> 20); return -1; }
            fresh = 1;
        }
        if (!hd || fresh) CK(k31_p12_unpack(p, *tp, K, E->s));      // (the head's copy is kept: it is the same every time)
        return gemm(E, X, M, K, *tp, N, Y, y_f32);
    }
    if (!q || !q->trellis) return gemm(E, X, M, K, W, N, Y, y_f32);
    if (y_f32 && M > 64 && E->prep) for (int i = 0; i < E->prep->prep_n; i++) if (E->prep->prep_tab[i].w == q && E->prep->prep_tab[i].cnt == 1) {
        return pre_apply(E, i, q, X, M, Y, 0);
    }
    if (can_fold_ws(E, M, &q, 1)) {
        return lin_fold_ws(E, &q, 1, X, K, M, Y, N, y_f32 ? 0 : 1);
    }
    if (y_f32) { CK(k31_exl3_linear(q, X, M, (float*)Y, E->ws, E->s)); return 0; }
    if (M <= 64) { CK(k31_exl3_linear_bf16(q, X, M, (BF16*)Y, N, E->s)); return 0; }   // bf16 epilogue, no cast kernel
    if (E->prep) for (int i = 0; i < E->prep->prep_n; i++) if (E->prep->prep_tab[i].w == q && E->prep->prep_tab[i].cnt == 1) {
        return pre_apply(E, i, q, X, M, Y, 1);      // decode shared by the chunks
    }
    CK(k31_exl3_linear(q, X, M, E->lin32, E->ws, E->s));
    CK(hk_f32_to_bf16(E->lin32, (BF16*)Y, (int64_t)M * N, E->s));
    return 0;
}

static int tp4_concat_cols_bf16(const BF16* a, const BF16* b, int M, int wa, int wb, BF16* out, cudaStream_t s);
static int tp4_add_f32(float* dst, const float* src, size_t n, cudaStream_t s);
static int lin_add_f32(k31_engine* E, const BF16* X, int M, int K,
                       const BF16* W, const k31_exl3_mat* q, int N,
                       float* Y_acc, float* tmp_f32) {
    static int add_on = -1;
    if (add_on < 0) { const char* v = getenv("K31_TP4_LIN_ADD"); add_on = !(v && atoi(v) == 0); }
    if (add_on && M >= 1 && M <= 64 && !p12_of(E->m, q) && q && q->trellis && !can_fold_ws(E, M, &q, 1) &&
        (((uintptr_t)Y_acc) & 15) == 0 && q->k == K && q->n == N) {
        if (k31_exl3_linear_add(q, X, M, Y_acc, E->s) == K31_OK) return 0;
    }
    CK(lin(E, X, M, K, W, q, N, tmp_f32, 1));
    return tp4_add_f32(Y_acc, tmp_f32, (size_t)M * (size_t)N, E->s);
}
static int lin_dual_concat_bf16(k31_engine* E, const BF16* X, int M, int K,
                                const BF16* W0, const k31_exl3_mat* q0, int n0,
                                const BF16* W1, const k31_exl3_mat* q1, int n1,
                                BF16* Y_concat, BF16* tmp0, BF16* tmp1) {
    static int dual_lin = -1;
    if (dual_lin < 0) { const char* v = getenv("K31_TP4_DUAL_LIN"); dual_lin = !(v && atoi(v) == 0); }
    if (dual_lin && M >= 1 && M <= 64 && (((uintptr_t)X | (uintptr_t)Y_concat) & 3) == 0 &&
        ((n0 & 1) == 0) && ((n1 & 1) == 0) &&
        !p12_of(E->m, q0) && !p12_of(E->m, q1) &&
        q0 && q1 && q0->trellis && q1->trellis &&
        q0->k == K && q1->k == K && q0->n == n0 && q1->n == n1) {
        if (n0 == n1 && q0->K == q1->K) {
            const k31_exl3_mat* qs[2] = {q0, q1};
            BF16* outs[2] = {Y_concat, Y_concat + n0};
            if (k31_exl3_linear_multi(qs, 2, X, M, outs, n0 + n1, E->s) == K31_OK) return 0;
        }
        if (k31_exl3_linear_bf16(q0, X, M, Y_concat, n0 + n1, E->s) == K31_OK &&
            k31_exl3_linear_bf16(q1, X, M, Y_concat + n0, n0 + n1, E->s) == K31_OK) {
            return 0;
        }
    }
    CK(lin(E, X, M, K, W0, q0, n0, tmp0, 0));
    CK(lin(E, X, M, K, W1, q1, n1, tmp1, 0));
    return tp4_concat_cols_bf16(tmp0, tmp1, M, n0, n1, Y_concat, E->s);
}

// per-step scratch of an engine (or of a shadow engine of the pipelined prefill) for steps of up to Mmax rows
static int alloc_scratch(k31_engine* E, int Mmax) {
    k31_model* m = E->m;
    size_t M = (size_t)Mmax, H = K31_H, W = (size_t)E->c->world;
#define A(p, n, t) do { E->p = (t*)dalloc((size_t)(n) * sizeof(t)); if (!E->p) { fprintf(stderr, "eng_init: alloc " #p "\n"); return -1; } } while (0)
    A(ids, M, int32_t);
    A(prefix, M * H, BF16); for (int i = 0; i < 8; i++) A(blocks[i], M * H, BF16);
    if (M > 64) for (int i = 0; i < 8; i++) { A(ar_n2[i], M, float); A(ar_dot[i], M * 2 * K31_AR_J, float); }
    A(xn, M * H, BF16);
    A(part_h, M * H, float); A(part_bf, M * H, BF16); A(rs32, M * H / W, float); A(rs16, M * H / W, BF16); A(rs32b, M * H / W, float); A(rs16b, M * H / W, BF16);
    A(q, M * K31_A_R, BF16); A(k, M * K31_A_R, BF16); A(v, M * K31_A_R, BF16); A(g, M * K31_A_R, BF16);
    A(f, M * K31_A_R, BF16); A(fa, M * K31_HD, BF16); A(b, M * K31_HEADS_R, BF16); A(o, M * K31_A_R, BF16);
    A(qa, M * K31_QLORA, BF16); A(qa_n, M * K31_QLORA, BF16); A(qm, M * K31_HEADS_R * K31_QHD, BF16);
    A(qa_loc, M * 264, BF16); A(qa_g, M * 264 * W, BF16);
    A(kva, M * 576, BF16); A(lat_in, M * 512, BF16); A(lat_n, M * 512, BF16); A(kv, M * K31_HEADS_R * 256, BF16);
    A(att, M * K31_A_R, BF16); A(gproj, M * K31_A_R, BF16); A(gated, M * K31_A_R, BF16);
    A(d_pos, 1, int); if (cudaMallocHost((void**)&E->h_pos, 4) != cudaSuccess) return -1;
    A(d_tree, 1, k31_tree_dev); if (cudaMallocHost((void**)&E->h_tree, sizeof(k31_tree_dev)) != cudaSuccess) return -1;
    k31_tree_init_linear(E->h_tree, 1);
    A(d_tpath, K31_TREE_MAX, int32_t); if (cudaMallocHost((void**)&E->h_tpath, K31_TREE_MAX * 4) != cudaSuccess) return -1;
    A(d_sync, 1, int);
    if ((E->pool || g_mlat12.on) && E->dcp == 1) A(dlat_tmp, M * 576, BF16);      // pool / mlat12: the normed rows before the scatter
    if (E->Cmax > 2048) {      // DSA indexer buffers (long context)
        A(ix_gates, M * 32, BF16); A(ix_a, M * 128, BF16); A(ix_u, M * 4096, BF16);
        E->ix_qbuf = dalloc(M * K31_DSA_Q_BYTES); if (!E->ix_qbuf) return -1;
        A(ix_sel, (M + 128) * K31_DSA_TOPK, int32_t); A(ix_count, M, int32_t);
        A(ix_selr, (M / W + 32) * K31_DSA_TOPK, int32_t); A(ix_c2048, M, int32_t);
        if (E->dcp > 1) {      // DCP per-call buffers (fwd.h), for dcp_rows rows
            const size_t D = (size_t)E->dcp, RB = DCP_RB;
            const size_t M = E->dcp_rows > 0 && E->dcp_rows < Mmax ? (size_t)E->dcp_rows : (size_t)Mmax;
            A(dq_all, D * M * K31_HEADS_R * K31_QHD, BF16);
            A(dc_pos, D * 16 * K31_DSA_TOPK, int32_t); A(dc_key, D * 16 * K31_DSA_TOPK, uint32_t); A(dc_cnt, D * 16, int32_t);
            const size_t cgw = (((M + 15) / 16) + W - 1) / W, Mm = cgw * 16, Mp = D * Mm;   // rows a rank selects; a group's rows
            A(dc_spos, Mp * K31_DSA_TOPK, int32_t); A(dc_skey, Mp * K31_DSA_TOPK, uint32_t); A(dc_scnt, Mp, int32_t);
            A(dc_rpos, Mp * K31_DSA_TOPK, int32_t); A(dc_rkey, Mp * K31_DSA_TOPK, uint32_t); A(dc_rcnt, Mp, int32_t);
            A(dc_msel, Mm * K31_DSA_TOPK, int32_t); A(dc_mcnt, Mm, int32_t); A(dc_allcnt, W * Mm, int32_t);
            (void)RB;
            A(dsel_l, (M + 128) * K31_DSA_TOPK, int32_t); A(dcnt_l, M, int32_t);
            A(dpart, D * M * K31_A_R, BF16); A(dpart_r, D * M * K31_A_R, BF16);
            A(dlse, D * M * K31_HEADS_R, float); A(dlse_r, D * M * K31_HEADS_R, float);
            A(dlat_tmp, M * 576, BF16);
            {   // decode over our RoCE (M <= 16 rows): packed blocks (fwd.h); candidates + the absorbed queries (measure 2; TP4 packs both Half-0 & Half-1)
                const size_t dh = (m->world == 4) ? 2 : 1;
                const size_t CB = (size_t)2 * 16 * K31_DSA_TOPK + 16 + dh * ((size_t)16 * K31_HEADS_R * 576 / 2), PB = (size_t)16 * (K31_A_R + 2 * K31_HEADS_R);
                A(dc_pack_s, CB, int32_t); A(dc_pack_r, D * CB, int32_t);
                A(dpp_s, D * PB, BF16); A(dpp_r, D * D * PB, BF16);
                const size_t PBL = (size_t)16 * (K31_HEADS_R * K31_KVLORA * 2 + K31_HEADS_R * 4);      // bytes a latent partial block
                A(dqa_s, (size_t)16 * K31_HEADS_R * 576, BF16); A(dqa_all, D * 16 * K31_HEADS_R * 576, BF16);
                const size_t rmult = (D * D >= dh * D) ? (D * D) : (dh * D);
                A(dpl_s, dh * D * PBL, uint8_t); A(dpl_r, rmult * PBL, uint8_t);
            }
        }
        {   // every row of a sparse prefill chunk selects exactly 2048 positions
            std::vector<int32_t> h((size_t)M, K31_DSA_TOPK);
            if (cudaMemcpy(E->ix_c2048, h.data(), (size_t)M * 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        }
        A(d_posg, M / 16 + 2, int); A(d_sync2, 1, int);
        if (cudaMallocHost((void**)&E->h_posg, (M / 16 + 2) * 4) != cudaSuccess) return -1;
    }
    if (!E->mla_expanded) A(kvx, (size_t)E->Cdense * 3072, BF16);
    const size_t hmult = (m->world == 4) ? 2 : 1;
    A(lin32, M * (m->head_q.trellis ? K31_VOCAB_R : 4224), float); A(rl_local, M * 112 * hmult, float); A(rl_gath, M * K31_E, float); A(rl, M * K31_E, float);
    A(rw, M * K31_TOPK, float); A(ridx, M * K31_TOPK, int32_t);
    A(lat_r, M * 512 * hmult, BF16); A(lat_g, M * W * 512 * hmult, BF16); A(lat, M * K31_D, BF16); A(ybf, M * K31_D, BF16); A(yn, M * K31_D, BF16);
    A(up_r, M * 896 * hmult, BF16); A(up_g, M * H, BF16); A(up, M * H, BF16); A(y32, M * K31_D, float);
    if (m->world == 4) {
        A(part_h2, M * H, float); A(part_bf2, M * H, BF16);
        A(rl_h0, M * 112, float); A(rl_h1, M * 112, float);
        A(lat_h0, M * 512, BF16); A(lat_h1, M * 512, BF16);
        A(up_h0, M * 896, BF16); A(up_h1, M * 896, BF16);
        A(tp4_y_h1, M * K31_D, float);
        A(logits_h0, M * K31_VOCAB_R, BF16); A(logits_h1, M * K31_VOCAB_R, BF16);
        A(amax_key_h1, M, unsigned long long);
    }
    if (m->n_mixed) { A(mix_ra, M * K31_TOPK, int32_t); A(mix_rb, M * K31_TOPK, int32_t); A(mix_y, M * K31_D, float); }      // (K31_XMIX)
    else { E->mix_ra = 0; E->mix_rb = 0; E->mix_y = 0; }
    if (M > 64) A(sgu, M * 1536, BF16); else E->sgu = 0;
    A(sg, M * 4224, BF16); A(su, M * 4224, BF16); A(sa, M * 4224, BF16);
    A(xe, M * K31_D, BF16); A(g1b, M * K31_I_R, BF16); A(g3b, M * K31_I_R, BF16); A(ae, M * K31_I_R, BF16);
    A(g1, M * K31_I_R, float); A(g3, M * K31_I_R, float); A(pe, M * K31_D, float);
    A(erows, M * K31_TOPK, int32_t); A(ewts, M * K31_TOPK, float); A(einv, M * K31_TOPK, int32_t);
    A(logits, M * (m->vocab_r > 0 ? (size_t)m->vocab_r : (size_t)K31_VOCAB_R), BF16);
    A(amax_key, M, unsigned long long); A(amax_keys, M * W, unsigned long long); A(next_d, M, int32_t);
    A(d_xmask, 16, uint8_t);
    if (cudaMallocHost((void**)&E->h_ids, M * 4) != cudaSuccess || cudaMallocHost((void**)&E->h_next, M * 4) != cudaSuccess ||
        cudaMallocHost((void**)&E->h_xmask, 16) != cudaSuccess) return -1;
    memset(E->h_xmask, 0, 16);
    CU(cudaMemset(E->d_xmask, 0, 16));
    E->xmask_armed = 0;
#undef A
    size_t ws = k31_kda_workspace_bytes(Mmax);
    { size_t wt = k31_kda_tree_workspace_bytes(16); if (wt > ws) ws = wt; }
    size_t w2 = k31_mla_workspace_bytes(Mmax, E->Cdense); if (w2 > ws) ws = w2;
    if (!E->mla_expanded) { size_t w3d = k31_mla_decode_workspace_bytes(16, E->Cdense); if (w3d > ws) ws = w3d; }
    if (!E->mla_expanded && E->Cmax > 2048) { size_t w3i = k31_mla_idx_workspace_bytes(Mmax); if (w3i > ws) ws = w3i; }   // indexed attention
    if (E->dcp > 1) { size_t w3c = k31_mla_dcp_workspace_bytes(Mmax, E->dcp); if (w3c > ws) ws = w3c; }   // DCP head blocks
    if (E->Cmax > 2048) {      // select (DCP: of the local capacity; kernels/dsa/dsa_dcp.h)
        size_t w3s = E->dcp > 1 ? k31_dsa_workspace_bytes_dcp(16, E->Cmax, E->dcp) : k31_dsa_workspace_bytes(16, E->Cmax);
        if (w3s > ws) ws = w3s;
    }
    // every MoE layer: the layers may differ in format (K31_XMX: MXFP4 layers beside EXL3 ones; TP4: GTCQ32 cache)
    for (int L = 1; L < K31_LAYERS; L++) if (m->L[L].moe) {
        if (m->L[L].tp4_cache) {
            const int mm = Mmax < m->L[L].tp4_cache->max_M ? Mmax : m->L[L].tp4_cache->max_M;
            size_t w4 = k31_moe_workspace_bytes(&m->L[L].tp4_cache->moe, mm); if (w4 > ws) ws = w4;
        } else if (m->L[L].moe_dev.experts) {
            size_t w4 = k31_moe_workspace_bytes(&m->L[L].moe_dev, Mmax); if (w4 > ws) ws = w4;
            if (m->L[L].moe_dev.fmt == K31_MOE_FMT_MIX_1B_EXL3) {
                k31_moe_layer tmp_ex = m->L[L].moe_dev;
                tmp_ex.fmt = K31_MOE_FMT_EXL3;
                tmp_ex.exp_fmt = 0;
                size_t w4b = k31_moe_workspace_bytes(&tmp_ex, Mmax); if (w4b > ws) ws = w4b;
            }
        }
        if (m->L[L].h1 && m->L[L].h1->moe_dev.experts) {
            size_t w4 = k31_moe_workspace_bytes(&m->L[L].h1->moe_dev, Mmax); if (w4 > ws) ws = w4;
            if (m->L[L].h1->moe_dev.fmt == K31_MOE_FMT_MIX_1B_EXL3) {
                k31_moe_layer tmp_ex = m->L[L].h1->moe_dev;
                tmp_ex.fmt = K31_MOE_FMT_EXL3;
                tmp_ex.exp_fmt = 0;
                size_t w4b = k31_moe_workspace_bytes(&tmp_ex, Mmax); if (w4b > ws) ws = w4b;
            }
        }
    }
    for (int L = 1; L < K31_LAYERS; L++) if (m->L[L].mixed) { size_t w4 = k31_moe_workspace_bytes(&m->L[L].moe_mx, Mmax); if (w4 > ws) ws = w4; }      // (K31_XMIX)
    for (int L = 0; L < K31_LAYERS; L++) for (int i = 0; i < NQ_N; i++) {
        if (m->L[L].nq[i].trellis) { size_t w5 = k31_exl3_workspace_bytes(&m->L[L].nq[i], Mmax); if (w5 > ws) ws = w5; }
        if (m->L[L].h1 && m->L[L].h1->nq[i].trellis) { size_t w5 = k31_exl3_workspace_bytes(&m->L[L].h1->nq[i], Mmax); if (w5 > ws) ws = w5; }
    }
    if (m->head_q.trellis) { size_t w6 = k31_exl3_workspace_bytes(&m->head_q, Mmax); if (w6 > ws) ws = w6; }
    if (m->head_q_h1.trellis) { size_t w6 = k31_exl3_workspace_bytes(&m->head_q_h1, Mmax); if (w6 > ws) ws = w6; }
    for (int L = 0; L < K31_LAYERS; L++) for (int i = 0; i < NQ_N; i++)
        if (m->L[L].nq[i].trellis) { size_t w7 = k31_exl3_pre_workspace_bytes(&m->L[L].nq[i], Mmax, 1); if (w7 > ws) ws = w7; }
    if (m->head_q.trellis) { size_t w8 = k31_exl3_pre_workspace_bytes(&m->head_q, Mmax, 1); if (w8 > ws) ws = w8; }
    if (m->L[1].experts) {
        k31_exl3_mat probe[2];
        int e0 = 0; while (e0 + 1 < K31_E && !m->L[1].experts[e0 * 3].trellis) e0++;      // (PEX: an expert loaded here)
        probe[0] = m->L[1].experts[e0 * 3]; probe[1] = m->L[1].experts[e0 * 3 + 1];       // w1 [3584,384], w2 [384,3584]
        for (int i = 0; i < 2; i++) if (probe[i].trellis) { size_t w3 = k31_exl3_workspace_bytes(&probe[i], Mmax); if (w3 > ws) ws = w3; }
    }
    if (Mmax > 64 && (m->world == 4 || tp8_fast_on())) {
        const size_t w_fold = (m->world == 4 || Mmax >= 1024) ? ((size_t)128 << 20) : ((size_t)64 << 20);
        if (w_fold > ws) ws = w_fold;
    }
    E->ws_bytes = ws ? ws : 256;
    E->ws = dalloc(E->ws_bytes);
    if (!E->ws) return -1;
    return 0;
}

extern "C" int k31_mla_union;      // kernels/mla/mla_absorbed.cu (-1: from env K31_MLA_UNION, 0: off, 2..4: group size)
void eng_memtrace(int rank, const char* tag) {
    static int on = -1;
    if (on < 0) on = getenv("K31_MEMTRACE") && atoi(getenv("K31_MEMTRACE")) > 0;
    if (!on) return;
    static double last = -1;
    size_t fr = 0, tot = 0; cudaDeviceSynchronize(); cudaMemGetInfo(&fr, &tot);
    const double g = fr / 1e9;
    if (last < 0) fprintf(stderr, "[rank %d] MEMTRACE %-22s device free %7.2f GB\n", rank, tag, g);
    else fprintf(stderr, "[rank %d] MEMTRACE %-22s device free %7.2f GB (used %6.2f GB)\n", rank, tag, g, last - g);
    last = g;
}
int eng_init(k31_engine* E, k31_model* m, k31_comm* c, int Mmax, int Cmax) {
    memset(E, 0, sizeof *E);
    E->mb_graph = -1;      // K31_MB_GRAPH, read at the first batched step
    E->mb_dev = -1;        // K31_MB_DEV, read at the first batched step
    E->m = m; E->c = c; E->Mmax = Mmax; E->Cmax = Cmax;
    E->Cdense = Cmax < 2048 ? Cmax : 2048;
    E->long_ctx = Cmax > 2048;
    // MLA union gather of the indexed prefill (kernels/mla, candidate E): default G = 4 in the engine
    // K31_MLA_UNION=0 = the per-row kernel. Set before the workspace is sized.
    if (!getenv("K31_MLA_UNION")) k31_mla_union = 4;
    if (E->long_ctx && !m->long_ctx) { fprintf(stderr, "eng_init: Cmax %d needs the DSA indexer weights (model_load long_ctx)\n", Cmax); return -1; }
    E->mla_expanded = getenv("K31_MLA") && !strcmp(getenv("K31_MLA"), "expanded");      // (read before the check below)
    E->qa_split = -1;      // K31_QA_SPLIT, read at the first MLA step
    if (E->long_ctx && E->mla_expanded) { fprintf(stderr, "eng_init: long context needs the latent MLA cache\n"); return -1; }
    if (m->world == 4 && E->mla_expanded) { fprintf(stderr, "eng_init: TP4 (--world 4) needs the latent MLA cache\n"); return -1; }
    if (E->long_ctx && k31_dsa_init()) return -1;
    if (cudaStreamCreateWithFlags(&E->s, cudaStreamNonBlocking) != cudaSuccess) return -1;
    if (m->world == 8 && livemix_want()) {
        int nm1 = 0;
        for (int L = 1; L < K31_LAYERS; L++) {
            if (m->L[L].moe && !m->L[L].mixed && m->L[L].moe_dev.experts) {
                k31_moe_layer* t = &m->L[L].moe_dev;
                if (t->fmt == K31_MOE_FMT_EXL3 || t->fmt == K31_MOE_FMT_MX4) {
                    t->fmt = K31_MOE_FMT_MIX;
                    if (t->K == 4 || t->K == 0) t->K = 3;
                }
                if (t->fmt == K31_MOE_FMT_MIX) nm1++;
            }
        }
        if (nm1 > m->n_mix1) m->n_mix1 = nm1;
    }
    if (m->n_mix1 && k31_moe_mix_prepare(E->s)) return -1;      // the side stream, before any capture
    if (m->world == 4 && !(getenv("K31_TP4_MULTI_DEC") && atoi(getenv("K31_TP4_MULTI_DEC")) == 0)) {
        const int want_mpf = !(getenv("K31_TP4_MULTI_PF") && atoi(getenv("K31_TP4_MULTI_PF")) == 0);
        size_t wdec = k31_kda_tree_workspace_bytes(16);
        for (int L = 1; L < K31_LAYERS; L++) {
            if (m->L[L].moe && m->L[L].h1 && m->L[L].h1->moe_dev.experts) {
                size_t w16 = k31_moe_workspace_bytes(&m->L[L].h1->moe_dev, 16);
                size_t w2  = k31_moe_workspace_bytes(&m->L[L].h1->moe_dev, 2);
                if (w16 > wdec) wdec = w16;
                if (w2 > wdec) wdec = w2;
                if (want_mpf && Mmax > 16) {
                    size_t wm = k31_moe_workspace_bytes(&m->L[L].h1->moe_dev, Mmax);
                    if (m->L[L].h1->moe_dev.fmt == K31_MOE_FMT_MIX_1B_EXL3) {
                        k31_moe_layer tmp_ex = m->L[L].h1->moe_dev;
                        tmp_ex.fmt = K31_MOE_FMT_EXL3;
                        tmp_ex.exp_fmt = 0;
                        size_t wmb = k31_moe_workspace_bytes(&tmp_ex, Mmax);
                        if (wmb > wm) wm = wmb;
                    }
                    if (wm > wdec) wdec = wm;
                }
            }
        }
        if (wdec > 0) {
            E->tp4_ws_h1 = dalloc(wdec);
            E->tp4_ws_h1_bytes = wdec;
            if (!E->tp4_ws_h1 || cudaStreamCreateWithFlags(&E->tp4_s_h1, cudaStreamNonBlocking) != cudaSuccess) return -1;
            for (int j = 0; j < 3; j++) {
                if (cudaEventCreateWithFlags(&E->tp4_evs[j], cudaEventDisableTiming) != cudaSuccess) return -1;
            }
            if (m->n_mix1 && k31_moe_mix_prepare(E->tp4_s_h1)) return -1;
        }
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        if (cudaStreamCreateWithPriority(&E->zstream, cudaStreamNonBlocking, greatest) != cudaSuccess) return -1;
    }
    // m->latup_all comes from a local index file (model.cpp) and selects the prefill's collectives
    // (shadow_init, prefill_wave, wave_async_ok): ranks that differ would run different collectives and hang in them
    // (the asynchronous setup: for the 300 s of the bootstrap). One tiny NCCL all-gather here, where the ranks arrive
    // at different times after their loads (NCCL waits; our RoCE collectives give up after 30 s): every rank stops at
    // once with the list. K31_LATUP_AGREE=0 skips the check.
    if (c->world > 1 && c->world <= 16 && !(getenv("K31_LATUP_AGREE") && !strcmp(getenv("K31_LATUP_AGREE"), "0")) &&
        !(getenv("K31_FAKE_COLL") && atoi(getenv("K31_FAKE_COLL")) > 0)) {
        int32_t *ds = 0, *dr = 0, hv = m->latup_all, hr[16];
        if (cudaMalloc((void**)&ds, 4) != cudaSuccess || cudaMalloc((void**)&dr, 4 * 16) != cudaSuccess ||
            cudaMemcpy(ds, &hv, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        if (ncclAllGather(ds, dr, 4, ncclUint8, c->nccl, E->s) != ncclSuccess || cudaStreamSynchronize(E->s) != cudaSuccess ||
            cudaMemcpy(hr, dr, (size_t)4 * c->world, cudaMemcpyDeviceToHost) != cudaSuccess) {
            fprintf(stderr, "[rank %d] eng_init: the all-gather of the latent-up choice failed\n", m->rank); return -1;
        }
        cudaFree(ds); cudaFree(dr);
        int same = 1; for (int r = 0; r < c->world; r++) same &= hr[r] == hv;
        if (!same) {
            fprintf(stderr, "[rank %d] eng_init: the ranks differ in their latent-up slices of all ranks (0 none, 1 EXL3-5 index.latup.json, 2 BF16 index.latup.bf16.json; K31_SP_T1, K31_NE):", m->rank);
            for (int r = 0; r < c->world; r++) fprintf(stderr, " %d", hr[r]);
            fprintf(stderr, "\n");
            return -1;
        }
    }
    if (cublasCreate(&E->cb) != CUBLAS_STATUS_SUCCESS) return -1;
    cublasSetStream(E->cb, E->s);
    cublasSetMathMode(E->cb, CUBLAS_DEFAULT_MATH);
    k31_exl3_set_cublas((void*)E->cb);         // EXL3 M > 64 path shares the engine's handle (same stream)
    // DCP (fwd.h): K31_DCP = 1, 2, 4, 8; unset: from Cmax (<= 131072: 1, <= 262144: 2,
    // <= 524288: 4, else 8). Groups of D consecutive ranks; long context and the latent cache only.
    {
        const char* e = getenv("K31_DCP");
        int D = e ? atoi(e) : (Cmax <= 131072 ? 1 : Cmax <= 262144 ? 2 : Cmax <= 524288 ? 4 : 8);
        if (!e && D > c->world) D = c->world;
        if (D != 1 && D != 2 && D != 4 && D != 8) D = 1;
        if (D > c->world || c->world % D || !E->long_ctx || E->mla_expanded) D = 1;
        E->dcp = D; E->dcp_j = c->rank % D; E->cap_local = Cmax; E->dc = 0;
        {   // the pipelined prefill runs rows >= 128 in its chunk engines: the parent only sees decode / verify / short tails
            const char* pc = getenv("K31_PIPE_CHUNKS");
            const int piped = m->world != 4 && (pc ? atoi(pc) : 4) >= 2 && !(getenv("K31_PROF") && atoi(getenv("K31_PROF")) == 1) && !getenv("K31_DUMP_DIR");
            E->dcp_rows = piped ? 128 : Mmax;
        }
        if (D > 1) {
            E->cap_local = (((Cmax + 63) / 64 + D - 1) / D) * 64;
            E->dc = (k31_comm*)calloc(1, sizeof(k31_comm));
            if (!E->dc || comm_split(c, c->rank / D, c->rank % D, E->dc)) { fprintf(stderr, "eng_init: DCP communicator failed\n"); return -1; }
            if (c->rank == 0) fprintf(stderr, "[rank 0] DCP %d: groups of %d ranks, %d cache rows a rank (of %d)\n", D, D, E->cap_local, Cmax);
        }
    }
    // pool cache (fwd.h): K31_POOL=1 (long context, latent cache). K31_POOL_TEST=perm: a fixed random permutation of the
    // pages (the bit-identity test: the outputs must not change)
    E->pool = getenv("K31_POOL") && atoi(getenv("K31_POOL")) > 0 && E->long_ctx && !E->mla_expanded;
    if (E->pool) E->pool_np = (E->cap_local + 63) / 64;
    const int crow = E->pool ? (E->pool_np + 1) * 64 : E->cap_local;      // cache rows a layer (pool: + the zero page)
    int want_mlat12 = 0;
    if (E->long_ctx && !E->mla_expanded) {
        const char* me = getenv("K31_MLAT_12");
        if (me && (!strcmp(me, "1") || !strcmp(me, "on"))) want_mlat12 = 1;
        else if (me && !strcmp(me, "auto")) want_mlat12 = (Cmax >= 1310720 || (m->world == 4 && E->cap_local >= 204800)) ? 1 : 0;
        else want_mlat12 = 0;
    }
    if (want_mlat12 && !g_mlat12.on) {
        if (hk_mlat12_selftest(E->s) == 0) {
            g_mlat12.spill_buf = (BF16*)dalloc((size_t)MLAT12_SPILL_CAP * MLAT12_DIM * 2);
            g_mlat12.spill_cnt = (uint32_t*)dalloc(16);
            if (g_mlat12.spill_buf && g_mlat12.spill_cnt &&
                hk_set_mlat12(1, g_mlat12.spill_buf, g_mlat12.spill_cnt) == 0 &&
                k31_mla_set_mlat12(1, g_mlat12.spill_buf) == 0) {
                g_mlat12.on = 1;
            }
        } else if (m->rank == 0) {
            fprintf(stderr, "[rank 0] WARNING: mlat12 selftest failed, falling back to BF16 mlat\n");
        }
    }
    int n_mla_layers = 0;
    const int dsa_prune_on = E->long_ctx && (getenv("K31_DSA_PRUNE") && atoi(getenv("K31_DSA_PRUNE")) > 0);
    E->ixb_np = (dsa_prune_on && k31_dsa_bounds_bytes(crow) > 0) ? ((crow + 63) / 64) : 0;
    if (E->long_ctx) {
        if (k31_dsa_enable_bounds(E->ixb_np) != 0) return -1;
    }
    for (int L = 0; L < K31_LAYERS; L++) {
        if (k31_is_mla(L)) {
            n_mla_layers++;
            if (E->mla_expanded) {
                E->Kc[L] = (BF16*)dalloc((size_t)Cmax * K31_HEADS_R * K31_QHD * 2);
                E->Vc[L] = (BF16*)dalloc((size_t)Cmax * K31_HEADS_R * K31_VHD * 2);
                if (!E->Kc[L] || !E->Vc[L]) return -1;
            } else {
                const size_t mlat_rb = g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2);
                E->mlat[L] = (BF16*)dalloc((size_t)crow * mlat_rb);
                if (!E->mlat[L]) return -1;
                if (E->long_ctx) {
                    const size_t ixk_b = k31_dsa_cache_bytes(crow);
                    const size_t ixb_b = E->ixb_np > 0 ? k31_dsa_bounds_bytes(crow) : 0;
                    E->ixk[L] = (uint8_t*)dalloc(ixk_b + ixb_b);
                    E->ixk_step[L] = (BF16*)dalloc(16 * K31_DSA_HD * 2);
                    if (!E->ixk[L] || !E->ixk_step[L]) return -1;
                    if (ixb_b > 0 && cudaMemset(E->ixk[L] + ixk_b, 0, ixb_b) != cudaSuccess) return -1;
                }
                if (E->dcp > 1 || E->pool || g_mlat12.on) {      // the dense region whole (DCP, pool, mlat12) + per-step staging for SpecTree
                    E->mden[L] = (BF16*)dalloc((size_t)2048 * 576 * 2);
                    E->mlat_step[L] = (BF16*)dalloc(16 * 576 * 2);
                    if (!E->mden[L] || !E->mlat_step[L]) return -1;
                }
                if (E->dcp > 1) {      // the kv_b slices of the group's members (gathered below)
                    E->kvb_g[L] = (BF16*)dalloc((size_t)E->dcp * K31_HEADS_R * 256 * K31_KVLORA * 2);
                    if (!E->kvb_g[L]) return -1;
                    if (m->world == 4 && m->L[L].h1) {
                        E->kvb_g_h1[L] = (BF16*)dalloc((size_t)E->dcp * K31_HEADS_R * 256 * K31_KVLORA * 2);
                        if (!E->kvb_g_h1[L]) return -1;
                    }
                }
            }
        } else {
            E->conv_state[L] = (BF16*)dalloc((size_t)3 * K31_A_R * 3 * 2);
            E->S[L] = (float*)dalloc((size_t)K31_HEADS_R * K31_HD * K31_HD * 4);
            E->conv_prev[L] = (BF16*)dalloc((size_t)3 * K31_A_R * 3 * 2);
            E->S_prev[L] = (float*)dalloc((size_t)K31_HEADS_R * K31_HD * K31_HD * 4);
            E->kin[L] = (BF16*)dalloc((size_t)16 * (5 * K31_A_R + 16 + K31_HD) * 2);
            if (!E->conv_state[L] || !E->S[L] || !E->conv_prev[L] || !E->S_prev[L] || !E->kin[L]) return -1;
            if (m->world == 4) {
                E->conv_state_h1[L] = (BF16*)dalloc((size_t)3 * K31_A_R * 3 * 2);
                E->S_h1[L] = (float*)dalloc((size_t)K31_HEADS_R * K31_HD * K31_HD * 4);
                E->conv_prev_h1[L] = (BF16*)dalloc((size_t)3 * K31_A_R * 3 * 2);
                E->S_prev_h1[L] = (float*)dalloc((size_t)K31_HEADS_R * K31_HD * K31_HD * 4);
                E->kin_h1[L] = (BF16*)dalloc((size_t)16 * (5 * K31_A_R + 16 + K31_HD) * 2);
                if (!E->conv_state_h1[L] || !E->S_h1[L] || !E->conv_prev_h1[L] || !E->S_prev_h1[L] || !E->kin_h1[L]) return -1;
            }
        }
    }
    {   // SpecTree layer pointer tables for single-launch path compaction
        BF16 *hk[K31_LAYERS], *hk1[K31_LAYERS], *hm[K31_LAYERS], *hx[K31_LAYERS];
        for (int L = 0; L < K31_LAYERS; L++) {
            hk[L] = E->kin[L];
            hk1[L] = E->kin_h1[L];
            hm[L] = k31_is_mla(L) && !E->mla_expanded ? ((E->dcp > 1 || E->pool || g_mlat12.on) ? E->mlat_step[L] : E->mlat[L]) : 0;
            hx[L] = E->ixk_step[L];
        }
        const size_t pb = K31_LAYERS * sizeof(BF16*);
        E->d_kin_ptrs = (BF16**)dalloc(pb); E->d_kin_h1_ptrs = (BF16**)dalloc(pb);
        E->d_mlat_ptrs = (BF16**)dalloc(pb); E->d_ixk_ptrs = (BF16**)dalloc(pb);
        if (!E->d_kin_ptrs || !E->d_kin_h1_ptrs || !E->d_mlat_ptrs || !E->d_ixk_ptrs) return -1;
        if (cudaMemcpy(E->d_kin_ptrs, hk, pb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(E->d_kin_h1_ptrs, hk1, pb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(E->d_mlat_ptrs, hm, pb, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(E->d_ixk_ptrs, hx, pb, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }
    eng_memtrace(m->rank, "eng caches");
    if (g_mlat12.on && m->rank == 0) {
        const double bf_mb = (double)n_mla_layers * crow * 576 * 2 / 1e6;
        const double m12_mb = ((double)n_mla_layers * crow * MLAT12_ROW_BYTES + (double)MLAT12_SPILL_CAP * MLAT12_DIM * 2) / 1e6;
        fprintf(stderr, "[rank 0] MLA latent KV cache lossless 12-bit (MLAT12): %.1f MB -> %.1f MB (saved %.1f MB/rank, -22.2%% row bandwidth, selftest bit-exact OK)\n",
                bf_mb, m12_mb, bf_mb - m12_mb);
    }
    if (E->dcp > 1) {          // every member's kv_b slice (the TP slices are on their own nodes): one all-gather a layer
        for (int L = 0; L < K31_LAYERS; L++) {
            if (!k31_is_mla(L)) continue;
            if (ncclAllGather(m->L[L].kvb, E->kvb_g[L], (size_t)K31_HEADS_R * 256 * K31_KVLORA, ncclBfloat16, E->dc->nccl, E->s) != ncclSuccess) {
                fprintf(stderr, "eng_init: DCP kv_b gather failed\n"); return -1;
            }
            if (m->world == 4 && m->L[L].h1 && E->kvb_g_h1[L] &&
                ncclAllGather(m->L[L].h1->kvb, E->kvb_g_h1[L], (size_t)K31_HEADS_R * 256 * K31_KVLORA, ncclBfloat16, E->dc->nccl, E->s) != ncclSuccess) {
                fprintf(stderr, "eng_init: DCP Half-1 kv_b gather failed\n"); return -1;
            }
        }
        if (cudaStreamSynchronize(E->s) != cudaSuccess) return -1;
        int zero = 0;
        E->d_zero = (int*)dalloc(4); if (!E->d_zero || cudaMemcpy(E->d_zero, &zero, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }
    if (E->pool) {
        E->pmap = (int*)dalloc((size_t)E->pool_np * 4); E->perr = (int*)dalloc(4);
        if (!E->pmap || !E->perr || cudaMallocHost((void**)&E->h_pmap, (size_t)E->pool_np * 4) != cudaSuccess) { fprintf(stderr, "eng_init: pool table\n"); return -1; }
        for (int i = 0; i < E->pool_np; i++) E->h_pmap[i] = i;
        const int perm = getenv("K31_POOL_TEST") && !strcmp(getenv("K31_POOL_TEST"), "perm");
        if (perm) {            // the same permutation on every rank (fixed xorshift seed)
            uint64_t x = 0x9e3779b97f4a7c15ull;
            for (int i = E->pool_np - 1; i > 0; i--) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                const int k = (int)(x % (uint64_t)(i + 1)), t = E->h_pmap[i]; E->h_pmap[i] = E->h_pmap[k]; E->h_pmap[k] = t;
            }
        }
        if (cudaMemcpy(E->pmap, E->h_pmap, (size_t)E->pool_np * 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        if (k31_dsa_set_pmap(E->pmap, E->perr, E->pool_np) || k31_mla_set_pmap(E->pmap)) { fprintf(stderr, "eng_init: pool table symbols\n"); return -1; }
        if (!E->d_zero) { int zero = 0; E->d_zero = (int*)dalloc(4); if (!E->d_zero || cudaMemcpy(E->d_zero, &zero, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1; }
        if (E->dcp > 1) {      // the dense rebuild's all-gather: per member its pages below position 2048, every MLA layer
            int nml = 0; for (int L = 0; L < K31_LAYERS; L++) nml += k31_is_mla(L) ? 1 : 0;
            const size_t npk = (size_t)(32 + E->dcp - 1) / E->dcp, sb = (size_t)nml * npk * 64 * 576 * 2;
            E->pool_sb = (uint8_t*)dalloc(sb); E->pool_rb = (uint8_t*)dalloc(sb * E->dcp);
            if (!E->pool_sb || !E->pool_rb) { fprintf(stderr, "eng_init: pool dense buffers\n"); return -1; }
        }
        if (c->rank == 0) fprintf(stderr, "[rank 0] pool cache: %d pages of 64 rows a rank (a block = %d positions), zero page %d, table %s\n",
                                  E->pool_np, 64 * E->dcp, E->pool_np, perm ? "permuted (K31_POOL_TEST=perm)" : "identity");
    }
    if (g_mlat12.on && !E->d_zero) {
        int zero = 0;
        E->d_zero = (int*)dalloc(4);
        if (!E->d_zero || cudaMemcpy(E->d_zero, &zero, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    }
    eng_memtrace(m->rank, "eng dcp/pool extras");
    if (alloc_scratch(E, Mmax)) return -1;
    eng_memtrace(m->rank, "eng scratch");
    E->prof_on = getenv("K31_PROF") ? atoi(getenv("K31_PROF")) : 0;      // 1: phases of plain calls (no pipelining), 2: wave profile (fwd.h)
    if (E->prof_on < 0 || E->prof_on > 3) E->prof_on = 1;
    E->prof_cur = P_END; E->prof_open = -1;
    E->prof_root = 0;
    if (E->prof_on) for (int i = 0; i < K31_PROF_CAP; i++) cudaEventCreate(&E->prof_ev[i]);
    E->moe_batch = !(getenv("K31_MOE_BATCH") && !strcmp(getenv("K31_MOE_BATCH"), "0"));
    E->moe_dev = !(getenv("K31_MOE_DEV") && !strcmp(getenv("K31_MOE_DEV"), "0"));
    // routing counts: K31_ROUTE_COUNT=<path> counts every routed slot (decode and prefill)
    E->route_cnt = 0;
    if (getenv("K31_ROUTE_COUNT") && *getenv("K31_ROUTE_COUNT")) {
        if (cudaMalloc((void**)&E->route_cnt, (size_t)K31_LAYERS * K31_E * 4) != cudaSuccess ||
            cudaMemset(E->route_cnt, 0, (size_t)K31_LAYERS * K31_E * 4) != cudaSuccess) return -1;
    }
    // K31_ROUTE_TOK: every routed row's experts and gate weights (rank 0, tests; fwd.h)
    E->rtok = 0; E->rtok_n = 0; E->rtok_max = 0; E->rtok_over = 0;
    if (m->rank == 0 && getenv("K31_ROUTE_TOK") && *getenv("K31_ROUTE_TOK")) {
        const long mx = getenv("K31_ROUTE_TOK_MAX") && atol(getenv("K31_ROUTE_TOK_MAX")) > 0 ? atol(getenv("K31_ROUTE_TOK_MAX")) : 262144;
        const size_t b = (size_t)K31_LAYERS * mx * K31_TOPK * 4;
        if (cudaMalloc((void**)&E->rtok, b) != cudaSuccess) { fprintf(stderr, "[rank 0] K31_ROUTE_TOK: no device memory for %zu B\n", b); return -1; }
        E->rtok_n = (long*)calloc(K31_LAYERS, sizeof(long)); E->rtok_over = (int*)calloc(1, sizeof(int)); E->rtok_max = mx;
        if (!E->rtok_n || !E->rtok_over) return -1;
        fprintf(stderr, "[rank 0] K31_ROUTE_TOK: %ld rows a layer, %.2f GB on the device\n", mx, b / 1e9);
    }
    // K31_XGAIN=<file>: a gain a (layer, expert) on the gate weights (every rank; tests; fwd.h)
    E->xgain = 0;
    if (getenv("K31_XGAIN") && *getenv("K31_XGAIN")) {
        const char* gp = getenv("K31_XGAIN");
        std::vector<float> g((size_t)K31_LAYERS * K31_E);
        FILE* gf = fopen(gp, "rb");
        const bool ok = gf && fread(g.data(), 4, g.size(), gf) == g.size() && fgetc(gf) == EOF;
        if (gf) fclose(gf);
        if (!ok) { fprintf(stderr, "[rank %d] K31_XGAIN: %s is not %zu float32\n", m->rank, gp, g.size()); return -1; }
        int n = 0; float lo = 1.0f, hi = 1.0f;
        for (float v : g) { if (!(v > 0.0f && v < 2.0f)) { fprintf(stderr, "[rank %d] K31_XGAIN: a gain %g out of (0, 2)\n", m->rank, v); return -1; } if (v != 1.0f) n++; lo = v < lo ? v : lo; hi = v > hi ? v : hi; }
        if (cudaMalloc((void**)&E->xgain, g.size() * 4) != cudaSuccess ||
            cudaMemcpy(E->xgain, g.data(), g.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        fprintf(stderr, "[rank %d] K31_XGAIN: %s, %d experts with a gain other than 1 (%.5f .. %.5f)\n", m->rank, gp, n, lo, hi);
    }
    // K31_XLIVE=1: the picks for the control panel, rank 0 only (fwd.h). The other ranks route the same.
    // (ARQ Mode A) also allocate xl_log on every rank when K31_ARQ_MODE=cache so all TP ranks update LRU in lockstep.
    E->xl_log = 0; E->xl_log_d = 0; E->xl_wlog = 0; E->xl_wlog_d = 0;
    E->xl_cnt = 0; E->xl_hcnt = 0; E->xl_all = 0; E->xl_user = 0; E->xl_pre = 0; E->xl_rows = 0;
    E->lm_cnt = 0;
    const int xl_want_user = (m->rank == 0 && getenv("K31_XLIVE") && atoi(getenv("K31_XLIVE")) > 0);
    const int xl_want_arq = arq_needs_xlive(m);
    const int xl_want_s8_x1 = s8_tier_needs_xlive(m);
    const int xl_want_lm = (m->world == 8 && livemix_want());
    if (xl_want_user || xl_want_arq || xl_want_s8_x1 || xl_want_lm) {
        const size_t lb = (size_t)K31_LAYERS * 16 * K31_TOPK * 2, cb = (size_t)K31_LAYERS * K31_E * 4;
        void *hp = 0, *dp = 0, *whp = 0, *wdp = 0;
        if (cudaHostAlloc(&hp, lb, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess ||
            cudaHostAlloc(&whp, lb, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&wdp, whp, 0) != cudaSuccess ||
            cudaMalloc((void**)&E->xl_cnt, cb) != cudaSuccess || cudaMemset(E->xl_cnt, 0, cb) != cudaSuccess) {
            fprintf(stderr, "[rank %d] eng_init: K31_XLIVE/ARQ: no memory for the pick log\n", m->rank); return -1;
        }
        if (((xl_want_lm && livemix_prefill_want()) || xl_want_s8_x1 || xl_want_arq) &&
            (cudaMalloc((void**)&E->lm_cnt, cb) != cudaSuccess || cudaMemset(E->lm_cnt, 0, cb) != cudaSuccess)) {
            fprintf(stderr, "[rank %d] eng_init: livemix/s8_x1/arq: no memory for prefill counts\n", m->rank); return -1;
        }
        memset(hp, 0xff, lb);
        memset(whp, 0, lb);
        E->xl_log = (uint16_t*)hp; E->xl_log_d = (uint16_t*)dp;
        E->xl_wlog = (uint16_t*)whp; E->xl_wlog_d = (uint16_t*)wdp;
        E->xl_user = xl_want_user;
        E->xl_hcnt = (uint32_t*)calloc((size_t)K31_LAYERS * K31_E, 4);
        if (!E->xl_hcnt) return -1;
        if (xl_want_user) fprintf(stderr, "[rank 0] K31_XLIVE: pick log %zu B (host %p, device %p), prompt counts %zu B\n", lb, hp, dp, cb);
    }
    // PEX: cold experts on pendant nodes, decode / verify steps (host/pex.h)
    int pex_eng_init_cocompute(k31_pex_eng* P, const k31_exl3_mat* sh_mats, int ne_bits, cudaStream_t s);
    pex_eng_set_proxy_host(c->roce);      // the PEX link proxies run in the RoCE proxy thread (K31_PEX_SHARE_PROXY)
    if (pex_eng_init(&E->pex, m->rank, c->world, Mmax)) { fprintf(stderr, "[rank %d] eng_init: PEX setup failed\n", m->rank); return -1; }
    if (E->pex && m->ne_bits > 0) {
        std::vector<k31_exl3_mat> sh_mats((size_t)K31_LAYERS * 3);
        memset(sh_mats.data(), 0, sh_mats.size() * sizeof(k31_exl3_mat));
        for (int L = 1; L < K31_LAYERS; L++) {
            sh_mats[L * 3 + 0] = m->L[L].nq[NQ_SG];
            sh_mats[L * 3 + 1] = m->L[L].nq[NQ_SU];
            sh_mats[L * 3 + 2] = m->L[L].nq[NQ_SD];
        }
        if (pex_eng_init_cocompute(E->pex, sh_mats.data(), m->ne_bits, E->s)) {
            fprintf(stderr, "[rank %d] eng_init: PEX Stateless Co-Compute setup failed\n", m->rank); return -1;
        }
    }
    eng_memtrace(m->rank, "eng pex");
    if (E->pex && !E->moe_dev) { fprintf(stderr, "[rank %d] eng_init: PEX needs the device MoE path (K31_MOE_DEV=1)\n", m->rank); return -1; }
    if (!E->moe_dev) for (int L = 1; L < K31_LAYERS; L++) if (m->L[L].moe && m->L[L].moe_dev.fmt == K31_MOE_FMT_MX4) {
        fprintf(stderr, "[rank %d] eng_init: MXFP4 experts (K31_XMX) need the device MoE path (K31_MOE_DEV=1)\n", m->rank); return -1;
    }
    // the TP ranks get the PEX nodes' experts as empty slots (ridx -1): the combine that skips them (k31_moe_layer.skip)
    if (E->pex) for (int L = 1; L < K31_LAYERS; L++) if (m->L[L].moe && pex_eng_on(E->pex, L, 1)) m->L[L].moe_dev.skip = 1;
    E->roce_merge = c->roce && !(getenv("K31_ROCE_MERGE") && !strcmp(getenv("K31_ROCE_MERGE"), "0"));
    E->pf_on = E->roce_merge && !(getenv("K31_PF") && !strcmp(getenv("K31_PF"), "0"));
    E->graph_on = !(getenv("K31_GRAPH") && !strcmp(getenv("K31_GRAPH"), "0")) && c->roce && E->moe_dev && !E->mla_expanded;
    if (m->tp4_n_layers > 0 || (m->s8 && m->s8->total_cold_experts > 0)) { E->graph_on = 0; E->mb_graph = 0; }
    E->dump_dir = getenv("K31_DUMP_DIR"); if (E->dump_dir && !*E->dump_dir) E->dump_dir = 0;
    if (E->dump_dir && getenv("K31_DUMP_LAYERS")) {
        const char* p = getenv("K31_DUMP_LAYERS");
        while (*p) { int L = atoi(p); if (L >= 0 && L < K31_LAYERS) E->dump_L[L] = 1; while (*p && *p != ',') p++; if (*p) p++; }
    }
    if (k31_linear_init()) return -1;
    if (m->p12_on) {      // (K31_NE_P12, K31_BF16_P12) k31_p12_linear sets a kernel attribute: before any graph capture
        if (k31_p12_init()) return -1;
        if (m->rank == 0) fprintf(stderr, "[rank 0] BF16 matrices in the lossless 12-bit form (K31_NE_P12 %d, K31_BF16_P12 %d): up to %d rows through k31_p12_linear, more through the GEMM on unpacked copies\n",
                                  m->ne_p12, m->bf16_p12, K31_P12_MAXM);
    }
    // Lossless 12-bit P12 overlays for remaining BF16 decode projections when non-experts are EXL3:
    // K31_REM_P12=1 (default): large DRAM-bound DSA indexer wq_b [4096, 1536] (single-tile ct=1536, 342 blocks, -75.3 MB/step);
    // K31_REM_P12=2: also small L2-prefetched MLA qa_split [264, 7168] and MoE router gate [112/224, 7168].
    {
        size_t ix_bf = 0, ix_p12 = 0;
        long long ix_exc = 0;
        for (int L = 0; L < K31_LAYERS; L++) {
            const k31_p12_mat* p = &m->L[L].ix_wq_p12;
            if (!p->data) continue;
            ix_bf += (size_t)p->n * p->k * 2;
            ix_p12 += k31_p12_data_bytes(p->n, p->k) + k31_p12_base_bytes(p->n, p->k) + ((size_t)p->n + 1 + p->n_exc) * 4;
            ix_exc += p->n_exc;
        }
        if (ix_p12 > 0) {
            if (k31_p12_init()) return -1;
            if (m->rank == 0)
                fprintf(stderr, "[rank 0] DSA indexer wq_b held directly in lossless 12-bit P12: %.1f MB -> %.1f MB (saved %.1f MB permanent VRAM & MB/step DRAM read, %lld exceptions)\n",
                        ix_bf / 1e6, ix_p12 / 1e6, (ix_bf - ix_p12) / 1e6, ix_exc);
        }
    }
    const int rem_mode = getenv("K31_REM_P12") ? atoi(getenv("K31_REM_P12")) : 1;
    if (!g_rem_p12.on && rem_mode > 0) {
        size_t fr_b = 0, tot_b = 0;
        cudaMemGetInfo(&fr_b, &tot_b);
        const size_t need_fr = (rem_mode >= 2) ? ((size_t)1200 << 20) : ((size_t)600 << 20);
        if (fr_b > need_fr && k31_p12_init() == 0) {
            size_t bf_b = 0, p12_b = 0;
            long long n_exc = 0;
            std::vector<uint16_t> hbuf;
            for (int L = 0; L < K31_LAYERS; L++) {
                const k31_layer* l = &m->L[L];
                if (l->mla && E->long_ctx && l->ix_wq && !l->ix_wq_p12.data) {
                    const size_t n = (size_t)K31_DSA_HEADS * K31_DSA_HD, k = K31_QLORA;
                    hbuf.resize(n * k);
                    if (cudaMemcpy(hbuf.data(), l->ix_wq, n * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess)
                        rem_pack_p12_host(hbuf.data(), (int)n, (int)k, &g_rem_p12.ix_wq[L], &g_rem_p12.blob_ix[L], &bf_b, &p12_b, &n_exc);
                }
                if (rem_mode >= 2 && l->mla && m->world == 8 && l->qa && l->kva && !p12_of(m, &l->nq[NQ_QA])) {
                    const size_t n0 = 192, n1 = 72, k = K31_H;
                    hbuf.resize((n0 + n1) * k);
                    if (cudaMemcpy(hbuf.data(), l->qa + (size_t)m->rank * n0 * k, n0 * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                        cudaMemcpy(hbuf.data() + n0 * k, l->kva + (size_t)m->rank * n1 * k, n1 * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess)
                        rem_pack_p12_host(hbuf.data(), (int)(n0 + n1), (int)k, &g_rem_p12.qa_split[L], &g_rem_p12.blob_qa[L], &bf_b, &p12_b, &n_exc);
                }
                if (rem_mode >= 2 && l->moe && l->router_wb) {
                    const size_t n0 = 112, k = K31_H;
                    if (m->world == 4 && l->h1 && l->h1->router_wb) {
                        hbuf.resize(2 * n0 * k);
                        if (cudaMemcpy(hbuf.data(), l->router_wb, n0 * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
                            cudaMemcpy(hbuf.data() + n0 * k, l->h1->router_wb, n0 * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess)
                            rem_pack_p12_host(hbuf.data(), (int)(2 * n0), (int)k, &g_rem_p12.router[L], &g_rem_p12.blob_rt[L], &bf_b, &p12_b, &n_exc);
                    } else {
                        hbuf.resize(n0 * k);
                        if (cudaMemcpy(hbuf.data(), l->router_wb, n0 * k * 2, cudaMemcpyDeviceToHost) == cudaSuccess)
                            rem_pack_p12_host(hbuf.data(), (int)n0, (int)k, &g_rem_p12.router[L], &g_rem_p12.blob_rt[L], &bf_b, &p12_b, &n_exc);
                    }
                }
            }
            if (p12_b > 0) {
                g_rem_p12.on = 1;
                if (m->rank == 0) {
                    fprintf(stderr, "[rank 0] target remaining BF16 -> P12 lossless 12-bit: %.1f MB/step -> %.1f MB/step (saved %.1f MB/step DRAM read, %lld exceptions)\n",
                            bf_b / 1e6, p12_b / 1e6, (bf_b - p12_b) / 1e6, n_exc);
                }
            }
        }
    }
    {   // k31_bf16_linear2 sets a kernel attribute on its first call: do that before any graph capture
        k31_lin2 la; memset(&la, 0, sizeof la);
        la.x = E->xn; la.ldx = K31_H; la.M = 1; la.k = K31_H;
        for (int L = 0; L < K31_LAYERS; L++) {
            k31_layer* l = &m->L[L];
            if (!l->mla && l->aux_ok) { la.W0 = l->fa; la.n0 = K31_HD; la.out0 = E->fa; la.ld0 = K31_HD; la.W1 = l->b; la.n1 = K31_HEADS_R; la.out1 = E->b; la.ld1 = K31_HEADS_R; break; }
        }
        if (la.W0 && k31_bf16_linear2(&la, E->s)) return -1;
        memset(&la, 0, sizeof la);
        la.x = E->xn; la.ldx = K31_H; la.M = 1; la.k = K31_H;
        for (int L = 0; L < K31_LAYERS; L++) {
            k31_layer* l = &m->L[L];
            if (l->mla && l->mla_lin_ok) { la.W0 = l->qa; la.n0 = K31_QLORA; la.out0 = E->qa_n; la.ld0 = K31_QLORA; la.norm_w = l->qa_norm; la.eps = 1e-5f; la.d_sync = E->d_sync;
                                           la.W1 = l->kva; la.n1 = 576; la.out1 = E->kva; la.ld1 = 576; break; }
        }
        if (la.W0 && k31_bf16_linear2(&la, E->s)) return -1;
        cudaStreamSynchronize(E->s);
    }
    // default 4 chunks: 2016 tokens in 3.4 s vs 4.25 s unchunked (decode-once non-experts, joint experts, collective
    // stream at top priority). K31_PIPE_CHUNKS=1 turns it off.
    E->pipe_chunks = getenv("K31_PIPE_CHUNKS") ? atoi(getenv("K31_PIPE_CHUNKS")) : 4;
    // defaults: waves of 4 x 1984 rows (--mmax 7936), shared indexer selection
    // from the first sparse position (exact), asynchronous collectives where possible (K31_ASYNC unset = 2: on, falls
    // back to the NCCL path with a note if its requirements are not met; =1: required; =0: NCCL path).
    E->pipe_rows = getenv("K31_PIPE_ROWS") ? atoi(getenv("K31_PIPE_ROWS")) : 1984;
    E->ix_share = getenv("K31_IX_SHARE") ? atoi(getenv("K31_IX_SHARE")) : 1;      // -1: from position 16384 (old default)
    E->pipe_waves = getenv("K31_PIPE_WAVES") ? atoi(getenv("K31_PIPE_WAVES")) : 1; E->twin = 0; E->w_busy = 0;
    if (m->s8 && m->s8->total_cold_experts > 0) E->pipe_waves = 1;
    E->coll_own = getenv("K31_COLL_OWN") ? atoi(getenv("K31_COLL_OWN")) : 0;
    E->async_on = getenv("K31_ASYNC") ? atoi(getenv("K31_ASYNC")) : 2;
    // PEX (stage 2): the prefill's routed sums must stay fp32 for the PEX outputs. The asynchronous wave
    // runs the layers with PEX experts through the fp32 joint call (+ the PEX sums, then the cast into the send areas);
    // K31_PEX_ASYNC=0 turns the asynchronous collectives off with PEX as before
    if (E->pex && E->async_on && getenv("K31_PEX_ASYNC") && !atoi(getenv("K31_PEX_ASYNC"))) {
        if (m->rank == 0) fprintf(stderr, "[rank 0] PEX: asynchronous prefill collectives off (K31_PEX_ASYNC=0)\n");
        E->async_on = 0;
    }
    E->async_direct = getenv("K31_ASYNC_DIRECT") ? atoi(getenv("K31_ASYNC_DIRECT")) : 1;
    E->async_c = -1; E->dcp_async = 0; E->dcp_pend = 0; E->as_dbase = 0; E->as_ddec = -1; E->as_dcand = -1;
    E->router_cand = getenv("K31_ROUTER_CAND") ? atoi(getenv("K31_ROUTER_CAND")) : 1;
    E->moe_b16 = getenv("K31_MOE_B16") ? atoi(getenv("K31_MOE_B16")) : 1;
    E->fuse_on = getenv("K31_FUSE") ? atoi(getenv("K31_FUSE")) : (tp8_fast_on() ? 1 : 0);
    E->ar_cached = getenv("K31_AR_CACHED") ? atoi(getenv("K31_AR_CACHED")) : 1;
    E->sp_on = getenv("K31_SP") ? atoi(getenv("K31_SP")) : 1; E->sp = 0;
    E->fold_on = getenv("K31_FOLD") ? atoi(getenv("K31_FOLD")) : 1;      // default on  (KL-checked, bf16 storage)
    E->ps16_on = getenv("K31_PS16") ? atoi(getenv("K31_PS16")) : 1;      // default on  (KL-checked)
    E->fold_fmt = getenv("K31_FOLD_FMT") && !strcmp(getenv("K31_FOLD_FMT"), "f16") ? K31_FOLD_F16 : K31_FOLD_BF16;
    if (E->pipe_chunks > 8) E->pipe_chunks = 8;
    if (E->pipe_rows < 64) E->pipe_rows = 64;
    if (E->pipe_rows > Mmax) E->pipe_rows = Mmax;
    if (E->pipe_chunks >= 2 && E->pipe_rows * E->pipe_chunks > Mmax) E->pipe_rows = Mmax / E->pipe_chunks;   // a wave fits the parent's buffers
    {   // chunk rows a multiple of the world size: a wave is cut into whole W-row blocks (prefill_pipelined),
        // and with pipe_rows not such a multiple a chunk could get up to W - 1 rows more than the chunk engines hold
        // (--mmax 2000: 4 x 500-row buffers, chunks of 504 + 496 + 496 + 496). The defaults (1984, 992) are multiples.
        const int Wd = c->world > 0 ? c->world : 1;
        if (E->pipe_rows % Wd) {
            if (m->rank == 0) fprintf(stderr, "[rank 0] pipelined prefill: chunk rows %d -> %d (a multiple of the %d ranks)\n", E->pipe_rows, E->pipe_rows - E->pipe_rows % Wd, Wd);
            E->pipe_rows -= E->pipe_rows % Wd;
        }
    }
    if (E->mla_expanded || !E->moe_dev || E->prof_on == 1 || E->dump_dir || m->world == 4) E->pipe_chunks = 1;
    if (m->world == 4) { E->router_cand = 0; E->async_on = 0; }
    E->livemix = 0;
    if (livemix_tp_init(E)) { fprintf(stderr, "[rank %d] eng_init: livemix setup failed\n", m->rank); return -1; }
    if (E->pool && E->pool_np >= 64 && m->arq && !(m->s8 && m->s8->is_x1_mode) &&
        !(getenv("K31_POOL_TEST") && !strcmp(getenv("K31_POOL_TEST"), "perm"))) {
        void* mlat_ptrs[32];
        int n_mla = 0;
        for (int L = 0; L < K31_LAYERS && n_mla < 32; L++) {
            if (k31_is_mla(L) && E->mlat[L]) mlat_ptrs[n_mla++] = (void*)E->mlat[L];
        }
        const size_t page_bytes = (size_t)64 * (g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2));
        if (arq_free_kv_init(m, mlat_ptrs, n_mla, E->pool_np, page_bytes, E->s) != 0) {
            fprintf(stderr, "[rank %d] eng_init: arq_free_kv_init failed\n", m->rank);
            return -1;
        }
    }
    cudaDeviceSynchronize();
    return 0;
}

// second init step (after eng_init, defined below the forward code): create the shadow engines of the pipelined prefill
// now rather than inside the first long prefill
int eng_init_pipeline(k31_engine* E);

void eng_reset(k31_engine* E) {
    for (int L = 0; L < K31_LAYERS; L++) {
        if (E->conv_state[L]) cudaMemsetAsync(E->conv_state[L], 0, (size_t)3 * K31_A_R * 3 * 2, E->s);
        if (E->S[L]) cudaMemsetAsync(E->S[L], 0, (size_t)K31_HEADS_R * K31_HD * K31_HD * 4, E->s);
        if (E->conv_state_h1[L]) cudaMemsetAsync(E->conv_state_h1[L], 0, (size_t)3 * K31_A_R * 3 * 2, E->s);
        if (E->S_h1[L]) cudaMemsetAsync(E->S_h1[L], 0, (size_t)K31_HEADS_R * K31_HD * K31_HD * 4, E->s);
    }
    E->pos = 0;
    cudaStreamSynchronize(E->s);
}

// sequence state for prefix reuse (fwd.h): every KDA layer's conv state then its recurrent state, layer order
static const size_t ST_CONV = (size_t)3 * K31_A_R * 3 * 2, ST_S = (size_t)K31_HEADS_R * K31_HD * K31_HD * 4;
size_t eng_state_bytes(const k31_engine* E) {
    size_t n = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        if (E->conv_state[L] && E->S[L]) n += ST_CONV + ST_S;
        if (E->conv_state_h1[L] && E->S_h1[L]) n += ST_CONV + ST_S;
    }
    return n;
}
static int state_copy(k31_engine* E, char* dev, int save) {
    size_t o = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        if (!E->conv_state[L] || !E->S[L]) continue;
        if (save) { CU(cudaMemcpyAsync(dev + o, E->conv_state[L], ST_CONV, cudaMemcpyDeviceToDevice, E->s)); o += ST_CONV;
                    CU(cudaMemcpyAsync(dev + o, E->S[L], ST_S, cudaMemcpyDeviceToDevice, E->s)); o += ST_S; }
        else { CU(cudaMemcpyAsync(E->conv_state[L], dev + o, ST_CONV, cudaMemcpyDeviceToDevice, E->s)); o += ST_CONV;
               CU(cudaMemcpyAsync(E->S[L], dev + o, ST_S, cudaMemcpyDeviceToDevice, E->s)); o += ST_S; }
        if (E->conv_state_h1[L] && E->S_h1[L]) {
            if (save) { CU(cudaMemcpyAsync(dev + o, E->conv_state_h1[L], ST_CONV, cudaMemcpyDeviceToDevice, E->s)); o += ST_CONV;
                        CU(cudaMemcpyAsync(dev + o, E->S_h1[L], ST_S, cudaMemcpyDeviceToDevice, E->s)); o += ST_S; }
            else { CU(cudaMemcpyAsync(E->conv_state_h1[L], dev + o, ST_CONV, cudaMemcpyDeviceToDevice, E->s)); o += ST_CONV;
                   CU(cudaMemcpyAsync(E->S_h1[L], dev + o, ST_S, cudaMemcpyDeviceToDevice, E->s)); o += ST_S; }
        }
    }
    CU(cudaStreamSynchronize(E->s));
    return 0;
}
int eng_state_save(k31_engine* E, void* dev, int* pos) { *pos = E->pos; return state_copy(E, (char*)dev, 1); }
int eng_state_load(k31_engine* E, const void* dev, int pos) {
    if (pos < 0 || pos > E->Cmax) return -1;
    CK(state_copy(E, (char*)dev, 0));
    E->pos = pos;
    return 0;
}

// ------------------------------------------------------------------------------------------- pool cache (fwd.h)
int eng_pool_set_table(k31_engine* E, const int* tbl, int n) {
    if (!E->pool || n < 0 || n > E->pool_np) return -1;
    if (n > 0 && tbl && E->m && E->m->arq) arq_free_kv_touch_pages(E->m, tbl, n, E->s);
    for (int i = 0; i < E->pool_np; i++) {
        const int v = i < n ? tbl[i] : E->pool_np;
        if (v < 0 || v > E->pool_np) { fprintf(stderr, "[rank %d] pool: bad table entry %d -> %d\n", E->m->rank, i, v); return -1; }
        E->h_pmap[i] = v;
    }
    CU(cudaMemcpyAsync(E->pmap, E->h_pmap, (size_t)E->pool_np * 4, cudaMemcpyHostToDevice, E->s));
    CU(cudaStreamSynchronize(E->s));
    return 0;
}
int eng_pool_copy_page(k31_engine* E, int src, int dst) {
    if (!E->pool || src < 0 || dst < 0 || src >= E->pool_np || dst >= E->pool_np) return -1;
    if (E->m && E->m->arq) {
        const int pgs[2] = {src, dst};
        arq_free_kv_touch_pages(E->m, pgs, 2, E->s);
    }
    const size_t lb = (size_t)64 * (g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2));
    for (int L = 0; L < K31_LAYERS; L++) {
        if (!E->mlat[L]) continue;
        CU(cudaMemcpyAsync((char*)E->mlat[L] + dst * lb, (const char*)E->mlat[L] + src * lb, lb, cudaMemcpyDeviceToDevice, E->s));
        if (E->ixk[L]) {
            CU(cudaMemcpyAsync(E->ixk[L] + (size_t)dst * K31_DSA_PAGE_BYTES, E->ixk[L] + (size_t)src * K31_DSA_PAGE_BYTES,
                               K31_DSA_PAGE_BYTES, cudaMemcpyDeviceToDevice, E->s));
            if (E->ixb_np > 0) {
                const size_t bnd_off = (size_t)E->ixb_np * K31_DSA_PAGE_BYTES;
                const size_t bnd_one = k31_dsa_bounds_bytes(64);
                CU(cudaMemcpyAsync(E->ixk[L] + bnd_off + (size_t)dst * bnd_one, E->ixk[L] + bnd_off + (size_t)src * bnd_one,
                                   bnd_one, cudaMemcpyDeviceToDevice, E->s));
            }
        }
    }
    CU(cudaStreamSynchronize(E->s));
    return 0;
}
int eng_pool_dense(k31_engine* E, int len) {
    if (!E->pool) return -1;
    const int n = len < 2048 ? len : 2048, np = (n + 63) / 64, D = E->dcp;
    if (np <= 0) return 0;
    const size_t lb = (size_t)64 * 576 * 2;
    const size_t lb_src = (size_t)64 * (g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2));
    if (D == 1) {
        for (int L = 0; L < K31_LAYERS; L++) {
            if (!E->mlat[L]) continue;
            for (int P = 0; P < np; P++) {
                if (g_mlat12.on)
                    CK(hk_mlat12_unpack_rows((const char*)E->mlat[L] + (size_t)E->h_pmap[P] * lb_src, 64, E->mden[L] + (size_t)P * 64 * 576, E->s));
                else
                    CU(cudaMemcpyAsync((char*)E->mden[L] + P * lb, (const char*)E->mlat[L] + (size_t)E->h_pmap[P] * lb, lb, cudaMemcpyDeviceToDevice, E->s));
            }
        }
    } else {               // member j sends its pages P = k D + j (k < npk) of every MLA layer; all-gather; placed by P
        const int npk = (32 + D - 1) / D, j = E->dcp_j;
        int li = 0;
        for (int L = 0; L < K31_LAYERS; L++) {
            if (!E->mlat[L]) continue;
            for (int k = 0; k < npk; k++) {
                if (k * D + j < np) {
                    if (g_mlat12.on)
                        CK(hk_mlat12_unpack_rows((const char*)E->mlat[L] + (size_t)E->h_pmap[k] * lb_src, 64,
                                                 (BF16*)(E->pool_sb + ((size_t)li * npk + k) * lb), E->s));
                    else
                        CU(cudaMemcpyAsync(E->pool_sb + ((size_t)li * npk + k) * lb, (const char*)E->mlat[L] + (size_t)E->h_pmap[k] * lb, lb, cudaMemcpyDeviceToDevice, E->s));
                }
            }
            li++;
        }
        const size_t sb = (size_t)li * npk * lb;
        CK(comm_allgather(E->dc, E->pool_sb, E->pool_rb, sb, E->s));
        li = 0;
        for (int L = 0; L < K31_LAYERS; L++) {
            if (!E->mlat[L]) continue;
            for (int P = 0; P < np; P++)
                CU(cudaMemcpyAsync((char*)E->mden[L] + P * lb, E->pool_rb + (size_t)(P % D) * sb + ((size_t)li * npk + P / D) * lb, lb, cudaMemcpyDeviceToDevice, E->s));
            li++;
        }
    }
    CU(cudaStreamSynchronize(E->s));
    return 0;
}
int eng_pool_check(k31_engine* E) {
    if (!E->pool) return 0;
    int v = 0;
    CU(cudaMemcpy(&v, E->perr, 4, cudaMemcpyDeviceToHost));
    if (v) CU(cudaMemset(E->perr, 0, 4));
    return v;
}
void eng_pf_x2_kv_update(k31_engine* E, const uint64_t* free_bmap, int nwords, int reset_seq_pred, int premasked) {
    if (!E || !E->m || (!E->m->s8 && !E->m->arq)) return;
    if (!E->pool || E->pool_np <= 0 || !free_bmap || nwords <= 0) {
        if (E->m->s8) s8_tier_x1_kv_cache_update(E->m, nullptr, 0, 0, 0, nullptr, 0, reset_seq_pred, E->s);
        if (E->m->arq) arq_free_kv_cache_update(E->m, nullptr, 0, 0, 0, nullptr, 0, reset_seq_pred, E->s);
        return;
    }
    std::vector<uint64_t> safe_bm(free_bmap, free_bmap + nwords);
    if (!premasked && E->h_pmap) {
        for (int i = 0; i < E->pool_np; i++) {
            const int pg = E->h_pmap[i];
            if (pg >= 0 && pg < E->pool_np && (pg >> 6) < nwords) {
                safe_bm[(size_t)(pg >> 6)] &= ~(1ULL << (pg & 63));
            }
        }
    }
    void* mlat_ptrs[32];
    int n_mla = 0;
    for (int L = 0; L < K31_LAYERS && n_mla < 32; L++) {
        if (k31_is_mla(L) && E->mlat[L]) mlat_ptrs[n_mla++] = (void*)E->mlat[L];
    }
    const size_t page_bytes = (size_t)64 * (g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2));
    if (E->m->s8) s8_tier_x1_kv_cache_update(E->m, mlat_ptrs, n_mla, E->pool_np, page_bytes, safe_bm.data(), nwords, reset_seq_pred, E->s);
    if (E->m->arq) arq_free_kv_cache_update(E->m, mlat_ptrs, n_mla, E->pool_np, page_bytes, safe_bm.data(), nwords, reset_seq_pred, E->s);
}

// Collectives of a shadow engine (a chunk of the pipelined prefill) run on the parent's collective stream: hand the
// chunk's stream over to it and back with an event. Plain engines: the collective runs on E->s.
static cudaStream_t cbeg(k31_engine* E) {
    if (!E->zs || E->coll_own) return E->s;      // plain engine, or a chunk with its own communicator: on its own stream
    cudaEventRecord(E->ev_c, E->s); cudaStreamWaitEvent(E->zs, E->ev_c, 0);
    k31_engine* R = E->prof_root ? E->prof_root : E;
    E->prof_open = -1;
    if (R->prof_on == 3 && R->prof_n + 2 <= K31_PROF_CAP) {      // start mark of this collective (after the chunk handed over)
        cudaEventRecord(R->prof_ev[R->prof_n], E->zs); R->prof_cat[R->prof_n] = (unsigned char)E->prof_cur;
        E->prof_open = R->prof_n; R->prof_n += 2;
    }
    return E->zs;
}
static void cend(k31_engine* E) {
    if (!E->zs || E->coll_own) return;
    if (E->prof_open >= 0) { k31_engine* R = E->prof_root ? E->prof_root : E; cudaEventRecord(R->prof_ev[E->prof_open + 1], E->zs); E->prof_open = -1; }
    cudaEventRecord(E->ev_c, E->zs); cudaStreamWaitEvent(E->s, E->ev_c, 0);
}

// sequence-parallel residual stream (defined before layer_attn)
static int sp_r0(const k31_engine* E, int M);
static int sp_block_end(k31_engine* E, int L, int M);

// all_gather of [M, w] column shards -> [M, world*w]
static int ag_cols(k31_engine* E, const BF16* local, int M, int w, BF16* gath, BF16* out) {
    cudaStream_t cs = cbeg(E);
    if (comm_roce_fits(E->c, (size_t)M * w * 2)) { CK(comm_allgather_cols(E->c, local, out, (size_t)M, (size_t)w * 2, cs)); cend(E); return 0; }
    CK(comm_allgather(E->c, local, gath, (size_t)M * w * 2, cs));
    cend(E);
    CK(hk_gather_cols(gath, M, w, E->c->world, out, E->s));
    return 0;
}
static int ag_cols_f32(k31_engine* E, const float* local, int M, int w, float* gath, float* out) {
    cudaStream_t cs = cbeg(E);
    if (comm_roce_fits(E->c, (size_t)M * w * 4)) { CK(comm_allgather_cols(E->c, local, out, (size_t)M, (size_t)w * 4, cs)); cend(E); return 0; }
    CK(comm_allgather(E->c, local, gath, (size_t)M * w * 4, cs));
    cend(E);
    CK(hk_gather_cols_f32(gath, M, w, E->c->world, out, E->s));
    return 0;
}

// all-reduce the fp32 partial sums in part_h [M, H] and apply them to the prefix stream:
// add: prefix = bf16(prefix + bf16(sum));  !add (first layer of an attn_res block): prefix = bf16(sum)
// merged RoCE collectives usable for this step size (decode / verify)
// (not for the chunk engines of a wave, whatever their streams: their schedule has no merged steps)
static int merged(k31_engine* E, int M) { return M <= 16 && E->roce_merge && !E->zs && !E->prep && comm_roce_fits(E->c, (size_t)M * (K31_H + K31_D) * 4); }
extern int s8_tier_x1_pf_active(k31_model* m, int refresh, cudaStream_t stream);
extern int s8_tier_x1_prefill_router_d2h_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw, int M, cudaStream_t stream);
extern int s8_tier_x1_prefill_exact_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw, int M, cudaStream_t stream);
extern int s8_tier_x1_prefill_set_ybf(__nv_bfloat16* d_ybf);
extern int s8_tier_x1_prefill_did_ybf(void);
extern int s8_tier_x1_prefill_set_multi(void* ws_h1, size_t ws_h1_bytes, cudaStream_t s_h1, const cudaEvent_t* evs);
extern int s8_tier_2pass_in_verify(void);
extern int s8_tier_2pass_verify_moe_forward(k31_model* m, int L, const uint16_t* xl_log,
                                            const __nv_bfloat16* lat, const int32_t* d_ridx, const float* d_rw,
                                            int M, float* d_y,
                                            void* ws0, size_t ws0_b, void* ws1, size_t ws1_b,
                                            cudaStream_t s0, cudaStream_t s1, const cudaEvent_t* evs);
extern "C" int k31_moe_experts_multi_ex(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx,
                                        const float* rw, int M, float* y, const float* y_add, __nv_bfloat16* y_bf16,
                                        void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                        const cudaEvent_t* evs);

struct tp4_zcoll_state {
    const k31_engine* owner;
    cudaEvent_t ev_fg_ready, ev_fg_done, ev_sh_ready, ev_sh_done;
    cudaEvent_t ev_pp[12];
    int inited, fg_inflight, sh_inflight, pf_nvme_active, early_topk_layer, ybf_ready;
    int pp_active, pp_att_done, pp_xn_inflight, pp_moe_tail_done;
    int sh_prefolded;
    k31_exl3_fold f_sh_gu4, f_sh_sd01;
    void *wf_sh_gu4, *wf_sh_sd01;
};
static tp4_zcoll_state g_tp4_zc = {};
static inline int tp4_bgfold_on(void) {
    static int mode = -1;
    if (mode < 0) { const char* v = getenv("K31_TP4_BGFOLD"); mode = (v && *v) ? atoi(v) : 2; }
    return mode;
}
static tp4_zcoll_state* tp4_zc_get(const k31_engine* E) {
    if (!E || !(is_tp4(E) || (tp8_fast_on() && E->m && E->m->world == 8)) || E->prep || E->zs || !E->zstream) return nullptr;
    if (!g_tp4_zc.inited) {
        if (cudaEventCreateWithFlags(&g_tp4_zc.ev_fg_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_tp4_zc.ev_fg_done,  cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_tp4_zc.ev_sh_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_tp4_zc.ev_sh_done,  cudaEventDisableTiming) != cudaSuccess) return nullptr;
        for (int i = 0; i < 12; i++) {
            if (cudaEventCreateWithFlags(&g_tp4_zc.ev_pp[i], cudaEventDisableTiming) != cudaSuccess) return nullptr;
        }
        g_tp4_zc.inited = 1;
    }
    g_tp4_zc.owner = E;
    return &g_tp4_zc;
}
static inline int tp4_zc_can(const k31_engine* E, int L, int M) {
    static int on = -1;
    if (on < 0) { const char* v = getenv("K31_TP4_ZCOLL"); on = !(v && atoi(v) == 0); }
    if (!on || !E || E->prep || E->zs || !E->zstream || !E->ps16_on || L < 1 || L >= K31_LAYERS || !E->m || !E->m->L[L].moe)
        return 0;
    if (merged((k31_engine*)E, M) || (getenv("K31_FAKE_COLL") && atoi(getenv("K31_FAKE_COLL")) > 0)) return 0;
    const int rw_cols = is_tp4(E) ? 224 : 112;
    const int lat_slot = is_tp4(E) ? 1024 : 512;
    if (comm_roce_fits(E->c, (size_t)M * (size_t)rw_cols * 4) ||
        comm_roce_fits(E->c, (size_t)M * (size_t)lat_slot * 2) ||
        comm_roce_fits(E->c, (size_t)M * K31_H * 2)) return 0;
    if (is_tp4(E)) return M >= 128 && E->m->L[L].h1 != nullptr;
    return tp8_fast_on() && E->m->world == 8 && M >= 128;
}
static inline int ps16_step(k31_engine* E, int M) { return E->ps16_on && (E->sp || (M > 64 && !merged(E, M))); }
static inline int tp4_x1_pf_late_shared(const k31_engine* E, int L, int M) {
    if (!(is_tp4(E) && !E->prep && !E->zs && M > 16 && !merged((k31_engine*)E, M) &&
          E->m && L >= 1 && L < K31_LAYERS && E->m->L[L].moe && E->m->L[L].h1 &&
          E->m->s8 && E->m->s8->is_x1_mode && E->m->s8->x1_pf_cap > 0)) return 0;
    if (g_tp4_zc.early_topk_layer == L) return 0;
    return g_tp4_zc.pf_nvme_active >= 2;
}
static inline int tp4_sp_want(const k31_engine* E, int M) {
    static int on = -1;
    if (on < 0) { const char* v = getenv("K31_TP4_SP"); on = !(v && atoi(v) == 0); }
    return on && is_tp4(E) && !E->prep && !E->zs && E->sp_on && E->ps16_on && E->c && E->c->world == 4 &&
           M >= 128 && (M % 4) == 0 && !merged((k31_engine*)E, M);
}
static inline int tp4_pp_want(const k31_engine* E, int M) {
    static int on = -1;
    if (on < 0) { const char* v = getenv("K31_TP4_PP"); on = !(v && atoi(v) == 0); }
    return on && is_tp4(E) && !E->prep && !E->zs && E->zstream && E->sp && E->ps16_on &&
           E->c && E->c->world == 4 && E->m && !E->m->latup_all && !E->pex && !E->mb_n && !E->dump_dir &&
           M >= 512 && (M % 8) == 0 && !merged((k31_engine*)E, M) &&
           !comm_roce_fits(E->c, (size_t)(M / 8) * K31_H * 2) &&
           !(getenv("K31_FAKE_COLL") && atoi(getenv("K31_FAKE_COLL")) > 0);
}
static int tp4_pp_rs_2half_bf16(k31_comm* c, BF16* src, int M, int cols, BF16* dst_own2, cudaStream_t s) {
    const int Mc = M / 2, Mo = Mc / c->world;
    const size_t nh = (size_t)Mc * (size_t)cols, no = (size_t)Mo * (size_t)cols;
    if (ncclGroupStart() != ncclSuccess) return -1;
    int bad = comm_reduce_scatter_bf16(c, src, nh, dst_own2, s) != 0;
    bad |= comm_reduce_scatter_bf16(c, src + nh, nh, dst_own2 + no, s) != 0;
    bad |= ncclGroupEnd() != ncclSuccess;
    return bad ? -1 : 0;
}
static int tp4_pp_norm_half(k31_engine* E, const float* weff, int j, const BF16* norm_w, int M, int half, BF16* dst);
static int tp4_pp_oproj_and_coll(k31_engine* E, int L, int M, const k31_exl3_mat* q0, const k31_exl3_mat* q1, const BF16* X01,
                                 const k31_exl3_fold* pre_f = nullptr, const void* pre_wf = nullptr);

// L2 prefetch hints for the next merged collective: the weights the kernels right after it will stream (the DRAM path
// is idle while a collective waits for its peers; kernels/roce/README.md). Results are unaffected.
static size_t tbytes(const k31_exl3_mat* w) { return (size_t)(w->k / 16) * (w->n / 16) * 16 * w->K * 2; }
static void pf_add(k31_pf_region* r, int* n, const void* p, size_t bytes, size_t cap) {
    if (!p || *n >= 8) return;
    r[*n].ptr = p; r[*n].bytes = bytes < cap ? bytes : cap; (*n)++;
}
#define PF_ALL ((size_t)1 << 30)
#define PF_HEAD ((size_t)2 << 20)       // of a matrix larger than the wait can stage: its first 2 MiB
// hints for the BF16
// non-expert matrices too (K31_NE=bf16): until now only their EXL3 forms, the router, the latent-down head and the MLA
// q_a / kv_a were hinted, so a BF16 engine waited in its collectives with the DRAM path idle. K31_PF_BF16 (default 1;
// 0 = the hints of before). K31_PF_BF16_MB (default 2, 1..64): MiB hinted of a BF16 matrix that is one of several
// readers after a wait (KDA q / k / v / g); the shared gate / up (two readers) get twice that each, the latent down
// and the latent up (6.4 MB, the only large reader) go whole. Every collective still caps its hints at
// K31_ROCE_PF_BYTES (8 MiB), in list order. Hints change no result.
// (K31_NE_P12) the region a decode step reads of non-expert slot i when it has no EXL3 form: the plain BF16 matrix w
// (bf_bytes), or its 12-bit form
static void pf_ne(const k31_engine* E, const k31_layer* l, int i, const BF16* w, size_t bf_bytes, size_t cap, k31_pf_region* r, int* n) {
    if (E->m->p12_on && l->p12[i].data) pf_add(r, n, l->p12[i].data, k31_p12_data_bytes(l->p12[i].n, l->p12[i].k), cap);
    else pf_add(r, n, w, bf_bytes, cap);
}
static int pf_bf16(void) { static int v = -1; if (v < 0) v = getenv("K31_PF_BF16") ? atoi(getenv("K31_PF_BF16")) != 0 : 1; return v; }
static size_t pf_bf16_head(void) {
    static long v = -1;
    if (v < 0) { v = getenv("K31_PF_BF16_MB") ? atol(getenv("K31_PF_BF16_MB")) : 2; if (v < 1) v = 1; if (v > 64) v = 64; }
    return (size_t)v << 20;
}
// the attention weights of layer L (what follows the last collective of layer L - 1)
static void pf_attn(k31_engine* E, int L, k31_pf_region* r, int* n) {
    if (L >= K31_LAYERS) return;
    const k31_layer* l = &E->m->L[L];
    if (l->mla) {
        const k31_p12_mat* ixp = l->ix_wq_p12.data ? &l->ix_wq_p12 : ((g_rem_p12.on && g_rem_p12.ix_wq[L].data) ? &g_rem_p12.ix_wq[L] : 0);
        if (g_rem_p12.on && g_rem_p12.qa_split[L].data) {
            pf_add(r, n, g_rem_p12.qa_split[L].data, k31_p12_data_bytes(g_rem_p12.qa_split[L].n, g_rem_p12.qa_split[L].k), PF_ALL);
            if (ixp) pf_add(r, n, ixp->data, k31_p12_data_bytes(ixp->n, ixp->k), PF_HEAD);
            return;
        }
        pf_ne(E, l, NQ_QA, l->qa, PF_ALL, PF_HEAD, r, n); pf_ne(E, l, NQ_KVA, l->kva, PF_ALL, PF_HEAD, r, n);
        if (ixp) pf_add(r, n, ixp->data, k31_p12_data_bytes(ixp->n, ixp->k), PF_HEAD);
        return;
    }
    const BF16* bw[4] = {l->q, l->k, l->v, l->g};
    const size_t qkv_cap = (is_tp4(E) && l->h1) ? (PF_HEAD / 2) : PF_HEAD;
    for (int i = NQ_Q; i <= NQ_G; i++) {
        if (l->nq[i].trellis) pf_add(r, n, l->nq[i].trellis, tbytes(&l->nq[i]), qkv_cap);
        else if (pf_bf16()) pf_ne(E, l, i, bw[i - NQ_Q], (size_t)K31_A_R * K31_H * 2, pf_bf16_head(), r, n);
    }
    if (is_tp4(E) && l->h1) {
        const k31_layer_h1* h = l->h1;
        const BF16* hbw[4] = {h->q, h->k, h->v, h->g};
        for (int i = NQ_Q; i <= NQ_G; i++) {
            if (h->nq[i].trellis) pf_add(r, n, h->nq[i].trellis, tbytes(&h->nq[i]), qkv_cap);
            else if (pf_bf16()) pf_add(r, n, hbw[i - NQ_Q], (size_t)K31_A_R * K31_H * 2, pf_bf16_head());
        }
    }
}
static int pf_issue(k31_engine* E, const k31_pf_region* r, int n) {
    if (n > 0) CK(k31_roce_prefetch(E->c->roce, r, n));
    return 0;
}

static int reduce_into_prefix(k31_engine* E, int M, int add) {
    size_t n = (size_t)M * K31_H;
    if (merged(E, M)) {      // all-reduce with the residual epilogue (bit-equal to all-reduce + add / cast)
        CK(k31_roce_allreduce_f32_res(E->c->roce, E->part_h, E->prefix, n, add ? K31_ROCE_ADD : K31_ROCE_SET, E->s));
        return 0;
    }
    if (ps16_step(E, M)) {
        cudaStream_t cs = cbeg(E);
        CK(comm_allreduce_bf16(E->c, E->part_bf, n, cs));
        cend(E);
        if (add) CK(k31_add_bf16(E->prefix, E->part_bf, n, E->prefix, E->s));
        else CU(cudaMemcpyAsync(E->prefix, E->part_bf, n * 2, cudaMemcpyDeviceToDevice, E->s));
        return 0;
    }
    cudaStream_t cs = cbeg(E);
    CK(comm_allreduce_f32_bf16(E->c, E->part_h, n, add ? E->part_bf : E->prefix, E->rs32, E->rs16, cs));
    cend(E);
    if (add) CK(k31_add_bf16(E->prefix, E->part_bf, n, E->prefix, E->s));
    return 0;
}

// gate-input form of a decode / verify step: 1 = f_a rows kept and f = f_b(f_a) computed inside the KDA kernel (own
// BF16 linear for f_a and b; faster for few rows, and up to M <= 16 on TP4 dual-half where it eliminates 5 cuBLAS calls/layer)
static int kda_fa_max(const k31_model* m) {
    static int fm = -2;
    if (fm == -2) { const char* v = getenv("K31_KDA_FA_MAX"); fm = v ? atoi(v) : -1; }
    return fm >= 0 ? fm : (m && m->world == 4 ? 16 : 4);
}
static int kda_fa_form(const k31_layer* l, int M) { return M <= 4 && l->aux_ok; }
static int kda_fa_form_tp(const k31_model* m, const k31_layer* l, int M) {
    return M <= kda_fa_max(m) && l->aux_ok && (!l->h1 || l->h1->aux_ok);
}

static int attention_kda(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    if (is_tp4(E) && l->h1 && !E->mb_n && M > 64) {
        k31_layer_h1* h = l->h1;
        const k31_exl3_mat* w4_0[4] = {&l->nq[NQ_Q], &l->nq[NQ_K], &l->nq[NQ_V], &l->nq[NQ_G]};
        const k31_exl3_mat* w4_1[4] = {&h->nq[NQ_Q], &h->nq[NQ_K], &h->nq[NQ_V], &h->nq[NQ_G]};
        const size_t y4_b = (size_t)M * (4 * K31_A_R) * 2;
        if (can_fold_ws_extra(E, M, w4_0, 4, y4_b) && can_fold_ws_extra(E, M, w4_1, 4, y4_b) &&
            can_fold_vstack2_ws(E, M, &l->nq[NQ_O], &h->nq[NQ_O])) {
            PM(P_QKV);
            const size_t w_fa_b = (size_t)K31_HD * K31_H * 2, w_b_b = (size_t)K31_HEADS_R * K31_H * 2;
            const size_t w_fab_tot = ws_al256(w_fa_b + 2 * w_b_b);
            const size_t y_fab_b = (size_t)M * (size_t)(K31_HD + 2 * K31_HEADS_R) * 2;
            const size_t fold0_b = ws_al256(k31_exl3_fold_bytes(w4_0, 4));
            const size_t fold1_b = ws_al256(k31_exl3_fold_bytes(w4_1, 4));
            const int bgf = tp4_bgfold_on();
            if (g_tp4_zc.pp_xn_inflight == 1 && bgf > 0 && fold0_b + w_fab_tot + y_fab_b <= E->ws_bytes) {
                // Step 5: Pre-fold w4_0 (E->ws) + w4_1 (E->tp4_ws_h1) + stage w_fab UNDER AllGather(xn_0/1) on zstream!
                k31_exl3_fold f_w0, f_w1;
                int have_f1 = 0;
                CK(k31_exl3_fold_prepare(w4_0, 4, E->fold_fmt, E->ws, &f_w0, E->s));
                BF16* w_fab = (BF16*)((char*)E->ws + fold0_b);
                BF16* y_fab = (BF16*)((char*)w_fab + w_fab_tot);
                CU(cudaMemcpyAsync(w_fab, l->fa, w_fa_b, cudaMemcpyDeviceToDevice, E->s));
                CU(cudaMemcpyAsync((char*)w_fab + w_fa_b, l->b, w_b_b, cudaMemcpyDeviceToDevice, E->s));
                CU(cudaMemcpyAsync((char*)w_fab + w_fa_b + w_b_b, h->b, w_b_b, cudaMemcpyDeviceToDevice, E->s));
                if (E->tp4_ws_h1 && E->tp4_ws_h1_bytes >= fold1_b) {
                    CK(k31_exl3_fold_prepare(w4_1, 4, E->fold_fmt, E->tp4_ws_h1, &f_w1, E->s));
                    have_f1 = 1;
                }
                g_tp4_zc.pp_xn_inflight = 0;
                CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
                CK(gemm(E, E->xn, M, K31_H, w_fab, K31_HD + 2 * K31_HEADS_R, y_fab, 0));
                CK(tp4_split_fab_bf16(y_fab, M, E->fa, E->b, E->su, E->s));

                BF16* y_qkvg = (BF16*)((char*)E->ws + fold0_b);
                CK(k31_exl3_fold_apply(&f_w0, E->ws, E->xn, K31_H, M, y_qkvg, 4 * K31_A_R, 1, 0, (void*)E->cb, E->s));
                CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, E->q, E->k, E->v, E->g, E->s));
                CK(gemm(E, E->fa, M, K31_HD, l->fb, K31_A_R, E->f, 0));
                PM(P_ATTN);
                if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));
                CK(k31_kda_forward(&l->kda, M, E->q, E->k, E->v, E->f, E->b, E->g, E->conv_state[L], E->S[L], E->o, E->ws, E->s));

                PM(P_QKV);
                if (have_f1) {
                    BF16* y_qkvg1 = (BF16*)E->ws;
                    CK(k31_exl3_fold_apply(&f_w1, E->tp4_ws_h1, E->xn, K31_H, M, y_qkvg1, 4 * K31_A_R, 1, 0, (void*)E->cb, E->s));
                    CK(tp4_split4_eq_bf16(y_qkvg1, M, K31_A_R, E->q, E->k, E->v, E->g, E->s));
                } else {
                    CK(lin_fold_ws(E, w4_1, 4, E->xn, K31_H, M, y_qkvg, 4 * K31_A_R, 1));
                    CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, E->q, E->k, E->v, E->g, E->s));
                }
                CK(gemm(E, E->fa, M, K31_HD, h->fb, K31_A_R, E->f, 0));
            } else {
                if (g_tp4_zc.pp_xn_inflight == 1) {
                    g_tp4_zc.pp_xn_inflight = 0;
                    CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
                }
                // 1. Fused [fa (128), l->b (12), h->b (12)] in ONE BF16 GEMM (saves 2 full E->xn DRAM reads!)
                BF16* w_fab = (BF16*)E->ws;
                BF16* y_fab = (BF16*)((char*)E->ws + w_fab_tot);
                CU(cudaMemcpyAsync(w_fab, l->fa, w_fa_b, cudaMemcpyDeviceToDevice, E->s));
                CU(cudaMemcpyAsync((char*)w_fab + w_fa_b, l->b, w_b_b, cudaMemcpyDeviceToDevice, E->s));
                CU(cudaMemcpyAsync((char*)w_fab + w_fa_b + w_b_b, h->b, w_b_b, cudaMemcpyDeviceToDevice, E->s));
                CK(gemm(E, E->xn, M, K31_H, w_fab, K31_HD + 2 * K31_HEADS_R, y_fab, 0));
                CK(tp4_split_fab_bf16(y_fab, M, E->fa, E->b, E->su, E->s)); // b1 safely held in E->su [M, 12]

                // 2. Half-0 4-way wide fold [q0, k0, v0, g0] -> ONE [M, 7168]x[7168, 6144] GEMM!
                BF16* y_qkvg = (BF16*)((char*)E->ws + fold0_b);
                CK(lin_fold_ws(E, w4_0, 4, E->xn, K31_H, M, y_qkvg, 4 * K31_A_R, 1));
                CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, E->q, E->k, E->v, E->g, E->s));
                CK(gemm(E, E->fa, M, K31_HD, l->fb, K31_A_R, E->f, 0));
                PM(P_ATTN);
                if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));
                CK(k31_kda_forward(&l->kda, M, E->q, E->k, E->v, E->f, E->b, E->g, E->conv_state[L], E->S[L], E->o, E->ws, E->s));

                // 3. Half-1 4-way wide fold [q1, k1, v1, g1] -> ONE [M, 7168]x[7168, 6144] GEMM!
                PM(P_QKV);
                CK(lin_fold_ws(E, w4_1, 4, E->xn, K31_H, M, y_qkvg, 4 * K31_A_R, 1));
                CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, E->q, E->k, E->v, E->g, E->s));
                CK(gemm(E, E->fa, M, K31_HD, h->fb, K31_A_R, E->f, 0));
            }
            PM(P_ATTN);
            const k31_exl3_mat *qo0 = &l->nq[NQ_O], *qo1 = &h->nq[NQ_O];
            const size_t hb_o = (size_t)qo0->k * (size_t)qo0->n * 2;
            k31_exl3_fold f_o0, f_o1;
            int bg_o = 0;
            if (bgf >= 2 && g_tp4_zc.pp_active && ps16_step(E, M) && E->tp4_ws_h1 && E->tp4_s_h1 &&
                2 * hb_o <= E->tp4_ws_h1_bytes) {
                CU(cudaEventRecord(E->tp4_evs[0], E->s));
                CU(cudaStreamWaitEvent(E->tp4_s_h1, E->tp4_evs[0], 0));
                CK(k31_exl3_fold_prepare(&qo0, 1, K31_FOLD_BF16, E->tp4_ws_h1, &f_o0, E->tp4_s_h1));
                CK(k31_exl3_fold_prepare(&qo1, 1, K31_FOLD_BF16, (char*)E->tp4_ws_h1 + hb_o, &f_o1, E->tp4_s_h1));
                f_o0.k = 2 * qo0->k;
                CU(cudaEventRecord(E->tp4_evs[1], E->tp4_s_h1));
                bg_o = 1;
            }
            CK(k31_kda_forward(&h->kda, M, E->q, E->k, E->v, E->f, E->su, E->g, E->conv_state_h1[L], E->S_h1[L], E->att, E->ws, E->s));
            if (E->zs) CU(cudaEventRecord(E->ev_state, E->s));

            // 4. Stacked [o0 | o1] x [l->o ; h->o] -> ONE [M, 3072]x[3072, 7168] GEMM straight into part_bf / part_h!
            PM(P_OPROJ);
            CK(tp4_concat_cols_bf16(E->o, E->att, M, K31_A_R, K31_A_R, E->sg, E->s));
            if (bg_o) {
                CU(cudaStreamWaitEvent(E->s, E->tp4_evs[1], 0));
                return tp4_pp_oproj_and_coll(E, L, M, qo0, qo1, E->sg, &f_o0, E->tp4_ws_h1);
            }
            if (g_tp4_zc.pp_active && ps16_step(E, M)) return tp4_pp_oproj_and_coll(E, L, M, qo0, qo1, E->sg);
            if (ps16_step(E, M)) CK(lin_fold_vstack2_ws(E, qo0, qo1, E->sg, 2 * K31_A_R, M, E->part_bf, K31_H, 1));
            else                 CK(lin_fold_vstack2_ws(E, qo0, qo1, E->sg, 2 * K31_A_R, M, E->part_h,  K31_H, 0));
            return 0;
        }
    }
    if (g_tp4_zc.pp_xn_inflight == 1) {
        g_tp4_zc.pp_xn_inflight = 0;
        CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
    }
    static int kda_dual_on = -1;
    if (kda_dual_on < 0) { const char* v = getenv("K31_TP4_KDA_DUAL"); kda_dual_on = !(v && atoi(v) == 0); }
    if (kda_dual_on && is_tp4(E) && l->h1 && !E->mb_n && M <= 16 && E->tp4_ws_h1 &&
        l->nq[NQ_Q].trellis && l->nq[NQ_K].trellis && l->nq[NQ_V].trellis && l->nq[NQ_G].trellis &&
        l->h1->nq[NQ_Q].trellis && l->h1->nq[NQ_K].trellis && l->h1->nq[NQ_V].trellis && l->h1->nq[NQ_G].trellis) {
        k31_layer_h1* h = l->h1;
        BF16 *p0 = E->kin[L], *p1 = E->kin_h1[L];
        BF16 *q0 = p0, *k0 = p0 + 16 * K31_A_R, *v0 = p0 + 32 * K31_A_R, *g0 = p0 + 48 * K31_A_R, *f0 = p0 + 64 * K31_A_R;
        BF16 *b0 = p0 + 80 * K31_A_R, *fa = b0 + 16 * 16;
        BF16 *q1 = p1, *k1 = p1 + 16 * K31_A_R, *v1 = p1 + 32 * K31_A_R, *g1 = p1 + 48 * K31_A_R, *f1 = p1 + 64 * K31_A_R;
        BF16 *b1 = p1 + 80 * K31_A_R;
        PM(P_QKV);
        const k31_exl3_mat* w8[8] = {
            &l->nq[NQ_Q], &l->nq[NQ_K], &l->nq[NQ_V], &l->nq[NQ_G],
            &h->nq[NQ_Q], &h->nq[NQ_K], &h->nq[NQ_V], &h->nq[NQ_G]
        };
        BF16* o8[8] = {q0, k0, v0, g0, q1, k1, v1, g1};
        if (w8[0]->K == w8[4]->K) {
            CK(k31_exl3_linear_multi(w8, 8, E->xn, M, o8, K31_A_R, E->s));
        } else {
            CK(k31_exl3_linear_multi(w8,     4, E->xn, M, o8,     K31_A_R, E->s));
            CK(k31_exl3_linear_multi(w8 + 4, 4, E->xn, M, o8 + 4, K31_A_R, E->s));
        }
        const int fa_form = kda_fa_form_tp(E->m, l, M);
        if (l->aux_ok && h->aux_ok) {
            k31_lin3 l3; memset(&l3, 0, sizeof l3);
            l3.x = E->xn; l3.ldx = K31_H; l3.M = M; l3.k = K31_H;
            l3.W0 = l->fa; l3.n0 = K31_HD;      l3.out0 = fa; l3.ld0 = K31_HD;
            l3.W1 = l->b;  l3.n1 = K31_HEADS_R; l3.out1 = b0; l3.ld1 = K31_HEADS_R;
            l3.W2 = h->b;  l3.n2 = K31_HEADS_R; l3.out2 = b1; l3.ld2 = K31_HEADS_R;
            CK(k31_bf16_linear3(&l3, E->s));
            if (!fa_form) {
                CK(gemm(E, fa, M, K31_HD, l->fb, K31_A_R, f0, 0));
                CK(gemm(E, fa, M, K31_HD, h->fb, K31_A_R, f1, 0));
            }
        } else {
            CK(gemm(E, E->xn, M, K31_H, l->fa, K31_HD, fa, 0));
            CK(gemm(E, fa, M, K31_HD, l->fb, K31_A_R, f0, 0));
            CK(gemm(E, fa, M, K31_HD, h->fb, K31_A_R, f1, 0));
            CK(gemm(E, E->xn, M, K31_H, l->b, K31_HEADS_R, b0, 0));
            CK(gemm(E, E->xn, M, K31_H, h->b, K31_HEADS_R, b1, 0));
        }
        PM(P_ATTN);
        if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));
        k31_kda_io io0, io1;
        memset(&io0, 0, sizeof io0);
        memset(&io1, 0, sizeof io1);
        io0.q = q0; io0.k = k0; io0.v = v0; io0.b = b0; io0.g = g0;
        io1.q = q1; io1.k = k1; io1.v = v1; io1.b = b1; io1.g = g1;
        if (fa_form) { io0.fa = fa; io0.fb_w = l->fb; io1.fa = fa; io1.fb_w = h->fb; }
        else         { io0.f  = f0;                   io1.f  = f1; }
        io0.conv_in = io0.conv_out = E->conv_state[L];    io0.S_in = io0.S_out = E->S[L];
        io1.conv_in = io1.conv_out = E->conv_state_h1[L]; io1.S_in = io1.S_out = E->S_h1[L];
        if (E->spec_on && M >= 2) {
            io0.conv_prev = E->conv_prev[L];    io0.S_prev = E->S_prev[L];
            io1.conv_prev = E->conv_prev_h1[L]; io1.S_prev = E->S_prev_h1[L];
        }
        io0.o = E->o;
        io1.o = E->att;
        CK(k31_kda_step_tree_dual(&l->kda, &h->kda, M, &io0, &io1, E->d_tree, E->ws, E->tp4_ws_h1, E->s));
        if (E->zs) CU(cudaEventRecord(E->ev_state, E->s));
        PM(P_OPROJ);
        if (ps16_step(E, M)) {
            CK(lin(E, E->o,   M, K31_A_R, l->o, &l->nq[NQ_O], K31_H, E->part_bf,  0));
            CK(lin(E, E->att, M, K31_A_R, h->o, &h->nq[NQ_O], K31_H, E->part_bf2, 0));
            CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
        } else {
            CK(lin(E, E->o, M, K31_A_R, l->o, &l->nq[NQ_O], K31_H, E->part_h, 1));
            CK(lin_add_f32(E, E->att, M, K31_A_R, h->o, &h->nq[NQ_O], K31_H, E->part_h, E->part_h2));
        }
        return 0;
    }
    // decode / verify (M <= 16): the layer's own input buffers (kept for eng_rollback); prefill: the shared scratch
    BF16 *q = E->q, *k = E->k, *v = E->v, *g = E->g, *f = E->f, *b = E->b, *fa = E->fa;
    if (M <= 16) { BF16* p = E->kin[L]; q = p; k = p + 16 * K31_A_R; v = p + 32 * K31_A_R; g = p + 48 * K31_A_R; f = p + 64 * K31_A_R;
                   b = p + 80 * K31_A_R; fa = b + 16 * 16; }
    PM(P_QKV);
    if (M <= 64 && l->nq[NQ_Q].trellis && l->nq[NQ_K].trellis && l->nq[NQ_V].trellis && l->nq[NQ_G].trellis) {
        // the four EXL3 projections of one input in one launch (bitwise equal to four linears + casts)
        const k31_exl3_mat* w4[4] = {&l->nq[NQ_Q], &l->nq[NQ_K], &l->nq[NQ_V], &l->nq[NQ_G]};
        BF16* o4[4] = {q, k, v, g};
        CK(k31_exl3_linear_multi(w4, 4, E->xn, M, o4, K31_A_R, E->s));
    } else {
        int did_w4 = 0;
        if (tp8_fast_on() && !is_tp4(E) && !E->mb_n && M > 64) {
            const k31_exl3_mat* w4[4] = {&l->nq[NQ_Q], &l->nq[NQ_K], &l->nq[NQ_V], &l->nq[NQ_G]};
            const size_t y4_b = (size_t)M * (4 * K31_A_R) * 2;
            const size_t y4_al = ws_al256(y4_b);
            const int gi = prep_group(E, &l->nq[NQ_Q], 4);
            if (gi >= 0) {
                const k31_engine* P = E->prep;
                const size_t fws = k31_exl3_fold_workspace_bytes(&P->prep_tab[gi].f, M, 1);
                if (y4_al + fws <= E->ws_bytes) {
                    BF16* y_qkvg = (BF16*)E->ws;
                    void* sub_ws = fws ? (char*)E->ws + y4_al : 0;
                    CK(k31_exl3_fold_apply(&P->prep_tab[gi].f, P->prep_tab[gi].what, E->xn, K31_H, M,
                                           y_qkvg, 4 * K31_A_R, 1, sub_ws, (void*)E->cb, E->s));
                    CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, q, k, v, g, E->s));
                    did_w4 = 1;
                }
            } else if (!E->prep && can_fold_ws_extra(E, M, w4, 4, y4_b)) {
                const size_t fold_b = ws_al256(k31_exl3_fold_bytes(w4, 4));
                BF16* y_qkvg = (BF16*)((char*)E->ws + fold_b);
                CK(lin_fold_ws(E, w4, 4, E->xn, K31_H, M, y_qkvg, 4 * K31_A_R, 1));
                CK(tp4_split4_eq_bf16(y_qkvg, M, K31_A_R, q, k, v, g, E->s));
                did_w4 = 1;
            }
        }
        if (!did_w4) {
            CK(lin(E, E->xn, M, K31_H, l->q, &l->nq[NQ_Q], K31_A_R, q, 0));
            CK(lin(E, E->xn, M, K31_H, l->k, &l->nq[NQ_K], K31_A_R, k, 0));
            CK(lin(E, E->xn, M, K31_H, l->v, &l->nq[NQ_V], K31_A_R, v, 0));
            CK(lin(E, E->xn, M, K31_H, l->g, &l->nq[NQ_G], K31_A_R, g, 0));
        }
    }
    int fa_form = kda_fa_form(l, M);
    if (fa_form) {      // f_a and b in one launch; f = bf16(fa . f_b^T) is computed by the KDA kernel
        k31_lin2 la; memset(&la, 0, sizeof la);
        la.x = E->xn; la.ldx = K31_H; la.M = M; la.k = K31_H;
        la.W0 = l->fa; la.n0 = K31_HD; la.out0 = fa; la.ld0 = K31_HD;
        la.W1 = l->b; la.n1 = K31_HEADS_R; la.out1 = b; la.ld1 = K31_HEADS_R;
        CK(k31_bf16_linear2(&la, E->s));
    } else if (tp8_fast_on() && !is_tp4(E) && !E->mb_n && M > 64 && l->fa && l->b) {
        const size_t w_fa_b = (size_t)K31_HD * K31_H * 2, w_b_b = (size_t)K31_HEADS_R * K31_H * 2;
        const size_t w_fab_tot = ws_al256(w_fa_b + w_b_b);
        const size_t y_fab_b = (size_t)M * (size_t)(K31_HD + K31_HEADS_R) * 2;
        if (w_fab_tot + y_fab_b <= E->ws_bytes) {
            BF16* w_fab = (BF16*)E->ws;
            BF16* y_fab = (BF16*)((char*)E->ws + w_fab_tot);
            CU(cudaMemcpyAsync(w_fab, l->fa, w_fa_b, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpyAsync((char*)w_fab + w_fa_b, l->b, w_b_b, cudaMemcpyDeviceToDevice, E->s));
            CK(gemm(E, E->xn, M, K31_H, w_fab, K31_HD + K31_HEADS_R, y_fab, 0));
            CK(tp8_split_fab_bf16(y_fab, M, fa, b, E->s));
            CK(gemm(E, fa, M, K31_HD, l->fb, K31_A_R, f, 0));
        } else {
            CK(gemm(E, E->xn, M, K31_H, l->fa, K31_HD, fa, 0));
            CK(gemm(E, fa, M, K31_HD, l->fb, K31_A_R, f, 0));
            CK(gemm(E, E->xn, M, K31_H, l->b, K31_HEADS_R, b, 0));
        }
    } else {
        CK(gemm(E, E->xn, M, K31_H, l->fa, K31_HD, fa, 0));
        CK(gemm(E, fa, M, K31_HD, l->fb, K31_A_R, f, 0));
        CK(gemm(E, E->xn, M, K31_H, l->b, K31_HEADS_R, b, 0));
    }
    PM(P_ATTN);
    if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));      // the previous chunk's state update of this layer
    if (E->mb_n && E->mb_blk) {      // block descriptors (fwd.h mb_blk): rows {r0, T} from d_mblk, Tmax launched
        for (int bk = 0; bk < E->mb_c; bk++) {
            const int ln = E->mb_lane[bk];
            k31_kda_io io; memset(&io, 0, sizeof io);
            io.q = q; io.k = k; io.v = v; io.b = b; io.g = g;
            if (fa_form) { io.fa = fa; io.fb_w = l->fb; } else io.f = f;
            io.conv_in = io.conv_out = E->mb_conv[ln][L]; io.S_in = io.S_out = E->mb_S[ln][L];
            // a step of more rows than lanes may give any block T >= 2: every block gets its prev buffers (eng_mb_rollback),
            // the kernels write them only for T >= 2
            if (M > E->mb_c) { io.conv_prev = E->mb_cprev[ln][L]; io.S_prev = E->mb_Sprev[ln][L]; }
            io.o = E->o; io.d_blk = E->d_mblk + 2 * bk;
            CK(k31_kda_step(&l->kda, E->mb_tmax, &io, E->ws, E->s));
        }
    } else if (E->mb_n) {      // batched decode: each conversation's block of rows over its state in place
        for (int bk = 0; bk < E->mb_c; bk++) {
            const int ln = E->mb_lane[bk], r = E->mb_r0[bk], T = E->mb_T[bk];
            k31_kda_io io; memset(&io, 0, sizeof io);
            io.q = q + (size_t)r * K31_A_R; io.k = k + (size_t)r * K31_A_R; io.v = v + (size_t)r * K31_A_R;
            io.b = b + (size_t)r * K31_HEADS_R; io.g = g + (size_t)r * K31_A_R;
            if (fa_form) { io.fa = fa + (size_t)r * K31_HD; io.fb_w = l->fb; } else io.f = f + (size_t)r * K31_A_R;
            io.conv_in = io.conv_out = E->mb_conv[ln][L]; io.S_in = io.S_out = E->mb_S[ln][L];
            if (T >= 2) { io.conv_prev = E->mb_cprev[ln][L]; io.S_prev = E->mb_Sprev[ln][L]; }      // for eng_mb_rollback
            io.o = E->o + (size_t)r * K31_A_R;
            CK(k31_kda_step(&l->kda, T, &io, E->ws, E->s));
        }
    } else if (M <= 16) {
        k31_kda_io io; memset(&io, 0, sizeof io);
        io.q = q; io.k = k; io.v = v; io.b = b; io.g = g;
        if (fa_form) { io.fa = fa; io.fb_w = l->fb; } else io.f = f;
        io.conv_in = E->conv_state[L]; io.conv_out = E->conv_state[L]; io.S_in = E->S[L]; io.S_out = E->S[L];
        if (E->spec_on && M >= 2) { io.conv_prev = E->conv_prev[L]; io.S_prev = E->S_prev[L]; }   // for eng_rollback
        io.o = E->o;
        CK(k31_kda_step_tree(&l->kda, M, &io, E->d_tree, E->ws, E->s));
    } else {
        CK(k31_kda_forward(&l->kda, M, q, k, v, f, b, g, E->conv_state[L], E->S[L], E->o, E->ws, E->s));
    }
    if (E->zs) CU(cudaEventRecord(E->ev_state, E->s));
    PM(P_OPROJ);
    if (ps16_step(E, M)) CK(lin(E, E->o, M, K31_A_R, l->o, &l->nq[NQ_O], K31_H, E->part_bf, 0));
    else CK(lin(E, E->o, M, K31_A_R, l->o, &l->nq[NQ_O], K31_H, E->part_h, 1));
    if (is_tp4(E) && l->h1) {
        // TP4 dual-half: run heads 12..23 (r1 = 2*rank + 1), reuse already-computed replicated `fa`, accumulate into part_h/part_bf.
        k31_layer_h1* h = l->h1;
        BF16 *q1 = E->q, *k1 = E->k, *v1 = E->v, *g1 = E->g, *f1 = E->f, *b1 = E->b, *fa1 = fa;
        if (M <= 16) { BF16* p = E->kin_h1[L]; q1 = p; k1 = p + 16 * K31_A_R; v1 = p + 32 * K31_A_R; g1 = p + 48 * K31_A_R;
                       f1 = p + 64 * K31_A_R; b1 = p + 80 * K31_A_R; fa1 = b1 + 16 * 16; }
        PM(P_QKV);
        if (M <= 64 && h->nq[NQ_Q].trellis && h->nq[NQ_K].trellis && h->nq[NQ_V].trellis && h->nq[NQ_G].trellis) {
            const k31_exl3_mat* w4[4] = {&h->nq[NQ_Q], &h->nq[NQ_K], &h->nq[NQ_V], &h->nq[NQ_G]};
            BF16* o4[4] = {q1, k1, v1, g1};
            CK(k31_exl3_linear_multi(w4, 4, E->xn, M, o4, K31_A_R, E->s));
        } else {
            CK(lin(E, E->xn, M, K31_H, h->q, &h->nq[NQ_Q], K31_A_R, q1, 0));
            CK(lin(E, E->xn, M, K31_H, h->k, &h->nq[NQ_K], K31_A_R, k1, 0));
            CK(lin(E, E->xn, M, K31_H, h->v, &h->nq[NQ_V], K31_A_R, v1, 0));
            CK(lin(E, E->xn, M, K31_H, h->g, &h->nq[NQ_G], K31_A_R, g1, 0));
        }
        const int fa_form1 = (M <= 4 && h->aux_ok);
        if (fa_form1) {
            k31_lin2 la; memset(&la, 0, sizeof la);
            la.x = E->xn; la.ldx = K31_H; la.M = M; la.k = K31_H;
            la.W0 = l->fa; la.n0 = K31_HD; la.out0 = fa1; la.ld0 = K31_HD;
            la.W1 = h->b; la.n1 = K31_HEADS_R; la.out1 = b1; la.ld1 = K31_HEADS_R;
            CK(k31_bf16_linear2(&la, E->s));
        } else {
            // Replicated fa already computed in `fa`; copy into fa1 only if needed for rollback, else use `fa` directly
            CK(gemm(E, fa, M, K31_HD, h->fb, K31_A_R, f1, 0));
            CK(gemm(E, E->xn, M, K31_H, h->b, K31_HEADS_R, b1, 0));
        }
        PM(P_ATTN);
        if (E->mb_n && E->mb_blk) {
            for (int bk = 0; bk < E->mb_c; bk++) {
                const int ln = E->mb_lane[bk];
                k31_kda_io io; memset(&io, 0, sizeof io);
                io.q = q1; io.k = k1; io.v = v1; io.b = b1; io.g = g1;
                if (fa_form1) { io.fa = fa1; io.fb_w = h->fb; } else io.f = f1;
                io.conv_in = io.conv_out = E->mb_conv_h1[ln][L]; io.S_in = io.S_out = E->mb_S_h1[ln][L];
                if (M > E->mb_c) { io.conv_prev = E->mb_cprev_h1[ln][L]; io.S_prev = E->mb_Sprev_h1[ln][L]; }
                io.o = E->o; io.d_blk = E->d_mblk + 2 * bk;
                CK(k31_kda_step(&h->kda, E->mb_tmax, &io, E->ws, E->s));
            }
        } else if (E->mb_n) {
            for (int bk = 0; bk < E->mb_c; bk++) {
                const int ln = E->mb_lane[bk], r = E->mb_r0[bk], T = E->mb_T[bk];
                k31_kda_io io; memset(&io, 0, sizeof io);
                io.q = q1 + (size_t)r * K31_A_R; io.k = k1 + (size_t)r * K31_A_R; io.v = v1 + (size_t)r * K31_A_R;
                io.b = b1 + (size_t)r * K31_HEADS_R; io.g = g1 + (size_t)r * K31_A_R;
                if (fa_form1) { io.fa = fa1 + (size_t)r * K31_HD; io.fb_w = h->fb; } else io.f = f1 + (size_t)r * K31_A_R;
                io.conv_in = io.conv_out = E->mb_conv_h1[ln][L]; io.S_in = io.S_out = E->mb_S_h1[ln][L];
                if (T >= 2) { io.conv_prev = E->mb_cprev_h1[ln][L]; io.S_prev = E->mb_Sprev_h1[ln][L]; }
                io.o = E->o + (size_t)r * K31_A_R;
                CK(k31_kda_step(&h->kda, T, &io, E->ws, E->s));
            }
        } else if (M <= 16) {
            k31_kda_io io; memset(&io, 0, sizeof io);
            io.q = q1; io.k = k1; io.v = v1; io.b = b1; io.g = g1;
            if (fa_form1) { io.fa = fa1; io.fb_w = h->fb; } else io.f = f1;
            io.conv_in = E->conv_state_h1[L]; io.conv_out = E->conv_state_h1[L]; io.S_in = E->S_h1[L]; io.S_out = E->S_h1[L];
            if (E->spec_on && M >= 2) { io.conv_prev = E->conv_prev_h1[L]; io.S_prev = E->S_prev_h1[L]; }
            io.o = E->o;
            CK(k31_kda_step_tree(&h->kda, M, &io, E->d_tree, E->ws, E->s));
        } else {
            CK(k31_kda_forward(&h->kda, M, q1, k1, v1, f1, b1, g1, E->conv_state_h1[L], E->S_h1[L], E->o, E->ws, E->s));
        }
        PM(P_OPROJ);
        if (ps16_step(E, M)) {
            CK(lin(E, E->o, M, K31_A_R, h->o, &h->nq[NQ_O], K31_H, E->part_bf2, 0));
            CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
        } else {
            CK(lin_add_f32(E, E->o, M, K31_A_R, h->o, &h->nq[NQ_O], K31_H, E->part_h, E->part_h2));
        }
    }
    return 0;                                  // result: part_h (fp32 partial sums of this rank); the caller reduces
}

// shared indexer selection for this prefill chunk? (see attention_mla; not in the debug mode that syncs per call)
static int ix_shared(const k31_engine* E, int M) {
    if (!E->long_ctx || M <= 16 || E->c->world < 2 || getenv("K31_IX_DEBUG")) return 0;
    return E->ix_share < 0 ? E->pos >= 16384 : E->ix_share;
}

// K31_DCP_DUMP=L[,L...]:POS[,POS...] (debug, 1M diagnosis): at those MLA layers each DCP call whose rows
// contain one of the positions writes, on every rank, DIR/r<rank>_L<L>_p<POS>.bin (DIR = K31_DCP_DUMP_DIR, default /w/dcpdump):
// int32 header[16] = {0x4b333144, rank, D, j, L, pos0, M, Cmax, cap_local, world, 0 ...}, then the index queries
// [M][K31_DSA_Q_BYTES], the global selections [M][2048] int32, their counts [M] int32, the own q_b rows [M][2304] bf16,
// att [M][1536] bf16 (merged, before the gate), the own kv_b slice [3072][512] bf16, the local latent cache
// [cap_local][576] bf16 and the local key cache (k31_dsa_cache_bytes_dcp). Synchronizes the stream (timing of such a
// run is not representative); never inside a graph capture. tests/host/dcp_check.cu recomputes the selections and the
// attention with the D = 1 kernels on the caches gathered from all ranks.
static void dcp_dump(k31_engine* E, int L, int M, const int32_t* cnt) {
    static int init = 0, want[K31_LAYERS], done[K31_LAYERS][4], pos[4], npos = 0; static const char* dir = 0;
    if (!init) {
        init = 1; memset(want, 0, sizeof want); memset(done, 0, sizeof done);
        const char* e = getenv("K31_DCP_DUMP"); dir = getenv("K31_DCP_DUMP_DIR") ? getenv("K31_DCP_DUMP_DIR") : "/w/dcpdump";
        if (e && strchr(e, ':')) {
            for (const char* q = e; *q && *q != ':'; ) { int v = atoi(q); if (v >= 0 && v < K31_LAYERS) want[v] = 1; while (*q && *q != ',' && *q != ':') q++; if (*q == ',') q++; }
            for (const char* q = strchr(e, ':') + 1; *q && npos < 4; ) { pos[npos++] = atoi(q); while (*q && *q != ',') q++; if (*q == ',') q++; }
        }
    }
    if (L < 0 || L >= K31_LAYERS || !want[L]) return;
    int pi = -1;
    for (int i = 0; i < npos; i++) if (!done[L][i] && pos[i] >= E->pos && pos[i] < E->pos + M) pi = i;
    if (pi < 0) return;
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(E->s, &cst) != cudaSuccess || cst != cudaStreamCaptureStatusNone) return;
    done[L][pi] = 1;
    const k31_layer* l = &E->m->L[L];
    const size_t QB = (size_t)M * K31_DSA_Q_BYTES, SB = (size_t)M * K31_DSA_TOPK * 4, CB = (size_t)M * 4, QM = (size_t)M * K31_HEADS_R * K31_QHD * 2;
    const size_t AB = (size_t)M * K31_A_R * 2, KB = (size_t)K31_HEADS_R * 256 * K31_KVLORA * 2, LB = (size_t)E->cap_local * (g_mlat12.on ? MLAT12_ROW_BYTES : (576 * 2));
    const size_t XB = k31_dsa_cache_bytes_dcp(E->Cmax, E->dcp), tot = QB + SB + CB + QM + AB + KB + LB + XB;
    std::vector<uint8_t> h(tot);
    if (cudaStreamSynchronize(E->s) != cudaSuccess) { fprintf(stderr, "[rank %d] DCP dump: sync failed\n", E->m->rank); return; }
    size_t o = 0;
    const void* src[8] = {E->ix_qbuf, E->ix_sel, cnt, E->qm, E->att, l->kvb, E->mlat[L], E->ixk[L]};
    const size_t nb[8] = {QB, SB, CB, QM, AB, KB, LB, XB};
    for (int i = 0; i < 8; i++) { if (cudaMemcpy(h.data() + o, src[i], nb[i], cudaMemcpyDeviceToHost) != cudaSuccess) { fprintf(stderr, "[rank %d] DCP dump: copy %d failed\n", E->m->rank, i); return; } o += nb[i]; }
    char fn[512]; snprintf(fn, sizeof fn, "%s/r%d_L%d_p%d.bin", dir, E->m->rank, L, pos[pi]);
    FILE* f = fopen(fn, "wb");
    if (!f) { fprintf(stderr, "[rank %d] DCP dump: cannot write %s\n", E->m->rank, fn); return; }
    int hdr[16] = {0x4b333144, E->m->rank, E->dcp, E->dcp_j, L, E->pos, M, E->Cmax, E->cap_local, E->c->world, 0, 0, 0, 0, 0, 0};
    fwrite(hdr, 4, 16, f); fwrite(h.data(), 1, tot, f); fclose(f);
    fprintf(stderr, "[rank %d] DCP dump: layer %d rows %d at positions %d .. %d -> %s (%.0f MB)\n", E->m->rank, L, M, E->pos, E->pos + M - 1, fn, (tot + 64) / 1e6);
}

// DCP (fwd.h): the sparse MLA attention of M rows over the group's split caches. Every member: the group's q_b outputs
// (all-gather), its local top-2048 candidates of every row (16-row selects), the candidates of the group (all-gather in
// blocks of DCP_RB rows) merged into the rows' global selections (the same bits as one rank selecting over the whole
// cache), the own part of each selection, the attention of every member's 12 heads over the own part (normalized +
// lse), the partials to their heads' owners (all-to-all) and their merge in member order -> att.
// the 16-row groups [g, g + n) of a DCP prefill chunk one k31_dsa_select_local_batch takes: as many as
// E->ws holds for the chunk's last row (K31_DSA_SEL_BATCH=0: 1 = a call per group, as before; >1: at most that many)
static int dcp_sel_batch(k31_engine* E, int g, int gend, int M, int D, int j) {
    static int sb = -1; if (sb < 0) sb = getenv("K31_DSA_SEL_BATCH") ? atoi(getenv("K31_DSA_SEL_BATCH")) : 1;
    if (sb == 0) return 1;
    const int last = E->pos + (gend * 16 < M ? gend * 16 : M) - 1;
    int n = k31_dsa_select_local_rows(last, E->Cmax, D, j, E->ws_bytes) / 16;
    if (sb > 1 && n > sb) n = sb;
    // a batch's scores and candidates (12 B a local
    // key a row) within K31_DSA_SEL_L2 bytes (default half the L2; 0 = no cap). Uncapped, a long context's batch left the
    // L2 between the four kernels (512K DCP4: ~1.5 MB a row, 31 groups): 512K prefill 524.6 -> 543.3 s with batching.
    static long long l2b = -2;
    if (l2b == -2) {
        const char* e = getenv("K31_DSA_SEL_L2");
        if (e) l2b = atoll(e);
        else { int dev = 0, l2 = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev); l2b = l2 / 2; }
        if (E->m->rank == 0) fprintf(stderr, "[rank 0] DCP select batches: scores and candidates within %.1f MB (K31_DSA_SEL_L2)\n", l2b / 1e6);
    }
    if (l2b > 0) {
        const long long rb = k31_dsa_select_local_row_bytes(last, E->Cmax, D, j);
        long long nl = rb > 0 ? l2b / (16 * rb) : n;
        if (nl < 1) nl = 1;
        if (n > nl) n = (int)nl;
    }
    if (n > gend - g) n = gend - g;
    return n < 1 ? 1 : n;
}

// batched decode (fwd.h mb_*): block bk is one conversation (lane mb_lane[bk], rows mb_r0[bk] ..
// + mb_T[bk], first position d_mpos[bk]). Its table into the kernels' table (the index-key and latent kernels read
// E->pmap), its latent rows into the local cache (the dense region only for the lane it is of, mb_dense), its index
// keys from the batched projection (ix_a).
static int mb_table(k31_engine* E, int bk) {
    CU(cudaMemcpyAsync(E->pmap, E->d_mtbl[E->mb_lane[bk]], (size_t)E->pool_np * 4, cudaMemcpyDeviceToDevice, E->s));
    return 0;
}
static int mb_block_prep(k31_engine* E, int L, int bk) {
    k31_layer* l = &E->m->L[L];
    const int* dp = E->d_mpos + bk;
    const int ln = E->mb_lane[bk], r = E->mb_r0[bk], T = E->mb_T[bk];
    CK(mb_table(E, bk));
    if (E->mb_blk) {      // block descriptors (fwd.h mb_blk, DCP only): the rows from d_mblk, Tmax launched
        const int* db = E->d_mblk + 2 * bk;
        CK(hk_dcp_scatter_rows_pm(E->dlat_tmp, E->mb_tmax, dp, E->dcp, E->dcp_j, E->mlat[L], E->cap_local,
                                  ln == E->mb_dense ? E->mden[L] : (BF16*)0, E->d_mtbl[ln], E->perr, E->pool_np, db, E->s));
        CK(k31_dsa_key_store_dcp_blk(&l->dsa, E->ix_a, K31_DSA_HD, E->mb_tmax, E->ixk[L], dp, E->Cmax, E->dcp, E->dcp_j, db, E->s));
        return 0;
    }
    CK(hk_dcp_scatter_rows_pm(E->dlat_tmp + (size_t)r * 576, T, dp, E->dcp, E->dcp_j, E->mlat[L], E->cap_local,
                              ln == E->mb_dense ? E->mden[L] : (BF16*)0, E->d_mtbl[ln], E->perr, E->pool_np, (const int*)0, E->s));
    if (E->dcp > 1) CK(k31_dsa_key_store_dcp(&l->dsa, E->ix_a + (size_t)r * K31_DSA_HD, K31_DSA_HD, T, E->ixk[L], dp, E->Cmax, E->dcp, E->dcp_j, E->s));
    else CK(k31_dsa_key_store(&l->dsa, E->ix_a + (size_t)r * K31_DSA_HD, K31_DSA_HD, T, E->ixk[L], dp, E->Cmax, E->s));
    return 0;
}
// D = 1: the queries of all rows, then per block its selections and attention over its own cache
static int mb_attn_d1(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    if (E->mb_blk) { fprintf(stderr, "[rank %d] batched decode: no block descriptors for D = 1\n", E->m->rank); return -1; }
    CK(fwd_dsa_query(E, l, L, M));
    for (int bk = 0; bk < E->mb_c; bk++) {
        const int r = E->mb_r0[bk], T = E->mb_T[bk];
        CK(mb_block_prep(E, L, bk));
        CK(k31_dsa_select((const char*)E->ix_qbuf + (size_t)r * K31_DSA_Q_BYTES, T, E->ixk[L], E->d_mpos + bk, E->Cmax,
                          E->ix_sel + (size_t)r * K31_DSA_TOPK, E->ix_count + r, E->ws, E->s));
        k31_mla_idx_args a; memset(&a, 0, sizeof a);
        a.q = E->qm + (size_t)r * K31_HEADS_R * K31_QHD; a.q_ld = K31_HEADS_R * K31_QHD; a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = l->kvb;
        a.out = E->att + (size_t)r * K31_A_R; a.out_ld = K31_A_R; a.sel = E->ix_sel + (size_t)r * K31_DSA_TOPK; a.sel_ld = K31_DSA_TOPK;
        a.count = E->ix_count + r;
        CK(k31_mla_decode_absorbed_idx(&a, T, E->ws, E->s));
    }
    return 0;
}
// DCP decode: the local candidates of block bk (after its prep) at its rows' slots of [pos M x 2048 | key M x 2048 | count M]
static int mb_select_local(k31_engine* E, int L, int bk, int32_t* cpos, uint32_t* ckey, int32_t* ccnt) {
    const int r = E->mb_r0[bk];
    CK(mb_block_prep(E, L, bk));
    if (E->mb_blk) {      // block descriptors: outputs at the rows' slots from d_mblk
        CK(k31_dsa_select_local_blk(E->ix_qbuf, E->mb_tmax, E->ixk[L], E->d_mpos + bk, E->Cmax, E->dcp, E->dcp_j, cpos, ckey, ccnt,
                                    E->d_mblk + 2 * bk, E->ws, E->s));
        return 0;
    }
    CK(k31_dsa_select_local((const char*)E->ix_qbuf + (size_t)r * K31_DSA_Q_BYTES, E->mb_T[bk], E->ixk[L], E->d_mpos + bk, E->Cmax, E->dcp, E->dcp_j,
                            cpos + (size_t)r * K31_DSA_TOPK, ckey + (size_t)r * K31_DSA_TOPK, ccnt + r, E->ws, E->s));
    return 0;
}
// the merge of the members' lists (member-major [D][M][2048]) per block, with the block's own position
static int mb_merge(k31_engine* E, int M) {
    for (int bk = 0; bk < E->mb_c; bk++) {
        if (E->mb_blk) {      // block descriptors
            CK(k31_dsa_select_merge_blk(E->dc_pos, E->dc_key, E->dc_cnt, E->dcp, E->mb_tmax, M, E->ix_sel, E->ix_count, E->d_mpos + bk,
                                        E->d_mblk + 2 * bk, E->s));
            continue;
        }
        const int r = E->mb_r0[bk];
        CK(k31_dsa_select_merge_ld(E->dc_pos + (size_t)r * K31_DSA_TOPK, E->dc_key + (size_t)r * K31_DSA_TOPK, E->dc_cnt + r, E->dcp, E->mb_T[bk], M,
                                   E->ix_sel + (size_t)r * K31_DSA_TOPK, E->ix_count + r, E->d_mpos + bk, E->ws, E->s));
    }
    return 0;
}

// measure 2: absorbed exchange (fwd.h dqa_s / dpl_s) for decode / verify steps of a DCP group of D. K31_DCP_ABS=1 on,
// 0 off (post-v partials); unset: on for D >= 4 (chain 44 / 46, decode: D = 8 60.5 -> 57.2 ms, D = 4 61.3 -> 59.9 ms,
// D = 2 58.6 -> 59.6 ms over NCCL: larger blocks)
static int dcp_abs_on(int D) {
    static int dcp_abs = -2; if (dcp_abs == -2) dcp_abs = getenv("K31_DCP_ABS") ? (atoi(getenv("K31_DCP_ABS")) > 0) : -1;
    return dcp_abs >= 0 ? dcp_abs : D >= 4;
}
static int dcp_nccl_on() {
    static int dcp_nccl = -1;
    if (dcp_nccl < 0) dcp_nccl = getenv("K31_DCP_NCCL") ? atoi(getenv("K31_DCP_NCCL")) > 0 : 0;
    return dcp_nccl;
}
static int mla_sparse_dcp_attn_half(k31_engine* E, int L, int M, const BF16* q_in, const BF16* kvb_local, const BF16* kvb_group,
                                    int dro, int drg, int ab, int is_h0, size_t CB, size_t CBQ) {
    const int D = E->dcp, j = E->dcp_j, QW = K31_HEADS_R * K31_QHD;
    if (ab) {      // measure 2: absorbed queries (Half-0 over RoCE: gathered with the candidates), latent partials to their owners
        const int piggy_qabs = is_h0 && (dro || drg);
        if (!piggy_qabs) {
            const size_t qab_b = (size_t)M * K31_HEADS_R * 576 * 2;
            if (drg) {
                BF16* qpk = (BF16*)k31_roce_async_send_ptr(E->c->roce, E->as_dcand);
                CK(k31_mla_dcp_qabs(q_in, QW, M, kvb_local, qpk, E->s));
                if (k31_roce_post_bcast(E->c->roce, E->as_dcand, 0, qab_b, E->s)) return -1;
                if (k31_roce_take_gather(E->c->roce, E->as_dcand, 0, qpk, E->dqa_all, qab_b, E->s)) return -1;
            } else {
                CK(k31_mla_dcp_qabs(q_in, QW, M, kvb_local, E->dqa_s, E->s));
                cudaStream_t cs = cbeg(E);
                const int bad = dro ? comm_allgather(E->c, E->dqa_s, E->dqa_all, qab_b, cs) != 0
                                    : ncclAllGather(E->dqa_s, E->dqa_all, (size_t)M * K31_HEADS_R * 576, ncclBfloat16, E->dc->nccl, cs) != ncclSuccess;
                cend(E);
                if (bad) { fprintf(stderr, "[rank %d] DCP qabs gather failed\n", E->m->rank); return -1; }
            }
        }
        PM(P_MATT);
        const size_t OL = (size_t)M * K31_HEADS_R * K31_KVLORA * 2, PBL = OL + (size_t)M * K31_HEADS_R * 4;      // bytes of a block
        const int dsc = (dro || drg) && E->as_ddec >= 0;      // scatter on the decode slot: the core writes its send area
        uint8_t* ps = dsc ? (uint8_t*)k31_roce_async_send_ptr(E->c->roce, E->as_ddec) : E->dpl_s;
        k31_mla_dcp_core_args a; memset(&a, 0, sizeof a);
        a.qabs = piggy_qabs ? (const BF16*)((const uint8_t*)E->dc_pack_r + CB * 4) : E->dqa_all;
        a.qabs_bs = piggy_qabs ? (long long)(CBQ / 2) : (long long)M * K31_HEADS_R * 576;
        a.lat = E->mlat[L]; a.Ccap = E->cap_local; a.sel = E->dsel_l; a.sel_ld = K31_DSA_TOPK; a.count = E->dcnt_l; a.nb = D;
        a.part = ps; a.part_f32 = 0; a.part_bs = (long long)(PBL / 2); a.lse = (float*)(ps + OL); a.lse_bs = (long long)(PBL / 4);
        if (E->mb_n && E->mb_blk) {      // block descriptors: the rows from d_mblk, Tmax launched
            for (int bk = 0; bk < E->mb_c; bk++) {
                k31_mla_dcp_core_args b = a;
                b.blk = E->d_mblk + 2 * bk;
                CK(mb_table(E, bk));
                CK(k31_mla_dcp_attn_core(&b, E->mb_tmax, E->ws, E->s));
            }
        } else if (E->mb_n) {      // batched decode: each block over its own cache (its table)
            for (int bk = 0; bk < E->mb_c; bk++) {
                const int r = E->mb_r0[bk];
                k31_mla_dcp_core_args b = a;
                b.qabs = a.qabs + (size_t)r * K31_HEADS_R * 576; b.sel = E->dsel_l + (size_t)r * K31_DSA_TOPK; b.count = E->dcnt_l + r;
                b.part = ps + (size_t)r * K31_HEADS_R * K31_KVLORA * 2; b.lse = (float*)(ps + OL) + (size_t)r * K31_HEADS_R;
                CK(mb_table(E, bk));
                CK(k31_mla_dcp_attn_core(&b, E->mb_T[bk], E->ws, E->s));
            }
        } else CK(k31_mla_dcp_attn_core(&a, M, E->ws, E->s));
        const uint8_t* base = E->dpl_r; size_t st = PBL;      // the own heads' blocks of the members: base + m st
        if (dsc) {      // scatter on the decode slot of our RoCE (each owner gets only its blocks)
            k31_roce* r = E->c->roce;
            if (k31_roce_post_scatter(r, E->as_ddec, 0, (size_t)D * PBL, PBL, E->s)) return -1;
            if (k31_roce_take_gather(r, E->as_ddec, 0, ps + (size_t)j * PBL, E->dpl_r, PBL, E->s)) return -1;
        } else if (dro) {      // one-shot RoCE all-to-all scatter when D*PBL fits (1/4 wire traffic on ring4!), else 2-half all-gather
            cudaStream_t cs = cbeg(E);
            int bad = 0;
            if (comm_roce_fits(E->c, (size_t)D * PBL) && (PBL & 15) == 0 && (((uintptr_t)E->dpl_s | (uintptr_t)E->dpl_r) & 15) == 0) {
                bad = k31_roce_alltoall(E->c->roce, E->dpl_s, E->dpl_r, PBL, cs) != 0;
                base = E->dpl_r; st = PBL;
            } else if (!comm_roce_fits(E->c, (size_t)D * PBL) && (D % 2) == 0 && comm_roce_fits(E->c, (size_t)(D / 2) * PBL)) {
                const size_t H = (size_t)(D / 2) * PBL;
                bad |= comm_allgather(E->c, E->dpl_s, E->dpl_r, H, cs) != 0;
                bad |= comm_allgather(E->c, E->dpl_s + H, E->dpl_r + (size_t)D * H, H, cs) != 0;
                base = (j < D / 2) ? (E->dpl_r + (size_t)j * PBL)
                                   : (E->dpl_r + (size_t)D * H + (size_t)(j - D / 2) * PBL);
                st = H;
            } else {
                bad = comm_allgather(E->c, E->dpl_s, E->dpl_r, (size_t)D * PBL, cs) != 0;
                base = E->dpl_r + (size_t)j * PBL; st = (size_t)D * PBL;
            }
            cend(E);
            if (bad) { fprintf(stderr, "[rank %d] DCP latent partial gather (RoCE) failed\n", E->m->rank); return -1; }
        } else {
            cudaStream_t cs = cbeg(E);
            const int bad = comm_alltoall(E->dc, E->dpl_s, E->dpl_r, PBL, cs) != 0;
            cend(E);
            if (bad) { fprintf(stderr, "[rank %d] DCP latent partial exchange failed\n", E->m->rank); return -1; }
        }
        k31_mla_dcp_vmerge_args v; memset(&v, 0, sizeof v);
        v.part = base; v.part_f32 = 0; v.part_bs = (long long)(st / 2); v.lse = (const float*)(base + OL); v.lse_bs = (long long)(st / 4);
        v.D = D; v.kvb_w = kvb_local; v.out = E->att; v.out_ld = K31_A_R;
        CK(k31_mla_dcp_merge_vproj(&v, M, E->ws, E->s));
        if (is_h0) dcp_dump(E, L, M, E->ix_count);
        return 0;
    }
    // the group's queries (q_b outputs of their 12 heads each; Half-0 with drg: gathered with the candidates)
    const int piggy_qraw = is_h0 && drg;
    if (!piggy_qraw) {
        if (drg) {
            const size_t qb_b = (size_t)M * QW * 2;
            if (k31_roce_post_bcast(E->c->roce, E->as_dcand, q_in, qb_b, E->s)) return -1;
            if (k31_roce_take_gather(E->c->roce, E->as_dcand, 0, k31_roce_async_send_ptr(E->c->roce, E->as_dcand), E->dq_all, qb_b, E->s)) return -1;
        } else {
            cudaStream_t cs = cbeg(E);
            const int bad = dro ? comm_allgather(E->c, q_in, E->dq_all, (size_t)M * QW * 2, cs) != 0
                                : ncclAllGather(q_in, E->dq_all, (size_t)M * QW, ncclBfloat16, E->dc->nccl, cs) != ncclSuccess;
            cend(E);
            if (bad) { fprintf(stderr, "[rank %d] DCP q gather failed\n", E->m->rank); return -1; }
        }
    }
    // every member's heads over the own part of the selections
    PM(P_MATT);
    {   // one call for the D head blocks (kernels/mla/mla_dcp.h): block mm = member mm's heads
        k31_mla_dcp_args d; memset(&d, 0, sizeof d);
        d.a.q = E->dq_all; d.a.q_ld = QW; d.a.lat = E->mlat[L]; d.a.Ccap = E->cap_local; d.a.kvb_w = kvb_group;
        d.a.out = E->dpart; d.a.out_ld = K31_A_R; d.a.sel = E->dsel_l; d.a.sel_ld = K31_DSA_TOPK; d.a.count = E->dcnt_l;
        d.nb = D; d.q_bs = (long long)M * QW; d.kvb_bs = (long long)K31_HEADS_R * 256 * K31_KVLORA; d.out_bs = (long long)M * K31_A_R;
        d.lse = E->dlse; d.lse_bs = (long long)M * K31_HEADS_R; d.out32 = 0;
        if (dro || drg) {      // packed member blocks [M x 1536 bf16 | M x 12 fp32]: one all-gather (dro) / scatter (drg)
            const long long PB = (long long)M * (K31_A_R + 2 * K31_HEADS_R);
            BF16* pb = drg ? (BF16*)k31_roce_async_send_ptr(E->c->roce, E->as_ddec) : E->dpp_s;
            d.a.out = pb; d.out_bs = PB; d.lse = (float*)(pb + (size_t)M * K31_A_R); d.lse_bs = PB / 2;
        }
        if (piggy_qraw) { d.a.q = (const BF16*)((const uint8_t*)E->dc_pack_r + CB * 4); d.q_bs = (long long)(CBQ / 2); }
        if (E->mb_n && E->mb_blk) { fprintf(stderr, "[rank %d] batched decode: no block descriptors without the absorbed exchange\n", E->m->rank); return -1; }
        if (E->mb_n) {      // batched decode: each block over its own cache (its table)
            for (int bk = 0; bk < E->mb_c; bk++) {
                const int r = E->mb_r0[bk];
                k31_mla_dcp_args e = d;
                e.a.q = d.a.q + (size_t)r * QW; e.a.out = d.a.out + (size_t)r * K31_A_R; e.lse = d.lse + (size_t)r * K31_HEADS_R;
                e.a.sel = E->dsel_l + (size_t)r * K31_DSA_TOPK; e.a.count = E->dcnt_l + r;
                CK(mb_table(E, bk));
                CK(k31_mla_decode_absorbed_idx_dcp(&e, E->mb_T[bk], E->ws, E->s));
            }
        } else if (M <= 16) CK(k31_mla_decode_absorbed_idx_dcp(&d, M, E->ws, E->s));
        else CK(k31_mla_prefill_absorbed_idx_dcp(&d, M, E->ws, E->s));
    }
    // partials to their heads' owners, merge
    if (drg) {      // scatter in the group on the decode slot: block m to member m; the own heads' blocks of every member
        const size_t PB2 = (size_t)M * (K31_A_R + 2 * K31_HEADS_R) * 2, OB = (size_t)M * K31_A_R * 2;
        k31_roce* r = E->c->roce;
        const uint8_t* mine = (const uint8_t*)k31_roce_async_send_ptr(r, E->as_ddec) + (size_t)j * PB2;
        if (k31_roce_post_scatter(r, E->as_ddec, 0, (size_t)D * PB2, PB2, E->s)) return -1;
        if (k31_roce_take_gather(r, E->as_ddec, 0, mine, E->dpart_r, OB, E->s)) return -1;
        if (k31_roce_take_gather(r, E->as_ddec, OB, mine + OB, E->dlse_r, (size_t)M * K31_HEADS_R * 4, E->s)) return -1;
    } else if (dro) {      // one-shot RoCE all-to-all scatter when D*PB2 fits, else all-gather
        const size_t PB = (size_t)M * (K31_A_R + 2 * K31_HEADS_R), PB2 = PB * 2, OB = (size_t)M * K31_A_R * 2;
        cudaStream_t cs = cbeg(E);
        const int use_a2a = comm_roce_fits(E->c, (size_t)D * PB2) && (PB2 & 15) == 0 && (((uintptr_t)E->dpp_s | (uintptr_t)E->dpp_r) & 15) == 0;
        const int bad = use_a2a ? (k31_roce_alltoall(E->c->roce, E->dpp_s, E->dpp_r, PB2, cs) != 0)
                                : (comm_allgather(E->c, E->dpp_s, E->dpp_r, (size_t)D * PB2, cs) != 0);
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP partial gather (RoCE) failed\n", E->m->rank); return -1; }
        const BF16* rbase = use_a2a ? E->dpp_r : (E->dpp_r + (size_t)j * PB);
        const size_t rpitch = use_a2a ? PB2 : (size_t)D * PB2;
        CU(cudaMemcpy2DAsync(E->dpart_r, OB, rbase, rpitch, OB, D, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaMemcpy2DAsync(E->dlse_r, (size_t)M * K31_HEADS_R * 4, rbase + (size_t)M * K31_A_R, rpitch,
                             (size_t)M * K31_HEADS_R * 4, D, cudaMemcpyDeviceToDevice, E->s));
    } else {
        cudaStream_t cs = cbeg(E);
        const void* sends[2] = {E->dpart, E->dlse};
        void* recvs[2] = {E->dpart_r, E->dlse_r};
        const size_t bpps[2] = {(size_t)M * K31_A_R * 2, (size_t)M * K31_HEADS_R * 4};
        const int bad = comm_alltoall_v(E->dc, 2, sends, recvs, bpps, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP partial exchange failed\n", E->m->rank); return -1; }
    }
    CK(k31_mla_dcp_merge(E->dpart_r, E->dlse_r, D, M, E->att, K31_A_R, E->s));
    if (is_h0) dcp_dump(E, L, M, M <= 16 ? E->ix_count : E->dc_allcnt);
    return 0;
}
static int mla_out(k31_engine* E, int L, int M, int have_gproj);
static int mla_sparse_dcp_decode_dual_tp4(k31_engine* E, int L, int M, int* did_out) {
    *did_out = 0;
    static int fuse_dec = -1, fuse_mmax = 16;
    if (fuse_dec < 0) {
        const char* e = getenv("K31_TP4_MLA_DEC_FUSE");
        fuse_dec = (!e || atoi(e) != 0) ? 1 : 0;
        const char* em = getenv("K31_TP4_MLA_DEC_FUSE_MMAX");
        if (em && atoi(em) >= 1) fuse_mmax = atoi(em) <= 16 ? atoi(em) : 16;
    }
    if (!fuse_dec || M > fuse_mmax) return 0;
    k31_layer* l = &E->m->L[L];
    k31_layer_h1* h = l->h1;
    if (!h || E->mb_n || E->mla_expanded || M < 1 || M > 16) return 0;
    const int D = E->dcp, j = E->dcp_j, QW = K31_HEADS_R * K31_QHD;
    const int dro = M <= 16 && D == E->c->world && E->c->roce && !dcp_nccl_on();
    const int ab  = M <= 16 && dcp_abs_on(D);
    if (!dro || !ab || 2 * D > K31_MLA_DCP_MAXB) return 0;
    const size_t CB = (size_t)2 * M * K31_DSA_TOPK + 16;
    const size_t QA = (size_t)M * K31_HEADS_R * 576 * 2;
    const size_t CBQ2 = CB * 4 + 2 * QA;
    const size_t OL = (size_t)M * K31_HEADS_R * K31_KVLORA * 2, PBL = OL + (size_t)M * K31_HEADS_R * 4;
    if (!comm_roce_fits(E->c, CBQ2) || !comm_roce_fits(E->c, (size_t)D * PBL)) return 0;
    if ((CBQ2 & 15) != 0 || (PBL & 15) != 0 || (((uintptr_t)E->dpl_s | (uintptr_t)E->dpl_r) & 15) != 0) return 0;
    if (k31_mla_dcp_workspace_bytes(16, 2 * D) > E->ws_bytes) return 0;

    // 1. Project Half-1 qb into E->sa [M, 2304] (Half-0 qb is already in E->qm)
    PM(P_QKV);
    CK(lin(E, E->qa_n, M, K31_QLORA, h->qb, &h->nq[NQ_QB], QW, E->sa, 0));

    // 2. Local DSA selection + piggyback BOTH Half-0 and Half-1 qabs into ONE RoCE AllGather (-24 collectives/step, 0 D2D copies)
    PM(P_IXSEL);
    CK(fwd_dsa_query(E, l, L, M));
    CK(k31_dsa_select_local_tree(E->ix_qbuf, M, E->ixk[L], E->d_pos, E->Cmax, D, j, E->d_tree,
                                 E->dc_pack_s, (uint32_t*)(E->dc_pack_s + (size_t)M * K31_DSA_TOPK),
                                 E->dc_pack_s + (size_t)2 * M * K31_DSA_TOPK, E->ws, E->s));
    BF16* qa0 = (BF16*)(E->dc_pack_s + CB);
    BF16* qa1 = (BF16*)((uint8_t*)qa0 + QA);
    CK(k31_mla_dcp_qabs(E->qm, QW, M, l->kvb, qa0, E->s));
    CK(k31_mla_dcp_qabs(E->sa, QW, M, h->kvb, qa1, E->s));
    {
        cudaStream_t cs = cbeg(E);
        const int bad = comm_allgather(E->c, E->dc_pack_s, E->dc_pack_r, CBQ2, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] TP4 dual DCP candidate+qabs gather failed\n", E->m->rank); return -1; }
    }
    CK(k31_dsa_select_merge_packed_tree(E->dc_pack_r, CBQ2, D, M, E->d_tree, E->ix_sel, E->ix_count, E->d_pos, E->ws, E->s));
    CK(k31_dsa_sel_local(E->ix_sel, E->ix_count, M, K31_DSA_TOPK, D, j, E->dsel_l, E->dcnt_l, E->s));

    // 3. Zero-copy nb = 2*D = 8 absorbed attention core reading qabs directly from dc_pack_r and writing directly to dpl_s
    PM(P_MATT);
    const int fuse_a2a = comm_roce_a2a_fits(E->c, (size_t)D * 2 * PBL);
    k31_mla_dcp_core_args ca; memset(&ca, 0, sizeof ca);
    ca.qabs = (const BF16*)((const uint8_t*)E->dc_pack_r + CB * 4);
    ca.qabs_bs = (long long)(QA / 2);
    ca.qabs_mbs = (long long)(CBQ2 / 2);
    ca.lat = E->mlat[L]; ca.Ccap = E->cap_local; ca.sel = E->dsel_l; ca.sel_ld = K31_DSA_TOPK; ca.count = E->dcnt_l; ca.nb = 2 * D;
    ca.part = E->dpl_s; ca.part_f32 = 0; ca.part_bs = (long long)(PBL / 2);
    ca.lse = (float*)(E->dpl_s + OL); ca.lse_bs = (long long)(PBL / 4);
    ca.out_deinterleave = fuse_a2a ? 0 : 1;
    CK(k31_mla_dcp_attn_core(&ca, M, E->ws, E->s));

    const uint8_t *r0 = 0, *r1 = 0;
    size_t rst = PBL;
    if (fuse_a2a) {
        // M <= 8: single RoCE all-to-all scatters [h0_partial | h1_partial] in ONE collective (-24 more collectives/step)
        cudaStream_t cs = cbeg(E);
        const int bad = k31_roce_alltoall(E->c->roce, E->dpl_s, E->dpl_r, 2 * PBL, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] TP4 dual DCP latent partial alltoall failed\n", E->m->rank); return -1; }
        r0 = E->dpl_r;
        r1 = E->dpl_r + PBL;
        rst = 2 * PBL;
    } else {
        // 9 <= M <= 16: combine already wrote de-interleaved [D*PBL Half-0 | D*PBL Half-1] into dpl_s (0 D2D copies!)
        cudaStream_t cs = cbeg(E);
        int bad = k31_roce_alltoall(E->c->roce, E->dpl_s, E->dpl_r, PBL, cs) != 0;
        bad |= k31_roce_alltoall(E->c->roce, E->dpl_s + (size_t)D * PBL, E->dpl_r + (size_t)D * PBL, PBL, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] TP4 dual DCP split latent partial alltoall failed\n", E->m->rank); return -1; }
        r0 = E->dpl_r;
        r1 = E->dpl_r + (size_t)D * PBL;
        rst = PBL;
    }

    // 4. Half-0 merge + vproj + mla_out, then Half-1 merge + vproj + mg/gate/mo
    {
        k31_mla_dcp_vmerge_args v0; memset(&v0, 0, sizeof v0);
        v0.part = r0; v0.part_f32 = 0; v0.part_bs = (long long)(rst / 2); v0.lse = (const float*)(r0 + OL); v0.lse_bs = (long long)(rst / 4);
        v0.D = D; v0.kvb_w = l->kvb; v0.out = E->att; v0.out_ld = K31_A_R;
        CK(k31_mla_dcp_merge_vproj(&v0, M, E->ws, E->s));
        dcp_dump(E, L, M, E->ix_count);
    }
    CK(mla_out(E, L, M, 0));
    PM(P_MATT);
    {
        k31_mla_dcp_vmerge_args v1; memset(&v1, 0, sizeof v1);
        v1.part = r1; v1.part_f32 = 0; v1.part_bs = (long long)(rst / 2); v1.lse = (const float*)(r1 + OL); v1.lse_bs = (long long)(rst / 4);
        v1.D = D; v1.kvb_w = h->kvb; v1.out = E->att; v1.out_ld = K31_A_R;
        CK(k31_mla_dcp_merge_vproj(&v1, M, E->ws, E->s));
    }
    PM(P_QKV);
    CK(lin(E, E->xn, M, K31_H, h->mg, &h->nq[NQ_MG], K31_A_R, E->gproj, 0));
    CK(k31_mul_sigmoid(E->att, K31_A_R, E->gproj, K31_A_R, M, K31_A_R, E->gated, K31_A_R, E->s));
    PM(P_OPROJ);
    if (ps16_step(E, M)) {
        CK(lin(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_bf2, 0));
        CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
    } else {
        CK(lin(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_h2, 1));
        CK(tp4_add_f32(E->part_h, E->part_h2, (size_t)M * K31_H, E->s));
    }
    *did_out = 1;
    return 0;
}
static int mla_sparse_dcp_h1(k31_engine* E, int L, int M, const BF16* q_h1) {
    k31_layer* l = &E->m->L[L];
    if (!l->h1) return -1;
    const int D = E->dcp, QW = K31_HEADS_R * K31_QHD;
    const int dcp_nccl = dcp_nccl_on();
    const int dro = M <= 16 && D == E->c->world && E->c->roce && !dcp_nccl;
    const int drg = M <= 16 && D < E->c->world && E->as_dcand >= 0 && E->as_ddec >= 0 && !dcp_nccl;
    const int ab = M <= 16 && dcp_abs_on(D);
    const size_t CB = (size_t)2 * M * K31_DSA_TOPK + 16, QA = ab ? (size_t)M * K31_HEADS_R * 576 * 2 : drg ? (size_t)M * QW * 2 : 0, CBQ = CB * 4 + QA;
    return mla_sparse_dcp_attn_half(E, L, M, q_h1, l->h1->kvb, E->kvb_g_h1[L], dro, drg, ab, 0, CB, CBQ);
}
static int mla_sparse_dcp(k31_engine* E, int L, int M, int have_ix_gates = 0, int select_only = 0) {
    k31_layer* l = &E->m->L[L];
    const int D = E->dcp, j = E->dcp_j, QW = K31_HEADS_R * K31_QHD;
    if (M > E->dcp_rows) { fprintf(stderr, "[rank %d] DCP: %d rows exceed the %d rows of the DCP buffers\n", E->m->rank, M, E->dcp_rows); return -1; }
    PM(P_IXSEL);
    // index queries of all rows
    if (M <= 16) CK(fwd_dsa_query(E, l, L, M));
    else {
        CK(gemm_ix_wq(E, l, M));
        if (!have_ix_gates) CK(gemm(E, E->xn, M, K31_H, l->ix_wp, K31_DSA_HEADS, E->ix_gates, 0));
        CK(k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s));
    }
    const int dcp_nccl = dcp_nccl_on();
    const int dro = M <= 16 && D == E->c->world && E->c->roce && !dcp_nccl;   // decode over our RoCE (one-shot); K31_DCP_NCCL=1: NCCL
    // measure 3 for groups (D < world): the same exchanges as asynchronous posts / takes on slots limited to the group
    const int drg = M <= 16 && D < E->c->world && E->as_dcand >= 0 && E->as_ddec >= 0 && !dcp_nccl;
    const int ab = M <= 16 && dcp_abs_on(D);
    // drg without measure 2: the q_b rows travel behind the candidates
    const size_t CB = (size_t)2 * M * K31_DSA_TOPK + 16, QA = ab ? (size_t)M * K31_HEADS_R * 576 * 2 : drg ? (size_t)M * QW * 2 : 0, CBQ = CB * 4 + QA;   // ints; bytes
    if (dro || drg) {
        // decode / verify over our RoCE: the local candidates in one packed block [pos | key | count] (+ with the absorbed
        // exchange this member's absorbed queries behind them), one all-gather, unpacked into the merge's member-major
        // arrays, merged by every member (the same selections everywhere)
        int32_t* pk = drg ? (int32_t*)k31_roce_async_send_ptr(E->c->roce, E->as_dcand) : E->dc_pack_s;      // drg: straight into the send area
        if (E->mb_n) { for (int bk = 0; bk < E->mb_c; bk++) CK(mb_select_local(E, L, bk, pk, (uint32_t*)(pk + (size_t)M * K31_DSA_TOPK), pk + (size_t)2 * M * K31_DSA_TOPK)); }
        else CK(k31_dsa_select_local_tree(E->ix_qbuf, M, E->ixk[L], E->d_pos, E->Cmax, D, j, E->d_tree, pk, (uint32_t*)(pk + (size_t)M * K31_DSA_TOPK),
                                pk + (size_t)2 * M * K31_DSA_TOPK, E->ws, E->s));
        if (ab) CK(k31_mla_dcp_qabs(E->qm, QW, M, l->kvb, (BF16*)(pk + CB), E->s));
        else if (drg) CU(cudaMemcpyAsync(pk + CB, E->qm, (size_t)M * QW * 2, cudaMemcpyDeviceToDevice, E->s));
        if (drg) {      // the group's blocks [D][CBQ] (as the all-gather would give them)
            if (k31_roce_post_bcast(E->c->roce, E->as_dcand, 0, CBQ, E->s)) return -1;
            if (k31_roce_take_gather(E->c->roce, E->as_dcand, 0, pk, E->dc_pack_r, CBQ, E->s)) return -1;
        } else {
            cudaStream_t cs = cbeg(E);
            const int bad = comm_allgather(E->c, pk, E->dc_pack_r, CBQ, cs) != 0;
            cend(E);
            if (bad) { fprintf(stderr, "[rank %d] DCP candidate gather (RoCE) failed\n", E->m->rank); return -1; }
        }
        if (E->mb_n || (CBQ & 15) != 0) {
            const size_t rw = (size_t)M * K31_DSA_TOPK * 4;
            CU(cudaMemcpy2DAsync(E->dc_pos, rw, E->dc_pack_r, CBQ, rw, D, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpy2DAsync(E->dc_key, rw, E->dc_pack_r + (size_t)M * K31_DSA_TOPK, CBQ, rw, D, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpy2DAsync(E->dc_cnt, (size_t)M * 4, E->dc_pack_r + (size_t)2 * M * K31_DSA_TOPK, CBQ, (size_t)M * 4, D, cudaMemcpyDeviceToDevice, E->s));
            if (E->mb_n) CK(mb_merge(E, M));
            else CK(k31_dsa_select_merge_tree(E->dc_pos, E->dc_key, E->dc_cnt, D, M, E->d_tree, E->ix_sel, E->ix_count, E->d_pos, E->ws, E->s));
        } else {
            CK(k31_dsa_select_merge_packed_tree(E->dc_pack_r, CBQ, D, M, E->d_tree, E->ix_sel, E->ix_count, E->d_pos, E->ws, E->s));
        }
        CK(k31_dsa_sel_local(E->ix_sel, E->ix_count, M, K31_DSA_TOPK, D, j, E->dsel_l, E->dcnt_l, E->s));
    } else if (M <= 16) {
        // decode / verify: the local candidates of the rows, all-gathered in the group, merged by every member (one
        // collective; every member gets the same selections)
        int32_t* cp = E->dc_pos + (size_t)j * M * K31_DSA_TOPK;
        uint32_t* ck = E->dc_key + (size_t)j * M * K31_DSA_TOPK;
        int32_t* cc = E->dc_cnt + (size_t)j * M;
        if (E->mb_n) { for (int bk = 0; bk < E->mb_c; bk++) CK(mb_select_local(E, L, bk, cp, ck, cc)); }
        else CK(k31_dsa_select_local_tree(E->ix_qbuf, M, E->ixk[L], E->d_pos, E->Cmax, D, j, E->d_tree, cp, ck, cc, E->ws, E->s));
        cudaStream_t cs = cbeg(E);
        int bad = ncclGroupStart() != ncclSuccess;
        bad |= ncclAllGather(cp, E->dc_pos, (size_t)M * K31_DSA_TOPK, ncclInt32, E->dc->nccl, cs) != ncclSuccess;
        bad |= ncclAllGather(ck, E->dc_key, (size_t)M * K31_DSA_TOPK, ncclUint32, E->dc->nccl, cs) != ncclSuccess;
        bad |= ncclAllGather(cc, E->dc_cnt, (size_t)M, ncclInt32, E->dc->nccl, cs) != ncclSuccess;
        bad |= ncclGroupEnd() != ncclSuccess;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP candidate gather failed\n", E->m->rank); return -1; }
        if (E->mb_n) CK(mb_merge(E, M));
        else CK(k31_dsa_select_merge_tree(E->dc_pos, E->dc_key, E->dc_cnt, D, M, E->d_tree, E->ix_sel, E->ix_count, E->d_pos, E->ws, E->s));
        CK(k31_dsa_sel_local(E->ix_sel, E->ix_count, M, K31_DSA_TOPK, D, j, E->dsel_l, E->dcnt_l, E->s));
    } else if (E->dcp_async && E->async_c >= 0) {
        // prefill in the asynchronous wave (measure 1, fwd.h dcp_async; D = world): step 1 of 4. The local candidates of
        // every row straight into the send area of the chunk's candidate slot, one block per destination member (the
        // rank that merges the row's 16-row group, as below) [pos Mm x 2048 | key Mm x 2048 | count Mm]; scattered,
        // and the queries broadcast. Steps 2..4 (as_dcp_cand, as_dcp_sel, as_dcp_part) follow in the staggered wave.
        // D < world: the group scores the 16-row groups of its own members only (as the NCCL form below) and the slots
        // carry the payloads inside the group (k31_roce_async_group; the selections' AS_S stays the world)
        const int W = E->c->world, Gr = (M + 15) / 16, cg = (Gr + W - 1) / W, Mm = cg * 16;
        const int gfirst = (E->m->rank / D) * D * cg;            // first 16-row group of this DCP group's members
        k31_roce* r = E->c->roce;
        const int sc = E->as_dbase + 3 * E->async_c;
        uint8_t* snd = (uint8_t*)k31_roce_async_send_ptr(r, sc);
        const size_t TB = (size_t)Mm * K31_DSA_TOPK * 4, CH = 2 * TB + (size_t)Mm * 4;
        CU(cudaMemset2DAsync(snd + 2 * TB, CH, 0, (size_t)Mm * 4, D, E->s));      // counts of the padding rows stay 0
        const int gend = gfirst + D * cg < Gr ? gfirst + D * cg : Gr;
        for (int g = gfirst; g < gend; ) {
            // K31_DSA_SEL_BATCH (default 1): as many 16-row groups as the workspace holds in one
            // select (4 launches instead of 4 a group: the launch queue no longer fills, same bits)
            const int gn = dcp_sel_batch(E, g, gend, M, D, j);
            const int rows = (M - g * 16 < gn * 16 ? M - g * 16 : gn * 16);
            if (gn > 1) {
                CK(k31_dsa_select_local_batch((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g,
                                              E->pos + g * 16 + rows - 1, E->Cmax, D, j, (int32_t*)snd, (uint32_t*)(snd + TB), (int32_t*)(snd + 2 * TB),
                                              (g - gfirst) * 16, Mm, (long long)(CH / 4), (long long)(CH / 4), E->ws, E->ws_bytes, E->s));
            } else {
                uint8_t* b = snd + (size_t)((g - gfirst) / cg) * CH;
                const size_t ro = (size_t)((g - gfirst) % cg) * 16;
                CK(k31_dsa_select_local((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g, E->Cmax, D, j,
                                        (int32_t*)(b + ro * K31_DSA_TOPK * 4), (uint32_t*)(b + TB + ro * K31_DSA_TOPK * 4), (int32_t*)(b + 2 * TB + ro * 4), E->ws, E->s));
            }
            g += gn;
        }
        if (k31_roce_post_scatter(r, sc, 0, (size_t)D * CH, CH, E->s)) return -1;
        if (k31_roce_post_bcast(r, sc + 1, E->qm, (size_t)M * QW * 2, E->s)) return -1;
        E->dcp_pend = 1;
        return 0;
    } else {
        // prefill: rank r merges the 16-row groups [r cg, (r + 1) cg), cg = ceil(groups / world): the split of the shared
        // selection, so the gathered selections land in ix_sel as there. A DCP group scores only the rows of its own
        // members (every member over its own pages: a rank scores rows / world x positions, as without DCP); the
        // candidates go to the row's rank (all-to-all in the group), the merged selections are gathered by all ranks.
        const int W = E->c->world, Gr = (M + 15) / 16, cg = (Gr + W - 1) / W, Mm = cg * 16;
        const int gfirst = (E->m->rank / D) * D * cg;            // first 16-row group of this DCP group's members
        CU(cudaMemsetAsync(E->dc_scnt, 0, (size_t)D * Mm * 4, E->s));
        const int gend = gfirst + D * cg < Gr ? gfirst + D * cg : Gr;
        for (int g = gfirst; g < gend; ) {
            const int gn = dcp_sel_batch(E, g, gend, M, D, j);      // K31_DSA_SEL_BATCH (as the asynchronous form)
            const int rows = (M - g * 16 < gn * 16 ? M - g * 16 : gn * 16), o = (g - gfirst) * 16;
            if (gn > 1) CK(k31_dsa_select_local_batch((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g,
                                                      E->pos + g * 16 + rows - 1, E->Cmax, D, j, E->dc_spos, E->dc_skey, E->dc_scnt,
                                                      o, 1 << 30, 0, 0, E->ws, E->ws_bytes, E->s));
            else CK(k31_dsa_select_local((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g, E->Cmax, D, j,
                                         E->dc_spos + (size_t)o * K31_DSA_TOPK, E->dc_skey + (size_t)o * K31_DSA_TOPK, E->dc_scnt + o, E->ws, E->s));
            g += gn;
        }
        cudaStream_t cs = cbeg(E);
        const void* csends[3] = {E->dc_spos, E->dc_skey, E->dc_scnt};
        void* crecvs[3] = {E->dc_rpos, E->dc_rkey, E->dc_rcnt};
        const size_t cbpps[3] = {(size_t)Mm * K31_DSA_TOPK * 4, (size_t)Mm * K31_DSA_TOPK * 4, (size_t)Mm * 4};
        int bad = comm_alltoall_v(E->dc, 3, csends, crecvs, cbpps, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP candidate exchange failed\n", E->m->rank); return -1; }
        // the own groups (rows beyond M are padding: their counts are 0 everywhere and their output is not used)
        const int g0 = E->m->rank * cg, nrow = (g0 + cg) * 16 <= M ? Mm : (M - g0 * 16 > 0 ? M - g0 * 16 : 0);
        if (nrow > 0) {
            // K31_DCP_MERGE1 (default 1): all own rows in one merge launch (the kernel
            // takes any M, one block a row, position *d_pos + row: d_posg[g0] + 16 g + r = the row's position, same bits)
            static int m1 = -1; if (m1 < 0) m1 = getenv("K31_DCP_MERGE1") ? atoi(getenv("K31_DCP_MERGE1")) : 1;
            if (m1) CK(k31_dsa_select_merge_ld(E->dc_rpos, E->dc_rkey, E->dc_rcnt, D, nrow, Mm, E->dc_msel, E->dc_mcnt, E->d_posg + g0, E->ws, E->s));
            else for (int g = 0; g * 16 < nrow; g++) {      // the merge in 16-row groups (positions from d_posg)
                const int rows = nrow - g * 16 < 16 ? nrow - g * 16 : 16;
                // member-major inputs of these rows: [D][Mm][2048] with a row offset g * 16 inside each member block
                CK(k31_dsa_select_merge_ld(E->dc_rpos + (size_t)g * 16 * K31_DSA_TOPK, E->dc_rkey + (size_t)g * 16 * K31_DSA_TOPK, E->dc_rcnt + g * 16,
                                           D, rows, Mm, E->dc_msel + (size_t)g * 16 * K31_DSA_TOPK, E->dc_mcnt + g * 16, E->d_posg + g0 + g, E->ws, E->s));
            }
        }
        if (nrow < Mm) CU(cudaMemsetAsync(E->dc_mcnt + (nrow > 0 ? nrow : 0), 0, (size_t)(Mm - (nrow > 0 ? nrow : 0)) * 4, E->s));
        cs = cbeg(E);      // every rank's selections (world: the rows of the other groups are needed too)
        bad = ncclGroupStart() != ncclSuccess;
        bad |= ncclAllGather(E->dc_msel, E->ix_sel, (size_t)Mm * K31_DSA_TOPK, ncclInt32, E->c->nccl, cs) != ncclSuccess;
        bad |= ncclAllGather(E->dc_mcnt, E->dc_allcnt, (size_t)Mm, ncclInt32, E->c->nccl, cs) != ncclSuccess;
        bad |= ncclGroupEnd() != ncclSuccess;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP selection gather failed\n", E->m->rank); return -1; }
        CK(k31_dsa_sel_local(E->ix_sel, E->dc_allcnt, M, K31_DSA_TOPK, D, j, E->dsel_l, E->dcnt_l, E->s));
    }
    if (select_only) return 0;
    return mla_sparse_dcp_attn_half(E, L, M, E->qm, l->kvb, E->kvb_g[L], dro, drg, ab, 1, CB, CBQ);
}

// Fused Dual-Half Sparse MLA DCP Prefill for TP4:
// Shares 1 union build + L2-hot MLAT12 KV pages across all 2*D = 8 head blocks (Half-0 + Half-1),
// groups (q_h0, q_h1) AllGather into 1 collective, and fuses (dpart0, dlse0, dpart1, dlse1) AllToAll into 1 exchange (0 MB extra VRAM).
static int mla_sparse_dcp_dual_tp4(k31_engine* E, int L, int M, int have_ix_gates, const BF16* q_h0, const BF16* q_h1, int* out_fused) {
    *out_fused = 0;
    static int fuse_on = -1;
    if (fuse_on < 0) { const char* v = getenv("K31_TP4_MLA_FUSE_H01"); fuse_on = !(v && atoi(v) == 0); }
    k31_layer* l = &E->m->L[L];
    if (!fuse_on || !l->h1 || M <= 16 || E->mb_n || (E->dcp_async && E->async_c >= 0) || M > E->dcp_rows) return 0;
    const int D = E->dcp, QW = K31_HEADS_R * K31_QHD;
    const size_t mla_ws_b = ws_al256(k31_mla_idx_workspace_bytes(M));
    const size_t b_dq   = ws_al256((size_t)D * (size_t)M * (size_t)QW * 2);
    const size_t b_part = ws_al256((size_t)D * (size_t)M * (size_t)K31_A_R * 2);
    const size_t b_lse  = ws_al256((size_t)D * (size_t)M * (size_t)K31_HEADS_R * 4);
    if (!mla_ws_b || mla_ws_b + b_dq + 2 * b_part + 2 * b_lse > E->ws_bytes) return 0;

    CK(mla_sparse_dcp(E, L, M, have_ix_gates, 1));

    char* sc = (char*)E->ws + mla_ws_b;
    BF16*  dq_h1      = (BF16*)sc;        sc += b_dq;
    BF16*  dpart_h1   = (BF16*)sc;        sc += b_part;
    float* dlse_h1    = (float*)sc;       sc += b_lse;
    BF16*  dpart_r_h1 = (BF16*)sc;        sc += b_part;
    float* dlse_r_h1  = (float*)sc;

    {
        cudaStream_t cs = cbeg(E);
        int bad = ncclGroupStart() != ncclSuccess;
        bad |= ncclAllGather(q_h0, E->dq_all, (size_t)M * QW, ncclBfloat16, E->dc->nccl, cs) != ncclSuccess;
        bad |= ncclAllGather(q_h1, dq_h1,     (size_t)M * QW, ncclBfloat16, E->dc->nccl, cs) != ncclSuccess;
        bad |= ncclGroupEnd() != ncclSuccess;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP dual-half q gather failed\n", E->m->rank); return -1; }
    }

    PM(P_MATT);
    {
        k31_mla_dcp_args d0; memset(&d0, 0, sizeof d0);
        d0.a.q = E->dq_all; d0.a.q_ld = QW; d0.a.lat = E->mlat[L]; d0.a.Ccap = E->cap_local; d0.a.kvb_w = E->kvb_g[L];
        d0.a.out = E->dpart; d0.a.out_ld = K31_A_R; d0.a.sel = E->dsel_l; d0.a.sel_ld = K31_DSA_TOPK; d0.a.count = E->dcnt_l;
        d0.nb = D; d0.q_bs = (long long)M * QW; d0.kvb_bs = (long long)K31_HEADS_R * 256 * K31_KVLORA;
        d0.out_bs = (long long)M * K31_A_R; d0.lse = E->dlse; d0.lse_bs = (long long)M * K31_HEADS_R;

        k31_mla_dcp_args d1 = d0;
        d1.a.q = dq_h1; d1.a.kvb_w = E->kvb_g_h1[L]; d1.a.out = dpart_h1; d1.lse = dlse_h1;

        CK(k31_mla_prefill_absorbed_idx_dcp2(&d0, &d1, M, E->ws, E->s));
    }

    {
        cudaStream_t cs = cbeg(E);
        const void* sends[4] = {E->dpart, E->dlse, dpart_h1, dlse_h1};
        void* recvs[4]       = {E->dpart_r, E->dlse_r, dpart_r_h1, dlse_r_h1};
        const size_t bpps[4] = {(size_t)M * K31_A_R * 2, (size_t)M * K31_HEADS_R * 4,
                                (size_t)M * K31_A_R * 2, (size_t)M * K31_HEADS_R * 4};
        const int bad = comm_alltoall_v(E->dc, 4, sends, recvs, bpps, cs) != 0;
        cend(E);
        if (bad) { fprintf(stderr, "[rank %d] DCP dual-half partial exchange failed\n", E->m->rank); return -1; }
    }

    CK(k31_mla_dcp_merge(E->dpart_r, E->dlse_r, D, M, E->att, K31_A_R, E->s));
    dcp_dump(E, L, M, E->dc_allcnt);
    CK(k31_mul_sigmoid(E->att, K31_A_R, E->su, 2 * K31_A_R, M, K31_A_R, E->sg, 2 * K31_A_R, E->s));

    CK(k31_mla_dcp_merge(dpart_r_h1, dlse_r_h1, D, M, E->att, K31_A_R, E->s));
    CK(k31_mul_sigmoid(E->att, K31_A_R, E->su + K31_A_R, 2 * K31_A_R, M, K31_A_R, E->sg + K31_A_R, 2 * K31_A_R, E->s));
    *out_fused = 1;
    return 0;
}

// the attention output att -> gate (asel: projected already), o_proj -> this rank's partial sums (part_bf / part_h)
static int mla_out(k31_engine* E, int L, int M, int asel) {
    k31_layer* l = &E->m->L[L];
    PM(P_QKV);
    if (!asel) CK(lin(E, E->xn, M, K31_H, l->mg, &l->nq[NQ_MG], K31_A_R, E->gproj, 0));
    CK(k31_mul_sigmoid(E->att, K31_A_R, E->gproj, K31_A_R, M, K31_A_R, E->gated, K31_A_R, E->s));
    PM(P_OPROJ);
    if (ps16_step(E, M)) CK(lin(E, E->gated, M, K31_A_R, l->mo, &l->nq[NQ_MO], K31_H, E->part_bf, 0));
    else CK(lin(E, E->gated, M, K31_A_R, l->mo, &l->nq[NQ_MO], K31_H, E->part_h, 1));
    return 0;
}

// the gathered slices [M][8][192 | 72] -> qa [M][1536], kva [M][576] (rank order)
__global__ void qa_unsplit_k(const BF16* __restrict__ g, int W, BF16* __restrict__ qa, BF16* __restrict__ kva) {
    const int m = blockIdx.x;
    const BF16* gr = g + (size_t)m * W * 264;
    for (int i = threadIdx.x; i < W * 264; i += blockDim.x) {
        const int r = i / 264, j = i % 264;
        if (j < 192) qa[(size_t)m * K31_QLORA + r * 192 + j] = gr[i];
        else kva[(size_t)m * 576 + r * 72 + (j - 192)] = gr[i];
    }
}
// q_a's KimiRMSNorm in the order of k31_bf16_linear2's epilogue (kernels/linear/linear.cu): a warp a row, lane
// words u = lane + 32 b (8 bf16 each), y^2 added word by word with one FMA chain, the xor tree, one rounding of w * (y * rs):
// the same bits as the fused launch of before
static __device__ __forceinline__ void qa_unpack8(uint4 w, float* x) {
    x[0] = __uint_as_float(w.x << 16); x[1] = __uint_as_float(w.x & 0xffff0000u);
    x[2] = __uint_as_float(w.y << 16); x[3] = __uint_as_float(w.y & 0xffff0000u);
    x[4] = __uint_as_float(w.z << 16); x[5] = __uint_as_float(w.z & 0xffff0000u);
    x[6] = __uint_as_float(w.w << 16); x[7] = __uint_as_float(w.w & 0xffff0000u);
}
__global__ void qa_norm_k(const BF16* __restrict__ y, const BF16* __restrict__ w, int n0, float eps, BF16* __restrict__ out) {
    const int m = blockIdx.x, lane = threadIdx.x, n8 = n0 / 8;      // n8 <= 256
    const uint4* y4 = reinterpret_cast<const uint4*>(y + (size_t)m * n0);
    const uint4* g4 = reinterpret_cast<const uint4*>(w);
    uint4 v[8], gw[8];
    float part = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; b++) {
        v[b] = lane + 32 * b < n8 ? y4[lane + 32 * b] : make_uint4(0, 0, 0, 0);
        gw[b] = lane + 32 * b < n8 ? g4[lane + 32 * b] : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int b = 0; b < 8; b++) {
        float f[8]; qa_unpack8(v[b], f);
#pragma unroll
        for (int e = 0; e < 8; e++) part = fmaf(f[e], f[e], part);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    const float rs = rsqrtf(part / (float)n0 + eps);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)m * n0);
#pragma unroll
    for (int b = 0; b < 8; b++) {
        if (lane + 32 * b < n8) {
            float f[8], g[8]; qa_unpack8(v[b], f); qa_unpack8(gw[b], g);
            __nv_bfloat162 o2[4];
#pragma unroll
            for (int e = 0; e < 4; e++) o2[e] = __floats2bfloat162_rn(g[2 * e] * (f[2 * e] * rs), g[2 * e + 1] * (f[2 * e + 1] * rs));
            o4[lane + 32 * b] = *reinterpret_cast<uint4*>(o2);
        }
    }
}
static int qa_split_on(k31_engine* E, int M) {
    if (E->qa_split < 0) { const char* v = getenv("K31_QA_SPLIT"); E->qa_split = !(v && !strcmp(v, "0")); }
    return E->qa_split && E->c && E->c->world == 8 && K31_QLORA == 8 * 192 && comm_roce_fits(E->c, (size_t)M * 264 * 2) && !E->zs;
}
static int attention_mla(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    if (is_tp4(E) && l->h1 && !E->mla_expanded && !E->mb_n && E->async_c < 0 && M > 64 && !p12_of(E->m, &l->nq[NQ_QA]) && l->qa && l->kva) {
        k31_layer_h1* h = l->h1;
        const k31_exl3_mat* mg01[2] = {&l->nq[NQ_MG], &h->nq[NQ_MG]};
        const k31_exl3_mat* qb01[2] = {&l->nq[NQ_QB], &h->nq[NQ_QB]};
        const int qb_w = K31_HEADS_R * K31_QHD;
        const size_t y_qb_b = (size_t)M * (2 * qb_w) * 2;
        const int sparse = E->long_ctx && E->pos + M > 2048;
        const int wk_w = E->long_ctx ? K31_DSA_HD : 0;
        const int wp_w = sparse ? K31_DSA_HEADS : 0;
        const int qkv_w = K31_QLORA + 576 + wk_w + wp_w;
        const size_t w_qkv_b = ws_al256((size_t)qkv_w * K31_H * 2);
        const size_t y_qkv_b = (size_t)M * (size_t)qkv_w * 2;
        if (w_qkv_b + y_qkv_b <= E->ws_bytes && can_fold_ws(E, M, mg01, 2) &&
            can_fold_ws_extra(E, M, qb01, 2, y_qb_b) && can_fold_vstack2_ws(E, M, &l->nq[NQ_MO], &h->nq[NQ_MO])) {
            PM(P_QKV);
            // 1. Fused [qa (1536); kva (576); ix_wk (128); ix_wp (32 when sparse)] in ONE BF16 GEMM reading E->xn once!
            BF16* w_qkv = (BF16*)E->ws;
            BF16* y_qkv = (BF16*)((char*)E->ws + w_qkv_b);
            const size_t b_qa = (size_t)K31_QLORA * K31_H * 2, b_kva = (size_t)576 * K31_H * 2;
            const size_t b_wk = (size_t)wk_w * K31_H * 2, b_wp = (size_t)wp_w * K31_H * 2;
            CU(cudaMemcpyAsync(w_qkv, l->qa, b_qa, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpyAsync((char*)w_qkv + b_qa, l->kva, b_kva, cudaMemcpyDeviceToDevice, E->s));
            if (wk_w) CU(cudaMemcpyAsync((char*)w_qkv + b_qa + b_kva, l->ix_wk, b_wk, cudaMemcpyDeviceToDevice, E->s));
            if (wp_w) CU(cudaMemcpyAsync((char*)w_qkv + b_qa + b_kva + b_wk, l->ix_wp, b_wp, cudaMemcpyDeviceToDevice, E->s));

            const k31_exl3_mat *qmo0 = &l->nq[NQ_MO], *qmo1 = &h->nq[NQ_MO];
            const size_t b_fmg = ws_al256(k31_exl3_fold_bytes(mg01, 2));
            const size_t b_fqb = ws_al256(k31_exl3_fold_bytes(qb01, 2));
            const size_t hb_mo = (size_t)qmo0->k * (size_t)qmo0->n * 2;
            k31_exl3_fold f_mg, f_qb, f_mo0, f_mo1;
            char *p_fmg = nullptr, *p_fqb = nullptr, *p_fmo = nullptr;
            int mla_bg = 0, have_fmo = 0;
            if (g_tp4_zc.pp_xn_inflight == 1 && tp4_bgfold_on() > 0 && E->tp4_ws_h1 &&
                b_fmg + b_fqb + 2 * hb_mo <= E->tp4_ws_h1_bytes && y_qb_b <= E->ws_bytes) {
                // Step 5: Pre-fold ALL 3 EXL3 groups (mg01, qb01, AND [mo0;mo1]) into tp4_ws_h1 UNDER AllGather(xn_0/1)!
                p_fmg = (char*)E->tp4_ws_h1;
                p_fqb = p_fmg + b_fmg;
                p_fmo = p_fqb + b_fqb;
                CK(k31_exl3_fold_prepare(mg01, 2, E->fold_fmt, p_fmg, &f_mg, E->s));
                CK(k31_exl3_fold_prepare(qb01, 2, E->fold_fmt, p_fqb, &f_qb, E->s));
                if (g_tp4_zc.pp_active && ps16_step(E, M)) {
                    CK(k31_exl3_fold_prepare(&qmo0, 1, K31_FOLD_BF16, p_fmo, &f_mo0, E->s));
                    CK(k31_exl3_fold_prepare(&qmo1, 1, K31_FOLD_BF16, p_fmo + hb_mo, &f_mo1, E->s));
                    f_mo0.k = 2 * qmo0->k;
                    have_fmo = 1;
                }
                mla_bg = 1;
            }
            if (g_tp4_zc.pp_xn_inflight == 1) {
                g_tp4_zc.pp_xn_inflight = 0;
                CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
            }
            CK(gemm(E, E->xn, M, K31_H, w_qkv, qkv_w, y_qkv, 0));
            CK(tp4_split4_var_bf16(y_qkv, M, K31_QLORA, 576, wk_w, wp_w,
                                   E->qa, E->kva, wk_w ? E->ix_a : nullptr, wp_w ? E->ix_gates : nullptr, E->s));
            CK(k31_rmsnorm(E->qa, l->qa_norm, M, K31_QLORA, 1e-5f, E->qa_n, E->s));

            // 2. Fused [l->mg, h->mg] straight into E->su [M, 3072] (zero split copy!) + fused [l->qb, h->qb]!
            if (mla_bg) {
                CK(k31_exl3_fold_apply(&f_mg, p_fmg, E->xn, K31_H, M, E->su, 2 * K31_A_R, 1, 0, (void*)E->cb, E->s));
                BF16* y_qb = (BF16*)E->ws;
                CK(k31_exl3_fold_apply(&f_qb, p_fqb, E->qa_n, K31_QLORA, M, y_qb, 2 * qb_w, 1, 0, (void*)E->cb, E->s));
                CK(tp4_split2_eq_bf16(y_qb, M, qb_w, E->qm, E->sa, E->s));
            } else {
                CK(lin_fold_ws(E, mg01, 2, E->xn, K31_H, M, E->su, 2 * K31_A_R, 1));
                BF16* y_qb = (BF16*)((char*)E->ws + b_fqb);
                CK(lin_fold_ws(E, qb01, 2, E->qa_n, K31_QLORA, M, y_qb, 2 * qb_w, 1));
                CK(tp4_split2_eq_bf16(y_qb, M, qb_w, E->qm, E->sa, E->s)); // qm_1 held in E->sa [M, 2304]
            }

            // 3. Append MLA latent cache + DSA indexer key cache (ix_a already projected above!)
            if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));
            if (E->dcp > 1 || E->pool || g_mlat12.on) {
                CK(k31_mla_cache_append(E->kva, M, l->kva_norm, 1e-5f, E->d_zero, E->dlat_tmp, M, E->s));
                if (E->pool) CK(hk_dcp_scatter_rows_pm(E->dlat_tmp, M, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->pmap, E->perr, E->pool_np, (const int*)0, E->s));
                else CK(hk_dcp_scatter_rows(E->dlat_tmp, M, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->s));
            } else CK(k31_mla_cache_append(E->kva, M, l->kva_norm, 1e-5f, E->d_pos, E->mlat[L], E->Cmax, E->s));
            if (E->long_ctx) {
                PM(P_IXKEY);
                if (E->dcp > 1) CK(k31_dsa_key_store_dcp(&l->dsa, E->ix_a, K31_DSA_HD, M, E->ixk[L], E->d_pos, E->Cmax, E->dcp, E->dcp_j, E->s));
                else CK(k31_dsa_key_store(&l->dsa, E->ix_a, K31_DSA_HD, M, E->ixk[L], E->d_pos, E->Cmax, E->s));
            }
            if (E->zs) CU(cudaEventRecord(E->ev_state, E->s));

            // 4. Half-0 & Half-1 MLA attention -> in-place strided gate into E->sg [0..1536) and [1536..3072)
            int did_dual_dcp = 0;
            if (sparse && E->dcp > 1) {
                CK(mla_sparse_dcp_dual_tp4(E, L, M, wp_w > 0, E->qm, E->sa, &did_dual_dcp));
            }
            if (!did_dual_dcp) {
                PM(P_MATT);
                if (sparse && E->dcp > 1) {
                    CK(mla_sparse_dcp(E, L, M, wp_w > 0));
                } else if (sparse) {
                    k31_mla_idx_args a;
                    a.q = E->qm; a.q_ld = qb_w; a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = l->kvb;
                    a.out = E->att; a.out_ld = K31_A_R; a.sel = E->ix_sel; a.sel_ld = K31_DSA_TOPK; a.count = E->ix_count;
                    PM(P_IXSEL);
                    if (ix_shared(E, M)) {
                        const int W = E->c->world, G = (M + 15) / 16, cg = (G + W - 1) / W;
                        const int g0 = E->m->rank * cg, g1 = g0 + cg < G ? g0 + cg : G;
                        const int r0 = g0 * 16, nr = g1 > g0 ? (g1 * 16 < M ? g1 * 16 : M) - r0 : 0;
                        CK(gemm_ix_wq(E, l, M));
                        CK(k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s));
                        for (int j = 0; j * 16 < nr; j++) {
                            int rows = nr - j * 16 < 16 ? nr - j * 16 : 16;
                            CK(k31_dsa_select((const char*)E->ix_qbuf + (size_t)(r0 + j * 16) * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g0 + j, E->Cmax,
                                              E->ix_selr + (size_t)j * 16 * K31_DSA_TOPK, E->ix_count + j * 16, E->ws, E->s));
                        }
                        cudaStream_t cs = cbeg(E);
                        CK(comm_allgather(E->c, E->ix_selr, E->ix_sel, (size_t)cg * 16 * K31_DSA_TOPK * 4, cs));
                        cend(E);
                        a.count = E->ix_c2048;
                    } else {
                        CK(gemm_ix_wq(E, l, M));
                        CK(k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s));
                        for (int g = 0; g * 16 < M; g++) {
                            int rows = M - g * 16 < 16 ? M - g * 16 : 16;
                            CK(k31_dsa_select((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g, E->Cmax,
                                              E->ix_sel + (size_t)g * 16 * K31_DSA_TOPK, E->ix_count + g * 16, E->ws, E->s));
                        }
                    }
                    PM(P_MATT);
                    CK(k31_mla_prefill_absorbed_idx(&a, M, E->ws, E->s));
                } else {
                    const int C = E->pos + M;
                    if (C > E->Cdense) { fprintf(stderr, "[rank %d] %d positions exceed the dense attention limit %d\n", E->m->rank, C, E->Cdense); return -1; }
                    BF16* ld_ = E->mden[L] ? E->mden[L] : E->mlat[L];
                    CK(gemm_ld(E, ld_, 576, C, 512, l->kvb, K31_HEADS_R * 256, E->kvx, K31_HEADS_R * 256));
                    k31_mla_args a;
                    a.q = E->qm; a.q_ld = qb_w; a.q_hs = K31_QHD;
                    a.kn = E->kvx; a.kn_ld = K31_HEADS_R * 256; a.kn_hs = 256;
                    a.kt = ld_ + 512; a.kt_ld = 576; a.kt_hs = 0;
                    a.v = E->kvx + 128; a.v_ld = K31_HEADS_R * 256; a.v_hs = 256;
                    a.out = E->att; a.out_ld = K31_A_R;
                    CK(k31_mla_attention_ex(&a, M, C, E->ws, E->s));
                }
                CK(k31_mul_sigmoid(E->att, K31_A_R, E->su, 2 * K31_A_R, M, K31_A_R, E->sg, 2 * K31_A_R, E->s));

                // 5. Half-1 MLA attention (using qm_1 in E->sa) -> in-place strided gate into E->sg [1536..3072)
                if (sparse && E->dcp > 1) {
                    CK(mla_sparse_dcp_h1(E, L, M, E->sa));
                } else if (sparse) {
                    k31_mla_idx_args a;
                    a.q = E->sa; a.q_ld = qb_w; a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = h->kvb;
                    a.out = E->att; a.out_ld = K31_A_R; a.sel = E->ix_sel; a.sel_ld = K31_DSA_TOPK;
                    a.count = ix_shared(E, M) ? E->ix_c2048 : E->ix_count;
                    CK(k31_mla_prefill_absorbed_idx(&a, M, E->ws, E->s));
                } else {
                    const int C = E->pos + M;
                    BF16* ld_ = E->mden[L] ? E->mden[L] : E->mlat[L];
                    CK(gemm_ld(E, ld_, 576, C, 512, h->kvb, K31_HEADS_R * 256, E->kvx, K31_HEADS_R * 256));
                    k31_mla_args a;
                    a.q = E->sa; a.q_ld = qb_w; a.q_hs = K31_QHD;
                    a.kn = E->kvx; a.kn_ld = K31_HEADS_R * 256; a.kn_hs = 256;
                    a.kt = ld_ + 512; a.kt_ld = 576; a.kt_hs = 0;
                    a.v = E->kvx + 128; a.v_ld = K31_HEADS_R * 256; a.v_hs = 256;
                    a.out = E->att; a.out_ld = K31_A_R;
                    CK(k31_mla_attention_ex(&a, M, C, E->ws, E->s));
                }
                CK(k31_mul_sigmoid(E->att, K31_A_R, E->su + K31_A_R, 2 * K31_A_R, M, K31_A_R, E->sg + K31_A_R, 2 * K31_A_R, E->s));
            }

            // 6. Stacked [gated0 | gated1] x [l->mo ; h->mo] -> ONE [M, 3072]x[3072, 7168] GEMM straight into part_bf / part_h!
            PM(P_OPROJ);
            if (g_tp4_zc.pp_active && ps16_step(E, M))
                return tp4_pp_oproj_and_coll(E, L, M, qmo0, qmo1, E->sg, have_fmo ? &f_mo0 : nullptr, have_fmo ? p_fmo : nullptr);
            if (ps16_step(E, M)) CK(lin_fold_vstack2_ws(E, qmo0, qmo1, E->sg, 2 * K31_A_R, M, E->part_bf, K31_H, 1));
            else                 CK(lin_fold_vstack2_ws(E, qmo0, qmo1, E->sg, 2 * K31_A_R, M, E->part_h,  K31_H, 0));
            return 0;
        }
    }
    if (g_tp4_zc.pp_xn_inflight == 1) {
        g_tp4_zc.pp_xn_inflight = 0;
        CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
    }
    PM(P_QKV);
    int fused_ix_wk = 0, fused_ix_wp = 0;
    if (M <= 16 && l->mla_lin_ok && !E->mla_expanded && !p12_of(E->m, &l->nq[NQ_QA]) && qa_split_on(E, M)) {
        // this rank's rows of q_a and kv_a (one launch, no norm), the 8 slices gathered, q_a's norm after
        if (g_rem_p12.on && g_rem_p12.qa_split[L].data) {
            CK(k31_p12_linear(E->xn, K31_H, &g_rem_p12.qa_split[L], M, E->qa_loc, 264, 0, E->s));
        } else {
            const int r = E->m->rank;
            k31_lin2 la; memset(&la, 0, sizeof la);
            la.x = E->xn; la.ldx = K31_H; la.M = M; la.k = K31_H;
            la.W0 = l->qa + (size_t)r * 192 * K31_H; la.n0 = 192; la.out0 = E->qa_loc; la.ld0 = 264;
            la.W1 = l->kva + (size_t)r * 72 * K31_H; la.n1 = 72; la.out1 = E->qa_loc + 192; la.ld1 = 264;
            CK(k31_bf16_linear2(&la, E->s));
        }
        PM(P_AR_ATT);
        CK(comm_allgather_cols(E->c, E->qa_loc, E->qa_g, (size_t)M, 264 * 2, E->s));
        PM(P_QKV);
        qa_unsplit_k<<<M, 256, 0, E->s>>>(E->qa_g, 8, E->qa, E->kva);
        CU(cudaGetLastError());
        qa_norm_k<<<M, 32, 0, E->s>>>(E->qa, l->qa_norm, K31_QLORA, 1e-5f, E->qa_n);      // the fused epilogue's order: same bits
        CU(cudaGetLastError());
    } else if (M <= 16 && l->mla_lin_ok && !E->mla_expanded && !p12_of(E->m, &l->nq[NQ_QA])) {
        // q_a_proj + q_a_layernorm and kv_a_proj_with_mqa in one launch (own BF16 linear, exact rounding)
        k31_lin2 la; memset(&la, 0, sizeof la);
        la.x = E->xn; la.ldx = K31_H; la.M = M; la.k = K31_H;
        la.W0 = l->qa; la.n0 = K31_QLORA; la.out0 = E->qa_n; la.ld0 = K31_QLORA; la.norm_w = l->qa_norm; la.eps = 1e-5f; la.d_sync = E->d_sync;
        la.W1 = l->kva; la.n1 = 576; la.out1 = E->kva; la.ld1 = 576;
        CK(k31_bf16_linear2(&la, E->s));
    } else if (M <= 16 && !E->mla_expanded && p12_of(E->m, &l->nq[NQ_QA]) && p12_of(E->m, &l->nq[NQ_KVA])) {
        // (K31_BF16_P12) the fused launch above as three: the 12-bit kernel has k31_bf16_linear2's sum order (the same
        // bf16 sums except in rows with a non-zero exception), also for a wave's last 1..7 rows, where the BF16 path
        // runs the fused launch too. The norm is k31_rmsnorm (the fused epilogue adds y^2 in another order: a rounding-
        // level difference in about 1 row in 200).
        CK(k31_p12_linear(E->xn, K31_H, p12_of(E->m, &l->nq[NQ_QA]), M, E->qa, K31_QLORA, 0, E->s));
        CK(k31_rmsnorm(E->qa, l->qa_norm, M, K31_QLORA, 1e-5f, E->qa_n, E->s));
        CK(k31_p12_linear(E->xn, K31_H, p12_of(E->m, &l->nq[NQ_KVA]), M, E->kva, 576, 0, E->s));
    } else if (tp8_fast_on() && !is_tp4(E) && !E->mla_expanded && !E->mb_n && M > 64 &&
               !p12_of(E->m, &l->nq[NQ_QA]) && !p12_of(E->m, &l->nq[NQ_KVA]) &&
               !l->nq[NQ_QA].trellis && !l->nq[NQ_KVA].trellis && l->qa && l->kva) {
        const int sparse_pre = E->long_ctx && E->pos + M > 2048;
        const int wk_w = (E->long_ctx && l->ix_wk) ? K31_DSA_HD : 0;
        const int wp_w = (sparse_pre && l->ix_wp) ? K31_DSA_HEADS : 0;
        const int qkv_w = K31_QLORA + 576 + wk_w + wp_w;
        const size_t w_qkv_b = ws_al256((size_t)qkv_w * K31_H * 2);
        const size_t y_qkv_b = (size_t)M * (size_t)qkv_w * 2;
        if (w_qkv_b + y_qkv_b <= E->ws_bytes) {
            BF16* w_qkv = (BF16*)E->ws;
            BF16* y_qkv = (BF16*)((char*)E->ws + w_qkv_b);
            const size_t b_qa = (size_t)K31_QLORA * K31_H * 2, b_kva = (size_t)576 * K31_H * 2;
            const size_t b_wk = (size_t)wk_w * K31_H * 2, b_wp = (size_t)wp_w * K31_H * 2;
            CU(cudaMemcpyAsync(w_qkv, l->qa, b_qa, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpyAsync((char*)w_qkv + b_qa, l->kva, b_kva, cudaMemcpyDeviceToDevice, E->s));
            if (wk_w) CU(cudaMemcpyAsync((char*)w_qkv + b_qa + b_kva, l->ix_wk, b_wk, cudaMemcpyDeviceToDevice, E->s));
            if (wp_w) CU(cudaMemcpyAsync((char*)w_qkv + b_qa + b_kva + b_wk, l->ix_wp, b_wp, cudaMemcpyDeviceToDevice, E->s));
            CK(gemm(E, E->xn, M, K31_H, w_qkv, qkv_w, y_qkv, 0));
            CK(tp4_split4_var_bf16(y_qkv, M, K31_QLORA, 576, wk_w, wp_w,
                                   E->qa, E->kva, wk_w ? E->ix_a : nullptr, wp_w ? E->ix_gates : nullptr, E->s));
            CK(k31_rmsnorm(E->qa, l->qa_norm, M, K31_QLORA, 1e-5f, E->qa_n, E->s));
            fused_ix_wk = (wk_w > 0);
            fused_ix_wp = (wp_w > 0);
        } else {
            CK(lin(E, E->xn, M, K31_H, l->qa, &l->nq[NQ_QA], K31_QLORA, E->qa, 0));
            CK(k31_rmsnorm(E->qa, l->qa_norm, M, K31_QLORA, 1e-5f, E->qa_n, E->s));
            CK(lin(E, E->xn, M, K31_H, l->kva, &l->nq[NQ_KVA], 576, E->kva, 0));
        }
    } else {
        // (lin: the GEMM on l->qa / l->kva as before; with K31_BF16_P12 on the wave's unpacked copy: the same bits)
        CK(lin(E, E->xn, M, K31_H, l->qa, &l->nq[NQ_QA], K31_QLORA, E->qa, 0));
        // q_a / kv_a latent norms use the config's rms_norm_eps 1e-5 (SGLang), not the
        // HF class default 1e-6 this engine had (all 7 sites: lines with qa_norm / kva_norm)
        CK(k31_rmsnorm(E->qa, l->qa_norm, M, K31_QLORA, 1e-5f, E->qa_n, E->s));
        CK(lin(E, E->xn, M, K31_H, l->kva, &l->nq[NQ_KVA], 576, E->kva, 0));
    }
    // asynchronous wave with shared selections: their gather travels under the q_b and gate projections (moved below)
    const int asel = E->async_c >= 0 && !E->mla_expanded && E->long_ctx && E->pos + M > 2048 && ix_shared(E, M) && E->dcp == 1;
    if (!asel) CK(lin(E, E->qa_n, M, K31_QLORA, l->qb, &l->nq[NQ_QB], K31_HEADS_R * K31_QHD, E->qm, 0));
    if (E->mb_n) {      // batched decode (fwd.h mb_*): the indexer path for every row, each over its own cache
        CK(k31_mla_cache_append(E->kva, M, l->kva_norm, 1e-5f, E->d_zero, E->dlat_tmp, M, E->s));      // normed latents
        PM(P_IXKEY);
        CK(k31_dsa_key_proj(&l->dsa, E->xn, K31_H, M, E->ix_a, E->ix_gates, E->s));                // keys + gates
        PM(P_MATT);
        if (E->dcp > 1) CK(mla_sparse_dcp(E, L, M)); else CK(mb_attn_d1(E, L, M));
        CK(mla_out(E, L, M, 0));
        if (is_tp4(E) && l->h1 && !E->mla_expanded) {
            // TP4 dual-half batched decode: caches and DSA selections are already populated by Half-0 above.
            k31_layer_h1* h = l->h1;
            PM(P_QKV);
            CK(lin(E, E->qa_n, M, K31_QLORA, h->qb, &h->nq[NQ_QB], K31_HEADS_R * K31_QHD, E->qm, 0));
            PM(P_MATT);
            if (E->dcp > 1) {
                CK(mla_sparse_dcp_h1(E, L, M, E->qm));
            } else {
                for (int bk = 0; bk < E->mb_c; bk++) {
                    const int r = E->mb_r0[bk], T = E->mb_T[bk];
                    CK(mb_table(E, bk));
                    k31_mla_idx_args a; memset(&a, 0, sizeof a);
                    a.q = E->qm + (size_t)r * K31_HEADS_R * K31_QHD; a.q_ld = K31_HEADS_R * K31_QHD;
                    a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = h->kvb;
                    a.out = E->att + (size_t)r * K31_A_R; a.out_ld = K31_A_R;
                    a.sel = E->ix_sel + (size_t)r * K31_DSA_TOPK; a.sel_ld = K31_DSA_TOPK;
                    a.count = E->ix_count + r;
                    CK(k31_mla_decode_absorbed_idx(&a, T, E->ws, E->s));
                }
            }
            PM(P_QKV);
            CK(lin(E, E->xn, M, K31_H, h->mg, &h->nq[NQ_MG], K31_A_R, E->gproj, 0));
            CK(k31_mul_sigmoid(E->att, K31_A_R, E->gproj, K31_A_R, M, K31_A_R, E->gated, K31_A_R, E->s));
            PM(P_OPROJ);
            if (ps16_step(E, M)) {
                CK(lin(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_bf2, 0));
                CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
            } else {
                CK(lin(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_h2, 1));
                CK(tp4_add_f32(E->part_h, E->part_h2, (size_t)M * K31_H, E->s));
            }
        }
        return 0;
    }
    if (!E->mla_expanded) {
        // latent cache: append the M new rows at d_pos; decode/verify attends absorbed over the cache, prefill expands
        // kv_b of all cached latents and runs the tensor-core kernel on the strided operands
        if (E->dep) CU(cudaStreamWaitEvent(E->s, *E->dep, 0));  // the previous chunks' cache rows of this layer
        if (E->dcp > 1 || E->pool || g_mlat12.on) {      // DCP / pool / mlat12: the normed rows into scratch, then the owned ones into the local cache (+ the dense region)
            BF16* lt = (M <= 16 && E->mlat_step[L]) ? E->mlat_step[L] : E->dlat_tmp;
            CK(k31_mla_cache_append(E->kva, M, l->kva_norm, 1e-5f, E->d_zero, lt, M, E->s));
            if (E->pool) CK(hk_dcp_scatter_rows_pm(lt, M, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->pmap, E->perr, E->pool_np, (const int*)0, E->s));
            else CK(hk_dcp_scatter_rows(lt, M, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->s));
        } else CK(k31_mla_cache_append(E->kva, M, l->kva_norm, 1e-5f, E->d_pos, E->mlat[L], E->Cmax, E->s));
        // long context: the index key of every token is stored from position 0 (dense rows' keys are needed later)
        int sparse = E->long_ctx && E->pos + M > 2048;
        if (E->long_ctx) {
            PM(P_IXKEY);
            if (M <= 16) {
                if (E->dcp > 1) CK(k31_dsa_key_append_dcp(&l->dsa, E->xn, K31_H, M, E->ixk[L], E->d_pos, E->Cmax, E->dcp, E->dcp_j, E->ix_gates, E->ws, E->d_sync2, E->s));
                else CK(k31_dsa_key_append(&l->dsa, E->xn, K31_H, M, E->ixk[L], E->d_pos, E->Cmax, E->ix_gates, E->ws, E->d_sync2, E->s));
                // Save raw wk.x rows (written at ws + DSA_WS_A = 0 by dsa_key_kernel) for SpecTree branch compaction
                if (E->ixk_step[L]) CU(cudaMemcpyAsync(E->ixk_step[L], E->ws, (size_t)M * K31_DSA_HD * 2, cudaMemcpyDeviceToDevice, E->s));
            } else {
                if (!fused_ix_wk) CK(gemm(E, E->xn, M, K31_H, l->ix_wk, K31_DSA_HD, E->ix_a, 0));
                if (E->dcp > 1) CK(k31_dsa_key_store_dcp(&l->dsa, E->ix_a, K31_DSA_HD, M, E->ixk[L], E->d_pos, E->Cmax, E->dcp, E->dcp_j, E->s));
                else CK(k31_dsa_key_store(&l->dsa, E->ix_a, K31_DSA_HD, M, E->ixk[L], E->d_pos, E->Cmax, E->s));
            }
        }
        if (E->zs) CU(cudaEventRecord(E->ev_state, E->s));
        PM(P_MATT);
        if (sparse && E->dcp > 1) {
            if (is_tp4(E) && l->h1 && M <= 16) {
                int did_dec_dual = 0;
                CK(mla_sparse_dcp_decode_dual_tp4(E, L, M, &did_dec_dual));
                if (did_dec_dual) return 0;
            }
            CK(mla_sparse_dcp(E, L, M, fused_ix_wp));
            if (E->dcp_pend) return 0;      // asynchronous wave: steps 2..4 later (as_dcp_part ends with mla_out)
        } else if (sparse) {
            // DSA: per query row the top-2048 of the index scores of its visible positions, attention over those only
            k31_mla_idx_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = l->kvb;
            a.out = E->att; a.out_ld = K31_A_R; a.sel = E->ix_sel; a.sel_ld = K31_DSA_TOPK; a.count = E->ix_count;
            PM(P_IXSEL);
            if (M <= 16) {
                CK(fwd_dsa_query(E, l, L, M));
                CK(k31_dsa_select_tree(E->ix_qbuf, M, E->ixk[L], E->d_pos, E->Cmax, E->d_tree, E->ix_sel, E->ix_count, E->ws, E->s));
                PM(P_MATT);
                CK(k31_mla_decode_absorbed_idx(&a, M, E->ws, E->s));
            } else if (ix_shared(E, M)) {
                // Shared selection: the indexer weights, the inputs and the key caches are the same bits on every rank,
                // so a row's top-2048 is too. Rank r scores and selects only the 16-row groups [r cg, (r + 1) cg) and
                // the selections are gathered (8 KB a row) instead of being computed 8 times. Rank slots are
                // consecutive row blocks, so the gather lands directly in ix_sel (padding only behind the last row).
                const int W = E->c->world, G = (M + 15) / 16, cg = (G + W - 1) / W;
                const int g0 = E->m->rank * cg, g1 = g0 + cg < G ? g0 + cg : G;
                const int r0 = g0 * 16, nr = g1 > g0 ? (g1 * 16 < M ? g1 * 16 : M) - r0 : 0;
                // The queries are made for ALL rows with the same GEMMs as the unshared path (cuBLAS bits depend on the row
                // count, and a query that differs in its last bit can move a selection near the 2048-th score); only the
                // scoring + selection, which is the expensive part, is done for the own groups. So the gathered selections
                // are bit for bit what every rank would have computed itself.
                CK(gemm_ix_wq(E, l, M));
                if (!fused_ix_wp) CK(gemm(E, E->xn, M, K31_H, l->ix_wp, K31_DSA_HEADS, E->ix_gates, 0));
                CK(k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s));
                if (nr > 0) {
                    for (int j = 0; j * 16 < nr; j++) {
                        int rows = nr - j * 16 < 16 ? nr - j * 16 : 16;
                        CK(k31_dsa_select((const char*)E->ix_qbuf + (size_t)(r0 + j * 16) * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g0 + j, E->Cmax,
                                          E->ix_selr + (size_t)j * 16 * K31_DSA_TOPK, E->ix_count + j * 16, E->ws, E->s));
                    }
                }
                if (asel) {
                    const int slot = AS_S(E->async_c);
                    const size_t sb = (size_t)cg * 16 * K31_DSA_TOPK * 4;
                    if (k31_roce_post_bcast(E->c->roce, slot, E->ix_selr, sb, E->s)) return -1;
                    PM(P_QKV);
                    CK(lin(E, E->qa_n, M, K31_QLORA, l->qb, &l->nq[NQ_QB], K31_HEADS_R * K31_QHD, E->qm, 0));
                    CK(lin(E, E->xn, M, K31_H, l->mg, &l->nq[NQ_MG], K31_A_R, E->gproj, 0));
                    PM(P_IXSEL);
                    if (k31_roce_take_gather(E->c->roce, slot, 0, k31_roce_async_send_ptr(E->c->roce, slot), E->ix_sel, sb, E->s)) return -1;
                } else {
                    cudaStream_t cs = cbeg(E);
                    CK(comm_allgather(E->c, E->ix_selr, E->ix_sel, (size_t)cg * 16 * K31_DSA_TOPK * 4, cs));
                    cend(E);
                }
                a.count = E->ix_c2048;
                PM(P_MATT);
                CK(k31_mla_prefill_absorbed_idx(&a, M, E->ws, E->s));
            } else {      // prefill chunk beyond position 2048 (eng_forward splits chunks at 2048)
                CK(gemm_ix_wq(E, l, M));
                if (!fused_ix_wp) CK(gemm(E, E->xn, M, K31_H, l->ix_wp, K31_DSA_HEADS, E->ix_gates, 0));
                CK(k31_dsa_query_quant(E->ix_u, K31_DSA_HEADS * K31_DSA_HD, E->ix_gates, K31_DSA_HEADS, M, E->ix_qbuf, E->s));
                static int ixdbg = -1; if (ixdbg < 0) ixdbg = getenv("K31_IX_DEBUG") ? 1 : 0;
                if (ixdbg) {      // debug: synchronize around every call of the sparse prefill path
                    cudaError_t e0 = cudaStreamSynchronize(E->s);
                    int pg[4] = {-1, -1, -1, -1}; cudaMemcpy(pg, E->d_posg, 4 * (M >= 64 ? 4 : 1), cudaMemcpyDeviceToHost);
                    fprintf(stderr, "[rank %d] IXDBG L%d pos %d M %d Mmax %d before select: %s; d_posg %d %d %d %d; ws %zu (dsa needs %zu) Cmax %d\n",
                            E->m->rank, L, E->pos, M, E->Mmax, cudaGetErrorString(e0), pg[0], pg[1], pg[2], pg[3], E->ws_bytes,
                            k31_dsa_workspace_bytes(16, E->Cmax), E->Cmax);
                }
                for (int g = 0; g * 16 < M; g++) {      // selection in 16-row groups (positions in d_posg, see step_begin)
                    int rows = M - g * 16 < 16 ? M - g * 16 : 16;
                    if (ixdbg && E->m->rank == 0 && getenv("K31_IX_DUMP")) {      // K31_IX_DUMP=L:g -> the inputs of that select call
                        int dl = -1, dg = -1; sscanf(getenv("K31_IX_DUMP"), "%d:%d", &dl, &dg);
                        if (dl == L && dg == g) {
                            const char* dd = getenv("K31_IX_DUMP_DIR") ? getenv("K31_IX_DUMP_DIR") : "/w/k31out_long";
                            size_t cb = k31_dsa_cache_bytes(E->Cmax), qb = (size_t)rows * K31_DSA_Q_BYTES;
                            std::vector<uint8_t> hc(cb), hq(qb); int hp = -1;
                            CU(cudaStreamSynchronize(E->s));
                            CU(cudaMemcpy(hc.data(), E->ixk[L], cb, cudaMemcpyDeviceToHost));
                            CU(cudaMemcpy(hq.data(), (const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, qb, cudaMemcpyDeviceToHost));
                            CU(cudaMemcpy(&hp, E->d_posg + g, 4, cudaMemcpyDeviceToHost));
                            char fn[512]; snprintf(fn, sizeof fn, "%s/ixdump_L%d_g%d.bin", dd, L, g);
                            FILE* f = fopen(fn, "wb");
                            if (f) {
                                int hdr[4] = {E->Cmax, hp, rows, (int)cb};
                                fwrite(hdr, 4, 4, f); fwrite(hq.data(), 1, qb, f); fwrite(hc.data(), 1, cb, f); fclose(f);
                            }
                            fprintf(stderr, "[rank 0] IXDBG dumped %s (Cmax %d pos %d rows %d cache %zu bytes)\n", fn, E->Cmax, hp, rows, cb);
                        }
                    }
                    CK(k31_dsa_select((const char*)E->ix_qbuf + (size_t)g * 16 * K31_DSA_Q_BYTES, rows, E->ixk[L], E->d_posg + g, E->Cmax,
                                      E->ix_sel + (size_t)g * 16 * K31_DSA_TOPK, E->ix_count + g * 16, E->ws, E->s));
                    if (ixdbg) {
                        cudaError_t e1 = cudaStreamSynchronize(E->s);
                        if (e1 != cudaSuccess || g == 0) fprintf(stderr, "[rank %d] IXDBG L%d select group %d rows %d: %s\n", E->m->rank, L, g, rows, cudaGetErrorString(e1));
                        if (e1 != cudaSuccess) return -1;
                    }
                }
                if (ixdbg) {
                    int cnt[2] = {-1, -1}; cudaMemcpy(cnt, E->ix_count, 8, cudaMemcpyDeviceToHost);
                    fprintf(stderr, "[rank %d] IXDBG L%d selects done, count[0..1] %d %d\n", E->m->rank, L, cnt[0], cnt[1]);
                }
                PM(P_MATT);
                CK(k31_mla_prefill_absorbed_idx(&a, M, E->ws, E->s));
            }
        } else if (M <= 16) {
            k31_mla_dec_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.lat = E->mden[L] ? E->mden[L] : E->mlat[L]; a.kvb_w = l->kvb; a.out = E->att; a.out_ld = K31_A_R;
            a.d_pos = E->d_pos; a.Cmax = E->Cdense;     // capacity of the dense kernel (its grid), not of the cache
            CK(k31_mla_decode_absorbed_tree(&a, M, E->d_tree, E->ws, E->s));
        } else {
            int C = E->pos + M;
            if (C > E->Cdense) { fprintf(stderr, "[rank %d] %d positions exceed the dense attention limit %d\n", E->m->rank, C, E->Cdense); return -1; }
            BF16* ld_ = E->mden[L] ? E->mden[L] : E->mlat[L];      // DCP / pool / mlat12: the dense region whole
            CK(gemm_ld(E, ld_, 576, C, 512, l->kvb, K31_HEADS_R * 256, E->kvx, K31_HEADS_R * 256));
            k31_mla_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.q_hs = K31_QHD;
            a.kn = E->kvx; a.kn_ld = K31_HEADS_R * 256; a.kn_hs = 256;
            a.kt = ld_ + 512; a.kt_ld = 576; a.kt_hs = 0;
            a.v = E->kvx + 128; a.v_ld = K31_HEADS_R * 256; a.v_hs = 256;
            a.out = E->att; a.out_ld = K31_A_R;
            CK(k31_mla_attention_ex(&a, M, C, E->ws, E->s));
        }
    } else {
    CU(cudaMemcpy2DAsync(E->lat_in, 512 * 2, E->kva, 576 * 2, 512 * 2, M, cudaMemcpyDeviceToDevice, E->s));
    CK(k31_rmsnorm(E->lat_in, l->kva_norm, M, 512, 1e-5f, E->lat_n, E->s));
    CK(gemm(E, E->lat_n, M, 512, l->kvb, K31_HEADS_R * 256, E->kv, 0));
    BF16* Kp = E->Kc[L] + (size_t)E->pos * K31_HEADS_R * K31_QHD;
    BF16* Vp = E->Vc[L] + (size_t)E->pos * K31_HEADS_R * K31_VHD;
    CK(hk_mla_split(E->kv, E->kva, M, Kp, Vp, E->s));
    PM(P_MATT);
    CK(k31_mla_attention(M, E->pos + M, E->qm, E->Kc[L], E->Vc[L], E->att, E->ws, E->s));
    }   // expanded mode
    CK(mla_out(E, L, M, asel));
    if (is_tp4(E) && l->h1 && !E->mla_expanded) {
        // TP4 dual-half MLA: replicated q_a, kv_a, mlat cache, ixk & dsa selections already computed once above!
        // Run heads 12..23 (h1) over the same latent cache + selections and accumulate into part_h / part_bf.
        k31_layer_h1* h = l->h1;
        const int sparse = E->long_ctx && E->pos + M > 2048;
        PM(P_QKV);
        CK(lin(E, E->qa_n, M, K31_QLORA, h->qb, &h->nq[NQ_QB], K31_HEADS_R * K31_QHD, E->qm, 0));
        PM(P_MATT);
        if (sparse && E->dcp > 1) {
            CK(mla_sparse_dcp_h1(E, L, M, E->qm));
        } else if (sparse) {
            k31_mla_idx_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.lat = E->mlat[L]; a.Ccap = E->Cmax; a.kvb_w = h->kvb;
            a.out = E->att; a.out_ld = K31_A_R; a.sel = E->ix_sel; a.sel_ld = K31_DSA_TOPK;
            a.count = (M > 16 && ix_shared(E, M)) ? E->ix_c2048 : E->ix_count;
            if (M <= 16) CK(k31_mla_decode_absorbed_idx(&a, M, E->ws, E->s));
            else CK(k31_mla_prefill_absorbed_idx(&a, M, E->ws, E->s));
        } else if (M <= 16) {
            k31_mla_dec_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.lat = E->mden[L] ? E->mden[L] : E->mlat[L];
            a.kvb_w = h->kvb; a.out = E->att; a.out_ld = K31_A_R; a.d_pos = E->d_pos; a.Cmax = E->Cdense;
            CK(k31_mla_decode_absorbed_tree(&a, M, E->d_tree, E->ws, E->s));
        } else {
            int C = E->pos + M;
            BF16* ld_ = E->mden[L] ? E->mden[L] : E->mlat[L];
            CK(gemm_ld(E, ld_, 576, C, 512, h->kvb, K31_HEADS_R * 256, E->kvx, K31_HEADS_R * 256));
            k31_mla_args a;
            a.q = E->qm; a.q_ld = K31_HEADS_R * K31_QHD; a.q_hs = K31_QHD;
            a.kn = E->kvx; a.kn_ld = K31_HEADS_R * 256; a.kn_hs = 256;
            a.kt = ld_ + 512; a.kt_ld = 576; a.kt_hs = 0;
            a.v = E->kvx + 128; a.v_ld = K31_HEADS_R * 256; a.v_hs = 256;
            a.out = E->att; a.out_ld = K31_A_R;
            CK(k31_mla_attention_ex(&a, M, C, E->ws, E->s));
        }
        PM(P_QKV);
        CK(lin(E, E->xn, M, K31_H, h->mg, &h->nq[NQ_MG], K31_A_R, E->gproj, 0));
        CK(k31_mul_sigmoid(E->att, K31_A_R, E->gproj, K31_A_R, M, K31_A_R, E->gated, K31_A_R, E->s));
        PM(P_OPROJ);
        if (ps16_step(E, M)) {
            CK(lin(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_bf2, 0));
            CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
        } else {
            CK(lin_add_f32(E, E->gated, M, K31_A_R, h->mo, &h->nq[NQ_MO], K31_H, E->part_h, E->part_h2));
        }
    }
    return 0;                                  // result: part_h (fp32 partial sums of this rank); the caller reduces
}

static int dense_front(k31_engine* E, int L, int M) {
    if (g_tp4_zc.pp_xn_inflight == 2) {
        g_tp4_zc.pp_xn_inflight = 0;
        CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[7], 0));
    }
    k31_layer* l = &E->m->L[L];
    PM(P_DENSE);
    if (is_tp4(E) && l->h1 && M > 64 && ps16_step(E, M)) {
        k31_layer_h1* h = l->h1;
        const k31_exl3_mat* gu0[2] = {&l->nq[NQ_DG], &l->nq[NQ_DU]};
        const k31_exl3_mat* gu1[2] = {&h->nq[NQ_DG], &h->nq[NQ_DU]};
        if (can_fold_ws(E, M, gu0, 2) && can_fold_ws(E, M, gu1, 2) &&
            can_fold_ws(E, M, &gu0[0], 1) && h->nq[NQ_DD].trellis && l->nq[NQ_DD].trellis &&
            (size_t)M * 8448 * 2 <= (size_t)E->Mmax * K31_H * 4) {
            BF16* gu_buf = (BF16*)E->part_h; // E->part_h [Mmax, 7168] fp32 (58.7 MB) is unused in ps16_step!
            CK(lin_fold_ws(E, gu0, 2, E->xn, K31_H, M, gu_buf, 8448, 1));
            CK(k31_situ(gu_buf, gu_buf + 4224, M, 4224, 8448, E->sa, E->s));
            CK(lin_fold_ws_beta(E, &l->nq[NQ_DD], E->sa, 4224, M, E->part_bf, K31_H, 1, 0.0f));
            CK(lin_fold_ws(E, gu1, 2, E->xn, K31_H, M, gu_buf, 8448, 1));
            CK(k31_situ(gu_buf, gu_buf + 4224, M, 4224, 8448, E->sa, E->s));
            CK(lin_fold_ws_beta(E, &h->nq[NQ_DD], E->sa, 4224, M, E->part_bf, K31_H, 1, 1.0f));
            return 0;
        }
    }
    if (M <= 64 && l->nq[NQ_DG].trellis && l->nq[NQ_DU].trellis) {
        CK(k31_exl3_gateup_situ(&l->nq[NQ_DG], &l->nq[NQ_DU], E->xn, M, E->sa, E->s));     // gate, up and SiTU fused
    } else {
        int did_gu = 0;
        if (tp8_fast_on() && !is_tp4(E) && M > 64) {
            const k31_exl3_mat* gu0[2] = {&l->nq[NQ_DG], &l->nq[NQ_DU]};
            const size_t y_gu_b = (size_t)M * 8448 * 2;
            const size_t y_gu_al = ws_al256(y_gu_b);
            const int gi = prep_group(E, &l->nq[NQ_DG], 2);
            if (gi >= 0) {
                const k31_engine* P = E->prep;
                const size_t fws = k31_exl3_fold_workspace_bytes(&P->prep_tab[gi].f, M, 1);
                if (y_gu_al + fws <= E->ws_bytes) {
                    BF16* gu_buf = (BF16*)E->ws;
                    void* sub_ws = fws ? (char*)E->ws + y_gu_al : 0;
                    CK(k31_exl3_fold_apply(&P->prep_tab[gi].f, P->prep_tab[gi].what, E->xn, K31_H, M,
                                           gu_buf, 8448, 1, sub_ws, (void*)E->cb, E->s));
                    CK(k31_situ(gu_buf, gu_buf + 4224, M, 4224, 8448, E->sa, E->s));
                    did_gu = 1;
                }
            } else if (!E->prep && can_fold_ws_extra(E, M, gu0, 2, y_gu_b)) {
                const size_t fold_b = ws_al256(k31_exl3_fold_bytes(gu0, 2));
                BF16* gu_buf = (BF16*)((char*)E->ws + fold_b);
                CK(lin_fold_ws(E, gu0, 2, E->xn, K31_H, M, gu_buf, 8448, 1));
                CK(k31_situ(gu_buf, gu_buf + 4224, M, 4224, 8448, E->sa, E->s));
                did_gu = 1;
            }
        }
        if (!did_gu) {
            CK(lin(E, E->xn, M, K31_H, l->mlp_gate, &l->nq[NQ_DG], 4224, E->sg, 0));
            CK(lin(E, E->xn, M, K31_H, l->mlp_up, &l->nq[NQ_DU], 4224, E->su, 0));
            CK(k31_situ(E->sg, E->su, M, 4224, 4224, E->sa, E->s));
        }
    }
    if (ps16_step(E, M)) CK(lin(E, E->sa, M, 4224, l->mlp_down, &l->nq[NQ_DD], K31_H, E->part_bf, 0));
    else CK(lin(E, E->sa, M, 4224, l->mlp_down, &l->nq[NQ_DD], K31_H, E->part_h, 1));
    if (is_tp4(E) && l->h1) {
        k31_layer_h1* h = l->h1;
        if (M <= 64 && h->nq[NQ_DG].trellis && h->nq[NQ_DU].trellis) {
            CK(k31_exl3_gateup_situ(&h->nq[NQ_DG], &h->nq[NQ_DU], E->xn, M, E->sa, E->s));
        } else {
            CK(lin(E, E->xn, M, K31_H, h->mlp_gate, &h->nq[NQ_DG], 4224, E->sg, 0));
            CK(lin(E, E->xn, M, K31_H, h->mlp_up, &h->nq[NQ_DU], 4224, E->su, 0));
            CK(k31_situ(E->sg, E->su, M, 4224, 4224, E->sa, E->s));
        }
        if (ps16_step(E, M)) {
            CK(lin(E, E->sa, M, 4224, h->mlp_down, &h->nq[NQ_DD], K31_H, E->part_bf2, 0));
            CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
        } else {
            CK(lin_add_f32(E, E->sa, M, 4224, h->mlp_down, &h->nq[NQ_DD], K31_H, E->part_h, E->part_h2));
        }
    }
    return 0;                                  // part_h: fp32 partial sums; the caller reduces (prefix += bf16(mlp out))
}

// routed experts with the grouping on the host (K31_MOE_DEV=0; needs a host sync, so no CUDA graph)
static int moe_experts_host(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    PM(P_HOSTROUTE);
    double th0 = E->prof_on ? now_ms() : 0;
    // group the (row, expert) pairs by expert on the host
    std::vector<int32_t> idx((size_t)M * K31_TOPK); std::vector<float> wt((size_t)M * K31_TOPK);
    CU(cudaMemcpyAsync(&idx[0], E->ridx, idx.size() * 4, cudaMemcpyDeviceToHost, E->s));
    CU(cudaMemcpyAsync(&wt[0], E->rw, wt.size() * 4, cudaMemcpyDeviceToHost, E->s));
    CU(cudaStreamSynchronize(E->s));
    std::vector<int> cnt(K31_E + 1, 0);
    for (size_t i = 0; i < idx.size(); i++) cnt[idx[i] + 1]++;
    for (int e = 0; e < K31_E; e++) cnt[e + 1] += cnt[e];
    std::vector<int32_t> rows(idx.size()), inv(idx.size()); std::vector<float> rw(idx.size()); std::vector<int> fill(cnt.begin(), cnt.end() - 1);
    for (size_t i = 0; i < idx.size(); i++) { int e = idx[i]; rows[fill[e]] = (int32_t)(i / K31_TOPK); rw[fill[e]] = wt[i]; inv[i] = fill[e]; fill[e]++; }
    CU(cudaMemcpyAsync(E->erows, &rows[0], rows.size() * 4, cudaMemcpyHostToDevice, E->s));
    CU(cudaMemcpyAsync(E->ewts, &rw[0], rw.size() * 4, cudaMemcpyHostToDevice, E->s));
    CU(cudaMemcpyAsync(E->einv, &inv[0], inv.size() * 4, cudaMemcpyHostToDevice, E->s));
    if (E->prof_on) E->prof_host_ms += now_ms() - th0;
    PM(P_EXPERTS);
    CU(cudaMemsetAsync(E->y32, 0, (size_t)M * K31_D * 4, E->s));
    int total = (int)idx.size();
    if (E->moe_batch && M <= 16 && total <= E->Mmax) {
        // decode / verify: every expert has <= M <= 16 rows -> 2 batched EXL3 launches (w1 + w3, then w2)
        CK(hk_gather_rows(E->lat, E->erows, total, K31_D, E->xe, E->s));     // rows grouped by expert (offset cnt[e])
        std::vector<k31_exl3_item> it13, it2;
        for (int e = 0; e < K31_E; e++) {
            int n = cnt[e + 1] - cnt[e];
            if (!n) continue;
            const k31_exl3_mat* x = &l->experts[e * 3];
            k31_exl3_item a;
            a.trellis = x[0].trellis; a.suh = x[0].suh; a.svh = x[0].svh; a.x = E->xe + (size_t)cnt[e] * K31_D;
            a.y = E->g1 + (size_t)cnt[e] * K31_I_R; a.m = n; it13.push_back(a);
            a.trellis = x[2].trellis; a.suh = x[2].suh; a.svh = x[2].svh; a.y = E->g3 + (size_t)cnt[e] * K31_I_R; it13.push_back(a);
            a.trellis = x[1].trellis; a.suh = x[1].suh; a.svh = x[1].svh; a.x = E->ae + (size_t)cnt[e] * K31_I_R;
            a.y = E->pe + (size_t)cnt[e] * K31_D; it2.push_back(a);
        }
        CK(k31_exl3_linear_batch(&it13[0], (int)it13.size(), K31_D, K31_I_R, l->experts[0].K, E->s));
        CK(hk_f32_to_bf16(E->g1, E->g1b, (int64_t)total * K31_I_R, E->s));
        CK(hk_f32_to_bf16(E->g3, E->g3b, (int64_t)total * K31_I_R, E->s));
        CK(k31_situ(E->g1b, E->g3b, total, K31_I_R, K31_I_R, E->ae, E->s));
        CK(k31_exl3_linear_batch(&it2[0], (int)it2.size(), K31_I_R, K31_D, l->experts[1].K, E->s));
        // all 16 slots of a row land on the same y row: combine per row in slot order (scatter_add_w would race)
        CK(hk_combine_slots(E->pe, E->einv, E->rw, M, K31_TOPK, K31_D, E->y32, E->s));
    } else {
        for (int e = 0; e < K31_E; e++) {
            int n = cnt[e + 1] - cnt[e];
            if (!n) continue;
            const int32_t* er = E->erows + cnt[e]; const float* ew = E->ewts + cnt[e];
            k31_exl3_mat* x = &l->experts[e * 3];
            CK(hk_gather_rows(E->lat, er, n, K31_D, E->xe, E->s));
            CK(k31_exl3_linear(&x[0], E->xe, n, E->g1, E->ws, E->s));         // w1 (gate)
            CK(k31_exl3_linear(&x[2], E->xe, n, E->g3, E->ws, E->s));         // w3 (up)
            CK(hk_f32_to_bf16(E->g1, E->g1b, (int64_t)n * K31_I_R, E->s));
            CK(hk_f32_to_bf16(E->g3, E->g3b, (int64_t)n * K31_I_R, E->s));
            CK(k31_situ(E->g1b, E->g3b, n, K31_I_R, K31_I_R, E->ae, E->s));
            CK(k31_exl3_linear(&x[1], E->ae, n, E->pe, E->ws, E->s));         // w2 (down), partial over this rank's 384
            CK(hk_scatter_add_w(E->pe, er, ew, n, K31_D, E->y32, E->s));
        }
    }
    return 0;
}

// The MoE MLP as compute segments separated by collectives (the decode step merges the collectives with RoCE: 4 per
// layer with the attention one; the prefill reduces the wire bytes with reduce-scatter + bf16 all-gather):
//   front   : router logits, latent-down slice, shared experts -> part_h (all read xn only)
//   [gather router + latent; non-merged: reduce the shared partials -> part_bf]
//   experts : top-k and the routed experts on the gathered latent -> y32
//   [reduce routed partials -> ybf (merged: with the shared partials -> part_bf, one collective)]
//   up      : latent norm + up projection -> up_r
//   [gather up; residual prefix = bf16(prefix + bf16(up + shared))]
static int moe_shared(k31_engine* E, int L, int M) {       // shared experts -> part_h (fp32 partials); reads xn only
    k31_layer* l = &E->m->L[L];
    PM(P_SHARED);                               // 768 of 6144 per rank, down is input-column sharded
    if (is_tp4(E) && l->h1 && M > 64) {
        if (g_tp4_zc.sh_prefolded == L && ps16_step(E, M)) {
            g_tp4_zc.sh_prefolded = -1;
            CK(k31_exl3_fold_apply(&g_tp4_zc.f_sh_gu4, g_tp4_zc.wf_sh_gu4, E->xn, K31_H, M, E->sg, 3072, 1, 0, (void*)E->cb, E->s));
            CK(k31_situ(E->sg, E->sg + 1536, M, 1536, 3072, E->sa, E->s));
            CK(k31_exl3_fold_apply(&g_tp4_zc.f_sh_sd01, g_tp4_zc.wf_sh_sd01, E->sa, 1536, M, E->part_bf, K31_H, 1, 0, (void*)E->cb, E->s));
            return 0;
        }
        g_tp4_zc.sh_prefolded = -1;
        k31_layer_h1* h = l->h1;
        const k31_exl3_mat* gu4[4] = {&l->nq[NQ_SG], &h->nq[NQ_SG], &l->nq[NQ_SU], &h->nq[NQ_SU]};
        if (can_fold_ws(E, M, gu4, 4) && can_fold_vstack2_ws(E, M, &l->nq[NQ_SD], &h->nq[NQ_SD])) {
            // 4-way wide fold [sg0, sg1, su0, su1] -> 1 GEMM into E->sg [M, 3072] -> 1 SiTU -> 1 stacked [sd0; sd1] GEMM!
            CK(lin_fold_ws(E, gu4, 4, E->xn, K31_H, M, E->sg, 3072, 1));
            CK(k31_situ(E->sg, E->sg + 1536, M, 1536, 3072, E->sa, E->s));
            if (ps16_step(E, M)) CK(lin_fold_vstack2_ws(E, &l->nq[NQ_SD], &h->nq[NQ_SD], E->sa, 1536, M, E->part_bf, K31_H, 1));
            else                 CK(lin_fold_vstack2_ws(E, &l->nq[NQ_SD], &h->nq[NQ_SD], E->sa, 1536, M, E->part_h,  K31_H, 0));
            return 0;
        }
    }
    const int gi = M > 64 && E->sgu ? prep_group(E, &l->nq[NQ_SG], 2) : -1;
    const k31_exl3_mat* gu0[2] = {&l->nq[NQ_SG], &l->nq[NQ_SU]};
    if (M <= 64 && l->nq[NQ_SG].trellis && l->nq[NQ_SU].trellis) {
        CK(k31_exl3_gateup_situ(&l->nq[NQ_SG], &l->nq[NQ_SU], E->xn, M, E->sa, E->s));     // gate, up and SiTU fused
    } else if (gi >= 0) {      // gate | up folded as one matrix: one GEMM [M][1536], SiTU reads both halves
        const k31_engine* P = E->prep;
        CK(k31_exl3_fold_apply(&P->prep_tab[gi].f, P->prep_tab[gi].what, E->xn, K31_H, M, E->sgu, 1536, 1, E->ws, (void*)E->cb, E->s));
        CK(k31_situ(E->sgu, E->sgu + 768, M, 768, 1536, E->sa, E->s));
    } else if (E->sgu && can_fold_ws(E, M, gu0, 2)) {
        CK(lin_fold_ws(E, gu0, 2, E->xn, K31_H, M, E->sgu, 1536, 1));
        CK(k31_situ(E->sgu, E->sgu + 768, M, 768, 1536, E->sa, E->s));
    } else {
        CK(lin(E, E->xn, M, K31_H, l->sh_gate, &l->nq[NQ_SG], 768, E->sg, 0));
        CK(lin(E, E->xn, M, K31_H, l->sh_up, &l->nq[NQ_SU], 768, E->su, 0));
        CK(k31_situ(E->sg, E->su, M, 768, 768, E->sa, E->s));
    }
    if (ps16_step(E, M)) CK(lin(E, E->sa, M, 768, l->sh_down, &l->nq[NQ_SD], K31_H, E->part_bf, 0));
    else CK(lin(E, E->sa, M, 768, l->sh_down, &l->nq[NQ_SD], K31_H, E->part_h, 1));
    if (is_tp4(E) && l->h1) {
        k31_layer_h1* h = l->h1;
        const k31_exl3_mat* gu1[2] = {&h->nq[NQ_SG], &h->nq[NQ_SU]};
        if (M <= 64 && h->nq[NQ_SG].trellis && h->nq[NQ_SU].trellis) {
            CK(k31_exl3_gateup_situ(&h->nq[NQ_SG], &h->nq[NQ_SU], E->xn, M, E->sa, E->s));
        } else if (E->sgu && can_fold_ws(E, M, gu1, 2)) {
            CK(lin_fold_ws(E, gu1, 2, E->xn, K31_H, M, E->sgu, 1536, 1));
            CK(k31_situ(E->sgu, E->sgu + 768, M, 768, 1536, E->sa, E->s));
        } else {
            CK(lin(E, E->xn, M, K31_H, h->sh_gate, &h->nq[NQ_SG], 768, E->sg, 0));
            CK(lin(E, E->xn, M, K31_H, h->sh_up, &h->nq[NQ_SU], 768, E->su, 0));
            CK(k31_situ(E->sg, E->su, M, 768, 768, E->sa, E->s));
        }
        if (ps16_step(E, M)) {
            CK(lin(E, E->sa, M, 768, h->sh_down, &h->nq[NQ_SD], K31_H, E->part_bf2, 0));
            CK(k31_add_bf16(E->part_bf, E->part_bf2, (size_t)M * K31_H, E->part_bf, E->s));
        } else {
            CK(lin_add_f32(E, E->sa, M, 768, h->sh_down, &h->nq[NQ_SD], K31_H, E->part_h, E->part_h2));
        }
    }
    return 0;
}
static int moe_topk(k31_engine* E, int L, int M);
static int moe_front(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    if (L == 1 && is_tp4(E) && !E->prep && !E->zs && M > 16 && g_tp4_zc.pf_nvme_active < 0) {
        g_tp4_zc.pf_nvme_active = s8_tier_x1_pf_active(E->m, 1, E->s);
    }
    PM(P_ROUTER);
    // logits = F.linear(x.float(), W.float()): x and W hold bf16 values, so every product is exact in fp32 (and in
    // TF32); only the fp32 accumulation order differs between paths. M <= 16: own warp kernel; else cuBLAS bf16 -> fp32.
    if (is_tp4(E) && l->h1) {
        const int w0 = E->m->lat_w_h0[E->m->rank], w1 = E->m->lat_w_h1[E->m->rank];
        const k31_exl3_mat* ld01[2] = {&l->nq[NQ_LD], &l->h1->nq[NQ_LD]};
        const size_t rb = (size_t)112 * K31_H * 2;
        const size_t rw_tot = ws_al256(2 * rb);
        if (g_tp4_zc.pp_xn_inflight == 2 && can_fold_ws_extra(E, M, ld01, 2, rw_tot)) {
            // Prepare BOTH [router_wb0; router_wb1] and EXL3-5 folded [lat_down0, lat_down1] WHILE AllGather(xn_0/1) travels on zstream!
            g_tp4_zc.pp_xn_inflight = 0;
            const int Mc = M / 2;
            BF16* rw01 = (BF16*)E->ws;
            void* w_ld = (char*)E->ws + rw_tot;
            CU(cudaMemcpyAsync(rw01, l->router_wb, rb, cudaMemcpyDeviceToDevice, E->s));
            CU(cudaMemcpyAsync((char*)rw01 + rb, l->h1->router_wb, rb, cudaMemcpyDeviceToDevice, E->s));
            k31_exl3_fold f_ld;
            CK(k31_exl3_fold_prepare(ld01, 2, E->fold_fmt, w_ld, &f_ld, E->s));
            g_tp4_zc.sh_prefolded = -1;
            if (tp4_bgfold_on() > 0 && M > 64 && ps16_step(E, M) && g_tp4_zc.pf_nvme_active == 0 &&
                !tp4_x1_pf_late_shared(E, L, M) && tp4_zc_can(E, L, M) && E->tp4_ws_h1) {
                const k31_exl3_mat* gu4[4] = {&l->nq[NQ_SG], &l->h1->nq[NQ_SG], &l->nq[NQ_SU], &l->h1->nq[NQ_SU]};
                const k31_exl3_mat *sd0 = &l->nq[NQ_SD], *sd1 = &l->h1->nq[NQ_SD];
                const size_t b_gu4 = ws_al256(k31_exl3_fold_bytes(gu4, 4));
                const size_t hb_sd = (size_t)sd0->k * (size_t)sd0->n * 2;
                if (can_fold_ws(E, M, gu4, 4) && can_fold_vstack2_ws(E, M, sd0, sd1) &&
                    b_gu4 + 2 * hb_sd <= E->tp4_ws_h1_bytes) {
                    // Step 5: Pre-fold Shared Expert gu4 + [sd0;sd1] into tp4_ws_h1 UNDER AllGather(xn_0) on zstream!
                    k31_exl3_fold f_sd1_tmp;
                    void* p_sd = (char*)E->tp4_ws_h1 + b_gu4;
                    CK(k31_exl3_fold_prepare(gu4, 4, E->fold_fmt, E->tp4_ws_h1, &g_tp4_zc.f_sh_gu4, E->s));
                    CK(k31_exl3_fold_prepare(&sd0, 1, K31_FOLD_BF16, p_sd, &g_tp4_zc.f_sh_sd01, E->s));
                    CK(k31_exl3_fold_prepare(&sd1, 1, K31_FOLD_BF16, (char*)p_sd + hb_sd, &f_sd1_tmp, E->s));
                    g_tp4_zc.f_sh_sd01.k = 2 * sd0->k;
                    g_tp4_zc.wf_sh_gu4 = E->tp4_ws_h1;
                    g_tp4_zc.wf_sh_sd01 = p_sd;
                    g_tp4_zc.sh_prefolded = L;
                }
            }
            // Half 0 router + lat_down as soon as xn[0..Mc) arrives (overlapped with AllGather(xn[Mc..M)) on zstream!)
            CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[5], 0));
            CK(gemm(E, E->xn, Mc, K31_H, rw01, 224, E->rl_local, 1));
            PM(P_LATDOWN);
            CK(k31_exl3_fold_apply(&f_ld, w_ld, E->xn, K31_H, Mc, E->lat_r, w0 + w1, 1, 0, (void*)E->cb, E->s));
            // Half 1 router as soon as xn[Mc..M) arrives -> kick off exact NVMe prefetch BEFORE Half-1 lat_down!
            CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[7], 0));
            CK(gemm(E, E->xn + (size_t)Mc * K31_H, Mc, K31_H, rw01, 224, E->rl_local + (size_t)Mc * 224, 1));
            if (!E->prep && !E->zs && M > 16 && !merged(E, M) && g_tp4_zc.pf_nvme_active > 0) {
                PM(P_AG_ROUTER);
                CK(ag_cols_f32(E, E->rl_local, M, 224, E->rl_gath, E->rl));
                CK(moe_topk(E, L, M));
                g_tp4_zc.early_topk_layer = L;
                CK(s8_tier_x1_prefill_router_d2h_begin(E->m, L, E->ridx, E->rw, M, E->s));
            }
            CK(k31_exl3_fold_apply(&f_ld, w_ld, E->xn + (size_t)Mc * K31_H, K31_H, Mc,
                                   E->lat_r + (size_t)Mc * (size_t)(w0 + w1), w0 + w1, 1, 0, (void*)E->cb, E->s));
            if (g_tp4_zc.early_topk_layer == L) {
                CK(s8_tier_x1_prefill_exact_begin(E->m, L, E->ridx, E->rw, M, E->s));
            }
        } else {
            if (g_tp4_zc.pp_xn_inflight == 2) {
                g_tp4_zc.pp_xn_inflight = 0;
                CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[7], 0));
            }
            if (M <= 16) {
                if (g_rem_p12.on && g_rem_p12.router[L].data) {
                    CK(k31_p12_linear(E->xn, K31_H, &g_rem_p12.router[L], M, E->rl_local, 224, 1, E->s));
                } else {
                    CK(k31_router_logits(E->xn, l->router_wb, M, K31_H, 112, E->rl_h0, E->s));
                    CK(k31_router_logits(E->xn, l->h1->router_wb, M, K31_H, 112, E->rl_h1, E->s));
                    CK(tp4_concat_cols_f32(E->rl_h0, E->rl_h1, M, 112, 112, E->rl_local, E->s));
                }
            } else if (E->ws && E->ws_bytes >= (size_t)224 * K31_H * 2) {
                BF16* rw01 = (BF16*)E->ws;
                CU(cudaMemcpyAsync(rw01, l->router_wb, rb, cudaMemcpyDeviceToDevice, E->s));
                CU(cudaMemcpyAsync((char*)rw01 + rb, l->h1->router_wb, rb, cudaMemcpyDeviceToDevice, E->s));
                CK(gemm(E, E->xn, M, K31_H, rw01, 224, E->rl_local, 1));
            } else {
                CK(gemm_ld_f32(E, E->xn, K31_H, M, K31_H, l->router_wb, 112, E->rl_local, 224));
                CK(gemm_ld_f32(E, E->xn, K31_H, M, K31_H, l->h1->router_wb, 112, E->rl_local + 112, 224));
            }
            // Exact Early-Router NVMe Prefetch: complete exact router AllGather + top-k BEFORE lat_down + AllGather(lat_r) + moe_shared
            // so 100% exact 0-waste O_DIRECT NVMe reads overlap lat_down, AllGather(lat_r), moe_shared, ReduceScatter, AND Pass-1 MoE!
            if (!E->prep && !E->zs && M > 16 && !merged(E, M) && g_tp4_zc.pf_nvme_active > 0) {
                PM(P_AG_ROUTER);
                CK(ag_cols_f32(E, E->rl_local, M, 224, E->rl_gath, E->rl));
                CK(moe_topk(E, L, M));
                g_tp4_zc.early_topk_layer = L;
                CK(s8_tier_x1_prefill_router_d2h_begin(E->m, L, E->ridx, E->rw, M, E->s));
            }
            PM(P_LATDOWN);
            if (can_fold_ws(E, M, ld01, 2)) {
                CK(lin_fold_ws(E, ld01, 2, E->xn, K31_H, M, E->lat_r, w0 + w1, 1));
            } else {
                CK(lin_dual_concat_bf16(E, E->xn, M, K31_H,
                                        l->lat_down, &l->nq[NQ_LD], w0,
                                        l->h1->lat_down, &l->h1->nq[NQ_LD], w1,
                                        E->lat_r, E->lat_h0, E->lat_h1));
            }
            if (g_tp4_zc.early_topk_layer == L) {
                CK(s8_tier_x1_prefill_exact_begin(E->m, L, E->ridx, E->rw, M, E->s));
            }
        }
    } else {
        if (M <= 16) {
            if (g_rem_p12.on && g_rem_p12.router[L].data)
                CK(k31_p12_linear(E->xn, K31_H, &g_rem_p12.router[L], M, E->rl_local, 112, 1, E->s));
            else
                CK(k31_router_logits(E->xn, l->router_wb, M, K31_H, 112, E->rl_local, E->s));
        } else CK(gemm(E, E->xn, M, K31_H, l->router_wb, 112, E->rl_local, 1));
        PM(P_LATDOWN);                              // this rank's latent rows, packed [M][lat_w]
        CK(lin(E, E->xn, M, K31_H, l->lat_down, &l->nq[NQ_LD], E->m->lat_w[E->m->rank], E->lat_r, 0));
    }
    // merged collectives: the shared experts run after the front all-gather (their weights are prefetched during it)
    if (tp4_zc_can(E, L, M) && !tp4_x1_pf_late_shared(E, L, M)) {
        if (tp4_zcoll_state* zc = tp4_zc_get(E)) {
            // 1. Fork router (if not already early-gathered) + latent AllGather onto high-priority E->zstream BEFORE moe_shared!
            CU(cudaEventRecord(zc->ev_fg_ready, E->s));
            CU(cudaStreamWaitEvent(E->zstream, zc->ev_fg_ready, 0));
            const int rw_cols = is_tp4(E) ? 224 : 112;
            const int lat_slot = is_tp4(E) ? 1024 : 512;
            int bad = 0;
            if (g_tp4_zc.early_topk_layer == L) {
                bad = comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, E->zstream) != 0;
            } else {
                bad = ncclGroupStart() != ncclSuccess;
                bad |= comm_allgather(E->c, E->rl_local, E->rl_gath, (size_t)M * (size_t)rw_cols * 4, E->zstream) != 0;
                bad |= comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, E->zstream) != 0;
                bad |= ncclGroupEnd() != ncclSuccess;
            }
            if (bad) return -1;
            CU(cudaEventRecord(zc->ev_fg_done, E->zstream));
            zc->fg_inflight = 1;

            // 2. Run moe_shared GPU compute on E->s CONCURRENTLY with front AllGather on E->zstream!
            CK(moe_shared(E, L, M));

            // 3. Fork shared ReduceScatter/AllReduce onto E->zstream so it runs CONCURRENTLY with Routed MoE on E->s!
            CU(cudaEventRecord(zc->ev_sh_ready, E->s));
            CU(cudaStreamWaitEvent(E->zstream, zc->ev_sh_ready, 0));
            if (E->sp) {
                if (g_tp4_zc.pp_active) CK(tp4_pp_rs_2half_bf16(E->c, E->part_bf, M, K31_H, E->rs16b, E->zstream));
                else CK(comm_reduce_scatter_bf16(E->c, E->part_bf, (size_t)M * K31_H, E->rs16b, E->zstream));
            } else { CK(comm_allreduce_bf16(E->c, E->part_bf, (size_t)M * K31_H, E->zstream)); }
            CU(cudaEventRecord(zc->ev_sh_done, E->zstream));
            zc->sh_inflight = 1;
            return 0;
        }
    }
    if (!merged(E, M) && !E->shared_late && !tp4_x1_pf_late_shared(E, L, M)) CK(moe_shared(E, L, M));
    return 0;
}
// non-merged collectives of the MoE front: the two all-gathers, then the reduction of the shared-expert partials
static int moe_front_ag(k31_engine* E, int L, int M) {
    (void)L;
    const int rw_cols = is_tp4(E) ? 224 : 112;
    const int lat_slot = is_tp4(E) ? 1024 : 512;
    PM(P_AG_ROUTER);
    CK(ag_cols_f32(E, E->rl_local, M, rw_cols, E->rl_gath, E->rl));
    PM(P_AG_LAT);
    // rank slots of M * lat_slot elements (the rank's packed rows, the rest unused), then the column gather
    cudaStream_t cs = cbeg(E);
    CK(comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, cs));
    cend(E);
    CK(hk_gather_cols_var(E->lat_g, M, lat_slot, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
    return 0;
}
static int moe_shared_reduce(k31_engine* E, int L, int M) {
    (void)L;
    PM(P_AR_SHARED);
    cudaStream_t cs = cbeg(E);
    if (E->sp) {      // only this rank's rows of the sums (fp32), added to the own prefix rows in moe_up_coll
        if (E->ps16_on) {
            if (g_tp4_zc.pp_active) CK(tp4_pp_rs_2half_bf16(E->c, E->part_bf, M, K31_H, E->rs16b, cs));
            else CK(comm_reduce_scatter_bf16(E->c, E->part_bf, (size_t)M * K31_H, E->rs16b, cs));
        }
        else CK(comm_reduce_scatter_f32(E->c, E->part_h, (size_t)M * K31_H, E->rs32b, cs));
        cend(E);
        return 0;
    }
    if (ps16_step(E, M)) {
        CK(comm_allreduce_bf16(E->c, E->part_bf, (size_t)M * K31_H, cs));
        cend(E);
        return 0;
    }
    CK(comm_allreduce_f32_bf16(E->c, E->part_h, (size_t)M * K31_H, E->part_bf, E->rs32, E->rs16, cs));
    cend(E);
    return 0;
}
static int moe_front_coll(k31_engine* E, int L, int M) {
    PM(P_AG_ROUTER);
    if (merged(E, M)) {      // router logits [M][8][112] fp32 and the latent [M][3584] bf16 in one all-gather
        if (E->pf_on) {
            const k31_layer* l = &E->m->L[L];
            k31_pf_region r[8]; int n = 0;
            if (l->nq[NQ_SG].trellis) pf_add(r, &n, l->nq[NQ_SG].trellis, tbytes(&l->nq[NQ_SG]), PF_ALL);
            else if (pf_bf16()) pf_ne(E, l, NQ_SG, l->sh_gate, (size_t)768 * K31_H * 2, 2 * pf_bf16_head(), r, &n);
            if (l->nq[NQ_SU].trellis) pf_add(r, &n, l->nq[NQ_SU].trellis, tbytes(&l->nq[NQ_SU]), PF_ALL);
            else if (pf_bf16()) pf_ne(E, l, NQ_SU, l->sh_up, (size_t)768 * K31_H * 2, 2 * pf_bf16_head(), r, &n);
            if (is_tp4(E) && l->h1) {
                if (l->h1->nq[NQ_SG].trellis) pf_add(r, &n, l->h1->nq[NQ_SG].trellis, tbytes(&l->h1->nq[NQ_SG]), PF_ALL);
                else if (pf_bf16()) pf_add(r, &n, l->h1->sh_gate, (size_t)768 * K31_H * 2, 2 * pf_bf16_head());
                if (l->h1->nq[NQ_SU].trellis) pf_add(r, &n, l->h1->nq[NQ_SU].trellis, tbytes(&l->h1->nq[NQ_SU]), PF_ALL);
                else if (pf_bf16()) pf_add(r, &n, l->h1->sh_up, (size_t)768 * K31_H * 2, 2 * pf_bf16_head());
            }
            CK(pf_issue(E, r, n));
        }
        uint32_t wb[8]; for (int r = 0; r < E->c->world; r++) wb[r] = (uint32_t)E->m->lat_w[r] * 2;
        CK(k31_roce_allgather_cols2(E->c->roce, E->rl_local, E->rl, (size_t)(is_tp4(E) ? 224 : 112) * 4, E->lat_r, E->lat, wb, (size_t)M, E->s));
        return 0;
    }
    const int rw_cols = is_tp4(E) ? 224 : 112;
    const int lat_slot = is_tp4(E) ? 1024 : 512;
    if (tp4_zcoll_state* zc = tp4_zc_get(E)) {
        if (zc->fg_inflight) {
            zc->fg_inflight = 0;
            CU(cudaStreamWaitEvent(E->s, zc->ev_fg_done, 0));
            if (g_tp4_zc.early_topk_layer != L) {
                CK(hk_gather_cols_f32(E->rl_gath, M, rw_cols, E->c->world, E->rl, E->s));
            }
            CK(hk_gather_cols_var(E->lat_g, M, lat_slot, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
            return 0;
        }
    }
    if (g_tp4_zc.early_topk_layer == L) {
        PM(P_AG_LAT);
        cudaStream_t cs = cbeg(E);
        CK(comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, cs));
        cend(E);
        CK(hk_gather_cols_var(E->lat_g, M, lat_slot, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
        if (!tp4_x1_pf_late_shared(E, L, M)) CK(moe_shared_reduce(E, L, M));
        return 0;
    }
    if (tp4_x1_pf_late_shared(E, L, M)) {
        if (!comm_roce_fits(E->c, (size_t)M * (size_t)rw_cols * 4) &&
            !(getenv("K31_FAKE_COLL") && atoi(getenv("K31_FAKE_COLL")) > 0)) {
            cudaStream_t cs = cbeg(E);
            int bad = ncclGroupStart() != ncclSuccess;
            bad |= comm_allgather(E->c, E->rl_local, E->rl_gath, (size_t)M * (size_t)rw_cols * 4, cs) != 0;
            bad |= comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, cs) != 0;
            bad |= ncclGroupEnd() != ncclSuccess;
            cend(E);
            if (bad) return -1;
            CK(hk_gather_cols_f32(E->rl_gath, M, rw_cols, E->c->world, E->rl, E->s));
            CK(hk_gather_cols_var(E->lat_g, M, lat_slot, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
            return 0;
        }
        return moe_front_ag(E, L, M);
    }
    if (!E->sp && ps16_step(E, M) && !comm_roce_fits(E->c, (size_t)M * (size_t)rw_cols * 4) &&
        !(getenv("K31_FAKE_COLL") && atoi(getenv("K31_FAKE_COLL")) > 0)) {
        cudaStream_t cs = cbeg(E);
        int bad = ncclGroupStart() != ncclSuccess;
        bad |= comm_allgather(E->c, E->rl_local, E->rl_gath, (size_t)M * (size_t)rw_cols * 4, cs) != 0;
        bad |= comm_allgather(E->c, E->lat_r, E->lat_g, (size_t)M * (size_t)lat_slot * 2, cs) != 0;
        bad |= comm_allreduce_bf16(E->c, E->part_bf, (size_t)M * K31_H, cs) != 0;
        bad |= ncclGroupEnd() != ncclSuccess;
        cend(E);
        if (bad) return -1;
        CK(hk_gather_cols_f32(E->rl_gath, M, rw_cols, E->c->world, E->rl, E->s));
        CK(hk_gather_cols_var(E->lat_g, M, lat_slot, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
        return 0;
    }
    CK(moe_front_ag(E, L, M));
    CK(moe_shared_reduce(E, L, M));
    return 0;
}
__global__ void route_count_k(const int32_t* __restrict__ ridx, int P, uint32_t* __restrict__ cnt) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        if (e >= 0 && e < K31_E) atomicAdd(cnt + e, 1u);
    }
}
// ---- the exchange of experts between a PEX node and the TP ranks (fwd.h, host/pex.h)
int eng_swap_check(k31_engine* E, const int32_t* v, int n) {
    if (!E->pex || n < 1) return 1;
    std::vector<int8_t> seen((size_t)K31_LAYERS * K31_E, 0);
    for (int i = 0; i < n; i++) {
        const int L = v[4 * i], p = v[4 * i + 1], a = v[4 * i + 2], b = v[4 * i + 3];
        if (L < 1 || L >= K31_LAYERS || !E->m->L[L].moe) return 100 * (i + 1) + 2;
        const int r = pex_eng_swap_check(E->pex, &E->m->L[L].moe_dev, L, p, &a, &b, 1);
        if (r) return r == 1 ? 1 : 100 * (i + 1) + r;
        if (seen[(size_t)L * K31_E + a] || seen[(size_t)L * K31_E + b]) return 100 * (i + 1) + 5;      // an expert in two pairs
        seen[(size_t)L * K31_E + a] = seen[(size_t)L * K31_E + b] = 1;
    }
    return 0;
}
int eng_swap_batch(k31_engine* E, k31_comm* c, const int32_t* v, int i0, int i1) {
    int a[K31_PEX_SWAP_MAX], b[K31_PEX_SWAP_MAX];
    const int n = i1 - i0, L = v[4 * i0], p = v[4 * i0 + 1];
    if (n < 1 || n > K31_PEX_SWAP_MAX) return -1;
    for (int i = 0; i < n; i++) {
        if (v[4 * (i0 + i)] != L || v[4 * (i0 + i) + 1] != p) return -1;
        a[i] = v[4 * (i0 + i) + 2]; b[i] = v[4 * (i0 + i) + 3];
    }
    if (cudaStreamSynchronize(E->s) != cudaSuccess) return -1;
    return pex_eng_swap(E->pex, c, &E->m->L[L].moe_dev, L, p, a, b, n, E->s);
}
// ---- K31_XLIVE (fwd.h): the control panel's picks
int eng_xlive_on(const k31_engine* E) { return E->xl_log != 0 && E->xl_user; }
const uint16_t* eng_xlive_log(const k31_engine* E) { return E->xl_log; }
const uint16_t* eng_xlive_wlog(const k31_engine* E) { return E->xl_wlog; }
void eng_xlive_prefill(k31_engine* E, int on) { E->xl_pre = on; }
long eng_xlive_counts(k31_engine* E, uint32_t* out) {
    if (!E->xl_cnt) return -1;
    const size_t n = (size_t)(K31_LAYERS - 1) * K31_E;
    if (cudaStreamSynchronize(E->s) != cudaSuccess || cudaMemcpy(out, E->xl_cnt + K31_E, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemset(E->xl_cnt, 0, (size_t)K31_LAYERS * K31_E * 4) != cudaSuccess) return -1;
    const uint32_t* h = E->xl_hcnt + K31_E;
    for (size_t i = 0; i < n; i++) out[i] += h[i];
    memset(E->xl_hcnt, 0, (size_t)K31_LAYERS * K31_E * 4);
    const long rows = E->xl_rows; E->xl_rows = 0;
    return rows;
}
// a prompt chunk of M <= 16 rows went through the pick log (it shares the decode graphs): its picks into the host counts
static void xl_fold(k31_engine* E, int M) {
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!E->m->L[L].moe) continue;
        const uint16_t* p = E->xl_log + (size_t)L * 16 * K31_TOPK;
        uint32_t* h = E->xl_hcnt + (size_t)L * K31_E;
        for (int i = 0; i < M * K31_TOPK; i++) if (p[i] < K31_E) h[p[i]]++;
    }
}
// after a top-k wrote E->ridx: count the picks of a call that has no log (M > 16, shadows, the twin)
static int xl_count(k31_engine* E, int L, int M) {
    if (!(M > 16 || E->xl_all) || (!E->xl_cnt && !E->lm_cnt)) return 0;
    const int P = M * K31_TOPK;
    const int nb = (P + 255) / 256 < 64 ? (P + 255) / 256 : 64;
    if (E->xl_cnt) route_count_k<<<nb, 256, 0, E->s>>>(E->ridx, P, E->xl_cnt + (size_t)L * K31_E);
    if (E->lm_cnt) route_count_k<<<nb, 256, 0, E->s>>>(E->ridx, P, E->lm_cnt + (size_t)L * K31_E);
    CU(cudaGetLastError());
    return 0;
}
static inline uint16_t* xl_logp(const k31_engine* E, int L, int M) { return E->xl_log_d && M <= 16 ? E->xl_log_d + (size_t)L * 16 * K31_TOPK : 0; }
static inline uint16_t* xl_wlogp(const k31_engine* E, int L, int M) { return E->xl_wlog_d && M <= 16 ? E->xl_wlog_d + (size_t)L * 16 * K31_TOPK : 0; }
int eng_route_dump(k31_engine* E, const char* path) {
    if (!E->route_cnt) return 0;
    std::vector<uint32_t> h((size_t)K31_LAYERS * K31_E);
    if (cudaStreamSynchronize(E->s) != cudaSuccess || cudaMemcpy(h.data(), E->route_cnt, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "route counts: cannot write %s\n", path); return -1; }
    fwrite(h.data(), 4, h.size(), f); fclose(f);
    unsigned long long t = 0; for (size_t i = 0; i < h.size(); i++) t += h[i];
    fprintf(stderr, "[rank %d] ROUTE_COUNT %llu routed slots -> %s\n", E->m->rank, t, path);
    return 0;
}
// K31_ROUTE_TOK: a call's routed rows into the layer's next rows (expert << 16 | fp16 gate weight)
__global__ void route_tok_k(const int32_t* __restrict__ ridx, const float* __restrict__ rw, int P, uint32_t* __restrict__ dst) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        dst[i] = ((uint32_t)(e < 0 || e >= K31_E ? 0xFFFF : e) << 16) | (uint32_t)__half_as_ushort(__float2half(rw[i]));
    }
}
static int route_tok_add(k31_engine* E, int L, int M) {
    if (!E->rtok) return 0;
    long* n = &E->rtok_n[L];
    if (*n + M > E->rtok_max) {
        if (!*E->rtok_over) fprintf(stderr, "[rank 0] K31_ROUTE_TOK: layer %d over %ld rows: rows dropped (K31_ROUTE_TOK_MAX)\n", L, E->rtok_max);
        *E->rtok_over = 1; return 0;
    }
    const int P = M * K31_TOPK;
    route_tok_k<<<(P + 255) / 256 < 1024 ? (P + 255) / 256 : 1024, 256, 0, E->s>>>(E->ridx, E->rw, P, E->rtok + ((size_t)L * E->rtok_max + *n) * K31_TOPK);
    CU(cudaGetLastError());
    *n += M;
    return 0;
}
void eng_route_tok_reset(k31_engine* E) { if (E->rtok) { memset(E->rtok_n, 0, (size_t)K31_LAYERS * sizeof(long)); *E->rtok_over = 0; } }
int eng_route_tok_dump(k31_engine* E, const char* path) {
    if (!E->rtok) return 0;
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;      // the shadows' streams too
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "K31_ROUTE_TOK: cannot write %s\n", path); return -1; }
    const int32_t hd[2] = {K31_LAYERS, K31_TOPK};
    std::vector<int64_t> n(K31_LAYERS); long tot = 0;
    for (int L = 0; L < K31_LAYERS; L++) { n[(size_t)L] = E->rtok_n[L]; tot += E->rtok_n[L]; }
    int bad = fwrite("K31RTOK1", 1, 8, f) != 8 || fwrite(hd, 4, 2, f) != 2 || fwrite(n.data(), 8, n.size(), f) != n.size();
    std::vector<uint32_t> h;
    for (int L = 0; L < K31_LAYERS && !bad; L++) {
        if (!n[(size_t)L]) continue;
        h.resize((size_t)n[(size_t)L] * K31_TOPK);
        if (cudaMemcpy(h.data(), E->rtok + (size_t)L * E->rtok_max * K31_TOPK, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) bad = 1;
        else bad = fwrite(h.data(), 4, h.size(), f) != h.size();
    }
    bad |= fclose(f) != 0;
    if (bad) { fprintf(stderr, "K31_ROUTE_TOK: writing %s failed\n", path); return -1; }
    fprintf(stderr, "[rank 0] ROUTE_TOK %ld rows (all layers)%s -> %s\n", tot, *E->rtok_over ? ", SOME DROPPED" : "", path);
    return 0;
}
// K31_XGAIN: the gate weights times the (layer, expert) gain (a gain of exactly 1 leaves the bits alone)
__global__ void xgain_k(const int32_t* __restrict__ ridx, float* __restrict__ rw, int P, const float* __restrict__ g) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        if (e >= 0 && e < K31_E) rw[i] *= g[e];
    }
}
static int xgain_apply(k31_engine* E, int L, int M) {
    if (!E->xgain) return 0;
    const int P = M * K31_TOPK;
    xgain_k<<<(P + 255) / 256 < 1024 ? (P + 255) / 256 : 1024, 256, 0, E->s>>>(E->ridx, E->rw, P, E->xgain + (size_t)L * K31_E);
    CU(cudaGetLastError());
    return 0;
}
static int moe_prefetch_run(k31_engine* E, const k31_layer* l, const int32_t* rx, int M);      // (K31_XMIX, below)
static int moe_topk(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    PM(P_TOPK);
    CK(k31_router_topk_logw(E->rl, l->router_bias, M, E->ridx, E->rw, xl_logp(E, L, M), xl_wlogp(E, L, M), E->s));
    CK(route_tok_add(E, L, M));
    CK(xgain_apply(E, L, M));
    CK(xl_count(E, L, M));
    if (E->route_cnt) {
        const int P = M * K31_TOPK;
        route_count_k<<<(P + 255) / 256 < 64 ? (P + 255) / 256 : 64, 256, 0, E->s>>>(E->ridx, P, E->route_cnt + (size_t)L * K31_E);
        CU(cudaGetLastError());
    }
    // start the routed experts' page walks now: they run under the shared experts / the collectives (PEX: in
    // moe_experts on the TP slots, the PEX nodes' experts may be absent here)
    if (E->moe_dev && M <= 16 && !E->pex) CK(moe_prefetch_run(E, l, E->ridx, M));
    return 0;
}
// K31_MB_NANCHECK=1: in a batched step (plain launches, K31_MB_GRAPH=0), a bit per row that holds a
// NaN / Inf at check points of every layer (flags [93][K31_MB_NSLOT][16], read by eng_forward_mb): 0 the prefix after
// the attention half, 1 after the MLP half, 2 the MoE input lat, 3 y32 after the TP experts, 4 y32 with the PEX outputs
#define K31_MB_NSLOT 5
__global__ void mb_nan_rows_k(const BF16* __restrict__ x, const float* __restrict__ xf, int H, unsigned* __restrict__ flag) {
    const int r = blockIdx.x;
    int bad = 0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xf ? xf[(size_t)r * H + i] : __bfloat162float(x[(size_t)r * H + i]);
        bad |= !(v == v) || isinf(v);
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) flag[r] = 1;
}
static unsigned* g_mb_nan = 0;
static int mb_nan_at(k31_engine* E, int L, int slot, int M, const BF16* x, const float* xf, int H) {
    if (!E->mb_n || !g_mb_nan) return 0;
    mb_nan_rows_k<<<M, 256, 0, E->s>>>(x, xf, H, g_mb_nan + ((size_t)L * K31_MB_NSLOT + slot) * 16);
    CU(cudaGetLastError());
    return 0;
}
static int mb_nan_check(k31_engine* E, int L, int half, int M) { return mb_nan_at(E, L, half, M, E->prefix, 0, K31_H); }

// K31_XMIX (tests): the routed experts of a layer whose experts on this rank come in both forms
// (host/model.cpp: moe_dev EXL3, moe_mx MXFP4). The routing is split by form (the other form's slots -1), the EXL3
// table's sums go to y, the MXFP4 table's to mix_y, then y += mix_y. Other layers: the one k31_moe_experts_dev call.
__global__ void mix_split_k(const int32_t* __restrict__ ridx, const uint8_t* __restrict__ mx, int P, int32_t* __restrict__ ra, int32_t* __restrict__ rb) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        const int b = e >= 0 && e < K31_E && mx[e];
        ra[i] = b ? -1 : e; rb[i] = b ? e : -1;
    }
}
static int moe_mix_split(k31_engine* E, const k31_layer* l, const int32_t* rx, int M) {
    if (!E->mix_y || M > E->Mmax) { fprintf(stderr, "[rank %d] K31_XMIX: no mix buffers for %d rows\n", E->m->rank, M); return -1; }
    const int P = M * K31_TOPK;
    mix_split_k<<<(P + 255) / 256 < 1024 ? (P + 255) / 256 : 1024, 256, 0, E->s>>>(rx, l->mix_d, P, E->mix_ra, E->mix_rb);
    CU(cudaGetLastError());
    return 0;
}
// the page walks of the routed experts (decode sizes): a mixed layer's two tables each on its own slots (an expert
// absent from a table must come as an empty slot there)
static int moe_prefetch_run(k31_engine* E, const k31_layer* l, const int32_t* rx, int M) {
    // K31_MOE_TOUCH: the page walks
    // ahead (moe_k_touch). With a Pendant map it runs 14.6 us a layer on the main stream right before the experts (nsys
    // 20261204-place nsys1) and the step is 0.2-0.5 ms faster without it: off by default there. Without Pendants it runs
    // earlier, under the shared experts / the collectives (not measured): on by default. 0 / 1: off / on in both
    static int touch = -2; if (touch == -2) { const char* t = getenv("K31_MOE_TOUCH"); touch = t && *t ? (atoi(t) > 0) : -1; }
    if (touch == 0 || (touch < 0 && E->pex)) return 0;
    if (l->tp4_cache || (E->m->s8 && E->m->s8->total_cold_experts > 0)) return 0;
    if (is_tp4(E) && l->h1) {
        CK(k31_moe_prefetch(&l->moe_dev, rx, M, E->s));
        return k31_moe_prefetch(&l->h1->moe_dev, rx, M, E->s);
    }
    if (!l->mixed) return k31_moe_prefetch(&l->moe_dev, rx, M, E->s);
    CK(moe_mix_split(E, l, rx, M));
    CK(k31_moe_prefetch(&l->moe_dev, E->mix_ra, M, E->s));
    return k31_moe_prefetch(&l->moe_mx, E->mix_rb, M, E->s);
}
static int moe_dev_run(k31_engine* E, const k31_layer* l, const BF16* lat, const int32_t* rx, const float* rw, int M, float* y) {
    if (E->m->s8 && E->m->s8->total_cold_experts > 0) {
        return s8_tier_forward(E->m, (int)(l - E->m->L), lat, rx, nullptr, rw, M, y, E->ws, E->ws_bytes, E->s, E->tp4_y_h1);
    }
    if (l->tp4_cache) {
        tp4_layer_cache* C = l->tp4_cache;
        const int step = C->max_M > 0 ? C->max_M : 64;
        for (int o = 0; o < M; o += step) {
            const int mb = (M - o < step) ? (M - o) : step;
            CK(tp4_layer_cache_forward(C, E->m->tp4_io, lat + (size_t)o * K31_D, rx + (size_t)o * K31_TOPK,
                                       nullptr, rw + (size_t)o * K31_TOPK, mb, y + (size_t)o * K31_D,
                                       E->ws, E->ws_bytes, E->s));
        }
        return 0;
    }
    if (is_tp4(E) && l->h1) {
        if (M <= 16 && E->tp4_ws_h1 && E->tp4_s_h1) {
            if (s8_tier_2pass_in_verify()) {
                return s8_tier_2pass_verify_moe_forward(E->m, (int)(l - E->m->L), E->xl_log, lat, rx, rw, M, y,
                                                        E->ws, E->ws_bytes, E->tp4_ws_h1, E->tp4_ws_h1_bytes,
                                                        E->s, E->tp4_s_h1, E->tp4_evs);
            }
            const size_t ws_use = E->ws_bytes < E->tp4_ws_h1_bytes ? E->ws_bytes : E->tp4_ws_h1_bytes;
            const k31_moe_layer* Ls[2] = {&l->moe_dev, &l->h1->moe_dev};
            void* wss[2] = {E->ws, E->tp4_ws_h1};
            const cudaStream_t ss[2] = {E->s, E->tp4_s_h1};
            return k31_moe_experts_multi_dec(Ls, 2, lat, rx, rw, M, y, nullptr, wss, ws_use, ss, E->s, E->tp4_evs, 1);
        }
        const int L_idx = (int)(l - E->m->L);
        if (M > 16 && E->m->s8 && E->m->s8->is_x1_mode && E->m->s8->x1_pf_cap > 0 && g_tp4_zc.pf_nvme_active != 0) {
            struct tp4_sh_ctx { k31_engine* E; int L; int M; };
            tp4_sh_ctx sctx = {E, L_idx, M};
            auto sh_cb = [](void* p) -> int {
                tp4_sh_ctx* c = (tp4_sh_ctx*)p;
                if (moe_shared(c->E, c->L, c->M)) return -1;
                if (tp4_zc_can(c->E, c->L, c->M)) {
                    if (tp4_zcoll_state* zc = tp4_zc_get(c->E)) {
                        if (cudaEventRecord(zc->ev_sh_ready, c->E->s) != cudaSuccess ||
                            cudaStreamWaitEvent(c->E->zstream, zc->ev_sh_ready, 0) != cudaSuccess) return -1;
                        const int rc = c->E->sp
                            ? (g_tp4_zc.pp_active
                                ? tp4_pp_rs_2half_bf16(c->E->c, c->E->part_bf, c->M, K31_H, c->E->rs16b, c->E->zstream)
                                : comm_reduce_scatter_bf16(c->E->c, c->E->part_bf, (size_t)c->M * K31_H, c->E->rs16b, c->E->zstream))
                            : comm_allreduce_bf16(c->E->c, c->E->part_bf, (size_t)c->M * K31_H, c->E->zstream);
                        if (rc != 0 || cudaEventRecord(zc->ev_sh_done, c->E->zstream) != cudaSuccess) return -1;
                        zc->sh_inflight = 1;
                        return 0;
                    }
                }
                if (moe_shared_reduce(c->E, c->L, c->M)) return -1;
                return 0;
            };
            const int late = tp4_x1_pf_late_shared(E, L_idx, M);
            const int want_ybf = (!E->prep && !E->zs && ps16_step(E, M) && !merged(E, M) && !E->pex && !(E->mb_n && g_mb_nan) && y == E->y32);
            s8_tier_x1_prefill_set_ybf(want_ybf ? E->ybf : nullptr);
            s8_tier_x1_prefill_set_multi(E->tp4_ws_h1, E->tp4_ws_h1_bytes, E->tp4_s_h1, E->tp4_evs);
            const int prc = s8_tier_x1_prefill_forward(E->m, L_idx, lat, rx, rw, M, y, E->tp4_y_h1, E->ws, E->ws_bytes, E->s,
                                                       late ? +sh_cb : nullptr, late ? (void*)&sctx : nullptr);
            if (prc == 0 && s8_tier_x1_prefill_did_ybf()) g_tp4_zc.ybf_ready = 1;
            s8_tier_x1_prefill_set_ybf(nullptr);
            s8_tier_x1_prefill_set_multi(nullptr, 0, nullptr, nullptr);
            return prc;
        }
        static int multi_pf = -1;
        if (multi_pf < 0) { const char* v = getenv("K31_TP4_MULTI_PF"); multi_pf = !(v && atoi(v) == 0); }
        const int want_ybf = (!E->prep && !E->zs && ps16_step(E, M) && !merged(E, M) && !E->pex && !(E->mb_n && g_mb_nan) && y == E->y32);
        if (multi_pf && M > 16 && E->tp4_ws_h1 && E->tp4_s_h1) {
            const size_t ws_use = E->ws_bytes < E->tp4_ws_h1_bytes ? E->ws_bytes : E->tp4_ws_h1_bytes;
            const k31_moe_layer* Ls[2] = {&l->moe_dev, &l->h1->moe_dev};
            void* wss[2] = {E->ws, E->tp4_ws_h1};
            const cudaStream_t ss[2] = {E->s, E->tp4_s_h1};
            if (k31_moe_experts_multi_ex(Ls, 2, lat, rx, rw, M, want_ybf ? nullptr : y, nullptr, want_ybf ? E->ybf : nullptr,
                                         wss, ws_use, ss, E->s, E->tp4_evs) == 0) {
                if (want_ybf) g_tp4_zc.ybf_ready = 1;
                return 0;
            }
        }
        CK(k31_moe_experts_dev(&l->moe_dev, lat, rx, rw, M, y, E->ws, E->ws_bytes, E->s));
        CK(k31_moe_experts_dev(&l->h1->moe_dev, lat, rx, rw, M, E->tp4_y_h1, E->ws, E->ws_bytes, E->s));
        if (want_ybf) {
            CK(tp4_add_f32_to_bf16(y, E->tp4_y_h1, E->ybf, (size_t)M * K31_D, E->s));
            g_tp4_zc.ybf_ready = 1;
            return 0;
        }
        CK(tp4_add_f32(y, E->tp4_y_h1, (size_t)M * K31_D, E->s));
        return 0;
    }
    if (arq_is_stream_mode(E->m)) CK(arq_on_layer_begin(E->m, (int)(l - E->m->L), E->s));
    if (!l->mixed) return k31_moe_experts_dev(&l->moe_dev, lat, rx, rw, M, y, E->ws, E->ws_bytes, E->s);
    CK(moe_mix_split(E, l, rx, M));
    CK(k31_moe_experts_dev(&l->moe_dev, lat, E->mix_ra, rw, M, y, E->ws, E->ws_bytes, E->s));
    CK(k31_moe_experts_dev(&l->moe_mx, lat, E->mix_rb, rw, M, E->mix_y, E->ws, E->ws_bytes, E->s));
    return pex_add_f32(y, E->mix_y, (size_t)M * K31_D, E->s);
}
static int moe_experts(k31_engine* E, int L, int M) {
    k31_layer* l = &E->m->L[L];
    if (g_tp4_zc.early_topk_layer != L) {
        CK(moe_topk(E, L, M));
    }
    // PEX: the PEX nodes' experts leave this rank's slots (ridx -1); their home ranks send the requests now, so the
    // nodes compute under the shared and the TP experts
    const int pon = E->pex && pex_eng_on(E->pex, L, M);
    const int32_t* rx = E->ridx;
    CK(mb_nan_at(E, L, 2, M, E->lat, 0, K31_D));
    if (pon) { int perr = 0; rx = pex_eng_begin(E->pex, L, M, E->lat, E->ridx, E->rw, E->s, &perr); if (perr) return -1; }
    if (E->pex && E->moe_dev && M <= 16) CK(moe_prefetch_run(E, l, rx, M));
    if (merged(E, M)) CK(moe_shared(E, L, M));
    if (!E->moe_dev) return moe_experts_host(E, L, M);
    // routing, grouping, gate/up, SiTU, down and the slot-order combine on the GPU (no host sync)
    PM(P_EXPERTS);
    const int drc = moe_dev_run(E, l, E->lat, rx, E->rw, M, E->y32);
    if (g_tp4_zc.early_topk_layer == L) g_tp4_zc.early_topk_layer = -1;
    CK(drc);
    CK(mb_nan_at(E, L, 3, M, 0, E->y32, K31_D));
    // PEX: the home rank adds its nodes' outputs to its partial sums before the all-reduce
    if (pon) CK(pex_eng_check(E->pex, L, M, &l->moe_dev, E->lat, E->ridx, E->rw, E->ws, E->ws_bytes, E->s));
    if (pon) CK(pex_eng_end(E->pex, L, M, E->lat, E->ridx, E->rw, E->y32, E->ws, E->ws_bytes, E->s));
    CK(mb_nan_at(E, L, 4, M, 0, E->y32, K31_D));
    return 0;
}
// bf16 output of an EXL3 matrix for any M, from the wave's prepared copy when there is one
static int lin_pre_bf16(k31_engine* E, const BF16* X, int M, const k31_exl3_mat* q, BF16* Y) {
    if (E->prep) for (int i = 0; i < E->prep->prep_n; i++) if (E->prep->prep_tab[i].w == q && E->prep->prep_tab[i].cnt == 1) {
        return pre_apply(E, i, q, X, M, Y, 1);
    }
    return lin(E, X, M, q->k, 0, q, q->n, Y, 0);
}
static int tp4_pp_moe_tail(k31_engine* E, int L, int M);
static int moe_reduce(k31_engine* E, int L, int M) {
    if (g_tp4_zc.pp_active) return tp4_pp_moe_tail(E, L, M);
    if (tp4_zcoll_state* zc = tp4_zc_get(E)) {
        if (zc->sh_inflight) {
            zc->sh_inflight = 0;
            CU(cudaStreamWaitEvent(E->s, zc->ev_sh_done, 0));
        }
    }
    PM(P_AR_MOE);
    if (E->sp && E->m->latup_all) {      // sequence-parallel with full latup_all: this rank's rows stay here (no gather)
        const int skip_cast = g_tp4_zc.ybf_ready; g_tp4_zc.ybf_ready = 0;
        if (E->ps16_on && !skip_cast) CK(hk_f32_to_bf16(E->y32, E->ybf, (int64_t)M * K31_D, E->s));      // bf16 partial sums -> rs16 (own rows)
        cudaStream_t cs = cbeg(E);
        if (E->ps16_on) CK(comm_reduce_scatter_bf16(E->c, E->ybf, (size_t)M * K31_D, E->rs16, cs));
        else CK(comm_reduce_scatter_f32(E->c, E->y32, (size_t)M * K31_D, E->rs32, cs));
        cend(E);
        return 0;
    }
    if (merged(E, M)) {      // routed [M][3584] and shared [M][7168] partial sums in one collective, bf16 sums out
        g_tp4_zc.ybf_ready = 0;
        if (E->pf_on) {
            const k31_layer* l = &E->m->L[L];
            k31_pf_region r[8]; int n = 0;
            if (l->nq[NQ_LU].trellis) pf_add(r, &n, l->nq[NQ_LU].trellis, tbytes(&l->nq[NQ_LU]), PF_ALL);
            else if (pf_bf16()) pf_ne(E, l, NQ_LU, l->lat_up, (size_t)896 * K31_D * 2, PF_ALL, r, &n);
            if (is_tp4(E) && l->h1) {
                if (l->h1->nq[NQ_LU].trellis) pf_add(r, &n, l->h1->nq[NQ_LU].trellis, tbytes(&l->h1->nq[NQ_LU]), PF_ALL);
                else if (pf_bf16()) pf_add(r, &n, l->h1->lat_up, (size_t)896 * K31_D * 2, PF_ALL);
            }
            CK(pf_issue(E, r, n));
        }
        CK(k31_roce_allreduce2_f32_bf16(E->c->roce, E->y32, (size_t)M * K31_D, E->ybf, E->part_h, (size_t)M * K31_H, E->part_bf, E->s));
        return 0;
    }
    if (ps16_step(E, M)) {
        const int skip_cast = g_tp4_zc.ybf_ready; g_tp4_zc.ybf_ready = 0;
        if (!skip_cast) CK(hk_f32_to_bf16(E->y32, E->ybf, (int64_t)M * K31_D, E->s));
        cudaStream_t cs = cbeg(E);
        CK(comm_allreduce_bf16(E->c, E->ybf, (size_t)M * K31_D, cs));
        cend(E);
        return 0;
    }
    g_tp4_zc.ybf_ready = 0;
    cudaStream_t cs = cbeg(E);
    CK(comm_allreduce_f32_bf16(E->c, E->y32, (size_t)M * K31_D, E->ybf, E->rs32, E->rs16, cs));
    cend(E);
    return 0;
}
static int moe_up(k31_engine* E, int L, int M) {
    if (g_tp4_zc.pp_moe_tail_done) return 0;
    k31_layer* l = &E->m->L[L];
    PM(P_LATUP);
    if (E->sp && E->m->latup_all) {      // own rows: latent norm, then the whole W_up as the 8 ranks' output slices -> up rows at their place
        const int Mo = M / E->c->world, r0 = sp_r0(E, M);
        if (!E->ps16_on) CK(hk_f32_to_bf16(E->rs32, E->ybf, (int64_t)Mo * K31_D, E->s));
        CK(k31_rmsnorm(E->ps16_on ? E->rs16 : E->ybf, l->lat_norm, Mo, K31_D, K31_EPS, E->yn, E->s));
        if (E->m->latup_all == 2) {      // BF16 non-experts: the 8 ranks' BF16 slices -> the up rows at their place.
            // The calls of the paths that ran before: the GEMM of the plain path below for every slice (same rounding
            // point), then the column gather of the EXL3 branch (rank t -> columns 896 t ..)
            // (lin: the same GEMM on l->lu_bf[t]; with K31_NE_P12 on the slice's unpacked copy, or its 12-bit kernel for Mo <= 16)
            for (int t = 0; t < 8; t++) CK(lin(E, E->yn, Mo, K31_D, l->lu_bf[t], &l->lu_all[t], 896, E->up_g + (size_t)t * Mo * 896, 0));
            CK(hk_gather_cols(E->up_g, Mo, 896, 8, E->up + (size_t)r0 * K31_H, E->s));
            return 0;
        }
        const int gi = prep_group(E, &l->lu_all[0], 8);
        if (gi >= 0) {      // the 8 output slices folded side by side: one GEMM writes the up rows in place (no gather)
            const k31_engine* P = E->prep;
            CK(k31_exl3_fold_apply(&P->prep_tab[gi].f, P->prep_tab[gi].what, E->yn, K31_D, Mo, E->up + (size_t)r0 * K31_H, K31_H, 1,
                                   E->ws, (void*)E->cb, E->s));
            return 0;
        }
        for (int t = 0; t < 8; t++) CK(lin_pre_bf16(E, E->yn, Mo, &l->lu_all[t], E->up_g + (size_t)t * Mo * 896));
        CK(hk_gather_cols(E->up_g, Mo, 896, 8, E->up + (size_t)r0 * K31_H, E->s));
        return 0;
    }
    CK(k31_rmsnorm(E->ybf, l->lat_norm, M, K31_D, K31_EPS, E->yn, E->s));
    if (is_tp4(E) && l->h1) {
        const k31_exl3_mat* lu01[2] = {&l->nq[NQ_LU], &l->h1->nq[NQ_LU]};
        if (can_fold_ws(E, M, lu01, 2)) {
            CK(lin_fold_ws(E, lu01, 2, E->yn, K31_D, M, E->up_r, 1792, 1));
        } else {
            CK(lin_dual_concat_bf16(E, E->yn, M, K31_D,
                                    l->lat_up, &l->nq[NQ_LU], 896,
                                    l->h1->lat_up, &l->h1->nq[NQ_LU], 896,
                                    E->up_r, E->up_h0, E->up_h1));
        }
    } else {
        CK(lin(E, E->yn, M, K31_D, l->lat_up, &l->nq[NQ_LU], 896, E->up_r, 0));
    }
    return 0;
}
static int moe_up_coll(k31_engine* E, int L, int M) {
    if (g_tp4_zc.pp_moe_tail_done) { g_tp4_zc.pp_moe_tail_done = 0; return 0; }
    PM(P_AG_UP);
    const int up_w = is_tp4(E) ? 1792 : 896;
    // y = up + shared_experts(x); prefix = bf16(prefix + bf16(up + bf16(shared)))
    if (merged(E, M)) {      // latent-up all-gather with the residual epilogue
        if (E->pf_on) { k31_pf_region r[8]; int n = 0; pf_attn(E, L + 1, r, &n); CK(pf_issue(E, r, n)); }
        CK(k31_roce_allgather_cols_res(E->c->roce, E->up_r, 0, (size_t)M, (size_t)up_w * 2, E->part_bf, E->prefix, E->s));
        return 0;
    }
    if (E->sp) {      // prefix = bf16(prefix + bf16(up + bf16(shared))) on the own rows, then the next sub-block's input
        const int W = E->c->world, Mo = M / W;
        const size_t no = (size_t)M * K31_H / (size_t)W, o = (size_t)sp_r0(E, M) * K31_H;
        if (!E->m->latup_all) {
            cudaStream_t cs = cbeg(E);
            CK(comm_alltoall(E->c, E->up_r, E->up_g, (size_t)Mo * (size_t)up_w * 2, cs));
            cend(E);
            CK(hk_gather_cols(E->up_g, Mo, up_w, W, E->up + o, E->s));
        }
        PM(P_ADD);
        if (E->ps16_on) CK(hk_moe_residual_bf(E->prefix + o, E->up + o, E->rs16b, (int64_t)no, E->s));
        else CK(hk_moe_residual(E->prefix + o, E->up + o, E->rs32b, (int64_t)no, E->s));
        return sp_block_end(E, L, M);
    }
    CK(ag_cols(E, E->up_r, M, up_w, E->up_g, E->up));
    PM(P_ADD);
    CK(hk_moe_residual_bf(E->prefix, E->up, E->part_bf, (int64_t)M * K31_H, E->s));
    return 0;
}

// ---- one step as segments: each *_coll ends a compute segment with its collective(s)
static int step_begin(k31_engine* E, int M) {      // position and ids from the pinned staging buffers, embedding
    k31_model* m = E->m;
    PM(P_EMBED);
    CU(cudaMemcpyAsync(E->d_pos, E->h_pos, 4, cudaMemcpyHostToDevice, E->s));
    if (!E->mb_n && M <= 16 && E->d_tree && E->h_tree)
        CU(cudaMemcpyAsync(E->d_tree, E->h_tree, sizeof(k31_tree_dev), cudaMemcpyHostToDevice, E->s));
    if (E->mb_n) CU(cudaMemcpyAsync(E->d_mpos, E->h_mpos, (size_t)E->mb_c * 4, cudaMemcpyHostToDevice, E->s));      // batched decode
    if (E->mb_n && E->mb_blk) CU(cudaMemcpyAsync(E->d_mblk, E->h_mblk, (size_t)E->mb_c * 8, cudaMemcpyHostToDevice, E->s));   // their blocks
    if (E->long_ctx && M > 16) {      // positions of the 16-row select groups of this chunk
        for (int g = 0; g * 16 < M; g++) E->h_posg[g] = E->pos + g * 16;
        CU(cudaMemcpyAsync(E->d_posg, E->h_posg, (size_t)((M + 15) / 16) * 4, cudaMemcpyHostToDevice, E->s));
    }
    CU(cudaMemcpyAsync(E->ids, E->h_ids, (size_t)M * 4, cudaMemcpyHostToDevice, E->s));
    if (M <= 16 && E->d_xmask && E->h_xmask)
        CU(cudaMemcpyAsync(E->d_xmask, E->h_xmask, 16, cudaMemcpyHostToDevice, E->s));
    // embedding: each TP8 rank holds 20480 vocab rows (TP4 rank holds 2 disjoint 20480-row halves); others contribute zeros
    const int r0 = is_tp4(E) ? 2 * m->rank : m->rank;
    CK(hk_embed(E->ids, M, m->embed, r0 * K31_VOCAB_R, K31_VOCAB_R, E->prefix, E->s));
    if (is_tp4(E) && m->embed_h1) {
        CK(hk_embed(E->ids, M, m->embed_h1, (r0 + 1) * K31_VOCAB_R, K31_VOCAB_R, E->part_bf2, E->s));
        CK(k31_add_bf16(E->prefix, E->part_bf2, (size_t)M * K31_H, E->prefix, E->s));
    }
    cudaStream_t cs = cbeg(E);
    CK(comm_allreduce_bf16(E->c, E->prefix, (size_t)M * K31_H, cs));
    cend(E);
    const k31_engine* R = E->prep ? E->prep : E;
    if (R->vis_n > 0 && R->d_vis_emb) {
        const int c0 = E->pos, c1 = E->pos + M;
        for (int i = 0; i < R->vis_n; i++) {
            const k31_vis_span& sp = R->vis_spans[i];
            const int lo = c0 > sp.tok_pos0 ? c0 : sp.tok_pos0;
            const int hi = c1 < sp.tok_pos0 + sp.n_toks ? c1 : sp.tok_pos0 + sp.n_toks;
            if (lo < hi) {
                CU(cudaMemcpyAsync(
                    E->prefix + (size_t)(lo - c0) * K31_H,
                    R->d_vis_emb + (size_t)(sp.emb_off + (lo - sp.tok_pos0)) * K31_H,
                    (size_t)(hi - lo) * K31_H * sizeof(BF16),
                    cudaMemcpyDeviceToDevice, E->s));
            }
        }
    }
    E->nb_run = 0; E->pv_run = 1;
    return 0;
}

void eng_bind_vision(k31_engine* E, const BF16* d_vis_emb, const k31_vis_span* spans, int n_spans) {
    if (!E) return;
    if (!d_vis_emb || !spans || n_spans <= 0) {
        E->d_vis_emb = 0;
        E->vis_n = 0;
        return;
    }
    const int n = n_spans <= K31_VIS_MAX_SPANS ? n_spans : K31_VIS_MAX_SPANS;
    E->d_vis_emb = d_vis_emb;
    E->vis_n = n;
    memcpy(E->vis_spans, spans, (size_t)n * sizeof(k31_vis_span));
}
// input norm of a sub-block: RMSNorm(attn_res(prefix, block snapshots)); j = the column of weff in the model's matrix.
// Above 64 rows with snapshots present: the cached one-pass form (statistics made in layer_attn when a snapshot is taken).
static int attn_res_norm(k31_engine* E, const float* weff, int j, const BF16* norm_w, int M) {
    if (E->ar_cached && M > 64 && E->nb_run > 0)
        return k31_attn_res_norm_cached((const BF16* const*)E->blocks, E->nb_run, (const float* const*)E->ar_n2, (const float* const*)E->ar_dot,
                                        K31_AR_J, j, E->prefix, weff, K31_EPS, norm_w, K31_EPS, M, E->xn, E->s);
    return k31_attn_res_norm((const BF16* const*)E->blocks, E->nb_run, E->prefix, weff, K31_EPS, norm_w, K31_EPS, M, E->xn, E->s);
}

// ---- sequence-parallel residual stream (fwd.h): every op between a reduction and the next sub-block's input is
// row-local and all ranks would compute the same bits for all rows. In this mode a rank does it for its own rows
// [r0, r0 + M / world) only: they live at their place in the full-size buffers (prefix + r0 H, blocks[i] + r0 H, the
// statistics tables + r0), nothing else of those buffers is valid. Per sub-block: reduce-scatter of the partial sums
// (own rows) -> residual add -> attn_res + norm of the next sub-block (-> rs16) -> all-gather into xn. The wire carries
// what it did before (a reduce-scatter and a bf16 gather of [M, H]); the row-wise work is 1/world.
static int sp_r0(const k31_engine* E, int M) { return E->m->rank * (M / E->c->world); }
static int aux_call(k31_engine* E, int L, int M) {      // DSpark aux capture (fwd.h k31_aux_hook)
    if (E->mb_n) return k31_aux_hook_mb ? k31_aux_hook_mb(E, L, M) : 0;      // batched decode: every row into the drafter's staging
    if (!k31_aux_hook) return 0;
    if (E->sp && g_tp4_zc.pp_active) {
        const int Mc = M / 2, Mo = Mc / E->c->world, r = E->m->rank;
        CK(k31_aux_hook(E, L, r * Mo, Mo, 1));
        return k31_aux_hook(E, L, Mc + r * Mo, Mo, 1);
    }
    if (E->sp) return k31_aux_hook(E, L, sp_r0(E, M), M / E->c->world, 1);
    return k31_aux_hook(E, L, 0, M, 0);
}
// this rank's rows of RMSNorm(attn_res(prefix, snapshots)) for the sub-block with weight column j -> rs16
static int sp_norm_own(k31_engine* E, const float* weff, int j, const BF16* norm_w, int M) {
    const int Mo = M / E->c->world, r0 = sp_r0(E, M);
    const BF16* bl[8]; const float* n2[8]; const float* dt[8];
    for (int i = 0; i < E->nb_run; i++) {
        bl[i] = E->blocks[i] + (size_t)r0 * K31_H;
        n2[i] = Mo > 64 ? E->ar_n2[i] + r0 : 0; dt[i] = Mo > 64 ? E->ar_dot[i] + (size_t)r0 * 2 * K31_AR_J : 0;
    }
    const BF16* pre = E->prefix + (size_t)r0 * K31_H;
    if (E->ar_cached && Mo > 64 && E->nb_run > 0)
        return k31_attn_res_norm_cached(bl, E->nb_run, n2, dt, K31_AR_J, j, pre, weff, K31_EPS, norm_w, K31_EPS, Mo, E->rs16, E->s);
    return k31_attn_res_norm(bl, E->nb_run, pre, weff, K31_EPS, norm_w, K31_EPS, Mo, E->rs16, E->s);
}
static int sp_gather_xn(k31_engine* E, int M) {      // rs16 (own rows of the normed input) -> xn (all rows)
    PM(P_AG_XN);
    cudaStream_t cs = cbeg(E);
    CK(comm_allgather(E->c, E->rs16, E->xn, (size_t)(M / E->c->world) * K31_H * 2, cs));
    cend(E);
    return 0;
}
// the sub-block's sums are in the own prefix rows: input norm of the next layer's attention (with its snapshot at a
// block start) or the final norm, gathered into xn
static int sp_block_norm(k31_engine* E, int L, int M) {      // everything of sp_block_end but the gather: -> rs16
    const k31_model* m = E->m;
    PM(P_NORM);
    if (L + 1 < K31_LAYERS) {
        const k31_layer* ln = &m->L[L + 1];
        CK(sp_norm_own(E, ln->weff_attn, 2 * (L + 1), ln->in_norm, M));
        if ((L + 1) % K31_BLOCK == 0) {      // snapshot of the own rows and its statistics (as layer_attn does for all rows)
            const int Mo = M / E->c->world, r0 = sp_r0(E, M);
            BF16* b = E->blocks[E->nb_run] + (size_t)r0 * K31_H;
            CU(cudaMemcpyAsync(b, E->prefix + (size_t)r0 * K31_H, (size_t)Mo * K31_H * 2, cudaMemcpyDeviceToDevice, E->s));
            if (E->ar_cached && Mo > 64) {
                CK(k31_rowsumsq(b, Mo, E->ar_n2[E->nb_run] + r0, E->s));
                CK(gemm(E, b, Mo, K31_H, m->weff_hl, 2 * K31_AR_J, E->ar_dot[E->nb_run] + (size_t)r0 * 2 * K31_AR_J, 1));
            }
            E->nb_run++; E->pv_run = 0;
        }
    } else {
        CK(sp_norm_own(E, m->weff_out, 2 * K31_LAYERS, m->final_norm, M));
    }
    return 0;
}
static int sp_block_end(k31_engine* E, int L, int M) {
    CK(sp_block_norm(E, L, M));
    return sp_gather_xn(E, M);
}
// reduce-scatter of part_h and the residual add on the own rows (add = 0: the prefix restarts at a block start)
static int sp_reduce_own(k31_engine* E, int M, int add) {
    const size_t n = (size_t)M * K31_H, no = n / (size_t)E->c->world, o = (size_t)sp_r0(E, M) * K31_H;
    if (E->ps16_on) {      // bf16 partial sums (part_bf) -> the own rows' bf16 sums
        cudaStream_t c2 = cbeg(E);
        CK(comm_reduce_scatter_bf16(E->c, E->part_bf, n, E->rs16, c2));
        cend(E);
        if (add) CK(k31_add_bf16(E->prefix + o, E->rs16, no, E->prefix + o, E->s));
        else CU(cudaMemcpyAsync(E->prefix + o, E->rs16, no * 2, cudaMemcpyDeviceToDevice, E->s));
        return 0;
    }
    cudaStream_t cs = cbeg(E);
    CK(comm_reduce_scatter_f32(E->c, E->part_h, n, E->rs32, cs));
    cend(E);
    if (add) {
        CK(hk_f32_to_bf16(E->rs32, E->part_bf + o, (int64_t)no, E->s));
        CK(k31_add_bf16(E->prefix + o, E->part_bf + o, no, E->prefix + o, E->s));
    } else {
        CK(hk_f32_to_bf16(E->rs32, E->prefix + o, (int64_t)no, E->s));
    }
    return 0;
}

static int tp4_pp_norm_half(k31_engine* E, const float* weff, int j, const BF16* norm_w, int M, int half, BF16* dst) {
    const int Mc = M / 2, Mo = Mc / E->c->world, r0 = half * Mc + E->m->rank * Mo;
    const BF16* bl[8]; const float* n2[8]; const float* dt[8];
    for (int i = 0; i < E->nb_run; i++) {
        bl[i] = E->blocks[i] + (size_t)r0 * K31_H;
        n2[i] = Mo > 64 ? E->ar_n2[i] + r0 : 0;
        dt[i] = Mo > 64 ? E->ar_dot[i] + (size_t)r0 * 2 * K31_AR_J : 0;
    }
    const BF16* pre = E->prefix + (size_t)r0 * K31_H;
    if (E->ar_cached && Mo > 64 && E->nb_run > 0)
        return k31_attn_res_norm_cached(bl, E->nb_run, n2, dt, K31_AR_J, j, pre, weff, K31_EPS, norm_w, K31_EPS, Mo, dst, E->s);
    return k31_attn_res_norm(bl, E->nb_run, pre, weff, K31_EPS, norm_w, K31_EPS, Mo, dst, E->s);
}
static int tp4_pp_block_norm_half(k31_engine* E, int L, int M, int half, int b_snap, BF16* dst) {
    const k31_model* m = E->m;
    const int Mc = M / 2, Mo = Mc / E->c->world, r0 = half * Mc + E->m->rank * Mo;
    if (L + 1 < K31_LAYERS) {
        const k31_layer* ln = &m->L[L + 1];
        CK(tp4_pp_norm_half(E, ln->weff_attn, 2 * (L + 1), ln->in_norm, M, half, dst));
        if (b_snap >= 0) {
            BF16* b = E->blocks[b_snap] + (size_t)r0 * K31_H;
            CU(cudaMemcpyAsync(b, E->prefix + (size_t)r0 * K31_H, (size_t)Mo * K31_H * 2, cudaMemcpyDeviceToDevice, E->s));
            if (E->ar_cached && Mo > 64) {
                CK(k31_rowsumsq(b, Mo, E->ar_n2[b_snap] + r0, E->s));
                CK(gemm(E, b, Mo, K31_H, m->weff_hl, 2 * K31_AR_J, E->ar_dot[b_snap] + (size_t)r0 * 2 * K31_AR_J, 1));
            }
        }
    } else {
        CK(tp4_pp_norm_half(E, m->weff_out, 2 * K31_LAYERS, m->final_norm, M, half, dst));
    }
    return 0;
}
static int tp4_pp_oproj_and_coll(k31_engine* E, int L, int M, const k31_exl3_mat* q0, const k31_exl3_mat* q1, const BF16* X01,
                                 const k31_exl3_fold* pre_f, const void* pre_wf) {
    tp4_zcoll_state* zc = tp4_zc_get(E);
    if (!zc) return -1;
    const k31_layer* l = &E->m->L[L];
    const int Mc = M / 2, Mo = Mc / E->c->world;
    const int r0_0 = E->m->rank * Mo, r0_1 = Mc + E->m->rank * Mo;
    const size_t nh = (size_t)Mc * K31_H, no = (size_t)Mo * K31_H;
    const int add = E->pv_run;

    // 1. Fold [q0 ; q1] ONCE (or reuse Step-5 pre-folded matrix!) and launch Half-0 o_proj GEMM on E->s
    k31_exl3_fold f0, f1;
    const k31_exl3_fold* pf = pre_f;
    const void* wf = pre_wf;
    if (!pf || !wf) {
        const size_t hb = (size_t)q0->k * (size_t)q0->n * 2;
        CK(k31_exl3_fold_prepare(&q0, 1, K31_FOLD_BF16, E->ws, &f0, E->s));
        CK(k31_exl3_fold_prepare(&q1, 1, K31_FOLD_BF16, (char*)E->ws + hb, &f1, E->s));
        f0.k = 2 * q0->k;
        pf = &f0;
        wf = E->ws;
    }
    CK(k31_exl3_fold_apply(pf, wf, X01, 2 * K31_A_R, Mc, E->part_bf, K31_H, 1, 0, (void*)E->cb, E->s));
    CU(cudaEventRecord(zc->ev_pp[0], E->s));

    // 2. Fork Half-0 ReduceScatter onto high-priority E->zstream CONCURRENTLY with Half-1 o_proj GEMM on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[0], 0));
    CK(comm_reduce_scatter_bf16(E->c, E->part_bf, nh, E->rs16, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[1], E->zstream));

    CK(k31_exl3_fold_apply(pf, wf, X01 + (size_t)Mc * (2 * K31_A_R), 2 * K31_A_R, Mc,
                           E->part_bf + nh, K31_H, 1, 0, (void*)E->cb, E->s));
    CU(cudaEventRecord(zc->ev_pp[2], E->s));

    // 3. Fork Half-1 ReduceScatter onto E->zstream CONCURRENTLY with Half-0 residual + norm on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[2], 0));
    CK(comm_reduce_scatter_bf16(E->c, E->part_bf + nh, nh, E->rs16b, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[3], E->zstream));

    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[1], 0));
    if (add) CK(k31_add_bf16(E->prefix + (size_t)r0_0 * K31_H, E->rs16, no, E->prefix + (size_t)r0_0 * K31_H, E->s));
    else     CU(cudaMemcpyAsync(E->prefix + (size_t)r0_0 * K31_H, E->rs16, no * 2, cudaMemcpyDeviceToDevice, E->s));
    CK(tp4_pp_norm_half(E, l->weff_mlp, 2 * L + 1, l->post_norm, M, 0, E->part_bf2));
    CU(cudaEventRecord(zc->ev_pp[4], E->s));

    // 4. Fork Half-0 AllGather(xn[0..Mc)) onto E->zstream CONCURRENTLY with Half-1 residual + norm on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[4], 0));
    CK(comm_allgather(E->c, E->part_bf2, E->xn, no * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[5], E->zstream));

    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[3], 0));
    if (add) CK(k31_add_bf16(E->prefix + (size_t)r0_1 * K31_H, E->rs16b, no, E->prefix + (size_t)r0_1 * K31_H, E->s));
    else     CU(cudaMemcpyAsync(E->prefix + (size_t)r0_1 * K31_H, E->rs16b, no * 2, cudaMemcpyDeviceToDevice, E->s));
    E->pv_run = 1;
    CK(tp4_pp_norm_half(E, l->weff_mlp, 2 * L + 1, l->post_norm, M, 1, E->part_bf2 + no));
    CU(cudaEventRecord(zc->ev_pp[6], E->s));

    // 5. Fork Half-1 AllGather(xn[Mc..M)) onto E->zstream (will overlap moe_front weight fold + Half-0 router/lat_down!)
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[6], 0));
    CK(comm_allgather(E->c, E->part_bf2 + no, E->xn + nh, no * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[7], E->zstream));

    zc->pp_att_done = 1;
    zc->pp_xn_inflight = 2;
    return 0;
}
static int tp4_pp_dense_or_fallback_coll(k31_engine* E, int L, int M, int is_attn) {
    tp4_zcoll_state* zc = tp4_zc_get(E);
    if (!zc) return -1;
    const k31_layer* l = &E->m->L[L];
    const int Mc = M / 2, Mo = Mc / E->c->world;
    const int r0_0 = E->m->rank * Mo, r0_1 = Mc + E->m->rank * Mo;
    const size_t nh = (size_t)Mc * K31_H, no = (size_t)Mo * K31_H;
    const int add = is_attn ? E->pv_run : 1;
    const int b_snap = (!is_attn && (L + 1) < K31_LAYERS && ((L + 1) % K31_BLOCK) == 0) ? E->nb_run : -1;

    CK(tp4_pp_rs_2half_bf16(E->c, E->part_bf, M, K31_H, E->rs16b, E->s));
    if (add) {
        CK(k31_add_bf16(E->prefix + (size_t)r0_0 * K31_H, E->rs16b,      no, E->prefix + (size_t)r0_0 * K31_H, E->s));
        CK(k31_add_bf16(E->prefix + (size_t)r0_1 * K31_H, E->rs16b + no, no, E->prefix + (size_t)r0_1 * K31_H, E->s));
    } else {
        CU(cudaMemcpyAsync(E->prefix + (size_t)r0_0 * K31_H, E->rs16b,      no * 2, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaMemcpyAsync(E->prefix + (size_t)r0_1 * K31_H, E->rs16b + no, no * 2, cudaMemcpyDeviceToDevice, E->s));
    }
    if (is_attn) {
        E->pv_run = 1;
        CK(tp4_pp_norm_half(E, l->weff_mlp, 2 * L + 1, l->post_norm, M, 0, E->part_bf2));
        CK(tp4_pp_norm_half(E, l->weff_mlp, 2 * L + 1, l->post_norm, M, 1, E->part_bf2 + no));
    } else {
        CK(tp4_pp_block_norm_half(E, L, M, 0, b_snap, E->part_bf2));
        CK(tp4_pp_block_norm_half(E, L, M, 1, b_snap, E->part_bf2 + no));
        if (b_snap >= 0) { E->nb_run++; E->pv_run = 0; }
    }
    if (ncclGroupStart() != ncclSuccess) return -1;
    int bad = comm_allgather(E->c, E->part_bf2,      E->xn,      no * 2, E->s) != 0;
    bad    |= comm_allgather(E->c, E->part_bf2 + no, E->xn + nh, no * 2, E->s) != 0;
    bad    |= ncclGroupEnd() != ncclSuccess;
    return bad ? -1 : 0;
}
static int tp4_pp_moe_tail(k31_engine* E, int L, int M) {
    tp4_zcoll_state* zc = tp4_zc_get(E);
    k31_layer* l = &E->m->L[L];
    if (!zc || !l->h1) return -1;
    const k31_exl3_mat* lu01[2] = {&l->nq[NQ_LU], &l->h1->nq[NQ_LU]};
    if (!can_fold_ws(E, M, lu01, 2)) return -1;

    const int W = E->c->world, Mc = M / 2, Mo = Mc / W;
    const int r0_0 = E->m->rank * Mo, r0_1 = Mc + E->m->rank * Mo;
    const size_t nd_h = (size_t)Mc * K31_D, nh = (size_t)Mc * K31_H, no = (size_t)Mo * K31_H;
    const int up_w = 1792;
    const int b_snap = ((L + 1) < K31_LAYERS && ((L + 1) % K31_BLOCK) == 0) ? E->nb_run : -1;

    PM(P_AR_MOE);
    const int skip_cast = g_tp4_zc.ybf_ready;
    g_tp4_zc.ybf_ready = 0;
    if (!skip_cast) CK(hk_f32_to_bf16(E->y32, E->ybf, (int64_t)M * K31_D, E->s));
    CU(cudaEventRecord(zc->ev_pp[0], E->s));

    // 1. Fork Half-0 & Half-1 AllReduce(ybf) onto E->zstream CONCURRENTLY while E->s folds [lat_up0, lat_up1] ONCE into E->ws!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[0], 0));
    CK(comm_allreduce_bf16(E->c, E->ybf, nd_h, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[1], E->zstream));
    CK(comm_allreduce_bf16(E->c, E->ybf + nd_h, nd_h, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[2], E->zstream));

    PM(P_LATUP);
    k31_exl3_fold f_lu;
    CK(k31_exl3_fold_prepare(lu01, 2, E->fold_fmt, E->ws, &f_lu, E->s));

    // 2. Half-0 RMSNorm + lat_up GEMM on E->s (CONCURRENT with Half-1 AllReduce(ybf) on E->zstream!)
    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[1], 0));
    CK(k31_rmsnorm(E->ybf, l->lat_norm, Mc, K31_D, K31_EPS, E->yn, E->s));
    CK(k31_exl3_fold_apply(&f_lu, E->ws, E->yn, K31_D, Mc, E->up_r, up_w, 1, 0, (void*)E->cb, E->s));
    CU(cudaEventRecord(zc->ev_pp[3], E->s));

    // 3. Fork Half-0 AllToAll(up_r) onto E->zstream CONCURRENTLY with Half-1 RMSNorm + lat_up GEMM on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[3], 0));
    CK(comm_alltoall(E->c, E->up_r, E->up_g, (size_t)Mo * (size_t)up_w * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[4], E->zstream));

    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[2], 0));
    CK(k31_rmsnorm(E->ybf + nd_h, l->lat_norm, Mc, K31_D, K31_EPS, E->yn + nd_h, E->s));
    CK(k31_exl3_fold_apply(&f_lu, E->ws, E->yn + nd_h, K31_D, Mc, E->up_r + (size_t)Mc * up_w, up_w, 1, 0, (void*)E->cb, E->s));
    CU(cudaEventRecord(zc->ev_pp[5], E->s));

    // 4. Fork Half-1 AllToAll(up_r) onto E->zstream CONCURRENTLY with Half-0 gather + residual + block_norm on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[5], 0));
    CK(comm_alltoall(E->c, E->up_r + (size_t)Mc * up_w, E->up_g + nh, (size_t)Mo * (size_t)up_w * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[6], E->zstream));

    if (zc->sh_inflight) {
        zc->sh_inflight = 0;
        CU(cudaStreamWaitEvent(E->s, zc->ev_sh_done, 0));
    }
    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[4], 0));
    CK(hk_gather_cols(E->up_g, Mo, up_w, W, E->up + (size_t)r0_0 * K31_H, E->s));
    CK(hk_moe_residual_bf(E->prefix + (size_t)r0_0 * K31_H, E->up + (size_t)r0_0 * K31_H, E->rs16b, (int64_t)no, E->s));
    CK(tp4_pp_block_norm_half(E, L, M, 0, b_snap, E->part_bf2));
    CU(cudaEventRecord(zc->ev_pp[7], E->s));

    // 5. Fork Half-0 AllGather(xn) onto E->zstream CONCURRENTLY with Half-1 gather + residual + block_norm on E->s!
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[7], 0));
    CK(comm_allgather(E->c, E->part_bf2, E->xn, no * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[8], E->zstream));

    CU(cudaStreamWaitEvent(E->s, zc->ev_pp[6], 0));
    CK(hk_gather_cols(E->up_g + nh, Mo, up_w, W, E->up + (size_t)r0_1 * K31_H, E->s));
    CK(hk_moe_residual_bf(E->prefix + (size_t)r0_1 * K31_H, E->up + (size_t)r0_1 * K31_H, E->rs16b + no, (int64_t)no, E->s));
    CK(tp4_pp_block_norm_half(E, L, M, 1, b_snap, E->part_bf2 + no));
    if (b_snap >= 0) { E->nb_run++; E->pv_run = 0; }
    CU(cudaEventRecord(zc->ev_pp[9], E->s));

    // 6. Fork Half-1 AllGather(xn) onto E->zstream
    CU(cudaStreamWaitEvent(E->zstream, zc->ev_pp[9], 0));
    CK(comm_allgather(E->c, E->part_bf2 + no, E->xn + nh, no * 2, E->zstream));
    CU(cudaEventRecord(zc->ev_pp[10], E->zstream));

    if (L + 1 < K31_LAYERS) {
        zc->pp_xn_inflight = 1;
    } else {
        CU(cudaStreamWaitEvent(E->s, zc->ev_pp[10], 0));
        zc->pp_xn_inflight = 0;
    }
    zc->pp_moe_tail_done = 1;
    return 0;
}

static int layer_attn(k31_engine* E, int L, int M) {           // attention half up to this rank's partial sums
    if (g_tp4_zc.pp_xn_inflight == 1 && !(tp4_bgfold_on() > 0 && E->sp && L > 0)) {
        g_tp4_zc.pp_xn_inflight = 0;
        CU(cudaStreamWaitEvent(E->s, g_tp4_zc.ev_pp[10], 0));
    }
    k31_layer* l = &E->m->L[L];
    k31_trace_L = L; k31_trace_op = "attn_res/norm";
    PM(P_NORM);
    // input_layernorm(attn_res(prefix, blocks)) in one kernel (nb = 0: plain RMSNorm of the prefix).
    // Sequence-parallel steps made xn (and the snapshot) at the end of the previous layer (sp_block_end).
    if (!(E->sp && L > 0)) CK(attn_res_norm(E, l->weff_attn, 2 * L, l->in_norm, M));
    if (L % K31_BLOCK == 0 && !(E->sp && L > 0)) {
        CU(cudaMemcpyAsync(E->blocks[E->nb_run], E->prefix, (size_t)M * K31_H * 2, cudaMemcpyDeviceToDevice, E->s));
        if (E->ar_cached && M > 64) {      // the snapshot's statistics for every later attn_res (one pass, two bf16 GEMMs)
            CK(k31_rowsumsq(E->blocks[E->nb_run], M, E->ar_n2[E->nb_run], E->s));
            CK(gemm(E, E->blocks[E->nb_run], M, K31_H, E->m->weff_hl, 2 * K31_AR_J, E->ar_dot[E->nb_run], 1));
        }
        E->nb_run++; E->pv_run = 0;
    }
    k31_trace_op = l->mla ? "mla" : "kda";
    if (l->mla) CK(attention_mla(E, L, M)); else CK(attention_kda(E, L, M));
    return 0;
}
static int layer_attn_coll(k31_engine* E, int L, int M) {
    PM(P_AR_ATT);
    if (E->pf_on && merged(E, M)) {
        const k31_layer* l = &E->m->L[L];
        k31_pf_region r[8]; int n = 0;
        if (l->moe) {
            if (g_rem_p12.on && g_rem_p12.router[L].data)
                pf_add(r, &n, g_rem_p12.router[L].data, k31_p12_data_bytes(g_rem_p12.router[L].n, g_rem_p12.router[L].k), PF_ALL);
            else {
                pf_add(r, &n, l->router_wb, (size_t)112 * K31_H * 2, PF_ALL);
                if (is_tp4(E) && l->h1) pf_add(r, &n, l->h1->router_wb, (size_t)112 * K31_H * 2, PF_ALL);
            }
            if (l->nq[NQ_LD].trellis) pf_add(r, &n, l->nq[NQ_LD].trellis, tbytes(&l->nq[NQ_LD]), PF_ALL);
            else pf_ne(E, l, NQ_LD, l->lat_down, (size_t)448 * K31_H * 2, pf_bf16() ? PF_ALL : PF_HEAD, r, &n);
            if (is_tp4(E) && l->h1) {
                if (l->h1->nq[NQ_LD].trellis) pf_add(r, &n, l->h1->nq[NQ_LD].trellis, tbytes(&l->h1->nq[NQ_LD]), PF_ALL);
                else pf_add(r, &n, l->h1->lat_down, (size_t)448 * K31_H * 2, pf_bf16() ? PF_ALL : PF_HEAD);
            }
        } else {
            if (l->nq[NQ_DG].trellis) pf_add(r, &n, l->nq[NQ_DG].trellis, tbytes(&l->nq[NQ_DG]), PF_HEAD);
            else if (pf_bf16()) pf_ne(E, l, NQ_DG, l->mlp_gate, (size_t)4224 * K31_H * 2, 2 * pf_bf16_head(), r, &n);
            if (l->nq[NQ_DU].trellis) pf_add(r, &n, l->nq[NQ_DU].trellis, tbytes(&l->nq[NQ_DU]), PF_HEAD);
            else if (pf_bf16()) pf_ne(E, l, NQ_DU, l->mlp_up, (size_t)4224 * K31_H * 2, 2 * pf_bf16_head(), r, &n);
        }
        CK(pf_issue(E, r, n));
    }
    if (E->sp) {      // own rows: the sum, the residual add and the MLP half's input norm; xn gathered
        if (g_tp4_zc.pp_active) {
            if (g_tp4_zc.pp_att_done) { g_tp4_zc.pp_att_done = 0; return 0; }
            return tp4_pp_dense_or_fallback_coll(E, L, M, 1);
        }
        const k31_layer* l = &E->m->L[L];
        CK(sp_reduce_own(E, M, E->pv_run));
        E->pv_run = 1;
        PM(P_NORM);
        CK(sp_norm_own(E, l->weff_mlp, 2 * L + 1, l->post_norm, M));
        return sp_gather_xn(E, M);
    }
    CK(reduce_into_prefix(E, M, E->pv_run));        // prefix += bf16(attn), or prefix = bf16(attn) at a block start
    E->pv_run = 1;
    return 0;
}
static int layer_mlp(k31_engine* E, int L, int M) {            // MLP half up to its first collective
    k31_layer* l = &E->m->L[L];
    k31_trace_op = "mlp";
    PM(P_NORM);
    if (!E->sp) CK(attn_res_norm(E, l->weff_mlp, 2 * L + 1, l->post_norm, M));      // sequence-parallel: layer_attn_coll made xn
    if (l->moe) CK(moe_front(E, L, M)); else CK(dense_front(E, L, M));
    return 0;
}
static int layer_mlp_coll(k31_engine* E, int L, int M) {
    if (E->m->L[L].moe) return moe_front_coll(E, L, M);
    PM(P_AR_DENSE);
    if (E->sp) {
        if (g_tp4_zc.pp_active) return tp4_pp_dense_or_fallback_coll(E, L, M, 0);
        CK(sp_reduce_own(E, M, 1));
        return sp_block_end(E, L, M);
    }
    if (E->pf_on && merged(E, M)) { k31_pf_region r[8]; int n = 0; pf_attn(E, L + 1, r, &n); CK(pf_issue(E, r, n)); }
    CK(reduce_into_prefix(E, M, 1));
    return 0;
}
static int step_end(k31_engine* E, int M, int want_next) {     // final norm (-> xn) and the greedy head
    k31_model* m = E->m;
    k31_trace_L = K31_LAYERS; k31_trace_op = "head";
    PM(P_HEAD);
    if (!E->sp) CK(attn_res_norm(E, m->weff_out, 2 * K31_LAYERS, m->final_norm, M));      // sequence-parallel: sp_block_end made xn
    if (want_next) {
        if (is_tp4(E) && (m->head_h1 || m->head_q_h1.trellis)) {
            const int r0 = 2 * m->rank;
            CK(lin(E, E->xn, M, K31_H, m->head, &m->head_q, K31_VOCAB_R, E->logits_h0, 0));
            CK(hk_mask_special(E->logits_h0, M, K31_VOCAB_R, r0 * K31_VOCAB_R, E->d_xmask, E->s));
            CK(hk_argmax_key(E->logits_h0, M, K31_VOCAB_R, r0 * K31_VOCAB_R, E->amax_key, E->s));
            CK(lin(E, E->xn, M, K31_H, m->head_h1, &m->head_q_h1, K31_VOCAB_R, E->logits_h1, 0));
            CK(hk_mask_special(E->logits_h1, M, K31_VOCAB_R, (r0 + 1) * K31_VOCAB_R, E->d_xmask, E->s));
            CK(hk_argmax_key(E->logits_h1, M, K31_VOCAB_R, (r0 + 1) * K31_VOCAB_R, E->amax_key_h1, E->s));
            CK(tp4_max_u64(E->amax_key, E->amax_key_h1, M, E->s));
            CK(tp4_concat_cols_bf16(E->logits_h0, E->logits_h1, M, K31_VOCAB_R, K31_VOCAB_R, E->logits, E->s));
        } else {
            CK(lin(E, E->xn, M, K31_H, m->head, &m->head_q, K31_VOCAB_R, E->logits, 0));
            CK(hk_mask_special(E->logits, M, K31_VOCAB_R, m->rank * K31_VOCAB_R, E->d_xmask, E->s));
            CK(hk_argmax_key(E->logits, M, K31_VOCAB_R, m->rank * K31_VOCAB_R, E->amax_key, E->s));
        }
        cudaStream_t cs = cbeg(E);
        CK(comm_allgather(E->c, E->amax_key, E->amax_keys, (size_t)M * 8, cs));
        cend(E);
        CK(hk_argmax_pick(E->amax_keys, M, E->c->world, E->next_d, E->s));
        CU(cudaMemcpyAsync(E->h_next, E->next_d, (size_t)M * 4, cudaMemcpyDeviceToHost, E->s));
    }
    PM(P_END);
    return 0;
}

// Enqueue the forward of the M rows staged in the pinned buffers E->h_ids / E->h_pos. For M <= 16 with the device-driven
// paths nothing here depends on host state that changes between calls and nothing synchronizes, so the whole sequence
// can be captured into a CUDA graph. Leaves the final normalized hidden in E->xn and (want_next) the greedy next tokens
// in the pinned E->h_next.
static int fwd_enqueue(k31_engine* E, int M, int want_next) {
    g_tp4_zc.fg_inflight = 0;
    g_tp4_zc.sh_inflight = 0;
    g_tp4_zc.pf_nvme_active = -1;
    g_tp4_zc.early_topk_layer = -1;
    g_tp4_zc.ybf_ready = 0;
    g_tp4_zc.pp_active = tp4_pp_want(E, M) ? 1 : 0;
    g_tp4_zc.pp_att_done = 0;
    g_tp4_zc.pp_xn_inflight = 0;
    g_tp4_zc.pp_moe_tail_done = 0;
    g_tp4_zc.sh_prefolded = -1;
    k31_model* m = E->m;
    CK(step_begin(E, M));
    if (M > 16 && m->s8) CK(s8_tier_prefill_wave_begin(m, E->s, M));
    for (int L = 0; L < K31_LAYERS; L++) {
        CK(layer_attn(E, L, M)); CK(layer_attn_coll(E, L, M));
        CK(mb_nan_check(E, L, 0, M));
        CK(layer_mlp(E, L, M)); CK(layer_mlp_coll(E, L, M));
        if (m->L[L].moe) {
            CK(moe_experts(E, L, M)); CK(moe_reduce(E, L, M));
            CK(moe_up(E, L, M)); CK(moe_up_coll(E, L, M));
            CK(aux_call(E, L, M));
        }
        CK(mb_nan_check(E, L, 1, M));
        if (E->dump_dir && E->dump_L[L] && m->rank == 0) {
            k31_trace_op = "dump";
            std::vector<uint16_t> h((size_t)M * K31_H);
            CU(cudaMemcpyAsync(&h[0], E->prefix, (size_t)M * K31_H * 2, cudaMemcpyDeviceToHost, E->s));
            CU(cudaStreamSynchronize(E->s));
            char path[512]; snprintf(path, sizeof path, "%s/row%d_L%02d.bin", E->dump_dir, E->dump_row, L);
            FILE* f = fopen(path, "wb"); if (f) { fwrite(&h[0], 2, h.size(), f); fclose(f); }
        }
    }
    CK(step_end(E, M, want_next));
    return 0;
}

// ---- pipelined chunked prefill (see fwd.h)
static int shadow_init(k31_engine* E) {
    E->shadow = (k31_engine*)calloc((size_t)E->pipe_chunks, sizeof(k31_engine));
    if (!E->shadow) return -1;
    {   // the collective stream gets the greatest priority: its (few, long-lived) NCCL blocks must not queue behind the
        // block backlog of the chunks' compute kernels, or the wire idles while they run (K31_PIPE_PRIO=0: default priority)
        int least = 0, greatest = 0;
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        int prio = (getenv("K31_PIPE_PRIO") && !strcmp(getenv("K31_PIPE_PRIO"), "0")) ? 0 : greatest;
        CU(cudaStreamCreateWithPriority(&E->zstream, cudaStreamNonBlocking, prio));
        if (E->m->rank == 0) fprintf(stderr, "[rank 0] collective stream priority %d (range least %d .. greatest %d)\n", prio, least, greatest);
    }
    if (E->async_on) {      // asynchronous collectives: 3 slots a chunk in a second pinned region (collective: every rank here)
        const int W = E->c->world, Mc = E->pipe_rows;
        // DCP prefill in the wave (measure 1, fwd.h dcp_async): 3 more slots a chunk; K31_DCP_ASYNC=0: the NCCL calls
        // (D < world: the DCP slots limited to the group, k31_roce_async_group). K31_DCP_ASYNC=1 on, 0 off;
        // unset: on for D >= 4 (chain 52, 131K: D = 8 155 -> 125 s, D = 4 123.7 -> 116.9 s, D = 2 113.7 -> 118.2 s: the
        // four steps cost more than the one-peer NCCL exchanges of D = 2)
        const char* dae = getenv("K31_DCP_ASYNC");
        const int dasy = E->dcp > 1 && (dae ? atoi(dae) > 0 : E->dcp >= 4);
        const int nps = AS_N + (dasy ? 3 : 0);
        if (!E->c->roce || !E->m->latup_all || !E->sp_on || !E->ps16_on || E->pipe_chunks > K31_ROCE_ASLOTS / nps || E->pipe_chunks > K31_MOE_Y16_MAX ||
            Mc % W || E->pipe_waves > 1) {
            if (E->async_on == 2) {      // default, not asked for: run the NCCL path
                if (E->m->rank == 0) fprintf(stderr, "[rank 0] asynchronous collectives not possible with this configuration: NCCL path\n");
                if (E->m->rank == 0 && !E->m->latup_all)
                    fprintf(stderr, "[rank 0]   (no latent-up slices of all ranks: index.latup.json for EXL3-5 non-experts, index.latup.bf16.json for BF16 ones, K31_SP_T1=0 leaves them out)\n");
                E->async_on = 0;
                goto async_done;
            }
            fprintf(stderr, "[rank %d] K31_ASYNC needs our RoCE path, K31_SP with the latent-up slices, K31_PS16, <= %d chunks a wave of rows divisible by %d and one wave in flight\n",
                    E->m->rank, K31_ROCE_ASLOTS / nps, W);
            return -1;
        }
        size_t sb[K31_ROCE_ASLOTS], rb[K31_ROCE_ASLOTS];
        for (int c = 0; c < E->pipe_chunks; c++) {
            sb[AS_R(c)] = (size_t)Mc * K31_H * 2;           rb[AS_R(c)] = (size_t)(Mc / W) * K31_H * 2;       // attention / shared / dense sums
            sb[AS_X(c)] = (size_t)(Mc / W) * K31_H * 2;     rb[AS_X(c)] = sb[AS_X(c)];                        // normed input, own rows
            sb[AS_F(c)] = (size_t)Mc * (448 + 1024);        rb[AS_F(c)] = sb[AS_F(c)];                        // router logits / candidates + latent slice
            sb[AS_S(c)] = (size_t)(Mc / W + 32) * K31_DSA_TOPK * 4; rb[AS_S(c)] = sb[AS_S(c)];                // indexer selections of the own groups
            sb[AS_M(c)] = (size_t)Mc * K31_D * 2;           rb[AS_M(c)] = (size_t)(Mc / W) * K31_D * 2;       // routed experts' sums
        }
        if (dasy) {      // per chunk: candidates [W][pos Mm x 2048 | key Mm x 2048 | count Mm], queries, partials [W][M x 1536 bf16 | M x 12 fp32]
            E->as_dbase = AS_N * E->pipe_chunks;
            const size_t Mm = (size_t)(((Mc + 15) / 16 + W - 1) / W) * 16, TB = Mm * K31_DSA_TOPK * 4, CH = 2 * TB + Mm * 4;
            const size_t QB = (size_t)Mc * K31_HEADS_R * K31_QHD * 2, PB = (size_t)Mc * (K31_A_R * 2 + K31_HEADS_R * 4);
            size_t tot = 0;
            for (int c = 0; c < E->pipe_chunks; c++) {
                const int b = E->as_dbase + 3 * c;
                sb[b] = (size_t)W * CH; rb[b] = CH;
                sb[b + 1] = QB; rb[b + 1] = QB;
                sb[b + 2] = (size_t)W * PB; rb[b + 2] = PB;
                for (int k = 0; k < 3; k++) tot += sb[b + k] + (size_t)2 * W * rb[b + k];
            }
            if (E->m->rank == 0) fprintf(stderr, "[rank 0] DCP prefill in the asynchronous wave: 3 more slots a chunk, %.2f GB pinned a rank\n", tot / 1e9);
        }
        int ns = nps * E->pipe_chunks;
        if (E->dcp > 1 && ns < K31_ROCE_ASLOTS) {      // measures 2 / 3: the decode scatter of the partials (latent or post-v)
            const size_t PBL = (size_t)16 * (K31_HEADS_R * K31_KVLORA * 2 + K31_HEADS_R * 4);
            E->as_ddec = ns; sb[ns] = (size_t)W * PBL; rb[ns] = PBL; ns++;
        }
        if (E->dcp > 1 && E->dcp < W && ns < K31_ROCE_ASLOTS) {      // measure 3, groups: decode candidates [+ qabs or q_b rows]
            const size_t CBQ = ((size_t)2 * 16 * K31_DSA_TOPK + 16) * 4 + (size_t)16 * K31_HEADS_R * 576 * 2;
            E->as_dcand = ns; sb[ns] = CBQ; rb[ns] = CBQ; ns++;
        }
        if (k31_roce_async_init(E->c->roce, ns, sb, rb)) { fprintf(stderr, "[rank %d] K31_ASYNC: slot setup failed\n", E->m->rank); return -1; }
        if (E->dcp > 1 && E->dcp < W) {      // the DCP slots carry their payloads inside the group only (AS_S stays the world)
            const int g0 = (E->m->rank / E->dcp) * E->dcp;
            int bad = 0;
            if (dasy) for (int c = 0; c < E->pipe_chunks; c++) for (int k = 0; k < 3; k++) bad |= k31_roce_async_group(E->c->roce, E->as_dbase + 3 * c + k, g0, E->dcp);
            if (E->as_ddec >= 0) bad |= k31_roce_async_group(E->c->roce, E->as_ddec, g0, E->dcp);
            if (E->as_dcand >= 0) bad |= k31_roce_async_group(E->c->roce, E->as_dcand, g0, E->dcp);
            if (bad) { fprintf(stderr, "[rank %d] DCP: group slots failed\n", E->m->rank); return -1; }
            const int dn = getenv("K31_DCP_NCCL") && atoi(getenv("K31_DCP_NCCL")) > 0;
            if (E->m->rank == 0) fprintf(stderr, "[rank 0] DCP %d: group slots on our RoCE: prefill steps in the wave %s, decode exchanges %s\n", E->dcp,
                                         dasy ? "on" : "off (NCCL)", dn ? "off (K31_DCP_NCCL=1)" : "on");
        }
        E->dcp_async = dasy;
    }
async_done:
    for (int i = 0; i < E->pipe_chunks; i++) {
        k31_engine* X = &E->shadow[i];
        memcpy((void*)X, (const void*)E, sizeof *X);     // model, comm, sequence states and caches, flags
        X->p12_tmp = 0; X->p12_head_tmp = 0;             // (P12) its own unpack buffers, on first use
        X->tp4_ws_h1 = 0; X->tp4_ws_h1_bytes = 0; X->tp4_s_h1 = 0; memset(X->tp4_evs, 0, sizeof X->tp4_evs);
        X->shadow = 0; X->pipe_chunks = 1; X->prof_on = 0; X->dump_dir = 0; X->graph_on = 0; X->spec_on = 0; X->pex = 0;
        X->xl_log = 0; X->xl_log_d = 0; X->xl_wlog = 0; X->xl_wlog_d = 0; X->xl_all = 1;   // (K31_XLIVE) a chunk's picks are counted, never logged
        memset(X->gexec, 0, sizeof X->gexec); memset(X->gexec_rb, 0, sizeof X->gexec_rb);
        X->Mmax = E->pipe_rows;
        X->dcp_rows = X->Mmax;                           // DCP buffers for the chunk's rows
        if (E->prof_on >= 2) X->prof_root = E;
        if (E->prof_on == 2) X->prof_on = 2;
        if (E->prof_on == 2 || E->async_on) X->s = E->s;      // wave profile / asynchronous collectives: one stream for the whole wave
        else CU(cudaStreamCreateWithFlags(&X->s, cudaStreamNonBlocking));
        if (E->m->n_mix1 && k31_moe_mix_prepare(X->s)) return -1;      // (K31_XMIX)
        CB(cublasCreate(&X->cb)); CB(cublasSetStream(X->cb, X->s)); CB(cublasSetMathMode(X->cb, CUBLAS_DEFAULT_MATH));
        if (alloc_scratch(X, X->Mmax)) { fprintf(stderr, "[rank %d] shadow %d: scratch allocation failed\n", E->m->rank, i); return -1; }
        if (i == 0 && E->async_on && E->c->roce) {
            const int want_rp12 = getenv("K31_ROCE_P12") ? atoi(getenv("K31_ROCE_P12")) : 7;
            if (want_rp12 > 0) {
                if (k31_roce_p12_selftest(E->s) == 0) {
                    g_roce_p12_mask = want_rp12 & 7;
                    if (E->m->rank == 0)
                        fprintf(stderr, "[rank 0] RoCE TP8 switch lossless 12-bit (ROCE12): mask=0x%x (AS_X=%d AS_R=%d AS_M=%d, -18.75%% wire bytes, selftest bit-exact OK)\n",
                                g_roce_p12_mask, g_roce_p12_mask & 1, (g_roce_p12_mask >> 1) & 1, (g_roce_p12_mask >> 2) & 1);
                } else if (E->m->rank == 0) {
                    fprintf(stderr, "[rank 0] WARNING: ROCE12 selftest failed, keeping BF16 RoCE\n");
                }
            }
        }
        if (E->async_on && E->async_direct) {      // producers write the slots' send areas themselves unless ROCE12 packs from L2 scratch
            if (!(g_roce_p12_mask & 2)) X->part_bf = (BF16*)k31_roce_async_send_ptr(E->c->roce, AS_R(i));
            if (!(g_roce_p12_mask & 1)) X->rs16 = (BF16*)k31_roce_async_send_ptr(E->c->roce, AS_X(i));
            if (X->ix_selr) X->ix_selr = (int32_t*)k31_roce_async_send_ptr(E->c->roce, AS_S(i));
        }
        CU(cudaEventCreateWithFlags(&X->ev_c, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&X->ev_state, cudaEventDisableTiming));
        X->zs = (E->prof_on == 2 || E->async_on) ? 0 : E->zstream; X->dep = 0;
        if (E->coll_own && E->prof_on != 2 && !E->async_on) {      // own communicator, collectives on the chunk's own stream (no hand-over)
            if (comm_dup(E->c, &X->comm_own)) { fprintf(stderr, "[rank %d] shadow %d: communicator split failed\n", E->m->rank, i); return -1; }
            X->c = &X->comm_own;      // zs stays set: it also marks a chunk engine (state events); cbeg / cend skip the hand-over
        }
    }
    {   // pools for the prepared (decoded) non-expert matrices of one layer stage
        k31_model* m = E->m;
        memset(E->prep_tab, 0, sizeof E->prep_tab); E->prep_n = 0;
        size_t need[4] = {0, 0, 0, 0};
        for (int L = 0; L < K31_LAYERS; L++) {
            const k31_layer* l = &m->L[L];
            size_t a = 0, b = 0, d = 0;
            for (int i = 0; i < NQ_N; i++) {
                size_t by;
                if (l->nq[i].trellis) by = (k31_exl3_prepared_bytes(&l->nq[i]) + 255) & ~(size_t)255;
                else if (m->p12_on && l->p12[i].data) by = ((size_t)l->p12[i].n * l->p12[i].k * 2 + 255) & ~(size_t)255;      // (P12) its plain bf16 copy
                else continue;
                if (i <= NQ_MO || i == NQ_QA || i == NQ_KVA) a += by; else if (i == NQ_LU) d += by * (m->latup_all ? 8 : 1); else b += by;
            }
            if (a > need[0]) need[0] = a;
            if (b > need[1]) need[1] = b;
            if (d > need[2]) need[2] = d;
        }
        if (m->head_q.trellis) need[3] = (k31_exl3_prepared_bytes(&m->head_q) + 255) & ~(size_t)255;
        for (int i = 0; i < 4; i++) {
            E->prep_cap[i] = need[i];
            E->prep_pool[i] = need[i] ? (__half*)dalloc(need[i]) : 0;
            if (need[i] && !E->prep_pool[i]) { fprintf(stderr, "[rank %d] prefill: prepared-weight pool %d (%zu MB) failed\n", m->rank, i, need[i] >> 20); return -1; }
        }
        CU(cudaEventCreateWithFlags(&E->ev_prep, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&E->ev_exp, cudaEventDisableTiming));
        for (int L = 0; L < K31_LAYERS; L++) CU(cudaEventCreateWithFlags(&E->ev_lstate[L], cudaEventDisableTiming));
        for (int i = 0; i < E->pipe_chunks; i++) {
            E->shadow[i].prep = E;
            CU(cudaEventCreateWithFlags(&E->shadow[i].ev_x, cudaEventDisableTiming));
        }
    }
    if (E->m->rank == 0) fprintf(stderr, "[rank 0] pipelined prefill: %d chunks in flight, up to %d rows each (scratch %.2f GB per chunk)%s%s\n",
                                 E->pipe_chunks, E->pipe_rows, E->shadow[0].ws_bytes / 1e9, E->coll_own ? ", collectives on the chunks' own streams" : "",
                                 E->async_on ? (E->async_direct ? ", asynchronous collectives on one stream (producers write the send areas)" : ", asynchronous collectives on one stream (staged)") : "");
    return 0;
}

// Decode the EXL3 matrices `idx[0..n)` of layer l (head: l = 0, idx[0] = -1) once into pool `pool`, on the stream of
// the wave's first chunk; the other chunks wait for ev_prep before their applies. The pools are reused layer after
// layer: a chunk reaches a stage of layer L + 1 only after every chunk has left that stage of layer L (the collective
// stream runs the chunks' collectives of one stage in order).
// gsz (fuse_on and fold_on; 0 = one entry a matrix): group sizes summing to n; a group of g > 1 matrices with the same
// input is folded as ONE matrix (entry cnt = g, columns side by side) for one GEMM (prep_group)
static int wave_prepare_grp(k31_engine* E, int nch, const k31_exl3_mat* const* mats, int n, int pool, const int* gsz);
static int wave_prepare_mats(k31_engine* E, int nch, const k31_exl3_mat* const* mats, int n, int pool) {
    return wave_prepare_grp(E, nch, mats, n, pool, 0);
}
static int wave_prepare_grp(k31_engine* E, int nch, const k31_exl3_mat* const* mats, int n, int pool, const int* gsz) {
    k31_engine* X0 = &E->shadow[0];
    size_t off = 0;
    int k = 0;      // entries [8 pool, 8 pool + 8) of the table belong to this pool; the other pools' entries stay valid
    for (int j = 0; j < 8; j++) E->prep_tab[8 * pool + j].w = 0;
    E->prep_n = 32;
    { k31_engine* E = X0; PM(P_PREP); }
    if (gsz && E->fuse_on && E->fold_on) {
        for (int i = 0, gq = 0; i < n; i += gsz[gq++]) {
            const int g = gsz[gq];
            if (g == 1) continue;
            for (int j = 0; j < g; j++) if (!mats[i + j] || !mats[i + j]->trellis || mats[i + j]->k != mats[i]->k) { gsz = 0; break; }
            if (!gsz) break;
        }
    } else gsz = 0;
    for (int i = 0, gq = 0; i < n; ) {
        const int g = gsz ? gsz[gq++] : 1;
        if (g > 1) {      // one folded matrix for the group
            const size_t by = (k31_exl3_fold_bytes(mats + i, g) + 255) & ~(size_t)255;
            if (off + by > E->prep_cap[pool] || k >= 8) { fprintf(stderr, "[rank %d] wave_prepare: pool %d too small\n", E->m->rank, pool); return -1; }
            __half* what = (__half*)((char*)E->prep_pool[pool] + off);
            CK(k31_exl3_fold_prepare(mats + i, g, E->fold_fmt, what, &E->prep_tab[8 * pool + k].f, X0->s));
            E->prep_tab[8 * pool + k].w = mats[i]; E->prep_tab[8 * pool + k].what = what; E->prep_tab[8 * pool + k].cnt = g; k++;
            off += by; i += g;
            continue;
        }
        const k31_exl3_mat* w = mats[i++];
        if (w && !w->trellis && w == &E->m->head_q) if (const k31_p12_mat* p = p12_of(E->m, w)) {
            // (K31_BF16_P12=2) the head, for a wave that wants every row's next token (test tools; the endpoint's prefill
            // does not): one unpacked copy at the wave's parent (294 MB, on first use, kept: the head never changes),
            // found by the chunks' lin() like a pool entry. No pool: it would hold the 294 MB in every configuration.
            if (k >= 8) { fprintf(stderr, "[rank %d] wave_prepare: pool %d full (P12 head)\n", E->m->rank, pool); return -1; }
            if (!E->p12_head_tmp) {
                E->p12_head_tmp = (BF16*)dalloc((size_t)p->n * p->k * 2);
                if (!E->p12_head_tmp) { fprintf(stderr, "[rank %d] wave_prepare: P12 head buffer failed\n", E->m->rank); return -1; }
                CK(k31_p12_unpack(p, E->p12_head_tmp, p->k, X0->s));
            }
            E->prep_tab[8 * pool + k].w = w; E->prep_tab[8 * pool + k].what = (__half*)E->p12_head_tmp; E->prep_tab[8 * pool + k].cnt = 1; k++;
            continue;
        }
        if (w && !w->trellis) if (const k31_p12_mat* p = p12_of(E->m, w)) {      // (P12) the plain bf16 matrix [n][k] for this wave's GEMMs
            const size_t pb = ((size_t)p->n * p->k * 2 + 255) & ~(size_t)255;
            if (off + pb > E->prep_cap[pool] || k >= 8) { fprintf(stderr, "[rank %d] wave_prepare: pool %d too small (P12)\n", E->m->rank, pool); return -1; }
            __half* what = (__half*)((char*)E->prep_pool[pool] + off);
            CK(k31_p12_unpack(p, (BF16*)what, p->k, X0->s));
            E->prep_tab[8 * pool + k].w = w; E->prep_tab[8 * pool + k].what = what; E->prep_tab[8 * pool + k].cnt = 1; k++;
            off += pb;
            continue;
        }
        if (!w || !w->trellis) continue;
        size_t by = (k31_exl3_prepared_bytes(w) + 255) & ~(size_t)255;
        if (off + by > E->prep_cap[pool] || k >= 8) { fprintf(stderr, "[rank %d] wave_prepare: pool %d too small\n", E->m->rank, pool); return -1; }
        __half* what = (__half*)((char*)E->prep_pool[pool] + off);
        if (E->fold_on) CK(k31_exl3_fold_prepare(&w, 1, E->fold_fmt, what, &E->prep_tab[8 * pool + k].f, X0->s));
        else CK(k31_exl3_prepare(w, what, X0->s));
        E->prep_tab[8 * pool + k].w = w; E->prep_tab[8 * pool + k].what = what; E->prep_tab[8 * pool + k].cnt = 1; k++;
        off += by;
    }
    CU(cudaEventRecord(E->ev_prep, X0->s));
    for (int c = 1; c < nch; c++) CU(cudaStreamWaitEvent(E->shadow[c].s, E->ev_prep, 0));
    return 0;
}
static int wave_prepare(k31_engine* E, int nch, const k31_layer* l, const int* idx, int n, int pool) {
    const k31_exl3_mat* mats[8];
    for (int i = 0; i < n && i < 8; i++) mats[i] = idx[i] < 0 ? &E->m->head_q : &l->nq[idx[i]];
    // the MoE front: shared gate + up as one (fuse_on)
    static const int G_FRONT[3] = {1, 2, 1};
    if (n == 4 && idx[0] == NQ_LD && idx[1] == NQ_SG && idx[2] == NQ_SU) return wave_prepare_grp(E, nch, mats, n, pool, G_FRONT);
    if (tp8_fast_on()) {
        static const int G_KDA[2] = {4, 1};
        if (n == 5 && idx[0] == NQ_Q && idx[1] == NQ_K && idx[2] == NQ_V && idx[3] == NQ_G)
            return wave_prepare_grp(E, nch, mats, n, pool, G_KDA);
        static const int G_DENSE[2] = {2, 1};
        if (n == 3 && idx[0] == NQ_DG && idx[1] == NQ_DU)
            return wave_prepare_grp(E, nch, mats, n, pool, G_DENSE);
    }
    return wave_prepare_mats(E, nch, mats, n, pool);
}
static int wave_prepare_lu(k31_engine* E, int nch, const k31_layer* l) {      // the 8 latent-up slices (sequence parallel)
    const k31_exl3_mat* lu[8]; for (int t = 0; t < 8; t++) lu[t] = &l->lu_all[t];
    static const int G_LU[1] = {8};
    return wave_prepare_grp(E, nch, lu, 8, 2, G_LU);
}

// nch consecutive chunks (len[c] rows each, starting at position E->pos) through all layers as a wavefront.
// Non-expert EXL3 matrices are decoded once per layer stage; the routed experts of all chunks run as ONE call on the
// parent's stream (bitwise equal to per-chunk calls) while the collective stream reduces the shared-expert partials.
// E: the wave parent (main engine or its twin); prev: the parent of the wave before this one when that wave may still
// be running (its per-layer events order the two), else 0; pos0: position of the wave's first row.
// Enqueues only; wave_finish synchronizes and collects.
static int prefill_wave(k31_engine* E, k31_engine* prev, int pos0, const int32_t* ids, int nch, const int* len, BF16* final_h, int32_t* next) {
    k31_model* m = E->m;
    int off = 0, rows = 0;
    for (int c = 0; c < nch; c++) rows += len[c];
    // sequence-parallel wave: every chunk's rows divide by the world size and the model has the latent-up slices of all ranks
    int wsp = E->sp_on && m->latup_all;
    for (int c = 0; c < nch; c++) if (len[c] < 128 || len[c] % E->c->world) wsp = 0;
    for (int c = 0; c < nch; c++) {
        k31_engine* X = &E->shadow[c];
        X->pos = pos0 + off; X->dep = c ? &E->shadow[c - 1].ev_state : 0;
        // the chunks' router outputs, latents and routed-expert sums live in the parent's buffers (one joint expert call)
        X->lat = E->lat + (size_t)off * K31_D; X->ridx = E->ridx + (size_t)off * K31_TOPK; X->rw = E->rw + (size_t)off * K31_TOPK;
        X->y32 = E->y32 + (size_t)off * K31_D;
        *X->h_pos = X->pos; memcpy(X->h_ids, ids + off, (size_t)len[c] * 4);
        X->sp = wsp; X->async_c = -1;
        CK(step_begin(X, len[c]));
        off += len[c];
    }
    static const int ATT_KDA[5] = {NQ_Q, NQ_K, NQ_V, NQ_G, NQ_O}, ATT_MLA[5] = {NQ_QB, NQ_MG, NQ_MO, NQ_QA, NQ_KVA};
    static const int FRONT_MOE[4] = {NQ_LD, NQ_SG, NQ_SU, NQ_SD}, FRONT_DENSE[3] = {NQ_DG, NQ_DU, NQ_DD}, UP[1] = {NQ_LU}, HEAD[1] = {-1};
    if (m->s8) CK(s8_tier_prefill_wave_begin(m, E->s, rows));
    for (int L = 0; L < K31_LAYERS; L++) {
        const k31_layer* l = &m->L[L];
        // attention
        if (l->mla) CK(wave_prepare(E, nch, l, ATT_MLA, 5, 0)); else CK(wave_prepare(E, nch, l, ATT_KDA, 5, 0));
        for (int c = 0; c < nch; c++) {
            k31_engine* X = &E->shadow[c];
            if (c == 0 && prev) CU(cudaStreamWaitEvent(X->s, prev->ev_lstate[L], 0));      // the previous wave's state / caches of this layer
            CK(layer_attn(X, L, len[c]));
            if (c == nch - 1) CU(cudaEventRecord(E->ev_lstate[L], X->s));
            CK(layer_attn_coll(X, L, len[c]));
        }
        // MLP front
        if (!l->moe) {
            CK(wave_prepare(E, nch, l, FRONT_DENSE, 3, 1));
            for (int c = 0; c < nch; c++) { k31_engine* X = &E->shadow[c]; CK(layer_mlp(X, L, len[c])); CK(layer_mlp_coll(X, L, len[c])); }
            // own-stream collectives: no collective stream orders the chunks, and this layer has no joint expert call.
            // The first chunk (it decodes the next layer's matrices into the pools) waits until every chunk is through.
            if (E->coll_own) for (int c = 1; c < nch; c++) {
                CU(cudaEventRecord(E->shadow[c].ev_x, E->shadow[c].s)); CU(cudaStreamWaitEvent(E->shadow[0].s, E->shadow[c].ev_x, 0));
            }
            continue;
        }
        CK(wave_prepare(E, nch, l, FRONT_MOE, 4, 1));
        for (int c = 0; c < nch; c++) {
            k31_engine* X = &E->shadow[c];
            CK(layer_mlp(X, L, len[c]));                      // norm, router logits, latent down, shared experts
            CK(moe_front_ag(X, L, len[c]));
            CK(moe_topk(X, L, len[c]));
            CU(cudaEventRecord(X->ev_x, X->s));
            CU(cudaStreamWaitEvent(E->s, X->ev_x, 0));
        }
        // routed experts of all chunks in one call (parent stream, parent workspace); PEX (stage 2): the PEX nodes get all
        // rows of the wave (sent before the TP experts start) and their sums are added before the chunks' reductions
        PM(P_EXPERTS);
        {
            const int pon = E->pex && pex_eng_on(E->pex, L, rows);
            const int32_t* rx = E->ridx;
            if (pon) { int perr = 0; rx = pex_eng_begin(E->pex, L, rows, E->lat, E->ridx, E->rw, E->s, &perr); if (perr) return -1; }
            CK(moe_dev_run(E, l, E->lat, rx, E->rw, rows, E->y32));
            if (pon) CK(pex_eng_end(E->pex, L, rows, E->lat, E->ridx, E->rw, E->y32, E->ws, E->ws_bytes, E->s));
        }
        CU(cudaEventRecord(E->ev_exp, E->s));
        // the shared-expert reductions use the wire while the experts compute
        for (int c = 0; c < nch; c++) CK(moe_shared_reduce(&E->shadow[c], L, len[c]));
        // tail of the layer chunk by chunk (routed reduction, latent up, its all-gather): the first chunk is through
        // the layer while the others' tail collectives are still on the wire, and starts the next layer under them
        // own-stream collectives: the up pool still holds the previous layer's matrices until every chunk has left that
        // layer's tail; each chunk's ev_x (after its top-k of this layer) says so
        if (E->coll_own) for (int c = 1; c < nch; c++) CU(cudaStreamWaitEvent(E->shadow[0].s, E->shadow[c].ev_x, 0));
        if (wsp) {      // the whole W_up (8 output slices) for the chunks' own rows
            CK(wave_prepare_lu(E, nch, l));
        } else CK(wave_prepare(E, nch, l, UP, 1, 2));
        for (int c = 0; c < nch; c++) {
            k31_engine* X = &E->shadow[c];
            CU(cudaStreamWaitEvent(X->s, E->ev_exp, 0));
            CK(moe_reduce(X, L, len[c]));
            CK(moe_up(X, L, len[c])); CK(moe_up_coll(X, L, len[c]));
            CK(aux_call(X, L, len[c]));
        }
    }
    if (next) CK(wave_prepare(E, nch, 0, HEAD, 1, 3));
    off = 0;
    for (int c = 0; c < nch; c++) {
        k31_engine* X = &E->shadow[c];
        CK(step_end(X, len[c], next != 0));
        if (final_h) CU(cudaMemcpyAsync(final_h + (size_t)off * K31_H, X->xn, (size_t)len[c] * K31_H * 2, cudaMemcpyDeviceToDevice, X->s));
        off += len[c];
    }
    E->w_busy = 1; E->w_nch = nch; E->w_next = next;
    for (int c = 0; c < nch; c++) E->w_len[c] = len[c];
    return 0;
}
// ---------------------------------------------------------------------------------------------- asynchronous wave
// K31_ASYNC=1: the wave on one stream, every NCCL-sized collective as post + take of our RoCE path (fwd.h). Slots of
// chunk c (AS_N = 5 a chunk, <= 8 chunks): AS_R the reductions (attention, shared experts or the dense MLP, one after
// another), AS_X the gather of the own rows' normed input, AS_F the front gather (router candidates or logits and the
// latent slice as one payload), AS_S the gather of the shared indexer selections (inside attention_mla), AS_M the
// routed experts' sums (the combine writes them there as bf16, so they are posted while the shared sums still travel).
// The helpers take the chunk engine as E (PM marks) and its index c.
static size_t as_own(const k31_engine* E, int M, int w) { return (size_t)(M / E->c->world) * (size_t)w * 2; }      // bytes of the own rows
// partial sums [M][w] bf16 (in `part`, or already in the slot's send area) -> every rank gets its rows of them
static int as_post_reduce(k31_engine* E, int c, const BF16* part, int M, int w) {
    if (g_roce_p12_mask & 2)
        return k31_roce_post_scatter_p12(E->c->roce, AS_R(c), part, (size_t)M * w * 2, as_own(E, M, w), E->s) ? -1 : 0;
    return k31_roce_post_scatter(E->c->roce, AS_R(c), part, (size_t)M * w * 2, as_own(E, M, w), E->s) ? -1 : 0;
}
// out [M / world][w] = (add: out +) the own rows' sums over the ranks (fp32 in rank order, one rounding)
static int as_take_reduce_slot(k31_engine* E, int slot, int M, int w, BF16* out, int add) {
    const uint8_t* mine = (const uint8_t*)k31_roce_async_send_ptr(E->c->roce, slot) + (size_t)E->m->rank * as_own(E, M, w);
    return k31_roce_take_reduce_bf16(E->c->roce, slot, mine, out, (size_t)(M / E->c->world) * w, add ? K31_ROCE_ADD : K31_ROCE_SET, E->s) ? -1 : 0;
}
static int as_take_reduce(k31_engine* E, int c, int M, int w, BF16* out, int add) {
    if (g_roce_p12_mask & 2) {
        const uint8_t* mine = (const uint8_t*)E->part_bf + (size_t)E->m->rank * as_own(E, M, w);
        return k31_roce_take_reduce_bf16_p12(E->c->roce, AS_R(c), mine, out, (size_t)(M / E->c->world) * w, add ? K31_ROCE_ADD : K31_ROCE_SET, E->s) ? -1 : 0;
    }
    return as_take_reduce_slot(E, AS_R(c), M, w, out, add);
}
static int as_post_xn(k31_engine* E, int c, int M) {      // rs16: the own rows of the next sub-block's normed input
    PM(P_AG_XN);
    if (g_roce_p12_mask & 1)
        return k31_roce_post_bcast_p12(E->c->roce, AS_X(c), E->rs16, as_own(E, M, K31_H), E->s) ? -1 : 0;
    return k31_roce_post_bcast(E->c->roce, AS_X(c), E->rs16, as_own(E, M, K31_H), E->s) ? -1 : 0;
}
static int as_take_xn(k31_engine* E, int c, int M) {      // -> xn, all rows
    PM(P_AG_XN);
    if (g_roce_p12_mask & 1)
        return k31_roce_take_gather_p12(E->c->roce, AS_X(c), E->rs16, E->xn, as_own(E, M, K31_H), E->s) ? -1 : 0;
    return k31_roce_take_gather(E->c->roce, AS_X(c), 0, k31_roce_async_send_ptr(E->c->roce, AS_X(c)), E->xn, as_own(E, M, K31_H), E->s) ? -1 : 0;
}
// attention half of a chunk up to the post of its partial sums
static int as_attn(k31_engine* E, int c, int L, int M) {
    if (L > 0) CK(as_take_xn(E, c, M));      // posted by the previous layer's tail (layer 0 norms the embeddings itself)
    CK(layer_attn(E, L, M));
    if (E->dcp_pend) return 0;               // DCP attention in flight: steps 2..4 below post the sums
    PM(P_AR_ATT);
    return as_post_reduce(E, c, E->part_bf, M, K31_H);
}
// DCP prefill (measure 1, fwd.h dcp_async; D = world), steps 2..4 of a chunk's sparse attention, no-ops unless it is
// pending. Same operations and order of the merge as the NCCL form in mla_sparse_dcp, so the same bits.
// Step 2: every member's candidates of the own 16-row groups, merged into their selections straight in the send area
// of AS_S [sel Mm x 2048 | count Mm]; broadcast.
static int as_dcp_cand(k31_engine* E, int c, int L, int M) {
    if (!E->dcp_pend) return 0;
    PM(P_IXSEL);
    (void)L;
    k31_roce* r = E->c->roce;
    const int W = E->c->world, D = E->dcp, Gr = (M + 15) / 16, cg = (Gr + W - 1) / W, Mm = cg * 16, sc = E->as_dbase + 3 * c;
    const size_t TB = (size_t)Mm * K31_DSA_TOPK * 4, CH = 2 * TB + (size_t)Mm * 4;
    const uint8_t* mine = (const uint8_t*)k31_roce_async_send_ptr(r, sc) + (size_t)E->dcp_j * CH;      // the own block (member index)
    if (k31_roce_take_gather(r, sc, 0, mine, E->dc_rpos, TB, E->s)) return -1;
    if (k31_roce_take_gather(r, sc, TB, mine + TB, E->dc_rkey, TB, E->s)) return -1;
    if (k31_roce_take_gather(r, sc, 2 * TB, mine + 2 * TB, E->dc_rcnt, (size_t)Mm * 4, E->s)) return -1;
    uint8_t* ss = (uint8_t*)k31_roce_async_send_ptr(r, AS_S(c));
    int32_t* msel = (int32_t*)ss; int32_t* mcnt = (int32_t*)(ss + TB);
    const int g0 = E->m->rank * cg, nrow = (g0 + cg) * 16 <= M ? Mm : (M - g0 * 16 > 0 ? M - g0 * 16 : 0);
    static int m1 = -1; if (m1 < 0) m1 = getenv("K31_DCP_MERGE1") ? atoi(getenv("K31_DCP_MERGE1")) : 1;      // (as the NCCL path)
    if (m1 && nrow > 0) CK(k31_dsa_select_merge_ld(E->dc_rpos, E->dc_rkey, E->dc_rcnt, D, nrow, Mm, msel, mcnt, E->d_posg + g0, E->ws, E->s));
    else for (int g = 0; g * 16 < nrow; g++) {
        const int rows = nrow - g * 16 < 16 ? nrow - g * 16 : 16;
        CK(k31_dsa_select_merge_ld(E->dc_rpos + (size_t)g * 16 * K31_DSA_TOPK, E->dc_rkey + (size_t)g * 16 * K31_DSA_TOPK, E->dc_rcnt + g * 16,
                                   D, rows, Mm, msel + (size_t)g * 16 * K31_DSA_TOPK, mcnt + g * 16, E->d_posg + g0 + g, E->ws, E->s));
    }
    if (nrow < Mm) CU(cudaMemsetAsync(mcnt + nrow, 0, (size_t)(Mm - nrow) * 4, E->s));
    return k31_roce_post_bcast(r, AS_S(c), 0, TB + (size_t)Mm * 4, E->s) ? -1 : 0;
}
// Step 3: every rank's selections and the queries in; every member's 12 heads over the own part of the selections,
// written as packed blocks [M x 1536 bf16 | M x 12 fp32] (block m = member m's heads) into the partial slot; scattered.
static int as_dcp_sel(k31_engine* E, int c, int L, int M) {
    if (!E->dcp_pend) return 0;
    PM(P_IXSEL);
    k31_roce* r = E->c->roce;
    const int W = E->c->world, D = E->dcp, j = E->dcp_j, Gr = (M + 15) / 16, cg = (Gr + W - 1) / W, Mm = cg * 16, sc = E->as_dbase + 3 * c;
    const int QW = K31_HEADS_R * K31_QHD;
    const size_t TB = (size_t)Mm * K31_DSA_TOPK * 4;
    const uint8_t* ss = (const uint8_t*)k31_roce_async_send_ptr(r, AS_S(c));
    if (k31_roce_take_gather(r, AS_S(c), 0, ss, E->ix_sel, TB, E->s)) return -1;
    if (k31_roce_take_gather(r, AS_S(c), TB, ss + TB, E->dc_allcnt, (size_t)Mm * 4, E->s)) return -1;
    CK(k31_dsa_sel_local(E->ix_sel, E->dc_allcnt, M, K31_DSA_TOPK, D, j, E->dsel_l, E->dcnt_l, E->s));
    if (k31_roce_take_gather(r, sc + 1, 0, k31_roce_async_send_ptr(r, sc + 1), E->dq_all, (size_t)M * QW * 2, E->s)) return -1;
    PM(P_MATT);
    BF16* snd = (BF16*)k31_roce_async_send_ptr(r, sc + 2);
    const long long PB = (long long)M * (K31_A_R + 2 * K31_HEADS_R);
    k31_mla_dcp_args d; memset(&d, 0, sizeof d);
    d.a.q = E->dq_all; d.a.q_ld = QW; d.a.lat = E->mlat[L]; d.a.Ccap = E->cap_local; d.a.kvb_w = E->kvb_g[L];
    d.a.out = snd; d.a.out_ld = K31_A_R; d.a.sel = E->dsel_l; d.a.sel_ld = K31_DSA_TOPK; d.a.count = E->dcnt_l;
    d.nb = D; d.q_bs = (long long)M * QW; d.kvb_bs = (long long)K31_HEADS_R * 256 * K31_KVLORA; d.out_bs = PB;
    d.lse = (float*)(snd + (size_t)M * K31_A_R); d.lse_bs = PB / 2; d.out32 = 0;
    CK(k31_mla_prefill_absorbed_idx_dcp(&d, M, E->ws, E->s));
    return k31_roce_post_scatter(r, sc + 2, 0, (size_t)D * PB * 2, (size_t)PB * 2, E->s) ? -1 : 0;
}
// Step 4: the partials of the own heads from every member, merged in member order -> att; gate, o_proj; post the sums.
static int as_dcp_part(k31_engine* E, int c, int L, int M) {
    if (!E->dcp_pend) return 0;
    PM(P_MATT);
    k31_roce* r = E->c->roce;
    const int D = E->dcp, sc = E->as_dbase + 3 * c;
    const size_t PB2 = (size_t)M * (K31_A_R + 2 * K31_HEADS_R) * 2, OB = (size_t)M * K31_A_R * 2;
    const uint8_t* mine = (const uint8_t*)k31_roce_async_send_ptr(r, sc + 2) + (size_t)E->dcp_j * PB2;      // the own block (member index)
    if (k31_roce_take_gather(r, sc + 2, 0, mine, E->dpart_r, OB, E->s)) return -1;
    if (k31_roce_take_gather(r, sc + 2, OB, mine + OB, E->dlse_r, (size_t)M * K31_HEADS_R * 4, E->s)) return -1;
    CK(k31_mla_dcp_merge(E->dpart_r, E->dlse_r, D, M, E->att, K31_A_R, E->s));
    dcp_dump(E, L, M, E->dc_allcnt);
    CK(mla_out(E, L, M, 0));
    E->dcp_pend = 0;
    PM(P_AR_ATT);
    return as_post_reduce(E, c, E->part_bf, M, K31_H);
}
// own rows: the attention sums into the prefix, the MLP half's input norm; post it
static int as_attn_take(k31_engine* E, int c, int L, int M) {
    const k31_layer* l = &E->m->L[L];
    PM(P_AR_ATT);
    CK(as_take_reduce(E, c, M, K31_H, E->prefix + (size_t)sp_r0(E, M) * K31_H, E->pv_run));
    E->pv_run = 1;
    PM(P_NORM);
    CK(sp_norm_own(E, l->weff_mlp, 2 * L + 1, l->post_norm, M));
    return as_post_xn(E, c, M);
}
// MLP half up to its posts: router logits + latent slice (MoE; the shared experts' partial sums are posted later, under
// the routed experts), or the dense MLP's partial sums
static int as_front(k31_engine* E, int c, int L, int M) {
    CK(as_take_xn(E, c, M));
    CK(layer_mlp(E, L, M));
    if (!E->m->L[L].moe) { PM(P_AR_DENSE); return as_post_reduce(E, c, E->part_bf, M, K31_H); }
    PM(P_AG_ROUTER);
    k31_roce* r = E->c->roce;
    const size_t rb = (size_t)M * (E->router_cand ? 128 : 448);      // router part a row: 16 candidates or 112 logits
    if (E->router_cand) CK(k31_router_cand_local(E->rl_local, E->m->L[L].router_bias, E->m->rank * 112, M, k31_roce_async_send_ptr(r, AS_F(c)), E->s));
    else if (k31_roce_stage(r, AS_F(c), 0, E->rl_local, rb, E->s)) return -1;
    if (k31_roce_stage(r, AS_F(c), rb, E->lat_r, (size_t)M * 1024, E->s)) return -1;
    return k31_roce_post_bcast(r, AS_F(c), 0, rb + (size_t)M * 1024, E->s) ? -1 : 0;
}
static int as_front_take(k31_engine* E, int c, int L, int M) {      // every rank's router logits and latent slice; top-k
    k31_roce* r = E->c->roce;
    const uint8_t* snd = (const uint8_t*)k31_roce_async_send_ptr(r, AS_F(c));
    const size_t rb = (size_t)M * (E->router_cand ? 128 : 448);
    PM(P_AG_ROUTER);
    if (k31_roce_take_gather(r, AS_F(c), 0, snd, E->rl_gath, rb, E->s)) return -1;
    if (!E->router_cand) CK(hk_gather_cols_f32(E->rl_gath, M, 112, E->c->world, E->rl, E->s));
    PM(P_AG_LAT);
    if (k31_roce_take_gather(r, AS_F(c), rb, snd + rb, E->lat_g, (size_t)M * 1024, E->s)) return -1;
    CK(hk_gather_cols_var(E->lat_g, M, 512, E->c->world, E->m->lat_w, E->m->lat_off, E->lat, E->s));
    if (!E->router_cand) return moe_topk(E, L, M);
    PM(P_TOPK);      // the global top-16 of the 8 ranks' candidates (= k31_router_topk of the gathered logits)
    CK(k31_router_cand_topk_log(E->rl_gath, E->m->L[L].router_bias, E->c->world, M, E->ridx, E->rw, xl_logp(E, L, M), E->s));
    CK(route_tok_add(E, L, M));
    CK(xgain_apply(E, L, M));
    if (E->route_cnt) {      // K31_ROUTE_COUNT missed this path (the default prefill): counted now
        const int P = M * K31_TOPK;
        route_count_k<<<(P + 255) / 256 < 64 ? (P + 255) / 256 : 64, 256, 0, E->s>>>(E->ridx, P, E->route_cnt + (size_t)L * K31_E);
        CU(cudaGetLastError());
    }
    return xl_count(E, L, M);      // K31_XLIVE: this path's picks too (K31_ROUTE_COUNT never saw them)
}
// tail, first part: the shared experts' sums of the own rows; the routed experts' partial sums out
// (moe_b16: the combine wrote the bf16 sums into the AS_M send area already; else the cast here)
static int as_post_routed(k31_engine* E, int c, int M, int from32) {      // from32: the sums are fp32 in y32 (cast here)
    PM(P_AR_MOE);
    k31_roce* r = E->c->roce;
    if (g_roce_p12_mask & 4) {
        if (from32)
            return k31_roce_post_scatter_p12_f32(r, AS_M(c), E->y32, E->ybf, (size_t)M * K31_D, (size_t)(M / E->c->world) * K31_D, E->s) ? -1 : 0;
        return k31_roce_post_scatter_p12(r, AS_M(c), E->ybf, (size_t)M * K31_D * 2, as_own(E, M, K31_D), E->s) ? -1 : 0;
    }
    BF16* snd = (BF16*)k31_roce_async_send_ptr(r, AS_M(c));
    if (from32) CK(hk_f32_to_bf16(E->y32, E->async_direct ? snd : E->ybf, (int64_t)M * K31_D, E->s));
    return k31_roce_post_scatter(r, AS_M(c), !from32 || E->async_direct ? 0 : E->ybf, (size_t)M * K31_D * 2, as_own(E, M, K31_D), E->s) ? -1 : 0;
}
static int as_tail1(k31_engine* E, int c, int M) {      // the shared experts' sums of the own rows
    PM(P_AR_SHARED);
    return as_take_reduce(E, c, M, K31_H, E->rs16b, 0);
}
// tail, second part: routed sums of the own rows, latent norm + up, residual, the next sub-block's input norm; post it
static int as_tail2(k31_engine* E, int c, int L, int M) {
    PM(P_AR_MOE);
    if (g_roce_p12_mask & 4) {
        const uint8_t* mine = (const uint8_t*)E->ybf + (size_t)E->m->rank * as_own(E, M, K31_D);
        CK(k31_roce_take_reduce_bf16_p12(E->c->roce, AS_M(c), mine, E->rs16, (size_t)(M / E->c->world) * K31_D, K31_ROCE_SET, E->s) ? -1 : 0);
    } else {
        CK(as_take_reduce_slot(E, AS_M(c), M, K31_D, E->rs16, 0));
    }
    CK(moe_up(E, L, M));
    const size_t no = (size_t)M * K31_H / (size_t)E->c->world, o = (size_t)sp_r0(E, M) * K31_H;
    PM(P_ADD);
    CK(hk_moe_residual_bf(E->prefix + o, E->up + o, E->rs16b, (int64_t)no, E->s));
    CK(aux_call(E, L, M));
    CK(sp_block_norm(E, L, M));
    return as_post_xn(E, c, M);
}
static int as_dense_take(k31_engine* E, int c, int L, int M) {      // dense MLP: sums into the prefix, next input norm; post it
    PM(P_AR_DENSE);
    CK(as_take_reduce(E, c, M, K31_H, E->prefix + (size_t)sp_r0(E, M) * K31_H, 1));
    CK(sp_block_norm(E, L, M));
    return as_post_xn(E, c, M);
}
// K31_RIDX_DUMP=DIR (debug): rank 0 writes the routing (int32 [rows][16]) of every wave's joint expert call of the
// layers in K31_RIDX_DUMP_LAYERS (default 1,46,92) to DIR/ridx_L<layer>_w<wave>_<rows>.bin (input of test_moe's
// MOE_RIDX_FILE). Syncs rank 0's stream: timings of such a run are not representative.
static void ridx_dump(k31_engine* E, int L, int rows) {
    static int init = 0, want[K31_LAYERS], wave[K31_LAYERS]; static const char* dir = 0;
    if (!init) {
        init = 1; dir = getenv("K31_RIDX_DUMP"); memset(want, 0, sizeof want); memset(wave, 0, sizeof wave);
        const char* l = getenv("K31_RIDX_DUMP_LAYERS"); if (!l) l = "1,46,92";
        for (const char* q = l; *q; ) { int v = atoi(q); if (v >= 0 && v < K31_LAYERS) want[v] = 1; while (*q && *q != ',') q++; if (*q) q++; }
    }
    if (!dir || E->m->rank != 0 || L < 0 || L >= K31_LAYERS || !want[L]) return;
    std::vector<int32_t> h((size_t)rows * K31_TOPK);
    if (cudaStreamSynchronize(E->s) != cudaSuccess || cudaMemcpy(h.data(), E->ridx, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    char path[512]; snprintf(path, sizeof path, "%s/ridx_L%02d_w%d_%d.bin", dir, L, wave[L]++, rows);
    FILE* f = fopen(path, "wb"); if (f) { fwrite(h.data(), 4, h.size(), f); fclose(f); }
}
// can this wave run with the asynchronous collectives? (chunks of the sequence-parallel form)
static int wave_async_ok(const k31_engine* E, int nch, const int* len) {
    if (!E->async_on || !E->m->latup_all || nch > K31_ROCE_ASLOTS / AS_N || nch > K31_MOE_Y16_MAX) return 0;
    for (int c = 0; c < nch; c++) if (len[c] < 128 || len[c] % E->c->world || len[c] > E->pipe_rows) return 0;
    return 1;
}
int pex_eng_begin_async_half0(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                              const __nv_bfloat16* cc_xn0, int cc_M, cudaStream_t s);
const int32_t* pex_eng_begin_async_rest(k31_pex_eng* P, int L, int M, int did_half0, const __nv_bfloat16* lat, const int32_t* ridx,
                                        const float* rw, const __nv_bfloat16* cc_xn0, int cc_M, cudaStream_t s, int* err);
int pex_eng_cc_can(const k31_pex_eng* P, int L, int M);
int pex_eng_take_cc_y16(k31_pex_eng* P, __nv_bfloat16* dst_part_bf, cudaStream_t s);

// The wave of prefill_wave with asynchronous collectives. Order a layer: every chunk's attention (its partial sums are
// on the wire while the next chunk computes), the takes of those sums + the MLP input norms, the fronts, their takes +
// top-k, the shared experts' posts, the joint routed experts (the shared sums travel under them), the two tail parts.
static int prefill_wave_async(k31_engine* E, int pos0, const int32_t* ids, int nch, const int* len, BF16* final_h, int32_t* next) {
    k31_model* m = E->m;
    int off = 0, rows = 0, c_mid = -1;
    for (int c = 0; c < nch; c++) rows += len[c];
    for (int c = 0, acc = 0; c + 1 < nch; c++) { acc += len[c]; if (acc == (rows >> 1)) { c_mid = c; break; } }
    for (int c = 0; c < nch; c++) {
        k31_engine* X = &E->shadow[c];
        X->pos = pos0 + off; X->dep = 0;
        X->lat = E->lat + (size_t)off * K31_D; X->ridx = E->ridx + (size_t)off * K31_TOPK; X->rw = E->rw + (size_t)off * K31_TOPK;
        X->y32 = E->y32 + (size_t)off * K31_D;
        *X->h_pos = X->pos; memcpy(X->h_ids, ids + off, (size_t)len[c] * 4);
        X->sp = 1; X->async_c = c;
        CK(step_begin(X, len[c]));
        off += len[c];
    }
    static const int ATT_KDA[5] = {NQ_Q, NQ_K, NQ_V, NQ_G, NQ_O}, ATT_MLA[5] = {NQ_QB, NQ_MG, NQ_MO, NQ_QA, NQ_KVA};
    static const int FRONT_MOE[4] = {NQ_LD, NQ_SG, NQ_SU, NQ_SD}, FRONT_DENSE[3] = {NQ_DG, NQ_DU, NQ_DD}, HEAD[1] = {-1};
    // K31_PREP_EARLY (default 1): in the layers with PEX experts the next layer's
    // attention and front matrices (pools 0 and 1, whose last users in this layer are done by then) are decoded while
    // this rank waits anyway: a PEX home rank before the wait for the PEX answers, the other ranks after their routed
    // posts (they wait in the routed all-reduce for the home ranks). Same decodes, earlier: same bits.
    static int pe_env = -1; if (pe_env < 0) pe_env = getenv("K31_PREP_EARLY") ? atoi(getenv("K31_PREP_EARLY")) : 1;
    const int pe_home = pex_eng_home(E->pex);
    int ready = -1;      // the layer whose pools 0 / 1 are prepared already
    auto prep_layer_att = [&](int Lp) -> int {
        const k31_layer* lp = &m->L[Lp];
        if (lp->mla) CK(wave_prepare(E, nch, lp, ATT_MLA, 5, 0)); else CK(wave_prepare(E, nch, lp, ATT_KDA, 5, 0));
        return 0;
    };
    auto prep_layer_front = [&](int Lp) -> int {
        const k31_layer* lp = &m->L[Lp];
        if (lp->moe) CK(wave_prepare(E, nch, lp, FRONT_MOE, 4, 1)); else CK(wave_prepare(E, nch, lp, FRONT_DENSE, 3, 1));
        return 0;
    };
    auto prep_layer = [&](int Lp) -> int {
        CK(prep_layer_att(Lp));
        CK(prep_layer_front(Lp));
        return 0;
    };
    if (m->s8) CK(s8_tier_prefill_wave_begin(m, E->s));
    for (int L = 0; L < K31_LAYERS; L++) {
        const k31_layer* l = &m->L[L];
        if (ready != L) CK(prep_layer(L));
        // staggered: step k of chunk c is enqueued after step k - 1 of chunk c + 1, so what a chunk posts travels while
        // the next chunk computes (K31_ASYNC_STAG=0: phase by phase, every chunk's step k before any step k + 1)
        // Measured (32K, 4 x 1984): staggering the steps before the routed experts saves waits there, staggering the
        // tail costs more than it saves (a chunk's routed sums queue behind the previous chunk's large gather): default
        // 1 = before the experts only. K31_ASYNC_STAG: bit 0 the steps before the experts, bit 1 the tail.
        static int stag_env = -1; if (stag_env < 0) stag_env = getenv("K31_ASYNC_STAG") ? atoi(getenv("K31_ASYNC_STAG")) : 1;
        int stag = stag_env & 1;
        // MLA layers with the DCP prefill in the wave (measure 1): the attention in four steps (as_attn up to the posts of
        // the candidates and queries, as_dcp_cand, as_dcp_sel, as_dcp_part), staggered like the other steps, so each of
        // its exchanges travels while the other chunks compute (steps 2..4 are no-ops for chunks without DCP attention)
        const int dsplit = l->mla && E->dcp_async, NS = dsplit ? 7 : 4;
        // K31_SHARED_LATE (default 1): in the layers with PEX experts the fronts leave the shared experts out; they run
        // right after the PEX requests (so the requests go out ~1.2 ms a layer earlier and the shared experts fill the
        // wait for the answers). Same kernels on the same inputs (xn, pool 1 of this layer): same bits.
        static int shl_env = -1; if (shl_env < 0) shl_env = getenv("K31_SHARED_LATE") ? atoi(getenv("K31_SHARED_LATE")) : 1;
        const int shlate = shl_env && l->moe && E->pex && pex_eng_on(E->pex, L, rows);
        // K31_SHARED_KEEP_DCP=n (default 0 = all late): in the MLA layers with the DCP
        // exchanges, chunks 0 .. n-1 keep their shared experts in the front, where they hid the chunk n-1+3's partial
        // sums' flight (the staggered order: chunk c's front runs between chunk c+3's partial post and take)
        static int shk_env = -1; if (shk_env < 0) shk_env = getenv("K31_SHARED_KEEP_DCP") ? atoi(getenv("K31_SHARED_KEEP_DCP")) : 0;
        const int shkeep = l->mla && E->dcp > 1 ? shk_env : 0;
        const int pon = l->moe && E->pex && pex_eng_on(E->pex, L, rows);
        const int pex_y16 = pon && tp8_fast_on() && E->moe_b16 && !l->mixed &&
                            !(m->s8 && m->s8->total_cold_experts > 0) && !l->tp4_cache &&
                            pex_eng_can_y16(E->pex, rows);
        static int pex_early = -1; if (pex_early < 0) pex_early = getenv("K31_PEX_EARLY") ? atoi(getenv("K31_PEX_EARLY")) : 1;
        const int do_early_h0 = pex_y16 && pex_early && c_mid >= 0 && !getenv("K31_RIDX_DUMP");
        const int do_cc0 = do_early_h0 && shlate && shkeep == 0 && pex_eng_cc_can(E->pex, L, len[0]);
        for (int c = 0; c < nch; c++) E->shadow[c].shared_late = shlate && c >= shkeep;
        for (int i = 0; i < (stag ? nch + NS - 1 : NS * nch); i++) {
            for (int k = 0; k < NS; k++) {
                const int c = stag ? i - k : (i >= k * nch && i < (k + 1) * nch ? i - k * nch : -1);
                if (c < 0 || c >= nch) continue;
                k31_engine* X = &E->shadow[c];
                const int st = dsplit ? k : (k == 0 ? 0 : k + 3);      // 0 attention, 1..3 DCP steps 2..4, 4 take, 5 front, 6 front take
                switch (st) {
                case 0: CK(as_attn(X, c, L, len[c])); break;
                case 1: CK(as_dcp_cand(X, c, L, len[c])); break;
                case 2: CK(as_dcp_sel(X, c, L, len[c])); break;
                case 3: CK(as_dcp_part(X, c, L, len[c])); break;
                case 4: CK(as_attn_take(X, c, L, len[c])); break;
                case 5: CK(as_front(X, c, L, len[c])); break;
                default:
                    if (l->moe) {
                        CK(as_front_take(X, c, L, len[c]));
                        if (do_early_h0 && c == c_mid) {
                            PM(P_PEXB);
                            CK(pex_eng_begin_async_half0(E->pex, L, rows, E->lat, E->ridx, E->rw,
                                                         do_cc0 ? E->shadow[0].xn : 0, do_cc0 ? len[0] : 0, E->s));
                        }
                    } else {
                        CK(as_dense_take(X, c, L, len[c]));
                    }
                    break;
                }
            }
        }
        if (!l->moe) continue;
        for (int c = 0; c < nch; c++) if (!E->shadow[c].shared_late) { k31_engine* X = &E->shadow[c]; { k31_engine* E = X; PM(P_AR_SHARED); } CK(as_post_reduce(X, c, X->part_bf, len[c], K31_H)); }
        PM(P_EXPERTS);
        ridx_dump(E, L, rows);
        // PEX: the requests (all rows of the wave) go out before the TP experts start; the TP experts with the
        // PEX slots taken out, fp32; the PEX sums added; then the chunks' casts and posts
        if (pon) {
            int perr = 0;
            PM(P_PEXB);
            const int32_t* rx = (pex_y16 && pex_early && !getenv("K31_RIDX_DUMP"))
                ? pex_eng_begin_async_rest(E->pex, L, rows, do_early_h0 ? 1 : 0, E->lat, E->ridx, E->rw,
                                           do_cc0 ? E->shadow[0].xn : 0, do_cc0 ? len[0] : 0, E->s, &perr)
                : pex_eng_begin(E->pex, L, rows, E->lat, E->ridx, E->rw, E->s, &perr);
            if (perr) return -1;
            if (shlate) for (int c = 0; c < nch; c++) {      // the shared experts under the PEX answers' flight, then their posts
                if (do_cc0 && c == 0) continue;
                k31_engine* X = &E->shadow[c];
                if (!X->shared_late) continue;               // (K31_SHARED_KEEP_DCP: this chunk's ran in the front)
                CK(moe_shared(X, L, len[c]));
                { k31_engine* E = X; PM(P_AR_SHARED); } CK(as_post_reduce(X, c, X->part_bf, len[c], K31_H));
            }
            static int lue = -1; if (lue < 0) lue = getenv("K31_LU_EARLY") ? atoi(getenv("K31_LU_EARLY")) : 1;
            const int pe = pe_env && L + 1 < K31_LAYERS;
            if (pex_y16) {
                k31_moe_y16 yb; memset(&yb, 0, sizeof yb);
                yb.n = nch;
                for (int c = 0, o = 0; c < nch; o += len[c], c++) { yb.row0[c] = o; yb.base[c] = (g_roce_p12_mask & 4) ? E->shadow[c].ybf : (BF16*)k31_roce_async_send_ptr(E->c->roce, AS_M(c)); }
                yb.row0[nch] = rows;
                PM(P_EXPERTS);
                if (arq_is_stream_mode(E->m)) CK(arq_on_layer_begin(E->m, L, E->s));
                if (m->s8) CK(s8_tier_prefill_layer_begin(m, L, E->s));
                if (pe_home) {
                    static int splitc_h = -1; if (splitc_h < 0) splitc_h = getenv("K31_MOE_SPLITC") ? atoi(getenv("K31_MOE_SPLITC")) : 1;
                    int deferred = 0;
                    if (splitc_h) CK(k31_moe_experts_dev16_split(&l->moe_dev, E->lat, rx, E->rw, rows, &yb, E->ws, E->ws_bytes, E->s, &deferred));
                    else CK(k31_moe_experts_dev16(&l->moe_dev, E->lat, rx, E->rw, rows, 0, &yb, E->ws, E->ws_bytes, E->s));
                    if (m->s8) CK(s8_tier_prefill_layer_end(m, L, E->s));
                    const int is_dual_half = (rows >= 2) &&
                        !(pex_eng_chunk_needs_y16(E->pex, 0, 1) && pex_eng_chunk_needs_y16(E->pex, rows - 1, rows));
                    uint32_t posted_mask = 0;
                    for (int c = 0; c < nch; c++) {
                        if (!pex_eng_chunk_needs_y16(E->pex, yb.row0[c], yb.row0[c + 1])) {
                            if (deferred) {
                                PM(P_EXPERTS);
                                CK(k31_moe_combine16_rows(&l->moe_dev, rx, E->rw, rows, yb.row0[c], yb.row0[c + 1], &yb, E->ws, E->ws_bytes, E->s));
                            }
                            CK(as_post_routed(&E->shadow[c], c, len[c], 0));
                            posted_mask |= (1u << c);
                        }
                    }
                    if (deferred) {
                        for (int c = 0; c < nch; c++) {
                            if (!(posted_mask & (1u << c))) {
                                PM(P_EXPERTS);
                                CK(k31_moe_combine16_rows(&l->moe_dev, rx, E->rw, rows, yb.row0[c], yb.row0[c + 1], &yb, E->ws, E->ws_bytes, E->s));
                            }
                        }
                    }
                    if (lue) CK(wave_prepare_lu(E, nch, l));
                    if (pe) {
                        if (is_dual_half) CK(prep_layer_att(L + 1));
                        else { CK(prep_layer(L + 1)); ready = L + 1; }
                    }
                    PM(P_PEXW);
                    CK(pex_eng_wait_y16(E->pex, E->s));
                    if (do_cc0) {
                        k31_engine* X0 = &E->shadow[0];
                        CK(pex_eng_take_cc_y16(E->pex, X0->part_bf, E->s));
                        { k31_engine* E = X0; PM(P_AR_SHARED); }
                        CK(as_post_reduce(X0, 0, X0->part_bf, len[0], K31_H));
                    }
                    for (int c = 0; c < nch; c++) {
                        if (posted_mask & (1u << c)) continue;
                        if (pex_eng_chunk_needs_y16(E->pex, yb.row0[c], yb.row0[c + 1])) {
                            CK(pex_eng_scatter_chunk_y16(E->pex, yb.base[c], yb.row0[c], yb.row0[c + 1], E->s));
                        }
                        CK(as_post_routed(&E->shadow[c], c, len[c], 0));
                    }
                    CK(pex_eng_done_y16(E->pex, E->s));
                    if (pe && is_dual_half) { CK(prep_layer_front(L + 1)); ready = L + 1; }
                    if (!lue) CK(wave_prepare_lu(E, nch, l));
                } else {
                    static int splitc = -1; if (splitc < 0) splitc = getenv("K31_MOE_SPLITC") ? atoi(getenv("K31_MOE_SPLITC")) : 1;
                    int deferred = 0;
                    if (splitc) CK(k31_moe_experts_dev16_split(&l->moe_dev, E->lat, rx, E->rw, rows, &yb, E->ws, E->ws_bytes, E->s, &deferred));
                    else CK(k31_moe_experts_dev16(&l->moe_dev, E->lat, rx, E->rw, rows, 0, &yb, E->ws, E->ws_bytes, E->s));
                    if (deferred) {
                        for (int c = 0; c < nch; c++) {
                            PM(P_EXPERTS);
                            CK(k31_moe_combine16_rows(&l->moe_dev, rx, E->rw, rows, yb.row0[c], yb.row0[c + 1], &yb, E->ws, E->ws_bytes, E->s));
                            CK(as_post_routed(&E->shadow[c], c, len[c], 0));
                        }
                    } else for (int c = 0; c < nch; c++) CK(as_post_routed(&E->shadow[c], c, len[c], 0));
                    if (m->s8) CK(s8_tier_prefill_layer_end(m, L, E->s));
                    if (lue) CK(wave_prepare_lu(E, nch, l));
                    if (pe) { CK(prep_layer(L + 1)); ready = L + 1; }
                    if (!lue) CK(wave_prepare_lu(E, nch, l));
                }
            } else {
                PM(P_EXPERTS);
                CK(moe_dev_run(E, l, E->lat, rx, E->rw, rows, E->y32));
                if (lue) CK(wave_prepare_lu(E, nch, l));
                if (pe && pe_home) { CK(prep_layer(L + 1)); ready = L + 1; }      // under the PEX answers' flight
                PM(P_PEXW);
                CK(pex_eng_end(E->pex, L, rows, E->lat, E->ridx, E->rw, E->y32, E->ws, E->ws_bytes, E->s));
                for (int c = 0; c < nch; c++) CK(as_post_routed(&E->shadow[c], c, len[c], 1));
                if (pe && !pe_home) { CK(prep_layer(L + 1)); ready = L + 1; }    // under the routed all-reduce's wait
                if (!lue) CK(wave_prepare_lu(E, nch, l));
            }
        } else if (E->moe_b16 && !l->mixed) {      // the bf16 sums of chunk c straight into its AS_M send area (its previous use was taken)
            k31_moe_y16 yb; memset(&yb, 0, sizeof yb);
            yb.n = nch;
            for (int c = 0, o = 0; c < nch; o += len[c], c++) { yb.row0[c] = o; yb.base[c] = (g_roce_p12_mask & 4) ? E->shadow[c].ybf : (BF16*)k31_roce_async_send_ptr(E->c->roce, AS_M(c)); }
            yb.row0[nch] = rows;
            // K31_MOE_SPLITC (default 1): the combine chunk by chunk, each chunk's sums posted right after
            // its combine, so that they travel while the next chunks are combined (same bits); 0 = one combine, then
            // the posts
            static int splitc = -1; if (splitc < 0) splitc = getenv("K31_MOE_SPLITC") ? atoi(getenv("K31_MOE_SPLITC")) : 1;
            int deferred = 0;
            if (arq_is_stream_mode(E->m)) CK(arq_on_layer_begin(E->m, L, E->s));
            if (m->s8) CK(s8_tier_prefill_layer_begin(m, L, E->s));
            if (splitc) CK(k31_moe_experts_dev16_split(&l->moe_dev, E->lat, E->ridx, E->rw, rows, &yb, E->ws, E->ws_bytes, E->s, &deferred));
            else CK(k31_moe_experts_dev16(&l->moe_dev, E->lat, E->ridx, E->rw, rows, 0, &yb, E->ws, E->ws_bytes, E->s));
            if (deferred) {
                for (int c = 0; c < nch; c++) {
                    PM(P_EXPERTS);
                    CK(k31_moe_combine16_rows(&l->moe_dev, E->ridx, E->rw, rows, yb.row0[c], yb.row0[c + 1], &yb, E->ws, E->ws_bytes, E->s));
                    CK(as_post_routed(&E->shadow[c], c, len[c], 0));
                }
            } else for (int c = 0; c < nch; c++) CK(as_post_routed(&E->shadow[c], c, len[c], 0));
            if (m->s8) CK(s8_tier_prefill_layer_end(m, L, E->s));
        } else {
            CK(moe_dev_run(E, l, E->lat, E->ridx, E->rw, rows, E->y32));
            for (int c = 0; c < nch; c++) CK(as_post_routed(&E->shadow[c], c, len[c], 1));
        }
        if (!pon) CK(wave_prepare_lu(E, nch, l));      // (the PEX branch prepared them above)
        stag = stag_env & 2;
        for (int i = 0; i < (stag ? nch + 1 : 2 * nch); i++) {
            const int c5 = stag ? i : (i < nch ? i : -1), c6 = stag ? i - 1 : (i >= nch ? i - nch : -1);
            if (c5 >= 0 && c5 < nch) CK(as_tail1(&E->shadow[c5], c5, len[c5]));
            if (c6 >= 0 && c6 < nch) CK(as_tail2(&E->shadow[c6], c6, L, len[c6]));
        }
    }
    for (int c = 0; c < nch; c++) E->shadow[c].shared_late = 0;      // (the synchronous waves and the tails run the shared experts in the front)
    if (next) CK(wave_prepare(E, nch, 0, HEAD, 1, 3));
    off = 0;
    for (int c = 0; c < nch; c++) {
        k31_engine* X = &E->shadow[c];
        CK(as_take_xn(X, c, len[c]));      // the final norm of every row
        CK(step_end(X, len[c], next != 0));
        if (final_h) CU(cudaMemcpyAsync(final_h + (size_t)off * K31_H, X->xn, (size_t)len[c] * K31_H * 2, cudaMemcpyDeviceToDevice, X->s));
        off += len[c];
    }
    E->w_busy = 1; E->w_nch = nch; E->w_next = next;
    for (int c = 0; c < nch; c++) E->w_len[c] = len[c];
    return 0;
}

// wait for the wave enqueued on parent E and collect its next tokens
static int wave_finish(k31_engine* E) {
    if (!E->w_busy) return 0;
    for (int c = 0; c < E->w_nch; c++) CU(k31_sync(E->shadow[c].s));      // K31_CUDA_SYNC (host/cores.h)
    CU(k31_sync(E->zstream));
    CU(k31_sync(E->s));
    if (E->m->s8) s8_tier_prefill_wave_end(E->m);
    if (E->c->roce) {      // a collective that timed out returns from its kernel without a CUDA error: ask the communicator
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] prefill wave: RoCE collectives failed: %s\n", E->m->rank, msg); return -1; }
    }
    if (E->prof_on == 2) {      // wave profile: the marks of this wave (all on E->s) -> prof_ms, one call a wave
        if (E->prof_n >= K31_PROF_CAP && E->m->rank == 0) fprintf(stderr, "[rank 0] wave profile: mark buffer full (%d)\n", E->prof_n);
        for (int i = 0; i + 1 < E->prof_n; i++) { float ms = 0; cudaEventElapsedTime(&ms, E->prof_ev[i], E->prof_ev[i + 1]); E->prof_ms[E->prof_cat[i]] += ms; }
        E->prof_calls++; E->prof_n = 0;
    }
    if (E->prof_on == 3 && E->prof_n >= 2) {      // collective timing of the pipelined wave (start / end pairs on the collective stream)
        double busy = 0; float span = 0;
        for (int i = 0; i + 1 < E->prof_n; i += 2) { float ms = 0; cudaEventElapsedTime(&ms, E->prof_ev[i], E->prof_ev[i + 1]); E->prof_ms[E->prof_cat[i]] += ms; busy += ms; }
        cudaEventElapsedTime(&span, E->prof_ev[0], E->prof_ev[E->prof_n - 1]);
        E->prof_ms[P_END] += span - busy;      // collective stream idle inside the wave
        E->prof_calls++; E->prof_n = 0;
    }
    int off = 0;
    for (int c = 0; c < E->w_nch; c++) { if (E->w_next) memcpy(E->w_next + off, E->shadow[c].h_next, (size_t)E->w_len[c] * 4); off += E->w_len[c]; }
    E->w_busy = 0;
    const int wave_end_pos = (E->w_nch > 0 && E->shadow) ? (E->shadow[E->w_nch - 1].pos + E->w_len[E->w_nch - 1]) : (E->pos + off);
    if (E->m->s8) s8_tier_set_context_pos(E->m, wave_end_pos);
    if (E->m->arq) arq_set_context_pos(E->m, wave_end_pos);
    if (E->livemix && E->lm_cnt && !E->twin && off > 0) CK(livemix_tp_on_prefill_wave(E, E->lm_cnt, off, E->s, wave_end_pos));
    if (E->m->s8 && E->m->s8->is_x1_mode && E->lm_cnt && !E->twin && off > 0)
        CK(s8_tier_x1_on_prefill_wave(E->m, E->lm_cnt, off, E->s));
    if (E->m->arq && E->lm_cnt && !E->twin && !E->livemix && !(E->m->s8 && E->m->s8->is_x1_mode) && off > 0)
        CK(arq_on_prefill_wave(E->m, E->lm_cnt, off, wave_end_pos, E->s));
    return 0;
}
// the second wave parent: a copy of the main engine with its own stream, cuBLAS handle, wave-level buffers (latents,
// routing, routed sums, expert workspace), chunk engines / pools (shadow_init) and NCCL communicator
static int twin_init(k31_engine* E) {
    if (comm_dup(E->c, &E->comm2)) return -1;
    k31_engine* T = (k31_engine*)calloc(1, sizeof(k31_engine));
    if (!T) return -1;
    memcpy((void*)T, (const void*)E, sizeof *T);
    T->p12_tmp = 0; T->p12_head_tmp = 0;
    T->tp4_ws_h1 = 0; T->tp4_ws_h1_bytes = 0; T->tp4_s_h1 = 0; memset(T->tp4_evs, 0, sizeof T->tp4_evs);
    T->twin = 0; T->shadow = 0; T->c = &E->comm2; T->w_busy = 0; T->pipe_waves = 1;
    T->xl_log = 0; T->xl_log_d = 0; T->xl_wlog = 0; T->xl_wlog_d = 0; T->lm_cnt = 0; T->xl_all = 1;      // (K31_XLIVE) as the shadows
    CU(cudaStreamCreateWithFlags(&T->s, cudaStreamNonBlocking));
    if (E->m->n_mix1 && k31_moe_mix_prepare(T->s)) return -1;      // (K31_XMIX)
    CB(cublasCreate(&T->cb)); CB(cublasSetStream(T->cb, T->s)); CB(cublasSetMathMode(T->cb, CUBLAS_DEFAULT_MATH));
    size_t M = (size_t)E->Mmax;
    T->lat = (BF16*)dalloc(M * K31_D * 2); T->ridx = (int32_t*)dalloc(M * K31_TOPK * 4); T->rw = (float*)dalloc(M * K31_TOPK * 4);
    T->y32 = (float*)dalloc(M * K31_D * 4); T->ws = dalloc(E->ws_bytes);
    if (!T->lat || !T->ridx || !T->rw || !T->y32 || !T->ws) { fprintf(stderr, "[rank %d] second wave: allocation failed\n", E->m->rank); return -1; }
    CK(shadow_init(T));
    E->twin = T;
    if (E->m->rank == 0) fprintf(stderr, "[rank 0] two prefill waves in flight (second NCCL communicator)\n");
    return 0;
}

static int init_dcp_decode_roce_slots(k31_engine* E) {
    if (E->dcp <= 1) return 0;
    const int W = E->c->world;
    if (E->as_ddec < 0 && E->c->roce && !E->c->ring4 && k31_roce_stripes(E->c->roce) == 1) {
        size_t sb[2], rb[2];
        int ns = 0;
        const size_t PBL = (size_t)16 * (K31_HEADS_R * K31_KVLORA * 2 + K31_HEADS_R * 4);
        sb[ns] = (size_t)W * PBL; rb[ns] = PBL;
        const int s_dec = ns++;
        int s_cand = -1;
        if (E->dcp < W) {
            const size_t CBQ = ((size_t)2 * 16 * K31_DSA_TOPK + 16) * 4 + (size_t)16 * K31_HEADS_R * 576 * 2;
            sb[ns] = CBQ; rb[ns] = CBQ;
            s_cand = ns++;
        }
        if (k31_roce_async_init(E->c->roce, ns, sb, rb) == 0) {
            E->as_ddec = s_dec;
            E->as_dcand = s_cand;
            if (E->dcp < W) {
                const int g0 = (E->m->rank / E->dcp) * E->dcp;
                int bad = k31_roce_async_group(E->c->roce, E->as_ddec, g0, E->dcp);
                if (E->as_dcand >= 0) bad |= k31_roce_async_group(E->c->roce, E->as_dcand, g0, E->dcp);
                if (bad) { fprintf(stderr, "[rank %d] DCP: decode group slots failed\n", E->m->rank); return -1; }
            }
            if (E->m->rank == 0)
                fprintf(stderr, "[rank 0] DCP %d: decode RoCE scatter slots ready (%d slot(s))\n", E->dcp, ns);
        }
    }
    if (dcp_nccl_on() || (E->dcp < W && (E->as_dcand < 0 || E->as_ddec < 0))) {
        E->graph_on = 0;
        E->mb_graph = 0;
    }
    return 0;
}

int eng_init_pipeline(k31_engine* E) {
    if (E->pipe_chunks >= 2 && !E->shadow) CK(shadow_init(E));
    if (E->pipe_chunks >= 2 && E->pipe_waves >= 2 && !E->twin) CK(twin_init(E));
    CK(init_dcp_decode_roce_slots(E));
    cudaDeviceSynchronize();
    return 0;
}

static int prefill_pipelined(k31_engine* E, const int32_t* ids, int M, BF16* final_h, int32_t* next) {
    if (!E->shadow) CK(shadow_init(E));
    k31_engine* P[2] = {E, E->twin};
    const int np = E->twin ? 2 : 1, pos0 = E->pos;
    int done = 0, w = 0;
    k31_engine* prev = 0;
    while (done < M) {
        int rem = M - done;
        // always pipe_chunks chunks (at least 128 rows each); waves of equal size when the rest needs several
        int nch = E->pipe_chunks; while (nch > 1 && rem < nch * 128) nch--;
        int cap = nch * E->pipe_rows, nw = (rem + cap - 1) / cap;
        int rows = (rem + nw - 1) / nw;
        { int q = 8 * nch, up = (rows + q - 1) / q * q; if (up <= rem && up <= cap) rows = up; }      // chunk rows divide by the world size
        // the asynchronous wave and the sequence-parallel steps need every chunk a multiple of the world size (wave_async_ok,
        // prefill_wave wsp). The last wave of a call gets the rest, often not such a multiple (6000 tokens: 2048 dense +
        // 3952 = 4 x 988): it fell back whole. K31_PIPE_ALIGN (default 1): chunks of whole W-row blocks, and a rest of
        // rows % W rows (1..W-1) as one more tiny wave; 0 = the balanced split of before.
        static int align = -1; if (align < 0) align = getenv("K31_PIPE_ALIGN") ? atoi(getenv("K31_PIPE_ALIGN")) : 1;
        const int W = E->c->world;
        if (align && rows % W) {
            int body = rows - rows % W, nb = nch;
            while (nb > 1 && body < nb * 128) nb--;
            if (body >= nb * 128) { rows = body; nch = nb; }      // else the wave cannot be asynchronous anyway: as before
        }
        int len[8];
        if (align && rows % W == 0) {        // W-row blocks, as even as they go (sizes differ by W at most)
            const int nbk = rows / W;
            for (int c = 0; c < nch; c++) len[c] = W * (nbk / nch + (c < nbk % nch ? 1 : 0));
        } else for (int c = 0; c < nch; c++) len[c] = rows / nch + (c < rows % nch ? 1 : 0);      // balanced chunks
        k31_engine* Q = P[w % np];
        CK(wave_finish(Q));                 // the wave before the previous one (np = 2), or the previous one (np = 1)
        if (E->m->s8) s8_tier_set_context_pos(E->m, pos0 + done + rows);
        if (E->m->arq) arq_set_context_pos(E->m, pos0 + done + rows);
        if (wave_async_ok(Q, nch, len)) CK(prefill_wave_async(Q, pos0 + done, ids + done, nch, len, final_h ? final_h + (size_t)done * K31_H : 0, next ? next + done : 0));
        else CK(prefill_wave(Q, prev, pos0 + done, ids + done, nch, len, final_h ? final_h + (size_t)done * K31_H : 0, next ? next + done : 0));
        prev = Q; done += rows; w++;
    }
    for (int i = 0; i < np; i++) CK(wave_finish(P[(w + i) % np]));      // oldest first
    E->pos = pos0 + M;
    return 0;
}

// capture the M-row step (with the head) into E->gexec[sp][M] (sp: the step at the current position uses the indexer)
static int graph_capture(k31_engine* E, int M, int sp) {
    double t0 = now_ms();
    cudaGraph_t g = 0;
    CU(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeRelaxed));
    int rc = fwd_enqueue(E, M, 1);
    cudaError_t e = cudaStreamEndCapture(E->s, &g);
    if (rc || e != cudaSuccess) { fprintf(stderr, "[rank %d] graph capture M=%d failed (rc %d, %s)\n", E->m->rank, M, rc, cudaGetErrorString(e)); return -1; }
    size_t nn = 0; cudaGraphGetNodes(g, 0, &nn);
    CU(cudaGraphInstantiate(&E->gexec[sp][M], g, 0));
    cudaGraphDestroy(g);
    if (E->m->rank == 0) fprintf(stderr, "[rank 0] decode graph M=%d%s: %zu nodes, captured in %.0f ms\n", M, sp ? " (indexer)" : "", nn, now_ms() - t0);
    return 0;
}

int eng_prewarm_decode_graphs(k31_engine* E) {
    if (!E || !E->graph_on || E->prof_on || E->dump_dir || arq_is_stream_mode(E->m)) return 0;
    const char* pw = getenv("K31_PREWARM_GRAPHS");
    if (pw && *pw && atoi(pw) == 0) return 0;
    const double t0 = now_ms();
    const int prev_pos = E->pos;
    const int prev_hpos = E->h_pos ? *E->h_pos : 0;
    int32_t saved_ids[16] = {0};
    if (E->h_ids) {
        memcpy(saved_ids, E->h_ids, sizeof(saved_ids));
        memset(E->h_ids, 0, sizeof(saved_ids));
    }
    const int max_sp = (E->long_ctx && E->Cmax >= 2080) ? 1 : 0;
    int n_cap = 0;
    for (int sp = 0; sp <= max_sp; sp++) {
        E->pos = sp ? 2048 : 0;
        if (E->h_pos) *E->h_pos = E->pos;
        for (int M = 1; M <= 16; M++) {
            if (M > E->Mmax || E->gexec[sp][M]) continue;
            if (E->h_tree) k31_tree_init_linear(E->h_tree, M);
            cudaGraph_t g = 0;
            CU(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeRelaxed));
            int rc = fwd_enqueue(E, M, 1);
            cudaError_t e = cudaStreamEndCapture(E->s, &g);
            if (rc || e != cudaSuccess) {
                E->pos = prev_pos;
                if (E->h_pos) *E->h_pos = prev_hpos;
                if (E->h_ids) memcpy(E->h_ids, saved_ids, sizeof(saved_ids));
                fprintf(stderr, "[rank %d] prewarm graph capture M=%d sp=%d failed (rc %d, %s)\n",
                        E->m->rank, M, sp, rc, cudaGetErrorString(e));
                return -1;
            }
            CU(cudaGraphInstantiate(&E->gexec[sp][M], g, 0));
            cudaGraphDestroy(g);
            n_cap++;
        }
    }
    E->pos = prev_pos;
    if (E->h_pos) *E->h_pos = prev_hpos;
    if (E->h_ids) memcpy(E->h_ids, saved_ids, sizeof(saved_ids));
    if (E->m->rank == 0 && n_cap > 0) {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        long avail_kb = 0;
        if (FILE* mf = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof line, mf)) {
                if (sscanf(line, "MemAvailable: %ld kB", &avail_kb) == 1) break;
            }
            fclose(mf);
        }
        fprintf(stderr, "[rank 0] decode graphs prewarmed: %d graphs (M=1..16, sp=0..%d) in %.0f ms, device free %.2f GB, host MemAvailable %.2f GiB\n",
                n_cap, max_sp, now_ms() - t0, fb / 1e9, (double)avail_kb / 1048576.0);
    }
    return 0;
}

static int eng_forward_finish_impl(k31_engine* E, int M, int piped, int32_t* next, double tw0, double tw1) {
    CU(k31_sync(E->s));      // K31_CUDA_SYNC (host/cores.h): decode waits here 50-60 ms a step
    if (M > 16 && !(M >= 128 && piped) && E->m->s8) s8_tier_prefill_wave_end(E->m);
    if (E->c->roce) {      // a timed-out collective leaves no CUDA error (see wave_finish)
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] forward: RoCE collectives failed: %s\n", E->m->rank, msg); return -1; }
    }
    E->t_enq_ms += tw1 - tw0; E->t_wall_ms += now_ms() - tw0; E->t_calls++;
    if (E->xl_log && E->xl_pre) {      // (K31_XLIVE) prompt rows; a chunk of M <= 16 rows wrote the log instead of the counts
        E->xl_rows += M;
        if (M <= 16) xl_fold(E, M);
    }
    const int defer_ta = E->defer_tier_acct;
    E->defer_tier_acct = 0;
    if (!defer_ta) {
        if (E->m->s8) s8_tier_set_context_pos(E->m, E->pos);
        if (E->m->arq) arq_set_context_pos(E->m, E->pos);
        if (E->m->s8 && E->m->s8->is_x1_mode && E->xl_log && M <= 16) CK(s8_tier_x1_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog, 0xFFFFu));
        if (E->m->arq && E->xl_log && M <= 16) CK(arq_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog, 0xFFFFu));
    }
    if (E->livemix && E->xl_log && M <= 16) CK(livemix_tp_on_step_end(E, E->xl_log, M, E->s, E->pos));
    if (E->livemix && E->lm_cnt && M > 16 && !(M >= 128 && piped)) CK(livemix_tp_on_prefill_wave(E, E->lm_cnt, M, E->s, E->pos));
    if (E->m->s8 && E->m->s8->is_x1_mode && E->lm_cnt && M > 16 && !(M >= 128 && piped))
        CK(s8_tier_x1_on_prefill_wave(E->m, E->lm_cnt, M, E->s));
    if (E->m->arq && E->lm_cnt && !E->livemix && !(E->m->s8 && E->m->s8->is_x1_mode) && M > 16 && !(M >= 128 && piped))
        CK(arq_on_prefill_wave(E->m, E->lm_cnt, M, E->pos, E->s));
    if (next && !(M >= 128 && piped)) memcpy(next, E->h_next, (size_t)M * 4);
    if (E->prof_on && E->prof_on != 3 && !(M >= 128 && piped)) {
        for (int i = 0; i + 1 < E->prof_n; i++) { float ms = 0; cudaEventElapsedTime(&ms, E->prof_ev[i], E->prof_ev[i + 1]); E->prof_ms[E->prof_cat[i]] += ms; }
        E->prof_calls++;
    }
    return 0;
}

static int eng_forward_impl(k31_engine* E, const int32_t* ids, const int32_t* parents, int M, BF16* final_h, int32_t* next,
                            int defer_sync = 0, double* out_tw0 = 0, double* out_tw1 = 0) {
    if (M < 1) return -1;
    if (parents && (M > 16 || E->mla_expanded)) return -1;
    if (E->pool && E->h_pmap && E->m && E->m->arq && E->m->arq->fkv_on) {
        const int bp = 64 * (E->dcp > 1 ? E->dcp : 1);
        const int b0 = std::max(0, E->pos / bp);
        const int b1 = std::min(E->pool_np - 1, (E->pos + M + 15) / bp);
        if (b0 <= b1) {
            if (b1 - b0 < 32) {
                int pgs[32], npg = 0;
                for (int b = b0; b <= b1; b++) pgs[npg++] = E->h_pmap[b];
                arq_free_kv_touch_pages(E->m, pgs, npg, E->s);
            } else {
                arq_free_kv_touch_pages(E->m, E->h_pmap + b0, b1 - b0 + 1, E->s);
            }
        }
    }
    const int piped = E->pipe_chunks >= 2 && E->prof_on != 1 && !E->dump_dir;      // the pipelined prefill cuts its own waves
    if (M > E->Mmax && !piped) {      // long prompt: consecutive chunks of at most Mmax rows (states and caches carry over)
        for (int o = 0; o < M; o += E->Mmax) {
            int c = M - o < E->Mmax ? M - o : E->Mmax;
            CK(eng_forward(E, ids + o, c, final_h ? final_h + (size_t)o * K31_H : 0, next ? next + o : 0));
        }
        return 0;
    }
    if (E->pos + M > E->Cmax) { fprintf(stderr, "context %d exceeds Cmax %d\n", E->pos + M, E->Cmax); return -1; }
    if (!E->long_ctx && E->pos + M > E->Cdense) { fprintf(stderr, "context %d exceeds the dense limit %d (start with --cmax > 2048 for the indexer path)\n", E->pos + M, E->Cdense); return -1; }
    if (E->long_ctx && M > 16 && E->pos < 2048 && E->pos + M > 2048) {      // a prefill chunk must not straddle the dense limit
        int a = 2048 - E->pos;
        CK(eng_forward(E, ids, a, final_h, next));
        CK(eng_forward(E, ids + a, M - a, final_h ? final_h + (size_t)a * K31_H : 0, next ? next + a : 0));
        return 0;
    }
    if (!piped && is_tp4(E) && M >= 520 && (M % 8) != 0 && tp4_sp_want(E, M - (M % 8))) {
        const int a = M - (M % 8);
        CK(eng_forward(E, ids, a, final_h, next));
        CK(eng_forward(E, ids + a, M - a, final_h ? final_h + (size_t)a * K31_H : 0, next ? next + a : 0));
        return 0;
    }
    if (!piped && is_tp4(E) && M > 128 && (M % 4) != 0 && tp4_sp_want(E, M - (M % 4))) {
        const int a = M - (M % 4);
        CK(eng_forward(E, ids, a, final_h, next));
        CK(eng_forward(E, ids + a, M - a, final_h ? final_h + (size_t)a * K31_H : 0, next ? next + a : 0));
        return 0;
    }
    if (M <= 16 && E->h_tree) {
        if (parents) { if (k31_tree_init_parents(E->h_tree, M, parents)) return -1; }
        else k31_tree_init_linear(E->h_tree, M);
    }
    double tw0 = now_ms();
    E->prof_n = 0;
    if (E->m->s8) s8_tier_set_context_pos(E->m, E->pos + M);
    if (E->m->arq) arq_set_context_pos(E->m, E->pos + M);
    int use_graph = E->graph_on && M <= 16 && !E->prof_on && !E->dump_dir && !arq_is_stream_mode(E->m) && !s8_tier_2pass_in_verify();
    if (M >= 1 && M <= 16 && !(M >= 128 && piped) && E->m->s8 && E->m->s8->is_x1_mode &&
        !s8_tier_2pass_in_draft() && !s8_tier_2pass_in_verify()) {
        extern int s8_tier_x1_pre_step_harvest(k31_model* m, cudaStream_t compute_s);
        const int hrc = s8_tier_x1_pre_step_harvest(E->m, E->s);
        if (hrc < 0) return -1;
        if (hrc > 0 && use_graph) {
            const int sp_chk = E->long_ctx && E->pos + M > 2048;
            if (!E->gexec[sp_chk][M]) CU(cudaStreamSynchronize(E->s));
        }
    } else if (M >= 1 && M <= 16 && !(M >= 128 && piped) && E->m->arq &&
               !s8_tier_2pass_in_draft() && !s8_tier_2pass_in_verify()) {
        int arq_ch = 0;
        if (arq_pre_step_harvest_and_kick(E->m, E->s, &arq_ch) < 0) return -1;
        if (arq_ch > 0 && use_graph) {
            const int sp_chk = E->long_ctx && E->pos + M > 2048;
            if (!E->gexec[sp_chk][M]) CU(cudaStreamSynchronize(E->s));
        }
    }
    const int live_tp2_pf = (M >= 1 && M <= 16 && !(M >= 128 && piped) && E->xl_log &&
                             s8_tier_2pass_in_draft() && s8_tier_2pass_overlap_active()) ? 1 : 0;
    if (live_tp2_pf) {
        for (int L = 1; L < K31_LAYERS; L++) {
            memset(E->xl_log + (size_t)L * 16 * K31_TOPK, 0xFF, (size_t)M * K31_TOPK * sizeof(uint16_t));
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
    if (!(M >= 128 && piped)) {
        *E->h_pos = E->pos;
        memcpy(E->h_ids, ids, (size_t)M * 4);
        if (E->h_xmask) {
            if (E->xmask_armed) E->xmask_armed = 0;
            else memset(E->h_xmask, 0, 16);
        }
    }
    if (M >= 128 && piped) {
        CK(prefill_pipelined(E, ids, M, final_h, next));          // advances E->pos and synchronizes
    } else {
        if (use_graph) {
            int sp = E->long_ctx && E->pos + M > 2048;
            if (!E->gexec[sp][M]) CK(graph_capture(E, M, sp));
            CU(cudaGraphLaunch(E->gexec[sp][M], E->s));
        } else {
            const int prev_sp = E->sp;
            if (!E->prep && !E->zs && tp4_sp_want(E, M)) E->sp = 1;
            const int frc = fwd_enqueue(E, M, next != 0);
            E->sp = prev_sp;
            CK(frc);
        }
        if (final_h) CU(cudaMemcpyAsync(final_h, E->xn, (size_t)M * K31_H * 2, cudaMemcpyDeviceToDevice, E->s));
        E->pos += M;
    }
    double tw1 = now_ms();
    if (live_tp2_pf) {
        // (Overlap ①) Poll zero-copy mapped E->xl_log while GPU runs Layers 1..92 (~150 ms) to dispatch SSD reads layer-by-layer!
        // Hand back to k31_sync native spin once l_sent >= 68 so end-of-step wakeup jitter is 0.0 us.
        int l_done = 0, l_sent = 0;
        while (l_sent < 68 && cudaStreamQuery(E->s) == cudaErrorNotReady) {
            while (l_done + 1 < K31_LAYERS) {
                const int Lchk = l_done + 1;
                if (!E->m->L[Lchk].moe) { l_done = Lchk; continue; }
                const uint16_t* rowp = E->xl_log + (size_t)Lchk * 16 * K31_TOPK;
                int all_ok = 1;
                for (int i = 0; i < M * K31_TOPK; i++) {
                    if (__atomic_load_n(&rowp[i], __ATOMIC_ACQUIRE) >= (uint16_t)K31_E) { all_ok = 0; break; }
                }
                if (!all_ok) break;
                l_done = Lchk;
            }
            const int l_safe = l_done - 1;
            if (l_safe - l_sent >= 24) {
                if (s8_tier_2pass_prefetch_live_layers(E->m, E->xl_log, M, l_sent + 1, l_safe, 112)) {
                    l_sent = l_safe;
                }
            }
            if (l_sent >= 68) break;
            usleep(300);
        }
    }
    if (defer_sync && M <= 16 && !(M >= 128 && piped)) {
        if (out_tw0) *out_tw0 = tw0;
        if (out_tw1) *out_tw1 = tw1;
        return 0;
    }
    return eng_forward_finish_impl(E, M, piped, next, tw0, tw1);
}

int eng_forward(k31_engine* E, const int32_t* ids, int M, BF16* final_h, int32_t* next) {
    return eng_forward_impl(E, ids, 0, M, final_h, next);
}

int eng_forward_tree(k31_engine* E, const int32_t* ids, const int32_t* parents, int M, BF16* final_h, int32_t* next) {
    return eng_forward_impl(E, ids, parents, M, final_h, next);
}

extern "C" int eng_forward_async_begin(k31_engine* E, const int32_t* ids, const int32_t* parents, int M, BF16* final_h, int32_t* next,
                                       double* out_tw0, double* out_tw1) {
    if (M < 1 || M > 16 || M > E->Mmax) return -1;
    return eng_forward_impl(E, ids, parents, M, final_h, next, 1, out_tw0, out_tw1);
}

extern "C" int eng_forward_async_finish(k31_engine* E, int M, int32_t* next, double tw0, double tw1) {
    const int piped = E->pipe_chunks >= 2 && E->prof_on != 1 && !E->dump_dir;
    return eng_forward_finish_impl(E, M, piped, next, tw0, tw1);
}

void eng_set_xmask(k31_engine* E, const uint8_t* xmask, int M) {
    if (!E || !E->h_xmask) return;
    memset(E->h_xmask, 0, 16);
    if (xmask && M > 0) {
        const int n = M < 16 ? M : 16;
        memcpy(E->h_xmask, xmask, (size_t)n);
        for (int i = 0; i < n; i++) if (xmask[i]) { E->xmask_armed = 1; break; }
    } else {
        E->xmask_armed = 0;
    }
}

void eng_set_defer_tier_account(k31_engine* E, int on) {
    if (E) E->defer_tier_acct = on ? 1 : 0;
}

int eng_finish_tier_account(k31_engine* E, int M, int keep, const int32_t* path) {
    if (!E || M <= 0 || M > 16) return 0;
    E->defer_tier_acct = 0;
    uint32_t mask = 0u;
    if (path) {
        for (int i = 0; i < keep && i < 16; i++) {
            const int r = path[i];
            if (r >= 0 && r < M && r < 16) mask |= (1u << r);
        }
    } else {
        for (int r = 0; r < keep && r < M && r < 16; r++) mask |= (1u << r);
    }
    if (!mask) mask = 1u;
    if (E->m->s8 && E->m->s8->is_x1_mode && E->xl_log) CK(s8_tier_x1_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog, mask));
    if (E->m->arq && E->xl_log) CK(arq_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog, mask));
    return 0;
}

// ---- batched decode of several conversations (fwd.h mb_*)
static void mb_drop_graphs(k31_engine* E) {
    for (int i = 0; i < E->mb_ng; i++) if (E->mb_gexec[i]) cudaGraphExecDestroy(E->mb_gexec[i]);
    E->mb_ng = 0; E->mb_gnext = 0;
}
int eng_mb_lane(k31_engine* E, int l, void* state, const int* tbl, int n) {
    if (!E->pool || !E->long_ctx || E->mla_expanded || l < 0 || l >= K31_MB_MAX || n < 0 || n > E->pool_np || !state) return -1;
    if (!E->d_mpos) { CU(cudaMalloc((void**)&E->d_mpos, K31_MB_MAX * 4)); CU(cudaMallocHost((void**)&E->h_mpos, K31_MB_MAX * 4)); }
    if (!E->d_mblk) { CU(cudaMalloc((void**)&E->d_mblk, K31_MB_MAX * 8)); CU(cudaMallocHost((void**)&E->h_mblk, K31_MB_MAX * 8)); }
    if (!E->d_mtbl[l]) CU(cudaMalloc((void**)&E->d_mtbl[l], (size_t)E->pool_np * 4));
    std::vector<int> h((size_t)E->pool_np);
    for (int i = 0; i < E->pool_np; i++) {
        const int v = i < n ? tbl[i] : E->pool_np;
        if (v < 0 || v > E->pool_np) { fprintf(stderr, "[rank %d] batched decode: bad table entry %d -> %d\n", E->m->rank, i, v); return -1; }
        h[(size_t)i] = v;
    }
    CU(cudaMemcpy(E->d_mtbl[l], h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    if (E->mb_state[l] != state) {      // the graphs hold the state pointers
        if (E->mb_state[l]) mb_drop_graphs(E);
        E->mb_state[l] = state;
        size_t o = 0;      // the eng_state_save layout: every KDA layer's conv state then its recurrent state (+ h1 in TP4)
        for (int L = 0; L < K31_LAYERS; L++) {
            E->mb_conv[l][L] = 0; E->mb_S[l][L] = 0;
            E->mb_conv_h1[l][L] = 0; E->mb_S_h1[l][L] = 0;
            if (!E->conv_state[L] || !E->S[L]) continue;
            E->mb_conv[l][L] = (BF16*)((char*)state + o); o += ST_CONV;
            E->mb_S[l][L] = (float*)((char*)state + o); o += ST_S;
            if (E->conv_state_h1[L] && E->S_h1[L]) {
                E->mb_conv_h1[l][L] = (BF16*)((char*)state + o); o += ST_CONV;
                E->mb_S_h1[l][L] = (float*)((char*)state + o); o += ST_S;
            }
        }
    }
    return 0;
}

// a lane's prev buffers (the state before a block of T >= 2 rows, eng_state_save layout), allocated on first use
static int mb_prev_alloc(k31_engine* E, int l) {
    if (E->mb_prev[l]) return 0;
    void* p = 0;
    CU(cudaMalloc(&p, eng_state_bytes(E)));
    E->mb_prev[l] = p;
    size_t o = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        E->mb_cprev[l][L] = 0; E->mb_Sprev[l][L] = 0;
        E->mb_cprev_h1[l][L] = 0; E->mb_Sprev_h1[l][L] = 0;
        if (!E->conv_state[L] || !E->S[L]) continue;
        E->mb_cprev[l][L] = (BF16*)((char*)p + o); o += ST_CONV;
        E->mb_Sprev[l][L] = (float*)((char*)p + o); o += ST_S;
        if (E->conv_state_h1[L] && E->S_h1[L]) {
            E->mb_cprev_h1[l][L] = (BF16*)((char*)p + o); o += ST_CONV;
            E->mb_Sprev_h1[l][L] = (float*)((char*)p + o); o += ST_S;
        }
    }
    return 0;
}

int eng_forward_mb(k31_engine* E, unsigned mask, const int* T, int dense_lane, const int32_t* ids, const int* pos, int32_t* next) {
    // K31_MB_GRAPH: 0 no graphs, 1 (default) graphs for every step with the block descriptors (below), else for steps of
    // one row a lane only, 2 graphs for every row pattern
    if (E->mb_graph < 0) E->mb_graph = getenv("K31_MB_GRAPH") ? atoi(getenv("K31_MB_GRAPH")) : 1;
    // K31_MB_DEV (default 1): the block descriptors (fwd.h mb_blk) where every per-block call has them (the
    // DCP absorbed path); 0 = the host r0 / T in the launches (a graph per row pattern, as before)
    if (E->mb_dev < 0) E->mb_dev = getenv("K31_MB_DEV") ? atoi(getenv("K31_MB_DEV")) : 1;
    const int mbg = E->mb_graph, blk = E->mb_dev > 0 && E->dcp > 1 && dcp_abs_on(E->dcp);
    int c = 0, M = 0, multi = 0;
    unsigned long long tkey = 0;
    for (int l = 0; l < K31_MB_MAX; l++) if (mask & (1u << l)) {
        if (!E->mb_state[l]) { fprintf(stderr, "[rank %d] batched decode: lane %d not set\n", E->m->rank, l); return -1; }
        const int t = T ? T[c] : 1;
        if (t < 1 || t > 16) return -1;
        if (t >= 2 && mb_prev_alloc(E, l)) return -1;
        E->mb_lane[c] = l; E->mb_r0[c] = M; E->mb_T[c] = t;
        tkey |= (unsigned long long)(t - 1) << (4 * l);
        multi |= t >= 2;
        M += t; c++;
    }
    if (c < 1 || mask >> K31_MB_MAX || M > 16) { fprintf(stderr, "[rank %d] batched decode: %d lanes, %d rows\n", E->m->rank, c, M); return -1; }
    // with the descriptors one graph serves every split of the M rows: a step of more rows than lanes passes every lane's
    // prev buffers (the KDA kernels write them for blocks of T >= 2 only)
    if (blk && M > c) for (int bk = 0; bk < c; bk++) if (mb_prev_alloc(E, E->mb_lane[bk])) return -1;
    for (int bk = 0; bk < c; bk++) {
        if (pos[bk] < 0 || pos[bk] + E->mb_T[bk] > E->Cmax) { fprintf(stderr, "[rank %d] batched decode: position %d\n", E->m->rank, pos[bk]); return -1; }
        E->h_mpos[bk] = pos[bk];
        E->h_mblk[2 * bk] = E->mb_r0[bk]; E->h_mblk[2 * bk + 1] = E->mb_T[bk];
    }
    *E->h_pos = pos[0]; memcpy(E->h_ids, ids, (size_t)M * 4);
    if (E->h_xmask) {
        if (E->xmask_armed) E->xmask_armed = 0;
        else memset(E->h_xmask, 0, 16);
    }
    const double tw0 = now_ms();
    E->prof_n = 0;
    E->mb_n = M; E->mb_c = c; E->mb_dense = dense_lane >= 0 && (mask >> dense_lane & 1) ? dense_lane : -1;
    E->mb_blk = blk; E->mb_tmax = M - c + 1;      // the largest block of M rows in c blocks
    // graph key: the lanes, the dense lane, and the rows of each lane (host r0 / T in the launches) or, with the
    // descriptors, the row count M (bit 63: a descriptor graph)
    const unsigned long long key = blk ? (mask | (unsigned long long)(E->mb_dense + 1) << 8 | (unsigned long long)M << 12 | 1ull << 63)
                                       : (mask | (unsigned long long)(E->mb_dense + 1) << 8 | tkey << 12);
    int rc = 0;
    if (E->graph_on && !E->prof_on && !E->dump_dir && !arq_is_stream_mode(E->m) && (mbg >= 2 || (mbg == 1 && (blk || !multi)))) {
        int gi = -1;
        for (int i = 0; i < E->mb_ng; i++) if (E->mb_gkey[i] == key) gi = i;
        if (gi < 0) {      // capture; the slots are reused in turn once all are taken
            int slot = E->mb_ng < K31_MB_GRAPHS ? E->mb_ng : E->mb_gnext;
            if (E->mb_ng >= K31_MB_GRAPHS) { cudaGraphExecDestroy(E->mb_gexec[slot]); E->mb_gexec[slot] = 0; E->mb_gkey[slot] = ~0ull; E->mb_gnext = (slot + 1) % K31_MB_GRAPHS; }
            const double t0 = now_ms();
            cudaGraph_t g = 0;
            if (cudaStreamBeginCapture(E->s, cudaStreamCaptureModeRelaxed) != cudaSuccess) rc = -1;
            if (!rc) rc = fwd_enqueue(E, M, 1);
            const cudaError_t e = cudaStreamEndCapture(E->s, &g);
            if (e != cudaSuccess || !g) rc = -1;
            if (!rc && cudaGraphInstantiate(&E->mb_gexec[slot], g, 0) != cudaSuccess) rc = -1;
            if (g) cudaGraphDestroy(g);
            if (!rc) { gi = slot; E->mb_gkey[slot] = key; if (E->mb_ng < K31_MB_GRAPHS) E->mb_ng++; }
            if (!rc && E->m->rank == 0) fprintf(stderr, "[rank 0] batched decode graph, lanes 0x%x (%d rows, dense lane %d%s): captured in %.0f ms\n",
                                                mask, M, E->mb_dense, blk ? ", block descriptors" : "", now_ms() - t0);
        }
        if (!rc && gi >= 0) rc = cudaGraphLaunch(E->mb_gexec[gi], E->s) != cudaSuccess;
        else if (!rc) rc = fwd_enqueue(E, M, 1);
    } else {
        static int nanchk = -1; if (nanchk < 0) nanchk = getenv("K31_MB_NANCHECK") ? atoi(getenv("K31_MB_NANCHECK")) : 0;
        const size_t nb = (size_t)K31_LAYERS * K31_MB_NSLOT * 16 * 4;
        if (nanchk && !g_mb_nan) cudaMalloc((void**)&g_mb_nan, nb);
        if (nanchk && g_mb_nan) cudaMemsetAsync(g_mb_nan, 0, nb, E->s);
        rc = fwd_enqueue(E, M, 1);
        if (!rc && nanchk && g_mb_nan) {      // the first half layer with a NaN / Inf row, once a process
            static int told = 0;
            std::vector<unsigned> h(nb / 4);
            cudaMemcpyAsync(h.data(), g_mb_nan, nb, cudaMemcpyDeviceToHost, E->s); cudaStreamSynchronize(E->s);
            static const char* sn[K31_MB_NSLOT] = {"prefix after attention", "prefix after mlp", "moe input lat", "y32 after TP experts", "y32 with PEX"};
            const int order[K31_MB_NSLOT] = {0, 2, 3, 4, 1};      // the slots in the order they are reached within a layer
            for (int L = 0; L < K31_LAYERS && !told; L++) for (int oi = 0; oi < K31_MB_NSLOT && !told; oi++) {
                const int hf = order[oi];
                unsigned rows = 0; for (int r = 0; r < M; r++) if (h[((size_t)L * K31_MB_NSLOT + hf) * 16 + r]) rows |= 1u << r;
                if (!rows) continue;
                told = 1;
                fprintf(stderr, "[rank %d] NANCHECK first NaN/Inf at layer %d: %s (%s), rows 0x%x of %d; blocks", E->m->rank, L, sn[hf],
                        E->m->L[L].mla ? "MLA" : "KDA", rows, M);
                for (int bk = 0; bk < c; bk++) fprintf(stderr, " lane %d rows %d..%d pos %d", E->mb_lane[bk], E->mb_r0[bk], E->mb_r0[bk] + E->mb_T[bk] - 1, pos[bk]);
                fprintf(stderr, "\n");
            }
        }
    }
    E->mb_n = 0; E->mb_dense = -1; E->mb_blk = 0;
    for (int l = 0; l < K31_MB_MAX; l++) E->mb_last_T[l] = 0;
    for (int bk = 0; bk < c; bk++) { E->mb_last_r0[E->mb_lane[bk]] = E->mb_r0[bk]; E->mb_last_T[E->mb_lane[bk]] = E->mb_T[bk]; }
    E->mb_lastM = M;
    if (rc) { fprintf(stderr, "[rank %d] batched decode step failed\n", E->m->rank); return -1; }
    CU(k31_sync(E->s));
    if (E->c->roce) {
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] batched decode: RoCE collectives failed: %s\n", E->m->rank, msg); return -1; }
    }
    E->t_wall_ms += now_ms() - tw0; E->t_calls++;
    if (E->m->s8 && E->m->s8->is_x1_mode && E->xl_log && M <= 16) CK(s8_tier_x1_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog));
    if (E->m->arq && E->xl_log && M <= 16) CK(arq_on_step_end(E->m, E->xl_log, M, E->s, E->xl_wlog));
    if (E->livemix && E->xl_log && M <= 16) CK(livemix_tp_on_step_end(E, E->xl_log, M, E->s));
    if (next) memcpy(next, E->h_next, (size_t)M * 4);
    if (E->prof_on && E->prof_on != 3) {      // K31_PROF=1 (plain launches): the phases of this step
        for (int i = 0; i + 1 < E->prof_n; i++) { float ms = 0; cudaEventElapsedTime(&ms, E->prof_ev[i], E->prof_ev[i + 1]); E->prof_ms[E->prof_cat[i]] += ms; }
        E->prof_calls++;
    }
    return 0;
}

int eng_mb_rollback(k31_engine* E, int ln, int a) {
    if (ln < 0 || ln >= K31_MB_MAX) return -1;
    const int T = E->mb_last_T[ln], r = E->mb_last_r0[ln];
    if (T < 2 || a < 1 || a >= T || !E->mb_prev[ln]) { fprintf(stderr, "[rank %d] batched rollback: lane %d, %d of %d rows\n", E->m->rank, ln, a, T); return -1; }
    for (int L = 0; L < K31_LAYERS; L++) {      // as rollback_enqueue, on the block's rows of the inputs kept in kin[L]
        k31_layer* l = &E->m->L[L];
        if (l->mla) continue;
        BF16* p = E->kin[L];
        k31_kda_io io; memset(&io, 0, sizeof io);
        io.q = p + (size_t)r * K31_A_R; io.k = p + 16 * K31_A_R + (size_t)r * K31_A_R; io.v = p + 32 * K31_A_R + (size_t)r * K31_A_R;
        io.b = p + 80 * K31_A_R + (size_t)r * K31_HEADS_R;
        if (kda_fa_form(l, E->mb_lastM)) { io.fa = p + 80 * K31_A_R + 16 * 16 + (size_t)r * K31_HD; io.fb_w = l->fb; }
        else io.f = p + 64 * K31_A_R + (size_t)r * K31_A_R;
        io.conv_in = E->mb_cprev[ln][L]; io.S_in = E->mb_Sprev[ln][L]; io.conv_out = E->mb_conv[ln][L]; io.S_out = E->mb_S[ln][L];
        CK(k31_kda_step(&l->kda, a, &io, E->ws, E->s));
        if (is_tp4(E) && l->h1 && E->mb_cprev_h1[ln][L]) {
            k31_layer_h1* h = l->h1;
            BF16* p1 = E->kin_h1[L];
            k31_kda_io io1; memset(&io1, 0, sizeof io1);
            io1.q = p1 + (size_t)r * K31_A_R; io1.k = p1 + 16 * K31_A_R + (size_t)r * K31_A_R; io1.v = p1 + 32 * K31_A_R + (size_t)r * K31_A_R;
            io1.b = p1 + 80 * K31_A_R + (size_t)r * K31_HEADS_R;
            if (E->mb_lastM <= 4 && h->aux_ok) { io1.fa = p1 + 80 * K31_A_R + 16 * 16 + (size_t)r * K31_HD; io1.fb_w = h->fb; }
            else io1.f = p1 + 64 * K31_A_R + (size_t)r * K31_A_R;
            io1.conv_in = E->mb_cprev_h1[ln][L]; io1.S_in = E->mb_Sprev_h1[ln][L]; io1.conv_out = E->mb_conv_h1[ln][L]; io1.S_out = E->mb_S_h1[ln][L];
            CK(k31_kda_step(&h->kda, a, &io1, E->ws, E->s));
        }
    }
    E->mb_last_T[ln] = 0;
    return 0;
}

// replay of every KDA layer from the state before the step (see fwd.h): state only, out of place from the shadows the
// step's kernels wrote into the live state; bitwise equal to a direct a-token step. One CUDA graph per (form, a).
static int rollback_enqueue(k31_engine* E, int T, int a) {
    static int kda_dual_rb = -1;
    if (kda_dual_rb < 0) { const char* v = getenv("K31_TP4_KDA_DUAL"); kda_dual_rb = !(v && atoi(v) == 0); }
    for (int L = 0; L < K31_LAYERS; L++) {
        k31_layer* l = &E->m->L[L];
        if (l->mla) continue;
        BF16* p = E->kin[L];
        if (kda_dual_rb && is_tp4(E) && l->h1 && E->conv_prev_h1[L] && E->tp4_ws_h1 &&
            l->nq[NQ_Q].trellis && l->nq[NQ_K].trellis && l->nq[NQ_V].trellis && l->nq[NQ_G].trellis &&
            l->h1->nq[NQ_Q].trellis && l->h1->nq[NQ_K].trellis && l->h1->nq[NQ_V].trellis && l->h1->nq[NQ_G].trellis) {
            k31_layer_h1* h = l->h1;
            BF16* p1 = E->kin_h1[L];
            const int fa_f = kda_fa_form_tp(E->m, l, T);
            k31_kda_io io0, io1;
            memset(&io0, 0, sizeof io0);
            memset(&io1, 0, sizeof io1);
            io0.q = p;  io0.k = p  + 16 * K31_A_R; io0.v = p  + 32 * K31_A_R; io0.b = p  + 80 * K31_A_R;
            io1.q = p1; io1.k = p1 + 16 * K31_A_R; io1.v = p1 + 32 * K31_A_R; io1.b = p1 + 80 * K31_A_R;
            if (fa_f) {
                BF16* fa_sh = p + 80 * K31_A_R + 16 * 16;
                io0.fa = fa_sh; io0.fb_w = l->fb;
                io1.fa = fa_sh; io1.fb_w = h->fb;
            } else {
                io0.f = p  + 64 * K31_A_R;
                io1.f = p1 + 64 * K31_A_R;
            }
            io0.conv_in = E->conv_prev[L];    io0.S_in = E->S_prev[L];    io0.conv_out = E->conv_state[L];    io0.S_out = E->S[L];
            io1.conv_in = E->conv_prev_h1[L]; io1.S_in = E->S_prev_h1[L]; io1.conv_out = E->conv_state_h1[L]; io1.S_out = E->S_h1[L];
            CK(k31_kda_step_tree_dual(&l->kda, &h->kda, a, &io0, &io1, 0, E->ws, E->tp4_ws_h1, E->s));
            continue;
        }
        k31_kda_io io; memset(&io, 0, sizeof io);
        io.q = p; io.k = p + 16 * K31_A_R; io.v = p + 32 * K31_A_R; io.b = p + 80 * K31_A_R;
        if (kda_fa_form(l, T)) { io.fa = p + 80 * K31_A_R + 16 * 16; io.fb_w = l->fb; } else io.f = p + 64 * K31_A_R;
        io.conv_in = E->conv_prev[L]; io.S_in = E->S_prev[L]; io.conv_out = E->conv_state[L]; io.S_out = E->S[L];
        CK(k31_kda_step(&l->kda, a, &io, E->ws, E->s));
        if (is_tp4(E) && l->h1 && E->conv_prev_h1[L]) {
            k31_layer_h1* h = l->h1;
            BF16* p1 = E->kin_h1[L];
            k31_kda_io io1; memset(&io1, 0, sizeof io1);
            io1.q = p1; io1.k = p1 + 16 * K31_A_R; io1.v = p1 + 32 * K31_A_R; io1.b = p1 + 80 * K31_A_R;
            if (T <= 4 && h->aux_ok) { io1.fa = p1 + 80 * K31_A_R + 16 * 16; io1.fb_w = h->fb; } else io1.f = p1 + 64 * K31_A_R;
            io1.conv_in = E->conv_prev_h1[L]; io1.S_in = E->S_prev_h1[L]; io1.conv_out = E->conv_state_h1[L]; io1.S_out = E->S_h1[L];
            CK(k31_kda_step(&h->kda, a, &io1, E->ws, E->s));
        }
    }
    return 0;
}

int eng_rollback(k31_engine* E, int T, int a) {
    if (!E->spec_on || T < 2 || T > 16 || a < 1 || a >= T) return -1;
    E->pos -= T - a;
    static int kda_dual_rbg = -1;
    if (kda_dual_rbg < 0) { const char* v = getenv("K31_TP4_KDA_DUAL"); kda_dual_rbg = !(v && atoi(v) == 0); }
    int form = (kda_dual_rbg && is_tp4(E)) ? (T <= kda_fa_max(E->m)) : (T <= 4);
    if (E->graph_on) {
        if (!E->gexec_rb[form][a]) {
            cudaGraph_t g = 0;
            CU(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeRelaxed));
            int rc = rollback_enqueue(E, T, a);
            cudaError_t e = cudaStreamEndCapture(E->s, &g);
            if (rc || e != cudaSuccess) { fprintf(stderr, "[rank %d] rollback graph a=%d failed\n", E->m->rank, a); return -1; }
            CU(cudaGraphInstantiate(&E->gexec_rb[form][a], g, 0));
            cudaGraphDestroy(g);
        }
        CU(cudaGraphLaunch(E->gexec_rb[form][a], E->s));
    } else {
        CK(rollback_enqueue(E, T, a));
    }
    return 0;
}

// Single-launch in-place path compaction across all 93 layers when a secondary SpecTree branch is accepted.
// Grid: K31_LAYERS, Block: 256. Sequential k = 1 .. a - 1 with __syncthreads() is race-free because
// 0 == path[0] < path[1] < ... < path[a - 1] implies path[k'] > k for all k' > k.
__global__ void pack_tree_step_k(BF16* const* __restrict__ kin_ptrs, BF16* const* __restrict__ kin_h1_ptrs,
                                 BF16* const* __restrict__ mlat_ptrs, BF16* const* __restrict__ ixk_ptrs,
                                 int mlat_base, const int32_t* __restrict__ path, int a) {
    const int L = blockIdx.x, tid = threadIdx.x;
    BF16* kin = kin_ptrs ? kin_ptrs[L] : 0;
    BF16* kh1 = kin_h1_ptrs ? kin_h1_ptrs[L] : 0;
    BF16* mlat = mlat_ptrs ? mlat_ptrs[L] : 0;
    BF16* ixk = ixk_ptrs ? ixk_ptrs[L] : 0;
    for (int k = 1; k < a; k++) {
        const int src = path[k];
        if (src != k) {
            if (kin) {
                for (int s = 0; s < 5; s++) {
                    BF16* base = kin + (size_t)s * 16 * K31_A_R;
                    for (int i = tid; i < K31_A_R; i += blockDim.x) base[k * K31_A_R + i] = base[src * K31_A_R + i];
                }
                BF16* bb = kin + 80 * K31_A_R;
                if (tid < K31_HEADS_R) bb[k * K31_HEADS_R + tid] = bb[src * K31_HEADS_R + tid];
                BF16* fa = bb + 16 * 16;
                if (tid < K31_HD) fa[k * K31_HD + tid] = fa[src * K31_HD + tid];
            }
            if (kh1) {
                for (int s = 0; s < 5; s++) {
                    BF16* base = kh1 + (size_t)s * 16 * K31_A_R;
                    for (int i = tid; i < K31_A_R; i += blockDim.x) base[k * K31_A_R + i] = base[src * K31_A_R + i];
                }
                BF16* bb = kh1 + 80 * K31_A_R;
                if (tid < K31_HEADS_R) bb[k * K31_HEADS_R + tid] = bb[src * K31_HEADS_R + tid];
                BF16* fa = bb + 16 * 16;
                if (tid < K31_HD) fa[k * K31_HD + tid] = fa[src * K31_HD + tid];
            }
            if (mlat) {
                const size_t dst_r = (size_t)(mlat_base + k) * 576, src_r = (size_t)(mlat_base + src) * 576;
                for (int i = tid; i < 576; i += blockDim.x) mlat[dst_r + i] = mlat[src_r + i];
            }
            if (ixk && tid < K31_DSA_HD) {
                ixk[k * K31_DSA_HD + tid] = ixk[src * K31_DSA_HD + tid];
            }
        }
        __syncthreads();
    }
}

int eng_commit_tree(k31_engine* E, int T, const int32_t* path, int a) {
    if (!E->spec_on || !path || T < 1 || T > 16 || a < 1 || a > T) return -1;
    if (path[0] != 0) return -1;
    int is_prefix = 1;
    for (int k = 1; k < a; k++) {
        if (path[k] <= path[k - 1] || path[k] >= T) return -1;
        if (path[k] != k) is_prefix = 0;
    }
    if (is_prefix) {
        if (a == T) return 0;
        return eng_rollback(E, T, a);
    }
    // Secondary branch rescue: a >= 2 and a < T (since path[a-1] >= a -> T > a)
    const int pos0 = E->pos - T;
    if (pos0 < 0) return -1;
    for (int k = 0; k < a; k++) E->h_tpath[k] = path[k];
    CU(cudaMemcpyAsync(E->d_tpath, E->h_tpath, (size_t)a * 4, cudaMemcpyHostToDevice, E->s));
    const int mlat_base = (E->dcp > 1 || E->pool || g_mlat12.on) ? 0 : pos0;
    pack_tree_step_k<<<K31_LAYERS, 256, 0, E->s>>>(E->d_kin_ptrs, E->d_kin_h1_ptrs, E->d_mlat_ptrs, E->d_ixk_ptrs,
                                                   mlat_base, E->d_tpath, a);
    CU(cudaGetLastError());
    if (E->dcp > 1 || E->pool || g_mlat12.on || E->long_ctx) {
        *E->h_pos = pos0 + 1;
        CU(cudaMemcpyAsync(E->d_pos, E->h_pos, 4, cudaMemcpyHostToDevice, E->s));
        for (int L = 0; L < K31_LAYERS; L++) {
            k31_layer* l = &E->m->L[L];
            if (!l->mla) continue;
            if (E->dcp > 1 || E->pool || g_mlat12.on) {
                if (E->pool) CK(hk_dcp_scatter_rows_pm(E->mlat_step[L] + 576, a - 1, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->pmap, E->perr, E->pool_np, 0, E->s));
                else CK(hk_dcp_scatter_rows(E->mlat_step[L] + 576, a - 1, E->d_pos, E->dcp, E->dcp_j, E->mlat[L], E->cap_local, E->mden[L], E->s));
            }
            if (E->long_ctx) {
                if (E->dcp > 1) CK(k31_dsa_key_store_dcp(&l->dsa, E->ixk_step[L] + K31_DSA_HD, K31_DSA_HD, a - 1, E->ixk[L], E->d_pos, E->Cmax, E->dcp, E->dcp_j, E->s));
                else CK(k31_dsa_key_store(&l->dsa, E->ixk_step[L] + K31_DSA_HD, K31_DSA_HD, a - 1, E->ixk[L], E->d_pos, E->Cmax, E->s));
            }
        }
    }
    return eng_rollback(E, T, a);
}
