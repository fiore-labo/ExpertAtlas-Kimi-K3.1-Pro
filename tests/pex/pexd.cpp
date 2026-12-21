// pexd.cpp: the PEX node daemon. Loads the experts this node owns (the 8 TP slices of each,
// tools/pex_pack.py), serves its links (host/pexlink.h, server role), and for every request runs the layer's experts
// exactly as the TP ranks would (pex_compute) and sends y[M][3584] fp32 back.
//
//   pexd --pex P --map MAP --dir DIR --link DEV:SERVER_IP:PORT [--link ...]
//
// One thread a link (own stream, buffers and workspace; the tables are shared). Requests on a link arrive in order,
// one outstanding at a time (the TP rank waits for the response before its next request on that link).
#include "pex.h"
#include "livemix.h"
#include "bits.h"
#include "pexlink.h"
#include "cores.h"
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <algorithm>
#include <pthread.h>
#include <string>
#include <vector>

static double now_s() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

struct link_job {
    int id, pex, mmax;
    std::string dev, ip; int port;
    const k31_pex_tables* T; const int8_t* owner_d; const int8_t* own_h;
    int rc;
    int nlinks;                  // an exchange (pex_node_swap) rewrites the shared tables: only with one link
};

// the response as bf16 (round to nearest even), straight into the link's send area
__global__ void pexd_k_bf16(const float4* __restrict__ y, uint2* __restrict__ out, size_t n4) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = y[i];
        uint32_t lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
        out[i] = make_uint2(lo, hi);
    }
}
#define K31_PEX_CC_INIT_FLAG 0x800u
#define K31_PEX_CC_RUN_FLAG  0x1000u
static inline size_t pexd_al256(size_t b) { return (b + 255u) & ~(size_t)255u; }

struct pexd_cc_state {
    uint8_t* blob[2];
    size_t blob_bytes[2];
    k31_exl3_mat mat[2][K31_LAYERS][3];
    int layer_ok[K31_LAYERS];
    int n_loaded;
    uint8_t* fold_buf;
    size_t fold_cap;
    uint8_t* xn_buf;
    __nv_bfloat16* sa_buf;
    size_t sa_rows;
    cublasHandle_t cb;
    int folded_L;
    k31_exl3_fold f_gu4, f_sd0, f_sd1;
    void *wf_gu4, *wf_sd0, *wf_sd1;
};

static int pexd_cc_prefold(pexd_cc_state* C, int L, cudaStream_t s) {
    if (!C || L < 1 || L >= K31_LAYERS || !C->layer_ok[L] || !C->fold_buf) return -1;
    if (C->folded_L == L) return 0;
    const k31_exl3_mat* gu4[4] = {&C->mat[0][L][0], &C->mat[0][L][1], &C->mat[1][L][0], &C->mat[1][L][1]};
    const k31_exl3_mat* sd0 = &C->mat[0][L][2];
    const k31_exl3_mat* sd1 = &C->mat[1][L][2];
    const size_t b_gu4 = pexd_al256(k31_exl3_fold_bytes(gu4, 4));
    const size_t b_sd0 = pexd_al256(k31_exl3_fold_bytes(&sd0, 1));
    const size_t b_sd1 = pexd_al256(k31_exl3_fold_bytes(&sd1, 1));
    if (!b_gu4 || !b_sd0 || !b_sd1 || b_gu4 + b_sd0 + b_sd1 > C->fold_cap) return -1;
    C->wf_gu4 = C->fold_buf;
    C->wf_sd0 = C->fold_buf + b_gu4;
    C->wf_sd1 = C->fold_buf + b_gu4 + b_sd0;
    if (k31_exl3_fold_prepare(gu4, 4, K31_FOLD_BF16, C->wf_gu4, &C->f_gu4, s) ||
        k31_exl3_fold_prepare(&sd0, 1, K31_FOLD_BF16, C->wf_sd0, &C->f_sd0, s) ||
        k31_exl3_fold_prepare(&sd1, 1, K31_FOLD_BF16, C->wf_sd1, &C->f_sd1, s)) return -1;
    C->folded_L = L;
    return 0;
}

static int pexd_cc_unpack_one(pexd_cc_state* C, int pidx, const void* req, size_t bytes, cudaStream_t s) {
    if (bytes < 256) return -1;
    const uint32_t* hd = (const uint32_t*)req;
    const int L = (int)hd[1];
    if (hd[0] != K31_PEX_MAGIC || L < 1 || L >= K31_LAYERS || hd[2] != 3u) return -1;
    const size_t tot_blob = ((size_t)hd[5] << 32) | (size_t)hd[4];
    const size_t layer_off = ((size_t)hd[7] << 32) | (size_t)hd[6];
    if (!C->blob[pidx]) {
        if (tot_blob == 0 || cudaMalloc((void**)&C->blob[pidx], tot_blob) != cudaSuccess) return -1;
        C->blob_bytes[pidx] = tot_blob;
    } else if (tot_blob != C->blob_bytes[pidx]) {
        return -1;
    }
    size_t cur = 256, dcur = layer_off;
    for (int mj = 0; mj < 3; mj++) {
        const int b = 8 + mj * 8;
        const int k = (int)hd[b + 0], n = (int)hd[b + 1], K = (int)hd[b + 2], mcg = (int)hd[b + 3];
        const size_t tr_b = hd[b + 4], su_b = hd[b + 5], sv_b = hd[b + 6], mat_al = hd[b + 7];
        const size_t tr_al = pexd_al256(tr_b), su_al = pexd_al256(su_b), sv_al = pexd_al256(sv_b);
        if (mat_al != tr_al + su_al + sv_al || cur + mat_al > bytes || dcur + mat_al > C->blob_bytes[pidx]) return -1;
        uint8_t* db = C->blob[pidx] + dcur;
        if (cudaMemcpyAsync(db, (const uint8_t*)req + cur, mat_al, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
        k31_exl3_mat* w = &C->mat[pidx][L][mj];
        w->trellis = (const int16_t*)db;
        w->suh = (const __half*)(db + tr_al);
        w->svh = (const __half*)(db + tr_al + su_al);
        w->k = k; w->n = n; w->K = K; w->mcg = mcg;
        cur += mat_al;
        dcur += mat_al;
    }
    return cur == bytes ? 0 : -1;
}

int pex_compute_bf16(const k31_pex_tables* T, int L, const int8_t* owner_L, int p, int already_masked,
                     const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M,
                     __nv_bfloat16* out0, int M0, __nv_bfloat16* out1,
                     float* y, float* ytmp, int32_t* ridx_p, void* ws, size_t ws_bytes, cudaStream_t s, int* wrote_bf16);

// dual-parent prefill: merge Link 0 (M0 rows) + Link 1 (M1 rows) request bodies into one contiguous [M0+M1] body,
// masking ridx slots not owned by `pex` to -1 on the fly (eliminating pex_mask_own).
// When lat0_staged != 0, dm[0 .. M0*LW) was already copied asynchronously when Link 0 arrived early, so skip re-copying lat0.
__global__ void pexd_k_merge2(const uint4* __restrict__ b0, int M0, const uint4* __restrict__ b1, int M1,
                              uint4* __restrict__ dm, int lat0_staged, const int8_t* __restrict__ own_L, int pex) {
    const size_t LW = K31_D * 2 / 16, RW = K31_TOPK * 4 / 16;
    const size_t M = (size_t)(M0 + M1);
    const size_t nl0 = (size_t)M0 * LW, nl = M * LW;
    const size_t nr0 = (size_t)M0 * RW, nr = M * RW;
    const size_t start = lat0_staged ? nl0 : 0;
    const size_t tot = nl + 2 * nr;
    for (size_t i = start + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v;
        if (i < nl) {
            v = (i < nl0) ? b0[i] : b1[i - nl0];
        } else if (i < nl + nr) {
            const size_t k = i - nl;
            v = (k < nr0) ? b0[nl0 + k] : b1[(size_t)M1 * LW + (k - nr0)];
            const int32_t e0 = (int32_t)v.x, e1 = (int32_t)v.y, e2 = (int32_t)v.z, e3 = (int32_t)v.w;
            v.x = (uint32_t)((e0 >= 0 && e0 < K31_E && own_L[e0] == pex) ? e0 : -1);
            v.y = (uint32_t)((e1 >= 0 && e1 < K31_E && own_L[e1] == pex) ? e1 : -1);
            v.z = (uint32_t)((e2 >= 0 && e2 < K31_E && own_L[e2] == pex) ? e2 : -1);
            v.w = (uint32_t)((e3 >= 0 && e3 < K31_E && own_L[e3] == pex) ? e3 : -1);
        } else {
            const size_t k = i - nl - nr;
            v = (k < nr0) ? b0[nl0 + nr0 + k] : b1[(size_t)M1 * (LW + RW) + (k - nr0)];
        }
        dm[i] = v;
    }
}
// dual-parent prefill: convert y[0..M0) -> Link 0 send area and y[M0..M0+M1) -> Link 1 send area in one pass
__global__ void pexd_k_bf16_split2(const float4* __restrict__ y, uint2* __restrict__ out0, size_t n4_0,
                                   uint2* __restrict__ out1, size_t n4_1) {
    const size_t tot = n4_0 + n4_1;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = y[i];
        uint32_t lo, hi;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
        if (i < n4_0) out0[i] = make_uint2(lo, hi);
        else out1[i - n4_0] = make_uint2(lo, hi);
    }
}
// K31_PEXD_BUCKETS: the row counts that get a graph (default
// 1,2,3,6,8,12,16; 16 = K31_PEX_MROWS is always one); a decode request of M rows runs on the graph of the next bucket up, every
// bucket captured before serving: 7 graphs a layer (644 on 92 layers) instead of up to 16 a layer captured on first use (1,472,
// about 2 MB each [計算]: a Pendant's free memory 5.1-5.6 -> 2.4-3.4 GB with 2-4 requests at once, 12-04 lab 20261204-json).
// "0": every M its own graph, M = 1 and 8 ahead, the others on first use (before). bk_of[M] = its bucket (all 0: no buckets).
// The default keeps the bits: the EXL3 decode plan (kernels/exl3/moe.cu, nct = 32 M on 48 SMs) has the classes {1}, {2}, {3, 7..16},
// {4, 5, 6}; padded within a class the M rows come out bit for bit as on their own graph
static void pexd_buckets(int* bk_of) {
    for (int M = 0; M <= K31_PEX_MROWS; M++) bk_of[M] = 0;
    const char* bs = getenv("K31_PEXD_BUCKETS");
    const std::string b = bs ? bs : "1,2,3,6,8,12,16";
    if (b == "0" || b == "off") return;
    std::vector<int> v;
    for (const char* q = b.c_str(); *q;) {
        char* e; const long x = strtol(q, &e, 10);
        if (e == q) { q++; continue; }
        if (x >= 1 && x <= K31_PEX_MROWS) v.push_back((int)x);
        q = e;
    }
    v.push_back(K31_PEX_MROWS); std::sort(v.begin(), v.end());
    for (int M = 1; M <= K31_PEX_MROWS; M++) for (int x : v) if (x >= M) { bk_of[M] = x; break; }
}
// the request copied into the layout of the bucket Mb (latent | ridx | rw of Mb rows, as pex_k_pack lays them
// out), rows M..Mb-1 empty (latent 0, no slot: ridx -1, rw 0: the masks drop them, no expert reads a weight for them). M is
// read from the request's header when the graph runs (the pinned area, as the kernels read the rows), so one graph serves
// every M of its bucket
__global__ void pexd_k_stage(const uint4* __restrict__ req, uint4* __restrict__ stg, int Mb) {
    // M read once a block
    __shared__ int sM;
    if (threadIdx.x == 0) { const unsigned m0 = ((const volatile unsigned*)req)[2]; sM = (int)(m0 < (unsigned)Mb ? m0 : (unsigned)Mb); }
    __syncthreads();
    const int M = sM;
    const int LW = K31_D * 2 / 16, IW = K31_TOPK * 4 / 16;          // 16-byte words a row: latent 448, ridx 4, rw 4
    const uint4* src = req + K31_PEX_HDR / 16;
    const size_t nl = (size_t)Mb * LW, ni = (size_t)Mb * IW, n = nl + 2 * ni;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v;
        if (i < nl) {
            v = (int)(i / LW) < M ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        } else if (i < nl + ni) {
            const size_t k = i - nl;
            v = (int)(k / IW) < M ? src[(size_t)M * LW + k] : make_uint4(~0u, ~0u, ~0u, ~0u);
        } else {
            const size_t k = i - nl - ni;
            v = (int)(k / IW) < M ? src[(size_t)M * (LW + IW) + k] : make_uint4(0u, 0u, 0u, 0u);
        }
        stg[i] = v;
    }
}
static int pexd_stage(const void* req, void* stg, int Mb, cudaStream_t s) {
    const int n = Mb * (K31_D * 2 / 16 + 2 * (K31_TOPK * 4 / 16));
    pexd_k_stage<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, s>>>((const uint4*)req, (uint4*)stg, Mb);
    return cudaGetLastError() != cudaSuccess;
}
// one request's work captured as a graph: M rows straight from the request area rq (Mb 0), or the bucket Mb
// through the staging area stg (pexd_k_stage, then the layer's experts on Mb rows); evG: an external event first (timing)
static int pexd_capture(cudaGraphExec_t* gx, const k31_pex_tables* T, const int8_t* owner_d, int pex, int L, const uint8_t* rq, int M,
                        int Mb, uint8_t* stg, float* y, float* ytmp, int32_t* ridx_p, void* ws, size_t ws_bytes, cudaStream_t s, cudaEvent_t evG) {
    *gx = 0;
    cudaGraph_t g = 0;
    int rc = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess;
    if (!rc && evG) rc = cudaEventRecordWithFlags(evG, s, cudaEventRecordExternal) != cudaSuccess;
    const uint8_t* b = rq + K31_PEX_HDR; int Mc = M;
    if (!rc && Mb > 0) { rc = pexd_stage(rq, stg, Mb, s); b = stg; Mc = Mb; }
    const __nv_bfloat16* lat = (const __nv_bfloat16*)b;
    const int32_t* ridx = (const int32_t*)(b + (size_t)Mc * K31_D * 2);
    const float* rw = (const float*)(b + (size_t)Mc * K31_D * 2 + (size_t)Mc * K31_TOPK * 4);
    if (!rc) rc = pex_compute(T, L, owner_d + (size_t)L * K31_E, pex, lat, ridx, rw, Mc, y, ytmp, ridx_p, ws, ws_bytes, s);
    if (cudaStreamEndCapture(s, &g) != cudaSuccess || !g) rc = 1;
    if (!rc && cudaGraphInstantiate(gx, g, 0) != cudaSuccess) rc = 1;
    if (g) cudaGraphDestroy(g);
    if (rc) { cudaGetLastError(); *gx = 0; }
    return rc;
}
static void* serve(void* arg) {
    link_job* J = (link_job*)arg;
    J->rc = 1;
    cudaSetDevice(0);
    k31_pexlink* l = 0;
    // (stage 2) requests up to mmax rows (prefill waves); graphs and the parallel slices for decode sizes only
    const size_t req_max = K31_PEX_HDR + (size_t)J->mmax * K31_PEX_ROW, res_max = (size_t)J->mmax * K31_PEX_RES_ROW;
    if (k31_pexlink_init(&l, K31_PEX_SERVER, J->dev.c_str(), J->ip.c_str(), J->port, req_max, res_max)) {
        fprintf(stderr, "pexd %d link %d: init (%s %s:%d) failed\n", J->pex, J->id, J->dev.c_str(), J->ip.c_str(), J->port); return 0;
    }
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    size_t ws_bytes = pex_tables_ws_bytes(J->T, J->mmax);      // with the MXFP4 tables of K31_XMIX's mixed layers
    if (pex_mix_buffers(J->T, J->mmax)) { fprintf(stderr, "pexd: K31_XMIX scratch failed\n"); return 0; }      // before any capture
    if (J->T->n_mix1 && k31_moe_mix_prepare(s)) { fprintf(stderr, "pexd: K31_XMIX side stream failed\n"); return 0; }
    void* ws = 0; float *y = 0, *ytmp = 0; int32_t* ridx_p = 0;
    const size_t ytmp_bytes = (J->T->par && !J->T->whole) ? ((size_t)K31_PEX_MROWS * K31_PEX_RES_ROW) : res_max;
    if (cudaMalloc(&ws, ws_bytes + 256) || cudaMalloc((void**)&y, res_max) || cudaMalloc((void**)&ytmp, ytmp_bytes) ||
        cudaMalloc((void**)&ridx_p, (size_t)J->mmax * K31_TOPK * 4)) { fprintf(stderr, "pexd: buffers failed\n"); return 0; }
    float* zeros = 0;
    if (cudaMalloc((void**)&zeros, res_max) || cudaMemset(zeros, 0, res_max)) { fprintf(stderr, "pexd: zero buffer failed\n"); return 0; }
    // a request without a slot of this node's experts is answered with zeros at once (host check of the
    // routing in the pinned request); the others run as one CUDA graph a (layer, M) (captured on first use: mask + the
    // 8 slices + adds), env K31_PEXD_GRAPH=0: plain launches
    const int use_graph = !(getenv("K31_PEXD_GRAPH") && !strcmp(getenv("K31_PEXD_GRAPH"), "0"));
    std::vector<cudaGraphExec_t> gx((size_t)K31_LAYERS * (K31_PEX_MROWS + 1), (cudaGraphExec_t)0);
    // K31_PEXD_TIMING=1: 1-row graph requests timed in parts by the picks of each form
    // (EXL3 / MXFP4 from the K31_XMIX table): host (request seen -> launch call, the call, send enqueued, sync back) and GPU events
    // (before the launch A, the graph's first node G (an external event record captured into every graph), after the graph B,
    // after the send C). Off by default (the events cost a few us)
    const int tm_on = getenv("K31_PEXD_TIMING") && atoi(getenv("K31_PEXD_TIMING")) > 0;
    cudaEvent_t evA = 0, evG = 0, evB = 0, evC = 0;
    std::vector<uint8_t> mixh((size_t)K31_LAYERS * K31_E, 0);
    struct tm_acc { long n; double pre, call, tot, ag, gb, bc, post; };
    std::vector<tm_acc> tma(25, tm_acc{0, 0, 0, 0, 0, 0, 0, 0});
    if (tm_on) {
        cudaEventCreate(&evA); cudaEventCreate(&evG); cudaEventCreate(&evB); cudaEventCreate(&evC);
        const char* xm = getenv("K31_XMIX"); FILE* xf = xm ? fopen(xm, "rb") : 0;
        if (xf) { if (fread(mixh.data(), 1, mixh.size(), xf) != mixh.size()) memset(mixh.data(), 0, mixh.size()); fclose(xf); }
    }
    std::vector<const void*> greq((size_t)K31_LAYERS * (K31_PEX_MROWS + 1), (const void*)0);
    // the row buckets (pexd_buckets): a bucket above 1 runs through the staging area stg
    int bk_of[K31_PEX_MROWS + 1]; pexd_buckets(bk_of);
    const int bucketed = use_graph && bk_of[1] > 0;
    uint8_t* stg = 0;
    if (bucketed && cudaMalloc((void**)&stg, (size_t)K31_PEX_MROWS * K31_PEX_ROW)) { fprintf(stderr, "pexd: staging area failed\n"); return 0; }
    // the graphs of M = 1 and 8 (decode, DSpark verify) for every layer of this node right away, on the
    // request area's fixed addresses (K31_PEXD_PRECAP=0: on first use only); with buckets: every bucket
    if (use_graph && !(getenv("K31_PEXD_PRECAP") && !strcmp(getenv("K31_PEXD_PRECAP"), "0"))) {
        const uint8_t* rq = (const uint8_t*)k31_pexlink_recv_ptr(l);
        const double tc = now_s(); int nc = 0;
        size_t fr0 = 0, fr1 = 0, tot = 0; cudaMemGetInfo(&fr0, &tot);
        std::string bl;
        for (int M = 1; M <= K31_PEX_MROWS; M++) if (bucketed ? bk_of[M] == M : (M == 1 || M == 8)) bl += (bl.empty() ? "" : ",") + std::to_string(M);
        for (int L = 1; L < K31_LAYERS && rq; L++) {
            if (!J->T->have[L]) continue;
            for (int M = 1; M <= K31_PEX_MROWS; M++) {
                if (bucketed ? bk_of[M] != M : (M != 1 && M != 8)) continue;
                const size_t gi = (size_t)L * (K31_PEX_MROWS + 1) + M;
                if (pexd_capture(&gx[gi], J->T, J->owner_d, J->pex, L, rq, M, bucketed && M > 1 ? M : 0, stg, y, ytmp, ridx_p, ws, ws_bytes, s, tm_on ? evG : 0)) {
                    fprintf(stderr, "pexd: pre-capture L%d M%d failed\n", L, M); continue;
                }
                greq[gi] = rq; nc++;
            }
        }
        cudaMemGetInfo(&fr1, &tot);
        fprintf(stderr, "pexd %d link %d: %d graphs captured ahead in %.1f s (rows %s%s), device free %.2f -> %.2f GB\n", J->pex, J->id, nc, now_s() - tc,
                bl.c_str(), bucketed ? ": the row buckets, a request runs on the next one up" : "", fr0 / 1e9, fr1 / 1e9);
    }
    fprintf(stderr, "pexd %d link %d: serving on %s (%s:%d), workspace %.1f MB, graphs %d\n", J->pex, J->id, J->dev.c_str(), J->ip.c_str(), J->port, ws_bytes / 1e6, use_graph);
    long n = 0, nzero = 0, ncap = 0, nswap = 0; double tbusy = 0, tdec = 0, t0 = now_s(), tlog = t0, tswap = 0; long hist[17] = {0};
    // 1-row requests by the picks this node holds (1..8, 8 = 8 or more): count, time
    // from the request seen to the response posted, in 10 us bins up to 2 ms (the last bin: more)
    static const int PB = 200; long pk_n[9] = {0}; double pk_t[9] = {0}; std::vector<long> pk_h((size_t)9 * (PB + 1), 0);
    auto pk_print = [&](const char* tag) {
        char line[2048]; int o = snprintf(line, sizeof line, "%s pexd %d link %d: 1-row requests by picks held:", tag, J->pex, J->id);
        for (int c = 1; c <= 8; c++) {
            if (!pk_n[c]) continue;
            long acc = 0, p50 = -1, p90 = -1;
            for (int b = 0; b <= PB; b++) { acc += pk_h[(size_t)c * (PB + 1) + b]; if (p50 < 0 && 2 * acc >= pk_n[c]) p50 = b; if (p90 < 0 && 10 * acc >= 9 * pk_n[c]) p90 = b; }
            o += snprintf(line + o, sizeof line - o, " c%d n %ld mean %.1f p50 %ld p90 %ld us;", c, pk_n[c], 1e6 * pk_t[c] / pk_n[c], 10 * p50 + 5, 10 * p90 + 5);
            if (o >= (int)sizeof line - 80) break;
        }
        fprintf(stderr, "%s\n", line);
    };
    for (;;) {
        const void* req = 0; size_t bytes = 0;
        int w = k31_pexlink_wait_req(l, &req, &bytes, -1);
        if (w) { char msg[256] = ""; k31_pexlink_status(l, msg, sizeof msg); fprintf(stderr, "pexd %d link %d: wait_req %d (%s), %ld requests served\n", J->pex, J->id, w, msg, n); break; }
        const double ta = now_s();
        const uint32_t* h = (const uint32_t*)req;          // pinned (GB10 unified memory): the host reads the header
        const int L = (int)h[1], M = (int)h[2];
        const int bf = (h[3] & 1u) != 0;                   // the client wants a bf16 response (prefill, compact rows)
        if (h[0] == K31_PEX_MAGIC && (h[3] & K31_PEX_SWAP_FLAG)) {      // an exchange of experts with the TP ranks (host/pex.h)
            size_t ob = 0;
            int rc = J->nlinks != 1 ? -9 : pex_node_swap((k31_pex_tables*)J->T, (int8_t*)J->own_h, (int8_t*)J->owner_d, J->pex, req, bytes, y, res_max, &ob, s);
            if (!rc) rc = k31_pexlink_send_res(l, y, ob, s) ? 2 : 0;
            if (!rc && k31_sync(s) != cudaSuccess) rc = 2;
            if (rc) { fprintf(stderr, "pexd %d link %d: exchange failed (%d%s): stopping, the TP ranks stop with it\n", J->pex, J->id, rc, J->nlinks != 1 ? ", more than one link" : ""); break; }
            nswap += (long)M;
            if (now_s() - tswap > 5) { tswap = now_s(); fprintf(stderr, "pexd %d link %d: %ld experts exchanged with the TP ranks so far\n", J->pex, J->id, nswap); }
            continue;
        }
        if (h[0] == K31_PEX_MAGIC && (h[3] & K31_PEX_BITS_FLAG)) {      // the 3 / 4 bit exchange (host/pex.h)
            int32_t ans[4] = {K31_PEX_BITS_WORD, K31_BITS_E_LINK, 0, 0};
            int rc = 0;
            if (J->nlinks == 1) rc = pex_node_bits((k31_pex_tables*)J->T, J->own_h, J->pex, req, bytes, ans, s);      // it rewrites the shared tables: one link only
            int sent = cudaMemcpyAsync(y, ans, sizeof ans, cudaMemcpyHostToDevice, s) == cudaSuccess && !k31_pexlink_send_res(l, y, sizeof ans, s) &&
                       k31_sync(s) == cudaSuccess;
            if (rc || !sent) { fprintf(stderr, "pexd %d link %d: bit exchange failed (%d%s): stopping, the TP ranks stop with it\n", J->pex, J->id, rc, sent ? "" : ", no answer sent"); break; }
            continue;
        }
        if (h[0] != K31_PEX_MAGIC || L < 1 || L >= K31_LAYERS || (bf ? M < 0 : M < 1) || M > J->mmax || bytes != K31_PEX_HDR + (size_t)M * K31_PEX_ROW) {
            fprintf(stderr, "pexd %d link %d: bad request (magic %08x L %d M %d, %zu bytes)\n", J->pex, J->id, h[0], L, M, bytes); break;
        }
        const uint8_t* b = (const uint8_t*)req + K31_PEX_HDR;
        const __nv_bfloat16* lat = (const __nv_bfloat16*)b;
        const int32_t* ridx = (const int32_t*)(b + (size_t)M * K31_D * 2);
        const float* rw = (const float*)(b + (size_t)M * K31_D * 2 + (size_t)M * K31_TOPK * 4);
        int work = 0, picks = 0;
        if (M == 1) {
            for (int i = 0; i < K31_TOPK; i++) { const int e = ridx[i]; if (e >= 0 && e < K31_E && J->own_h[(size_t)L * K31_E + e] == J->pex) picks++; }
            work = picks > 0;
        } else if (M > 1 && J->T->have[L]) {
            for (int i = 0; i < M * K31_TOPK; i++) { const int e = ridx[i]; if (e >= 0 && e < K31_E && J->own_h[(size_t)L * K31_E + e] == J->pex) { work = 1; break; } }
        }
        int rc = 0;
        if (!work) { rc = k31_pexlink_send_res(l, M ? zeros : 0, (size_t)M * (bf ? K31_D * 2 : K31_PEX_RES_ROW), s); nzero++; }
        else if (bf) {
            uint2* out = (uint2*)k31_pexlink_send_ptr(l);
            int wrote_bf16 = 0;
            rc = pex_compute_bf16(J->T, L, J->owner_d + (size_t)L * K31_E, J->pex, 0, lat, ridx, rw, M,
                                  (__nv_bfloat16*)out, M, 0, y, ytmp, ridx_p, ws, ws_bytes, s, &wrote_bf16);
            if (!rc && !wrote_bf16) {
                const size_t n4 = (size_t)M * K31_D / 4; const int nb = (int)((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
                pexd_k_bf16<<<nb, 256, 0, s>>>((const float4*)y, out, n4); rc = cudaGetLastError() != cudaSuccess;
            }
            if (!rc) rc = k31_pexlink_send_res(l, out, (size_t)M * K31_D * 2, s);
        }
        else if (use_graph && M <= K31_PEX_MROWS) {
            const int Mb = bucketed ? bk_of[M] : M;          // the graph of the bucket (the M rows of the response are sent)
            const size_t gi = (size_t)L * (K31_PEX_MROWS + 1) + Mb;
            if (gx[gi] && greq[gi] != req) { cudaGraphExecDestroy(gx[gi]); gx[gi] = 0; }   // the request area moved
            if (!gx[gi]) {
                rc = pexd_capture(&gx[gi], J->T, J->owner_d, J->pex, L, (const uint8_t*)req, Mb, bucketed && Mb > 1 ? Mb : 0, stg, y, ytmp,
                                  ridx_p, ws, ws_bytes, s, tm_on ? evG : 0);
                greq[gi] = req; ncap++;
            }
            const int tmr = tm_on && M == 1 && !rc;
            double t1 = 0, t2 = 0, t3 = 0;
            if (tmr) { t1 = now_s(); cudaEventRecord(evA, s); }
            if (!rc) rc = cudaGraphLaunch(gx[gi], s) != cudaSuccess;
            if (tmr) { t2 = now_s(); cudaEventRecord(evB, s); }
            if (!rc) rc = k31_pexlink_send_res(l, y, (size_t)M * K31_PEX_RES_ROW, s);
            if (tmr && !rc) {
                cudaEventRecord(evC, s); t3 = now_s();
                if (k31_sync(s) == cudaSuccess) {
                    const double t4 = now_s();
                    int c3 = 0, c4 = 0;
                    for (int i = 0; i < K31_TOPK; i++) { const int e = ridx[i]; if (e >= 0 && e < K31_E && J->own_h[(size_t)L * K31_E + e] == J->pex) { if (mixh[(size_t)L * K31_E + e]) c4++; else c3++; } }
                    float ag = 0, gb = 0, bc = 0; cudaEventElapsedTime(&ag, evA, evG); cudaEventElapsedTime(&gb, evG, evB); cudaEventElapsedTime(&bc, evB, evC);
                    tm_acc& a = tma[(c3 < 4 ? c3 : 4) * 5 + (c4 < 4 ? c4 : 4)];
                    a.n++; a.pre += t1 - ta; a.call += t2 - t1; a.tot += t4 - ta; a.ag += ag * 1e-3; a.gb += gb * 1e-3; a.bc += bc * 1e-3; a.post += t4 - t3;
                }
            }
        } else {
            rc = pex_compute(J->T, L, J->owner_d + (size_t)L * K31_E, J->pex, lat, ridx, rw, M, y, ytmp, ridx_p, ws, ws_bytes, s) ||
                 k31_pexlink_send_res(l, y, (size_t)M * K31_PEX_RES_ROW, s);
        }
        if (rc) { fprintf(stderr, "pexd %d link %d: L%d M%d failed (%s)\n", J->pex, J->id, L, M, cudaGetErrorString(cudaGetLastError())); break; }
        if (k31_sync(s) != cudaSuccess) { fprintf(stderr, "pexd: stream failed: %s\n", cudaGetErrorString(cudaGetLastError())); break; }
        if (J->T->arq_cache) {
            if (pex_arq_on_req((k31_pex_tables*)J->T, L, ridx, M, s)) { fprintf(stderr, "pexd %d link %d: arq_on_req L%d failed\n", J->pex, J->id, L); break; }
        }
        if (J->T->livemix) {
            if (livemix_pex_on_req((k31_pex_tables*)J->T, L, ridx, M, s)) { fprintf(stderr, "pexd %d link %d: livemix_on_req L%d failed\n", J->pex, J->id, L); break; }
        }
        { const double dt = now_s() - ta; tbusy += dt; if (M <= K31_PEX_MROWS) tdec += dt;
          if (M == 1 && picks > 0) { const int c = picks < 8 ? picks : 8; int b = (int)(dt * 1e5); if (b > PB) b = PB; pk_n[c]++; pk_t[c] += dt; pk_h[(size_t)c * (PB + 1) + b]++; } }
        n++; hist[M <= K31_PEX_MROWS ? M : 0]++;
        if (now_s() - tlog > 30) {
            tlog = now_s();
            if (tm_on) pk_print("PEXD_PICKS");      // (the 30 s line: with K31_PEXD_TIMING only; the totals at the end always)
            fprintf(stderr, "pexd %d link %d: %ld requests (M=1 %ld, M=8 %ld, prefill %ld), %ld without work, %ld graphs, mean %.1f us from request to response posted\n",
                    J->pex, J->id, n, hist[1], hist[8], hist[0], nzero, ncap, 1e6 * tbusy / n);
        }
    }
    // final totals: the busy time is the node's real load (computing requests, zero replies included)
    pk_print("PEXD_PICKS_TOTAL");
    if (tm_on) for (int c3 = 0; c3 <= 4; c3++) for (int c4 = 0; c4 <= 4; c4++) {
        const tm_acc& a = tma[c3 * 5 + c4];
        if (a.n < 20) continue;
        const double k = 1e6 / a.n;
        fprintf(stderr, "PEXD_TIMING pexd %d link %d: EXL3 %d%s MXFP4 %d%s n %ld: total %.1f us = before the call %.1f + the call %.1f ...; GPU: launch -> first node %.1f, graph %.1f, send %.1f; send enqueued -> sync back %.1f\n",
                J->pex, J->id, c3, c3 == 4 ? "+" : "", c4, c4 == 4 ? "+" : "", a.n, a.tot * k, a.pre * k, a.call * k, a.ag * k, a.gb * k, a.bc * k, a.post * k);
    }
    { std::string hs; for (int m = 1; m <= K31_PEX_MROWS; m++) hs += " " + std::to_string(m) + ":" + std::to_string(hist[m]);      // every M
      fprintf(stderr, "PEXD_ROWS pexd %d link %d: requests by rows%s, prefill %ld; graphs made after the start %ld\n", J->pex, J->id, hs.c_str(), hist[0], ncap); }
    fprintf(stderr, "PEXD_TOTAL pexd %d link %d: %ld requests (M=1 %ld, prefill %ld), %ld without work, busy %.3f s (decode %.3f s, mean %.1f us; prefill %.3f s)\n",
            J->pex, J->id, n, hist[1], hist[0], nzero, tbusy, tdec, n - hist[0] ? 1e6 * tdec / (n - hist[0]) : 0.0, tbusy - tdec);
    pex_arq_print_stats(J->T);
    livemix_pex_print_stats(J->T);
    k31_pexlink_destroy(l);
    J->rc = 0;
    return 0;
}

struct link_boot_arg {
    k31_pexlink* l;
    const link_job* J;
    size_t req_max, res_max;
    int rc;
};
static void* pexd_boot_link(void* arg) {
    link_boot_arg* B = (link_boot_arg*)arg;
    cudaSetDevice(0);
    B->l = 0;
    B->rc = k31_pexlink_init(&B->l, K31_PEX_SERVER, B->J->dev.c_str(), B->J->ip.c_str(), B->J->port, B->req_max, B->res_max);
    if (B->rc) {
        fprintf(stderr, "pexd %d link %d: init (%s %s:%d) failed\n", B->J->pex, B->J->id, B->J->dev.c_str(), B->J->ip.c_str(), B->J->port);
    }
    return 0;
}

// Coordinated 2-parent server (TP8 + Pen4 2:1 8-link DAC):
// - Link 0 (Parent A = home[p], CX7 f0) serves Decode CUDA Graphs (M <= 16), SWAP/BITS, and Prefill Half-0 [0, M/2).
// - Link 1 (Parent B = home2[p], CX7 f1) serves Prefill Half-1 [M/2, M) with zero duplicate graphs or GPU workspaces (~58 MB total extra RAM).
// - Dual Prefill requests arrive over f0 + f1 in parallel (400GbE RX), merge into one pex_compute pass (single weight read), and stream back over f0 + f1 in parallel (400GbE TX).
static int serve_dual(link_job* J0, link_job* J1) {
    J0->rc = J1->rc = 1;
    cudaSetDevice(0);
    const size_t req_max0 = K31_PEX_HDR + (size_t)J0->mmax * K31_PEX_ROW, res_max0 = (size_t)J0->mmax * K31_PEX_RES_ROW;
    const size_t req_max1 = req_max0, res_max1 = res_max0;
    link_boot_arg B0 = {0, J0, req_max0, res_max0, 1}, B1 = {0, J1, req_max1, res_max1, 1};
    pthread_t bt0, bt1;
    pthread_create(&bt0, 0, pexd_boot_link, &B0);
    pthread_create(&bt1, 0, pexd_boot_link, &B1);
    pthread_join(bt0, 0);
    pthread_join(bt1, 0);
    if (B0.rc || B1.rc) {
        if (B0.l) k31_pexlink_destroy(B0.l);
        if (B1.l) k31_pexlink_destroy(B1.l);
        return 1;
    }
    k31_pexlink *l0 = B0.l, *l1 = B1.l;
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    size_t ws_bytes = pex_tables_ws_bytes(J0->T, J0->mmax);
    if (pex_mix_buffers(J0->T, J0->mmax)) { fprintf(stderr, "pexd: K31_XMIX scratch failed\n"); return 1; }
    if (J0->T->n_mix1 && k31_moe_mix_prepare(s)) { fprintf(stderr, "pexd: K31_XMIX side stream failed\n"); return 1; }
    void* ws = 0; float *y = 0, *ytmp = 0; int32_t* ridx_p = 0; float* zeros = 0;
    uint8_t* req_merge_d = 0;
    const size_t merge_bytes = (size_t)J0->mmax * K31_PEX_ROW;
    const size_t ytmp_bytes = (J0->T->par && !J0->T->whole) ? ((size_t)K31_PEX_MROWS * K31_PEX_RES_ROW) : res_max0;
    std::vector<int32_t> ridx_merge_h((size_t)J0->mmax * K31_TOPK);
    if (cudaMalloc(&ws, ws_bytes + 256) || cudaMalloc((void**)&y, res_max0) || cudaMalloc((void**)&ytmp, ytmp_bytes) ||
        cudaMalloc((void**)&ridx_p, (size_t)J0->mmax * K31_TOPK * 4) ||
        cudaMalloc((void**)&zeros, res_max0) || cudaMemset(zeros, 0, res_max0) ||
        cudaMalloc((void**)&req_merge_d, merge_bytes)) {
        fprintf(stderr, "pexd dual: buffers failed\n"); return 1;
    }
    pexd_cc_state CC;
    memset(&CC, 0, sizeof CC);
    CC.folded_L = -1;
    const int use_graph = !(getenv("K31_PEXD_GRAPH") && !strcmp(getenv("K31_PEXD_GRAPH"), "0"));
    std::vector<cudaGraphExec_t> gx((size_t)K31_LAYERS * (K31_PEX_MROWS + 1), (cudaGraphExec_t)0);
    std::vector<const void*> greq((size_t)K31_LAYERS * (K31_PEX_MROWS + 1), (const void*)0);
    int bk_of[K31_PEX_MROWS + 1]; pexd_buckets(bk_of);
    const int bucketed = use_graph && bk_of[1] > 0;
    uint8_t* stg = 0;
    if (bucketed && cudaMalloc((void**)&stg, (size_t)K31_PEX_MROWS * K31_PEX_ROW)) { fprintf(stderr, "pexd: staging area failed\n"); return 1; }
    if (use_graph && !(getenv("K31_PEXD_PRECAP") && !strcmp(getenv("K31_PEXD_PRECAP"), "0"))) {
        const uint8_t* rq = (const uint8_t*)k31_pexlink_recv_ptr(l0);
        const double tc = now_s(); int nc = 0;
        size_t fr0 = 0, fr1 = 0, tot = 0; cudaMemGetInfo(&fr0, &tot);
        std::string bl;
        for (int M = 1; M <= K31_PEX_MROWS; M++) if (bucketed ? bk_of[M] == M : (M == 1 || M == 8)) bl += (bl.empty() ? "" : ",") + std::to_string(M);
        for (int L = 1; L < K31_LAYERS && rq; L++) {
            if (!J0->T->have[L]) continue;
            for (int M = 1; M <= K31_PEX_MROWS; M++) {
                if (bucketed ? bk_of[M] != M : (M != 1 && M != 8)) continue;
                const size_t gi = (size_t)L * (K31_PEX_MROWS + 1) + M;
                if (pexd_capture(&gx[gi], J0->T, J0->owner_d, J0->pex, L, rq, M, bucketed && M > 1 ? M : 0, stg, y, ytmp, ridx_p, ws, ws_bytes, s, 0)) {
                    fprintf(stderr, "pexd: pre-capture L%d M%d failed\n", L, M); continue;
                }
                greq[gi] = rq; nc++;
            }
        }
        cudaMemGetInfo(&fr1, &tot);
        fprintf(stderr, "pexd %d link 0: %d graphs captured ahead in %.1f s (rows %s%s), device free %.2f -> %.2f GB\n", J0->pex, nc, now_s() - tc,
                bl.c_str(), bucketed ? ": the row buckets, a request runs on the next one up" : "", fr0 / 1e9, fr1 / 1e9);
    }
    fprintf(stderr, "pexd %d dual-link: serving link0=%s (%s:%d) + link1=%s (%s:%d), workspace %.1f MB, merge %.1f MB, graphs %d\n",
            J0->pex, J0->dev.c_str(), J0->ip.c_str(), J0->port, J1->dev.c_str(), J1->ip.c_str(), J1->port, ws_bytes / 1e6, merge_bytes / 1e6, use_graph);
    long n = 0, ndual = 0, nzero = 0, ncap = 0, nswap = 0;
    double tbusy = 0, tdec = 0, t0 = now_s(), tlog = t0, tswap = 0;
    long hist[17] = {0};
    static const int PB = 200; long pk_n[9] = {0}; double pk_t[9] = {0}; std::vector<long> pk_h((size_t)9 * (PB + 1), 0);
    auto pk_print = [&](const char* tag) {
        char line[2048]; int o = snprintf(line, sizeof line, "%s pexd %d dual-link: 1-row requests by picks held:", tag, J0->pex);
        for (int c = 1; c <= 8; c++) {
            if (!pk_n[c]) continue;
            long acc = 0, p50 = -1, p90 = -1;
            for (int b = 0; b <= PB; b++) { acc += pk_h[(size_t)c * (PB + 1) + b]; if (p50 < 0 && 2 * acc >= pk_n[c]) p50 = b; if (p90 < 0 && 10 * acc >= 9 * pk_n[c]) p90 = b; }
            o += snprintf(line + o, sizeof line - o, " c%d n %ld mean %.1f p50 %ld p90 %ld us;", c, pk_n[c], 1e6 * pk_t[c] / pk_n[c], 10 * p50 + 5, 10 * p90 + 5);
            if (o >= (int)sizeof line - 80) break;
        }
        fprintf(stderr, "%s\n", line);
    };
    for (;;) {
        const void* req0 = 0; size_t bytes0 = 0;
        int w0 = k31_pexlink_wait_req(l0, &req0, &bytes0, -1);
        if (w0) {
            char msg[256] = ""; k31_pexlink_status(l0, msg, sizeof msg);
            fprintf(stderr, "pexd %d link 0: wait_req %d (%s), %ld requests served (%ld dual prefill)\n", J0->pex, w0, msg, n, ndual);
            break;
        }
        const double ta = now_s();
        const uint32_t* h0 = (const uint32_t*)req0;
        if (h0[0] == K31_PEX_MAGIC && (h0[3] & K31_PEX_CC_INIT_FLAG)) {
            const void* req1 = 0; size_t bytes1 = 0;
            if (k31_pexlink_wait_req(l1, &req1, &bytes1, -1)) { fprintf(stderr, "pexd %d cc_init: link 1 wait failed\n", J0->pex); break; }
            const uint32_t* h1 = (const uint32_t*)req1;
            const int L = (int)h0[1];
            if (h1[0] != K31_PEX_MAGIC || !(h1[3] & K31_PEX_CC_INIT_FLAG) || (int)h1[1] != L) {
                fprintf(stderr, "pexd %d cc_init: header mismatch L %d/%d\n", J0->pex, L, (int)h1[1]); break;
            }
            if (!CC.fold_buf) {
                CC.fold_cap = (size_t)68 << 20;
                CC.sa_rows = (size_t)pex_dual_mmax1(J0->mmax);
                if (cudaMalloc((void**)&CC.fold_buf, CC.fold_cap) != cudaSuccess ||
                    cudaMalloc((void**)&CC.xn_buf, CC.sa_rows * K31_H * 2) != cudaSuccess ||
                    cudaMalloc((void**)&CC.sa_buf, CC.sa_rows * 1536 * 2) != cudaSuccess ||
                    cublasCreate(&CC.cb) != CUBLAS_STATUS_SUCCESS ||
                    cublasSetStream(CC.cb, s) != CUBLAS_STATUS_SUCCESS ||
                    cublasSetWorkspace(CC.cb, ws, ws_bytes >= (8u << 20) ? (8u << 20) : ws_bytes) != CUBLAS_STATUS_SUCCESS ||
                    cublasSetMathMode(CC.cb, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
                    fprintf(stderr, "pexd %d cc_init: workspace/cuBLAS alloc failed\n", J0->pex); break;
                }
            }
            int rc = pexd_cc_unpack_one(&CC, 0, req0, bytes0, s) || pexd_cc_unpack_one(&CC, 1, req1, bytes1, s);
            if (!rc) {
                if (!CC.layer_ok[L]) { CC.layer_ok[L] = 1; CC.n_loaded++; }
                if ((h0[3] & 0x2000u) && CC.layer_ok[1]) rc = pexd_cc_prefold(&CC, 1, s);
            }
            if (!rc) rc = k31_pexlink_send_res(l0, zeros, 16, s) || k31_pexlink_send_res(l1, zeros, 16, s);
            if (rc || k31_sync(s) != cudaSuccess) { fprintf(stderr, "pexd %d cc_init: L%d failed\n", J0->pex, L); break; }
            if (h0[3] & 0x2000u) {
                size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
                fprintf(stderr, "pexd %d dual-link: Stateless Co-Compute loaded %d layers (%.1f + %.1f MB), device free %.2f GB\n",
                        J0->pex, CC.n_loaded, CC.blob_bytes[0] / 1e6, CC.blob_bytes[1] / 1e6, fr / 1e9);
            }
            continue;
        }
        if (h0[0] == K31_PEX_MAGIC && (h0[3] & K31_PEX_DUAL_FLAG)) {
            const int L = (int)h0[1], M0 = (int)h0[2];
            const int has_cc = (h0[3] & K31_PEX_CC_RUN_FLAG) != 0;
            const int cc_m0 = has_cc ? (int)(h0[3] >> 16) : 0;
            if (L < 1 || L >= K31_LAYERS || !(h0[3] & 1u) || M0 < 0 || M0 > J0->mmax ||
                (has_cc && (!CC.layer_ok[L] || cc_m0 < 0 || cc_m0 > (int)CC.sa_rows)) ||
                bytes0 != K31_PEX_HDR + (size_t)M0 * K31_PEX_ROW + (size_t)cc_m0 * K31_H * 2) {
                fprintf(stderr, "pexd %d dual: bad half0 request (L %d M0 %d cc %d flags %x bytes %zu)\n",
                        J0->pex, L, M0, cc_m0, h0[3], bytes0);
                break;
            }
            const uint8_t* b0 = (const uint8_t*)req0 + K31_PEX_HDR;
            const int32_t* ridx0 = (const int32_t*)(b0 + (size_t)M0 * K31_D * 2);
            int work = 0, lat0_staged = 0;
            if (M0 > 0 && J0->T->have[L]) {
                for (int i = 0; i < M0 * K31_TOPK; i++) { const int e = ridx0[i]; if (e >= 0 && e < K31_E && J0->own_h[(size_t)L * K31_E + e] == J0->pex) { work = 1; break; } }
                if (work) {
                    // Stage Half-0 latents into req_merge_d while Link 1 (Half-1) is still in flight (~3 ms early)
                    if (cudaMemcpyAsync(req_merge_d, b0, (size_t)M0 * K31_D * 2, cudaMemcpyHostToDevice, s) == cudaSuccess) lat0_staged = 1;
                }
                if (J0->T->arq_cache || J0->T->livemix) memcpy(ridx_merge_h.data(), ridx0, (size_t)M0 * K31_TOPK * 4);
            }
            if (has_cc) {
                // Stage Half-0 xn AND pre-fold Layer L's Stateless Shared Expert matrices for FREE while waiting ~3.5 ms for Link 1!
                if (cc_m0 > 0) {
                    cudaMemcpyAsync(CC.xn_buf, b0 + (size_t)M0 * K31_PEX_ROW, (size_t)cc_m0 * K31_H * 2, cudaMemcpyHostToDevice, s);
                }
                if (CC.folded_L != L && pexd_cc_prefold(&CC, L, s)) {
                    fprintf(stderr, "pexd %d dual: early cc_prefold L%d failed\n", J0->pex, L); break;
                }
            }
            const void* req1 = 0; size_t bytes1 = 0;
            int w1 = k31_pexlink_wait_req(l1, &req1, &bytes1, -1);
            if (w1) {
                char msg[256] = ""; k31_pexlink_status(l1, msg, sizeof msg);
                fprintf(stderr, "pexd %d link 1: wait_req %d (%s), %ld requests served (%ld dual prefill)\n", J0->pex, w1, msg, n, ndual);
                break;
            }
            const uint32_t* h1 = (const uint32_t*)req1;
            const int M1 = (int)h1[2], M = M0 + M1;
            const int has_cc1 = (h1[3] & K31_PEX_CC_RUN_FLAG) != 0;
            const int cc_m1 = has_cc1 ? (int)(h1[3] >> 16) : 0;
            const int cc_M = cc_m0 + cc_m1;
            if (h1[0] != K31_PEX_MAGIC || (int)h1[1] != L ||
                !(h1[3] & 1u) || !(h1[3] & K31_PEX_DUAL_FLAG) || (has_cc1 != has_cc) ||
                M1 < 0 || M > J0->mmax ||
                (has_cc && (cc_m1 < 0 || cc_M <= 0 || cc_M > (int)CC.sa_rows ||
                            (size_t)M0 * K31_D * 2 + (size_t)cc_M * K31_H * 2 > res_max0 ||
                            (size_t)M1 * K31_D * 2 + (size_t)cc_M * K31_H * 2 > res_max1 ||
                            (size_t)cc_M * K31_H * 4 > res_max0)) ||
                bytes1 != K31_PEX_HDR + (size_t)M1 * K31_PEX_ROW + (size_t)cc_m1 * K31_H * 2) {
                fprintf(stderr, "pexd %d dual: bad request (L %d/%d M %d+%d cc %d+%d flags %x/%x bytes %zu/%zu)\n",
                        J0->pex, L, (int)h1[1], M0, M1, cc_m0, cc_m1, h0[3], h1[3], bytes0, bytes1);
                break;
            }
            const uint8_t* b1 = (const uint8_t*)req1 + K31_PEX_HDR;
            const int32_t* ridx1 = (const int32_t*)(b1 + (size_t)M1 * K31_D * 2);
            if (!work && M1 > 0 && J0->T->have[L]) {
                for (int i = 0; i < M1 * K31_TOPK; i++) { const int e = ridx1[i]; if (e >= 0 && e < K31_E && J0->own_h[(size_t)L * K31_E + e] == J0->pex) { work = 1; break; } }
            }
            int rc = 0;
            const int32_t* ridx_used = 0;
            uint2* out0 = (uint2*)k31_pexlink_send_ptr(l0);
            uint2* out1 = (uint2*)k31_pexlink_send_ptr(l1);
            if (!work) {
                if (M0 > 0 && cudaMemsetAsync(out0, 0, (size_t)M0 * K31_D * 2, s) != cudaSuccess) rc = 1;
                if (!rc && M1 > 0 && cudaMemsetAsync(out1, 0, (size_t)M1 * K31_D * 2, s) != cudaSuccess) rc = 1;
                nzero++;
            } else if (M1 == 0) {
                const __nv_bfloat16* lat0 = lat0_staged ? (const __nv_bfloat16*)req_merge_d : (const __nv_bfloat16*)b0;
                const float* rw0 = (const float*)(b0 + (size_t)M0 * K31_D * 2 + (size_t)M0 * K31_TOPK * 4);
                int wrote_bf16 = 0;
                rc = pex_compute_bf16(J0->T, L, J0->owner_d + (size_t)L * K31_E, J0->pex, 0, lat0, ridx0, rw0, M0,
                                      (__nv_bfloat16*)out0, M0, 0, y, ytmp, ridx_p, ws, ws_bytes, s, &wrote_bf16);
                if (!rc && !wrote_bf16) {
                    const size_t n4 = (size_t)M0 * K31_D / 4; const int nb = (int)((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
                    pexd_k_bf16<<<nb, 256, 0, s>>>((const float4*)y, out0, n4); rc = cudaGetLastError() != cudaSuccess;
                }
                ridx_used = ridx0;
            } else if (M0 == 0) {
                const __nv_bfloat16* lat1 = (const __nv_bfloat16*)b1;
                const float* rw1 = (const float*)(b1 + (size_t)M1 * K31_D * 2 + (size_t)M1 * K31_TOPK * 4);
                int wrote_bf16 = 0;
                rc = pex_compute_bf16(J0->T, L, J0->owner_d + (size_t)L * K31_E, J0->pex, 0, lat1, ridx1, rw1, M1,
                                      (__nv_bfloat16*)out1, M1, 0, y, ytmp, ridx_p, ws, ws_bytes, s, &wrote_bf16);
                if (!rc && !wrote_bf16) {
                    const size_t n4 = (size_t)M1 * K31_D / 4; const int nb = (int)((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
                    pexd_k_bf16<<<nb, 256, 0, s>>>((const float4*)y, out1, n4); rc = cudaGetLastError() != cudaSuccess;
                }
                ridx_used = ridx1;
            } else {
                const int8_t* own_L = J0->owner_d + (size_t)L * K31_E;
                const size_t m_words = (size_t)M * (K31_PEX_ROW / 16) - (lat0_staged ? (size_t)M0 * (K31_D * 2 / 16) : 0);
                int nb_m = (int)((m_words + 255) / 256);
                if (nb_m < 1) nb_m = 1;
                if (nb_m > 512) nb_m = 512;
                pexd_k_merge2<<<nb_m, 256, 0, s>>>((const uint4*)b0, M0, (const uint4*)b1, M1, (uint4*)req_merge_d,
                                                   lat0_staged, own_L, J0->pex);
                rc = cudaGetLastError() != cudaSuccess;
                const __nv_bfloat16* lat_m = (const __nv_bfloat16*)req_merge_d;
                const int32_t* ridx_m = (const int32_t*)(req_merge_d + (size_t)M * K31_D * 2);
                const float* rw_m = (const float*)(req_merge_d + (size_t)M * K31_D * 2 + (size_t)M * K31_TOPK * 4);
                int wrote_bf16 = 0;
                if (!rc) {
                    rc = pex_compute_bf16(J0->T, L, own_L, J0->pex, 1, lat_m, ridx_m, rw_m, M,
                                          (__nv_bfloat16*)out0, M0, (__nv_bfloat16*)out1,
                                          y, ytmp, ridx_p, ws, ws_bytes, s, &wrote_bf16);
                }
                if (!rc && !wrote_bf16) {
                    const size_t n4_0 = (size_t)M0 * K31_D / 4, n4_1 = (size_t)M1 * K31_D / 4, n4_t = n4_0 + n4_1;
                    const int nb_o = (int)((n4_t + 255) / 256 < 512 ? (n4_t + 255) / 256 : 512);
                    pexd_k_bf16_split2<<<nb_o, 256, 0, s>>>((const float4*)y, out0, n4_0, out1, n4_1);
                    rc = cudaGetLastError() != cudaSuccess;
                }
                if (!rc && (J0->T->arq_cache || J0->T->livemix)) {
                    if (!lat0_staged) memcpy(ridx_merge_h.data(), ridx0, (size_t)M0 * K31_TOPK * 4);
                    memcpy(ridx_merge_h.data() + (size_t)M0 * K31_TOPK, ridx1, (size_t)M1 * K31_TOPK * 4);
                    ridx_used = ridx_merge_h.data();
                }
            }
            size_t extra_res = 0;
            if (!rc && has_cc && cc_M > 0) {
                if (cc_m1 > 0 &&
                    cudaMemcpyAsync(CC.xn_buf + (size_t)cc_m0 * K31_H * 2, b1 + (size_t)M1 * K31_PEX_ROW,
                                    (size_t)cc_m1 * K31_H * 2, cudaMemcpyHostToDevice, s) != cudaSuccess) rc = 1;
                if (!rc && CC.folded_L != L) rc = pexd_cc_prefold(&CC, L, s);
                __nv_bfloat16* sgu = (__nv_bfloat16*)(J0->T->pws[0] ? J0->T->pws[0] : ws);
                __nv_bfloat16* sa0 = CC.sa_buf;
                __nv_bfloat16* sa1 = CC.sa_buf + (size_t)cc_M * 768;
                // Write cuBLAS GEMM outputs into fast cudaMalloc device buffer `y`, then DMA to pinned out0/out1!
                __nv_bfloat16* cc_y0 = (__nv_bfloat16*)y;
                __nv_bfloat16* cc_y1 = cc_y0 + (size_t)cc_M * K31_H;
                if (!rc) rc = k31_exl3_fold_apply(&CC.f_gu4, CC.wf_gu4, (const __nv_bfloat16*)CC.xn_buf, K31_H, cc_M, sgu, 3072, 1, 0, (void*)CC.cb, s);
                if (!rc) rc = k31_situ(sgu, sgu + 768, cc_M, 768, 3072, sa0, s);
                if (!rc) rc = k31_situ(sgu + 1536, sgu + 2304, cc_M, 768, 3072, sa1, s);
                if (!rc) rc = k31_exl3_fold_apply(&CC.f_sd0, CC.wf_sd0, sa0, 768, cc_M, cc_y0, K31_H, 1, 0, (void*)CC.cb, s);
                if (!rc) rc = k31_exl3_fold_apply(&CC.f_sd1, CC.wf_sd1, sa1, 768, cc_M, cc_y1, K31_H, 1, 0, (void*)CC.cb, s);
                extra_res = (size_t)cc_M * K31_H * 2;
                if (!rc && (cudaMemcpyAsync((uint8_t*)out0 + (size_t)M0 * K31_D * 2, cc_y0, extra_res, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                            cudaMemcpyAsync((uint8_t*)out1 + (size_t)M1 * K31_D * 2, cc_y1, extra_res, cudaMemcpyDeviceToHost, s) != cudaSuccess)) rc = 1;
            }
            const size_t res0_b = (size_t)M0 * K31_D * 2 + extra_res;
            const size_t res1_b = (size_t)M1 * K31_D * 2 + extra_res;
            if (!rc) rc = k31_pexlink_send_res(l0, res0_b ? (const void*)out0 : 0, res0_b, s);
            if (!rc) rc = k31_pexlink_send_res(l1, res1_b ? (const void*)out1 : 0, res1_b, s);
            if (rc) { fprintf(stderr, "pexd %d dual: L%d M%d+%d failed (%s)\n", J0->pex, L, M0, M1, cudaGetErrorString(cudaGetLastError())); break; }
            if (k31_sync(s) != cudaSuccess) { fprintf(stderr, "pexd dual: stream failed: %s\n", cudaGetErrorString(cudaGetLastError())); break; }
            if (work && ridx_used && M > 0) {
                if (J0->T->arq_cache && pex_arq_on_req((k31_pex_tables*)J0->T, L, ridx_used, M, s)) { fprintf(stderr, "pexd %d dual: arq_on_req L%d failed\n", J0->pex, L); break; }
                if (J0->T->livemix && livemix_pex_on_req((k31_pex_tables*)J0->T, L, ridx_used, M, s)) { fprintf(stderr, "pexd %d dual: livemix_on_req L%d failed\n", J0->pex, L); break; }
            }
            tbusy += now_s() - ta;
            n++; ndual++; hist[0]++;
        } else {
            const int L = (int)h0[1], M = (int)h0[2];
            const int bf = (h0[3] & 1u) != 0;
            if (h0[0] == K31_PEX_MAGIC && (h0[3] & K31_PEX_SWAP_FLAG)) {
                size_t ob = 0;
                int rc = pex_node_swap((k31_pex_tables*)J0->T, (int8_t*)J0->own_h, (int8_t*)J0->owner_d, J0->pex, req0, bytes0, y, res_max0, &ob, s);
                if (!rc) rc = k31_pexlink_send_res(l0, y, ob, s) ? 2 : 0;
                if (!rc && k31_sync(s) != cudaSuccess) rc = 2;
                if (rc) { fprintf(stderr, "pexd %d link 0: exchange failed (%d): stopping\n", J0->pex, rc); break; }
                nswap += (long)M;
                if (now_s() - tswap > 5) { tswap = now_s(); fprintf(stderr, "pexd %d link 0: %ld experts exchanged with the TP ranks so far\n", J0->pex, nswap); }
                continue;
            }
            if (h0[0] == K31_PEX_MAGIC && (h0[3] & K31_PEX_BITS_FLAG)) {
                int32_t ans[4] = {K31_PEX_BITS_WORD, K31_BITS_E_LINK, 0, 0};
                int rc = pex_node_bits((k31_pex_tables*)J0->T, J0->own_h, J0->pex, req0, bytes0, ans, s);
                int sent = cudaMemcpyAsync(y, ans, sizeof ans, cudaMemcpyHostToDevice, s) == cudaSuccess && !k31_pexlink_send_res(l0, y, sizeof ans, s) &&
                           k31_sync(s) == cudaSuccess;
                if (rc || !sent) { fprintf(stderr, "pexd %d link 0: bit exchange failed (%d%s): stopping\n", J0->pex, rc, sent ? "" : ", no answer sent"); break; }
                continue;
            }
            if (h0[0] != K31_PEX_MAGIC || L < 1 || L >= K31_LAYERS || (bf ? M < 0 : M < 1) || M > J0->mmax || bytes0 != K31_PEX_HDR + (size_t)M * K31_PEX_ROW) {
                fprintf(stderr, "pexd %d link 0: bad request (magic %08x L %d M %d, %zu bytes)\n", J0->pex, h0[0], L, M, bytes0); break;
            }
            const uint8_t* b = (const uint8_t*)req0 + K31_PEX_HDR;
            const __nv_bfloat16* lat = (const __nv_bfloat16*)b;
            const int32_t* ridx = (const int32_t*)(b + (size_t)M * K31_D * 2);
            const float* rw = (const float*)(b + (size_t)M * K31_D * 2 + (size_t)M * K31_TOPK * 4);
            int work = 0, picks = 0;
            if (M == 1) {
                for (int i = 0; i < K31_TOPK; i++) { const int e = ridx[i]; if (e >= 0 && e < K31_E && J0->own_h[(size_t)L * K31_E + e] == J0->pex) picks++; }
                work = picks > 0;
            } else if (M > 1 && J0->T->have[L]) {
                for (int i = 0; i < M * K31_TOPK; i++) { const int e = ridx[i]; if (e >= 0 && e < K31_E && J0->own_h[(size_t)L * K31_E + e] == J0->pex) { work = 1; break; } }
            }
            int rc = 0;
            if (!work) { rc = k31_pexlink_send_res(l0, M ? zeros : 0, (size_t)M * (bf ? K31_D * 2 : K31_PEX_RES_ROW), s); nzero++; }
            else if (bf) {
                uint2* out = (uint2*)k31_pexlink_send_ptr(l0);
                int wrote_bf16 = 0;
                rc = pex_compute_bf16(J0->T, L, J0->owner_d + (size_t)L * K31_E, J0->pex, 0, lat, ridx, rw, M,
                                      (__nv_bfloat16*)out, M, 0, y, ytmp, ridx_p, ws, ws_bytes, s, &wrote_bf16);
                if (!rc && !wrote_bf16) {
                    const size_t n4 = (size_t)M * K31_D / 4; const int nb = (int)((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
                    pexd_k_bf16<<<nb, 256, 0, s>>>((const float4*)y, out, n4); rc = cudaGetLastError() != cudaSuccess;
                }
                if (!rc) rc = k31_pexlink_send_res(l0, out, (size_t)M * K31_D * 2, s);
            } else if (use_graph && M <= K31_PEX_MROWS) {
                const int Mb = bucketed ? bk_of[M] : M;
                const size_t gi = (size_t)L * (K31_PEX_MROWS + 1) + Mb;
                if (gx[gi] && greq[gi] != req0) { cudaGraphExecDestroy(gx[gi]); gx[gi] = 0; }
                if (!gx[gi]) {
                    rc = pexd_capture(&gx[gi], J0->T, J0->owner_d, J0->pex, L, (const uint8_t*)req0, Mb, bucketed && Mb > 1 ? Mb : 0, stg, y, ytmp,
                                      ridx_p, ws, ws_bytes, s, 0);
                    greq[gi] = req0; ncap++;
                }
                if (!rc) rc = cudaGraphLaunch(gx[gi], s) != cudaSuccess;
                if (!rc) rc = k31_pexlink_send_res(l0, y, (size_t)M * K31_PEX_RES_ROW, s);
            } else {
                rc = pex_compute(J0->T, L, J0->owner_d + (size_t)L * K31_E, J0->pex, lat, ridx, rw, M, y, ytmp, ridx_p, ws, ws_bytes, s) ||
                     k31_pexlink_send_res(l0, y, (size_t)M * K31_PEX_RES_ROW, s);
            }
            if (rc) { fprintf(stderr, "pexd %d link 0: L%d M%d failed (%s)\n", J0->pex, L, M, cudaGetErrorString(cudaGetLastError())); break; }
            if (k31_sync(s) != cudaSuccess) { fprintf(stderr, "pexd: stream failed: %s\n", cudaGetErrorString(cudaGetLastError())); break; }
            if (J0->T->arq_cache && pex_arq_on_req((k31_pex_tables*)J0->T, L, ridx, M, s)) { fprintf(stderr, "pexd %d link 0: arq_on_req L%d failed\n", J0->pex, L); break; }
            if (J0->T->livemix && livemix_pex_on_req((k31_pex_tables*)J0->T, L, ridx, M, s)) { fprintf(stderr, "pexd %d link 0: livemix_on_req L%d failed\n", J0->pex, L); break; }
            const double dt = now_s() - ta; tbusy += dt; if (M <= K31_PEX_MROWS) tdec += dt;
            if (M == 1 && picks > 0) { const int c = picks < 8 ? picks : 8; int b_ = (int)(dt * 1e5); if (b_ > PB) b_ = PB; pk_n[c]++; pk_t[c] += dt; pk_h[(size_t)c * (PB + 1) + b_]++; }
            n++; hist[M <= K31_PEX_MROWS ? M : 0]++;
        }
        if (now_s() - tlog > 30) {
            tlog = now_s();
            fprintf(stderr, "pexd %d dual-link: %ld requests (M=1 %ld, M=8 %ld, prefill %ld [dual %ld]), %ld without work, %ld graphs, mean %.1f us\n",
                    J0->pex, n, hist[1], hist[8], hist[0], ndual, nzero, ncap, 1e6 * tbusy / n);
        }
    }
    pk_print("PEXD_PICKS_TOTAL");
    { std::string hs; for (int m = 1; m <= K31_PEX_MROWS; m++) hs += " " + std::to_string(m) + ":" + std::to_string(hist[m]);
      fprintf(stderr, "PEXD_ROWS pexd %d dual-link: requests by rows%s, prefill %ld (dual %ld); graphs made after the start %ld\n", J0->pex, hs.c_str(), hist[0], ndual, ncap); }
    fprintf(stderr, "PEXD_TOTAL pexd %d dual-link: %ld requests (M=1 %ld, prefill %ld [dual %ld]), %ld without work, busy %.3f s (decode %.3f s, mean %.1f us; prefill %.3f s)\n",
            J0->pex, n, hist[1], hist[0], ndual, nzero, tbusy, tdec, n - hist[0] ? 1e6 * tdec / (n - hist[0]) : 0.0, tbusy - tdec);
    pex_arq_print_stats(J0->T);
    livemix_pex_print_stats(J0->T);
    k31_pexlink_destroy(l0);
    k31_pexlink_destroy(l1);
    cudaFree(req_merge_d);
    J0->rc = J1->rc = 0;
    return 0;
}

int main(int argc, char** argv) {
    // With partitioned units and 2-CTA/SM zero-spill MXFP4 decode kernels, SG=2 and SD=4 (M<=2) / 3 (M>=3)
    // spread MXFP4 experts across 24..32 SMs instead of running 14 sequential passes on only 8 SMs (SG=1, SD=1).
    setenv("K31_MX_SG", "2", 0); setenv("K31_MX_SD1", "4", 0); setenv("K31_MX_SD", "3", 0);
    int p = -1, selftest = 0, mmax = K31_PEX_MMAX; const char *map = 0, *dir = 0, *bench = 0; std::vector<std::string> links;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--pex")) p = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--map")) map = argv[i + 1];
        else if (!strcmp(argv[i], "--dir")) dir = argv[i + 1];
        else if (!strcmp(argv[i], "--link")) links.push_back(argv[i + 1]);
        else if (!strcmp(argv[i], "--selftest")) selftest = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--mmax")) mmax = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--bench")) bench = argv[i + 1];
        else { fprintf(stderr, "pexd: unknown %s\n", argv[i]); return 2; }
    }
    if (p < 0 || !map || !dir || (links.empty() && !selftest && !bench)) { fprintf(stderr, "usage: pexd --pex P --map MAP --dir DIR --link DEV:SERVER_IP:PORT [...]\n"); return 2; }
    { char who[32]; snprintf(who, sizeof who, "pexd %d", p); if (k31_cores_init(who)) return 1; }   // before CUDA
    cudaSetDevice(0);
    static k31_pex_map M; static k31_pex_tables T;
    if (pex_map_load(map, &M) || p >= M.n_pex) return 1;
    const double t0 = now_s();
    if (pex_tables_load(&T, dir, p, &M)) return 1;
    int8_t* owner_d = 0;
    if (cudaMalloc((void**)&owner_d, sizeof M.owner) || cudaMemcpy(owner_d, M.owner, sizeof M.owner, cudaMemcpyHostToDevice)) return 1;
    // whole experts (one call a request); K31_PEX_WHOLE=0: the 8 slices
    // whole experts (K31_PEX_WHOLE=1; i = 3072 gives wrong sums with the current kernels) or the 8 slices
    // side by side (default, K31_PEX_PAR=0: one after another)
    if (getenv("K31_PEX_WHOLE") && !strcmp(getenv("K31_PEX_WHOLE"), "1")) {
        const double tw = now_s();
        if (pex_tables_whole(&T, &M, p)) return 1;
        fprintf(stderr, "pexd %d: whole experts built in %.1f s (%.2f GB with the slices)\n", p, now_s() - tw, T.bytes / 1e9);
    } else if (selftest > 0 || !(getenv("K31_PEX_PAR") && !strcmp(getenv("K31_PEX_PAR"), "0"))) {
        // prefill requests side by side too: K31_PEXD_PAR_ROWS rows (default --mmax; 16 = decode only)
        int pr = getenv("K31_PEXD_PAR_ROWS") ? atoi(getenv("K31_PEXD_PAR_ROWS")) : mmax;
        if (pr > mmax) pr = mmax;
        if (pex_tables_par_rows(&T, pr)) return 1;
        fprintf(stderr, "pexd %d: parallel slices up to %d rows (8 x %.2f GB workspace + 8 x %.2f GB outputs)\n", p, T.par_rows,
                T.pws_bytes / 1e9, (double)T.par_rows * K31_D * 4 / 1e9);
    }
    if (selftest < 0) {    // layout check: reconstruct the whole w1 / w2 of the first owned expert of a layer and its 8 slices
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!T.have[L]) continue;
            int e = 0; while (M.owner[L][e] != p) e++;
            k31_moe_expert we, se[8];
            cudaMemcpy(&we, T.w[L].experts + e, sizeof we, cudaMemcpyDeviceToHost);
            for (int r = 0; r < 8; r++) cudaMemcpy(&se[r], T.t[L][r].experts + e, sizeof se[r], cudaMemcpyDeviceToHost);
            const int K = T.w[L].K;
            for (int j = 0; j < 3; j++) {            // 0 w1, 1 w3, 2 w2
                const int kk = j < 2 ? K31_D : K31_I, nn = j < 2 ? K31_I : K31_D, ks = j < 2 ? K31_D : K31_I_R, ns = j < 2 ? K31_I_R : K31_D;
                k31_exl3_mat W = {we.tr[j], we.suh[j], we.svh[j], kk, nn, K, 1};
                __half* dw = 0; cudaMalloc((void**)&dw, (size_t)kk * nn * 2);
                if (k31_exl3_reconstruct(&W, dw, 0)) { fprintf(stderr, "reconstruct whole failed\n"); return 1; }
                std::vector<uint16_t> hw((size_t)kk * nn), hs((size_t)ks * ns);
                cudaMemcpy(hw.data(), dw, hw.size() * 2, cudaMemcpyDeviceToHost);
                long bad = 0, tot = 0;
                for (int r = 0; r < 8; r++) {
                    k31_exl3_mat Sm = {se[r].tr[j], se[r].suh[j], se[r].svh[j], ks, ns, K, 1};
                    __half* ds = 0; cudaMalloc((void**)&ds, (size_t)ks * ns * 2);
                    if (k31_exl3_reconstruct(&Sm, ds, 0)) { fprintf(stderr, "reconstruct slice failed\n"); return 1; }
                    cudaMemcpy(hs.data(), ds, hs.size() * 2, cudaMemcpyDeviceToHost); cudaFree(ds);
                    for (int a = 0; a < ks; a++) for (int c = 0; c < ns; c++) {
                        const int wa = j < 2 ? a : r * K31_I_R + a, wc = j < 2 ? r * K31_I_R + c : c;
                        bad += hs[(size_t)a * ns + c] != hw[(size_t)wa * nn + wc]; tot++;
                    }
                }
                cudaFree(dw);
                fprintf(stderr, "PEXD_LAYOUT L%d e%d %s: %ld of %ld weights differ between the whole matrix and its slices\n", L, e, j == 0 ? "w1" : j == 1 ? "w3" : "w2", bad, tot);
            }
            if (L > 3) break;
        }
        return 0;
    }
    if (bench) {           // where the time of a prefill request goes: real routing (K31_RIDX_DUMP files)
        // --bench DIR: DIR/ridx_L<LL>_w0_<rows>.bin (int32 [rows][16]); per layer: own pairs, rows with one, and best-of-3 times of
        // the 8 slices one after another / side by side, one slice call (full; K31_MOE_ONLY = 1 route + gate/up, 2 route + down
        // + combine, 3 route + combine) and one call with no own pair (the fixed cost of a call of that many rows)
        cudaStream_t s; cudaStreamCreate(&s); cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int MB = K31_PEX_MMAX;
        size_t wsb = 0; for (int L = 1; L < K31_LAYERS; L++) if (T.have[L]) { size_t w = k31_moe_workspace_bytes(&T.t[L][0], MB); if (w > wsb) wsb = w; }
        void* ws = 0; float *y = 0, *yt = 0, *rwd = 0; int32_t *rd = 0, *rp = 0, *rn = 0; __nv_bfloat16* lat = 0;
        if (cudaMalloc(&ws, wsb + 256) || cudaMalloc((void**)&y, (size_t)MB * K31_D * 4) || cudaMalloc((void**)&yt, (size_t)MB * K31_D * 4) ||
            cudaMalloc((void**)&rwd, (size_t)MB * K31_TOPK * 4) || cudaMalloc((void**)&rd, (size_t)MB * K31_TOPK * 4) ||
            cudaMalloc((void**)&rp, (size_t)MB * K31_TOPK * 4) || cudaMalloc((void**)&rn, (size_t)MB * K31_TOPK * 4) || cudaMalloc((void**)&lat, (size_t)MB * K31_D * 2)) {
            fprintf(stderr, "pexd bench: buffers failed\n"); return 1;
        }
        unsigned rng = 777u; auto nx = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        { std::vector<uint16_t> hl((size_t)MB * K31_D); for (auto& v : hl) { float f = ((int)(nx() % 2001) - 1000) / 400.0f; uint32_t u; memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
          cudaMemcpy(lat, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice);
          std::vector<float> hw((size_t)MB * K31_TOPK); for (auto& v : hw) v = (nx() % 1000) / 8000.0f; cudaMemcpy(rwd, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
          std::vector<int32_t> hn((size_t)MB * K31_TOPK, -1); cudaMemcpy(rn, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice); }
        auto best = [&](auto fn) { float bt = 1e30f; for (int r = 0; r < 4; r++) { cudaEventRecord(e0, s); if (fn()) return -1.0f; cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                                    float ms; cudaEventElapsedTime(&ms, e0, e1); if (r && ms < bt) bt = ms; } return bt; };
        double tot[8] = {0}; int nl = 0;
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!T.have[L]) continue;
            char path[512]; int rows = 0; FILE* f = 0;
            for (int cand : {7584, 7616, 7936, 2048}) { snprintf(path, sizeof path, "%s/ridx_L%02d_w0_%d.bin", bench, L, cand); if ((f = fopen(path, "rb"))) { rows = cand; break; } }
            if (!f) continue;
            std::vector<int32_t> hr((size_t)rows * K31_TOPK);
            if (fread(hr.data(), 4, hr.size(), f) != hr.size()) { fclose(f); continue; } fclose(f);
            long own = 0, orow = 0;
            for (int m = 0; m < rows; m++) { int any = 0; for (int k = 0; k < K31_TOPK; k++) { const int e = hr[(size_t)m * K31_TOPK + k]; if (e >= 0 && e < K31_E && M.owner[L][e] == p) { own++; any = 1; } } orow += any; }
            cudaMemcpy(rd, hr.data(), hr.size() * 4, cudaMemcpyHostToDevice);
            const int8_t* ow = owner_d + (size_t)L * K31_E;
            pex_mask_own(rd, ow, p, rows * K31_TOPK, rp, s);
            const int psave = T.par;
            T.par = 0; const float tseq = best([&]() { return pex_compute(&T, L, ow, p, lat, rd, rwd, rows, y, yt, rp + 0, ws, wsb, s); });
            T.par = psave; const float tpar = psave ? best([&]() { return pex_compute(&T, L, ow, p, lat, rd, rwd, rows, y, yt, rp + 0, ws, wsb, s); }) : 0.0f;
            pex_mask_own(rd, ow, p, rows * K31_TOPK, rp, s);
            const float t1 = best([&]() { return k31_moe_experts_dev(&T.t[L][0], lat, rp, rwd, rows, y, ws, wsb, s); });
            float tph[3];
            for (int ph = 0; ph < 3; ph++) { setenv("K31_MOE_ONLY", ph == 0 ? "1" : ph == 1 ? "2" : "3", 1);
                tph[ph] = best([&]() { return k31_moe_experts_dev(&T.t[L][0], lat, rp, rwd, rows, y, ws, wsb, s); }); }
            unsetenv("K31_MOE_ONLY");
            const float t0 = best([&]() { return k31_moe_experts_dev(&T.t[L][0], lat, rn, rwd, rows, y, ws, wsb, s); });
            fprintf(stderr, "PEXD_BENCH node %d L%02d rows %d: own pairs %ld (%.2f a row), rows with one %ld (%.0f %%) | 8 slices: one after another %.2f ms, side by side %.2f ms | one slice: %.2f ms (route+gate/up %.2f, route+down+combine %.2f, route+combine %.2f), no own pair %.2f ms\n",
                    p, L, rows, own, (double)own / rows, orow, 100.0 * orow / rows, tseq, tpar, t1, tph[0], tph[1], tph[2], t0);
            const float v[8] = {tseq, tpar, t1, tph[0], tph[1], tph[2], t0, (float)own / rows};
            for (int k = 0; k < 8; k++) tot[k] += v[k]; nl++;
        }
        if (nl) fprintf(stderr, "PEXD_BENCH_MEAN node %d (%d layers): 8 slices %.2f / %.2f ms (one after another / side by side); one slice %.2f ms = route+gate/up %.2f, route+down+combine %.2f, route+combine %.2f; no own pair %.2f ms; own pairs a row %.2f\n",
                         p, nl, tot[0] / nl, tot[1] / nl, tot[2] / nl, tot[3] / nl, tot[4] / nl, tot[5] / nl, tot[6] / nl, tot[7] / nl);
        return 0;
    }
    if (selftest > 0 && getenv("K31_PEXD_ST_BUCKET") && atoi(getenv("K31_PEXD_ST_BUCKET")) > 0) {
        // the row buckets checked as the serving loop runs them: for every layer and M = 1..16 a request in a pinned
        // area (the routing spread over all 896 experts as the router spreads it: about 1 slot of this node a row on 4 Pendants),
        // the graph of M straight from the area (before) and the graph of its bucket through pexd_k_stage (now); the M rows of the
        // two compared bit for bit, both graphs timed on the GPU (the best of `selftest` launches after one warm-up)
        int bk_of[K31_PEX_MROWS + 1]; pexd_buckets(bk_of);
        if (!bk_of[1]) { fprintf(stderr, "pexd: K31_PEXD_BUCKETS is off\n"); return 2; }
        const int MR = K31_PEX_MROWS; const k31_pex_map& MP = M;      // (M: the rows below)
        cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const size_t ws_bytes = pex_tables_ws_bytes(&T, MR);
        if (pex_mix_buffers(&T, MR) || (T.n_mix1 && k31_moe_mix_prepare(s))) { fprintf(stderr, "pexd: K31_XMIX scratch failed\n"); return 1; }
        void* ws = 0; float *y = 0, *yt = 0; int32_t* rp = 0; uint8_t *stg = 0, *rqh = 0, *rq = 0;
        if (cudaMalloc(&ws, ws_bytes + 256) || cudaMalloc((void**)&y, (size_t)MR * K31_PEX_RES_ROW) || cudaMalloc((void**)&yt, (size_t)MR * K31_PEX_RES_ROW) ||
            cudaMalloc((void**)&rp, (size_t)MR * K31_TOPK * 4) || cudaMalloc((void**)&stg, (size_t)MR * K31_PEX_ROW) ||
            cudaHostAlloc((void**)&rqh, K31_PEX_HDR + (size_t)MR * K31_PEX_ROW, cudaHostAllocMapped) || cudaHostGetDevicePointer((void**)&rq, rqh, 0)) {
            fprintf(stderr, "pexd bucket test: buffers failed\n"); return 1;
        }
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        unsigned rng = 4242u; auto nx = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 4; };
        std::vector<float> ya((size_t)MR * K31_D), yb((size_t)MR * K31_D);
        // K31_PEXD_ST_BUCKET=2: every pair (M, Mb >= M), not only M and its bucket (to choose the buckets); [M][Mb]
        const int allp = atoi(getenv("K31_PEXD_ST_BUCKET")) >= 2;
        const int NB = K31_PEX_MROWS + 1;
        std::vector<long long> nbit(NB * NB, 0), nval(NB * NB, 0); std::vector<double> ta(NB * NB, 0), tb(NB * NB, 0);
        std::vector<long> own(NB * NB, 0); std::vector<int> nlay(NB * NB, 0); int fails = 0;
        auto best = [&](cudaGraphExec_t g) {
            float bt = 1e30f;
            for (int r = 0; r <= selftest; r++) {
                cudaEventRecord(e0, s); cudaGraphLaunch(g, s); cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                float ms; cudaEventElapsedTime(&ms, e0, e1); if (r && ms < bt) bt = ms;
            }
            return bt * 1000.0f;
        };
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!T.have[L]) continue;
            for (int M = 1; M <= MR; M++) for (int Mb = (allp ? M : bk_of[M]); Mb <= (allp ? MR : bk_of[M]); Mb++) {
                uint32_t* h = (uint32_t*)rqh; h[0] = K31_PEX_MAGIC; h[1] = (uint32_t)L; h[2] = (uint32_t)M; h[3] = 0;
                uint16_t* lat = (uint16_t*)(rqh + K31_PEX_HDR);
                int32_t* ridx = (int32_t*)(rqh + K31_PEX_HDR + (size_t)M * K31_D * 2);
                float* rw = (float*)(rqh + K31_PEX_HDR + (size_t)M * K31_D * 2 + (size_t)M * K31_TOPK * 4);
                for (int i = 0; i < M * K31_D; i++) { float f = ((int)(nx() % 2001) - 1000) / 400.0f; uint32_t u; memcpy(&u, &f, 4); lat[i] = (uint16_t)(u >> 16); }
                for (int m = 0; m < M; m++) for (int k = 0; k < K31_TOPK; k++) {
                    int e, dup;
                    do { e = (int)(nx() % K31_E); dup = 0; for (int q = 0; q < k; q++) dup |= ridx[m * K31_TOPK + q] == e; } while (dup);
                    ridx[m * K31_TOPK + k] = e; rw[m * K31_TOPK + k] = (nx() % 1000) / 8000.0f;
                    own[M * NB + Mb] += MP.owner[L][e] == p;
                }
                cudaGraphExec_t ga = 0, gb = 0;
                if (pexd_capture(&ga, &T, owner_d, p, L, rq, M, 0, stg, y, yt, rp, ws, ws_bytes, s, 0) ||
                    (Mb > 1 && pexd_capture(&gb, &T, owner_d, p, L, rq, Mb, Mb, stg, y, yt, rp, ws, ws_bytes, s, 0))) {
                    fprintf(stderr, "pexd bucket test: L%d M%d capture failed\n", L, M); fails++; continue;
                }
                if (!gb) gb = ga;
                if (cudaGraphLaunch(ga, s) || cudaMemcpyAsync(ya.data(), y, (size_t)M * K31_PEX_RES_ROW, cudaMemcpyDeviceToHost, s) || k31_sync(s) != cudaSuccess ||
                    cudaMemsetAsync(y, 0xff, (size_t)MR * K31_PEX_RES_ROW, s) ||
                    cudaGraphLaunch(gb, s) || cudaMemcpyAsync(yb.data(), y, (size_t)M * K31_PEX_RES_ROW, cudaMemcpyDeviceToHost, s) || k31_sync(s) != cudaSuccess) {
                    fprintf(stderr, "pexd bucket test: L%d M%d run failed (%s)\n", L, M, cudaGetErrorString(cudaGetLastError())); return 1;
                }
                const int k_ = M * NB + Mb;
                for (int i = 0; i < M * K31_D; i++) nbit[k_] += memcmp(&ya[i], &yb[i], 4) != 0;
                nval[k_] += (long long)M * K31_D;
                ta[k_] += best(ga); tb[k_] += gb != ga ? best(gb) : best(ga); nlay[k_]++;
                if (gb != ga) cudaGraphExecDestroy(gb);
                cudaGraphExecDestroy(ga);
            }
        }
        long long bits = 0;
        for (int M = 1; M <= MR; M++) for (int Mb = M; Mb <= MR; Mb++) {
            const int k_ = M * NB + Mb;
            if (!nlay[k_]) continue;
            if (!allp) bits += nbit[k_];
            fprintf(stderr, "PEXD_BUCKET node %d M %2d -> %2d: %lld of %lld values bitwise different; slots of this node %.2f a row; graph %.1f us (M rows straight) vs %.1f us (the bucket) = %+.1f us (%d layers)\n",
                    p, M, Mb, nbit[k_], nval[k_], (double)own[k_] / (M * nlay[k_]), ta[k_] / nlay[k_], tb[k_] / nlay[k_], (tb[k_] - ta[k_]) / nlay[k_], nlay[k_]);
        }
        fprintf(stderr, "PEXD_BUCKET_DONE node %d: %lld values bitwise different, %d captures failed\n", p, bits, fails);
        return bits || fails ? 3 : 0;
    }
    if (selftest) {        // whole vs slices on random requests that route to this node, every layer: error and time
        // K31_PEXD_ST_M=<rows>: requests of that many rows (prefill sizes; needs K31_PEXD_PAR_ROWS >= rows for
        // the parallel form), timed for every request; else M = 1 / 8 alternating, M = 1 timed
        const int stm0 = getenv("K31_PEXD_ST_M") ? atoi(getenv("K31_PEXD_ST_M")) : 0;
        const int stm = stm0 > K31_PEX_MROWS ? stm0 : K31_PEX_MROWS;
        long long nbit = 0, nval = 0;
        cudaStream_t s; cudaStreamCreate(&s);
        size_t wsb = 0;
        for (int L = 1; L < K31_LAYERS; L++) if (T.have[L]) {
            size_t a = T.whole ? k31_moe_workspace_bytes(&T.w[L], stm) : 0, b = k31_moe_workspace_bytes(&T.t[L][0], stm);
            if (a > wsb) wsb = a; if (b > wsb) wsb = b;
        }
        void* ws = 0; float *y1 = 0, *y2 = 0, *yt = 0; int32_t *rp = 0, *rd = 0; float* rwd = 0; __nv_bfloat16* lat = 0;
        const int MM = stm;
        cudaMalloc(&ws, wsb + 256); cudaMalloc((void**)&y1, MM * K31_D * 4); cudaMalloc((void**)&y2, MM * K31_D * 4); cudaMalloc((void**)&yt, MM * K31_D * 4);
        cudaMalloc((void**)&rp, MM * K31_TOPK * 4); cudaMalloc((void**)&rd, MM * K31_TOPK * 4); cudaMalloc((void**)&rwd, MM * K31_TOPK * 4); cudaMalloc((void**)&lat, MM * K31_D * 2);
        std::vector<uint16_t> hl(MM * K31_D); std::vector<int32_t> hr(MM * K31_TOPK); std::vector<float> hw(MM * K31_TOPK), a(MM * K31_D), c(MM * K31_D);
        unsigned rng = 12345u; auto nx = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        double worst = 0; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        double tw_us = 0, ts_us = 0; int nt = 0;
        for (int it = 0; it < selftest; it++) for (int L = 1; L < K31_LAYERS; L++) {
            if (!T.have[L]) continue;
            const int Mr = stm0 > 0 ? stm0 : ((it % 2) ? 8 : 1);
            std::vector<int> mine; for (int e = 0; e < K31_E; e++) if (M.owner[L][e] == p) mine.push_back(e);
            for (int i = 0; i < Mr * K31_D; i++) { float f = ((int)(nx() % 2001) - 1000) / 400.0f; uint32_t u; memcpy(&u, &f, 4); hl[i] = (uint16_t)(u >> 16); }
            for (int m = 0; m < Mr; m++) for (int k = 0; k < K31_TOPK; k++) {
                hr[m * K31_TOPK + k] = (k < 2) ? mine[nx() % mine.size()] : (int)(nx() % K31_E);
                hw[m * K31_TOPK + k] = (nx() % 1000) / 1000.0f;
            }
            cudaMemcpy(lat, hl.data(), Mr * K31_D * 2, cudaMemcpyHostToDevice); cudaMemcpy(rd, hr.data(), Mr * K31_TOPK * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(rwd, hw.data(), Mr * K31_TOPK * 4, cudaMemcpyHostToDevice);
            const int8_t* ow = owner_d + (size_t)L * K31_E;
            for (int rep = 0; rep < 2; rep++) {      // second pass timed (first: page walks, plans)
                const int wsave = T.whole, psave = T.par;
                T.whole = wsave; T.par = psave; cudaEventRecord(e0, s);          // the configured form (whole or parallel)
                if (pex_compute(&T, L, ow, p, lat, rd, rwd, Mr, y1, yt, rp, ws, wsb, s)) return 1;
                cudaEventRecord(e1, s); cudaEventSynchronize(e1); float tw; cudaEventElapsedTime(&tw, e0, e1);
                T.whole = 0; T.par = 0; cudaEventRecord(e0, s);                     // the 8 slices one after another
                if (pex_compute(&T, L, ow, p, lat, rd, rwd, Mr, y2, yt, rp, ws, wsb, s)) return 1;
                cudaEventRecord(e1, s); cudaEventSynchronize(e1); float tsl; cudaEventElapsedTime(&tsl, e0, e1);
                T.whole = wsave; T.par = psave;
                if (rep && (Mr == 1 || stm0 > 0)) { tw_us += tw * 1000; ts_us += tsl * 1000; nt++; }
            }
            cudaMemcpy(a.data(), y1, Mr * K31_D * 4, cudaMemcpyDeviceToHost); cudaMemcpy(c.data(), y2, Mr * K31_D * 4, cudaMemcpyDeviceToHost);
            double mx = 0, md = 0; for (int i = 0; i < Mr * K31_D; i++) { mx = std::max(mx, (double)fabsf(c[i])); md = std::max(md, (double)fabsf(a[i] - c[i])); nbit += memcmp(&a[i], &c[i], 4) != 0; }
            nval += (long long)Mr * K31_D;
            const double rel = mx > 0 ? md / mx : md; if (rel > worst) worst = rel;
            if (rel > 1e-3) fprintf(stderr, "pexd selftest L%d M%d: max |whole - slices| %.3g of max %.3g (rel %.3g)\n", L, Mr, md, mx, rel);
        }
        fprintf(stderr, "PEXD_SELFTEST node %d: worst relative max difference (%s) vs slices one after another %.3g, %lld of %lld values bitwise different; M=%d mean %.1f us vs %.1f us (%d layer calls)\n",
                p, T.whole ? "whole" : "parallel slices",
                worst, nbit, nval, stm0 > 0 ? stm0 : 1, tw_us / std::max(nt, 1), ts_us / std::max(nt, 1), nt);
        return worst < 1e-3 ? 0 : 3;
    }
    int nl = 0, ne = 0; for (int L = 1; L < K31_LAYERS; L++) { nl += T.have[L]; for (int e = 0; e < K31_E; e++) ne += M.owner[L][e] == p; }
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    fprintf(stderr, "pexd %d: %d experts in %d layers, %.2f GB of slices loaded in %.1f s, device free %.1f GB\n", p, ne, nl, T.bytes / 1e9, now_s() - t0, fr / 1e9);
    if (T.n_mixed || T.n_mix1) fprintf(stderr, "pexd %d: K31_XMIX: %d layers with both forms (%d in one table, %d as two tables)%s%s, MXFP4 decode split SG %s SD %s\n", p, T.n_mix1 + T.n_mixed, T.n_mix1, T.n_mixed,
                                       getenv("K31_PEX_DIR2") ? ", second dir " : "", getenv("K31_PEX_DIR2") ? getenv("K31_PEX_DIR2") : "", getenv("K31_MX_SG"), getenv("K31_MX_SD"));
    std::vector<link_job> J(links.size());
    for (size_t i = 0; i < links.size(); i++) {
        char dev[64], ip[64]; int port = 0;
        if (sscanf(links[i].c_str(), "%63[^:]:%63[^:]:%d", dev, ip, &port) != 3) { fprintf(stderr, "pexd: bad --link %s\n", links[i].c_str()); return 2; }
        for (char* q2 = dev; *q2; q2++) if (*q2 == '+') *q2 = ',';      // two rails: "a+b" or "a,b"
        J[i].id = (int)i; J[i].nlinks = (int)links.size(); J[i].pex = p; J[i].mmax = mmax < K31_PEX_MROWS ? K31_PEX_MROWS : (mmax > K31_PEX_MMAX ? K31_PEX_MMAX : mmax); J[i].dev = dev; J[i].ip = ip; J[i].port = port; J[i].T = &T; J[i].owner_d = owner_d; J[i].own_h = &M.owner[0][0];
    }
    int rc = 0;
    if (links.size() == 2) {
        rc = serve_dual(&J[0], &J[1]);
    } else {
        std::vector<pthread_t> th(links.size());
        for (size_t i = 0; i < links.size(); i++) pthread_create(&th[i], 0, serve, &J[i]);
        for (size_t i = 0; i < links.size(); i++) { pthread_join(th[i], 0); rc |= J[i].rc; }
    }
    pex_tables_free(&T);
    return rc;
}
