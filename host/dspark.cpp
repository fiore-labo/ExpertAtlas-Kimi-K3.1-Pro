// dspark.cpp: the DSpark draft model in the engine (host/dspark.h).
// TP8 slices of a rank r (the drafter's 96 query / 16 KV heads, MLP 14336, vocabulary 163840):
//   q_proj rows 768 r .., k_proj / v_proj rows 128 r .. (KV heads 2r, 2r+1 = those of query heads 12r .. 12r+11),
//   o_proj columns 768 r .., gate / up rows 1792 r .., down columns 1792 r .., fc rows 896 r .. (the context row is
//   all-gathered), markov_w2 rows 20480 r .. (= the target's head slice); markov_w1, norms, confidence head: whole.
// Partial sums of o_proj / down leave as bf16 and are all-reduced (our RoCE: fp32 sum in rank order, one rounding).
#include "dspark.h"
#include "pex.h"
#include "arq.h"
#include "hk.h"
#include "cores.h"
#include "k31_p12.h"
#include "../kernels/dspark/dspark.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <string>
#include <vector>

extern "C" int k31_dsp_markov_key_p12(const __nv_bfloat16* logits, int nv, int id0, const k31_p12_mat* W2,
                                      const __nv_bfloat16* W1, const int32_t* d_prev, unsigned long long* key,
                                      const k31_dsp_samp* d_samp, const int* d_pos, int slot, float* score, cudaStream_t s);
extern "C" int k31_dsp_markov_beam_p12(const __nv_bfloat16* logits, int nv, int id0, const k31_p12_mat* W2,
                                       const __nv_bfloat16* W1, const int32_t* d_prev, int nb, const k31_dsp_samp* d_samp,
                                       const int* d_pos, int slot, float* qscore_out, void* ws,
                                       k31_dsp_shard_top* out_shard, cudaStream_t s);

#define DSP_NLMAX 8
#define DSP_CH    256                 // context rows a chunk of the prefill append
#define DSP_NA    5                   // aux layers
#define DSP_FEAT  (DSP_NA * K31_H)     // 35840
#define DSP_B     K31_DSP_BLOCK       // 7

struct dsp_app_ctl { int32_t p0, n, non_id, pad; int32_t path[16]; };

struct dsp_layer {
    BF16 *in_norm, *post_norm, *q, *k, *v, *o, *qn, *kn, *gate, *up, *down, *rk, *rv;
    k31_p12_mat q_p12, k_p12, v_p12, o_p12, gate_p12, up_p12, down_p12;
    void *b_q, *b_k, *b_v, *b_o, *b_gate, *b_up, *b_down;
};
struct k31_dsp {
    k31_engine* E; int rank, world, NL;
    int qh, kvh, qw, kvw, fcw, ffw, vocab_r;
    float eps, theta; int mask_id;
    int auxL[DSP_NA]; signed char aux_j[K31_LAYERS];
    BF16 *fc, *hnorm, *norm, *w1, *w2, *cw, *cb;
    int p12_on;
    k31_p12_mat fc_p12, w2_p12;
    void *b_fc, *b_w2;
    dsp_layer L[DSP_NLMAX];
    BF16* ring;                       // [2048][5][7168] captured aux rows by position % 2048
    int ctx;                          // context length (positions with k / v)
    BF16 *feat, *c896, *cg, *craw, *cx, *ckr, *ck, *cv;                       // append scratch (DSP_CH rows)
    BF16 *h, *x, *qr, *q, *kr, *kb, *vb, *att, *t, *g, *u, *a, *hn, *logits;  // draft scratch (7 rows)
    BF16 *logits_h0, *logits_h1;      // TP4 dual-half target head scratch ([8][20480])
    int32_t *ids, *tok; unsigned long long *key, *keys; float* conf;
    int *d_lo, *d_allw, *d_pos, *d_cnt;
    int* h_i; int hs;                 // pinned words for the small host -> device copies (rotating)
    int32_t* h_ids; int32_t* h_tok; float* h_conf;
    int* h_dpos;                      // pinned: the draft's position (read by the draft graph's copy node)
    int ndraft;                       // drafts so far (the first runs plain: kernels' attributes, then the capture)
    cudaGraphExec_t gx[3];            // the draft as one CUDA graph ([0]=greedy no-qlog, [1]=dev-only qlog, [2]=host qlog)
    // batched decode: the aux rows of a batched step by row ([16][5][7168]); a lane's window
    // k / v bound in place (dsp_bind: its state buffer, dsp_state_save layout); the draft graphs by bound buffer
    BF16* stage;
    BF16 *own_rk[DSP_NLMAX], *own_rv[DSP_NLMAX];
    const void* bound;                // the bound buffer (0: the drafter's own k / v)
    const void* gx_key[K31_MB_MAX + 1]; cudaGraphExec_t gx_b[3][K31_MB_MAX + 1];
    // batched drafts (dsp_draft_mb): the blocks of up to K31_MB_MAX lanes in one forward (lane i = rows
    // i B .. i B + B - 1); tokens slot-major ([B + 1][lanes]: the Markov slots of all lanes in one exchange each)
    int mb_ok;
    BF16 *mh, *mx, *mqr, *mq, *mkr, *mkb, *mvb, *matt, *mt, *mg, *mu, *ma, *mhn, *mlogits;
    BF16 *mlogits_h0, *mlogits_h1;    // TP4 dual-half batched target head scratch ([R][20480])
    int32_t *mids, *mtok; unsigned long long *mkey, *mkeys; float* mconf; int* md_pos;
    int32_t *h_mids, *h_manc, *h_mtok; int* h_mpos; float* h_mconf;
    // the draws' parameters (pinned -> device in the draft's stream order: the graph's
    // copy node reads the pinned word at launch) and every slot's scores over this rank's vocabulary slice (fp32 [B][V],
    // batched [lanes B][V]) for the verification's q
    k31_dsp_samp *d_samp, *h_samp, *d_msamp, *h_msamp;
    float *qlog, *h_qlog, *mqlog, *h_mqlog;
    // SpecTree beam-tree drafting buffers & CUDA graphs ([0] = greedy no-qlog copy, [1] = sampling with tqlog copy)
    int tree_ok, ntdraft;
    void* t_ws;
    k31_dsp_shard_top *t_shard, *t_shards;
    k31_dsp_cand *d_tcand, *h_tcand;
    int32_t *t_prev[DSP_B], *t_pnode[DSP_B];
    float *t_pcum[DSP_B], *t_conf[DSP_B];
    float *tqlog, *h_tqlog;
    int gpu_q_only;
    cudaGraphExec_t gx_tree[3];
    const void* gx_tkey[K31_MB_MAX + 1];
    cudaGraphExec_t gx_tb[3][K31_MB_MAX + 1];
    // Graph-captured DSpark KV commit (append_rows for 1 <= n <= 16)
    dsp_app_ctl *d_app_ctl, *h_app_ctl;
    int napp_plain;
    cudaGraphExec_t gx_app[17];
    const void* gx_akey[K31_MB_MAX + 1];
    cudaGraphExec_t gx_ab[K31_MB_MAX + 1][17];
    // Topology-aware (TP x Pen x Quant) cost profile + Rank-0 synchronized auto-calibration
    k31_dsp_cost_model cm;
    uint16_t *d_cal_send, *d_cal_recv, *h_cal_send, *h_cal_recv;
};
static k31_dsp* g_dsp = 0;

#define DK(x) do { int r_ = (x); if (r_) { fprintf(stderr, "[rank %d] dspark: %s failed (%d) at %s:%d\n", D->rank, #x, r_, __FILE__, __LINE__); return -1; } } while (0)
#define DU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "[rank %d] dspark: %s: %s at %s:%d\n", D->rank, #x, cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

static void* dz(size_t bytes) { void* p = 0; if (cudaMalloc(&p, bytes) != cudaSuccess) return 0; cudaMemset(p, 0, bytes); return p; }

// a host value to a device int, in stream order (a fresh pinned word each time: no copy reads a reused word)
static int setd(k31_dsp* D, int* dst, int v) {
    int* w = &D->h_i[16 + (D->hs++ % 240)];
    *w = v;
    DU(cudaMemcpyAsync(dst, w, 4, cudaMemcpyHostToDevice, D->E->s));
    return 0;
}
// Y [M][N] (row stride ldy) = X [M][K] (row stride ldx) W [N][K]^T, bf16: P12 lossless 12-bit when packed, else BF16
static int dlin(k31_dsp* D, const BF16* X, int ldx, int M, int K, const BF16* W, int N, BF16* Y, int ldy,
                const k31_p12_mat* Wp = 0) {
    k31_engine* E = D->E;
    if (Wp && Wp->data) {
        if (M <= K31_P12_MAXM) return k31_p12_linear(X, ldx, Wp, M, Y, ldy, 0, E->s);
        if (M <= 3 * K31_P12_MAXM || !E->ws || E->ws_bytes < (size_t)N * (size_t)K * 2) {
            for (int m0 = 0; m0 < M; m0 += K31_P12_MAXM) {
                const int mb = M - m0 < K31_P12_MAXM ? M - m0 : K31_P12_MAXM;
                if (k31_p12_linear(X + (size_t)m0 * ldx, ldx, Wp, mb, Y + (size_t)m0 * ldy, ldy, 0, E->s)) return -1;
            }
            return 0;
        }
        BF16* wtmp = (BF16*)E->ws;
        if (k31_p12_unpack(Wp, wtmp, K, E->s)) return -1;
        float one = 1.0f, zero = 0.0f;
        if (cublasSetStream(E->cb, E->s) != CUBLAS_STATUS_SUCCESS) return -1;
        return cublasGemmEx(E->cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, wtmp, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx,
                            &zero, Y, CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS ? 0 : -1;
    }
    if (M <= 16) return k31_bf16_linear(X, ldx, W, M, K, N, Y, ldy, E->s);
    float one = 1.0f, zero = 0.0f;
    if (cublasSetStream(E->cb, E->s) != CUBLAS_STATUS_SUCCESS) return -1;
    return cublasGemmEx(E->cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx, &zero, Y, CUDA_R_16BF, ldy,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}
// the target's BF16 head held in the lossless 12-bit form (m->head_p12; m->head is then 0):
// logits [M][K31_VOCAB_R] = X [M][K31_H] head^T through k31_p12_linear, blocks of up to 16 rows (k31_bf16_linear's sum
// order plus the exception steps: up to 16 rows the bits of the BF16 path except in rows with a non-zero exception;
// a batched draft of more rows ran cuBLAS there: rounding-level differences, and one pass over the packed head a block)
static int dhead_p12(k31_dsp* D, const BF16* X, int M, BF16* Y) {
    k31_engine* E = D->E;
    for (int m0 = 0; m0 < M; m0 += K31_P12_MAXM) {
        const int mb = M - m0 < K31_P12_MAXM ? M - m0 : K31_P12_MAXM;
        if (k31_p12_linear(X + (size_t)m0 * K31_H, K31_H, &E->m->head_p12, mb, Y + (size_t)m0 * K31_VOCAB_R, K31_VOCAB_R, 0, E->s)) return -1;
    }
    return 0;
}

static int dembed(k31_dsp* D, const int32_t* ids, int R, BF16* dst, BF16* tmp_h) {
    k31_engine* E = D->E;
    k31_model* m = E->m;
    cudaStream_t s = E->s;
    if (D->world == 4 && m->embed_h1) {
        const int r0 = 2 * D->rank;
        DK(hk_embed(ids, R, m->embed, r0 * K31_VOCAB_R, K31_VOCAB_R, dst, s));
        DK(hk_embed(ids, R, m->embed_h1, (r0 + 1) * K31_VOCAB_R, K31_VOCAB_R, tmp_h, s));
        DK(k31_add_bf16(dst, tmp_h, (size_t)R * K31_H, dst, s));
        return 0;
    }
    return hk_embed(ids, R, m->embed, D->rank * D->vocab_r, D->vocab_r, dst, s);
}

static int dhead(k31_dsp* D, const BF16* X, int R, BF16* Y, BF16* h0_tmp, BF16* h1_tmp) {
    k31_engine* E = D->E;
    k31_model* m = E->m;
    cudaStream_t s = E->s;
    if (D->world == 4) {
        if (m->head_q.trellis) DK(k31_exl3_linear_bf16(&m->head_q, X, R, h0_tmp, K31_VOCAB_R, s));
        else DK(dlin(D, X, K31_H, R, K31_H, m->head, K31_VOCAB_R, h0_tmp, K31_VOCAB_R));
        if (m->head_q_h1.trellis) DK(k31_exl3_linear_bf16(&m->head_q_h1, X, R, h1_tmp, K31_VOCAB_R, s));
        else DK(dlin(D, X, K31_H, R, K31_H, m->head_h1, K31_VOCAB_R, h1_tmp, K31_VOCAB_R));
        return k31_dsp_concat_cols_bf16(h0_tmp, h1_tmp, R, K31_VOCAB_R, K31_VOCAB_R, Y, s);
    }
    if (m->head_q.trellis) return k31_exl3_linear_bf16(&m->head_q, X, R, Y, K31_VOCAB_R, s);
    if (m->head_p12.data) return dhead_p12(D, X, R, Y);
    return dlin(D, X, K31_H, R, K31_H, m->head, K31_VOCAB_R, Y, K31_VOCAB_R);
}

// ---------------------------------------------------------------------------------------------------- loading
static void* g_pin = 0; static const size_t g_pinb = (size_t)64 << 20;
static const st_tensor* tens(const st_file& f, const std::string& name, int64_t cols) {
    auto it = f.tensors.find(name);
    if (it == f.tensors.end()) { fprintf(stderr, "dspark: tensor %s missing\n", name.c_str()); return 0; }
    const st_tensor& t = it->second;
    int64_t C = t.shape.empty() ? 0 : t.shape.back();
    if (t.dtype != "BF16" || C != cols) { fprintf(stderr, "dspark: tensor %s: %s, last dim %lld (want BF16, %lld)\n", name.c_str(), t.dtype.c_str(), (long long)C, (long long)cols); return 0; }
    return &t;
}
static int64_t trows(const st_tensor* t) { return t->shape.size() == 2 ? t->shape[0] : 1; }
static BF16* ld_rows(const st_file& f, const std::string& name, int64_t r0, int64_t nr, int64_t cols) {
    const st_tensor* t = tens(f, name, cols);
    if (!t) return 0;
    if (nr < 0) nr = trows(t) - r0;
    if (r0 < 0 || r0 + nr > trows(t)) { fprintf(stderr, "dspark: tensor %s: rows %lld + %lld of %lld\n", name.c_str(), (long long)r0, (long long)nr, (long long)trows(t)); return 0; }
    void* d = 0;
    if (cudaMalloc(&d, (size_t)(nr * cols * 2)) != cudaSuccess) return 0;
    if (st_load_range(&f, t->begin + r0 * cols * 2, t->begin + (r0 + nr) * cols * 2, d, g_pin, g_pinb)) { cudaFree(d); return 0; }
    return (BF16*)d;
}
static BF16* ld_cols(const st_file& f, const std::string& name, int64_t rows, int64_t cols, int64_t c0, int64_t nc) {
    BF16* full = ld_rows(f, name, 0, rows, cols);
    if (!full) return 0;
    void* d = 0;
    if (cudaMalloc(&d, (size_t)(rows * nc * 2)) != cudaSuccess) { cudaFree(full); return 0; }
    cudaError_t e = cudaMemcpy2D(d, (size_t)nc * 2, full + c0, (size_t)cols * 2, (size_t)nc * 2, (size_t)rows, cudaMemcpyDeviceToDevice);
    cudaFree(full);
    if (e != cudaSuccess) { cudaFree(d); return 0; }
    return (BF16*)d;
}
// Returns 0 = packed as P12, 1 = skipped (high outlier density > 0.2%, kept plain BF16 for speed), -1 = error
static int dsp_pack_p12_dev(BF16** d_bf_io, int n, int k, k31_p12_mat* out_p12, void** out_blob,
                            size_t* bf_acc, size_t* p12_acc, long long* exc_acc, int* skipped_acc) {
    BF16* d_bf = *d_bf_io;
    if (!d_bf || n <= 0 || k < K31_P12_CHUNK || (k % K31_P12_CHUNK) != 0 || k > 65536) return -1;
    const size_t nel = (size_t)n * (size_t)k;
    const size_t bf_b = nel * 2;
    std::vector<uint16_t> h_bf(nel);
    if (cudaMemcpy(h_bf.data(), d_bf, bf_b, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    const long long pre_exc = k31_p12_count_exc(h_bf.data(), n, k);
    if (pre_exc < 0) return -1;
    // Column-outlier matrices (e.g. mlp.down_proj with 5-30% out-of-window weights) stay plain BF16 so warp exception loops stay ~0
    if ((size_t)pre_exc > nel / 500) {
        if (skipped_acc) (*skipped_acc)++;
        return 1;
    }
    std::vector<uint8_t> blob;
    size_t off[4] = {0, 0, 0, 0};
    uint32_t n_exc = 0;
    if (k31_p12_pack_blob(h_bf.data(), n, k, 8, 1, &blob, off, &n_exc)) return -1;
    void* db = 0;
    if (cudaMalloc(&db, blob.size()) != cudaSuccess) return -1;
    if (cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(db);
        return -1;
    }
    cudaFree(d_bf);
    *d_bf_io = 0;
    uint8_t* bp = (uint8_t*)db;
    out_p12->data = bp + off[0];
    out_p12->base = bp + off[1];
    out_p12->exc_ptr = (const uint32_t*)(bp + off[2]);
    out_p12->exc = n_exc ? (const uint32_t*)(bp + off[3]) : 0;
    out_p12->n = n;
    out_p12->k = k;
    out_p12->n_exc = n_exc;
    *out_blob = db;
    if (bf_acc) *bf_acc += bf_b;
    if (p12_acc) *p12_acc += blob.size();
    if (exc_acc) *exc_acc += (long long)n_exc;
    return 0;
}

static int jnum(const jnode* o, const char* k, double* v) {
    const jnode* n = o ? json_get(o, k) : 0;
    if (!n || n->type != J_NUM) { fprintf(stderr, "dspark: config: %s missing\n", k); return -1; }
    *v = n->num; return 0;
}

// a batched step: every row's aux rows into the staging by row (slot = row: position 0 + row)
static int dsp_hook_mb(k31_engine* E, int L, int M) {
    k31_dsp* D = g_dsp;
    if (!D || L < 0 || L >= K31_LAYERS || D->aux_j[L] < 0) return 0;
    return k31_dsp_aux_copy(E->prefix, M, 0, D->aux_j[L], E->d_zero, E->d_zero, D->d_allw, 1, D->stage, E->s);
}
static int dsp_hook(k31_engine* E, int L, int r0, int n, int own) {
    k31_dsp* D = g_dsp;
    if (!D || L < 0 || L >= K31_LAYERS || D->aux_j[L] < 0) return 0;
    return k31_dsp_aux_copy(E->prefix + (size_t)r0 * K31_H, n, r0, D->aux_j[L], E->d_pos, D->d_lo, D->d_allw, own || E->m->rank == 0,
                            D->ring, E->s);
}

k31_dsp* dsp_create(k31_engine* E, const char* dir) {
    k31_dsp* D = (k31_dsp*)calloc(1, sizeof(k31_dsp));
    if (!D) return 0;
    D->E = E; D->rank = E->m->rank; D->world = E->c->world;
    const int r = D->rank, W = D->world;
    if (W != 8 && W != 4) { fprintf(stderr, "dspark: world=%d unsupported (want 8 or 4)\n", W); return 0; }
    D->qh = 96 / W;
    D->kvh = 16 / W;
    D->qw = D->qh * K31_DSP_HD;
    D->kvw = D->kvh * K31_DSP_HD;
    D->fcw = K31_H / W;
    D->ffw = 14336 / W;
    D->vocab_r = K31_VOCAB / W;
    // config
    std::string txt, path = std::string(dir) + "/config.json";
    jnode cfg;
    if (read_text(path.c_str(), &txt) || json_parse(txt.c_str(), txt.size(), &cfg)) { fprintf(stderr, "dspark: cannot read %s\n", path.c_str()); return 0; }
    const jnode* tl = json_get(&cfg, "transformer_layer_config");
    const jnode* rp = tl ? json_get(tl, "rope_parameters") : 0;
    double H, NH, NKV, HD, NL, FF, EPS, WIN, TH, BS, MASK;
    if (jnum(tl, "hidden_size", &H) || jnum(tl, "num_attention_heads", &NH) || jnum(tl, "num_key_value_heads", &NKV) || jnum(tl, "head_dim", &HD) ||
        jnum(tl, "num_hidden_layers", &NL) || jnum(tl, "intermediate_size", &FF) || jnum(tl, "rms_norm_eps", &EPS) ||
        jnum(tl, "sliding_window", &WIN) || jnum(rp, "rope_theta", &TH) || jnum(&cfg, "block_size", &BS) || jnum(&cfg, "mask_token_id", &MASK)) return 0;
    if (H != K31_H || NH != 96 || NKV != 16 || HD != K31_DSP_HD || FF != 14336 || WIN != K31_DSP_WIN || BS != DSP_B || NL < 1 || NL > DSP_NLMAX) {
        fprintf(stderr, "dspark: unexpected shape (hidden %g heads %g/%g x %g, ff %g, window %g, block %g, layers %g)\n", H, NH, NKV, HD, FF, WIN, BS, NL);
        return 0;
    }
    D->NL = (int)NL; D->eps = (float)EPS; D->theta = (float)TH; D->mask_id = (int)MASK;
    memset(D->aux_j, -1, sizeof D->aux_j);
    const jnode* ax = json_get(&cfg, "aux_hidden_state_layer_ids");
    if (!ax || ax->type != J_ARR || ax->arr.size() != DSP_NA) { fprintf(stderr, "dspark: aux_hidden_state_layer_ids: want %d\n", DSP_NA); return 0; }
    for (int j = 0; j < DSP_NA; j++) {
        int L = (int)ax->arr[(size_t)j].num - 1;      // vLLM: id i = the residual stream after layer i - 1
        if (L < 1 || L >= K31_LAYERS || !E->m->L[L].moe) { fprintf(stderr, "dspark: aux layer %d not a MoE layer\n", L); return 0; }
        D->auxL[j] = L; D->aux_j[L] = (signed char)j;
    }
    // weights
    st_file f;
    path = std::string(dir) + "/model.safetensors";
    if (st_open(path.c_str(), &f)) { fprintf(stderr, "dspark: cannot open %s\n", path.c_str()); return 0; }
    if (!g_pin && cudaMallocHost(&g_pin, g_pinb) != cudaSuccess) return 0;
    const int64_t Hh = K31_H;
    D->fc = ld_rows(f, "fc.weight", (int64_t)D->fcw * r, D->fcw, DSP_FEAT);
    D->hnorm = ld_rows(f, "hidden_norm.weight", 0, 1, Hh);
    D->norm = ld_rows(f, "norm.weight", 0, 1, Hh);
    D->w1 = ld_rows(f, "markov_head.markov_w1.weight", 0, -1, 512);
    D->w2 = ld_rows(f, "markov_head.markov_w2.weight", (int64_t)D->vocab_r * r, D->vocab_r, 512);
    D->cw = ld_rows(f, "confidence_head.proj.weight", 0, 1, Hh + 512);
    D->cb = ld_rows(f, "confidence_head.proj.bias", 0, 1, 1);
    if (!D->fc || !D->hnorm || !D->norm || !D->w1 || !D->w2 || !D->cw || !D->cb) return 0;
    for (int l = 0; l < D->NL; l++) {
        dsp_layer* y = &D->L[l];
        char p[96];
#define LN(s) (snprintf(p, sizeof p, "layers.%d.%s", l, s), std::string(p))
        y->in_norm = ld_rows(f, LN("input_layernorm.weight"), 0, 1, Hh);
        y->post_norm = ld_rows(f, LN("post_attention_layernorm.weight"), 0, 1, Hh);
        y->q = ld_rows(f, LN("self_attn.q_proj.weight"), (int64_t)D->qw * r, D->qw, Hh);
        y->k = ld_rows(f, LN("self_attn.k_proj.weight"), (int64_t)D->kvw * r, D->kvw, Hh);
        y->v = ld_rows(f, LN("self_attn.v_proj.weight"), (int64_t)D->kvw * r, D->kvw, Hh);
        y->o = ld_cols(f, LN("self_attn.o_proj.weight"), Hh, 6144, (int64_t)D->qw * r, D->qw);
        y->qn = ld_rows(f, LN("self_attn.q_norm.weight"), 0, 1, K31_DSP_HD);
        y->kn = ld_rows(f, LN("self_attn.k_norm.weight"), 0, 1, K31_DSP_HD);
        y->gate = ld_rows(f, LN("mlp.gate_proj.weight"), (int64_t)D->ffw * r, D->ffw, Hh);
        y->up = ld_rows(f, LN("mlp.up_proj.weight"), (int64_t)D->ffw * r, D->ffw, Hh);
        y->down = ld_cols(f, LN("mlp.down_proj.weight"), Hh, 14336, (int64_t)D->ffw * r, D->ffw);
#undef LN
        y->rk = (BF16*)dz((size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2);
        y->rv = (BF16*)dz((size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2);
        if (!y->in_norm || !y->post_norm || !y->q || !y->k || !y->v || !y->o || !y->qn || !y->kn || !y->gate || !y->up || !y->down || !y->rk || !y->rv) return 0;
    }
    D->p12_on = !(getenv("K31_DSP_P12") && !strcmp(getenv("K31_DSP_P12"), "0"));
    if (D->p12_on) {
        if (k31_p12_init()) { fprintf(stderr, "[rank %d] dspark: k31_p12_init failed\n", r); return 0; }
        size_t bf_b = 0, p12_b = 0;
        long long n_exc = 0;
        int n_skip = 0;
        if (dsp_pack_p12_dev(&D->fc, D->fcw, DSP_FEAT, &D->fc_p12, &D->b_fc, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
            dsp_pack_p12_dev(&D->w2, D->vocab_r, 512, &D->w2_p12, &D->b_w2, &bf_b, &p12_b, &n_exc, &n_skip) < 0) {
            fprintf(stderr, "[rank %d] dspark: P12 lossless pack of fc/w2 failed\n", r);
            return 0;
        }
        for (int l = 0; l < D->NL; l++) {
            dsp_layer* y = &D->L[l];
            if (dsp_pack_p12_dev(&y->q, D->qw, (int)Hh, &y->q_p12, &y->b_q, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->k, D->kvw, (int)Hh, &y->k_p12, &y->b_k, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->v, D->kvw, (int)Hh, &y->v_p12, &y->b_v, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->o, (int)Hh, D->qw, &y->o_p12, &y->b_o, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->gate, D->ffw, (int)Hh, &y->gate_p12, &y->b_gate, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->up, D->ffw, (int)Hh, &y->up_p12, &y->b_up, &bf_b, &p12_b, &n_exc, &n_skip) < 0 ||
                dsp_pack_p12_dev(&y->down, (int)Hh, D->ffw, &y->down_p12, &y->b_down, &bf_b, &p12_b, &n_exc, &n_skip) < 0) {
                fprintf(stderr, "[rank %d] dspark: P12 lossless pack of layer %d failed\n", r, l);
                return 0;
            }
        }
        if (r == 0) {
            fprintf(stderr, "[rank 0] dspark P12 lossless 12-bit: %.1f MB BF16 -> %.1f MB P12 (saved %.1f MB/rank, %lld exceptions, %d outlier matrices kept BF16)\n",
                    bf_b / 1e6, p12_b / 1e6, (bf_b - p12_b) / 1e6, n_exc, n_skip);
        }
    }
    // state and scratch
#define Z(p, n, t) do { D->p = (t*)dz((size_t)(n) * sizeof(t)); if (!D->p) { fprintf(stderr, "dspark: alloc " #p "\n"); return 0; } } while (0)
    Z(ring, (size_t)K31_DSP_WIN * DSP_FEAT, BF16);
    Z(feat, (size_t)DSP_CH * DSP_FEAT, BF16); Z(c896, (size_t)DSP_CH * D->fcw, BF16); Z(cg, (size_t)W * DSP_CH * D->fcw, BF16);
    Z(craw, (size_t)DSP_CH * Hh, BF16); Z(cx, (size_t)DSP_CH * Hh, BF16);
    Z(ckr, (size_t)DSP_CH * D->kvw, BF16); Z(ck, (size_t)DSP_CH * D->kvw, BF16); Z(cv, (size_t)DSP_CH * D->kvw, BF16);
    Z(h, 8 * Hh, BF16); Z(x, 8 * Hh, BF16); Z(qr, 8 * D->qw, BF16); Z(q, 8 * D->qw, BF16); Z(kr, 8 * D->kvw, BF16); Z(kb, 8 * D->kvw, BF16);
    Z(vb, 8 * D->kvw, BF16); Z(att, 8 * D->qw, BF16); Z(t, 8 * Hh, BF16); Z(g, 8 * D->ffw, BF16); Z(u, 8 * D->ffw, BF16); Z(a, 8 * D->ffw, BF16);
    Z(hn, 8 * Hh, BF16); Z(logits, (size_t)8 * D->vocab_r, BF16);
    if (W == 4) { Z(logits_h0, (size_t)8 * K31_VOCAB_R, BF16); Z(logits_h1, (size_t)8 * K31_VOCAB_R, BF16); }
    Z(ids, 8, int32_t); Z(tok, 8, int32_t); Z(key, 1, unsigned long long); Z(keys, 8, unsigned long long); Z(conf, 8, float);
    Z(d_lo, 1, int); Z(d_allw, 1, int); Z(d_pos, 1, int); Z(d_cnt, 1, int);
    Z(qlog, (size_t)8 * D->vocab_r, float); Z(d_samp, 1, k31_dsp_samp); Z(d_msamp, K31_MB_MAX, k31_dsp_samp);
    Z(d_app_ctl, 1, dsp_app_ctl);
#undef Z
    if (cudaMallocHost((void**)&D->h_i, 256 * 4) != cudaSuccess || cudaMallocHost((void**)&D->h_ids, 8 * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_dpos, 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_tok, 8 * 4) != cudaSuccess || cudaMallocHost((void**)&D->h_conf, 8 * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_qlog, (size_t)8 * D->vocab_r * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_samp, sizeof(k31_dsp_samp)) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_msamp, K31_MB_MAX * sizeof(k31_dsp_samp)) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_app_ctl, sizeof(dsp_app_ctl)) != cudaSuccess) return 0;
    memset(D->h_app_ctl, 0, sizeof(dsp_app_ctl));
    memset(D->h_samp, 0, sizeof(k31_dsp_samp)); memset(D->h_msamp, 0, K31_MB_MAX * sizeof(k31_dsp_samp));      // greedy
    { int one = 1; if (cudaMemcpy(D->d_allw, &one, 4, cudaMemcpyHostToDevice) != cudaSuccess) return 0; }
    if (cudaDeviceSynchronize() != cudaSuccess) return 0;
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    fprintf(stderr, "[rank %d] dspark: %d layers, aux %d %d %d %d %d, mask %d, eps %g, theta %g; device free %.1f GB\n", r, D->NL, D->auxL[0],
            D->auxL[1], D->auxL[2], D->auxL[3], D->auxL[4], D->mask_id, (double)D->eps, (double)D->theta, fr / 1e9);
    if (!(D->stage = (BF16*)dz((size_t)16 * DSP_FEAT * 2))) return 0;
    for (int l = 0; l < D->NL; l++) { D->own_rk[l] = D->L[l].rk; D->own_rv[l] = D->L[l].rv; }
    {
        int n_pex = 0; float pex_sh = 0.0f;
        pex_eng_info(E->pex, &n_pex, &pex_sh);
        int qk = K31_DSP_Q_X3_MIX;
        const k31_moe_layer& ml = E->m->L[1].moe_dev;
        if (ml.K == 2) qk = E->m->arq ? K31_DSP_Q_X2_ARQ : K31_DSP_Q_X2;
        else if (ml.fmt == K31_MOE_FMT_MX4 || ml.K >= 4) qk = K31_DSP_Q_MX4;
        dsp_cost_init_profile(&D->cm, D->world, n_pex, pex_sh, qk);
        D->d_cal_send = (uint16_t*)dz(48);
        D->d_cal_recv = (uint16_t*)dz((size_t)D->world * 48);
        if (!D->d_cal_send || !D->d_cal_recv ||
            cudaMallocHost((void**)&D->h_cal_send, 48) != cudaSuccess ||
            cudaMallocHost((void**)&D->h_cal_recv, (size_t)D->world * 48) != cudaSuccess) return 0;
        memset(D->h_cal_send, 0, 48);
        memset(D->h_cal_recv, 0, (size_t)D->world * 48);
        if (r == 0) {
            fprintf(stderr, "[rank 0] dspark cost: tp=%d pen=%d (pex %.0f%%) q=%s auto=%d draft=%.2f ms | M1=%.1f M4=%.1f M8=%.1f M12=%.1f M16=%.1f ms\n",
                    D->cm.tp, D->cm.pen, 100.0 * D->cm.pex_share, dsp_qkind_name(D->cm.qkind), D->cm.auto_on, D->cm.draft_ms,
                    D->cm.cost[1], D->cm.cost[4], D->cm.cost[8], D->cm.cost[12], D->cm.cost[16]);
        }
    }
    g_dsp = D;
    k31_aux_hook = dsp_hook;
    k31_aux_hook_mb = dsp_hook_mb;
    return D;
}

// ------------------------------------------------------------------------------------------------- the context
__global__ void dsp_k_prep_commit(const BF16* __restrict__ ring, BF16* __restrict__ feat,
                                  const dsp_app_ctl* __restrict__ ctl, int* __restrict__ d_pos, int* __restrict__ d_cnt) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int p0 = ctl->p0;
    const int n  = ctl->n;
    if (r == 0 && tid == 0) {
        *d_pos = p0;
        *d_cnt = n;
    }
    if (r >= n) return;
    const int src_slot = (p0 + ctl->path[r]) % K31_DSP_WIN;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(ring + (size_t)src_slot * DSP_FEAT);
    uint4* __restrict__ dst4       = reinterpret_cast<uint4*>(feat + (size_t)r * DSP_FEAT);
    constexpr int N4 = (DSP_FEAT * 2) / 16; // 35840 * 2 / 16 = 4480
    for (int i = tid; i < N4; i += 256) {
        dst4[i] = src4[i];
    }
}

__global__ void dsp_k_writeback_ring(BF16* __restrict__ ring, const BF16* __restrict__ feat,
                                     const dsp_app_ctl* __restrict__ ctl) {
    if (!ctl->non_id) return;
    const int r = (int)blockIdx.x;
    const int n = ctl->n;
    if (r >= n || ctl->path[r] == r) return;
    const int dst_slot = (ctl->p0 + r) % K31_DSP_WIN;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(feat + (size_t)r * DSP_FEAT);
    uint4* __restrict__ dst4       = reinterpret_cast<uint4*>(ring + (size_t)dst_slot * DSP_FEAT);
    constexpr int N4 = (DSP_FEAT * 2) / 16;
    for (int i = (int)threadIdx.x; i < N4; i += 256) {
        dst4[i] = src4[i];
    }
}

static int append_rows_graph_enqueue(k31_dsp* D, int n) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    DU(cudaMemcpyAsync(D->d_app_ctl, D->h_app_ctl, sizeof(dsp_app_ctl), cudaMemcpyHostToDevice, s));
    dsp_k_prep_commit<<<n, 256, 0, s>>>(D->ring, D->feat, D->d_app_ctl, D->d_pos, D->d_cnt);
    DU(cudaGetLastError());
    dsp_k_writeback_ring<<<n, 256, 0, s>>>(D->ring, D->feat, D->d_app_ctl);
    DU(cudaGetLastError());
    DK(dlin(D, D->feat, DSP_FEAT, n, DSP_FEAT, D->fc, D->fcw, D->c896, D->fcw, &D->fc_p12));
    DK(comm_allgather(E->c, D->c896, D->cg, (size_t)n * D->fcw * 2, s));
    DK(hk_gather_cols(D->cg, n, D->fcw, D->world, D->craw, s));
    DK(k31_rmsnorm(D->craw, D->hnorm, n, K31_H, D->eps, D->cx, s));
    for (int l = 0; l < D->NL; l++) {
        const dsp_layer* y = &D->L[l];
        DK(dlin(D, D->cx, K31_H, n, K31_H, y->k, D->kvw, D->ckr, D->kvw, &y->k_p12));
        DK(dlin(D, D->cx, K31_H, n, K31_H, y->v, D->kvw, D->cv, D->kvw, &y->v_p12));
        DK(k31_rmsnorm(D->ckr, y->kn, D->kvh * n, K31_DSP_HD, D->eps, D->ck, s));
        DK(k31_dsp_rope(D->ck, n, D->kvh, D->kvw, D->d_pos, D->theta, s));
        DK(k31_dsp_kv_store_ex(D->ck, D->cv, n, D->kvh, D->d_cnt, D->d_pos, y->rk, y->rv, s));
    }
    return 0;
}

static int commit_rows_fast(k31_dsp* D, int n, const int32_t* path_opt) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    if (n <= 0) return 0;
    if (n > 16 || D->ctx + n > E->pos) return -1;
    static int cgraph = -1;
    if (cgraph < 0) cgraph = getenv("K31_DSP_COMMIT_GRAPH") ? atoi(getenv("K31_DSP_COMMIT_GRAPH")) : 1;
    D->h_app_ctl->p0 = D->ctx;
    D->h_app_ctl->n  = n;
    int non_id = 0;
    for (int k = 0; k < 16; k++) {
        const int32_t pv = (k < n && path_opt) ? path_opt[k] : k;
        D->h_app_ctl->path[k] = pv;
        if (k < n && pv != k) non_id = 1;
    }
    D->h_app_ctl->non_id = non_id;
    if (E->graph_on && cgraph && D->napp_plain >= 1) {
        cudaGraphExec_t* gp = &D->gx_app[n];
        if (D->bound) {
            int i = 0;
            while (i < K31_MB_MAX + 1 && D->gx_akey[i] && D->gx_akey[i] != D->bound) i++;
            if (i == K31_MB_MAX + 1) {
                for (int b = 0; b < K31_MB_MAX + 1; b++) {
                    for (int m = 1; m <= 16; m++) {
                        if (D->gx_ab[b][m]) cudaGraphExecDestroy(D->gx_ab[b][m]);
                        D->gx_ab[b][m] = 0;
                    }
                    D->gx_akey[b] = 0;
                }
                i = 0;
            }
            D->gx_akey[i] = D->bound;
            gp = &D->gx_ab[i][n];
        }
        if (!*gp) {
            cudaGraph_t g = 0;
            DU(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
            int rc = append_rows_graph_enqueue(D, n);
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (rc || e != cudaSuccess) { fprintf(stderr, "[rank %d] dspark: commit graph capture failed (n=%d)\n", D->rank, n); return -1; }
            DU(cudaGraphInstantiate(gp, g, 0));
            cudaGraphDestroy(g);
        }
        DU(cudaGraphLaunch(*gp, s));
    } else {
        DK(append_rows_graph_enqueue(D, n));
        D->napp_plain++;
    }
    D->ctx += n;
    return 0;
}

// positions p0 .. p0 + n - 1 (n <= DSP_CH, p0 = the context length) from the aux ring into every layer's k / v ring
static int append_rows(k31_dsp* D, int p0, int n) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    if (n <= 0) return 0;
    if (n > DSP_CH || p0 != D->ctx) { fprintf(stderr, "[rank %d] dspark: append %d rows at %d (context %d)\n", D->rank, n, p0, D->ctx); return -1; }
    const int s0 = p0 % K31_DSP_WIN, n1 = n < K31_DSP_WIN - s0 ? n : K31_DSP_WIN - s0;
    const BF16* X = D->ring + (size_t)s0 * DSP_FEAT;
    if (n1 < n) {      // wraps: contiguous copy
        DU(cudaMemcpyAsync(D->feat, X, (size_t)n1 * DSP_FEAT * 2, cudaMemcpyDeviceToDevice, s));
        DU(cudaMemcpyAsync(D->feat + (size_t)n1 * DSP_FEAT, D->ring, (size_t)(n - n1) * DSP_FEAT * 2, cudaMemcpyDeviceToDevice, s));
        X = D->feat;
    }
    DK(dlin(D, X, DSP_FEAT, n, DSP_FEAT, D->fc, D->fcw, D->c896, D->fcw, &D->fc_p12));
    DK(comm_allgather(E->c, D->c896, D->cg, (size_t)n * D->fcw * 2, s));
    DK(hk_gather_cols(D->cg, n, D->fcw, D->world, D->craw, s));
    DK(k31_rmsnorm(D->craw, D->hnorm, n, K31_H, D->eps, D->cx, s));
    DK(setd(D, D->d_pos, p0)); DK(setd(D, D->d_cnt, n));
    for (int l = 0; l < D->NL; l++) {
        const dsp_layer* y = &D->L[l];
        DK(dlin(D, D->cx, K31_H, n, K31_H, y->k, D->kvw, D->ckr, D->kvw, &y->k_p12));
        DK(dlin(D, D->cx, K31_H, n, K31_H, y->v, D->kvw, D->cv, D->kvw, &y->v_p12));
        DK(k31_rmsnorm(D->ckr, y->kn, D->kvh * n, K31_DSP_HD, D->eps, D->ck, s));
        DK(k31_dsp_rope(D->ck, n, D->kvh, D->kvw, D->d_pos, D->theta, s));
        DK(k31_dsp_kv_store_ex(D->ck, D->cv, n, D->kvh, D->d_cnt, D->d_pos, y->rk, y->rv, s));
    }
    D->ctx += n;
    return 0;
}

// the ring slots of positions [lo, hi) (hi - lo <= WIN): one or two contiguous ranges
static int slot_ranges(int lo, int hi, int* s0, int* c0, int* s1, int* c1) {
    const int n = hi - lo;
    *s0 = 0; *c0 = 0; *s1 = 0; *c1 = 0;
    if (n <= 0) return 0;
    *s0 = lo % K31_DSP_WIN; *c0 = n < K31_DSP_WIN - *s0 ? n : K31_DSP_WIN - *s0;
    if (*c0 < n) { *s1 = 0; *c1 = n - *c0; }
    return 0;
}
// positions [p0, len): only the last WIN of the sequence are captured (lo); one writer a position during the forward
// (a sequence-parallel row's owner, else rank 0), so the ranks' rings summed over those slots are every captured row
int dsp_feed_begin(k31_dsp* D, int p0, int len) {
    k31_engine* E = D->E;
    if (E->pos != p0 || len < p0) { fprintf(stderr, "[rank %d] dspark: feed %d .. %d with the engine at %d\n", D->rank, p0, len, E->pos); return -1; }
    if (D->ctx != p0) {      // not expected: the window keeps what it has (the drafts may be worse, the output is not affected)
        fprintf(stderr, "[rank %d] dspark: context %d out of step with the engine (%d), continuing at %d\n", D->rank, D->ctx, p0, p0);
        D->ctx = p0;
    }
    const int lo = len - K31_DSP_WIN > p0 ? len - K31_DSP_WIN : p0;
    int s0, c0, s1, c1; slot_ranges(lo, len, &s0, &c0, &s1, &c1);
    if (c0) DU(cudaMemsetAsync(D->ring + (size_t)s0 * DSP_FEAT, 0, (size_t)c0 * DSP_FEAT * 2, E->s));
    if (c1) DU(cudaMemsetAsync(D->ring + (size_t)s1 * DSP_FEAT, 0, (size_t)c1 * DSP_FEAT * 2, E->s));
    DK(setd(D, D->d_lo, lo)); DK(setd(D, D->d_allw, 0));
    DU(k31_sync(E->s));
    return 0;
}
int dsp_feed_end(k31_dsp* D, int p0, int len) {
    k31_engine* E = D->E;
    if (E->pos != len) { fprintf(stderr, "[rank %d] dspark: feed end at %d, engine at %d\n", D->rank, len, E->pos); return -1; }
    const int lo = len - K31_DSP_WIN > p0 ? len - K31_DSP_WIN : p0;
    int s0, c0, s1, c1; slot_ranges(lo, len, &s0, &c0, &s1, &c1);
    if (c0) DK(comm_allreduce_bf16(E->c, D->ring + (size_t)s0 * DSP_FEAT, (size_t)c0 * DSP_FEAT, E->s));
    if (c1) DK(comm_allreduce_bf16(E->c, D->ring + (size_t)s1 * DSP_FEAT, (size_t)c1 * DSP_FEAT, E->s));
    DK(setd(D, D->d_lo, 0)); DK(setd(D, D->d_allw, 1));
    if (lo > D->ctx) D->ctx = lo;      // positions [ctx, lo) are out of the final window
    for (int p = D->ctx; p < len; p += DSP_CH) DK(append_rows(D, p, len - p < DSP_CH ? len - p : DSP_CH));
    DU(k31_sync(E->s));
    return 0;
}
// rows [p0, len) not fed (dspark.h): d_lo = len, so the aux copies of the
// forward (every row before len) write nothing; no gather, no append; the context jumps to len. 0.5 % of a 512K serve
// prefill went to the chunk boundaries (t39: 7,936-row chunks 621.1 s, one call 618.1 s), most of it these feeds.
int dsp_skip_begin(k31_dsp* D, int p0, int len) {
    k31_engine* E = D->E;
    if (E->pos != p0 || len < p0) { fprintf(stderr, "[rank %d] dspark: skip %d .. %d with the engine at %d\n", D->rank, p0, len, E->pos); return -1; }
    if (p0 == 0) D->ctx = 0;
    else if (D->ctx != p0) { fprintf(stderr, "[rank %d] dspark: context %d out of step with the engine (%d), continuing at %d\n", D->rank, D->ctx, p0, p0); D->ctx = p0; }
    DK(setd(D, D->d_lo, len)); DK(setd(D, D->d_allw, 0));
    DU(k31_sync(E->s));
    return 0;
}
int dsp_skip_end(k31_dsp* D, int p0, int len) {
    k31_engine* E = D->E;
    (void)p0;
    if (E->pos != len) { fprintf(stderr, "[rank %d] dspark: skip end at %d, engine at %d\n", D->rank, len, E->pos); return -1; }
    DK(setd(D, D->d_lo, 0)); DK(setd(D, D->d_allw, 1));
    D->ctx = len;
    DU(k31_sync(E->s));
    return 0;
}
int dsp_prefill_begin(k31_dsp* D, int len) {
    k31_engine* E = D->E;
    if (E->pos != 0) { fprintf(stderr, "[rank %d] dspark: prefill on a used engine (pos %d)\n", D->rank, E->pos); return -1; }
    D->ctx = 0;
    return dsp_feed_begin(D, 0, len);
}
int dsp_prefill_end(k31_dsp* D, int len) { return dsp_feed_end(D, 0, len); }
size_t dsp_state_bytes(const k31_dsp* D) { return (size_t)D->NL * 2 * K31_DSP_WIN * D->kvh * K31_DSP_HD * 2; }
int dsp_state_save(k31_dsp* D, void* dev) {
    const size_t b = (size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2;
    char* o = (char*)dev;
    for (int l = 0; l < D->NL; l++) {
        DU(cudaMemcpyAsync(o, D->L[l].rk, b, cudaMemcpyDeviceToDevice, D->E->s)); o += b;
        DU(cudaMemcpyAsync(o, D->L[l].rv, b, cudaMemcpyDeviceToDevice, D->E->s)); o += b;
    }
    return 0;
}
int dsp_state_load(k31_dsp* D, const void* dev, int ctx) {
    const size_t b = (size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2;
    const char* o = (const char*)dev;
    for (int l = 0; l < D->NL; l++) {
        DU(cudaMemcpyAsync(D->L[l].rk, o, b, cudaMemcpyDeviceToDevice, D->E->s)); o += b;
        DU(cudaMemcpyAsync(D->L[l].rv, o, b, cudaMemcpyDeviceToDevice, D->E->s)); o += b;
    }
    D->ctx = ctx;
    return 0;
}
int dsp_commit(k31_dsp* D, int a) {
    if (D->ctx + a > D->E->pos) { fprintf(stderr, "[rank %d] dspark: commit %d at %d beyond the engine (%d)\n", D->rank, a, D->ctx, D->E->pos); return -1; }
    if (a >= 1 && a <= 16) return commit_rows_fast(D, a, 0);
    return append_rows(D, D->ctx, a);
}
int dsp_ctx_len(const k31_dsp* D) { return D->ctx; }

// ---- batched drafts: the blocks of c lanes in one draft forward. Each lane's block attends its own window
// (its buffer in the dsp_state_save layout) at its own position (rope / attention a lane: small launches); the GEMMs, the
// norms, the head and the collectives run once over c B rows; the Markov slot k of every lane in one exchange.
static int mb_alloc(k31_dsp* D) {
    if (D->mb_ok) return 0;
    const int R = K31_MB_MAX * DSP_B, Hh = K31_H;
#define Z(p, n, t) do { D->p = (t*)dz((size_t)(n) * sizeof(t)); if (!D->p) { fprintf(stderr, "[rank %d] dspark: alloc " #p "\n", D->rank); return -1; } } while (0)
    Z(mh, (size_t)R * Hh, BF16); Z(mx, (size_t)R * Hh, BF16); Z(mqr, (size_t)R * D->qw, BF16); Z(mq, (size_t)R * D->qw, BF16); Z(mkr, (size_t)R * D->kvw, BF16);
    Z(mkb, (size_t)R * D->kvw, BF16); Z(mvb, (size_t)R * D->kvw, BF16); Z(matt, (size_t)R * D->qw, BF16); Z(mt, (size_t)R * Hh, BF16); Z(mg, (size_t)R * D->ffw, BF16);
    Z(mu, (size_t)R * D->ffw, BF16); Z(ma, (size_t)R * D->ffw, BF16); Z(mhn, (size_t)R * Hh, BF16); Z(mlogits, (size_t)R * D->vocab_r, BF16);
    if (D->world == 4) { Z(mlogits_h0, (size_t)R * K31_VOCAB_R, BF16); Z(mlogits_h1, (size_t)R * K31_VOCAB_R, BF16); }
    Z(mids, R, int32_t); Z(mtok, (DSP_B + 1) * K31_MB_MAX, int32_t); Z(mkey, K31_MB_MAX, unsigned long long);
    Z(mkeys, (size_t)K31_MB_MAX * D->world, unsigned long long); Z(mconf, R, float); Z(md_pos, K31_MB_MAX, int);
    Z(mqlog, (size_t)R * D->vocab_r, float);
#undef Z
    if (cudaMallocHost((void**)&D->h_mids, R * 4) != cudaSuccess || cudaMallocHost((void**)&D->h_manc, K31_MB_MAX * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_mtok, (DSP_B + 1) * K31_MB_MAX * 4) != cudaSuccess || cudaMallocHost((void**)&D->h_mpos, K31_MB_MAX * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_mconf, R * 4) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_mqlog, (size_t)R * D->vocab_r * 4) != cudaSuccess) { fprintf(stderr, "[rank %d] dspark: batched draft host buffers\n", D->rank); return -1; }
    D->mb_ok = 1;
    return 0;
}
static int draft_enqueue_mb(k31_dsp* D, int c, const void* const* dev) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    const int B = DSP_B, R = c * B, Hh = K31_H, V = D->vocab_r;
    const size_t wb = (size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2;
    DU(cudaMemcpyAsync(D->mids, D->h_mids, (size_t)R * 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->md_pos, D->h_mpos, (size_t)c * 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->mtok, D->h_manc, (size_t)c * 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->d_msamp, D->h_msamp, (size_t)c * sizeof(k31_dsp_samp), cudaMemcpyHostToDevice, s));
    DK(dembed(D, D->mids, R, D->mh, D->mx));
    DK(comm_allreduce_bf16(E->c, D->mh, (size_t)R * Hh, s));
    for (int l = 0; l < D->NL; l++) {
        const dsp_layer* y = &D->L[l];
        DK(k31_rmsnorm(D->mh, y->in_norm, R, Hh, D->eps, D->mx, s));
        DK(dlin(D, D->mx, Hh, R, Hh, y->q, D->qw, D->mqr, D->qw, &y->q_p12));
        DK(dlin(D, D->mx, Hh, R, Hh, y->k, D->kvw, D->mkr, D->kvw, &y->k_p12));
        DK(dlin(D, D->mx, Hh, R, Hh, y->v, D->kvw, D->mvb, D->kvw, &y->v_p12));
        DK(k31_rmsnorm(D->mqr, y->qn, R * D->qh, K31_DSP_HD, D->eps, D->mq, s));
        DK(k31_rmsnorm(D->mkr, y->kn, R * D->kvh, K31_DSP_HD, D->eps, D->mkb, s));
        for (int i = 0; i < c; i++) {
            const BF16* rk = (const BF16*)((const char*)dev[i] + (size_t)(2 * l) * wb);
            const BF16* rv = (const BF16*)((const char*)dev[i] + (size_t)(2 * l + 1) * wb);
            DK(k31_dsp_rope(D->mq + (size_t)i * B * D->qw, B, D->qh, D->qw, D->md_pos + i, D->theta, s));
            DK(k31_dsp_rope(D->mkb + (size_t)i * B * D->kvw, B, D->kvh, D->kvw, D->md_pos + i, D->theta, s));
            DK(k31_dsp_attn_ex(D->mq + (size_t)i * B * D->qw, D->mkb + (size_t)i * B * D->kvw, D->mvb + (size_t)i * B * D->kvw,
                               rk, rv, B, D->qh, D->kvh, D->md_pos + i, D->matt + (size_t)i * B * D->qw, s));
        }
        DK(dlin(D, D->matt, D->qw, R, D->qw, y->o, Hh, D->mt, Hh, &y->o_p12));
        DK(comm_allreduce_bf16(E->c, D->mt, (size_t)R * Hh, s));
        DK(k31_add_bf16(D->mh, D->mt, (size_t)R * Hh, D->mh, s));
        DK(k31_rmsnorm(D->mh, y->post_norm, R, Hh, D->eps, D->mx, s));
        DK(dlin(D, D->mx, Hh, R, Hh, y->gate, D->ffw, D->mg, D->ffw, &y->gate_p12));
        DK(dlin(D, D->mx, Hh, R, Hh, y->up, D->ffw, D->mu, D->ffw, &y->up_p12));
        DK(k31_dsp_silu_mul(D->mg, D->mu, R, D->ffw, D->ma, s));
        DK(dlin(D, D->ma, D->ffw, R, D->ffw, y->down, Hh, D->mt, Hh, &y->down_p12));
        DK(comm_allreduce_bf16(E->c, D->mt, (size_t)R * Hh, s));
        DK(k31_add_bf16(D->mh, D->mt, (size_t)R * Hh, D->mh, s));
    }
    DK(k31_rmsnorm(D->mh, D->norm, R, Hh, D->eps, D->mhn, s));
    DK(dhead(D, D->mhn, R, D->mlogits, D->mlogits_h0, D->mlogits_h1));
    for (int k = 0; k < B; k++) {      // slot k of every lane: its Markov key, one exchange, the picks, the confidences
        for (int i = 0; i < c; i++) {
            if (D->w2_p12.data)
                DK(k31_dsp_markov_key_p12(D->mlogits + (size_t)(i * B + k) * V, V, D->rank * V, &D->w2_p12, D->w1,
                                          D->mtok + k * c + i, D->mkey + i, D->d_msamp + i, D->md_pos + i, k,
                                          D->mqlog + (size_t)(i * B + k) * V, s));
            else
                DK(k31_dsp_markov_key(D->mlogits + (size_t)(i * B + k) * V, V, D->rank * V, D->w2, D->w1,
                                      D->mtok + k * c + i, D->mkey + i, D->d_msamp + i, D->md_pos + i, k,
                                      D->mqlog + (size_t)(i * B + k) * V, s));
        }
        DK(comm_allgather(E->c, D->mkey, D->mkeys, (size_t)8 * c, s));
        DK(hk_argmax_pick(D->mkeys, c, D->world, D->mtok + (k + 1) * c, s));
        for (int i = 0; i < c; i++)
            DK(k31_dsp_conf(D->mhn + (size_t)(i * B + k) * Hh, D->w1, D->mtok + k * c + i, D->cw, D->cb, D->mconf + i * B + k, s));
    }
    DU(cudaMemcpyAsync(D->h_mtok, D->mtok, (size_t)(B + 1) * c * 4, cudaMemcpyDeviceToHost, s));
    DU(cudaMemcpyAsync(D->h_mconf, D->mconf, (size_t)R * 4, cudaMemcpyDeviceToHost, s));
    DU(cudaMemcpyAsync(D->h_mqlog, D->mqlog, (size_t)R * V * 4, cudaMemcpyDeviceToHost, s));
    return 0;
}
int dsp_draft_mb(k31_dsp* D, int c, const void* const* dev, const int* ctx, const int32_t* anchors, int32_t* drafts, float* conf) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    if (c < 1 || c > K31_MB_MAX) { fprintf(stderr, "[rank %d] dspark: batched draft of %d lanes\n", D->rank, c); return -1; }
    for (int i = 0; i < c; i++) if (!dev[i]) { fprintf(stderr, "[rank %d] dspark: batched draft: lane %d has no window\n", D->rank, i); return -1; }
    if (mb_alloc(D)) return -1;
    for (int i = 0; i < c; i++) {
        const int32_t anc = anchors[i] < 0 ? 163605 : anchors[i];
        D->h_mids[i * DSP_B] = anc; for (int k = 1; k < DSP_B; k++) D->h_mids[i * DSP_B + k] = D->mask_id;
        D->h_mpos[i] = ctx[i]; D->h_manc[i] = anc;
    }
    DK(draft_enqueue_mb(D, c, dev));      // plain launches (more than 16 rows: the GEMMs are cuBLAS)
    DU(k31_sync(s));
    if (E->c->roce) {
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] dspark: RoCE collectives failed: %s\n", D->rank, msg); return -1; }
    }
    for (int i = 0; i < c; i++) for (int k = 0; k < DSP_B; k++) {
        drafts[i * DSP_B + k] = D->h_mtok[(k + 1) * c + i]; conf[i * DSP_B + k] = D->h_mconf[i * DSP_B + k];
    }
    return 0;
}

// ---- batched decode
int dsp_bind(k31_dsp* D, const void* dev, int ctx) {
    const size_t b = (size_t)K31_DSP_WIN * D->kvh * K31_DSP_HD * 2;
    char* o = (char*)dev;
    for (int l = 0; l < D->NL; l++) {
        if (dev) { D->L[l].rk = (BF16*)o; o += b; D->L[l].rv = (BF16*)o; o += b; }
        else { D->L[l].rk = D->own_rk[l]; D->L[l].rv = D->own_rv[l]; }
    }
    D->bound = dev;
    if (dev) D->ctx = ctx;
    return 0;
}
int dsp_mb_commit(k31_dsp* D, int r0, int a) {
    k31_engine* E = D->E;
    if (a < 1 || a > DSP_CH || r0 < 0 || r0 + a > 16) { fprintf(stderr, "[rank %d] dspark: batched commit of %d rows at row %d\n", D->rank, a, r0); return -1; }
    for (int i = 0; i < a; i++)      // the block's kept rows into the window ring at their positions
        DU(cudaMemcpyAsync(D->ring + (size_t)((D->ctx + i) % K31_DSP_WIN) * DSP_FEAT, D->stage + (size_t)(r0 + i) * DSP_FEAT,
                           (size_t)DSP_FEAT * 2, cudaMemcpyDeviceToDevice, E->s));
    return append_rows(D, D->ctx, a);
}

// ------------------------------------------------------------------------------------------------------ a draft
// the device work of a draft (graph-capturable: inputs from the pinned h_ids / h_dpos, outputs to h_tok / h_conf)
static int draft_enqueue(k31_dsp* D, int want_q, int copy_q_host) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    const int B = DSP_B, Hh = K31_H, V = D->vocab_r;
    DU(cudaMemcpyAsync(D->ids, D->h_ids, B * 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->d_pos, D->h_dpos, 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->d_samp, D->h_samp, sizeof(k31_dsp_samp), cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->tok, D->ids, 4, cudaMemcpyDeviceToDevice, s));
    DK(dembed(D, D->ids, B, D->h, D->x));
    DK(comm_allreduce_bf16(E->c, D->h, (size_t)B * Hh, s));
    for (int l = 0; l < D->NL; l++) {
        const dsp_layer* y = &D->L[l];
        DK(k31_rmsnorm(D->h, y->in_norm, B, Hh, D->eps, D->x, s));
        DK(dlin(D, D->x, Hh, B, Hh, y->q, D->qw, D->qr, D->qw, &y->q_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->k, D->kvw, D->kr, D->kvw, &y->k_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->v, D->kvw, D->vb, D->kvw, &y->v_p12));
        DK(k31_rmsnorm(D->qr, y->qn, B * D->qh, K31_DSP_HD, D->eps, D->q, s));
        DK(k31_rmsnorm(D->kr, y->kn, B * D->kvh, K31_DSP_HD, D->eps, D->kb, s));
        DK(k31_dsp_rope(D->q, B, D->qh, D->qw, D->d_pos, D->theta, s));
        DK(k31_dsp_rope(D->kb, B, D->kvh, D->kvw, D->d_pos, D->theta, s));
        DK(k31_dsp_attn_ex(D->q, D->kb, D->vb, y->rk, y->rv, B, D->qh, D->kvh, D->d_pos, D->att, s));
        DK(dlin(D, D->att, D->qw, B, D->qw, y->o, Hh, D->t, Hh, &y->o_p12));
        DK(comm_allreduce_bf16(E->c, D->t, (size_t)B * Hh, s));
        DK(k31_add_bf16(D->h, D->t, (size_t)B * Hh, D->h, s));
        DK(k31_rmsnorm(D->h, y->post_norm, B, Hh, D->eps, D->x, s));
        DK(dlin(D, D->x, Hh, B, Hh, y->gate, D->ffw, D->g, D->ffw, &y->gate_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->up, D->ffw, D->u, D->ffw, &y->up_p12));
        DK(k31_dsp_silu_mul(D->g, D->u, B, D->ffw, D->a, s));
        DK(dlin(D, D->a, D->ffw, B, D->ffw, y->down, Hh, D->t, Hh, &y->down_p12));
        DK(comm_allreduce_bf16(E->c, D->t, (size_t)B * Hh, s));
        DK(k31_add_bf16(D->h, D->t, (size_t)B * Hh, D->h, s));
    }
    DK(k31_rmsnorm(D->h, D->norm, B, Hh, D->eps, D->hn, s));
    DK(dhead(D, D->hn, B, D->logits, D->logits_h0, D->logits_h1));
    for (int k = 0; k < B; k++) {      // greedy (or drawn: dsp_set_sample) with the Markov bias of the previous token, slot by slot
        if (D->w2_p12.data)
            DK(k31_dsp_markov_key_p12(D->logits + (size_t)k * V, V, D->rank * V, &D->w2_p12, D->w1, D->tok + k, D->key,
                                      D->d_samp, D->d_pos, k, want_q ? (D->qlog + (size_t)k * V) : 0, s));
        else
            DK(k31_dsp_markov_key(D->logits + (size_t)k * V, V, D->rank * V, D->w2, D->w1, D->tok + k, D->key, D->d_samp,
                                  D->d_pos, k, want_q ? (D->qlog + (size_t)k * V) : 0, s));
        DK(comm_allgather(E->c, D->key, D->keys, 8, s));
        DK(hk_argmax_pick(D->keys, 1, D->world, D->tok + k + 1, s));
        DK(k31_dsp_conf(D->hn + (size_t)k * Hh, D->w1, D->tok + k, D->cw, D->cb, D->conf + k, s));
    }
    DU(cudaMemcpyAsync(D->h_tok, D->tok, 8 * 4, cudaMemcpyDeviceToHost, s));
    DU(cudaMemcpyAsync(D->h_conf, D->conf, B * 4, cudaMemcpyDeviceToHost, s));
    if (want_q && copy_q_host)
        DU(cudaMemcpyAsync(D->h_qlog, D->qlog, (size_t)B * V * 4, cudaMemcpyDeviceToHost, s));
    return 0;
}
void dsp_set_sample(k31_dsp* D, uint64_t seed, float tinv) { D->h_samp->seed = seed; D->h_samp->tinv = tinv; D->h_samp->pad = 0; }
void dsp_set_target_gumbel(k31_dsp* D, uint64_t seed, float tinv) {
    if (!D || !D->h_samp) return;
    static int on = -1;
    if (on < 0) { const char* e = getenv("K31_DSP_TP2_GUMBEL"); on = !(e && atoi(e) == 0); }
    if (!on || !(tinv > 0.0f)) {
        D->h_samp->seed = 0; D->h_samp->tinv = 0.0f; D->h_samp->pad = 0;
        return;
    }
    D->h_samp->seed = seed;
    D->h_samp->tinv = tinv;
    D->h_samp->pad  = 1;
}
void dsp_set_sample_mb(k31_dsp* D, int b, uint64_t seed, float tinv) {
    if (b < 0 || b >= K31_MB_MAX) return;
    D->h_msamp[b].seed = seed; D->h_msamp[b].tinv = tinv; D->h_msamp[b].pad = 0;
}
const float* dsp_qlog(const k31_dsp* D) { return D->h_qlog; }
const float* dsp_mqlog(const k31_dsp* D) { return D->h_mqlog; }
extern "C" void dsp_set_gpu_qlog(k31_dsp* D, int on) { if (D) D->gpu_q_only = on ? 1 : 0; }
extern "C" const float* dsp_qlog_dev(const k31_dsp* D) { return D ? D->qlog : 0; }
int dsp_draft(k31_dsp* D, int32_t anchor, int32_t* drafts, float* conf) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    if (anchor < 0) anchor = 163605;
    D->h_ids[0] = anchor; for (int i = 1; i < DSP_B; i++) D->h_ids[i] = D->mask_id;
    *D->h_dpos = D->ctx;
    static int gsamp = -1; if (gsamp < 0) { const char* e = getenv("K31_GPU_SAMP"); gsamp = !(e && atoi(e) == 0); }
    const int want_q = (!gsamp || (D->h_samp->tinv > 0.0f && D->h_samp->pad == 0)) ? 1 : 0;
    const int copy_q_host = (want_q && (!gsamp || !D->gpu_q_only)) ? 1 : 0;
    const int qm = !want_q ? 0 : (copy_q_host ? 2 : 1);
    static int dgraph = -1; if (dgraph < 0) dgraph = getenv("K31_DSP_GRAPH") ? atoi(getenv("K31_DSP_GRAPH")) : 1;
    if (E->graph_on && dgraph && D->ndraft >= 1) {      // after one plain run (the kernels' shared-memory attributes are set)
        cudaGraphExec_t* gp = &D->gx[qm];      // the graph holds the window's k / v pointers: one a bound buffer
        if (D->bound) {
            int i = 0;
            while (i < K31_MB_MAX + 1 && D->gx_key[i] && D->gx_key[i] != D->bound) i++;
            if (i == K31_MB_MAX + 1) {
                for (int k = 0; k < K31_MB_MAX + 1; k++) {
                    for (int q = 0; q < 3; q++) { if (D->gx_b[q][k]) cudaGraphExecDestroy(D->gx_b[q][k]); D->gx_b[q][k] = 0; }
                    D->gx_key[k] = 0;
                }
                i = 0;
            }
            D->gx_key[i] = D->bound; gp = &D->gx_b[qm][i];
        }
        if (!*gp) {
            cudaGraph_t g = 0;
            DU(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
            int rc = draft_enqueue(D, want_q, copy_q_host);
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (rc || e != cudaSuccess) { fprintf(stderr, "[rank %d] dspark: draft graph capture failed\n", D->rank); return -1; }
            DU(cudaGraphInstantiate(gp, g, 0));
            cudaGraphDestroy(g);
        }
        DU(cudaGraphLaunch(*gp, s));
    } else {
        DK(draft_enqueue(D, want_q, copy_q_host));
    }
    D->ndraft++;
    DU(k31_sync(s));
    if (E->c->roce) {
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] dspark: RoCE collectives failed: %s\n", D->rank, msg); return -1; }
    }
    for (int k = 0; k < DSP_B; k++) { drafts[k] = D->h_tok[k + 1]; conf[k] = D->h_conf[k]; }
    return 0;
}

static const k31_dsp_cost_model* default_cost_model() {
    static k31_dsp_cost_model fallback;
    static int init = 0;
    if (!init) {
        init = 1;
        dsp_cost_init_profile(&fallback, 8, 0, 0.0f, K31_DSP_Q_X2_ARQ);
    }
    return g_dsp ? &g_dsp->cm : &fallback;
}

const double* dsp_get_cost_table(const k31_dsp* D) {
    return D ? D->cm.cost : default_cost_model()->cost;
}

double dsp_get_draft_ms(const k31_dsp* D) {
    return D ? D->cm.draft_ms : default_cost_model()->draft_ms;
}

int dsp_get_qkind(const k31_dsp* D) {
    return D ? D->cm.qkind : default_cost_model()->qkind;
}

int dsp_record_step(k31_dsp* D, int T, double verify_ms, double draft_ms) {
    if (!D) return 0;
    if (D->rank == 0) dsp_cost_observe_r0(&D->cm, T, verify_ms, draft_ms);
    const long st = ++D->cm.cal_steps;
    if (!D->cm.auto_on) return 0;
    if (st == 8 || st == 16 || (st > 16 && (st % 24) == 0)) {
        if (D->rank == 0) {
            double fc[17], fd = D->cm.draft_ms;
            const int valid = dsp_cost_fit_curve(&D->cm, fc, &fd);
            dsp_cost_pack_u16(fc, fd, valid, D->h_cal_send);
        } else {
            memset(D->h_cal_send, 0, 40);
        }
        cudaStream_t s = D->E->s;
        DU(cudaMemcpyAsync(D->d_cal_send, D->h_cal_send, 40, cudaMemcpyHostToDevice, s));
        DK(comm_allgather(D->E->c, D->d_cal_send, D->d_cal_recv, 40, s));
        DU(cudaMemcpyAsync(D->h_cal_recv, D->d_cal_recv, 40, cudaMemcpyDeviceToHost, s));
        DU(k31_sync(s));
        if (dsp_cost_unpack_u16(&D->cm, D->h_cal_recv) && D->rank == 0) {
            static int clog = -1;
            if (clog < 0) clog = getenv("K31_DSP_COST_LOG") ? atoi(getenv("K31_DSP_COST_LOG")) : 0;
            if (D->cm.cal_syncs == 1 || clog > 0) {
                fprintf(stderr, "[rank 0] dspark cost calibrated (step %ld, sync #%d): draft=%.2f ms | M1=%.1f M4=%.1f M8=%.1f M12=%.1f M16=%.1f ms\n",
                        st, D->cm.cal_syncs, D->cm.draft_ms,
                        D->cm.cost[1], D->cm.cost[4], D->cm.cost[8], D->cm.cost[12], D->cm.cost[16]);
            }
        }
    }
    return 0;
}

int dsp_choose_k(const float* conf, int kmax, int adapt, double draft_ms) {
    const k31_dsp_cost_model* cm = default_cost_model();
    const double dms = draft_ms > 0.0 ? draft_ms : cm->draft_ms;
    return dsp_choose_k_tab(conf, kmax, adapt, cm->cost, dms);
}

// -------------------------------------------------------------------------------------- SpecTree multi-branch drafting
static int tree_alloc(k31_dsp* D) {
    if (D->tree_ok) return 0;
    const size_t wsb = k31_dsp_beam_ws_bytes(D->vocab_r);
    D->t_ws = dz(wsb ? wsb : 256);
    if (!D->t_ws) return -1;
#define Z(p, n, t) do { D->p = (t*)dz((size_t)(n) * sizeof(t)); if (!D->p) { fprintf(stderr, "[rank %d] dspark: alloc " #p "\n", D->rank); return -1; } } while (0)
    Z(t_shard, K31_DSP_BEAM, k31_dsp_shard_top);
    Z(t_shards, (size_t)K31_DSP_BEAM * D->world, k31_dsp_shard_top);
    Z(d_tcand, K31_DSP_NCAND, k31_dsp_cand);
    for (int k = 0; k < DSP_B; k++) {
        Z(t_prev[k], K31_DSP_BEAM, int32_t);
        Z(t_pnode[k], K31_DSP_BEAM, int32_t);
        Z(t_pcum[k], K31_DSP_BEAM, float);
        Z(t_conf[k], K31_DSP_BEAM, float);
    }
    Z(tqlog, (size_t)K31_DSP_NQSLOT * D->vocab_r, float);
#undef Z
    if (cudaMallocHost((void**)&D->h_tcand, K31_DSP_NCAND * sizeof(k31_dsp_cand)) != cudaSuccess ||
        cudaMallocHost((void**)&D->h_tqlog, (size_t)K31_DSP_NQSLOT * D->vocab_r * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "[rank %d] dspark: tree host buffers failed\n", D->rank);
        return -1;
    }
    D->tree_ok = 1;
    return 0;
}

static int draft_tree_enqueue(k31_dsp* D, int want_q, int copy_q_host) {
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    const int B = DSP_B, Hh = K31_H, V = D->vocab_r;
    DU(cudaMemcpyAsync(D->ids, D->h_ids, B * 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->d_pos, D->h_dpos, 4, cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->d_samp, D->h_samp, sizeof(k31_dsp_samp), cudaMemcpyHostToDevice, s));
    DU(cudaMemcpyAsync(D->t_prev[0], D->ids, 4, cudaMemcpyDeviceToDevice, s));
    DK(dembed(D, D->ids, B, D->h, D->x));
    DK(comm_allreduce_bf16(E->c, D->h, (size_t)B * Hh, s));
    for (int l = 0; l < D->NL; l++) {
        const dsp_layer* y = &D->L[l];
        DK(k31_rmsnorm(D->h, y->in_norm, B, Hh, D->eps, D->x, s));
        DK(dlin(D, D->x, Hh, B, Hh, y->q, D->qw, D->qr, D->qw, &y->q_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->k, D->kvw, D->kr, D->kvw, &y->k_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->v, D->kvw, D->vb, D->kvw, &y->v_p12));
        DK(k31_rmsnorm(D->qr, y->qn, B * D->qh, K31_DSP_HD, D->eps, D->q, s));
        DK(k31_rmsnorm(D->kr, y->kn, B * D->kvh, K31_DSP_HD, D->eps, D->kb, s));
        DK(k31_dsp_rope(D->q, B, D->qh, D->qw, D->d_pos, D->theta, s));
        DK(k31_dsp_rope(D->kb, B, D->kvh, D->kvw, D->d_pos, D->theta, s));
        DK(k31_dsp_attn_ex(D->q, D->kb, D->vb, y->rk, y->rv, B, D->qh, D->kvh, D->d_pos, D->att, s));
        DK(dlin(D, D->att, D->qw, B, D->qw, y->o, Hh, D->t, Hh, &y->o_p12));
        DK(comm_allreduce_bf16(E->c, D->t, (size_t)B * Hh, s));
        DK(k31_add_bf16(D->h, D->t, (size_t)B * Hh, D->h, s));
        DK(k31_rmsnorm(D->h, y->post_norm, B, Hh, D->eps, D->x, s));
        DK(dlin(D, D->x, Hh, B, Hh, y->gate, D->ffw, D->g, D->ffw, &y->gate_p12));
        DK(dlin(D, D->x, Hh, B, Hh, y->up, D->ffw, D->u, D->ffw, &y->up_p12));
        DK(k31_dsp_silu_mul(D->g, D->u, B, D->ffw, D->a, s));
        DK(dlin(D, D->a, D->ffw, B, D->ffw, y->down, Hh, D->t, Hh, &y->down_p12));
        DK(comm_allreduce_bf16(E->c, D->t, (size_t)B * Hh, s));
        DK(k31_add_bf16(D->h, D->t, (size_t)B * Hh, D->h, s));
    }
    DK(k31_rmsnorm(D->h, D->norm, B, Hh, D->eps, D->hn, s));
    DK(dhead(D, D->hn, B, D->logits, D->logits_h0, D->logits_h1));

    int cand_off = 0, q_off = 0;
    for (int k = 0; k < B; k++) {
        const int nb = (k == 0) ? 1 : K31_DSP_BEAM;
        float* qs = want_q ? (D->tqlog + (size_t)q_off * V) : 0;
        DK(k31_dsp_conf_batch(D->hn + (size_t)k * Hh, D->w1, D->t_prev[k], nb, D->cw, D->cb, D->t_conf[k], s));
        if (D->w2_p12.data)
            DK(k31_dsp_markov_beam_p12(D->logits + (size_t)k * V, V, D->rank * V, &D->w2_p12, D->w1, D->t_prev[k], nb,
                                       D->d_samp, D->d_pos, k, qs, D->t_ws, D->t_shard, s));
        else
            DK(k31_dsp_markov_beam(D->logits + (size_t)k * V, V, D->rank * V, D->w2, D->w1, D->t_prev[k], nb,
                                   D->d_samp, D->d_pos, k, qs, D->t_ws, D->t_shard, s));
        DK(comm_allgather(E->c, D->t_shard, D->t_shards, (size_t)nb * sizeof(k31_dsp_shard_top), s));
        const int nxt = (k + 1 < B);
        DK(k31_dsp_beam_pick(D->t_shards, D->world, nb, k, D->d_samp, D->d_pos, D->t_prev[k], D->t_pnode[k], D->t_pcum[k],
                             D->t_conf[k], D->d_tcand, cand_off, nxt ? D->t_prev[k + 1] : 0,
                             nxt ? D->t_pnode[k + 1] : 0, nxt ? D->t_pcum[k + 1] : 0, s));
        cand_off += nb * K31_DSP_TOPK;
        q_off += nb;
    }
    DU(cudaMemcpyAsync(D->h_tcand, D->d_tcand, K31_DSP_NCAND * sizeof(k31_dsp_cand), cudaMemcpyDeviceToHost, s));
    if (want_q && copy_q_host)
        DU(cudaMemcpyAsync(D->h_tqlog, D->tqlog, (size_t)K31_DSP_NQSLOT * V * sizeof(float), cudaMemcpyDeviceToHost, s));
    return 0;
}

void dsp_build_tree_from_cands_tab(int32_t anchor, const k31_dsp_cand* cands, int tmax, int adapt,
                                   const double cost[17], double draft_ms,
                                   const int32_t* copy_toks, int n_copy, k31_spec_tree* out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (tmax < 1) tmax = 1;
    if (tmax > K31_TREE_MAX) tmax = K31_TREE_MAX;
    out->M = 1;
    out->spine_len = 1;
    out->tokens[0] = anchor;
    out->parents[0] = -1;
    out->depth[0] = 0;
    out->par_qslot[0] = -1;
    out->qprob[0] = 1.0f;
    out->cum_prob[0] = 1.0f;
    if (tmax == 1 || !cands) return;

    k31_dsp_cand pool[K31_DSP_NCAND + K31_DSP_BLOCK];
    int np = K31_DSP_NCAND;
    memcpy(pool, cands, K31_DSP_NCAND * sizeof(k31_dsp_cand));

    // Optional prompt-lookup / N-gram suffix branch grafting (T = 0 greedy mode only)
    if (copy_toks && n_copy > 0) {
        const int lim = n_copy < K31_DSP_BLOCK ? n_copy : K31_DSP_BLOCK;
        int cur_p = -1;
        for (int d = 0; d < lim; d++) {
            const int32_t ct = copy_toks[d];
            if (ct < 0) break;
            int match = -1;
            for (int i = 0; i < np; i++) {
                if (pool[i].tok == ct && pool[i].parent_cand == cur_p) { match = i; break; }
            }
            const float pc = (cur_p < 0) ? 1.0f : (pool[cur_p].cum_prob > 0.50f ? pool[cur_p].cum_prob : 0.50f);
            if (match >= 0) {
                const float boost = pc * 0.85f;
                if (boost > pool[match].cum_prob) pool[match].cum_prob = boost;
                cur_p = match;
            } else if (np < K31_DSP_NCAND + K31_DSP_BLOCK) {
                k31_dsp_cand& nc = pool[np];
                nc.tok = ct;
                nc.parent_cand = cur_p;
                nc.depth = d + 1;
                nc.qslot = -1;
                nc.rank_in_par = K31_DSP_TOPK;      // rank 4: independent of Gumbel-top-4 ranks 0..3
                nc.q_prob = 0.0f;
                nc.cum_prob = pc * 0.62f;
                nc.pad = 0.0f;
                cur_p = np++;
            } else {
                break;
            }
        }
    }

    // Best-first subtree selection with sibling-rank prefix invariant (rank j requires rank j-1 under same parent)
    int chosen[K31_DSP_NCAND + K31_DSP_BLOCK];
    memset(chosen, 0, sizeof chosen);
    int picked[K31_TREE_MAX];
    double exp_tok[K31_TREE_MAX + 1];
    exp_tok[1] = 1.0;
    int n_picked = 0;

    auto sib_ready = [&](int idx) -> bool {
        const k31_dsp_cand& c = pool[idx];
        if (c.tok < 0 || c.cum_prob <= 1e-4f) return false;
        if (c.parent_cand >= 0 && !chosen[c.parent_cand]) return false;
        if (c.rank_in_par <= 0 || c.rank_in_par >= K31_DSP_TOPK) return true;
        // Require sibling with rank_in_par - 1 under the same parent to be chosen already
        for (int i = 0; i < np; i++) {
            if (pool[i].parent_cand == c.parent_cand && pool[i].rank_in_par == c.rank_in_par - 1)
                return chosen[i] != 0;
        }
        return true;
    };

    for (int step = 1; step < tmax; step++) {
        int best = -1;
        float bv = 0.0f;
        for (int i = 0; i < np; i++) {
            if (chosen[i] || !sib_ready(i)) continue;
            if (pool[i].cum_prob > bv) { bv = pool[i].cum_prob; best = i; }
        }
        if (best < 0) break;
        chosen[best] = 1;
        picked[n_picked++] = best;
        exp_tok[1 + n_picked] = exp_tok[n_picked] + (double)bv;
    }

    int M_use = 1 + n_picked;
    if (adapt && M_use > 1) {
        k31_dsp_cost_model fb;
        const double* ctab = cost;
        double dms = draft_ms;
        if (!ctab || !(dms > 0.0)) {
            dsp_cost_init_profile(&fb, 8, 0, 0.0f, K31_DSP_Q_X2_ARQ);
            if (!ctab) ctab = fb.cost;
            if (!(dms > 0.0)) dms = fb.draft_ms;
        }
        int best_m = 1;
        double best_rate = 1.0 / (ctab[1] + dms);
        for (int m = 2; m <= M_use; m++) {
            const double rate = exp_tok[m] / (ctab[m] + dms);
            if (rate > best_rate) { best_rate = rate; best_m = m; }
        }
        for (int k = best_m - 1; k < n_picked; k++) chosen[picked[k]] = 0;
        M_use = best_m;
    }
    if (M_use <= 1) return;

    // Topological numbering: primary spine at 0 .. spine_len - 1, then secondary branches in BFS + sibling rank order.
    int placed[K31_DSP_NCAND + K31_DSP_BLOCK];
    int pool_of_out[K31_TREE_MAX];
    memset(placed, 0, sizeof placed);
    pool_of_out[0] = -1;      // root
    int out_n = 1;

    auto find_first_child = [&](int par_pool) -> int {
        int best = -1;
        int best_rk = 999;
        for (int i = 0; i < np; i++) {
            if (!chosen[i] || placed[i] || pool[i].parent_cand != par_pool) continue;
            if (pool[i].rank_in_par < best_rk) { best_rk = pool[i].rank_in_par; best = i; }
        }
        return best;
    };

    // 1. Place primary spine at 0, 1, ..., spine_len - 1
    int cur_pool = -1;
    while (out_n < M_use) {
        const int c = find_first_child(cur_pool);
        if (c < 0) break;
        placed[c] = 1;
        pool_of_out[out_n] = c;
        out->tokens[out_n] = pool[c].tok;
        out->parents[out_n] = out_n - 1;
        out->depth[out_n] = pool[c].depth;
        out->par_qslot[out_n] = -1;
        out->qprob[out_n] = pool[c].q_prob;
        out->cum_prob[out_n] = pool[c].cum_prob;
        if (pool[c].qslot >= 0) out->par_qslot[out_n - 1] = pool[c].qslot;
        cur_pool = c;
        out_n++;
    }
    out->spine_len = out_n;

    // 2. Place remaining chosen branches in BFS order over already-placed parents, ascending rank_in_par
    for (int u = 0; u < out_n && out_n < M_use; u++) {
        const int par_pool = pool_of_out[u];
        for (int rk = 0; rk <= K31_DSP_TOPK && out_n < M_use; rk++) {
            for (int i = 0; i < np && out_n < M_use; i++) {
                if (!chosen[i] || placed[i] || pool[i].parent_cand != par_pool || pool[i].rank_in_par != rk) continue;
                placed[i] = 1;
                pool_of_out[out_n] = i;
                out->tokens[out_n] = pool[i].tok;
                out->parents[out_n] = u;
                out->depth[out_n] = pool[i].depth;
                out->par_qslot[out_n] = -1;
                out->qprob[out_n] = pool[i].q_prob;
                out->cum_prob[out_n] = pool[i].cum_prob;
                if (pool[i].qslot >= 0 && out->par_qslot[u] < 0) out->par_qslot[u] = pool[i].qslot;
                out_n++;
            }
        }
    }
    out->M = out_n;
}

void dsp_build_tree_from_cands(int32_t anchor, const k31_dsp_cand* cands, int tmax, int adapt, double draft_ms,
                               const int32_t* copy_toks, int n_copy, k31_spec_tree* out) {
    const k31_dsp_cost_model* cm = default_cost_model();
    dsp_build_tree_from_cands_tab(anchor, cands, tmax, adapt, cm->cost, draft_ms > 0.0 ? draft_ms : cm->draft_ms,
                                  copy_toks, n_copy, out);
}

int dsp_draft_tree(k31_dsp* D, int32_t anchor, int tmax, int adapt, double draft_ms,
                   const int32_t* copy_toks, int n_copy, k31_spec_tree* out) {
    if (!D || !out) return -1;
    if (anchor < 0) anchor = 163605;
    const double dms = draft_ms > 0.0 ? draft_ms : D->cm.draft_ms;
    if (tmax <= 1) {
        dsp_build_tree_from_cands_tab(anchor, 0, 1, adapt, D->cm.cost, dms, 0, 0, out);
        return 0;
    }
    if (tree_alloc(D)) return -1;
    k31_engine* E = D->E;
    cudaStream_t s = E->s;
    D->h_ids[0] = anchor;
    for (int i = 1; i < DSP_B; i++) D->h_ids[i] = D->mask_id;
    *D->h_dpos = D->ctx;
    static int gsamp = -1; if (gsamp < 0) { const char* e = getenv("K31_GPU_SAMP"); gsamp = !(e && atoi(e) == 0); }
    const int want_q = (!gsamp || (D->h_samp->tinv > 0.0f && D->h_samp->pad == 0)) ? 1 : 0;
    const int copy_q_host = (want_q && (!gsamp || !D->gpu_q_only)) ? 1 : 0;
    const int qm = !want_q ? 0 : (copy_q_host ? 2 : 1);
    static int dgraph = -1;
    if (dgraph < 0) dgraph = getenv("K31_DSP_GRAPH") ? atoi(getenv("K31_DSP_GRAPH")) : 1;
    if (E->graph_on && dgraph && D->ntdraft >= 1) {
        cudaGraphExec_t* gp = &D->gx_tree[qm];
        if (D->bound) {
            int i = 0;
            while (i < K31_MB_MAX + 1 && D->gx_tkey[i] && D->gx_tkey[i] != D->bound) i++;
            if (i == K31_MB_MAX + 1) {
                for (int k = 0; k < K31_MB_MAX + 1; k++) {
                    for (int q = 0; q < 3; q++) {
                        if (D->gx_tb[q][k]) cudaGraphExecDestroy(D->gx_tb[q][k]);
                        D->gx_tb[q][k] = 0;
                    }
                    D->gx_tkey[k] = 0;
                }
                i = 0;
            }
            D->gx_tkey[i] = D->bound;
            gp = &D->gx_tb[qm][i];
        }
        if (!*gp) {
            cudaGraph_t g = 0;
            DU(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
            int rc = draft_tree_enqueue(D, want_q, copy_q_host);
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (rc || e != cudaSuccess) { fprintf(stderr, "[rank %d] dspark: tree draft graph capture failed\n", D->rank); return -1; }
            DU(cudaGraphInstantiate(gp, g, 0));
            cudaGraphDestroy(g);
        }
        DU(cudaGraphLaunch(*gp, s));
    } else {
        DK(draft_tree_enqueue(D, want_q, copy_q_host));
    }
    D->ntdraft++;
    DU(k31_sync(s));
    if (E->c->roce) {
        char msg[400];
        if (k31_roce_status(E->c->roce, msg, sizeof msg)) { fprintf(stderr, "[rank %d] dspark: RoCE collectives failed: %s\n", D->rank, msg); return -1; }
    }
    dsp_build_tree_from_cands_tab(anchor, D->h_tcand, tmax, adapt, D->cm.cost, dms,
                                  want_q ? 0 : copy_toks, want_q ? 0 : n_copy, out);
    return 0;
}

int dsp_verify_tree_greedy(const k31_spec_tree* tree, const int32_t* target_next, int32_t* path, int32_t* bonus) {
    if (!tree || !target_next || !path || !bonus || tree->M < 1) return 0;
    int cur = 0, a = 1;
    path[0] = 0;
    for (;;) {
        const int32_t want = target_next[cur];
        int nxt = -1;
        for (int c = cur + 1; c < tree->M; c++) {
            if (tree->parents[c] == cur && tree->tokens[c] == want) { nxt = c; break; }
        }
        if (nxt < 0) break;
        cur = nxt;
        path[a++] = cur;
    }
    *bonus = target_next[cur];
    return a;
}

int dsp_commit_tree(k31_dsp* D, const int32_t* path, int a) {
    if (!D || !path || a < 1) return -1;
    k31_engine* E = D->E;
    if (D->ctx + a > E->pos) {
        fprintf(stderr, "[rank %d] dspark: tree commit %d at %d beyond the engine (%d)\n", D->rank, a, D->ctx, E->pos);
        return -1;
    }
    if (a <= 16) return commit_rows_fast(D, a, path);
    for (int k = 1; k < a; k++) {
        if (path[k] != k) {
            const size_t dst = (size_t)((D->ctx + k) % K31_DSP_WIN) * DSP_FEAT;
            const size_t src = (size_t)((D->ctx + path[k]) % K31_DSP_WIN) * DSP_FEAT;
            DU(cudaMemcpyAsync(D->ring + dst, D->ring + src, (size_t)DSP_FEAT * 2, cudaMemcpyDeviceToDevice, E->s));
        }
    }
    return append_rows(D, D->ctx, a);
}

const float* dsp_tree_qlog(const k31_dsp* D, int qslot) {
    if (!D || !D->h_tqlog || qslot < 0 || qslot >= K31_DSP_NQSLOT) return 0;
    return D->h_tqlog + (size_t)qslot * D->vocab_r;
}
extern "C" const float* dsp_tree_qlog_dev(const k31_dsp* D, int qslot) {
    if (!D || !D->tqlog || qslot < 0 || qslot >= K31_DSP_NQSLOT) return 0;
    return D->tqlog + (size_t)qslot * D->vocab_r;
}

int dsp_draft_at(k31_dsp* D, int ctx_pos, int32_t anchor, int32_t* drafts, float* conf) {
    if (!D || ctx_pos < 1 || ctx_pos > D->ctx) return -1;
    const int saved_ctx = D->ctx;
    D->ctx = ctx_pos;
    const int rc = dsp_draft(D, anchor, drafts, conf);
    D->ctx = saved_ctx;
    return rc;
}
