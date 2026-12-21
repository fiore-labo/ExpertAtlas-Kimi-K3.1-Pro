// dspark.h: kernels of the DSpark draft model (Inferact/Kimi-K3.1-Pro-DSpark).
// The drafter runs TP8 like the target: a rank owns 12 of the 96 query heads, 2 of the 16 KV
// heads (query head h uses KV head h / 6: a rank's queries use only its own KV heads), 1/8 of the MLP and of the
// vocabulary (the target's head slice). Head dim 64. Every position / count comes from device memory, nothing syncs,
// grids do not depend on the context: all calls are graph-capturable.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define K31_DSP_HD     64          // head dim
#define K31_DSP_QH     12          // query heads a rank
#define K31_DSP_KVH    2           // KV heads a rank
#define K31_DSP_WIN    2048        // sliding window = ring of positions
#define K31_DSP_BLOCK  7           // draft block (slot 0 = anchor)
#define K31_DSP_BEAM   4           // active parent branches per depth in SpecTree drafting
#define K31_DSP_TOPK   4           // top-K children extracted per parent branch
#define K31_DSP_NCAND  100         // 4 (depth 1) + 6 * 16 (depths 2..7) candidate tree nodes
#define K31_DSP_NQSLOT 25          // 1 (depth 0) + 6 * 4 (depths 1..6) parent distributions

// RoPE as Qwen3 (rotate_half, theta, positions absolute) in place on x [rows][nh][64] (row stride ld elements): row r is
// at position *d_pos + r. cos / sin of the fp32 angle rounded to bf16, products and sum as torch does in bf16.
int k31_dsp_rope(__nv_bfloat16* x, int rows, int nh, int ld, const int* d_pos, float theta, cudaStream_t s);
// Attention of the block (BS = rows <= 7 query slots, slot q at position p + q, p = *d_pos): every rank-local query head
// h (12) attends the ring positions j with max(0, p + q - WIN + 1) <= j <= p - 1 (ring slot j % WIN of KV head h / 6)
// and the block slots 0 .. q (kb / vb). q [BS][12][64], kb / vb [BS][2][64] (q / k normed and roped), rings
// [WIN][2][64]; out [BS][12 x 64]. Scale 1 / 8, fp32 softmax.
int k31_dsp_attn(const __nv_bfloat16* q, const __nv_bfloat16* kb, const __nv_bfloat16* vb, const __nv_bfloat16* ring_k,
                 const __nv_bfloat16* ring_v, int BS, const int* d_pos, __nv_bfloat16* out, cudaStream_t s);
int k31_dsp_attn_ex(const __nv_bfloat16* q, const __nv_bfloat16* kb, const __nv_bfloat16* vb, const __nv_bfloat16* ring_k,
                    const __nv_bfloat16* ring_v, int BS, int qh, int kvh, const int* d_pos, __nv_bfloat16* out, cudaStream_t s);
// ring_k / ring_v [(pos + r) % WIN] = k / v row r for r < *d_count (<= rows), pos = *d_pos; rows [r][kvh][64].
int k31_dsp_kv_store(const __nv_bfloat16* k, const __nv_bfloat16* v, int rows, const int* d_count, const int* d_pos,
                     __nv_bfloat16* ring_k, __nv_bfloat16* ring_v, cudaStream_t s);
int k31_dsp_kv_store_ex(const __nv_bfloat16* k, const __nv_bfloat16* v, int rows, int kvh, const int* d_count, const int* d_pos,
                        __nv_bfloat16* ring_k, __nv_bfloat16* ring_v, cudaStream_t s);
int k31_dsp_concat_cols_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, int M, int w0, int w1,
                             __nv_bfloat16* out, cudaStream_t s);
// out [M][n] = bf16(silu(g) * u) on bf16 values (g, u [M][n], torch's order: silu rounded to bf16, then the product)
int k31_dsp_silu_mul(const __nv_bfloat16* g, const __nv_bfloat16* u, int M, int n, __nv_bfloat16* out, cudaStream_t s);
// Markov step of one block slot: logits (bf16 [nv], this rank's vocabulary slice starting at id0) + the low-rank bias
// W2_slice [nv][512]. W1[*d_prev] (W1 the whole [163840][512] table; bias rounded to bf16 as torch's matmul output),
// summed in fp32 = the score -> *key = the greedy key of hk_argmax_key (all-gather + hk_argmax_pick give the global token).
// d_samp (device; 0 = greedy): tinv > 0 makes the key that of score * tinv +
// Gumbel(seed, position, id) with position = *d_pos + slot + 1 (the slot's token) and the hash of host/specsamp.h
// sv_hash (seed salted with SV_SALT_DRAFT on the host), so the global pick is a draw from softmax(score / T) over the
// whole vocabulary. score (optional, fp32 [nv]): every id's score, for the verification's q.
typedef struct { unsigned long long seed; float tinv; int pad; } k31_dsp_samp;
int k31_dsp_markov_key(const __nv_bfloat16* logits, int nv, int id0, const __nv_bfloat16* W2, const __nv_bfloat16* W1,
                       const int32_t* d_prev, unsigned long long* key, const k31_dsp_samp* d_samp, const int* d_pos, int slot,
                       float* score, cudaStream_t s);
// confidence of a slot: *out = sigmoid(bf16(w . [h ; W1[*d_prev]] + b)) (h [7168], w [7680], b [1]).
int k31_dsp_conf(const __nv_bfloat16* h, const __nv_bfloat16* W1, const int32_t* d_prev, const __nv_bfloat16* w,
                 const __nv_bfloat16* b, float* out, cudaStream_t s);
// aux capture of the target: rows src [n][7168] are the step's rows r0 .. r0 + n - 1 (row r at position *d_pos + r) of the
// residual prefix after an aux layer -> ring [pos % WIN][5][7168] at slot j, for positions >= *d_lo only. mine = 0: the
// rows are written only when *d_allw != 0 (prefill: one writer a position, the ranks' rings are summed afterwards).
int k31_dsp_aux_copy(const __nv_bfloat16* src, int n, int r0, int j, const int* d_pos, const int* d_lo, const int* d_allw,
                     int mine, __nv_bfloat16* ring, cudaStream_t s);

// ---- SpecTree multi-branch beam-tree drafting (graph-capturable, streams W2 once per depth across nb <= 4 branches)
typedef struct {
    unsigned long long key[K31_DSP_TOPK];   // am_key(sc, global_id) descending (0 = empty)
    float raw_sc[K31_DSP_TOPK];             // raw score (before tinv / Gumbel)
    float lse_max;                          // shard max of raw_sc * (tinv > 0 ? tinv : 1)
    float lse_sum;                          // shard sum of exp(raw_sc * scale - lse_max)
    float pad[2];                           // 64 bytes
} k31_dsp_shard_top;

typedef struct {
    int32_t tok;                            // token id (-1 = inactive)
    int32_t parent_cand;                    // -1 = root (anchor), else index in [0, K31_DSP_NCAND)
    int32_t depth;                          // 1 .. K31_DSP_BLOCK
    int32_t qslot;                          // parent distribution index in [0, K31_DSP_NQSLOT)
    int32_t rank_in_par;                    // 0 .. K31_DSP_TOPK - 1 (Gumbel / greedy rank under parent)
    float   q_prob;                         // exact global softmax(raw_sc * scale)[tok]
    float   cum_prob;                       // estimated reach & acceptance probability from root
    float   pad;                            // 32 bytes
} k31_dsp_cand;

size_t k31_dsp_beam_ws_bytes(int nv);
int k31_dsp_conf_batch(const __nv_bfloat16* h, const __nv_bfloat16* W1, const int32_t* d_prev, int nb,
                       const __nv_bfloat16* w, const __nv_bfloat16* b, float* out, cudaStream_t s);
int k31_dsp_markov_beam(const __nv_bfloat16* logits, int nv, int id0, const __nv_bfloat16* W2, const __nv_bfloat16* W1,
                        const int32_t* d_prev, int nb, const k31_dsp_samp* d_samp, const int* d_pos, int slot,
                        float* qscore_out, void* ws, k31_dsp_shard_top* out_shard, cudaStream_t s);
int k31_dsp_beam_pick(const k31_dsp_shard_top* gathered, int world, int nb, int slot, const k31_dsp_samp* d_samp,
                      const int* d_pos, const int32_t* d_prev, const int32_t* d_pnode, const float* d_pcum, const float* d_conf,
                      k31_dsp_cand* d_tcand, int cand_off, int32_t* d_next_prev, int32_t* d_next_pnode,
                      float* d_next_pcum, cudaStream_t s);

#ifdef __cplusplus
}
#endif
