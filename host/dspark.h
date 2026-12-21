// dspark.h: the DSpark draft model (Inferact/Kimi-K3.1-Pro-DSpark) inside the engine, TP8 like the target. Main
// session; model definition and offline acceptance:, reference code
// tests/host/dspark_ref.py. Kernels: kernels/dspark/dspark.h.
//
// The drafter's context: per position p, ctx = hidden_norm(fc([aux75 | aux79 | aux83 | aux87 | aux91](p))) with
// aux_L = the target's residual prefix after layer L (k31_aux_hook writes it into a ring of the last 2048 positions);
// every layer keeps k / v of the last 2048 context positions (sliding window). A draft: the block [anchor, mask x 6]
// at positions p .. p + 6 (p = the anchor's position = the context length) through the 5 layers, then the target's LM
// head + the Markov bias, greedy slot by slot: 7 tokens and their confidences.
#pragma once
#include "fwd.h"
#include "dsp_cost.h"
#include "../kernels/dspark/dspark.h"

struct k31_dsp;
// load the drafter (dir: config.json + model.safetensors), this rank's slices; installs k31_aux_hook. 0 on failure.
k31_dsp* dsp_create(k31_engine* E, const char* dir);
// around the prefill of a prompt of len tokens on a fresh engine (eng_reset): begin before eng_forward, end after it
// (gathers the captured rows of the last <= 2048 positions, builds the context k / v)
int dsp_prefill_begin(k31_dsp* D, int len);
int dsp_prefill_end(k31_dsp* D, int len);
// 7 drafts after the anchor token at position = the context length; conf[k] = the confidence head's estimate that
// draft k is accepted given drafts 0 .. k-1 were. Synchronizes the stream.
int dsp_draft(k31_dsp* D, int32_t anchor, int32_t* drafts, float* conf);
// after a target step at the context length: its first a rows (the anchor + a - 1 accepted drafts) join the context
int dsp_commit(k31_dsp* D, int a);
int dsp_ctx_len(const k31_dsp* D);
// positions [p0, len) fed on top of a context of p0 positions (the engine at p0): begin before the
// eng_forward of those rows, end after it. dsp_prefill_begin / end = the same with p0 = 0 on a fresh engine.
int dsp_feed_begin(k31_dsp* D, int p0, int len);
int dsp_feed_end(k31_dsp* D, int p0, int len);
// the same for rows that lie wholly before the next window that is needed (a prefill chunk at least 2048
// rows before the prompt's end or the next saved state): nothing is captured, gathered or appended, the context moves
// to len. The later feeds write every slot of the window that is then needed: the same k / v as feeding these rows.
int dsp_skip_begin(k31_dsp* D, int p0, int len);
int dsp_skip_end(k31_dsp* D, int p0, int len);
// the context's k / v (every layer's window ring) to / from a device buffer of dsp_state_bytes, for the endpoint's
// "prompt - 1" snapshot; load sets the context length to ctx
size_t dsp_state_bytes(const k31_dsp* D);
int dsp_state_save(k31_dsp* D, void* dev);
int dsp_state_load(k31_dsp* D, const void* dev, int ctx);
// the draft length: adapt = 0: kmax; else the k <= kmax that maximizes the expected
// tokens a step (1 + c0 + c0 c1 + .., c = the confidence head's conditional acceptance estimates) per ms of the step
// (verify cost of k + 1 rows + the draft's time; K31_DSP_COST = the costs of T = 1..8 rows in ms)
int dsp_choose_k(const float* conf, int kmax, int adapt, double draft_ms);
// batched decode (fwd.h eng_forward_mb): bind a lane's window k / v in place (dev: its state
// buffer in the dsp_state_save layout, context length ctx; dev = 0: the drafter's own again; dsp_draft then uses one
// graph a buffer); after a batched step, the rows r0 .. r0 + a - 1 of the bound lane's block (the anchor and a - 1
// accepted drafts, captured into the staging by row) join its context.
int dsp_bind(k31_dsp* D, const void* dev, int ctx);
int dsp_mb_commit(k31_dsp* D, int r0, int a);
// the drafts of c lanes (<= K31_MB_MAX) in one forward: lane i's window = dev[i] (a buffer in the
// dsp_state_save layout), its context length ctx[i], its anchor anchors[i]; drafts / conf [c][K31_DSP_BLOCK]. The
// bound window and context (dsp_bind) are not used or changed.
int dsp_draft_mb(k31_dsp* D, int c, const void* const* dev, const int* ctx, const int32_t* anchors, int32_t* drafts, float* conf);
// speculative sampling: the next dsp_draft draws every slot from the
// drafter's softmax(score / T) (tinv = 1 / T; seed = sv_salt(job seed, SV_SALT_DRAFT), host/specsamp.h) instead of the
// argmax; tinv = 0: greedy (the default). dsp_set_sample_mb: the same for lane b (0..c-1) of the next dsp_draft_mb.
// Keeps until set again.
void dsp_set_sample(k31_dsp* D, uint64_t seed, float tinv);
void dsp_set_sample_mb(k31_dsp* D, int b, uint64_t seed, float tinv);
// Proposal-only target-keyed Gumbel ranking for 2-Pass Pass-1 (exact same unsalted (seed, pos, id) Gumbel as sv_choose, no qlog write).
void dsp_set_target_gumbel(k31_dsp* D, uint64_t seed, float tinv);
// after dsp_draft: slot k's scores over this rank's vocabulary slice, fp32 [K31_DSP_BLOCK][K31_VOCAB_R] (row k = the
// distribution draft k was drawn from, before the 1 / T); after dsp_draft_mb: lane b's slot k at row b K31_DSP_BLOCK + k.
// Valid until the next draft of the same kind.
const float* dsp_qlog(const k31_dsp* D);
const float* dsp_mqlog(const k31_dsp* D);

// ---- SpecTree: multi-branch tree drafting & lossless verification (M <= K31_TREE_MAX = 16)
typedef struct {
    int M;                              // total nodes in tree (1 .. 16); node 0 = anchor
    int spine_len;                      // nodes on primary spine 0 .. spine_len - 1 (parents[k] == k - 1)
    int32_t tokens[K31_TREE_MAX];       // tokens[0] = anchor, tokens[1..M-1] = draft tokens
    int32_t parents[K31_TREE_MAX];      // parents[0] = -1, 0 <= parents[m] < m
    int32_t depth[K31_TREE_MAX];        // depth[0] = 0, 1 <= depth[m] <= K31_DSP_BLOCK
    int32_t par_qslot[K31_TREE_MAX];    // qlog slot [0..24] of node u's child distribution (-1 if leaf / copy-only)
    float   qprob[K31_TREE_MAX];        // drafter probability q(tokens[m] | parents[m]) (0 for copy-grafted node)
    float   cum_prob[K31_TREE_MAX];     // estimated cumulative reach probability
} k31_spec_tree;

// Pure host tree builder from GPU beam candidates (also directly unit-testable).
void dsp_build_tree_from_cands_tab(int32_t anchor, const k31_dsp_cand* cands, int tmax, int adapt,
                                   const double cost[17], double draft_ms,
                                   const int32_t* copy_toks, int n_copy, k31_spec_tree* out);
void dsp_build_tree_from_cands(int32_t anchor, const k31_dsp_cand* cands, int tmax, int adapt, double draft_ms,
                               const int32_t* copy_toks, int n_copy, k31_spec_tree* out);
// Run DSpark 5-layer block forward + 4-beam x 7-depth Markov expansion (1 CUDA graph) and construct optimal M-node tree.
// Pass draft_ms <= 0.0 to use D's topology-calibrated / auto-calibrated draft_ms automatically.
int dsp_draft_tree(k31_dsp* D, int32_t anchor, int tmax, int adapt, double draft_ms,
                   const int32_t* copy_toks, int n_copy, k31_spec_tree* out);
// Exact greedy (T = 0) tree verification: target_next[0..M-1] are the target's greedy predictions at each tree node.
// Fills accepted node indices path[0..a-1] (path[0] = 0), sets *bonus = target_next[path[a-1]], and returns a (1 <= a <= 8).
int dsp_verify_tree_greedy(const k31_spec_tree* tree, const int32_t* target_next, int32_t* path, int32_t* bonus);
// Compact DSpark aux ring along accepted path[0..a-1] and commit `a` context positions into DSpark's KV window.
int dsp_commit_tree(k31_dsp* D, const int32_t* path, int a);
// Draft score slice [K31_VOCAB_R] for parent distribution qslot in [0, K31_DSP_NQSLOT) (valid when dsp_set_sample tinv > 0).
const float* dsp_tree_qlog(const k31_dsp* D, int qslot);
// Synchronized cost table accessors & lockstep Rank-0 -> all-ranks periodic auto-calibration hook.
const double* dsp_get_cost_table(const k31_dsp* D);
double dsp_get_draft_ms(const k31_dsp* D);
int dsp_get_qkind(const k31_dsp* D);
int dsp_record_step(k31_dsp* D, int T, double verify_ms, double draft_ms);
