// model.h: per-rank TP8 weights of Kimi-K3.1-Pro (BF16 non-experts, EXL3 experts) loaded into device memory.
#pragma once
#define K31_AR_J (2 * K31_LAYERS + 1)
#include "k31.h"
#include "k31_p12.h"
#include "st.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>

#define BF16 __nv_bfloat16

struct k31_tref { void* p; std::string dtype; std::vector<int64_t> shape; };
struct arq_runtime;
struct tp4_layer_cache;
struct tp4_io_pool;
struct s8_tier_model;

// non-expert EXL3 overlay slots (K31_NE=k5|k4): a slot with trellis != 0 replaces the BF16 weight of the same matrix
enum { NQ_Q, NQ_K, NQ_V, NQ_G, NQ_O,          // KDA q/k/v/g [H -> 1536], o [1536 -> H]
       NQ_QB, NQ_MG, NQ_MO,                   // MLA q_b [1536 -> 2304], g [H -> 1536], o [1536 -> H]
       NQ_SG, NQ_SU, NQ_SD,                   // shared experts gate/up [H -> 768], down [768 -> H]
       NQ_LU,                                 // latent up [3584 -> 896]
       NQ_LD,                                 // latent down [H -> 512 (ranks 0-3) / 384 (ranks 4-7)]: 128-aligned split
       NQ_DG, NQ_DU, NQ_DD,                   // layer-0 MLP gate/up [H -> 4224], down [4224 -> H]
       NQ_QA, NQ_KVA,                         // MLA q_a [H -> 1536], kv_a [H -> 576]: never EXL3 (trellis 0); slots for their P12 form (K31_BF16_P12)
       NQ_N };
// Second TP8 half-slice (r1 = 2*rank + 1) held on each rank when world == 4 (dual-half TP4: zero kernel changes).
struct k31_layer_h1 {
    k31_exl3_mat nq[NQ_N];
    int aux_ok;
    // KDA (heads 12..23 of this TP4 rank)
    const BF16 *q, *k, *v, *g, *fb, *b, *o;
    k31_kda_params kda;
    // MLA (heads 12..23 of this TP4 rank)
    const BF16 *qb, *kvb, *mg, *mo;
    // layer-0 dense MLP
    const BF16 *mlp_gate, *mlp_up, *mlp_down;
    // MoE
    const BF16 *router_wb;
    const BF16 *lat_down, *lat_up;
    const BF16 *sh_gate, *sh_up, *sh_down;
    k31_exl3_mat* experts;                             // [896][3], fallback when layer has no native TP4 cache
    k31_moe_layer moe_dev;                             // fallback half-1 EXL3 table (i=384)
};

struct k31_layer {
    k31_exl3_mat nq[NQ_N];
    // DSA indexer of an MLA layer (long context only; full tensors on every rank, BF16; k_norm as fp32 copies)
    const BF16 *ix_wk, *ix_wp, *ix_wq;                 // wk [128,H], weights_proj [32,H], wq_b [4096,1536] (0 when held as ix_wq_p12)
    k31_p12_mat ix_wq_p12;                             // (K31_REM_P12) lossless 12-bit P12 form of wq_b [4096,1536]
    const float *ix_kn_w, *ix_kn_b;                    // k_norm weight / bias [128]
    k31_dsa_params dsa;                                // the same pointers in the form kernels/dsa takes
    int aux_ok, mla_lin_ok;                            // BF16 weights 16-byte aligned: k31_bf16_linear2 usable (KDA f_a/b/f_b, MLA q_a/kv_a)
    int mla, moe;
    const BF16 *in_norm, *post_norm;
    float *weff_attn, *weff_mlp;                       // fp32(res_norm.weight) * fp32(res_proj.weight), [H]
    k31_exl3_mat lu_all[8];                            // latent up: the output slices of all 8 ranks (index.latup.json), see m->latup_all
    const BF16* lu_bf[8];                              // the same as BF16 slices [896,3584] (index.latup.bf16.json; lu_bf[rank] == lat_up), m->latup_all == 2
    // K31_NE_P12=1: BF16 non-expert matrices held in the lossless 12-bit form (include/k31_p12.h) instead of
    // plain BF16: p12[i].data != 0 for slot i (its BF16 pointer below is then 0), lu_p12[t] for the latent-up slices of
    // all ranks (lu_p12[rank] = p12[NQ_LU]; lu_bf[t] is then 0). fwd.cpp finds them from the slot's nq / lu_all address.
    k31_p12_mat p12[NQ_N];
    k31_p12_mat lu_p12[8];
    // KDA (rank slices)
    const BF16 *q, *k, *v, *g, *fa, *fb, *b, *o;     // [1536,H] x4, fa [128,H], fb [1536,128], b [12,H], o [H,1536]
    k31_kda_params kda;
    // MLA
    const BF16 *qa, *qa_norm, *qb, *kva, *kva_norm, *kvb, *mg, *mo;   // qa [1536,H], qb [2304,1536], kva [576,H], kvb [3072,512], mg [1536,H], mo [H,1536]
    // layer-0 dense MLP
    const BF16 *mlp_gate, *mlp_up, *mlp_down;          // [4224,H] x2, [H,4224]
    // MoE
    const BF16 *router_wb;                             // the rank's router rows [112,H] bf16 (logits in fp32, see fwd.cpp)
    float *router_bias;                                // [896] fp32
    const BF16 *lat_down, *lat_up, *lat_norm;          // [448,H] (BF16 even split; 0 with the EXL3 overlay), [896,3584], [3584]
    const BF16 *sh_gate, *sh_up, *sh_down;             // [768,H] x2, [H,768]
    k31_exl3_mat* experts;                             // [896][3] (w1, w2, w3), host array
    k31_moe_layer moe_dev;                             // device expert table for k31_moe_experts_dev
    // K31_XMIX (tests, host/model.cpp): this rank's experts of the layer come in both forms. moe_dev holds
    // the EXL3 ones, moe_mx the MXFP4 ones (each with the other form's experts absent); mix_d [896] u8 on the device,
    // 1 = an MXFP4 expert. fwd.cpp's moe_dev_run splits the routing by it and adds the two tables' sums.
    int mixed; k31_moe_layer moe_mx; uint8_t* mix_d;
    // TP4 (--world 4): dual-half non-expert slice (h1) + optional native i=768 Hot-EXL3 + 1.50b GTCQ32 O_DIRECT cache
    k31_layer_h1* h1;
    tp4_layer_cache* tp4_cache;
};

struct k31_model {
    int rank, world;
    std::unordered_map<std::string, k31_tref> t;
    std::vector<void*> bufs;
    std::unordered_set<std::string> skipped;           // BF16 weights not loaded (replaced by EXL3 overlays)
    k31_layer L[K31_LAYERS];
    const BF16 *embed, *head, *final_norm;             // embed/head rows [20480,H] of this rank (half 0 in TP4)
    k31_exl3_mat head_q;                               // K31_HEAD=k6: EXL3 head slice [H -> 20480] (trellis != 0)
    // TP4 (--world 4) half-1 embed/head slices and per-rank vocab/latent widths
    int vocab_r;                                       // K31_VOCAB / world (20480 in TP8, 40960 in TP4)
    const BF16 *embed_h1, *head_h1;                    // half-1 [20480,H] slices (NULL in TP8)
    k31_exl3_mat head_q_h1;                            // half-1 EXL3-6 head slice (trellis == 0 in TP8)
    int lat_w_h0[8], lat_w_h1[8];                      // TP4 half-0 and half-1 latent-down widths per rank
    int ne_bits, head_bits;                            // 0 = BF16
    int n_mixed;                                       // K31_XMIX_TWO: layers with both expert forms on this rank as two tables
    int n_mix1;                                        // K31_XMIX: such layers in one table (K31_MOE_FMT_MIX, one call)
    // where the expert forms were read from:
    // the weights root and its EXL3-3 overlay (index.tp<r>.x3.json) and MXFP4 overlay (index.tp<r>.mx4.json) indexes
    std::string root, x3_index, mx_index;
    int ne_p12;                                        // 1: the BF16 non-expert matrices are held as P12 (K31_NE_P12=1 with K31_NE=bf16)
    int bf16_p12;                                      // 1: the matrices that are BF16 with every K31_NE (MLA q_a / kv_a, a BF16 head) are held as P12 (K31_BF16_P12=1)
    int p12_on;                                        // ne_p12 || bf16_p12: fwd.cpp looks for P12 forms
    k31_p12_mat head_p12;                              // the head's P12 form (data != 0; m->head is then 0)
    size_t p12_max_bytes;                              // the largest of them as plain bf16 (the engines' unpack buffer)
    std::unordered_map<std::string, k31_p12_mat> p12t; // the packed matrices by tensor name (device pointers)
    int long_ctx;                                      // DSA indexer weights loaded
    int lat_w[8], lat_off[8];                          // latent rows of every rank and their offsets (448 each, or 512 / 384)
    float* weff_out;
    // every attn_res weight vector as bf16 hi + lo rows for the cached prefill form (k31_attn_res_norm_cached):
    // [2 * K31_AR_J][H]; column j = 2 L (attention of layer L), 2 L + 1 (MLP), 2 * K31_LAYERS (output)
    const BF16* weff_hl;
    // 1: every MoE layer has lu_all (ref/ours/tp8_latup_all.py made index.latup.json): a rank can apply the whole
    // W_up to its own rows, so the sequence-parallel prefill needs no gather of the routed sums or of the up outputs
    // 2: the same with BF16 non-experts (K31_NE=bf16): every MoE layer has lu_bf (tools/latup_bf16.py made
    // index.latup.bf16.json)
    int latup_all;
    size_t bytes;
    arq_runtime* arq;                                  // ARQ v3.2 residual pool & Mode A/B runtime (0 when K31_ARQ_DIR unset)
    tp4_io_pool* tp4_io;                               // shared O_DIRECT I/O thread pool for TP4 GTCQ32 layers (NULL if unused)
    int tp4_n_layers;                                  // number of MoE layers backed by native TP4 tp4_layer_cache
    s8_tier_model* s8;                                 // TP8 Plan A Two-Pool Slice-8 runtime (NULL when K31_S8_CACHE unset)
};

// load ~/expertatlas/kimi31/tp8/index.tp<rank>.even.json (paths relative to root), build the layer views
// long_ctx: also load the replicated DSA indexer weights (index.tp<rank>.dsa.json) for contexts > 2048 tokens
int model_load(k31_model* m, const char* root, int rank, int world, int long_ctx);
void tp4_model_print_stats(const k31_model* m);
void tp4_model_free(k31_model* m);
