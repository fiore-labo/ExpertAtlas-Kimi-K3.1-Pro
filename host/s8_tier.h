// host/s8_tier.h: TP8 Plan A ("構成 A") Two-Pool Hybrid MoE Runtime over Canonical Slice-8 Local NVMe Cache.
//
// Disjoint Two-Pool Invariant (zero contention between LiveMix and O_DIRECT dynamic ring):
//   - Pool A (top ~520-536 experts/layer by Soft-Pin KL score, ~60% of 896, >95.5% of KL sensitivity):
//       Permanently resident in VRAM inside K31_MOE_FMT_MIX (`l->moe_dev`):
//         * ~120 experts initially MXFP4 (4.25 bpw)
//         * ~400-416 experts initially Warm EXL3-3 (3.005 bpw)
//       Background `livemix` swaps EXL3-3 <-> MXFP4 strictly within Pool A experts present in s<rank>/mx4/L{L:02d}.s8.
//   - Pool B (remaining ~360-376 long-tail experts/layer, ~40% of 896, <4.5% of KL sensitivity):
//       * ~128 experts resident in a 4K-aligned GPU-mapped (`cudaHostAllocMapped`) zero-copy dynamic EXL3-3 ring.
//       * Remaining ~232-248 Cold EXL3-3 experts streamed via 4-thread O_DIRECT NVMe DMA:
//           - Decode (M <= max_decode_M): Mode-A hysteresis ring admission / stage bypass overlapped with GPU HIT compute,
//             with parallel 64-bit hardware CRC32C-pair verification (`s8_verify_x3_record`) on every O_DIRECT read.
//           - Prefill (M > max_decode_M): Double-buffered L+1 layer O_DIRECT prefetch (`pf_buf[0..1]`) + parallel CRC64
//             verification so all 896 experts run natively in `k31_moe_experts_dev16_split` with zero ring pollution.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <atomic>
#include <string>
#include <vector>
#include "k31.h"
#include "s8_store.h"
#include "tp4_cache.h"

struct k31_model;

struct s8_tier_config {
    int base_bits;              // default 3 (EXL3-3 in s<rank>/x3/); 2 selects EXL3-2 in s<rank>/x2/; 1 selects EXL3-1 in s<rank>/x1/ + async x2 pool
    int n_mx4_per_layer;        // default 120 (~13.4% MXFP4 in Pool A; 0 when base_bits<=2; overridden by K31_XMIX or K31_S8_MX4_PER_L)
    int n_warm_per_layer;       // default 328 (or 896 = 100% resident when base_bits<=2; override K31_S8_WARM_PER_L)
    int n_ring_per_layer;       // default 128 (or 0 when base_bits<=2 & 896 warm; override K31_S8_RING_PER_L)
    int stage_cap;              // default 32 shared decode bypass staging slots (override K31_S8_STAGE_CAP)
    int max_decode_M;           // default 16 (M <= this uses Decode hit/miss split; M > this uses Prefill buffer)
    int demand_prefill_M;       // default 256 (max_decode_M < M <= this fetches ONLY routed cold experts per layer, 0 ring touch)
    int io_threads;             // default 4 (TP8) or 8 (TP4) persistent O_DIRECT + parallel CRC64 worker threads
    int verify_runtime_crc;     // default 1 (verify 64-bit CRC32C-pair footer on every runtime O_DIRECT read)
    // Plan B (base_bits == 1): 100% VRAM-resident 1-bit base + static deduplicated 2-bit + global async 2-bit (x2) VRAM pool
    int x2_static_mb;           // net delta MiB for statically-deduplicated 2-bit experts in d_pool_a (override K31_S8_X2_STATIC_MB)
    int x2_budget_mb;           // dynamic evictable 2-bit pool MiB (override K31_S8_X2_BUDGET_MB; 0 = no dynamic pool)
    int x2_promote_per_step;    // default 6 on TP4 / 4 on TP8 (override K31_S8_X2_PROMOTE_PER_STEP)
    int x2_admit_hits;          // default 2 (override K31_S8_X2_ADMIT_HITS)
    int x1_prefill_x2;          // >0 = per-layer on-demand O_DIRECT 2-bit slot cap during M>16 prefill (override K31_S8_X1_PREFILL_X2)
    float x1_prefill_cov;       // default 0.975f: cumulative KL-weighted rw^2 2-bit coverage target per prefill layer (K31_S8_X1_PREFILL_COV)
};

struct s8_io_verify_job {
    int     fd;
    int64_t file_off;
    void*   dst_host;           // 4K-aligned destination
    size_t  nbytes;             // K31_S8_X3_RECORD_B or K31_S8_X2_RECORD_B (4K-aligned)
    int     expect_L;
    int     expect_e;
    int     expect_s;
    int     verify_crc;
    int     base_bits;
};

struct s8_io_span {
    int first;
    int cnt;
};

struct s8_io_pool {
    int n_threads;
    std::vector<pthread_t> threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    int stop;
    const s8_io_verify_job* jobs;
    int n_jobs;
    std::vector<s8_io_span> spans;
    std::vector<uint8_t>    job_ok;
    int n_spans;
    std::atomic<int> next_job;
    int active_workers;
    int batch_id;
    int batch_err;
    int busy;
};

struct s8_layer_stats {
    uint64_t decode_calls;
    uint64_t prefill_calls;
    uint64_t lookups;
    uint64_t pool_a_hits;
    uint64_t ring_hits;
    uint64_t cold_misses;
    uint64_t bypass_stage;
    uint64_t promotions;
    uint64_t evictions;
    uint64_t wasted_evictions;
    uint64_t prefill_fetched;
    uint64_t crc_checked;
    uint64_t nvme_bytes_read;
    double   decode_io_wait_ms;
    double   prefill_io_wait_ms;
};

struct s8_layer_tier {
    int L;
    int slice;
    int n_experts;
    int d, i;

    int x3_fd;                  // O_RDONLY | O_DIRECT fd to s<slice>/{x1,x2,x3}/L{L:02d}.s8
    int x3_o_direct;
    int x2_fd;                  // Plan B (base_bits == 1): O_RDONLY | O_DIRECT fd to s<slice>/x2/L{L:02d}.s8
    int x2_o_direct;
    std::string x3_path;
    std::string x2_path;
    std::string mx4_path;

    // Pool counts for this layer
    int n_mx4;
    int n_warm;
    int n_ring;
    int n_cold_max;             // n_experts - (n_mx4 + n_warm + n_ring)

    // Permanent Pool A device memory (single contiguous cudaMalloc holding n_mx4 MXFP4 + n_warm EXL3-3 payloads)
    uint8_t* d_pool_a;
    size_t   pool_a_bytes;

    // Pool B per-layer 4K-aligned GPU-mapped dynamic EXL3-3 ring
    uint8_t* h_ring_raw;
    uint8_t* h_ring;
    uint8_t* d_ring;
    size_t   ring_bytes;
    int      ring_registered;

    // Per-expert classification & LiveMix offset directory
    std::vector<uint8_t> is_pool_a;     // [n_experts]: 1 = permanent Pool A, 0 = Pool B
    std::vector<uint8_t> init_is_mx4;   // [n_experts]: 1 = initially loaded as MXFP4 in Pool A
    std::vector<int32_t> mx4_slot;      // [n_experts]: slot index in s<slice>/mx4/L{L:02d}.s8 (-1 if absent)
    std::vector<uint8_t> is_static_x2;  // [n_experts] (base_bits==1): 1 = permanently 2-bit in d_pool_a (no 1-bit shadow!)
    std::vector<uint8_t> is_compact_h1; // [n_experts] (TP4 base_bits==1 h==1): 1 = compact Half-1 record sharing SU0/SU1/SV2 from Half-0
    std::vector<size_t>  pool_a_off;    // [n_experts] (base_bits==1): exact byte offset of expert e in d_pool_a
    int                  n_static_x2_l; // static 2-bit count in this layer

    // Dynamic ring state (for Pool B experts: is_pool_a[e] == 0)
    std::vector<int32_t>      exp_to_slot;  // [n_experts]: >=0 ring slot, -1 if cold on NVMe
    std::vector<tp4_dyn_slot> slots;        // [n_ring]
    std::vector<float>        exp_score;    // [n_experts]
    std::vector<uint32_t>     exp_hits;     // [n_experts]
    tp4_cache_policy          policy;
    uint64_t                  step_counter;
    uint64_t                  decode_step;
    uint64_t                  epoch_counter;

    s8_layer_stats stats;
};

struct s8_tier_model {
    std::string    cache_dir;
    int            rank;
    int            world;
    int            n_halves;            // 1 for TP8 (world==8), 2 for TP4 dual-half (world==4: slices 2*rank and 2*rank+1)
    int            slice;               // primary Slice-8 id (rank for TP8, 2*rank for TP4)
    int            slice_h1;            // secondary Slice-8 id (-1 for TP8, 2*rank+1 for TP4)
    int            n_layers_loaded;
    int            total_cold_experts;  // across all loaded MoE layers (0 => 100% VRAM resident!)
    int            max_cold_per_layer;  // max cold experts in any single layer (sizes pf_buf[0..1])
    s8_tier_config cfg;

    s8_io_pool     io;
    s8_layer_tier* layers[K31_LAYERS];     // half 0: layers[1..92], NULL for dense layer 0
    s8_layer_tier* layers_h1[K31_LAYERS];  // half 1 (TP4 only): layers_h1[1..92], NULL when n_halves == 1

    // Shared 4K-aligned GPU-mapped Decode overflow staging buffer [n_halves * stage_cap * xb_rec_b]
    uint8_t* h_stage_raw;
    uint8_t* h_stage;
    uint8_t* d_stage;
    size_t   stage_bytes;
    int      stage_registered;

    // Shared Decode routing & output accumulation scratch (sized for max_decode_M)
    int32_t* h_ridx;
    int32_t* h_ridx_hit;
    int32_t* h_ridx_miss;
    int32_t* d_ridx_hit;
    int32_t* d_ridx_miss;
    float*   d_y_miss;
    float*   d_pf_y_h1;                 // lazy fallback scratch for TP4 prefill when caller passes d_y_h1_opt == NULL
    size_t   pf_y_h1_elems;

    // 16-slot ring of pinned + device scatter buffers (with per-slot completion event) for race-free async table patching!
    #define K31_S8_PATCH_RING 16
    int32_t*        h_patch_ids;
    k31_moe_expert* h_patch_ents;
    int32_t*        d_patch_ids;
    k31_moe_expert* d_patch_ents;
    cudaEvent_t     patch_ev[K31_S8_PATCH_RING];
    uint32_t        patch_ring_pos;

    // Shared Double-Buffered Prefill mapped buffers pf_buf[0..1], each [pf_cap_slots * K31_S8_X3_RECORD_B]
    int         pf_cap_slots;
    uint8_t*    h_pf_raw[2];
    uint8_t*    h_pf[2];
    uint8_t*    d_pf[2];
    size_t      pf_bytes;
    int         pf_registered[2];
    cudaEvent_t pf_done[2];             // GPU event signaled when layer using pf_buf[b] finishes MoE combine

    // Prefill double-buffer in-flight state
    int                         pf_inflight_layer;  // layer L currently being prefetched into pf_buf[L & 1], or -1
    int                         pf_ready_layer;     // layer L already prefetched & CRC-verified in pf_buf[L & 1], or -1
    std::vector<int32_t>        pf_cold_ids[2];     // cold expert ids loaded into pf_buf[b]
    std::vector<s8_io_verify_job> pf_jobs[2];
    uint8_t                     pf_layer_active[K31_LAYERS]; // 1 between prefill_layer_begin and prefill_layer_end
    double                      pf_submit_t0;

    std::vector<s8_io_verify_job> dec_jobs;

    // ---- Plan B (base_bits == 1): 100% VRAM-resident 1-bit base + Static Deduplicated 2-bit + Dynamic 2-bit Pool ----
    int      is_x1_mode;                // 1 when base_bits == 1
    int      has_x2_files;              // 1 when s<slice>/x2/L{01..92}.s8 exist for all owned slices
    int      n_static_x2;               // permanently deduplicated 2-bit experts loaded directly into d_pool_a
    int      x2_async_mode;             // 1 = non-blocking background O_DIRECT + copy_s H2D + 1-step quarantine
    int      x2_cap;                    // total physical permanent 2-bit slots allocated per half in d_x2_pool[h]
    int      x2_resident_cap;           // max simultaneously active + in-flight permanent dynamic 2-bit experts
    int      x2_active;                 // current active + in-flight dynamic 2-bit experts (across permanent + lent slots)
    uint8_t* d_x2_pool[2];              // device [x2_cap * stride_h] per half
    size_t   x2_pool_bytes;             // half-0 bytes
    size_t   x2_pool_bytes_h1;          // half-1 bytes (compact when h1_scale_dedup == 1)
    int      h1_scale_dedup;            // 1 when TP4 Half-1 deduplicates SU0/SU1/SV2 from Half-0
    size_t   dedup_saved_bytes;         // permanent VRAM bytes saved per rank by Half-1 scale deduplication
    int      x2_pf_slot_base;           // virtual slot base for lent Prefill_2bit slots (= x2_cap)
    int      x2_pf_lend_cap;            // max lent Prefill_2bit slots in 1-Pass decode
    int      x2_pf_lent_enabled;        // 1 while Prefill_2bit slots are lent to 1-Pass decode
    int      x2_kv_slot_base;           // virtual slot base for lent Free-KV X2 slabs
    int      x2_kv_max_cap;             // max Free-KV X2 slabs tracked in virtual slot table
    int      x2_tot_slots;              // total virtual slot entries in x2_slots
    int      x2_lent_usable_cap;        // currently usable lent (Prefill_2bit + Free-KV) X2 slots
    std::vector<uint8_t> x2_slot_usable;// [x2_tot_slots]: 1 if virtual slot sid is currently usable
    uint8_t* h_x2_stage_raw;            // 4K-aligned pinned staging [n_halves * x2_stage_slots * K31_S8_X2_RECORD_B]
    uint8_t* h_x2_stage;
    int      h_x2_stage_reg;
    int      x2_stage_slots;
    cudaStream_t x2_copy_s;
    cudaEvent_t  x2_upload_ev;

    struct s8_x2_slot_entry {
        int      layer;
        int      expert;
        uint8_t  used;
        uint8_t  pinned;
        uint8_t  from_init;
        float    priority;
        uint64_t last_step;
        uint64_t promoted_step;
        uint64_t last_pf_epoch;
    };
    struct s8_x2_quarantine {
        int32_t  slot_id;
        uint64_t release_step;
    };
    struct s8_x2_async_job {
        int      layer;
        int      expert;
        int32_t  slot_id;
        float    score;
        size_t   bytes_read;
        int      ok;
    };
    struct s8_x2_cand { int layer, expert; float score; };

    std::vector<s8_x2_slot_entry> x2_slots;     // [x2_cap]
    std::vector<int32_t>          x2_free;      // clean free slot IDs in [0, x2_cap)
    std::vector<int32_t>          x2_dyn_slots; // unpinned slot IDs
    std::vector<s8_x2_quarantine> x2_quar;      // 1-step quarantined slot IDs
    std::vector<int32_t>          x2_exp_slot;  // [K31_LAYERS * K31_E]: -1 = 1-bit, -2 = in-flight 1b->2b, >=0 = 2-bit slot
    std::vector<uint8_t>          x2_resident;  // [K31_LAYERS * K31_E]: 1 = currently committed at 2-bit on GPU, 0 = 1-bit
    std::vector<uint8_t>          x2_in_pend;   // [K31_LAYERS * K31_E]
    std::vector<s8_x2_cand>       x2_pending;
    std::vector<float>            x2_score;     // [K31_LAYERS * K31_E]
    std::vector<float>            x2_w_hit;     // [K31_LAYERS * K31_E] from softpin.bin (1.0f fallback)
    std::vector<uint32_t>         x2_hits;      // [K31_LAYERS * K31_E]
    std::vector<uint32_t>         h_x1_pf_cnt;  // [K31_LAYERS * K31_E] host scratch for prefill lm_cnt harvest

    pthread_t       x2_bg_th;
    int             x2_bg_started;
    int             x2_bg_stop;
    int             x2_bg_busy;
    int             x2_bg_done;
    pthread_mutex_t x2_bg_mu;
    pthread_cond_t  x2_bg_cv;
    std::vector<s8_x2_async_job> x2_jobs;

    uint64_t x2_stat_steps;
    uint64_t x2_pf_epoch;
    uint64_t x2_stat_hits_2b;
    uint64_t x2_stat_hits_1b;
    uint64_t x2_stat_promotes;
    uint64_t x2_stat_evictions;
    uint64_t x2_stat_bytes_read;
    uint64_t x2_stat_crc_ok;
    int      x2_cuda_dev;
    std::string x2_live_state_path;     // fallback /log/arq_bits.bin writer when K31_ARQ_DIR is unset

    // Plan 1 on-demand M>16 prefill 2-bit execution + zero-extra-IO dynamic pool pre-warming
    int             x1_pf_cap;
    uint8_t*        h_x1_pf_raw;
    uint8_t*        h_x1_pf;
    uint8_t*        d_x1_pf;
    size_t          x1_pf_bytes;
    int             x1_pf_reg;
    int             x1_pf_max_M;
    int32_t*        h_x1_pf_ridx;
    float*          h_x1_pf_rw;
    int32_t*        h_x1_patch_ids;     // [4 * K31_E]: slots 0,1 = begin(h0,h1), slots 2,3 = end(h0,h1)
    k31_moe_expert* h_x1_patch_ents;    // [4 * K31_E]
    uint8_t*        h_x1_patch_fmts;    // [4 * K31_E]
    int32_t*        d_x1_patch_ids;     // [4 * K31_E]
    k31_moe_expert* d_x1_patch_ents;    // [4 * K31_E]
    uint8_t*        d_x1_patch_fmts;    // [4 * K31_E]
    std::vector<int32_t>          x1_pf_temp_ids;
    std::vector<s8_io_verify_job> x1_pf_jobs;
    uint64_t        x1_pf_fetched_recs;
    uint64_t        x1_pf_perm_promotes;
    double          x1_pf_io_ms;
};

s8_tier_config s8_tier_default_config(void);

// Load all MoE layers (1..n_layers_hi) of `m` from `<cache_dir>/s<rank>/{x3,mx4}/L{L:02d}.s8` into Pool A VRAM + Pool B
// dynamic mapped ring, verifying 64-bit hardware CRC32C-pair on every loaded record in parallel!
int  s8_tier_model_load(k31_model* m, const char* cache_dir, const s8_tier_config* cfg_opt = nullptr,
                        int n_layers_hi = K31_LAYERS - 1, int n_experts_override = K31_E);
void s8_tier_model_free(k31_model* m);
void s8_tier_model_print_stats(const k31_model* m);

// Query whether expert (L, e) is permanently resident in Pool A VRAM (1 = permanent Pool A, 0 = Pool B ring/NVMe).
int s8_tier_is_pool_a(const s8_tier_model* S, int L, int e);

// Plan B (1/2/3/4-bit) query & step-boundary non-blocking async promotion hooks:
int s8_tier_needs_xlive(const k31_model* m);
int s8_tier_is_x2_resident(const s8_tier_model* S, int L, int e);
int s8_tier_x2_counts(const s8_tier_model* S, int* out_n_x2, int* out_cap_x2,
                      uint64_t* out_hits_1b = nullptr, uint64_t* out_promotes = nullptr);
void s8_tier_set_context_pos(k31_model* m, int kv_pos);
int s8_tier_x1_on_step_end(k31_model* m, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s,
                           const uint16_t* xl_wlog = nullptr, uint32_t accepted_row_mask = 0xFFFFu);
int s8_tier_x1_on_prefill_wave(k31_model* m, uint32_t* d_lm_cnt, int M_rows, cudaStream_t compute_s);
int s8_tier_x1_prefill_layer_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw, int M, cudaStream_t stream);
int s8_tier_x1_prefill_layer_end(k31_model* m, int L, cudaStream_t stream);
int s8_tier_x1_prefill_router_d2h_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw, int M, cudaStream_t stream);
void s8_tier_x1_kv_cache_update(k31_model* m, void* const* mlat_layers, int n_mla,
                                int pool_np, size_t page_bytes,
                                const uint64_t* free_bmap, int nwords, int reset_seq_pred,
                                cudaStream_t stream = nullptr);

// LiveMix query helpers: returns 1 iff expert (L, e) is a permanent Pool A expert AND has an MXFP4 record in s<rank>/mx4,
// and fills exact byte offsets inside `s<rank>/mx4/L{L:02d}.s8` and `s<rank>/x3/L{L:02d}.s8`.
int s8_tier_livemix_info(const s8_tier_model* S, int L, int e,
                         std::string* mx4_file_out, int64_t* mx4_w1_off_out,
                         std::string* x3_file_out, int64_t* x3_rec_off_out);

// Unified MoE execution for layer L:
//   - If M <= cfg.max_decode_M: Decode zero-copy overlapped hit/miss split + Mode-A ring promotion.
//   - If M >  cfg.max_decode_M: Automatically brackets k31_moe_experts_dev with prefill_layer_begin / end if not already active.
int s8_tier_forward(k31_model* m, int L, const __nv_bfloat16* lat,
                    const int32_t* d_ridx, const int32_t* h_ridx_opt, const float* d_rw,
                    int M, float* d_y, void* ws, size_t ws_bytes, cudaStream_t stream,
                    float* d_y_h1_opt = nullptr);

// Double-buffered Prefill Wave hooks (overlap Layer L+1 NVMe O_DIRECT + parallel CRC64 under Layer L GPU MoE + Attention):
int  s8_tier_prefill_wave_begin(k31_model* m, cudaStream_t stream, int M_wave = 0);
int  s8_tier_prefill_layer_begin(k31_model* m, int L, cudaStream_t stream);
int  s8_tier_prefill_layer_end(k31_model* m, int L, cudaStream_t stream);
void s8_tier_prefill_wave_end(k31_model* m);
