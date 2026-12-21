// host/arq.h: ARQ (Atlas Residual Quantization) v3.2 host-side residual pool, slot allocator,
// rtab manager, partial block loader, and commit-point state machine for Kimi-K3.1-Pro (engine-arq).
// Better-C rules: plain structs, free functions, no templates/classes-with-methods/exceptions/RTTI.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <string>
#include <vector>
#include <unordered_map>
#include "k31.h"

#ifndef K31_ARQ_RC_NONE
#define K31_ARQ_RC_NONE     0
#define K31_ARQ_RC_TRELLIS  1
#define K31_ARQ_RC_SIGN     2
#define K31_ARQ_RC_PAIR_TCQ 4
#endif

// Kimi-K3.1-Pro TP8 slice geometry:
//   1.00 bpw (trellis/sign): w1/w3 57,344 B (14,336 u32), w2 6,144 B (1,536 u32)
//   1.25 bpw (pair_tcq):     w1/w3 71,680 B (17,920 u32), w2 7,680 B (1,920 u32)
#define K31_ARQ_GU_BLOCKS_SLICE 3
#define K31_ARQ_DN_BLOCKS_SLICE 28
#define K31_ARQ_GU_SLOT_WORDS   14336
#define K31_ARQ_DN_SLOT_WORDS   1536
#define K31_ARQ_GU_KGROUPS      28      // 3584 / 128
#define K31_ARQ_DN_KGROUPS      3       //  384 / 128

static inline int arq_gu_slot_words(int rc) {
    return (rc == K31_ARQ_RC_PAIR_TCQ) ? (K31_ARQ_GU_SLOT_WORDS * 5 / 4) : K31_ARQ_GU_SLOT_WORDS;
}
static inline int arq_dn_slot_words(int rc) {
    return (rc == K31_ARQ_RC_PAIR_TCQ) ? (K31_ARQ_DN_SLOT_WORDS * 5 / 4) : K31_ARQ_DN_SLOT_WORDS;
}

// Error / refusal codes for ARQ transitions
enum {
    K31_ARQ_OK = 0,
    K31_ARQ_E_ARG = 1,
    K31_ARQ_E_STATE = 2,
    K31_ARQ_E_CAP = 3,
    K31_ARQ_E_BASE = 4,
    K31_ARQ_E_IO = 5,
    K31_ARQ_E_HASH = 6,
    K31_ARQ_E_CUDA = 7,
    K31_ARQ_E_FATAL_RESTART = 8, // dropCaches or post-commit failure -> must exit(70) & restart from persisted plan
};

// Fixed-capacity slot allocator (freelist) for GU or D residual pool.
struct arq_slot_pool {
    int cap;
    int used;
    std::vector<int32_t> free_stack;
    std::vector<uint8_t> in_use;
};

int arq_slot_pool_init(arq_slot_pool* p, int cap);
int arq_slot_alloc(arq_slot_pool* p, int32_t* out_slot);
int arq_slot_free(arq_slot_pool* p, int32_t slot);
int arq_slot_free_count(const arq_slot_pool* p);

// Per-unit identifier within one TP8 slice (or one slice of a Pendant).
// kind: 0 = w1/w3 pair (uses 2 GU slots: proj 0=w1 and proj 1=w3), 1 = w2 (uses 1 D slot: proj 2=w2).
struct arq_unit_key {
    int layer;      // 1..92
    int expert;     // 0..895
    int kind;       // 0 = gu pair, 1 = dn
    int block_c;    // 0..2 (local slice block for gu) or 0..27 (for dn)
};

// Host shadow of rtab[3] for all 93 layers of one slice, plus slot pools and staged transaction state.
struct arq_slice_state {
    int rc;                         // K31_ARQ_RC_TRELLIS or K31_ARQ_RC_SIGN
    int gn;                         // 128, 16, or 1
    int nbr_gu;                     // 3
    int nbr_dn;                     // 28
    int gu_scale_stride_h;          // fp16 stride per GU slot (aligned to 8 halfs = 16 B)
    int dn_scale_stride_h;          // fp16 stride per D slot  (aligned to 8 halfs = 16 B)

    arq_slot_pool gu_slots;
    arq_slot_pool dn_slots;

    // Host shadows: rtab_h[L][0]=w1 [E*nbr_gu], [1]=w3 [E*nbr_gu], [2]=w2 [E*nbr_dn]; -1 = no D1
    std::vector<int32_t> rtab_h[K31_LAYERS][3];
    // Device buffers (optional: null in host-only unit tests)
    uint32_t* d_gu_d1;
    __half*   d_gu_d1s;
    uint32_t* d_dn_d1;
    __half*   d_dn_d1s;
    int32_t*  d_rtab[K31_LAYERS][3];

    // Commit-point protocol state (ARQ_Design.md v3.2 §7.1)
    uint64_t gen_active;
    uint64_t gen_max;
    std::string base_digest;
    std::string state_dir;          // rank0 persistence directory (empty in memory-only tests)
};

// Staged transaction (ARQ_Design.md v3.2 §7.1 stages 0..7)
struct arq_tx {
    int active;
    int stage;                      // 0..7
    int committed;                  // 1 once stage 5 fsync(dir) succeeds
    uint64_t gen_new;
    std::string txid;
    std::string target_base_digest;
    std::string target_plan_digest;

    // Newly allocated slots for (new \ old): freed on pre-commit rollback (v3.2 #1)
    std::vector<int32_t> staged_gu_slots;
    std::vector<int32_t> staged_dn_slots;
    // Old slots belonging to (old \ new): freed ONLY in stage 6 after commit
    std::vector<int32_t> retire_gu_slots;
    std::vector<int32_t> retire_dn_slots;

    // Pending rtab updates: (layer, proj, idx, new_slot, old_slot)
    struct rtab_patch {
        int layer;
        int proj;
        int idx;
        int32_t old_slot;
        int32_t new_slot;
    };
    std::vector<rtab_patch> patches;
};

int arq_scale_stride_h(int k_groups, int gn);
int arq_slice_init_host(arq_slice_state* st, int rc, int gn, int cap_gu, int cap_dn,
                        const std::string& base_digest, const std::string& state_dir);
void arq_slice_free_host(arq_slice_state* st);

// Check whether transitioning from current rtab to `target_units` exceeds pool capacity (requires §7.2 2-phase switch).
int arq_needs_two_phase(const arq_slice_state* st, const std::vector<arq_unit_key>& target_units);

// Compute intersection (old ∩ new) for §7.2 phase 1 when two-phase switch is required.
std::vector<arq_unit_key> arq_compute_intersection(const arq_slice_state* st,
                                                   const std::vector<arq_unit_key>& target_units);

// §7.1 Stage 0..2: validate base/capacity, persist gen_max, allocate slots for (new \ old).
int arq_tx_prepare(arq_slice_state* st, arq_tx* tx, const std::string& txid,
                   const std::string& base_digest, const std::string& plan_digest,
                   const std::vector<arq_unit_key>& target_units);

// §7.1 Stage 3: apply rtab patches to host shadow (and GPU if device pointers are allocated).
int arq_tx_apply_rtab(arq_slice_state* st, arq_tx* tx, int sync_device, cudaStream_t stream);

// §7.1 Stage 4: record dropCaches result. Failure returns K31_ARQ_E_FATAL_RESTART (must NOT continue running, v3.2 #1).
int arq_tx_on_drop_caches(arq_slice_state* st, arq_tx* tx, int drop_ok);

// §7.1 Stage 5: commit point (atomic write -> fsync -> rename -> dir fsync on rank0).
int arq_tx_commit_point(arq_slice_state* st, arq_tx* tx, int persist_on_disk);

// §7.1 Stage 6..7: finalize active generation and free ONLY (old \ new) slots.
int arq_tx_finalize(arq_slice_state* st, arq_tx* tx);

// Pre-commit rollback (stages 1, 2, 3, or 5 before commit point): restore old rtab and release staged (new \ old) slots!
// Refuses rollback if tx->committed == 1 (returns K31_ARQ_E_FATAL_RESTART).
int arq_tx_rollback(arq_slice_state* st, arq_tx* tx, int sync_device, cudaStream_t stream);

// Device allocation / binding helpers (compiled with CUDA in engine-arq)
int arq_slice_alloc_device(arq_slice_state* st);
void arq_slice_free_device(arq_slice_state* st);
void arq_fill_layer_desc(const arq_slice_state* st, int layer, k31_arq_layer* out_arq_layer);

// ---- Mode A: Live step-boundary LRU/priority residual cache (no stop, no graph recapture) ------
// Tracks recency/score of active slots so a background reader can prefill D1 into free/evicted
// slots and flip rtab[e * nbr + c] between decode steps while L0 (2-bit) stays resident.
struct arq_cache_entry {
    arq_unit_key key;
    int32_t slot0;              // GU: w1 slot; DN: w2 slot
    int32_t slot1;              // GU: w3 slot; DN: -1
    uint64_t last_step;
    float priority;
    uint8_t pinned;             // 1 = never evict (e.g. high-sensitivity permanent resident)
};

struct arq_live_cache {
    uint64_t step;
    std::vector<arq_cache_entry> entries;
    std::unordered_map<uint64_t, size_t> pos;   // unit_pack_id -> index in entries (O(1) lookup)
};

void arq_live_cache_init(arq_live_cache* c);
void arq_live_cache_touch(arq_live_cache* c, const arq_unit_key& key, float priority);
// Select victim entry (lowest priority, tie-break oldest last_step) of `kind` (0=gu, 1=dn) to evict.
// Returns index in c->entries or -1 if no evictable victim exists.
int arq_live_cache_pick_victim(const arq_live_cache* c, int kind);
// Step-boundary promote (allocating free slot or safely evicting a cold victim first: rtab -> -1 before reuse).
// Returns K31_ARQ_OK and writes allocated slot(s) into out_slot0 / out_slot1 (out_evicted = 1 if a victim was evicted).
int arq_live_cache_promote(arq_slice_state* st, arq_live_cache* c, const arq_unit_key& key, float priority,
                           uint8_t pinned, int32_t* out_slot0, int32_t* out_slot1, int* out_evicted,
                           int* out_evicted_layer = 0);

// ---- Mode B: 2-layer double-buffered on-demand D1 streaming (minimal resident memory) ----------
// Keeps only 2 banks of D1 pool slots (bank = layer & 1): while layer L computes on bank (L & 1),
// the loader streams layer L+1's D1 residuals into bank ((L + 1) & 1) and binds rtab for L+1.
struct arq_stream_ring {
    int cap_gu_per_bank;
    int cap_dn_per_bank;
    int bank_layer[2];          // MoE layer currently staged in bank 0 / 1 (-1 = empty)
    int bank_used_gu[2];
    int bank_used_dn[2];
};

int arq_stream_ring_init(arq_stream_ring* r, int cap_gu_per_bank, int cap_dn_per_bank);
// Begin staging `layer` into bank (layer & 1), resetting that bank's slot bump allocator.
int arq_stream_ring_begin_layer(arq_stream_ring* r, int layer, int* out_bank);
// Allocate a slot in the given bank's partition of the shared pool (GU: 2 slots, DN: 1 slot).
int arq_stream_ring_alloc(arq_stream_ring* r, int bank, int kind, int32_t* out_slot0, int32_t* out_slot1);

// ---- Disk D1/D1S Store & Engine Runtime Integration (K31_ARQ_DIR / K31_ARQ_MODE) ---------------
enum {
    K31_ARQ_MODE_OFF    = 0,
    K31_ARQ_MODE_STATIC = 1,    // fixed plan loaded into GPU pool at startup (CUDA graphs ON)
    K31_ARQ_MODE_CACHE  = 2,    // Mode A: step-boundary LRU/priority cache (CUDA graphs ON)
    K31_ARQ_MODE_STREAM = 3,    // Mode B: 2-layer double-buffered NVMe streaming (minimal VRAM)
};

// File location of one projection's D1 and D1S tensors for (layer, expert, proj in {0:w1, 1:w3, 2:w2}).
struct arq_proj_loc {
    int d1_file;                // index into arq_d1_store::files (-1 = absent)
    int64_t d1_off;             // absolute file byte offset of block 0
    int d1_nb;                  // number of 128-col blocks (3 for w1/w3, 28 for w2)
    int d1s_file;               // index into arq_d1_store::files (-1 = absent)
    int64_t d1s_off;            // absolute file byte offset of block 0 scales
    int d1s_block_bytes;        // bytes per block of scales (k_groups * (128/gn) * 2)
    int r2_file;                // optional Direct R2 (K=2) file index (-1 = absent)
    int64_t r2_off;             // absolute file byte offset of block 0 (2x d1 block size)
    int r2s_file;               // optional Direct R2 scales file index (-1 = absent)
    int64_t r2s_off;            // absolute file byte offset of block 0 scales
};

struct arq_cand { int layer, expert; float score; };

struct arq_exp_slot {
    int layer;
    int expert;
    int32_t u1_base;            // starting 1-bit unit-slot in [0, cap_u1): R2 uses [u1_base, u1_base+1], R1 uses [u1_base]
    uint8_t used;
    uint8_t pinned;
    uint8_t is_k2;              // 1 = 4-bit Direct R2 (2 unit-slots), 0 = 3-bit R1 (1 unit-slot)
    float priority;
    uint64_t last_step;
    uint64_t promoted_step;
    uint64_t last_hit_step;
    uint32_t post_step_hits;
    uint32_t post_row_hits;
};

struct arq_quarantine_item {
    int32_t slot_id;
    uint64_t release_step;
};

struct arq_async_job {
    int layer;
    int expert;
    int32_t slot_id;
    int is_k2;
    int32_t old_r1_slot;        // >=0 when upgrading a resident 3-bit expert directly to 4-bit
    int is_demote;              // 1 when cushion-demoting an evicted 4-bit expert down to 3-bit
    float score;
    size_t bytes_read;
    int ok;
};

struct arq_d1_store {
    std::string root_dir;
    std::vector<std::string> files;
    std::vector<int> fds;
    std::vector<int> fds_direct;
    int n_o_direct_fds;
    std::unordered_map<std::string, int> file_idx;
    // loc[layer][expert * 3 + proj] (proj: 0=w1, 1=w3, 2=w2)
    std::vector<arq_proj_loc> loc[K31_LAYERS];
    int codec;                  // detected or configured K31_ARQ_RC_*
    int gn;                     // detected or configured gn in {128, 16, 1}
    int n_indexed_experts;      // total (layer, expert) pairs with >=1 residual tier indexed
    int n_indexed_r1;           // total (layer, expert) pairs with 1-bit R1 delta indexed
    int n_indexed_r2;           // total (layer, expert) pairs with 2-bit Direct R2 delta indexed
    int is_s8_r1;               // 1 if backed by Slice-8 s<rank>/{r1,k2r1}/L{01..92}.s8 records
    int is_s8_r2;               // 1 if backed by Slice-8 s<rank>/r2/L{01..92}.s8 Direct R2 records
    mutable uint64_t s8_crc_checked; // count of Slice-8 R1/R2 records verified via hardware CRC64
};

int arq_d1_store_open(arq_d1_store* store, const char* dir, int rank, int rc, int gn);
void arq_d1_store_close(arq_d1_store* store);
int arq_d1_store_has_expert(const arq_d1_store* store, int layer, int expert);
int arq_d1_store_has_r2(const arq_d1_store* store, int layer, int expert);
// Read one block (c) of (layer, expert, proj) into host buffers (d1_dst, d1s_dst) via pread + FADV_DONTNEED.
// want_k2 = 0: read R1 (1-bit); want_k2 = 1: read Direct R2 (2-bit, 2x bytes).
int arq_d1_store_read_block(const arq_d1_store* store, int layer, int expert, int proj, int block_c,
                            void* d1_dst, size_t d1_bytes, void* d1s_dst, size_t d1s_bytes, int want_k2 = 0);
// Parse an optional JSON plan file into target units (supports {"units": [[L,e,kind,c],...]} or {"experts": [[L,e],...]}).
int arq_load_plan_file(const char* path, const arq_d1_store* store, std::vector<arq_unit_key>* out_units);

struct k31_model;
struct arq_io_pool;

struct arq_fkv_slot_meta {
    uint8_t  sub_id;            // 0..15 ((layer - 1) & 15 -> MLA triplet sub_id >> 1, half sub_id & 1)
    uint8_t  is_k2;             // 1 = 4-bit Direct R2 pair, 0 = 3-bit R1 singleton
    uint8_t  usable;            // 1 = all backing physical MLA KV pages are currently free
    uint8_t  in_free;           // 1 = currently queued in fkv_sub[sub_id].free_r2 / free_r1
    int32_t  gu_pg0;            // inclusive physical KV page range [gu_pg0, gu_pg1] in M_a / M_b
    int32_t  gu_pg1;
    int32_t  dn_pg0;            // inclusive physical KV page range [dn_pg0, dn_pg1] in M_c
    int32_t  dn_pg1;
    int32_t  min_pg;            // min(gu_pg0, dn_pg0): higher min_pg survives deeper context growth
};

struct arq_fkv_subpool {
    uint32_t* d_gu_d1;
    __half*   d_gu_d1s;
    uint32_t* d_dn_d1;
    __half*   d_dn_d1s;
    int       cap_r2;
    int       cap_r1;
    int       usable_r2;
    int       usable_r1;
    int       res_cap_r2;
    int       res_cap_r1;
    int       active_r2;
    int       active_r1;
    std::vector<int32_t> all_r2_slots;
    std::vector<int32_t> all_r1_slots;
    std::vector<int32_t> free_r2;
    std::vector<int32_t> free_r1;
};

struct arq_runtime {
    k31_model* model;           // owning model (used in 1/2/3/4-bit mode to query s8_tier x2 residency)
    int mode;                   // K31_ARQ_MODE_*
    int rank;
    int world;                  // 8 (TP8) or 4 (TP4 dual-half)
    int n_halves;               // 1 for TP8, 2 for TP4 (slices 2*rank and 2*rank+1)
    int slices[2];              // Slice-8 IDs owned by this rank
    int n_stage_slots;          // concurrent expert staging slots per half
    int n_vram_exp;             // base experts resident in VRAM (<= n_total_elig_exp when s8_tier streams cold experts)
    int cuda_dev;
    int base_bits;              // 2 (EXL3-2 base) or 3 (EXL3-3 base)
    int is_234;                 // 1 when simultaneous 2-bit / 3-bit / 4-bit tiers are active
    int async_mode;             // Mode A: 1 = non-blocking background NVMe/DMA + quarantine (default), 0 = sync
    int slot_mult;              // max units per slot (2 when R2 pool active, 1 otherwise)
    int cap_u1;                 // total 1-bit unit-slots allocated in GPU memory (2 * cap_r2 + cap_r1)
    int cap_r2;                 // physical 4-bit (2-unit pair) slots [0 .. cap_r2 - 1]
    int resident_cap_r2;        // max simultaneously active + in-flight 4-bit experts
    int n_active_r2;            // current active + in-flight 4-bit experts
    int cap_r1;                 // physical 3-bit (1-unit) slots [cap_r2 .. cap_r2 + cap_r1 - 1]
    int resident_cap_r1;        // max simultaneously active + in-flight 3-bit experts
    int n_active_r1;            // current active + in-flight 3-bit experts
    int cap_exp;                // Mode A: total logical slots (cap_r2 + cap_r1)
    int resident_cap_exp;       // Mode A: resident_cap_r2 + resident_cap_r1
    int n_active_exp;           // Mode A: n_active_r2 + n_active_r1
    int promote_per_step;       // Mode A: base experts promoted/upgraded per step boundary
    int max_promote_per_step;   // Mode A: dynamic ceiling for long-prompt waves / slow long-context steps
    int cur_dyn_promote;        // Mode A: active dynamic quota selected for the most recent wave/step
    int dyn_promote_on;         // Mode A: 1 = dynamic prompt-length & step-time scaling enabled (default 1)
    int cur_kv_pos;             // Current KV context position (identical across all TP ranks)
    double last_step_ts_ms;     // Monotonic timestamp of previous decode step (rank-local)
    double ema_step_ms;         // Smoothed decode step interval (ms, excludes idle gaps)
    double ema_io_exp_ms;       // Smoothed 8-thread O_DIRECT worker read+unpack+DMA ms per expert
    int admit_min_hits;         // Mode A: min cumulative hits before evicting a resident (default 2, K31_ARQ_ADMIT_HITS)
    int n_total_elig_exp;       // total eligible MoE experts across enabled layers
    uint8_t layer_mask[K31_LAYERS]; // 1 = layer eligible for ARQ (K in {2,3} & enabled by K31_ARQ_LAYERS)

    arq_d1_store store;
    arq_d1_store store_h1;      // Half 1 store when n_halves == 2 (TP4: slice 2*rank + 1)
    arq_slice_state slice;
    arq_slice_state slice_h1;   // Half 1 slice state when n_halves == 2 (TP4: bound to m->L[L].h1->moe_dev)
    arq_live_cache cache;       // Legacy unit-level Mode A helper
    arq_stream_ring ring;       // Mode B

    // Reusable pinned staging buffer for H2D uploads + pinned rtab patch ring
    uint8_t* h_stage;
    size_t h_stage_bytes;
    size_t exp_stage_bytes;
    uint8_t* h_io_raw;
    size_t h_io_slot_stride;
    arq_io_pool* io_pool;
    int32_t* h_rtab_patch;      // [256 * 34] pinned ring for non-blocking rtab patches on compute_s
    uint32_t patch_ring_pos;
    cudaStream_t copy_s;

    // Mode A O(1) expert-level 3-tier slot tables, 1-step quarantine & routing counters
    std::vector<arq_exp_slot> eslots;           // [cap_exp]: [0..cap_r2-1] R2 pairs, [cap_r2..cap_exp-1] R1 units
    std::vector<int32_t> free_r2_slots;         // clean free 4-bit pair slot IDs in [0, cap_r2)
    std::vector<int32_t> free_r1_slots;         // clean free 3-bit unit slot IDs in [cap_r2, cap_exp)
    std::vector<int32_t> free_exp_slots;        // legacy alias used in single-tier helpers
    std::vector<int32_t> dyn_r2_slots;          // unpinned 4-bit slot IDs
    std::vector<int32_t> dyn_r1_slots;          // unpinned 3-bit slot IDs
    std::vector<int32_t> dyn_exp_slots;         // all unpinned slot IDs
    std::vector<arq_quarantine_item> quarantine;// evicted slots isolated for >= 1 full inference step
    std::vector<int32_t> exp_slot;              // [K31_LAYERS * K31_E]: -1 cold, -2 in-flight from cold, >=0 resident slot
    std::vector<uint8_t> exp_avail;             // [K31_LAYERS * K31_E]: bitmask (1 = has R1, 2 = has R2, 3 = has R1+R2)
    std::vector<uint8_t> exp_upg_inflight;      // [K31_LAYERS * K31_E]: 1 while 3b->4b background upgrade is in flight
    std::vector<uint8_t> in_pending;            // [K31_LAYERS * K31_E]: 1 if queued in pending_cold
    std::vector<uint8_t> in_pending_upg;        // [K31_LAYERS * K31_E]: 1 if queued in pending_upg
    std::vector<arq_cand> pending_cold;
    std::vector<arq_cand> pending_upg;
    std::vector<float> exp_score;               // [K31_LAYERS * K31_E]
    std::vector<uint32_t> exp_hits;             // [K31_LAYERS * K31_E]
    std::vector<uint8_t> exp_resident;          // [K31_LAYERS * K31_E]: 0 = base, 1 = 3-bit, 2 = 4-bit
    std::vector<uint8_t> exp_pinned;            // [K31_LAYERS * K31_E]
    std::vector<uint32_t> h_pf_cnt;             // [K31_LAYERS * K31_E] host scratch for prefill wave lm_cnt harvest

    // Background worker (Mode A async promotion OR Mode B double-buffered prefetcher)
    pthread_t bg_th;
    int bg_started;
    int bg_stop;
    pthread_mutex_t bg_mu;
    pthread_cond_t bg_cv;
    // Mode A async batch state
    int a_bg_busy;
    int a_bg_done;
    cudaEvent_t a_upload_ev;
    std::vector<arq_async_job> a_jobs;
    // Mode B state
    int bg_req_layer;           // next layer requested for background staging (-1 = none)
    int bg_bank_ready[2];       // layer currently staged & uploaded in bank 0 / 1 (-1 = empty)
    int bg_bank_err[2];
    cudaEvent_t bg_ready_ev[2]; // recorded on copy_s when bank b upload finishes
    cudaEvent_t bg_done_ev[2];  // recorded on compute_s when bank b compute finishes
    // Plan ordering per layer for Mode B (which experts to stage into each bank)
    std::vector<int32_t> layer_experts[K31_LAYERS];

    // Telemetry counters
    uint64_t stat_steps;
    uint64_t stat_hits;
    uint64_t stat_hits_r2;
    uint64_t stat_hits_r1;
    uint64_t stat_hits_base;
    uint64_t stat_hits_1b;
    uint64_t stat_pin_hits;
    uint64_t stat_dyn_hits;
    uint64_t stat_misses;
    uint64_t stat_promotes;
    uint64_t stat_upgrades_r2;
    uint64_t stat_demotes_r1;
    uint64_t stat_evictions;
    uint64_t stat_pf_waves;
    uint64_t stat_bytes_read;
    uint64_t stat_ev_0h;
    uint64_t stat_ev_1h;
    uint64_t stat_ev_2_4h;
    uint64_t stat_ev_5ph;
    uint64_t stat_ev_sum_sh;
    uint64_t stat_ev_sum_rh;
    uint64_t stat_ev_sum_life;
    double   stat_ev_in_sc_sum;
    double   stat_ev_vic_sc_sum;
    int      log_every;
    std::string live_state_path; // optional atomic binary snapshot (/log/arq_bits.bin) for Expert Atlas panel

    // TP8 Free-KV ARQ 3/4-bit Overlay (lends unused upper MLA physical KV pages as extra 3/4-bit ARQ slots at 0 MB extra KV VRAM)
    int       fkv_on;
    int       fkv_pool_np;
    size_t    fkv_page_bytes;
    int       fkv_cap_u1_sub;
    int32_t   fkv_slot_base;
    int32_t   fkv_slot_end;
    int       fkv_tot_slots;
    int       fkv_usable_r2;
    int       fkv_usable_r1;
    int       fkv_res_cap_r2;
    int       fkv_res_cap_r1;
    int       fkv_active_r2;
    int       fkv_active_r1;
    uint64_t  stat_fkv_reclaims;
    uint64_t  stat_fkv_d2d_migs;
    __half*   fkv_d_gu_d1s;
    __half*   fkv_d_dn_d1s;
    void*     fkv_mla_ptrs[24];
    arq_fkv_subpool fkv_sub[16];
    std::vector<arq_fkv_slot_meta> fkv_meta;
    std::vector<uint8_t> fkv_page_safe;
};

struct arq_tier_stats {
    int enabled;
    int base_bits;              // 2 or 3
    int is_234;                 // 1 when simultaneous 2/3/4-bit tiers are active
    int n_total_exp;
    int n_r2_exp;
    int cap_r2_exp;
    int n_r1_exp;
    int cap_r1_exp;
    int n_base_exp;
    uint64_t hits_r2;
    uint64_t hits_r1;
    uint64_t hits_base;
    uint64_t promotes;
    uint64_t upgrades;
    uint64_t demotes;
    uint64_t evictions;
    uint64_t bytes_read;
    uint64_t crc64_ok;
};

// Engine lifecycle hooks (no-ops when K31_ARQ_DIR is unset or m->arq == 0)
int arq_model_init(k31_model* m, int rank);
void arq_model_free(k31_model* m);
int arq_needs_xlive(const k31_model* m);
int arq_is_stream_mode(const k31_model* m);
int arq_get_tier_stats(const k31_model* m, arq_tier_stats* out);
int arq_get_expert_bits(const k31_model* m, int layer, int expert);
int arq_expert_holds_residual(const k31_model* m, int layer, int expert);
int arq_evict_expert(k31_model* m, int layer, int expert, cudaStream_t compute_s);
void arq_boost_from_prefill_counts(k31_model* m, const uint32_t* h_cnt_93x896);
void arq_on_cold_seq_reset(k31_model* m);
void arq_on_x2_committed(k31_model* m, int layer, int expert);
void arq_set_context_pos(k31_model* m, int kv_pos);
int arq_schedule_from_prefill(k31_model* m, cudaStream_t compute_s, int M_rows = 2048);
int arq_on_prefill_wave(k31_model* m, uint32_t* d_lm_cnt, int M_rows, int kv_pos, cudaStream_t compute_s);
int arq_pre_step_harvest_and_kick(k31_model* m, cudaStream_t compute_s, int* out_changed);
// Mode B hook: called right before MoE execution on layer L.
int arq_on_layer_begin(k31_model* m, int layer, cudaStream_t compute_s);
// Mode A hook: called at step boundary after k31_sync(compute_s) with xl_log [93][16][16] (and optional fp16 xl_wlog & accepted_row_mask).
int arq_on_step_end(k31_model* m, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s,
                    const uint16_t* xl_wlog = nullptr, uint32_t accepted_row_mask = 0xFFFFu);
// Upload a single ARQ unit (kind 0: w1+w3 block c -> s0,s1; kind 1: w2 block c -> s0) from NVMe to GPU pool.
int arq_upload_unit(arq_runtime* rt, const arq_unit_key& u, int32_t s0, int32_t s1, cudaStream_t s);
// Live plan transition (§7.1/§7.2 commit-point protocol + actual NVMe D1/D1S loading into staged slots).
int arq_apply_live_plan(k31_model* m, const std::vector<arq_unit_key>& target_units,
                        const std::string& txid, cudaStream_t compute_s);
void arq_print_stats(const k31_model* m, int rank);
// TP8 Free-KV ARQ 3/4-bit overlay lifecycle & page-safety hooks
int  arq_free_kv_init(k31_model* m, void* const* mlat_layers, int n_mla, int pool_np, size_t page_bytes, cudaStream_t stream);
void arq_free_kv_cache_update(k31_model* m, void* const* mlat_layers, int n_mla, int pool_np, size_t page_bytes,
                              const uint64_t* free_bmap, int nwords, int reset_seq_pred, cudaStream_t stream);
void arq_free_kv_touch_pages(k31_model* m, const int* pages, int n_pages, cudaStream_t stream);
