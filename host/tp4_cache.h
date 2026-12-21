// host/tp4_cache.h: TP4 Hybrid Hot-EXL3 + Dynamic 1.50b ARQ-GTCQ32-ALU7 O_DIRECT NVMe Expert Cache.
// Better-C style matching host/arq.h: plain structs, free functions, zero exceptions/RTTI.
//
// Architecture (GB10 UMA zero-copy overlapped pipeline):
//   - Static hot EXL3 (e.g. K=3) experts live permanently in VRAM (never evicted).
//   - Dynamic 1.50b ARQ-GTCQ32-ALU7 ring buffer lives in 4K-aligned cudaHostAllocMapped memory
//     (same physical LPDDR5X on GB10: O_DIRECT NVMe DMA writes directly into ring slots, GPU TMA
//     reads directly from the same slot with ZERO cudaMemcpy and ZERO promotion copy).
//   - On layer forward:
//       1) Inspect routed experts ridx[M, 16]: split into HITs (hot EXL3 + dyn 1.50b hits) & MISSes.
//       2) If 0 MISSes: single k31_moe_experts_dev call on L->moe (exact slot-order combine!).
//       3) If >0 MISSes:
//            a) Allocate free / LRU-LFU victim ring slots (never evicting active HITs) & launch
//               async 4-thread O_DIRECT pread directly into those slots.
//            b) Concurrently on GPU stream: run k31_moe_experts_dev on HIT slots into y.
//            c) Wait for O_DIRECT pool -> update L->moe table entries -> run k31_moe_experts_dev
//               on MISS slots into y_miss -> y += y_miss. MISSes stay promoted in ring!
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <atomic>
#include <string>
#include <vector>
#include "k31.h"

#define K31_TP4_ALIGN 4096

// Packed 4K-aligned binary layout for one ARQ-GTCQ32-ALU7 (1.500 bpw) expert slice of shape (d, i).
// Order: w1_tr, w3_tr, w2_tr, suh[0..2], svh[0..2], padded to 4096 B for O_DIRECT.
struct tp4_gtcq_layout {
    int d, i;
    size_t tr_bytes;        // (d/16)*(i/16)*48 (identical for w1, w3, w2)
    size_t off_tr[3];       // 0=w1, 1=w3, 2=w2
    size_t off_suh[3];      // 0=w1[d], 1=w3[d], 2=w2[i]
    size_t off_svh[3];      // 0=w1[i], 1=w3[i], 2=w2[d]
    size_t record_bytes;    // aligned up to K31_TP4_ALIGN (1,576,960 B for TP4 d=3584, i=768)
};

tp4_gtcq_layout tp4_make_gtcq_layout(int d, int i);

// Populate a k31_moe_expert struct pointing inside a base pointer (device or mapped-device pointer) of one record.
k31_moe_expert tp4_expert_from_base(const tp4_gtcq_layout& lay, const void* dev_base);

// Persistent multi-threaded O_DIRECT pread pool (default 4 threads -> 5.22 GB/s/node on DGX Spark NVMe).
struct tp4_io_job {
    int fd;
    int64_t file_off;
    void* dst_host;         // must be 4K-aligned when fd is O_DIRECT
    size_t nbytes;          // must be multiple of 4096 when fd is O_DIRECT
};

struct tp4_io_pool {
    int n_threads;
    std::vector<pthread_t> threads;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int stop;
    const tp4_io_job* jobs;
    int n_jobs;
    std::atomic<int> next_job;
    int active_workers;
    int batch_id;
    int batch_err;
    int busy;
};

int tp4_io_pool_init(tp4_io_pool* pool, int n_threads);
void tp4_io_pool_free(tp4_io_pool* pool);
// Submit a batch of jobs asynchronously (jobs array must remain valid until tp4_io_pool_wait returns).
int tp4_io_pool_submit(tp4_io_pool* pool, const tp4_io_job* jobs, int n_jobs);
// Wait for the submitted batch to finish; returns 0 on success or -1 on any I/O error.
int tp4_io_pool_wait(tp4_io_pool* pool);

// Dynamic ring slot metadata for one 1.50b ARQ-GTCQ32 expert slot.
struct tp4_dyn_slot {
    int32_t expert_id;      // -1 if empty
    uint64_t last_step;
    uint64_t admit_step;    // decode_step when this expert entered the slot (min_age guard)
    uint32_t hits;
    uint64_t active_epoch;  // == cur_epoch if currently in-flight as a HIT (must not evict!)
};

// Dynamic cache admission / eviction policy (incorporating Mode A lessons: prefill guard, uniform decay, hysteresis).
struct tp4_cache_policy {
    int      prefill_max_decode_M; // M > this streams misses through stage only; zero decode ring pollution (default 16)
    int      hysteresis_on;        // 1 = score-based admission + hysteresis; 0 = legacy LRU-LFU (auto 1 when n_experts > 64)
    float    decay;                // uniform exponential decay per decode step across all n_experts (default 0.98f)
    float    admit_score;          // min score to evict an occupied slot (default 1.90f)
    uint32_t admit_min_hits;       // min decode hits to evict an occupied slot (default 2)
    float    hyst_ratio;           // in_score >= hyst_ratio * victim_score (default 1.35f)
    uint64_t min_age;              // min decode steps before an admitted slot can be evicted (default 8)
};

struct tp4_layer_stats {
    uint64_t calls;
    uint64_t total_expert_lookups;  // unique expert lookups across calls
    uint64_t hot3_hits;
    uint64_t dyn15_hits;
    uint64_t nvme_misses;
    uint64_t prefill_misses;        // misses served via overflow stage during prefill (M > prefill_max_decode_M)
    uint64_t bypass_stage;          // decode misses streamed via stage without evicting a hotter ring slot
    uint64_t promotions;            // misses admitted into the dynamic ring
    uint64_t evictions;
    uint64_t wasted_evictions;      // evicted slots that had <= 1 hit while resident
    uint64_t nvme_bytes_read;
    double   io_wait_ms;
};

// Per-layer TP4 Hybrid Cache managing:
//   - Static hot EXL3 experts in VRAM (owned by caller, bound into `moe`)
//   - Dynamic 1.50b ARQ-GTCQ32 ring buffer in 4K-aligned mapped memory
//   - Backing O_DIRECT NVMe file containing all cold 1.50b experts (indexed by file_off[e])
struct tp4_layer_cache {
    tp4_gtcq_layout lay;
    int n_experts;
    int exl3_K;             // e.g. 3
    int dyn_cap;            // number of 1.50b experts resident in dynamic ring
    int stage_cap;          // overflow staging slots for large-M prefill bursts
    int max_M;              // max rows supported by internal scratch buffers

    // Backing NVMe file (optional: fd >= 0 if cold experts exist on disk)
    int nvme_fd;
    int owns_fd;
    int o_direct;
    std::vector<int64_t> file_off; // [n_experts], byte offset in nvme_fd (-1 if not on disk)

    // Underlying mixed EXL3 + GTCQ32 MoE layer (always skip=1 so hit/miss masks work!)
    k31_moe_layer moe;

    // Static residency & dynamic ring state
    std::vector<uint8_t> is_hot;        // [n_experts]: 1 = permanent hot EXL3
    std::vector<int32_t> exp_to_slot;   // [n_experts]: >=0 dynamic ring slot, -1 if not in ring
    std::vector<tp4_dyn_slot> slots;    // [dyn_cap]
    std::vector<float> exp_score;       // [n_experts]: exponentially decayed decode routing score
    std::vector<uint32_t> exp_hits;     // [n_experts]: decode hit count since last eviction
    tp4_cache_policy policy;
    uint64_t step_counter;
    uint64_t decode_step;
    uint64_t epoch_counter;

    // 4K-aligned mapped ring + overflow staging memory (host + device pointers)
    uint8_t* h_ring_raw;
    uint8_t* h_ring;        // 4K-aligned host pointer [dyn_cap * record_bytes]
    uint8_t* d_ring;        // GPU device pointer matching h_ring
    size_t   ring_bytes;
    int      ring_registered; // 1 = posix_memalign + cudaHostRegisterMapped, 0 = cudaHostAllocMapped

    uint8_t* h_stage_raw;
    uint8_t* h_stage;       // 4K-aligned host pointer [stage_cap * record_bytes]
    uint8_t* d_stage;       // GPU device pointer matching h_stage
    size_t   stage_bytes;
    int      stage_registered;

    // Reusable pinned host & device scratch for hit/miss routing masks & miss output accumulation
    int32_t* h_ridx;        // [max_M * 16]
    int32_t* h_ridx_hit;    // [max_M * 16]
    int32_t* h_ridx_miss;   // [max_M * 16]
    int32_t* d_ridx_hit;    // [max_M * 16]
    int32_t* d_ridx_miss;   // [max_M * 16]
    float*   d_y_miss;      // [max_M * d]

    std::vector<tp4_io_job> pending_jobs;
    tp4_layer_stats stats;
};

// Initialize a TP4 hybrid layer cache.
//   hot_mats: host array [n_experts * 3] (w1, w2, w3 order, as k31_moe_layer_init); non-null entries are permanent hot EXL3.
//   nvme_path: path to 4K-aligned packed .gtcq file (may be NULL if no cold disk file).
//   expert_file_offs: optional [n_experts] byte offsets in nvme_path (NULL => e * record_bytes for non-hot experts).
//   prewarm_experts / n_prewarm: optional list of cold experts to pre-load into the dynamic ring at init.
int tp4_layer_cache_init(tp4_layer_cache* C, const k31_exl3_mat* hot_mats, int n_experts, int d, int i, int exl3_K,
                         int dyn_cap, int stage_cap, int max_M, const char* nvme_path,
                         const int64_t* expert_file_offs, const int32_t* prewarm_experts, int n_prewarm);
void tp4_layer_cache_free(tp4_layer_cache* C);

// Policy helpers (env overrides read in tp4_default_policy: K31_TP4_HYST, K31_TP4_DECAY, K31_TP4_ADMIT_SCORE,
// K31_TP4_ADMIT_HITS, K31_TP4_HYST_RATIO, K31_TP4_MIN_AGE, K31_TP4_DECODE_MAX_M).
tp4_cache_policy tp4_default_policy(int n_experts);
void tp4_layer_cache_set_policy(tp4_layer_cache* C, const tp4_cache_policy* pol);

// Print aggregate cache telemetry across an array of layer cache pointers (NULL entries skipped).
void tp4_print_summary(const tp4_layer_cache* const* caches, int n_layers, int rank);

// Execute one MoE layer with overlapped O_DIRECT miss streaming + zero-copy dynamic promotion.
//   h_ridx_opt: if non-NULL, caller already has host copy of ridx[M*16] (saves D2H copy + sync!).
int tp4_layer_cache_forward(tp4_layer_cache* C, tp4_io_pool* io_pool, const __nv_bfloat16* lat,
                            const int32_t* d_ridx, const int32_t* h_ridx_opt, const float* d_rw,
                            int M, float* d_y, void* ws, size_t ws_bytes, cudaStream_t stream);

// Helper to write a single packed 1.50b GTCQ32 expert record (w1, w3, w2 packed tiles + 6 fp16 scale vectors) into a buffer.
int tp4_pack_expert_record(const tp4_gtcq_layout& lay, const void* w1_tr, const void* w3_tr, const void* w2_tr,
                           const __half* suh0, const __half* svh0, const __half* suh1, const __half* svh1,
                           const __half* suh2, const __half* svh2, void* dst_record_4k);
