// host/tp4_cache.cpp: TP4 Hybrid Hot-EXL3 + Dynamic 1.50b ARQ-GTCQ32-ALU7 O_DIRECT NVMe Expert Cache.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "tp4_cache.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <vector>

static inline size_t tp4_align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static inline double tp4_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

tp4_gtcq_layout tp4_make_gtcq_layout(int d, int i) {
    tp4_gtcq_layout lay;
    memset(&lay, 0, sizeof lay);
    lay.d = d;
    lay.i = i;
    lay.tr_bytes = (size_t)(d / 16) * (size_t)(i / 16) * (size_t)K31_GTCQ32_TILE_BYTES;
    size_t off = 0;
    for (int j = 0; j < 3; j++) {
        lay.off_tr[j] = off;
        off += lay.tr_bytes;
    }
    // 6 fp16 scale vectors: w1(suh[d], svh[i]), w3(suh[d], svh[i]), w2(suh[i], svh[d]); all >= 256B -> 16B aligned
    const size_t su_b[3] = {(size_t)d * 2, (size_t)d * 2, (size_t)i * 2};
    const size_t sv_b[3] = {(size_t)i * 2, (size_t)i * 2, (size_t)d * 2};
    for (int j = 0; j < 3; j++) {
        lay.off_suh[j] = off;
        off += su_b[j];
        lay.off_svh[j] = off;
        off += sv_b[j];
    }
    lay.record_bytes = tp4_align_up(off, K31_TP4_ALIGN);
    return lay;
}

k31_moe_expert tp4_expert_from_base(const tp4_gtcq_layout& lay, const void* dev_base) {
    k31_moe_expert ex;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(dev_base);
    for (int j = 0; j < 3; j++) {
        ex.tr[j]  = reinterpret_cast<const int16_t*>(p + lay.off_tr[j]);
        ex.suh[j] = reinterpret_cast<const __half*>(p + lay.off_suh[j]);
        ex.svh[j] = reinterpret_cast<const __half*>(p + lay.off_svh[j]);
    }
    return ex;
}

int tp4_pack_expert_record(const tp4_gtcq_layout& lay, const void* w1_tr, const void* w3_tr, const void* w2_tr,
                           const __half* suh0, const __half* svh0, const __half* suh1, const __half* svh1,
                           const __half* suh2, const __half* svh2, void* dst_record_4k) {
    if (!w1_tr || !w3_tr || !w2_tr || !suh0 || !svh0 || !suh1 || !svh1 || !suh2 || !svh2 || !dst_record_4k)
        return K31_ERR_ARG;
    uint8_t* p = reinterpret_cast<uint8_t*>(dst_record_4k);
    memset(p, 0, lay.record_bytes);
    memcpy(p + lay.off_tr[0], w1_tr, lay.tr_bytes);
    memcpy(p + lay.off_tr[1], w3_tr, lay.tr_bytes);
    memcpy(p + lay.off_tr[2], w2_tr, lay.tr_bytes);
    memcpy(p + lay.off_suh[0], suh0, (size_t)lay.d * 2);
    memcpy(p + lay.off_svh[0], svh0, (size_t)lay.i * 2);
    memcpy(p + lay.off_suh[1], suh1, (size_t)lay.d * 2);
    memcpy(p + lay.off_svh[1], svh1, (size_t)lay.i * 2);
    memcpy(p + lay.off_suh[2], suh2, (size_t)lay.i * 2);
    memcpy(p + lay.off_svh[2], svh2, (size_t)lay.d * 2);
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ O_DIRECT I/O pool
static int tp4_pread_full(int fd, void* dst, size_t nbytes, int64_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = pread(fd, p + got, nbytes - got, (off_t)(off + (int64_t)got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static void* tp4_io_worker(void* arg) {
    tp4_io_pool* P = reinterpret_cast<tp4_io_pool*>(arg);
    int seen_batch = 0;
    for (;;) {
        pthread_mutex_lock(&P->mu);
        while (!P->stop && P->batch_id == seen_batch) {
            pthread_cond_wait(&P->cv_work, &P->mu);
        }
        if (P->stop) {
            pthread_mutex_unlock(&P->mu);
            break;
        }
        seen_batch = P->batch_id;
        const tp4_io_job* jobs = P->jobs;
        const int n_jobs = P->n_jobs;
        pthread_mutex_unlock(&P->mu);

        int local_err = 0;
        for (;;) {
            int idx = P->next_job.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_jobs) break;
            const tp4_io_job& jb = jobs[idx];
            if (tp4_pread_full(jb.fd, jb.dst_host, jb.nbytes, jb.file_off) != 0) {
                local_err = -1;
            }
        }

        pthread_mutex_lock(&P->mu);
        if (local_err) P->batch_err = local_err;
        P->active_workers--;
        if (P->active_workers == 0) {
            P->busy = 0;
            pthread_cond_signal(&P->cv_done);
        }
        pthread_mutex_unlock(&P->mu);
    }
    return nullptr;
}

int tp4_io_pool_init(tp4_io_pool* pool, int n_threads) {
    if (!pool) return K31_ERR_ARG;
    if (n_threads <= 0) n_threads = 4;
    if (n_threads > 16) n_threads = 16;
    pool->n_threads = n_threads;
    pool->threads.resize((size_t)n_threads);
    pthread_mutex_init(&pool->mu, nullptr);
    pthread_cond_init(&pool->cv_work, nullptr);
    pthread_cond_init(&pool->cv_done, nullptr);
    pool->stop = 0;
    pool->jobs = nullptr;
    pool->n_jobs = 0;
    pool->next_job.store(0);
    pool->active_workers = 0;
    pool->batch_id = 0;
    pool->batch_err = 0;
    pool->busy = 0;
    for (int t = 0; t < n_threads; t++) {
        if (pthread_create(&pool->threads[t], nullptr, tp4_io_worker, pool) != 0) {
            pool->n_threads = t;
            tp4_io_pool_free(pool);
            return K31_ERR_ARG;
        }
    }
    return K31_OK;
}

void tp4_io_pool_free(tp4_io_pool* pool) {
    if (!pool) return;
    if (!pool->threads.empty()) {
        pthread_mutex_lock(&pool->mu);
        pool->stop = 1;
        pthread_cond_broadcast(&pool->cv_work);
        pthread_mutex_unlock(&pool->mu);
        for (int t = 0; t < pool->n_threads; t++) {
            pthread_join(pool->threads[t], nullptr);
        }
        pool->threads.clear();
        pthread_mutex_destroy(&pool->mu);
        pthread_cond_destroy(&pool->cv_work);
        pthread_cond_destroy(&pool->cv_done);
    }
    pool->n_threads = 0;
}

int tp4_io_pool_submit(tp4_io_pool* pool, const tp4_io_job* jobs, int n_jobs) {
    if (!pool || n_jobs < 0) return K31_ERR_ARG;
    if (n_jobs == 0) return K31_OK;
    if (!jobs) return K31_ERR_ARG;
    pthread_mutex_lock(&pool->mu);
    while (pool->busy) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    pool->jobs = jobs;
    pool->n_jobs = n_jobs;
    pool->next_job.store(0, std::memory_order_release);
    pool->active_workers = pool->n_threads;
    pool->batch_err = 0;
    pool->busy = 1;
    pool->batch_id++;
    pthread_cond_broadcast(&pool->cv_work);
    pthread_mutex_unlock(&pool->mu);
    return K31_OK;
}

int tp4_io_pool_wait(tp4_io_pool* pool) {
    if (!pool) return K31_ERR_ARG;
    pthread_mutex_lock(&pool->mu);
    while (pool->busy) {
        pthread_cond_wait(&pool->cv_done, &pool->mu);
    }
    int err = pool->batch_err;
    pthread_mutex_unlock(&pool->mu);
    return err == 0 ? K31_OK : K31_ERR_ARG;
}

// ------------------------------------------------------------------------------------------------ CUDA helpers
static __global__ void tp4_k_add_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

static int tp4_alloc_mapped_4k(size_t bytes, uint8_t** h_raw, uint8_t** h_aligned, uint8_t** d_aligned, int* registered) {
    *h_raw = nullptr; *h_aligned = nullptr; *d_aligned = nullptr; *registered = 0;
    if (bytes == 0) return K31_OK;
    // Prefer cudaHostAllocMapped (pinned + GPU mapped, 4K/64K aligned on Linux/GB10)
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, bytes + K31_TP4_ALIGN, cudaHostAllocMapped) == cudaSuccess) {
        uintptr_t base = (uintptr_t)hp;
        uintptr_t aligned = (base + K31_TP4_ALIGN - 1) & ~(uintptr_t)(K31_TP4_ALIGN - 1);
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, (void*)aligned, 0) == cudaSuccess) {
            *h_raw = (uint8_t*)hp;
            *h_aligned = (uint8_t*)aligned;
            *d_aligned = (uint8_t*)dp;
            *registered = 0;
            memset(*h_aligned, 0, bytes);
            return K31_OK;
        }
        cudaFreeHost(hp);
    }
    // Fallback: posix_memalign(4096) + cudaHostRegisterMapped
    if (posix_memalign(&hp, K31_TP4_ALIGN, bytes) != 0) return K31_ERR_CUDA;
    memset(hp, 0, bytes);
    if (cudaHostRegister(hp, bytes, cudaHostRegisterMapped) != cudaSuccess) {
        free(hp);
        return K31_ERR_CUDA;
    }
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) {
        cudaHostUnregister(hp);
        free(hp);
        return K31_ERR_CUDA;
    }
    *h_raw = (uint8_t*)hp;
    *h_aligned = (uint8_t*)hp;
    *d_aligned = (uint8_t*)dp;
    *registered = 1;
    return K31_OK;
}

static void tp4_free_mapped_4k(uint8_t* h_raw, int registered) {
    if (!h_raw) return;
    if (registered) {
        cudaHostUnregister(h_raw);
        free(h_raw);
    } else {
        cudaFreeHost(h_raw);
    }
}

tp4_cache_policy tp4_default_policy(int n_experts) {
    tp4_cache_policy p;
    p.prefill_max_decode_M = 16;
    p.hysteresis_on = (n_experts > 64) ? 1 : 0;
    p.decay = 0.98f;
    p.admit_score = 1.90f;
    p.admit_min_hits = 2u;
    p.hyst_ratio = 1.35f;
    p.min_age = 8u;
    if (const char* e = getenv("K31_TP4_DECODE_MAX_M")) { int v = atoi(e); if (v >= 0) p.prefill_max_decode_M = v; }
    if (const char* e = getenv("K31_TP4_HYST")) { p.hysteresis_on = atoi(e) > 0 ? 1 : 0; }
    if (const char* e = getenv("K31_TP4_DECAY")) { float v = (float)atof(e); if (v > 0.0f && v <= 1.0f) p.decay = v; }
    if (const char* e = getenv("K31_TP4_ADMIT_SCORE")) { float v = (float)atof(e); if (v >= 0.0f) p.admit_score = v; }
    if (const char* e = getenv("K31_TP4_ADMIT_HITS")) { int v = atoi(e); if (v >= 1) p.admit_min_hits = (uint32_t)v; }
    if (const char* e = getenv("K31_TP4_HYST_RATIO")) { float v = (float)atof(e); if (v >= 1.0f) p.hyst_ratio = v; }
    if (const char* e = getenv("K31_TP4_MIN_AGE")) { int v = atoi(e); if (v >= 0) p.min_age = (uint64_t)v; }
    return p;
}

void tp4_layer_cache_set_policy(tp4_layer_cache* C, const tp4_cache_policy* pol) {
    if (!C || !pol) return;
    C->policy = *pol;
}

void tp4_print_summary(const tp4_layer_cache* const* caches, int n_layers, int rank) {
    if (!caches || n_layers <= 0) return;
    int n_act = 0;
    uint64_t calls = 0, lookups = 0, hot3 = 0, dyn15 = 0, misses = 0;
    uint64_t pre_misses = 0, bypass = 0, promos = 0, evicts = 0, wasted = 0, nvme_bytes = 0;
    double io_ms = 0.0;
    for (int L = 0; L < n_layers; L++) {
        const tp4_layer_cache* C = caches[L];
        if (!C) continue;
        n_act++;
        calls += C->stats.calls;
        lookups += C->stats.total_expert_lookups;
        hot3 += C->stats.hot3_hits;
        dyn15 += C->stats.dyn15_hits;
        misses += C->stats.nvme_misses;
        pre_misses += C->stats.prefill_misses;
        bypass += C->stats.bypass_stage;
        promos += C->stats.promotions;
        evicts += C->stats.evictions;
        wasted += C->stats.wasted_evictions;
        nvme_bytes += C->stats.nvme_bytes_read;
        io_ms += C->stats.io_wait_ms;
    }
    if (!n_act || !calls) return;
    const double hit_pct = lookups ? 100.0 * (double)(hot3 + dyn15) / (double)lookups : 0.0;
    const double hot_pct = lookups ? 100.0 * (double)hot3 / (double)lookups : 0.0;
    const double dyn_pct = lookups ? 100.0 * (double)dyn15 / (double)lookups : 0.0;
    fprintf(stderr,
            "[rank %d] TP4_CACHE (%d layers, %llu layer-calls): lookups=%llu hit=%.2f%% (hot3=%.2f%% dyn15=%.2f%%) "
            "miss=%llu (prefill=%llu decode_bypass=%llu) promo=%llu evict=%llu (wasted=%llu) nvme=%.1f MB io_wait=%.1f ms\n",
            rank, n_act, (unsigned long long)calls, (unsigned long long)lookups, hit_pct, hot_pct, dyn_pct,
            (unsigned long long)misses, (unsigned long long)pre_misses, (unsigned long long)bypass,
            (unsigned long long)promos, (unsigned long long)evicts, (unsigned long long)wasted,
            (double)nvme_bytes / (1024.0 * 1024.0), io_ms);
}

// ------------------------------------------------------------------------------------------------ Layer cache lifecycle
int tp4_layer_cache_init(tp4_layer_cache* C, const k31_exl3_mat* hot_mats, int n_experts, int d, int i, int exl3_K,
                         int dyn_cap, int stage_cap, int max_M, const char* nvme_path,
                         const int64_t* expert_file_offs, const int32_t* prewarm_experts, int n_prewarm) {
    if (!C || n_experts <= 0 || n_experts > K31_E || (d & 127) || (i & 127) || max_M <= 0) return K31_ERR_ARG;
    if (exl3_K < 2 || exl3_K > 4) return K31_ERR_ARG;
    if (dyn_cap < 0) dyn_cap = 0;
    if (stage_cap < 16) stage_cap = 16;

    C->lay = tp4_make_gtcq_layout(d, i);
    C->n_experts = n_experts;
    C->exl3_K = exl3_K;
    C->dyn_cap = dyn_cap;
    C->stage_cap = stage_cap;
    C->max_M = max_M;
    C->nvme_fd = -1;
    C->owns_fd = 0;
    C->o_direct = 0;
    memset(&C->moe, 0, sizeof C->moe);
    C->is_hot.assign((size_t)n_experts, 0);
    C->exp_to_slot.assign((size_t)n_experts, -1);
    C->exp_score.assign((size_t)n_experts, 0.0f);
    C->exp_hits.assign((size_t)n_experts, 0u);
    C->policy = tp4_default_policy(n_experts);
    C->slots.resize((size_t)dyn_cap);
    for (int s = 0; s < dyn_cap; s++) {
        C->slots[s].expert_id = -1;
        C->slots[s].last_step = 0;
        C->slots[s].admit_step = 0;
        C->slots[s].hits = 0;
        C->slots[s].active_epoch = 0;
    }
    C->step_counter = 0;
    C->decode_step = 0;
    C->epoch_counter = 0;
    C->h_ring_raw = C->h_ring = C->d_ring = nullptr;
    C->ring_bytes = (size_t)dyn_cap * C->lay.record_bytes;
    C->ring_registered = 0;
    C->h_stage_raw = C->h_stage = C->d_stage = nullptr;
    C->stage_bytes = (size_t)stage_cap * C->lay.record_bytes;
    C->stage_registered = 0;
    C->h_ridx = C->h_ridx_hit = C->h_ridx_miss = nullptr;
    C->d_ridx_hit = C->d_ridx_miss = nullptr;
    C->d_y_miss = nullptr;
    memset(&C->stats, 0, sizeof C->stats);

    // Open NVMe backing file (prefer O_DIRECT)
    if (nvme_path && nvme_path[0]) {
        int fd = open(nvme_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) {
            C->nvme_fd = fd;
            C->owns_fd = 1;
            C->o_direct = 1;
        } else {
            fd = open(nvme_path, O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "tp4_cache: failed to open %s: %s\n", nvme_path, strerror(errno));
                return K31_ERR_ARG;
            }
            C->nvme_fd = fd;
            C->owns_fd = 1;
            C->o_direct = 0;
        }
    }

    C->file_off.assign((size_t)n_experts, -1);
    for (int e = 0; e < n_experts; e++) {
        int hot = (hot_mats && hot_mats[e * 3].trellis != nullptr) ? 1 : 0;
        C->is_hot[e] = (uint8_t)hot;
        if (expert_file_offs) {
            C->file_off[e] = expert_file_offs[e];
        } else if (!hot && C->nvme_fd >= 0) {
            C->file_off[e] = (int64_t)e * (int64_t)C->lay.record_bytes;
        }
    }

    // Allocate 4K-aligned GPU-mapped dynamic ring + overflow staging
    if (tp4_alloc_mapped_4k(C->ring_bytes, &C->h_ring_raw, &C->h_ring, &C->d_ring, &C->ring_registered) != K31_OK ||
        tp4_alloc_mapped_4k(C->stage_bytes, &C->h_stage_raw, &C->h_stage, &C->d_stage, &C->stage_registered) != K31_OK) {
        tp4_layer_cache_free(C);
        return K31_ERR_CUDA;
    }

    // Allocate pinned host & device scratch for routing masks and miss accumulation
    const size_t rbytes = (size_t)max_M * 16 * sizeof(int32_t);
    if (cudaHostAlloc((void**)&C->h_ridx, rbytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&C->h_ridx_hit, rbytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&C->h_ridx_miss, rbytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**)&C->d_ridx_hit, rbytes) != cudaSuccess ||
        cudaMalloc((void**)&C->d_ridx_miss, rbytes) != cudaSuccess ||
        cudaMalloc((void**)&C->d_y_miss, (size_t)max_M * (size_t)d * sizeof(float)) != cudaSuccess) {
        tp4_layer_cache_free(C);
        return K31_ERR_CUDA;
    }

    // Build initial mixed EXL3 + GTCQ32 mat table (hot EXL3 + optional prewarmed 1.50b GTCQ32 experts)
    std::vector<k31_exl3_mat> init_mats((size_t)n_experts * 3);
    memset(init_mats.data(), 0, init_mats.size() * sizeof(k31_exl3_mat));
    if (hot_mats) {
        for (int e = 0; e < n_experts; e++) {
            if (C->is_hot[e]) {
                init_mats[e * 3 + 0] = hot_mats[e * 3 + 0];
                init_mats[e * 3 + 1] = hot_mats[e * 3 + 1];
                init_mats[e * 3 + 2] = hot_mats[e * 3 + 2];
            }
        }
    }

    // Prewarm cold experts into dynamic ring directly via pread
    if (prewarm_experts && n_prewarm > 0 && C->nvme_fd >= 0 && C->dyn_cap > 0) {
        int slot = 0;
        for (int k = 0; k < n_prewarm && slot < C->dyn_cap; k++) {
            const int e = prewarm_experts[k];
            if (e < 0 || e >= n_experts || C->is_hot[e] || C->exp_to_slot[e] >= 0 || C->file_off[e] < 0) continue;
            uint8_t* h_dst = C->h_ring + (size_t)slot * C->lay.record_bytes;
            uint8_t* d_dst = C->d_ring + (size_t)slot * C->lay.record_bytes;
            if (tp4_pread_full(C->nvme_fd, h_dst, C->lay.record_bytes, C->file_off[e]) != 0) {
                tp4_layer_cache_free(C);
                return K31_ERR_ARG;
            }
            if (!C->o_direct) posix_fadvise(C->nvme_fd, (off_t)C->file_off[e], (off_t)C->lay.record_bytes, POSIX_FADV_DONTNEED);
            C->slots[slot].expert_id = e;
            C->slots[slot].last_step = 0;
            C->slots[slot].admit_step = 0;
            C->slots[slot].hits = 1;
            C->slots[slot].active_epoch = 0;
            C->exp_to_slot[e] = slot;
            C->exp_score[e] = 1.0f;
            C->exp_hits[e] = 1u;

            k31_moe_expert ex = tp4_expert_from_base(C->lay, d_dst);
            // init_mats order is (w1, w2, w3); ex order is (w1, w3, w2)
            init_mats[e * 3 + 0].trellis = ex.tr[0];  init_mats[e * 3 + 0].suh = ex.suh[0]; init_mats[e * 3 + 0].svh = ex.svh[0];
            init_mats[e * 3 + 0].k = d; init_mats[e * 3 + 0].n = i; init_mats[e * 3 + 0].K = K31_GTCQ32_K;
            init_mats[e * 3 + 1].trellis = ex.tr[2];  init_mats[e * 3 + 1].suh = ex.suh[2]; init_mats[e * 3 + 1].svh = ex.svh[2];
            init_mats[e * 3 + 1].k = i; init_mats[e * 3 + 1].n = d; init_mats[e * 3 + 1].K = K31_GTCQ32_K;
            init_mats[e * 3 + 2].trellis = ex.tr[1];  init_mats[e * 3 + 2].suh = ex.suh[1]; init_mats[e * 3 + 2].svh = ex.svh[1];
            init_mats[e * 3 + 2].k = d; init_mats[e * 3 + 2].n = i; init_mats[e * 3 + 2].K = K31_GTCQ32_K;
            slot++;
        }
        __sync_synchronize();
    }

    int has_cf8 = 0, cf8_fi = 0;
    if (hot_mats) {
        for (int e = 0; e < n_experts; e++) {
            if (C->is_hot[e]) {
                const int ke = hot_mats[e * 3 + 0].K;
                if (ke >= K31_CF8_K(4) && ke <= K31_CF8_K(8)) {
                    has_cf8 = 1;
                    cf8_fi = hot_mats[e * 3 + 0].mcg ? 1 : 0;
                    break;
                }
            }
        }
    }
    int rc = has_cf8
        ? k31_moe_layer_init_mix_cf8(&C->moe, init_mats.data(), n_experts, d, i, cf8_fi)
        : k31_moe_layer_init_mix_gtcq32(&C->moe, init_mats.data(), n_experts, d, i, exl3_K);
    if (rc != K31_OK) {
        tp4_layer_cache_free(C);
        return rc;
    }
    // Always enable skip=1 because hit/miss split uses -1 empty slots!
    C->moe.skip = 1;
    return K31_OK;
}

void tp4_layer_cache_free(tp4_layer_cache* C) {
    if (!C) return;
    k31_moe_layer_free(&C->moe);
    if (C->owns_fd && C->nvme_fd >= 0) close(C->nvme_fd);
    C->nvme_fd = -1;
    C->owns_fd = 0;
    tp4_free_mapped_4k(C->h_ring_raw, C->ring_registered);
    tp4_free_mapped_4k(C->h_stage_raw, C->stage_registered);
    C->h_ring_raw = C->h_ring = C->d_ring = nullptr;
    C->h_stage_raw = C->h_stage = C->d_stage = nullptr;
    if (C->h_ridx) cudaFreeHost(C->h_ridx);
    if (C->h_ridx_hit) cudaFreeHost(C->h_ridx_hit);
    if (C->h_ridx_miss) cudaFreeHost(C->h_ridx_miss);
    if (C->d_ridx_hit) cudaFree(C->d_ridx_hit);
    if (C->d_ridx_miss) cudaFree(C->d_ridx_miss);
    if (C->d_y_miss) cudaFree(C->d_y_miss);
    C->h_ridx = C->h_ridx_hit = C->h_ridx_miss = nullptr;
    C->d_ridx_hit = C->d_ridx_miss = nullptr;
    C->d_y_miss = nullptr;
}

// Pick a free ring slot or an evictable victim ring slot for candidate expert `cand_e`.
// Never evicts slots with active_epoch == cur_epoch.
// When hysteresis_on == 1, enforces Mode A admission thresholds (admit_min_hits, admit_score, min_age, hyst_ratio);
// returns -1 if `cand_e` should stream through overflow staging instead of evicting a hotter resident slot.
static int tp4_pick_ring_slot(const tp4_layer_cache* C, int cand_e, uint64_t cur_epoch, uint64_t cur_step) {
    if (C->dyn_cap <= 0) return -1;
    // 1) Free slot always wins immediately.
    for (int s = 0; s < C->dyn_cap; s++) {
        const tp4_dyn_slot& sl = C->slots[s];
        if (sl.active_epoch == cur_epoch) continue;
        if (sl.expert_id < 0) return s;
    }
    if (!C->policy.hysteresis_on) {
        // Legacy LRU-LFU victim selection (used by small unit tests when hysteresis_on == 0).
        int best_slot = -1;
        double best_evict_score = -1.0;
        for (int s = 0; s < C->dyn_cap; s++) {
            const tp4_dyn_slot& sl = C->slots[s];
            if (sl.active_epoch == cur_epoch) continue;
            const double age = (double)(cur_step - sl.last_step) + 1.0;
            const double freq = (double)(sl.hits < 8u ? sl.hits : 8u);
            const double score = age / (1.0 + 0.5 * freq);
            if (score > best_evict_score) {
                best_evict_score = score;
                best_slot = s;
            }
        }
        return best_slot;
    }
    // 2) Mode A score + hysteresis admission: cold 1-off misses bypass into overflow staging.
    const float in_sc = C->exp_score[cand_e];
    if (C->exp_hits[cand_e] < C->policy.admit_min_hits || in_sc < C->policy.admit_score) return -1;

    int best_slot = -1;
    float best_vic_sc = 1e30f;
    uint64_t best_last = ~0ull;
    for (int s = 0; s < C->dyn_cap; s++) {
        const tp4_dyn_slot& sl = C->slots[s];
        if (sl.active_epoch == cur_epoch || sl.expert_id < 0) continue;
        if (C->decode_step >= sl.admit_step && (C->decode_step - sl.admit_step) < C->policy.min_age) continue;
        const float vsc = C->exp_score[sl.expert_id];
        if (vsc < best_vic_sc || (vsc == best_vic_sc && sl.last_step < best_last)) {
            best_vic_sc = vsc;
            best_last = sl.last_step;
            best_slot = s;
        }
    }
    if (best_slot < 0) return -1;
    if (in_sc < C->policy.hyst_ratio * best_vic_sc) return -1;
    return best_slot;
}

// ------------------------------------------------------------------------------------------------ Overlapped Forward
int tp4_layer_cache_forward(tp4_layer_cache* C, tp4_io_pool* io_pool, const __nv_bfloat16* lat,
                            const int32_t* d_ridx, const int32_t* h_ridx_opt, const float* d_rw,
                            int M, float* d_y, void* ws, size_t ws_bytes, cudaStream_t stream) {
    if (!C || !lat || !d_ridx || !d_rw || !d_y || !ws || M <= 0 || M > C->max_M) return K31_ERR_ARG;

    const int P = M * 16;
    const int32_t* ridx_h = h_ridx_opt;
    if (!ridx_h) {
        if (cudaMemcpyAsync(C->h_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return K31_ERR_CUDA;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return K31_ERR_CUDA;
        ridx_h = C->h_ridx;
    }

    const int is_prefill = (M > C->policy.prefill_max_decode_M);
    C->step_counter++;
    C->epoch_counter++;
    const uint64_t cur_step = C->step_counter;
    const uint64_t cur_epoch = C->epoch_counter;
    C->stats.calls++;

    // Uniform exponential decay across ALL experts on decode steps only (prefill never perturbs decode scores).
    if (!is_prefill) {
        C->decode_step++;
        const float dec = C->policy.decay;
        float* sc = C->exp_score.data();
        const int ne = C->n_experts;
        for (int e = 0; e < ne; e++) sc[e] *= dec;
    }

    // Classify unique routed experts into HIT (hot EXL3 or dyn 1.50b ring) vs MISS
    std::vector<uint8_t> seen((size_t)C->n_experts, 0);
    std::vector<int32_t> miss_experts;
    miss_experts.reserve(32);
    int n_hit_slots = 0;

    for (int p = 0; p < P; p++) {
        const int e = ridx_h[p];
        if (e < 0) continue;
        if (e >= C->n_experts) return K31_ERR_ARG;
        if (!seen[e]) {
            seen[e] = 1;
            C->stats.total_expert_lookups++;
            if (!is_prefill) {
                C->exp_score[e] += 1.0f;
                C->exp_hits[e]++;
            }
            if (C->is_hot[e]) {
                C->stats.hot3_hits++;
            } else if (C->exp_to_slot[e] >= 0) {
                const int s = C->exp_to_slot[e];
                C->slots[s].active_epoch = cur_epoch;
                if (!is_prefill) {
                    C->slots[s].last_step = cur_step;
                    C->slots[s].hits++;
                }
                C->stats.dyn15_hits++;
            } else {
                miss_experts.push_back(e);
                C->stats.nvme_misses++;
                if (is_prefill) C->stats.prefill_misses++;
            }
        }
        if (C->is_hot[e] || C->exp_to_slot[e] >= 0) n_hit_slots++;
    }

    // Fast path: 100% VRAM hit -> single k31_moe_experts_dev call (exact slot-order combine!)
    if (miss_experts.empty()) {
        return k31_moe_experts_dev(&C->moe, lat, d_ridx, d_rw, M, d_y, ws, ws_bytes, stream);
    }

    if (C->nvme_fd < 0) return K31_ERR_ARG;

    // Build hit routing mask (miss slots set to -1)
    for (int p = 0; p < P; p++) {
        const int e = ridx_h[p];
        if (e >= 0 && (C->is_hot[e] || C->exp_to_slot[e] >= 0)) C->h_ridx_hit[p] = e;
        else C->h_ridx_hit[p] = -1;
    }

    // Process miss_experts in batches (usually 1 batch; chunks only if M is huge and misses > dyn_cap + stage_cap)
    size_t miss_cursor = 0;
    int hit_launched = 0;
    const size_t y_elems = (size_t)M * (size_t)C->lay.d;

    while (miss_cursor < miss_experts.size()) {
        // Assign target slots (prefill: stage ONLY; decode: promote if policy allows, else stage bypass)
        struct miss_plan {
            int32_t expert;
            int32_t slot;       // >=0 ring slot; <0 means overflow staging index -(slot + 1)
            int32_t evicted;    // evicted expert id or -1
            uint8_t* h_dst;
            uint8_t* d_dst;
        };
        std::vector<miss_plan> batch;
        C->pending_jobs.clear();
        int ov_used = 0;

        while (miss_cursor < miss_experts.size()) {
            const int e = miss_experts[miss_cursor];
            if (C->file_off[e] < 0) return K31_ERR_ARG;
            int ring_slot = is_prefill ? -1 : tp4_pick_ring_slot(C, e, cur_epoch, cur_step);
            miss_plan mp;
            mp.expert = e;
            mp.evicted = -1;
            if (ring_slot >= 0) {
                mp.slot = ring_slot;
                mp.evicted = C->slots[ring_slot].expert_id;
                mp.h_dst = C->h_ring + (size_t)ring_slot * C->lay.record_bytes;
                mp.d_dst = C->d_ring + (size_t)ring_slot * C->lay.record_bytes;
                // Reserve slot immediately for this epoch so no other miss in this batch steals it
                C->slots[ring_slot].active_epoch = cur_epoch;
                if (mp.evicted >= 0) {
                    if (C->slots[ring_slot].hits <= 1u) C->stats.wasted_evictions++;
                    C->exp_to_slot[mp.evicted] = -1;
                    C->exp_hits[mp.evicted] = 0u;
                    C->stats.evictions++;
                }
                C->slots[ring_slot].expert_id = e;
                C->slots[ring_slot].last_step = cur_step;
                C->slots[ring_slot].admit_step = C->decode_step;
                C->slots[ring_slot].hits = 1;
                C->exp_to_slot[e] = ring_slot;
                C->stats.promotions++;
            } else if (ov_used < C->stage_cap) {
                mp.slot = -(ov_used + 1);
                mp.h_dst = C->h_stage + (size_t)ov_used * C->lay.record_bytes;
                mp.d_dst = C->d_stage + (size_t)ov_used * C->lay.record_bytes;
                ov_used++;
                if (!is_prefill) C->stats.bypass_stage++;
            } else {
                break; // batch full; process this batch then loop
            }
            tp4_io_job jb;
            jb.fd = C->nvme_fd;
            jb.file_off = C->file_off[e];
            jb.dst_host = mp.h_dst;
            jb.nbytes = C->lay.record_bytes;
            C->pending_jobs.push_back(jb);
            batch.push_back(mp);
            miss_cursor++;
        }

        if (batch.empty()) return K31_ERR_ARG;

        // If caller skipped initial D2H sync (h_ridx_opt != NULL) and we are overwriting an evicted ring slot
        // or reusing staging memory, ensure any prior kernel on `stream` has finished before O_DIRECT writes it.
        if (h_ridx_opt != nullptr) {
            int need_sync = (ov_used > 0);
            for (const auto& mp : batch) {
                if (mp.evicted >= 0) { need_sync = 1; break; }
            }
            if (need_sync) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) return K31_ERR_CUDA;
            }
        }

        // 1) Launch async O_DIRECT NVMe reads into the GPU-mapped slots RIGHT NOW
        const double t_io0 = tp4_now_ms();
        if (io_pool && io_pool->n_threads > 0) {
            if (tp4_io_pool_submit(io_pool, C->pending_jobs.data(), (int)C->pending_jobs.size()) != K31_OK)
                return K31_ERR_ARG;
        }

        // 2) Concurrently on GPU stream: run HIT experts while NVMe streams MISS experts!
        if (!hit_launched) {
            hit_launched = 1;
            if (n_hit_slots > 0) {
                if (cudaMemcpyAsync(C->d_ridx_hit, C->h_ridx_hit, (size_t)P * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess)
                    return K31_ERR_CUDA;
                int rc = k31_moe_experts_dev(&C->moe, lat, C->d_ridx_hit, d_rw, M, d_y, ws, ws_bytes, stream);
                if (rc != K31_OK) {
                    if (io_pool && io_pool->n_threads > 0) tp4_io_pool_wait(io_pool);
                    return rc;
                }
            } else {
                if (cudaMemsetAsync(d_y, 0, y_elems * sizeof(float), stream) != cudaSuccess) {
                    if (io_pool && io_pool->n_threads > 0) tp4_io_pool_wait(io_pool);
                    return K31_ERR_CUDA;
                }
            }
        }

        // 3) Wait for NVMe O_DIRECT reads to land in mapped slots
        if (io_pool && io_pool->n_threads > 0) {
            if (tp4_io_pool_wait(io_pool) != K31_OK) return K31_ERR_ARG;
        } else {
            for (const auto& jb : C->pending_jobs) {
                if (tp4_pread_full(jb.fd, jb.dst_host, jb.nbytes, jb.file_off) != 0) return K31_ERR_ARG;
            }
        }
        if (!C->o_direct) {
            for (const auto& jb : C->pending_jobs) {
                posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
            }
        }
        __sync_synchronize();
        C->stats.io_wait_ms += (tp4_now_ms() - t_io0);
        C->stats.nvme_bytes_read += (uint64_t)C->pending_jobs.size() * (uint64_t)C->lay.record_bytes;

        // 4) Update device expert table for newly loaded misses (and clear evicted victims)
        std::vector<int32_t> upd_ids;
        std::vector<k31_moe_expert> upd_ents;
        std::vector<uint8_t> upd_fmts;
        std::vector<uint8_t> in_batch((size_t)C->n_experts, 0);
        upd_ids.reserve(batch.size() * 2);
        upd_ents.reserve(batch.size() * 2);
        upd_fmts.reserve(batch.size() * 2);

        k31_moe_expert zero_ex;
        memset(&zero_ex, 0, sizeof zero_ex);

        for (const auto& mp : batch) {
            in_batch[mp.expert] = 1;
            if (mp.evicted >= 0) {
                upd_ids.push_back(mp.evicted);
                upd_ents.push_back(zero_ex);
                upd_fmts.push_back(K31_EXP_FMT_ABSENT);
            }
            upd_ids.push_back(mp.expert);
            upd_ents.push_back(tp4_expert_from_base(C->lay, mp.d_dst));
            upd_fmts.push_back(K31_EXP_FMT_GTCQ32);
        }
        int rc = k31_moe_layer_update_experts(&C->moe, upd_ids.data(), upd_ents.data(), upd_fmts.data(),
                                              (int)upd_ids.size(), stream);
        if (rc != K31_OK) return rc;

        // 5) Build miss routing mask for this batch & run GPU ARQ-GTCQ32-ALU7 directly on mapped slots!
        for (int p = 0; p < P; p++) {
            const int e = ridx_h[p];
            C->h_ridx_miss[p] = (e >= 0 && in_batch[e]) ? e : -1;
        }
        if (cudaMemcpyAsync(C->d_ridx_miss, C->h_ridx_miss, (size_t)P * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return K31_ERR_CUDA;

        if (n_hit_slots == 0 && miss_cursor == batch.size() && miss_cursor == miss_experts.size()) {
            // Single miss batch and zero hits: write directly into d_y!
            rc = k31_moe_experts_dev(&C->moe, lat, C->d_ridx_miss, d_rw, M, d_y, ws, ws_bytes, stream);
            if (rc != K31_OK) return rc;
        } else {
            rc = k31_moe_experts_dev(&C->moe, lat, C->d_ridx_miss, d_rw, M, C->d_y_miss, ws, ws_bytes, stream);
            if (rc != K31_OK) return rc;
            const int blk = 256;
            const int grd = (int)((y_elems + blk - 1) / blk);
            tp4_k_add_f32<<<grd, blk, 0, stream>>>(d_y, C->d_y_miss, y_elems);
            if (cudaGetLastError() != cudaSuccess) return K31_ERR_CUDA;
        }

        // 6) If any miss used overflow staging (not promoted into ring), clear its table entry after GPU finishes
        if (ov_used > 0) {
            std::vector<int32_t> clr_ids;
            std::vector<k31_moe_expert> clr_ents;
            std::vector<uint8_t> clr_fmts;
            for (const auto& mp : batch) {
                if (mp.slot < 0) {
                    clr_ids.push_back(mp.expert);
                    clr_ents.push_back(zero_ex);
                    clr_fmts.push_back(K31_EXP_FMT_ABSENT);
                }
            }
            rc = k31_moe_layer_update_experts(&C->moe, clr_ids.data(), clr_ents.data(), clr_fmts.data(),
                                              (int)clr_ids.size(), stream);
            if (rc != K31_OK) return rc;
            // Must synchronize before reusing staging buffer if another chunk follows
            if (miss_cursor < miss_experts.size()) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) return K31_ERR_CUDA;
            }
        }
    }

    return K31_OK;
}
