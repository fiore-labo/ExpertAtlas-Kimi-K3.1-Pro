// host/s8_tier.cpp: TP8 Plan A ("構成 A") Two-Pool Hybrid MoE Runtime over Canonical Slice-8 Local NVMe Cache.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "s8_tier.h"
#include "arq.h"
#include "model.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <numeric>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" void k31_moe_set_arq_ext_pool(const k31_moe_layer* L,
                                         const uint32_t* gu_d1, const __half* gu_d1s,
                                         const uint32_t* dn_d1, const __half* dn_d1s);
extern int  arq_2pass_get_pool_strides(const k31_model* m, int* out_sw_gu, int* out_ss_gu,
                                       int* out_sw_dn, int* out_ss_dn, int* out_is_234);
extern int  arq_2pass_drain_bg(k31_model* m, cudaStream_t compute_s);
extern int  arq_2pass_expert_state(const k31_model* m, int L, int e,
                                   int* out_avail_mask, int* out_res_tier, int* out_slot);
extern int  arq_2pass_get_s8_rec_info(const k31_model* m, int h, int L, int e, int want_k2,
                                      const char** out_path, int64_t* out_off, int* out_slice);
extern int  arq_2pass_upload_and_bind_ext(k31_model* m, int L, int e, int ext_u1_base, int want_k2,
                                          uint8_t* rec_h0, uint8_t* rec_h1,
                                          uint32_t* const d_gu_d1[2], __half* const d_gu_d1s[2],
                                          uint32_t* const d_dn_d1[2], __half* const d_dn_d1s[2],
                                          size_t rec_slot_cap_b, cudaStream_t s);
extern void arq_2pass_unbind_ext_expert(k31_model* m, int L, int e);
extern int  arq_2pass_sync_dirty_rtab(k31_model* m, const uint8_t* dirty_layers_93, cudaStream_t s);
extern void arq_2pass_write_snapshot(const k31_model* m);
extern void arq_2pass_account_bypass_hits(k31_model* m, const uint16_t* hit_cnt);
extern int  arq_expert_has_inflight_bg(const k31_model* m, int layer, int expert);

int s8_tier_is_x1_unavailable(const s8_tier_model* S, int L, int e);
int s8_tier_is_x2_evicting(const s8_tier_model* S, int L, int e);
int s8_tier_is_x2_promoting(const s8_tier_model* S, int L, int e);
extern void arq_on_x2_promoting_joint(k31_model* m, int layer, int expert);
int s8_tier_2pass_in_draft(void);
int s8_tier_2pass_in_verify(void);
int s8_tier_2pass_is_active(void);
void s8_tier_2pass_draft_end(void);
void s8_tier_2pass_verify_begin(void);
void s8_tier_2pass_verify_end(void);
static void s8t_tp2_init_layer(s8_tier_model* S, int L, const std::vector<int>& warm_1b_sorted, int is_tail_only = 0);
static void s8t_tp2_free(void);
static k31_moe_expert s8t_x1_base_entry(const s8_tier_model* S, const s8_layer_tier* Th, int L, int e);
extern void arq_on_cold_seq_reset(k31_model* m);
static int s8t_tp2_prepare_prefill_layer(k31_model* m, int L, const uint32_t* cnt, int max_pf_tmp, cudaStream_t stream);
static int s8t_tp2_unbind_z2_if_ext(k31_model* m, int L, int e, cudaStream_t stream);
static int s8t_x1_bind_free_kv_slabs(k31_model* m, s8_tier_model* S, cudaStream_t stream, int* out_changed, bool push_empty_free);

namespace {

static inline double s8t_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int s8t_pread_full(int fd, void* dst, size_t nbytes, int64_t off) {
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

static int s8t_alloc_mapped_4k(size_t bytes, uint8_t** h_raw, uint8_t** h_aligned, uint8_t** d_aligned, int* registered) {
    *h_raw = nullptr; *h_aligned = nullptr; *d_aligned = nullptr; *registered = 0;
    if (bytes == 0) return K31_OK;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, bytes + K31_S8_ALIGN, cudaHostAllocMapped) == cudaSuccess) {
        uintptr_t base = (uintptr_t)hp;
        uintptr_t aligned = (base + K31_S8_ALIGN - 1) & ~(uintptr_t)(K31_S8_ALIGN - 1);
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
    if (posix_memalign(&hp, K31_S8_ALIGN, bytes) != 0) return K31_ERR_CUDA;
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

static void s8t_free_mapped_4k(uint8_t* h_raw, int registered) {
    if (!h_raw) return;
    if (registered) {
        cudaHostUnregister(h_raw);
        free(h_raw);
    } else {
        cudaFreeHost(h_raw);
    }
}

// ---- GPU Kernels: Output accumulate + single-launch non-clobbering expert table scatter / clear ----
__global__ static void s8t_k_add_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ static void s8t_k_scatter_experts(k31_moe_expert* __restrict__ d_tab,
                                             const int32_t* __restrict__ ids,
                                             const k31_moe_expert* __restrict__ ents,
                                             int count) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < count) {
        const int e = ids[idx];
        if (e >= 0) d_tab[e] = ents[idx];
    }
}

__global__ static void s8t_k_clear_experts(k31_moe_expert* __restrict__ d_tab,
                                           const int32_t* __restrict__ ids,
                                           int count) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < count) {
        const int e = ids[idx];
        if (e >= 0) {
            k31_moe_expert z;
            for (int j = 0; j < 3; j++) { z.tr[j] = nullptr; z.suh[j] = nullptr; z.svh[j] = nullptr; }
            d_tab[e] = z;
        }
    }
}

__global__ static void s8t_k_scatter_experts_fmt(k31_moe_expert* __restrict__ d_tab,
                                                 uint8_t* __restrict__ d_fmt,
                                                 const int32_t* __restrict__ ids,
                                                 const k31_moe_expert* __restrict__ ents,
                                                 const uint8_t* __restrict__ fmts,
                                                 int count) {
    const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < count) {
        const int e = ids[idx];
        if (e >= 0) {
            d_tab[e] = ents[idx];
            if (d_fmt) d_fmt[e] = fmts[idx];
        }
    }
}

static int s8t_x1_scatter_fmt(s8_tier_model* S, int slot4, k31_moe_layer* moe,
                              const int32_t* ids, const k31_moe_expert* ents, const uint8_t* fmts,
                              int count, cudaStream_t stream) {
    if (count <= 0) return K31_OK;
    if (count > K31_E || slot4 < 0 || slot4 >= 4) return K31_ERR_ARG;
    int32_t*        h_ids  = S->h_x1_patch_ids  + (size_t)slot4 * K31_E;
    k31_moe_expert* h_ents = S->h_x1_patch_ents + (size_t)slot4 * K31_E;
    uint8_t*        h_fmts = S->h_x1_patch_fmts + (size_t)slot4 * K31_E;
    int32_t*        d_ids  = S->d_x1_patch_ids  + (size_t)slot4 * K31_E;
    k31_moe_expert* d_ents = S->d_x1_patch_ents + (size_t)slot4 * K31_E;
    uint8_t*        d_fmts = S->d_x1_patch_fmts + (size_t)slot4 * K31_E;
    memcpy(h_ids, ids, (size_t)count * sizeof(int32_t));
    memcpy(h_ents, ents, (size_t)count * sizeof(k31_moe_expert));
    memcpy(h_fmts, fmts, (size_t)count * sizeof(uint8_t));
    K31_CUDA(cudaMemcpyAsync(d_ids, h_ids, (size_t)count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    K31_CUDA(cudaMemcpyAsync(d_ents, h_ents, (size_t)count * sizeof(k31_moe_expert), cudaMemcpyHostToDevice, stream));
    K31_CUDA(cudaMemcpyAsync(d_fmts, h_fmts, (size_t)count * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    const int blk = 128;
    const int grd = (count + blk - 1) / blk;
    s8t_k_scatter_experts_fmt<<<grd, blk, 0, stream>>>(const_cast<k31_moe_expert*>(moe->experts),
                                                       const_cast<uint8_t*>(moe->exp_fmt),
                                                       d_ids, d_ents, d_fmts, count);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

static int s8t_scatter_experts_async(s8_tier_model* S, k31_moe_layer* moe,
                                     const int32_t* ids, const k31_moe_expert* ents,
                                     int count, cudaStream_t stream) {
    if (count <= 0) return K31_OK;
    if (count > K31_E) return K31_ERR_ARG;
    const uint32_t r = (S->patch_ring_pos++) % K31_S8_PATCH_RING;
    if (S->patch_ev[r]) K31_CUDA(cudaEventSynchronize(S->patch_ev[r]));
    int32_t*        h_ids  = S->h_patch_ids  + (size_t)r * K31_E;
    k31_moe_expert* h_ents = S->h_patch_ents + (size_t)r * K31_E;
    int32_t*        d_ids  = S->d_patch_ids  + (size_t)r * K31_E;
    k31_moe_expert* d_ents = S->d_patch_ents + (size_t)r * K31_E;
    memcpy(h_ids, ids, (size_t)count * sizeof(int32_t));
    memcpy(h_ents, ents, (size_t)count * sizeof(k31_moe_expert));
    K31_CUDA(cudaMemcpyAsync(d_ids, h_ids, (size_t)count * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));
    K31_CUDA(cudaMemcpyAsync(d_ents, h_ents, (size_t)count * sizeof(k31_moe_expert),
                             cudaMemcpyHostToDevice, stream));
    const int blk = 128;
    const int grd = (count + blk - 1) / blk;
    s8t_k_scatter_experts<<<grd, blk, 0, stream>>>(const_cast<k31_moe_expert*>(moe->experts),
                                                   d_ids, d_ents, count);
    K31_CUDA(cudaGetLastError());
    if (S->patch_ev[r]) K31_CUDA(cudaEventRecord(S->patch_ev[r], stream));
    return K31_OK;
}

static int s8t_clear_experts_async(s8_tier_model* S, k31_moe_layer* moe,
                                   const int32_t* ids, int count, cudaStream_t stream) {
    if (count <= 0) return K31_OK;
    if (count > K31_E) return K31_ERR_ARG;
    const uint32_t r = (S->patch_ring_pos++) % K31_S8_PATCH_RING;
    if (S->patch_ev[r]) K31_CUDA(cudaEventSynchronize(S->patch_ev[r]));
    int32_t* h_ids = S->h_patch_ids + (size_t)r * K31_E;
    int32_t* d_ids = S->d_patch_ids + (size_t)r * K31_E;
    memcpy(h_ids, ids, (size_t)count * sizeof(int32_t));
    K31_CUDA(cudaMemcpyAsync(d_ids, h_ids, (size_t)count * sizeof(int32_t),
                             cudaMemcpyHostToDevice, stream));
    const int blk = 128;
    const int grd = (count + blk - 1) / blk;
    s8t_k_clear_experts<<<grd, blk, 0, stream>>>(const_cast<k31_moe_expert*>(moe->experts),
                                                 d_ids, count);
    K31_CUDA(cudaGetLastError());
    if (S->patch_ev[r]) K31_CUDA(cudaEventRecord(S->patch_ev[r], stream));
    return K31_OK;
}

// ---- Persistent Parallel O_DIRECT + Hardware CRC64 I/O Pool ----
static void* s8t_io_worker(void* arg) {
    s8_io_pool* P = reinterpret_cast<s8_io_pool*>(arg);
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
        const s8_io_verify_job* jobs = P->jobs;
        const s8_io_span* spans = P->spans.data();
        const int n_spans = P->n_spans;
        pthread_mutex_unlock(&P->mu);

        int local_err = 0;
        for (;;) {
            int sidx = P->next_job.fetch_add(1, std::memory_order_relaxed);
            if (sidx >= n_spans) break;
            const s8_io_span sp = spans[sidx];
            int io_ok = 0;
            if (sp.cnt > 1) {
                struct iovec iov[8];
                size_t want_b = 0;
                for (int k = 0; k < sp.cnt; k++) {
                    iov[k].iov_base = jobs[sp.first + k].dst_host;
                    iov[k].iov_len  = jobs[sp.first + k].nbytes;
                    want_b += jobs[sp.first + k].nbytes;
                }
                ssize_t r;
                do {
                    r = preadv(jobs[sp.first].fd, iov, sp.cnt, (off_t)jobs[sp.first].file_off);
                } while (r < 0 && errno == EINTR);
                if (r == (ssize_t)want_b) io_ok = 1;
            }
            for (int k = 0; k < sp.cnt; k++) {
                const int jidx = sp.first + k;
                const s8_io_verify_job& jb = jobs[jidx];
                int jb_err = 0;
                if (!io_ok && s8t_pread_full(jb.fd, jb.dst_host, jb.nbytes, jb.file_off) != 0) {
                    fprintf(stderr, "s8_tier: O_DIRECT pread failed fd=%d off=%lld: %s\n",
                            jb.fd, (long long)jb.file_off, strerror(errno));
                    local_err = -1;
                    jb_err = 1;
                    continue;
                }
                if (jb.verify_crc == 2 && (jb.base_bits == 2 || jb.base_bits == 1 || jb.base_bits == 11 || jb.base_bits == 12)) {
                    const size_t pay_b = (jb.base_bits == 2) ? K31_S8_X2_PAYLOAD_B
                                       : ((jb.base_bits == 1) ? K31_S8_X1_PAYLOAD_B
                                       : ((jb.base_bits == 11) ? K31_S8_R1_PAYLOAD_B : K31_S8_R2_PAYLOAD_B));
                    const char* exp_mg = (jb.base_bits == 2) ? "K31S8X2\0"
                                       : ((jb.base_bits == 1) ? "K31S8X1\0"
                                       : ((jb.base_bits == 11) ? "K31S8R1\0" : "K31S8R2\0"));
                    const uint32_t exp_b = (jb.base_bits == 2 || jb.base_bits == 12) ? 2u : 1u;
                    const s8_rec_tail* t = reinterpret_cast<const s8_rec_tail*>(static_cast<const uint8_t*>(jb.dst_host) + pay_b);
                    if (memcmp(t->magic, exp_mg, 8) != 0 || t->bits != exp_b ||
                        (jb.expect_L >= 0 && (int)t->layer != jb.expect_L) ||
                        (jb.expect_e >= 0 && (int)t->expert != jb.expect_e) ||
                        (jb.expect_s >= 0 && (int)t->slice != jb.expect_s)) {
                        fprintf(stderr, "s8_tier: RUNTIME FOOTER MISMATCH (bb=%d) at L%02d e%d s%d (off=%lld)!\n",
                                jb.base_bits, jb.expect_L, jb.expect_e, jb.expect_s, (long long)jb.file_off);
                        local_err = -2;
                        jb_err = 1;
                    }
                } else if (jb.verify_crc) {
                    const int vrc = (jb.base_bits == 1)
                        ? s8_verify_x1_record(jb.dst_host, jb.expect_L, jb.expect_e, jb.expect_s)
                        : ((jb.base_bits == 2)
                            ? s8_verify_x2_record(jb.dst_host, jb.expect_L, jb.expect_e, jb.expect_s)
                            : ((jb.base_bits == 11)
                                ? s8_verify_r1_record(jb.dst_host, jb.expect_L, jb.expect_e, jb.expect_s)
                                : ((jb.base_bits == 12)
                                    ? s8_verify_r2_record(jb.dst_host, jb.expect_L, jb.expect_e, jb.expect_s)
                                    : s8_verify_x3_record(jb.dst_host, jb.expect_L, jb.expect_e, jb.expect_s))));
                    if (vrc != 0) {
                        fprintf(stderr, "s8_tier: RUNTIME CRC64 CORRUPTION DETECTED (bb=%d) at L%02d e%d s%d (off=%lld)!\n",
                                jb.base_bits, jb.expect_L, jb.expect_e, jb.expect_s, (long long)jb.file_off);
                        local_err = -2;
                        jb_err = 1;
                    }
                }
                if (!jb_err) __atomic_store_n(&P->job_ok[(size_t)jidx], 1u, __ATOMIC_RELEASE);
            }
        }

        pthread_mutex_lock(&P->mu);
        if (local_err && !P->batch_err) P->batch_err = local_err;
        P->active_workers--;
        if (P->active_workers == 0) {
            __atomic_store_n(&P->busy, 0, __ATOMIC_RELEASE);
            pthread_cond_signal(&P->cv_done);
        }
        pthread_mutex_unlock(&P->mu);
    }
    return nullptr;
}

static int s8t_io_pool_init(s8_io_pool* P, int n_threads) {
    if (!P) return K31_ERR_ARG;
    if (n_threads <= 0) n_threads = 4;
    if (n_threads > 16) n_threads = 16;
    P->n_threads = n_threads;
    P->threads.resize((size_t)n_threads);
    pthread_mutex_init(&P->mu, nullptr);
    pthread_cond_init(&P->cv_work, nullptr);
    pthread_cond_init(&P->cv_done, nullptr);
    P->stop = 0;
    P->jobs = nullptr;
    P->n_jobs = 0;
    P->spans.reserve(1024);
    P->job_ok.reserve(1024);
    P->n_spans = 0;
    P->next_job.store(0);
    P->active_workers = 0;
    P->batch_id = 0;
    P->batch_err = 0;
    P->busy = 0;
    for (int t = 0; t < n_threads; t++) {
        if (pthread_create(&P->threads[t], nullptr, s8t_io_worker, P) != 0) {
            P->n_threads = t;
            // cleanup partial threads
            pthread_mutex_lock(&P->mu);
            P->stop = 1;
            pthread_cond_broadcast(&P->cv_work);
            pthread_mutex_unlock(&P->mu);
            for (int k = 0; k < t; k++) pthread_join(P->threads[k], nullptr);
            P->threads.clear();
            pthread_mutex_destroy(&P->mu);
            pthread_cond_destroy(&P->cv_work);
            pthread_cond_destroy(&P->cv_done);
            P->n_threads = 0;
            return K31_ERR_ARG;
        }
    }
    return K31_OK;
}

static void s8t_io_pool_free(s8_io_pool* P) {
    if (!P || P->threads.empty()) return;
    pthread_mutex_lock(&P->mu);
    P->stop = 1;
    pthread_cond_broadcast(&P->cv_work);
    pthread_mutex_unlock(&P->mu);
    for (int t = 0; t < P->n_threads; t++) pthread_join(P->threads[t], nullptr);
    P->threads.clear();
    pthread_mutex_destroy(&P->mu);
    pthread_cond_destroy(&P->cv_work);
    pthread_cond_destroy(&P->cv_done);
    P->n_threads = 0;
}

static int s8t_io_pool_submit(s8_io_pool* P, const s8_io_verify_job* jobs, int n_jobs) {
    if (!P || n_jobs < 0) return K31_ERR_ARG;
    if (n_jobs == 0) return K31_OK;
    if (!jobs) return K31_ERR_ARG;
    pthread_mutex_lock(&P->mu);
    while (P->busy) pthread_cond_wait(&P->cv_done, &P->mu);
    P->jobs = jobs;
    P->n_jobs = n_jobs;
    P->job_ok.assign((size_t)n_jobs, 0u);
    P->spans.clear();
    if ((int)P->spans.capacity() < n_jobs) P->spans.reserve((size_t)n_jobs);
    for (int i = 0; i < n_jobs; ) {
        int c = 1;
        while (c < 8 && i + c < n_jobs &&
               jobs[i + c].fd == jobs[i].fd &&
               jobs[i + c].file_off == jobs[i + c - 1].file_off + (int64_t)jobs[i + c - 1].nbytes) {
            c++;
        }
        P->spans.push_back({i, c});
        i += c;
    }
    P->n_spans = (int)P->spans.size();
    P->next_job.store(0, std::memory_order_release);
    P->active_workers = P->n_threads;
    P->batch_err = 0;
    __atomic_store_n(&P->busy, 1, __ATOMIC_RELEASE);
    P->batch_id++;
    pthread_cond_broadcast(&P->cv_work);
    pthread_mutex_unlock(&P->mu);
    return K31_OK;
}

static inline int s8t_io_pool_is_busy(const s8_io_pool* P) {
    return P ? __atomic_load_n(&P->busy, __ATOMIC_ACQUIRE) : 0;
}

static int s8t_io_pool_wait(s8_io_pool* P) {
    if (!P) return K31_ERR_ARG;
    pthread_mutex_lock(&P->mu);
    while (P->busy) pthread_cond_wait(&P->cv_done, &P->mu);
    int err = P->batch_err;
    pthread_mutex_unlock(&P->mu);
    return err == 0 ? K31_OK : K31_ERR_ARG;
}

static int s8t_io_pool_preempt_and_wait(s8_io_pool* P) {
    if (!P) return K31_ERR_ARG;
    pthread_mutex_lock(&P->mu);
    if (P->busy) {
        P->next_job.store(P->n_spans, std::memory_order_release);
        while (P->busy) pthread_cond_wait(&P->cv_done, &P->mu);
    }
    int err = P->batch_err;
    pthread_mutex_unlock(&P->mu);
    return err == 0 ? K31_OK : K31_ERR_ARG;
}

static int s8t_io_pool_try_reap(s8_io_pool* P, int* out_done, int* out_err) {
    if (!P) return K31_ERR_ARG;
    pthread_mutex_lock(&P->mu);
    if (P->busy) {
        if (out_done) *out_done = 0;
        if (out_err)  *out_err  = 0;
        pthread_mutex_unlock(&P->mu);
        return K31_OK;
    }
    if (out_done) *out_done = 1;
    if (out_err)  *out_err  = P->batch_err;
    pthread_mutex_unlock(&P->mu);
    return K31_OK;
}

// ---- Load Soft-Pin KL importance ranking [93 * 896] (falls back to uniform/index order if absent) ----
static void s8t_load_importance(std::vector<float>* rank_sc_out,
                                std::vector<float>* w_hit_out = nullptr,
                                std::vector<float>* seed_out = nullptr) {
    const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
    rank_sc_out->assign(nm, 0.0f);
    if (w_hit_out) w_hit_out->assign(nm, 1.0f);
    if (seed_out)  seed_out->assign(nm, 0.01f);
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int e = 0; e < K31_E; e++) {
            (*rank_sc_out)[(size_t)L * K31_E + (size_t)e] = 1e-4f * (float)(K31_E - e);
        }
    }
    const char* sp = getenv("K31_LIVE_MIX_SOFTPIN");
    if (!sp || !*sp) sp = getenv("K31_ARQ_SOFTPIN_FILE");
    if (!sp || !*sp) return;
    FILE* f = fopen(sp, "rb");
    if (!f) return;
    struct { char magic[8]; uint32_t nl; uint32_t ne; } hdr;
    std::vector<float> w_hit(nm), rank_sc(nm), seed(nm);
    if (fread(&hdr, sizeof(hdr), 1, f) == 1 &&
        memcmp(hdr.magic, "ARQSP001", 8) == 0 &&
        hdr.nl == (uint32_t)K31_LAYERS &&
        hdr.ne == (uint32_t)K31_E &&
        fread(w_hit.data(), sizeof(float), nm, f) == nm &&
        fread(rank_sc.data(), sizeof(float), nm, f) == nm &&
        fread(seed.data(), sizeof(float), nm, f) == nm) {
        *rank_sc_out = rank_sc;
        if (w_hit_out) *w_hit_out = w_hit;
        if (seed_out)  *seed_out  = seed;
    }
    fclose(f);
}

// ---- Mode-A dynamic ring slot selector (never evicts active HITs of cur_epoch) ----
static int s8t_pick_ring_slot(const s8_layer_tier* T, int cand_e, uint64_t cur_epoch, uint64_t cur_step) {
    if (T->n_ring <= 0) return -1;
    for (int s = 0; s < T->n_ring; s++) {
        const tp4_dyn_slot& sl = T->slots[(size_t)s];
        if (sl.active_epoch == cur_epoch) continue;
        if (sl.expert_id < 0) return s;
    }
    if (!T->policy.hysteresis_on) {
        int best_slot = -1;
        double best_ev = -1.0;
        for (int s = 0; s < T->n_ring; s++) {
            const tp4_dyn_slot& sl = T->slots[(size_t)s];
            if (sl.active_epoch == cur_epoch) continue;
            const double age = (double)(cur_step - sl.last_step) + 1.0;
            const double freq = (double)(sl.hits < 8u ? sl.hits : 8u);
            const double sc = age / (1.0 + 0.5 * freq);
            if (sc > best_ev) { best_ev = sc; best_slot = s; }
        }
        return best_slot;
    }
    const float in_sc = T->exp_score[(size_t)cand_e];
    if (T->exp_hits[(size_t)cand_e] < T->policy.admit_min_hits || in_sc < T->policy.admit_score) return -1;

    int best_slot = -1;
    float best_vic_sc = 1e30f;
    uint64_t best_last = ~0ull;
    for (int s = 0; s < T->n_ring; s++) {
        const tp4_dyn_slot& sl = T->slots[(size_t)s];
        if (sl.active_epoch == cur_epoch || sl.expert_id < 0) continue;
        if (T->decode_step >= sl.admit_step && (T->decode_step - sl.admit_step) < T->policy.min_age) continue;
        const float vsc = T->exp_score[(size_t)sl.expert_id];
        if (vsc < best_vic_sc || (vsc == best_vic_sc && sl.last_step < best_last)) {
            best_vic_sc = vsc;
            best_last = sl.last_step;
            best_slot = s;
        }
    }
    if (best_slot < 0) return -1;
    if (in_sc < T->policy.hyst_ratio * best_vic_sc) return -1;
    return best_slot;
}

static void s8t_free_layer(s8_layer_tier* T) {
    if (!T) return;
    if (T->x3_fd >= 0) { close(T->x3_fd); T->x3_fd = -1; }
    if (T->x2_fd >= 0) { close(T->x2_fd); T->x2_fd = -1; }
    if (T->d_pool_a) { cudaFree(T->d_pool_a); T->d_pool_a = nullptr; }
    s8t_free_mapped_4k(T->h_ring_raw, T->ring_registered);
    T->h_ring_raw = T->h_ring = T->d_ring = nullptr;
    delete T;
}

} // namespace

static uint8_t* s8t_kv_x2_slab_dev_ptr(int kv_idx, int h);
static int      s8t_kv_x2_lookup(int L, int e);
static void     s8t_kv_x2_drop_slot(int sid);
static void     s8t_kv_x2_note_decode_bind(int kv_idx, int L, int e, float imp, uint64_t ep);
static void     s8t_kv_x2_note_decode_evict(int kv_idx);
static float    s8t_kl_weight_for(const s8_tier_model* S, size_t k);
static int      s8t_x1_activate_1pass_lending(k31_model* m, s8_tier_model* S, cudaStream_t stream, int* out_changed);
static int      s8t_x1_revoke_pf_lending(k31_model* m, s8_tier_model* S, cudaStream_t stream);
static int      s8t_x1_revoke_pf_lending_ex(k31_model* m, s8_tier_model* S, int ws_per_bank, cudaStream_t stream);
static k31_moe_expert s8t_x1_base_entry(const s8_tier_model* S, const s8_layer_tier* Th, int L, int e);
extern void arq_on_cold_seq_reset(k31_model* m);
extern void arq_on_new_turn_decay(k31_model* m);
extern void arq_boost_from_prefill_g2(k31_model* m, const float* h_g2_93x896, const uint32_t* h_cnt_93x896, int L_lo, int L_hi);
extern int  arq_pre_step_harvest_and_kick(k31_model* m, cudaStream_t compute_s, int* out_changed);

static inline uint8_t* s8t_x2_slot_dev_ptr(const s8_tier_model* S, int32_t sid, int h) {
    if (!S || sid < 0 || h < 0 || h >= S->n_halves) return nullptr;
    if (sid < S->x2_cap) {
        if (!S->d_x2_pool[h]) return nullptr;
        const size_t stride = (h == 1 && S->h1_scale_dedup) ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
        return S->d_x2_pool[h] + (size_t)sid * stride;
    }
    if (sid >= S->x2_pf_slot_base && sid < S->x2_kv_slot_base) {
        const int pf_idx = sid - S->x2_pf_slot_base;
        if (!S->d_x1_pf || pf_idx < 0 || pf_idx >= S->x2_pf_lend_cap) return nullptr;
        return S->d_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)pf_idx) * K31_S8_X2_RECORD_B;
    }
    if (sid >= S->x2_kv_slot_base && sid < S->x2_tot_slots) {
        return s8t_kv_x2_slab_dev_ptr(sid - S->x2_kv_slot_base, h);
    }
    return nullptr;
}

static inline k31_moe_expert s8t_x2_slot_expert(const s8_tier_model* S, int32_t sid, int h) {
    const uint8_t* dp = s8t_x2_slot_dev_ptr(S, sid, h);
    if (sid >= 0 && sid < S->x2_cap && h == 1 && S->h1_scale_dedup) {
        return s8_x2_expert_from_compact_h1(dp, s8t_x2_slot_dev_ptr(S, sid, 0));
    }
    return s8_x2_expert_from_rec(dp);
}

static inline cudaError_t s8t_copy_x2_to_slot_async(const s8_tier_model* S, int32_t sid, int h,
                                                    const uint8_t* src_full_x2, cudaMemcpyKind kind, cudaStream_t s) {
    uint8_t* ddst = s8t_x2_slot_dev_ptr(S, sid, h);
    if (!ddst || !src_full_x2) return cudaErrorInvalidValue;
    if (sid >= 0 && sid < S->x2_cap && h == 1 && S->h1_scale_dedup) {
        cudaError_t err = cudaMemcpyAsync(ddst, src_full_x2, 3u * K31_S8_X2_TR_B, kind, s);
        if (err != cudaSuccess) return err;
        err = cudaMemcpyAsync(ddst + K31_S8_X2_CH1_OFF_SV0, src_full_x2 + K31_S8_X2_OFF_SV0, K31_S8_X2_SV_I_B, kind, s);
        if (err != cudaSuccess) return err;
        return cudaMemcpyAsync(ddst + K31_S8_X2_CH1_OFF_SV1, src_full_x2 + K31_S8_X2_OFF_SV1, 2u * K31_S8_X2_SV_I_B, kind, s);
    }
    return cudaMemcpyAsync(ddst, src_full_x2, K31_S8_X2_PAYLOAD_B, kind, s);
}

namespace {

struct s8_lm_quar_item {
    int32_t  slot_id;
    uint64_t release_step;
};

struct s8_lm_job_ext {
    uint8_t  kind;          // 0 = overlay 1b->2b, 1 = cold 1b->perm 2b pair-swap, 2 = overlay 2b->perm 2b D2D pair-swap
    int      vic_L;
    int      vic_e;
    int32_t  vic_x2_sid;
    int32_t  new_x1_sid;
    int32_t  src_x1_sid;
    int32_t  d2d_src_vsid;
    int      d2d_kv_idx;
    size_t   x1_bytes_read;
    uint32_t crc_ok_add;
    int      x2_io_ok[2];
    int      x1_io_ok[2];
    int      x1_ok;
};

static constexpr int S8_LM_MAX_STAGE = 48;

struct s8_lm_io_task {
    int      wave;
    int      fd;
    int64_t  foff;
    uint32_t tid;
};

struct s8_full_livemix_state {
    const s8_tier_model* owner = nullptr;
    int      enabled = 0;
    int      x1_cap = 0;
    int      x1_resident_cap = 0;
    int      x1_active = 0;
    uint8_t* d_x1_pool[2] = {nullptr, nullptr};
    size_t   x1_pool_bytes[2] = {0, 0};

    uint8_t* h_x1_stage_raw = nullptr;
    uint8_t* h_x1_stage = nullptr;
    int      h_x1_stage_reg = 0;

    std::vector<uint8_t> is_arena_tail;
    std::vector<int32_t> x1_exp_slot;
    std::vector<float>   prior;
    std::vector<float>   short_sc;
    std::vector<float>   pf_tail_g2;
    std::vector<uint8_t> exp_inflight;
    int                  pf_keep_ws_cap = 0;
    int                  pf_mid_arq_kicked = 0;

    std::vector<int32_t>         free_x1;
    std::vector<int32_t>         free_x2;
    std::vector<s8_lm_quar_item> quar_x1;
    std::vector<s8_lm_quar_item> quar_x2;
    std::vector<s8_lm_job_ext>   job_ext;

    int             n_io_helpers = 0;
    pthread_t       io_th[15];
    pthread_mutex_t io_mu;
    pthread_cond_t  io_cv_go;
    pthread_cond_t  io_cv_done;
    int             io_stop = 0;
    int             io_gen = 0;
    int             io_active = 0;
    std::atomic<size_t> io_next_task{0};
    size_t          io_total_tasks = 0;
    std::vector<s8_lm_io_task> io_tasks;
    s8_tier_model*  io_S = nullptr;

    cudaEvent_t          pair_ev[S8_LM_MAX_STAGE] = {nullptr};
    std::atomic<int>     pair_rem_io[S8_LM_MAX_STAGE];
    std::atomic<uint8_t> pair_state[S8_LM_MAX_STAGE];
    int                  pair_stream_active = 0;

    uint64_t stat_pair_swaps = 0;
    uint64_t stat_d2d_upgrades = 0;
    uint64_t stat_ov_promotes = 0;
    uint64_t stat_arq_vic_evicts = 0;
    uint64_t stat_early_commits = 0;
};

static s8_full_livemix_state g_s8_lm;

struct s8_dyn_ctrl_state {
    int    dyn_on = 1;
    int    max_x2_promote = S8_LM_MAX_STAGE;
    int    cur_dyn_promote = 32;
    int    cur_kv_pos = 0;
    double last_step_ts_ms = 0.0;
    double ema_step_ms = 42.0;
    double ema_io_pair_ms = 0.95;
};

static s8_dyn_ctrl_state g_s8_dyn;

static int s8t_x1_compute_dyn_promote(s8_tier_model* S, int M_rows, int is_pf_wave) {
    const int base_cap = std::max(1, S ? S->cfg.x2_promote_per_step : 32);
    const int hw_lim   = S && S->x2_stage_slots > 0 ? std::min(S8_LM_MAX_STAGE, S->x2_stage_slots) : S8_LM_MAX_STAGE;
    const int max_cap  = std::max(base_cap, std::min(hw_lim, g_s8_dyn.max_x2_promote));
    if (!g_s8_dyn.dyn_on || max_cap <= base_cap) {
        g_s8_dyn.cur_dyn_promote = base_cap;
        return base_cap;
    }
    double io_ms = 0.95;
    if (S) {
        pthread_mutex_lock(&S->x2_bg_mu);
        io_ms = std::max(0.20, g_s8_dyn.ema_io_pair_ms);
        pthread_mutex_unlock(&S->x2_bg_mu);
    }
    int want = base_cap;
    if (is_pf_wave || M_rows >= 256) {
        if (M_rows >= 1024) {
            want = max_cap;
        } else {
            const double f = std::max(0.0, std::min(1.0, (double)(M_rows - 128) / 896.0));
            want = base_cap + (int)llround(f * (double)(max_cap - base_cap));
        }
    } else {
        const double ref_step_ms = (S && S->world == 4) ? 40.0 : 32.0;
        const double step_ratio = (ref_step_ms > 1.0) ? (g_s8_dyn.ema_step_ms / ref_step_ms) : 1.0;
        int time_bonus = 0;
        if (step_ratio > 1.06) {
            time_bonus = (int)llround((step_ratio - 1.0) * (double)base_cap);
        }
        int pos_bonus = 0;
        if (g_s8_dyn.cur_kv_pos >= 8192) {
            const double pf = std::min(1.0, (double)(g_s8_dyn.cur_kv_pos - 8192) / 122880.0);
            pos_bonus = (int)llround(pf * (double)(max_cap - base_cap));
        }
        const int m_bonus = (M_rows > 1) ? std::min(max_cap - base_cap, (M_rows - 1) * 2) : 0;
        want = base_cap + std::max(time_bonus, pos_bonus) + m_bonus;
        if (want > max_cap) want = max_cap;
        const int io_fit = (int)(0.88 * g_s8_dyn.ema_step_ms / io_ms);
        want = std::min(want, std::max(base_cap, io_fit));
    }
    if (want < base_cap) want = base_cap;
    if (want > max_cap) want = max_cap;
    g_s8_dyn.cur_dyn_promote = want;
    return want;
}

static inline bool s8t_lm_active(const s8_tier_model* S) {
    return S && g_s8_lm.enabled && g_s8_lm.owner == S;
}

static inline uint8_t* s8t_lm_x1_slot_dev_ptr(int32_t x1_sid, int h) {
    if (!g_s8_lm.enabled || x1_sid < 0 || x1_sid >= g_s8_lm.x1_cap || h < 0 || h >= 2 || !g_s8_lm.d_x1_pool[h])
        return nullptr;
    const size_t stride = (h == 1) ? K31_S8_X1_COMPACT_H1_B : K31_S8_X1_PAYLOAD_B;
    return g_s8_lm.d_x1_pool[h] + (size_t)x1_sid * stride;
}

static void s8t_lm_run_io_tasks(s8_tier_model* S) {
    const size_t n = S->x2_jobs.size();
    const bool use_ext = (s8t_lm_active(S) && g_s8_lm.job_ext.size() == n);
    const bool use_sorted = !g_s8_lm.io_tasks.empty();
    const size_t n_tasks = use_sorted ? g_s8_lm.io_tasks.size() : g_s8_lm.io_total_tasks;
    for (;;) {
        const size_t idx = g_s8_lm.io_next_task.fetch_add(1, std::memory_order_relaxed);
        if (idx >= n_tasks) break;
        const size_t tid = use_sorted ? (size_t)g_s8_lm.io_tasks[idx].tid : idx;
        const size_t i = tid >> 2;
        const int sub = (int)(tid & 3u);
        [&]() {
            if (i >= n || (int)i >= S->x2_stage_slots) return;
            s8_tier_model::s8_x2_async_job& jb = S->x2_jobs[i];
            if (!use_ext) {
                if (sub >= S->n_halves) return;
                if (jb.layer < 1 || jb.layer >= K31_LAYERS || jb.expert < 0 || jb.expert >= K31_E ||
                    jb.slot_id < 0 || jb.slot_id >= S->x2_tot_slots ||
                    ((size_t)jb.slot_id < S->x2_slot_usable.size() && !S->x2_slot_usable[(size_t)jb.slot_id])) return;
                const int h = sub;
                s8_layer_tier* Th = (h == 0) ? S->layers[jb.layer] : S->layers_h1[jb.layer];
                if (!Th || Th->x2_fd < 0) return;
                uint8_t* hbuf = S->h_x2_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X2_RECORD_B;
                const int64_t foff = (int64_t)jb.expert * (int64_t)K31_S8_X2_RECORD_B;
                if (s8t_pread_full(Th->x2_fd, hbuf, K31_S8_X2_RECORD_B, foff) != 0) return;
                if (!Th->x2_o_direct) posix_fadvise(Th->x2_fd, (off_t)foff, (off_t)K31_S8_X2_RECORD_B, POSIX_FADV_DONTNEED);
                if (S->cfg.verify_runtime_crc && s8_verify_x2_record(hbuf, jb.layer, jb.expert, Th->slice) != 0) {
                    fprintf(stderr, "s8_tier_x1: RUNTIME X2 CRC64 MISMATCH at L%02d e%d s%d!\n", jb.layer, jb.expert, Th->slice);
                    return;
                }
                if (jb.slot_id < S->x2_cap && h == 1 && S->h1_scale_dedup) s8_pack_x2_compact_h1(hbuf, hbuf);
                __atomic_fetch_add(&jb.ok, 1, __ATOMIC_RELAXED);
                return;
            }

            s8_lm_job_ext& ext = g_s8_lm.job_ext[i];
            if (sub < 2) {
                const int h = sub;
                if (h >= S->n_halves) { ext.x2_io_ok[h] = 1; return; }
                if (ext.kind == 2 || (ext.kind == 1 && ext.d2d_kv_idx >= 0)) {
                    ext.x2_io_ok[h] = 1;
                    return;
                }
                if (jb.layer < 1 || jb.layer >= K31_LAYERS || jb.expert < 0 || jb.expert >= K31_E ||
                    jb.slot_id < 0 || jb.slot_id >= S->x2_tot_slots ||
                    ((size_t)jb.slot_id < S->x2_slot_usable.size() && !S->x2_slot_usable[(size_t)jb.slot_id])) return;
                s8_layer_tier* Th = (h == 0) ? S->layers[jb.layer] : S->layers_h1[jb.layer];
                if (!Th || Th->x2_fd < 0) return;
                uint8_t* hbuf = S->h_x2_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X2_RECORD_B;
                const int64_t foff = (int64_t)jb.expert * (int64_t)K31_S8_X2_RECORD_B;
                if (s8t_pread_full(Th->x2_fd, hbuf, K31_S8_X2_RECORD_B, foff) != 0) return;
                if (!Th->x2_o_direct) posix_fadvise(Th->x2_fd, (off_t)foff, (off_t)K31_S8_X2_RECORD_B, POSIX_FADV_DONTNEED);
                if (S->cfg.verify_runtime_crc) {
                    if (s8_verify_x2_record(hbuf, jb.layer, jb.expert, Th->slice) != 0) {
                        fprintf(stderr, "s8_tier_x1: RUNTIME X2 CRC64 MISMATCH at L%02d e%d s%d!\n", jb.layer, jb.expert, Th->slice);
                        return;
                    }
                    __atomic_fetch_add(&ext.crc_ok_add, 1u, __ATOMIC_RELAXED);
                }
                if (jb.slot_id < S->x2_cap && h == 1 && S->h1_scale_dedup) s8_pack_x2_compact_h1(hbuf, hbuf);
                ext.x2_io_ok[h] = 1;
            } else {
                const int h = sub - 2;
                if (ext.kind == 0 || h >= S->n_halves) { ext.x1_io_ok[h] = 1; return; }
                if (ext.vic_L < 1 || ext.vic_L >= K31_LAYERS || ext.vic_e < 0 || ext.vic_e >= K31_E ||
                    ext.new_x1_sid < 0 || ext.new_x1_sid >= g_s8_lm.x1_cap || !g_s8_lm.h_x1_stage) return;
                s8_layer_tier* Th = (h == 0) ? S->layers[ext.vic_L] : S->layers_h1[ext.vic_L];
                if (!Th || Th->x3_fd < 0) return;
                uint8_t* h1buf = g_s8_lm.h_x1_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X1_RECORD_B;
                const int64_t foff = (int64_t)ext.vic_e * (int64_t)K31_S8_X1_RECORD_B;
                if (s8t_pread_full(Th->x3_fd, h1buf, K31_S8_X1_RECORD_B, foff) != 0) return;
                if (!Th->x3_o_direct) posix_fadvise(Th->x3_fd, (off_t)foff, (off_t)K31_S8_X1_RECORD_B, POSIX_FADV_DONTNEED);
                if (S->cfg.verify_runtime_crc) {
                    if (s8_verify_x1_record(h1buf, ext.vic_L, ext.vic_e, Th->slice) != 0) {
                        fprintf(stderr, "s8_tier_x1: RUNTIME X1 CRC64 MISMATCH at L%02d e%d s%d!\n", ext.vic_L, ext.vic_e, Th->slice);
                        return;
                    }
                    __atomic_fetch_add(&ext.crc_ok_add, 1u, __ATOMIC_RELAXED);
                }
                if (h == 1 && S->h1_scale_dedup) s8_pack_x1_compact_h1(h1buf, h1buf);
                ext.x1_io_ok[h] = 1;
            }
        }();
        if (use_sorted && i < (size_t)S8_LM_MAX_STAGE) {
            if (g_s8_lm.pair_rem_io[i].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                pthread_mutex_lock(&g_s8_lm.io_mu);
                pthread_cond_signal(&g_s8_lm.io_cv_done);
                pthread_mutex_unlock(&g_s8_lm.io_mu);
            }
        }
    }
}

static void* s8t_lm_io_helper_thread(void* /*arg*/) {
    int seen_gen = 0;
    pthread_mutex_lock(&g_s8_lm.io_mu);
    while (!g_s8_lm.io_stop) {
        while (!g_s8_lm.io_stop && g_s8_lm.io_gen == seen_gen) {
            pthread_cond_wait(&g_s8_lm.io_cv_go, &g_s8_lm.io_mu);
        }
        if (g_s8_lm.io_stop) break;
        seen_gen = g_s8_lm.io_gen;
        s8_tier_model* S = g_s8_lm.io_S;
        pthread_mutex_unlock(&g_s8_lm.io_mu);

        if (S) s8t_lm_run_io_tasks(S);

        pthread_mutex_lock(&g_s8_lm.io_mu);
        g_s8_lm.io_active--;
        if (g_s8_lm.io_active == 0) pthread_cond_signal(&g_s8_lm.io_cv_done);
    }
    pthread_mutex_unlock(&g_s8_lm.io_mu);
    return nullptr;
}

static void s8t_lm_init_io_helpers(void) {
    if (g_s8_lm.n_io_helpers > 0) return;
    pthread_mutex_init(&g_s8_lm.io_mu, nullptr);
    pthread_cond_init(&g_s8_lm.io_cv_go, nullptr);
    pthread_cond_init(&g_s8_lm.io_cv_done, nullptr);
    g_s8_lm.io_stop = 0;
    g_s8_lm.io_gen = 0;
    g_s8_lm.io_active = 0;
    g_s8_lm.io_S = nullptr;
    int nth = 8;
    if (const char* ev = getenv("K31_LM_IO_THREADS")) {
        nth = std::max(1, std::min(15, atoi(ev)));
    }
    for (int t = 0; t < nth; t++) {
        if (pthread_create(&g_s8_lm.io_th[t], nullptr, s8t_lm_io_helper_thread, nullptr) == 0) {
            g_s8_lm.n_io_helpers++;
        } else {
            break;
        }
    }
}

static void s8t_lm_free_all(const s8_tier_model* S) {
    if (g_s8_lm.owner != S && g_s8_lm.owner != nullptr) return;
    if (g_s8_lm.n_io_helpers > 0) {
        pthread_mutex_lock(&g_s8_lm.io_mu);
        g_s8_lm.io_stop = 1;
        pthread_cond_broadcast(&g_s8_lm.io_cv_go);
        pthread_mutex_unlock(&g_s8_lm.io_mu);
        for (int t = 0; t < g_s8_lm.n_io_helpers; t++) pthread_join(g_s8_lm.io_th[t], nullptr);
        pthread_mutex_destroy(&g_s8_lm.io_mu);
        pthread_cond_destroy(&g_s8_lm.io_cv_go);
        pthread_cond_destroy(&g_s8_lm.io_cv_done);
        g_s8_lm.n_io_helpers = 0;
    }
    s8t_free_mapped_4k(g_s8_lm.h_x1_stage_raw, g_s8_lm.h_x1_stage_reg);
    g_s8_lm.h_x1_stage_raw = g_s8_lm.h_x1_stage = nullptr;
    g_s8_lm.h_x1_stage_reg = 0;
    for (int h = 0; h < 2; h++) {
        if (g_s8_lm.d_x1_pool[h]) { cudaFree(g_s8_lm.d_x1_pool[h]); g_s8_lm.d_x1_pool[h] = nullptr; }
        g_s8_lm.x1_pool_bytes[h] = 0;
    }
    g_s8_lm.is_arena_tail.clear();
    g_s8_lm.x1_exp_slot.clear();
    g_s8_lm.prior.clear();
    g_s8_lm.exp_inflight.clear();
    g_s8_lm.free_x1.clear();
    g_s8_lm.free_x2.clear();
    g_s8_lm.quar_x1.clear();
    g_s8_lm.quar_x2.clear();
    g_s8_lm.job_ext.clear();
    g_s8_lm.io_tasks.clear();
    for (int i = 0; i < S8_LM_MAX_STAGE; i++) {
        if (g_s8_lm.pair_ev[i]) {
            cudaEventDestroy(g_s8_lm.pair_ev[i]);
            g_s8_lm.pair_ev[i] = nullptr;
        }
        g_s8_lm.pair_rem_io[i].store(0, std::memory_order_relaxed);
        g_s8_lm.pair_state[i].store(0, std::memory_order_relaxed);
    }
    g_s8_lm.pair_stream_active = 0;
    g_s8_lm.x1_cap = g_s8_lm.x1_resident_cap = g_s8_lm.x1_active = 0;
    g_s8_lm.stat_pair_swaps = g_s8_lm.stat_d2d_upgrades = g_s8_lm.stat_ov_promotes = g_s8_lm.stat_arq_vic_evicts = g_s8_lm.stat_early_commits = 0;
    g_s8_lm.enabled = 0;
    g_s8_lm.owner = nullptr;
}

static void* s8t_x2_bg_worker(void* arg) {
    s8_tier_model* S = reinterpret_cast<s8_tier_model*>(arg);
    cudaSetDevice(S->x2_cuda_dev);
    pthread_mutex_lock(&S->x2_bg_mu);
    while (!S->x2_bg_stop) {
        while (!S->x2_bg_stop && (!S->x2_bg_busy || S->x2_bg_done)) {
            pthread_cond_wait(&S->x2_bg_cv, &S->x2_bg_mu);
        }
        if (S->x2_bg_stop) break;
        const size_t n = S->x2_jobs.size();
        pthread_mutex_unlock(&S->x2_bg_mu);

        const double t_bg0 = s8t_now_ms();
        const bool use_lm = (s8t_lm_active(S) && g_s8_lm.job_ext.size() == n && n <= (size_t)S8_LM_MAX_STAGE);
        if (use_lm) {
            g_s8_lm.io_tasks.clear();
            g_s8_lm.io_tasks.reserve(n * 4u);
            for (size_t i = 0; i < n; i++) {
                if (!g_s8_lm.pair_ev[i]) {
                    cudaEventCreateWithFlags(&g_s8_lm.pair_ev[i], cudaEventDisableTiming);
                }
                s8_tier_model::s8_x2_async_job& jb = S->x2_jobs[i];
                jb.bytes_read = 0;
                jb.ok = 0;
                s8_lm_job_ext& ext = g_s8_lm.job_ext[i];
                ext.x1_bytes_read = 0;
                ext.crc_ok_add = 0;
                ext.x2_io_ok[0] = ext.x2_io_ok[1] = 0;
                ext.x1_io_ok[0] = ext.x1_io_ok[1] = 0;
                ext.x1_ok = 0;
                if ((int)i >= S->x2_stage_slots) {
                    g_s8_lm.pair_rem_io[i].store(0, std::memory_order_relaxed);
                    continue;
                }

                int rem_io = 0;
                const int wave = (int)(i >> 2);
                for (int h = 0; h < 2; h++) {
                    if (h >= S->n_halves || ext.kind == 2 || (ext.kind == 1 && ext.d2d_kv_idx >= 0)) {
                        ext.x2_io_ok[h] = 1;
                    } else if (jb.layer >= 1 && jb.layer < K31_LAYERS && jb.expert >= 0 && jb.expert < K31_E &&
                               jb.slot_id >= 0 && jb.slot_id < S->x2_tot_slots &&
                               ((size_t)jb.slot_id >= S->x2_slot_usable.size() || S->x2_slot_usable[(size_t)jb.slot_id])) {
                        s8_layer_tier* Th = (h == 0) ? S->layers[jb.layer] : S->layers_h1[jb.layer];
                        if (Th && Th->x2_fd >= 0) {
                            g_s8_lm.io_tasks.push_back({wave, Th->x2_fd, (int64_t)jb.expert * (int64_t)K31_S8_X2_RECORD_B, (uint32_t)((i << 2) | (size_t)h)});
                            rem_io++;
                        }
                    }

                    if (ext.kind == 0 || h >= S->n_halves) {
                        ext.x1_io_ok[h] = 1;
                    } else if (ext.vic_L >= 1 && ext.vic_L < K31_LAYERS && ext.vic_e >= 0 && ext.vic_e < K31_E &&
                               ext.new_x1_sid >= 0 && ext.new_x1_sid < g_s8_lm.x1_cap && g_s8_lm.h_x1_stage) {
                        s8_layer_tier* Th = (h == 0) ? S->layers[ext.vic_L] : S->layers_h1[ext.vic_L];
                        if (Th && Th->x3_fd >= 0) {
                            g_s8_lm.io_tasks.push_back({wave, Th->x3_fd, (int64_t)ext.vic_e * (int64_t)K31_S8_X1_RECORD_B, (uint32_t)((i << 2) | (size_t)(2 + h))});
                            rem_io++;
                        }
                    }
                }
                g_s8_lm.pair_rem_io[i].store(rem_io, std::memory_order_relaxed);
            }
            // Group into 4-pair top-priority micro-waves and sort by LBA within each wave so pairs complete & stream H2D continuously!
            std::sort(g_s8_lm.io_tasks.begin(), g_s8_lm.io_tasks.end(), [](const s8_lm_io_task& a, const s8_lm_io_task& b) {
                if (a.wave != b.wave) return a.wave < b.wave;
                return (a.fd != b.fd) ? (a.fd < b.fd) : (a.foff < b.foff);
            });
            g_s8_lm.io_next_task.store(0, std::memory_order_release);
            g_s8_lm.io_total_tasks = g_s8_lm.io_tasks.size();
            if (!g_s8_lm.io_tasks.empty()) {
                if (g_s8_lm.n_io_helpers > 0) {
                    pthread_mutex_lock(&g_s8_lm.io_mu);
                    g_s8_lm.io_S = S;
                    g_s8_lm.io_active = g_s8_lm.n_io_helpers;
                    g_s8_lm.io_gen++;
                    pthread_cond_broadcast(&g_s8_lm.io_cv_go);
                    pthread_mutex_unlock(&g_s8_lm.io_mu);
                } else {
                    s8t_lm_run_io_tasks(S);
                }
            }

            uint8_t dma_done[S8_LM_MAX_STAGE] = {0};
            size_t dma_cnt = 0;
            auto enqueue_ready_pairs = [&]() {
                for (size_t i = 0; i < n; i++) {
                    if (dma_done[i]) continue;
                    if (g_s8_lm.pair_rem_io[i].load(std::memory_order_acquire) > 0) continue;
                    dma_done[i] = 1;
                    dma_cnt++;
                    s8_tier_model::s8_x2_async_job& jb = S->x2_jobs[i];
                    s8_lm_job_ext& ext = g_s8_lm.job_ext[i];
                    if ((int)i >= S->x2_stage_slots) {
                        g_s8_lm.pair_state[i].store(2, std::memory_order_release);
                        continue;
                    }
                    int x2_ok = ext.x2_io_ok[0] && (S->n_halves < 2 || ext.x2_io_ok[1]);
                    if (x2_ok) {
                        if (ext.kind == 2) {
                            for (int h = 0; h < S->n_halves; h++) {
                                const uint8_t* dsrc = s8t_x2_slot_dev_ptr(S, ext.d2d_src_vsid, h);
                                if (!dsrc || s8t_copy_x2_to_slot_async(S, jb.slot_id, h, dsrc, cudaMemcpyDeviceToDevice, S->x2_copy_s) != cudaSuccess) {
                                    x2_ok = 0; break;
                                }
                            }
                        } else if (ext.kind == 1 && ext.d2d_kv_idx >= 0) {
                            for (int h = 0; h < S->n_halves; h++) {
                                const uint8_t* dsrc = s8t_kv_x2_slab_dev_ptr(ext.d2d_kv_idx, h);
                                if (!dsrc || s8t_copy_x2_to_slot_async(S, jb.slot_id, h, dsrc, cudaMemcpyDeviceToDevice, S->x2_copy_s) != cudaSuccess) {
                                    x2_ok = 0; break;
                                }
                            }
                        } else {
                            for (int h = 0; h < S->n_halves; h++) {
                                uint8_t* dp = s8t_x2_slot_dev_ptr(S, jb.slot_id, h);
                                const uint8_t* hbuf = S->h_x2_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X2_RECORD_B;
                                const size_t cp_b = (jb.slot_id < S->x2_cap && h == 1 && S->h1_scale_dedup)
                                    ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
                                if (!dp || cudaMemcpyAsync(dp, hbuf, cp_b, cudaMemcpyHostToDevice, S->x2_copy_s) != cudaSuccess) {
                                    x2_ok = 0; break;
                                }
                                jb.bytes_read += K31_S8_X2_RECORD_B;
                            }
                        }
                    }
                    jb.ok = x2_ok;
                    if (ext.kind == 0) {
                        ext.x1_ok = 1;
                    } else {
                        int x1_ok = x2_ok && ext.x1_io_ok[0] && (S->n_halves < 2 || ext.x1_io_ok[1]);
                        if (x1_ok) {
                            for (int h = 0; h < S->n_halves; h++) {
                                uint8_t* dp1 = s8t_lm_x1_slot_dev_ptr(ext.new_x1_sid, h);
                                const uint8_t* h1buf = g_s8_lm.h_x1_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X1_RECORD_B;
                                const size_t cp1_b = (h == 1 && S->h1_scale_dedup) ? K31_S8_X1_COMPACT_H1_B : K31_S8_X1_PAYLOAD_B;
                                if (!dp1 || cudaMemcpyAsync(dp1, h1buf, cp1_b, cudaMemcpyHostToDevice, S->x2_copy_s) != cudaSuccess) {
                                    x1_ok = 0; break;
                                }
                                ext.x1_bytes_read += K31_S8_X1_RECORD_B;
                            }
                        }
                        ext.x1_ok = x1_ok;
                        if (!x1_ok) jb.ok = 0;
                    }
                    if (jb.ok && ext.x1_ok && g_s8_lm.pair_ev[i]) {
                        cudaEventRecord(g_s8_lm.pair_ev[i], S->x2_copy_s);
                        g_s8_lm.pair_state[i].store(1, std::memory_order_release);
                    } else {
                        g_s8_lm.pair_state[i].store(2, std::memory_order_release);
                    }
                }
            };

            while (dma_cnt < n) {
                enqueue_ready_pairs();
                if (dma_cnt >= n) break;
                pthread_mutex_lock(&g_s8_lm.io_mu);
                bool any_ready = (g_s8_lm.io_active == 0);
                for (size_t i = 0; !any_ready && i < n; i++) {
                    if (!dma_done[i] && g_s8_lm.pair_rem_io[i].load(std::memory_order_acquire) <= 0) any_ready = true;
                }
                if (!any_ready) {
                    pthread_cond_wait(&g_s8_lm.io_cv_done, &g_s8_lm.io_mu);
                }
                pthread_mutex_unlock(&g_s8_lm.io_mu);
            }
            if (g_s8_lm.n_io_helpers > 0) {
                pthread_mutex_lock(&g_s8_lm.io_mu);
                while (g_s8_lm.io_active > 0) pthread_cond_wait(&g_s8_lm.io_cv_done, &g_s8_lm.io_mu);
                pthread_mutex_unlock(&g_s8_lm.io_mu);
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                s8_tier_model::s8_x2_async_job& jb = S->x2_jobs[i];
                jb.bytes_read = 0;
                jb.ok = 0;
                if (jb.layer < 1 || jb.layer >= K31_LAYERS || jb.expert < 0 || jb.expert >= K31_E ||
                    jb.slot_id < 0 || jb.slot_id >= S->x2_tot_slots || (int)i >= S->x2_stage_slots ||
                    ((size_t)jb.slot_id < S->x2_slot_usable.size() && !S->x2_slot_usable[(size_t)jb.slot_id])) {
                    continue;
                }
                int ok = 1;
                for (int h = 0; h < S->n_halves; h++) {
                    s8_layer_tier* Th = (h == 0) ? S->layers[jb.layer] : S->layers_h1[jb.layer];
                    uint8_t* dp = s8t_x2_slot_dev_ptr(S, jb.slot_id, h);
                    if (!Th || Th->x2_fd < 0 || !dp) { ok = 0; break; }
                    uint8_t* hbuf = S->h_x2_stage + ((size_t)h * (size_t)S->x2_stage_slots + i) * K31_S8_X2_RECORD_B;
                    const int64_t foff = (int64_t)jb.expert * (int64_t)K31_S8_X2_RECORD_B;
                    if (s8t_pread_full(Th->x2_fd, hbuf, K31_S8_X2_RECORD_B, foff) != 0) { ok = 0; break; }
                    if (!Th->x2_o_direct) {
                        posix_fadvise(Th->x2_fd, (off_t)foff, (off_t)K31_S8_X2_RECORD_B, POSIX_FADV_DONTNEED);
                    }
                    if (S->cfg.verify_runtime_crc) {
                        if (s8_verify_x2_record(hbuf, jb.layer, jb.expert, Th->slice) != 0) {
                            fprintf(stderr, "s8_tier_x1: RUNTIME X2 CRC64 MISMATCH at L%02d e%d s%d!\n",
                                    jb.layer, jb.expert, Th->slice);
                            ok = 0;
                            break;
                        }
                        S->x2_stat_crc_ok++;
                    }
                    if (jb.slot_id < S->x2_cap && h == 1 && S->h1_scale_dedup) {
                        s8_pack_x2_compact_h1(hbuf, hbuf);
                        if (cudaMemcpyAsync(dp, hbuf, K31_S8_X2_COMPACT_H1_B, cudaMemcpyHostToDevice, S->x2_copy_s) != cudaSuccess) {
                            ok = 0;
                            break;
                        }
                    } else {
                        if (cudaMemcpyAsync(dp, hbuf, K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, S->x2_copy_s) != cudaSuccess) {
                            ok = 0;
                            break;
                        }
                    }
                    jb.bytes_read += K31_S8_X2_RECORD_B;
                }
                jb.ok = ok;
            }
        }
        cudaEventRecord(S->x2_upload_ev, S->x2_copy_s);
        const double dt_bg_ms = s8t_now_ms() - t_bg0;

        pthread_mutex_lock(&S->x2_bg_mu);
        if (n >= 2 && dt_bg_ms > 0.05) {
            const double per_pair = std::max(0.15, std::min(10.0, dt_bg_ms / (double)n));
            g_s8_dyn.ema_io_pair_ms = 0.80 * g_s8_dyn.ema_io_pair_ms + 0.20 * per_pair;
        }
        S->x2_bg_done = 1;
        pthread_cond_broadcast(&S->x2_bg_cv);
    }
    pthread_mutex_unlock(&S->x2_bg_mu);
    return nullptr;
}

static void s8t_write_x1_live_snapshot(const s8_tier_model* S, const k31_model* m) {
    if (!S || S->rank != 0 || S->x2_live_state_path.empty() || (m && m->arq)) return;
    struct __attribute__((packed)) {
        char     magic[8];
        uint32_t base_bits;
        uint32_t is_234;
        uint32_t n_total;
        uint32_t n_r2;
        uint32_t cap_r2;
        uint32_t n_r1;
        uint32_t cap_r1;
        uint32_t _pad;
        uint64_t step;
        uint64_t hits_r2;
        uint64_t hits_r1;
        uint64_t hits_base;
        uint64_t promotes;
        uint64_t upgrades;
        uint64_t demotes;
        uint64_t evictions;
        uint8_t  bits[K31_LAYERS * K31_E];
    } snap;
    memset(&snap, 0, sizeof(snap));
    memcpy(snap.magic, "ARQLIVE1", 8);
    snap.base_bits = 1;
    snap.is_234    = 0;
    snap.n_total   = (uint32_t)(S->n_layers_loaded * K31_E);
    snap._pad      = ((uint32_t)(S->world & 0xFF) << 24) | ((uint32_t)snap.n_total & 0x00FFFFFFu);
    snap.step      = S->x2_stat_steps;
    snap.hits_base = S->x2_stat_hits_2b;
    snap.promotes  = S->x2_stat_promotes;
    snap.evictions = S->x2_stat_evictions;
    uint32_t nx2 = 0;
    for (size_t k = K31_E; k < (size_t)K31_LAYERS * K31_E; k++) {
        const uint8_t is2 = (k < S->x2_resident.size() && S->x2_resident[k]) ? 1 : 0;
        snap.bits[k] = is2 ? 2 : 1;
        if (is2) nx2++;
    }
    memcpy(snap.bits + 16, "X1POOL01", 8);
    uint32_t cap2 = (uint32_t)std::max((int)nx2, S->n_static_x2 + S->x2_resident_cap + S->x2_lent_usable_cap);
    memcpy(snap.bits + 24, &nx2, 4);
    memcpy(snap.bits + 28, &cap2, 4);
    memcpy(snap.bits + 32, &S->x2_stat_hits_1b, 8);
    memcpy(snap.bits + 40, &S->x2_stat_promotes, 8);

    const std::string tmp = S->x2_live_state_path + ".tmp";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&snap);
    size_t rem = sizeof(snap);
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) { close(fd); unlink(tmp.c_str()); return; }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    close(fd);
    if (rename(tmp.c_str(), S->x2_live_state_path.c_str()) != 0) unlink(tmp.c_str());
}

} // namespace

s8_tier_config s8_tier_default_config(void) {
    s8_tier_config c;
    const int bb_env = getenv("K31_S8_BASE_BITS") ? atoi(getenv("K31_S8_BASE_BITS")) : 3;
    c.base_bits = (bb_env == 1) ? 1 : ((bb_env == 2) ? 2 : 3);
    if (c.base_bits <= 2) {
        c.n_mx4_per_layer  = 0;
        c.n_warm_per_layer = K31_E; // 896 / 896 = 100% VRAM resident base (1-bit: 89.01 GB/rank on TP4; 2-bit: 87.05 GB/rank on TP8)
        c.n_ring_per_layer = 0;
    } else {
        c.n_mx4_per_layer  = -1;    // -1 => use K31_XMIX count if set, else 120
        c.n_warm_per_layer = 328;   // 120 + 328 + 128 = 576 / 896 (64.3% VRAM resident)
        c.n_ring_per_layer = 128;
    }
    c.stage_cap           = 32;
    c.max_decode_M        = 16;
    c.demand_prefill_M    = 256;
    c.io_threads          = (c.base_bits == 1) ? 10 : 4;
    c.verify_runtime_crc  = 1;
    c.x2_static_mb        = 0;
    c.x2_budget_mb        = 5000;
    c.x2_promote_per_step = 4;
    c.x2_admit_hits       = 2;
    c.x1_prefill_x2       = 0;
    c.x1_prefill_cov      = 0.955f;

    if (const char* e = getenv("K31_S8_MX4_PER_L"))           c.n_mx4_per_layer = atoi(e);
    if (const char* e = getenv("K31_S8_WARM_PER_L"))          c.n_warm_per_layer = std::max(0, atoi(e));
    if (const char* e = getenv("K31_S8_RING_PER_L"))          c.n_ring_per_layer = std::max(0, atoi(e));
    if (const char* e = getenv("K31_S8_STAGE_CAP"))           c.stage_cap = std::max(16, atoi(e));
    if (const char* e = getenv("K31_S8_DECODE_MAX_M"))        c.max_decode_M = std::max(1, atoi(e));
    if (const char* e = getenv("K31_S8_DEMAND_PF_M"))         c.demand_prefill_M = std::max(0, atoi(e));
    if (const char* e = getenv("K31_S8_IO_THREADS"))          c.io_threads = std::max(1, std::min(16, atoi(e)));
    if (const char* e = getenv("K31_S8_RUNTIME_CRC"))         c.verify_runtime_crc = atoi(e) ? 1 : 0;
    if (const char* e = getenv("K31_S8_X2_STATIC_MB"))        c.x2_static_mb = std::max(0, atoi(e));
    if (const char* e = getenv("K31_S8_X2_BUDGET_MB"))        c.x2_budget_mb = std::max(0, atoi(e));
    if (const char* e = getenv("K31_S8_X2_PROMOTE_PER_STEP")) c.x2_promote_per_step = std::max(1, std::min(S8_LM_MAX_STAGE, atoi(e)));
    if (const char* e = getenv("K31_S8_X2_ADMIT_HITS"))       c.x2_admit_hits = std::max(1, atoi(e));
    if (const char* e = getenv("K31_S8_X1_PREFILL_X2")) {
        const int v = atoi(e);
        c.x1_prefill_x2 = (v <= 0) ? 0 : ((v == 1) ? 160 : std::min(K31_E, std::max(16, v)));
    }
    if (const char* e = getenv("K31_S8_X1_PREFILL_COV")) {
        const float fc = (float)atof(e);
        if (fc > 0.1f && fc <= 1.0f) c.x1_prefill_cov = fc;
    }
    return c;
}

// ---- Parallel Startup Loader Job for Pool A (MXFP4 + Warm EXL3-2/3) + Pool B Prewarm Ring ----
namespace {
struct s8t_load_item {
    int      is_mx4;
    int      base_bits;
    int      fd;
    int64_t  file_off;
    size_t   rec_bytes;
    size_t   pay_bytes;
    int      L, e, slice;
    uint8_t* h_dst;     // non-null => read directly into mapped ring slot
    uint8_t* d_dst;     // non-null & h_dst==null => read into thread staging, verify CRC64, copy payload to d_dst
    int      compact_h1;// 1 => pack compact Half-1 X1/X2 layout after full CRC64 verification
};

struct s8t_load_ctx {
    const s8t_load_item* items;
    int n_items;
    std::atomic<int> next_idx;
    std::atomic<int> err_count;
    int cuda_dev;
};

static void* s8t_loader_thread(void* arg) {
    s8t_load_ctx* ctx = reinterpret_cast<s8t_load_ctx*>(arg);
    cudaSetDevice(ctx->cuda_dev);
    void* raw_buf = nullptr;
    if (posix_memalign(&raw_buf, K31_S8_ALIGN, K31_S8_MX4_RECORD_B) != 0) {
        ctx->err_count.fetch_add(1);
        return nullptr;
    }
    for (;;) {
        int idx = ctx->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= ctx->n_items || ctx->err_count.load(std::memory_order_relaxed) > 0) break;
        const s8t_load_item& it = ctx->items[idx];
        uint8_t* target = it.h_dst ? it.h_dst : reinterpret_cast<uint8_t*>(raw_buf);
        if (s8t_pread_full(it.fd, target, it.rec_bytes, it.file_off) != 0) {
            fprintf(stderr, "s8_tier_load: pread failed L%02d e%d (mx4=%d): %s\n",
                    it.L, it.e, it.is_mx4, strerror(errno));
            ctx->err_count.fetch_add(1);
            break;
        }
        const int vrc = it.is_mx4
            ? s8_verify_mx4_record(target, it.L, it.e, it.slice)
            : ((it.base_bits == 1)
                ? s8_verify_x1_record(target, it.L, it.e, it.slice)
                : ((it.base_bits == 2)
                    ? s8_verify_x2_record(target, it.L, it.e, it.slice)
                    : s8_verify_x3_record(target, it.L, it.e, it.slice)));
        if (vrc != 0) {
            fprintf(stderr, "s8_tier_load: STARTUP CRC64 VERIFICATION FAILED at L%02d e%d s%d (mx4=%d)!\n",
                    it.L, it.e, it.slice, it.is_mx4);
            ctx->err_count.fetch_add(1);
            break;
        }
        if (!it.h_dst && it.d_dst) {
            if (it.compact_h1 && !it.is_mx4) {
                if (it.base_bits == 1)      s8_pack_x1_compact_h1(target, target);
                else if (it.base_bits == 2) s8_pack_x2_compact_h1(target, target);
            }
            if (cudaMemcpy(it.d_dst, target, it.pay_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                ctx->err_count.fetch_add(1);
                break;
            }
        }
    }
    free(raw_buf);
    return nullptr;
}
} // namespace

int s8_tier_model_load(k31_model* m, const char* cache_dir, const s8_tier_config* cfg_opt,
                       int n_layers_hi, int n_experts_override) {
    if (!m || !cache_dir || !*cache_dir) return K31_ERR_ARG;
    if (m->world != 8 && m->world != 4) {
        fprintf(stderr, "s8_tier: world=%d unsupported (expects world=8 or world=4)\n", m->world);
        return K31_ERR_ARG;
    }
    if (n_layers_hi < 1 || n_layers_hi >= K31_LAYERS) n_layers_hi = K31_LAYERS - 1;
    const int n_exp = (n_experts_override > 0 && n_experts_override <= K31_E) ? n_experts_override : K31_E;

    const double t0 = s8t_now_ms();
    s8_tier_model* S = new s8_tier_model();
    S->cache_dir = cache_dir;
    S->rank = m->rank;
    S->world = m->world;
    S->n_halves = (m->world == 4) ? 2 : 1;
    S->slice = (m->world == 4) ? (2 * m->rank) : m->rank;
    S->slice_h1 = (m->world == 4) ? (2 * m->rank + 1) : -1;
    S->n_layers_loaded = 0;
    S->total_cold_experts = 0;
    S->max_cold_per_layer = 0;
    S->cfg = cfg_opt ? *cfg_opt : s8_tier_default_config();
    if (!cfg_opt && m->world == 4) {
        // Dual-half TP4 holds 2 Slice-8 shards per rank:
        //   base_bits == 1 -> 100% VRAM-resident 1-bit base (89.01 GB/rank, 0 cold NVMe wait!) + global async 2-bit pool
        //   base_bits >= 2 -> VRAM-resident hot Pool A + zero-copy dynamic ring + O_DIRECT NVMe
        if (!getenv("K31_S8_IO_THREADS")) S->cfg.io_threads = (S->cfg.base_bits == 1) ? 16 : 8;
        if (S->cfg.base_bits == 1) {
            S->cfg.n_mx4_per_layer  = 0;
            S->cfg.n_warm_per_layer = n_exp; // 100% VRAM-resident base (1-bit + static deduplicated 2-bit)!
            S->cfg.n_ring_per_layer = 0;
            if (!getenv("K31_S8_X2_PROMOTE_PER_STEP")) S->cfg.x2_promote_per_step = 32;
            if (!getenv("K31_S8_X1_PREFILL_X2"))       S->cfg.x1_prefill_x2 = 64;
            if (!getenv("K31_S8_X1_PREFILL_COV"))      S->cfg.x1_prefill_cov = 0.89f;
        } else if (S->cfg.base_bits == 2) {
            if (!getenv("K31_S8_WARM_PER_L")) S->cfg.n_warm_per_layer = std::min(416, n_exp);
            if (!getenv("K31_S8_RING_PER_L") && S->cfg.n_warm_per_layer < n_exp)
                S->cfg.n_ring_per_layer = std::min(24, n_exp - S->cfg.n_warm_per_layer);
        } else {
            if (!getenv("K31_S8_MX4_PER_L"))  S->cfg.n_mx4_per_layer = 0;
            if (!getenv("K31_S8_WARM_PER_L")) S->cfg.n_warm_per_layer = std::min(224, n_exp);
            if (!getenv("K31_S8_RING_PER_L") && S->cfg.n_warm_per_layer < n_exp)
                S->cfg.n_ring_per_layer = std::min(16, n_exp - S->cfg.n_warm_per_layer);
        }
    } else if (!cfg_opt && S->cfg.base_bits == 1) {
        S->cfg.n_mx4_per_layer  = 0;
        S->cfg.n_warm_per_layer = n_exp;
        S->cfg.n_ring_per_layer = 0;
        if (!getenv("K31_S8_X2_BUDGET_MB")) S->cfg.x2_budget_mb = 6144;
    } else if (!cfg_opt && S->cfg.base_bits == 2 && S->cfg.n_warm_per_layer < n_exp && !getenv("K31_S8_RING_PER_L")) {
        S->cfg.n_ring_per_layer = std::min(32, n_exp - S->cfg.n_warm_per_layer);
    }
    memset(S->layers, 0, sizeof(S->layers));
    memset(S->layers_h1, 0, sizeof(S->layers_h1));
    S->h_stage_raw = S->h_stage = S->d_stage = nullptr;
    S->stage_bytes = 0;
    S->stage_registered = 0;
    S->h_ridx = S->h_ridx_hit = S->h_ridx_miss = nullptr;
    S->d_ridx_hit = S->d_ridx_miss = nullptr;
    S->d_y_miss = nullptr;
    S->d_pf_y_h1 = nullptr;
    S->pf_y_h1_elems = 0;
    S->h_patch_ids = S->d_patch_ids = nullptr;
    S->h_patch_ents = S->d_patch_ents = nullptr;
    for (int r = 0; r < K31_S8_PATCH_RING; r++) S->patch_ev[r] = nullptr;
    S->patch_ring_pos = 0;
    S->pf_cap_slots = 0;
    for (int b = 0; b < 2; b++) {
        S->h_pf_raw[b] = S->h_pf[b] = S->d_pf[b] = nullptr;
        S->pf_registered[b] = 0;
        S->pf_done[b] = nullptr;
    }
    S->pf_bytes = 0;
    S->pf_inflight_layer = -1;
    S->pf_ready_layer = -1;
    memset(S->pf_layer_active, 0, sizeof(S->pf_layer_active));
    S->pf_submit_t0 = 0.0;
    S->io.n_threads = 0;
    const int base_bits = (S->cfg.base_bits == 1) ? 1 : ((S->cfg.base_bits == 2) ? 2 : 3);
    S->cfg.base_bits = base_bits;
    S->is_x1_mode = (base_bits == 1) ? 1 : 0;
    S->has_x2_files = 0;
    S->n_static_x2 = 0;
    S->x2_async_mode = !(getenv("K31_S8_X2_ASYNC") && atoi(getenv("K31_S8_X2_ASYNC")) == 0);
    S->x2_cap = S->x2_resident_cap = S->x2_active = 0;
    S->d_x2_pool[0] = S->d_x2_pool[1] = nullptr;
    S->x2_pool_bytes = 0;
    S->x2_pool_bytes_h1 = 0;
    S->h1_scale_dedup = (base_bits == 1 && S->n_halves == 2 &&
                         !(getenv("K31_S8_H1_SCALE_DEDUP") && atoi(getenv("K31_S8_H1_SCALE_DEDUP")) == 0)) ? 1 : 0;
    S->dedup_saved_bytes = 0;
    S->x2_pf_slot_base = 0;
    S->x2_pf_lend_cap = 0;
    S->x2_pf_lent_enabled = 0;
    S->x2_kv_slot_base = 0;
    S->x2_kv_max_cap = 0;
    S->x2_tot_slots = 0;
    S->x2_lent_usable_cap = 0;
    S->h_x2_stage_raw = S->h_x2_stage = nullptr;
    S->h_x2_stage_reg = 0;
    S->x2_stage_slots = 0;
    S->x2_copy_s = nullptr;
    S->x2_upload_ev = nullptr;
    S->x2_bg_started = S->x2_bg_stop = S->x2_bg_busy = S->x2_bg_done = 0;
    pthread_mutex_init(&S->x2_bg_mu, nullptr);
    pthread_cond_init(&S->x2_bg_cv, nullptr);
    S->x2_stat_steps = S->x2_pf_epoch = S->x2_stat_hits_2b = S->x2_stat_hits_1b = 0;
    S->x2_stat_promotes = S->x2_stat_evictions = S->x2_stat_bytes_read = S->x2_stat_crc_ok = 0;
    S->x2_cuda_dev = 0;
    S->x1_pf_cap = 0;
    S->h_x1_pf_raw = S->h_x1_pf = S->d_x1_pf = nullptr;
    S->x1_pf_bytes = 0;
    S->x1_pf_reg = 0;
    S->x1_pf_max_M = 0;
    S->h_x1_pf_ridx = nullptr;
    S->h_x1_pf_rw = nullptr;
    S->h_x1_patch_ids = S->d_x1_patch_ids = nullptr;
    S->h_x1_patch_ents = S->d_x1_patch_ents = nullptr;
    S->h_x1_patch_fmts = S->d_x1_patch_fmts = nullptr;
    S->x1_pf_fetched_recs = S->x1_pf_perm_promotes = 0;
    S->x1_pf_io_ms = 0.0;
    {
        const char* dp_s = getenv("K31_S8_DYN_PROMOTE");
        g_s8_dyn.dyn_on = (dp_s && *dp_s) ? (atoi(dp_s) != 0) : 1;
        const int base_p = std::max(1, S->cfg.x2_promote_per_step);
        g_s8_dyn.max_x2_promote = getenv("K31_S8_X2_MAX_PROMOTE_PER_STEP")
            ? std::max(base_p, std::min(S8_LM_MAX_STAGE, atoi(getenv("K31_S8_X2_MAX_PROMOTE_PER_STEP"))))
            : (g_s8_dyn.dyn_on ? std::max(base_p, S8_LM_MAX_STAGE) : base_p);
        g_s8_dyn.cur_dyn_promote = base_p;
        g_s8_dyn.cur_kv_pos = 0;
        g_s8_dyn.last_step_ts_ms = 0.0;
        g_s8_dyn.ema_step_ms = (S->world == 4) ? 42.0 : 34.0;
        g_s8_dyn.ema_io_pair_ms = 0.95;
    }
    if (m->rank == 0) {
        const char* lf = getenv("K31_ARQ_LIVE_FILE");
        if (lf && *lf) {
            if (strcmp(lf, "0") != 0) S->x2_live_state_path = lf;
        } else if (access("/log", W_OK) == 0) {
            S->x2_live_state_path = "/log/arq_bits.bin";
        }
    }
    const char* xb_sub = (base_bits == 1) ? "x1" : ((base_bits == 2) ? "x2" : "x3");
    const size_t xb_rec_b = (base_bits == 1) ? K31_S8_X1_RECORD_B : ((base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B);
    const size_t xb_pay_b = (base_bits == 1) ? K31_S8_X1_PAYLOAD_B : ((base_bits == 2) ? K31_S8_X2_PAYLOAD_B : K31_S8_X3_PAYLOAD_B);
    m->s8 = S;

    // Optional K31_XMIX [93][896] u8 mask + Soft-Pin importance ranking
    std::vector<uint8_t> xmix((size_t)K31_LAYERS * K31_E, 0);
    int has_xmix = 0;
    if (const char* xm = getenv("K31_XMIX")) {
        if (*xm) {
            FILE* f = fopen(xm, "rb");
            if (f) {
                if (fread(xmix.data(), 1, xmix.size(), f) == xmix.size()) has_xmix = 1;
                fclose(f);
            }
        }
    }
    std::vector<float> rank_sc, sp_w_hit, sp_seed;
    s8t_load_importance(&rank_sc, &sp_w_hit, &sp_seed);

    int cuda_dev = 0;
    cudaGetDevice(&cuda_dev);
    S->x2_cuda_dev = cuda_dev;
    const int load_threads = getenv("K31_S8_LOAD_THREADS") ? std::max(1, std::min(16, atoi(getenv("K31_S8_LOAD_THREADS")))) : 6;

    uint64_t total_pool_a_b = 0, total_ring_b = 0, total_crc_records = 0;
    int sum_mx4 = 0, sum_warm = 0, sum_ring = 0;
    const int want_any_x2 = S->is_x1_mode && (S->cfg.x2_static_mb > 0 || S->cfg.x2_budget_mb > 0 || S->cfg.x1_prefill_x2 > 0);
    int all_layers_have_x2 = want_any_x2 ? 1 : 0;
    std::vector<uint8_t> static_x2_mask((size_t)K31_LAYERS * (size_t)K31_E, 0);
    int use_full_lm = 0;
    std::vector<std::pair<int, int>> lm_init_x2_order;
    std::vector<uint8_t> lm_init_x2_mask((size_t)K31_LAYERS * (size_t)K31_E, 0);

    if (want_any_x2) {
        int n_moe_l = 0;
        int first_moe_L = -1;
        for (int L = 1; L <= n_layers_hi; L++) {
            if (!m->L[L].moe) continue;
            if (first_moe_L < 0) first_moe_L = L;
            n_moe_l++;
            for (int h = 0; h < S->n_halves; h++) {
                const int sl = (h == 0) ? S->slice : S->slice_h1;
                char x2p[1024];
                snprintf(x2p, sizeof(x2p), "%s/s%d/x2/L%02d.s8", cache_dir, sl, L);
                if (access(x2p, R_OK) != 0) all_layers_have_x2 = 0;
            }
        }
        // Pre-verify Half-0/Half-1 SU0/SU1/SV2 equality before committing to Full-Dynamic LiveMix
        if (S->h1_scale_dedup && base_bits == 1 && first_moe_L > 0) {
            char xp0[1024], xp1[1024];
            snprintf(xp0, sizeof(xp0), "%s/s%d/x1/L%02d.s8", cache_dir, S->slice, first_moe_L);
            snprintf(xp1, sizeof(xp1), "%s/s%d/x1/L%02d.s8", cache_dir, S->slice_h1, first_moe_L);
            int fd0 = open(xp0, O_RDONLY | O_CLOEXEC);
            int fd1 = open(xp1, O_RDONLY | O_CLOEXEC);
            if (fd0 >= 0 && fd1 >= 0) {
                void *chk0 = nullptr, *chk1 = nullptr;
                if (posix_memalign(&chk0, K31_S8_ALIGN, K31_S8_X1_RECORD_B) == 0 &&
                    posix_memalign(&chk1, K31_S8_ALIGN, K31_S8_X1_RECORD_B) == 0) {
                    const uint8_t* p0 = reinterpret_cast<const uint8_t*>(chk0);
                    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(chk1);
                    if (s8t_pread_full(fd0, chk0, K31_S8_X1_RECORD_B, 0) != 0 ||
                        s8t_pread_full(fd1, chk1, K31_S8_X1_RECORD_B, 0) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SU0, p1 + K31_S8_X1_OFF_SU0, K31_S8_X1_SU_D_B) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SU1, p1 + K31_S8_X1_OFF_SU1, K31_S8_X1_SU_D_B) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SV2, p1 + K31_S8_X1_OFF_SV2, K31_S8_X1_SU_D_B) != 0) {
                        fprintf(stderr, "[rank %d] s8_tier_x1: Half-0/Half-1 SU0/SU1/SV2 differ; disabling h1_scale_dedup\n", m->rank);
                        S->h1_scale_dedup = 0;
                    }
                }
                if (chk0) free(chk0);
                if (chk1) free(chk1);
            }
            if (fd0 >= 0) close(fd0);
            if (fd1 >= 0) close(fd1);
        }

        if (all_layers_have_x2 && n_moe_l > 0 && S->n_halves == 2 && S->h1_scale_dedup &&
            S->cfg.x2_static_mb > 0 && S->cfg.x2_budget_mb > 0 && S->x2_async_mode &&
            !(getenv("K31_S8_FULL_LIVEMIX") && atoi(getenv("K31_S8_FULL_LIVEMIX")) == 0)) {
            use_full_lm = 1;
        }

        if (all_layers_have_x2 && (S->cfg.x2_static_mb > 0 || use_full_lm) && n_moe_l > 0) {
            const size_t nm_all = (size_t)K31_LAYERS * (size_t)K31_E;
            std::vector<float> init_kl_pp;
            const int kl_direct_on = !(getenv("K31_S8_STATIC_KL_DIRECT") && atoi(getenv("K31_S8_STATIC_KL_DIRECT")) == 0);
            if (kl_direct_on) {
                const char* kp = getenv("K31_ARQ_KL_FILE");
                if (!kp || !*kp) kp = "/log/kl_w2_pp.bin";
                if (FILE* kfp = fopen(kp, "rb")) {
                    struct { char magic[8]; uint32_t nl; uint32_t ne; } khdr;
                    std::vector<float> w2_tmp(nm_all), kl_tmp(nm_all);
                    if (fread(&khdr, sizeof(khdr), 1, kfp) == 1 &&
                        memcmp(khdr.magic, "ARQKL001", 8) == 0 &&
                        khdr.nl == (uint32_t)K31_LAYERS &&
                        khdr.ne == (uint32_t)K31_E &&
                        fread(w2_tmp.data(), sizeof(float), nm_all, kfp) == nm_all &&
                        fread(kl_tmp.data(), sizeof(float), nm_all, kfp) == nm_all) {
                        init_kl_pp.swap(kl_tmp);
                    }
                    fclose(kfp);
                }
            }
            std::vector<s8_tier_model::s8_x2_cand> st_cands;
            st_cands.reserve((size_t)n_moe_l * (size_t)n_exp);
            for (int L = 1; L <= n_layers_hi; L++) {
                if (!m->L[L].moe) continue;
                const float bmult = (L == 1 || L == 2 || L == n_layers_hi - 1 || L == n_layers_hi) ? 2.5f
                                  : ((L == 3 || L == n_layers_hi - 2) ? 1.5f : 1.0f);
                for (int e = 0; e < n_exp; e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    float st_sc = rank_sc[k] * bmult;
                    if (!init_kl_pp.empty() && rank_sc[k] > 0.0f && init_kl_pp[k] > 0.0f) {
                        // Exact recovery of Assistant KL reduction S_kl = g2_asst * err_tot from rank_sc (= rcal^0.5 * S_kl) and kl_pp (= S_kl / rcal)
                        st_sc = (float)cbrt((double)rank_sc[k] * (double)rank_sc[k] * (double)init_kl_pp[k]);
                    }
                    st_cands.push_back({L, e, st_sc});
                }
            }
            std::sort(st_cands.begin(), st_cands.end(),
                      [](const s8_tier_model::s8_x2_cand& a, const s8_tier_model::s8_x2_cand& b) {
                          if (a.score != b.score) return a.score > b.score;
                          if (a.layer != b.layer) return a.layer < b.layer;
                          return a.expert < b.expert;
                      });

            if (use_full_lm) {
                s8t_lm_free_all(S);
                const int x2_bonus_mb = getenv("K31_S8_DEDUP_X2_BONUS_MB")
                    ? std::max(0, atoi(getenv("K31_S8_DEDUP_X2_BONUS_MB"))) : 560;
                const int eff_dyn_mb = S->cfg.x2_budget_mb + x2_bonus_mb;
                const size_t x1_slot_b = K31_S8_X1_PAYLOAD_B + K31_S8_X1_COMPACT_H1_B; // 1,058,304 B
                const size_t x2_slot_b = K31_S8_X2_PAYLOAD_B + K31_S8_X2_COMPACT_H1_B; // 2,090,496 B
                const size_t delta_b   = x2_slot_b - x1_slot_b;                        // 1,032,192 B
                const size_t pair_b    = x1_slot_b + x2_slot_b;                        // 3,148,800 B
                const size_t st_bgt_b  = ((size_t)S->cfg.x2_static_mb * 1024ULL * 1024ULL / delta_b) * delta_b;
                const size_t dyn_bgt_b = ((size_t)eff_dyn_mb * 1024ULL * 1024ULL / x2_slot_b) * x2_slot_b;
                const size_t tot_extra_b = st_bgt_b + dyn_bgt_b;
                const int q_spare = 2 * std::max(1, S->cfg.x2_promote_per_step);
                const size_t spare_b = (size_t)q_spare * pair_b + (size_t)(16ULL << 20);
                int want_perm_x2 = (tot_extra_b > spare_b) ? (int)((tot_extra_b - spare_b) / delta_b) : 0;
                if (const char* ps = getenv("K31_S8_X2_PERM_SLOTS")) {
                    if (atoi(ps) > 0) want_perm_x2 = atoi(ps);
                }
                const int tail_need = (n_exp >= 512) ? 168 : 0;
                want_perm_x2 = std::min(want_perm_x2, std::max(0, n_moe_l * std::max(0, n_exp - tail_need)));

                if (want_perm_x2 > 0) {
                    g_s8_lm.owner = S;
                    g_s8_lm.enabled = 1;
                    g_s8_lm.is_arena_tail.assign(nm_all, 0);
                    g_s8_lm.x1_exp_slot.assign(nm_all, -1);
                    g_s8_lm.prior.assign(nm_all, 0.0f);
                    g_s8_lm.short_sc.assign(nm_all, 0.0f);
                    g_s8_lm.pf_tail_g2.assign(nm_all, 0.0f);
                    g_s8_lm.exp_inflight.assign(nm_all, 0);
                    g_s8_lm.pf_keep_ws_cap = 0;
                    g_s8_lm.pf_mid_arq_kicked = 0;

                    const int max_init_per_l = std::max(0, n_exp - std::max(tail_need, 384));
                    int per_l_cnt[K31_LAYERS] = {0};
                    float last_picked_sc = 1.0f;
                    lm_init_x2_order.reserve((size_t)want_perm_x2);
                    for (size_t i = 0; i < st_cands.size() && (int)lm_init_x2_order.size() < want_perm_x2; i++) {
                        const int cL = st_cands[i].layer;
                        if (max_init_per_l > 0 && per_l_cnt[cL] >= max_init_per_l) continue;
                        lm_init_x2_mask[(size_t)cL * K31_E + (size_t)st_cands[i].expert] = 1;
                        lm_init_x2_order.push_back({cL, st_cands[i].expert});
                        last_picked_sc = st_cands[i].score;
                        per_l_cnt[cL]++;
                    }
                    const float skl_ref = std::max(1e-8f, last_picked_sc);
                    for (size_t i = 0; i < st_cands.size(); i++) {
                        const size_t ck = (size_t)st_cands[i].layer * K31_E + (size_t)st_cands[i].expert;
                        g_s8_lm.prior[ck] = std::min(3.20f, 0.45f * (st_cands[i].score / skl_ref));
                    }
                    S->n_static_x2 = 0;
                } else {
                    use_full_lm = 0;
                }
            }

            if (!use_full_lm) {
                const size_t delta_b = (size_t)S->n_halves * (K31_S8_X2_PAYLOAD_B - K31_S8_X1_PAYLOAD_B);
                int want_st = (int)(((size_t)S->cfg.x2_static_mb * 1024ULL * 1024ULL) / delta_b);
                want_st = std::min(want_st, n_moe_l * n_exp);
                if (want_st > 0) {
                    const int max_st_per_l = std::max(0, n_exp - 512);
                    int per_l_cnt[K31_LAYERS] = {0};
                    int picked_st = 0;
                    for (size_t i = 0; i < st_cands.size() && picked_st < want_st; i++) {
                        const int cL = st_cands[i].layer;
                        if (max_st_per_l > 0 && per_l_cnt[cL] >= max_st_per_l) continue;
                        static_x2_mask[(size_t)cL * K31_E + (size_t)st_cands[i].expert] = 1;
                        per_l_cnt[cL]++;
                        picked_st++;
                    }
                    S->n_static_x2 = picked_st;
                }
            }
        }
    }

    for (int L = 1; L <= n_layers_hi; L++) {
        if (!m->L[L].moe) continue;
        if (S->n_halves == 2 && !m->L[L].h1) {
            s8_tier_model_free(m);
            return K31_ERR_ARG;
        }

        s8_layer_tier* TH[2] = {nullptr, nullptr};
        int mfds[2] = {-1, -1};
        auto close_mfds = [&]() { for (int h = 0; h < 2; h++) if (mfds[h] >= 0) { close(mfds[h]); mfds[h] = -1; } };

        for (int h = 0; h < S->n_halves; h++) {
            const int sl = (h == 0) ? S->slice : S->slice_h1;
            s8_layer_tier* T = new s8_layer_tier();
            T->L = L;
            T->slice = sl;
            T->n_experts = n_exp;
            T->d = K31_D;
            T->i = K31_I_R;
            T->x3_fd = -1;
            T->x3_o_direct = 0;
            T->x2_fd = -1;
            T->x2_o_direct = 0;
            T->d_pool_a = nullptr;
            T->pool_a_bytes = 0;
            T->h_ring_raw = T->h_ring = T->d_ring = nullptr;
            T->ring_bytes = 0;
            T->ring_registered = 0;
            T->policy = tp4_default_policy(n_exp);
            T->policy.prefill_max_decode_M = S->cfg.max_decode_M;
            T->step_counter = 0;
            T->decode_step = 0;
            T->epoch_counter = 0;
            memset(&T->stats, 0, sizeof(T->stats));
            if (h == 0) S->layers[L] = T;
            else        S->layers_h1[L] = T;
            TH[h] = T;

            char xp[1024], x2p[1024], mp[1024];
            snprintf(xp, sizeof(xp), "%s/s%d/%s/L%02d.s8", cache_dir, sl, xb_sub, L);
            snprintf(x2p, sizeof(x2p), "%s/s%d/x2/L%02d.s8", cache_dir, sl, L);
            snprintf(mp, sizeof(mp), "%s/s%d/mx4/L%02d.s8", cache_dir, sl, L);
            T->x3_path = xp;
            T->x2_path = x2p;
            T->mx4_path = mp;

            T->n_static_x2_l = 0;
            if (want_any_x2) {
                int fd2 = open(x2p, O_RDONLY | O_DIRECT | O_CLOEXEC);
                if (fd2 >= 0) {
                    T->x2_fd = fd2;
                    T->x2_o_direct = 1;
                } else {
                    fd2 = open(x2p, O_RDONLY | O_CLOEXEC);
                    if (fd2 >= 0) {
                        T->x2_fd = fd2;
                        T->x2_o_direct = 0;
                    } else {
                        all_layers_have_x2 = 0;
                    }
                }
            } else {
                all_layers_have_x2 = 0;
            }

            int xfd = open(xp, O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (xfd >= 0) {
                T->x3_fd = xfd;
                T->x3_o_direct = 1;
            } else {
                xfd = open(xp, O_RDONLY | O_CLOEXEC);
                if (xfd < 0) {
                    fprintf(stderr, "[rank %d] s8_tier: failed to open %s: %s\n", m->rank, xp, strerror(errno));
                    close_mfds();
                    s8_tier_model_free(m);
                    return K31_ERR_ARG;
                }
                T->x3_fd = xfd;
                T->x3_o_direct = 0;
            }

            T->mx4_slot.assign((size_t)n_exp, -1);
            int mfd = open(mp, O_RDONLY | O_CLOEXEC);
            mfds[h] = mfd;
            if (mfd >= 0) {
                s8_mx4_file_hdr mhdr;
                if (s8t_pread_full(mfd, &mhdr, sizeof(mhdr), 0) == 0 && memcmp(mhdr.magic, "K31MXDR", 7) == 0) {
                    const uint64_t want_crc = mhdr.hdr_crc64;
                    mhdr.hdr_crc64 = 0;
                    if (s8_crc64(&mhdr, sizeof(s8_mx4_file_hdr)) == want_crc) {
                        for (int e = 0; e < n_exp; e++) T->mx4_slot[(size_t)e] = mhdr.slot_of_exp[e];
                    } else {
                        fprintf(stderr, "[rank %d] s8_tier: corrupt MXFP4 header CRC64 in %s!\n", m->rank, mp);
                        close_mfds();
                        s8_tier_model_free(m);
                        return K31_ERR_ARG;
                    }
                }
            }
        }

        // Rank experts 0..n_exp-1 once so both halves share 100% identical Pool A & Ring residency!
        std::vector<int> order((size_t)n_exp);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const int xa = has_xmix ? (int)xmix[(size_t)L * K31_E + (size_t)a] : 0;
            const int xb = has_xmix ? (int)xmix[(size_t)L * K31_E + (size_t)b] : 0;
            if (xa != xb) return xa > xb;
            const float sa = rank_sc[(size_t)L * K31_E + (size_t)a];
            const float sb = rank_sc[(size_t)L * K31_E + (size_t)b];
            return (sa != sb) ? (sa > sb) : (a < b);
        });

        auto has_mx4_all_halves = [&](int e) -> bool {
            for (int h = 0; h < S->n_halves; h++) {
                if (mfds[h] < 0 || TH[h]->mx4_slot[(size_t)e] < 0) return false;
            }
            return true;
        };

        int want_mx4 = S->cfg.n_mx4_per_layer;
        const int arq_active = (getenv("K31_ARQ_DIR") && *getenv("K31_ARQ_DIR")) ? 1 : 0;
        const int want_lm = (getenv("K31_LIVE_MIX") && atoi(getenv("K31_LIVE_MIX")) > 0) ? 1 : 0;
        if (want_mx4 < 0) {
            if (arq_active && !want_lm) {
                want_mx4 = 0;
            } else if (has_xmix) {
                want_mx4 = 0;
                for (int e = 0; e < n_exp; e++) if (xmix[(size_t)L * K31_E + (size_t)e] && has_mx4_all_halves(e)) want_mx4++;
                if (want_mx4 > 120) want_mx4 = 120;
            } else {
                want_mx4 = 120;
            }
        }
        if (want_mx4 > n_exp) want_mx4 = n_exp;

        std::vector<uint8_t> pool_a_mask((size_t)n_exp, 0);
        std::vector<uint8_t> mx4_mask((size_t)n_exp, 0);
        std::vector<int> mx4_exps, warm_exps, ring_exps;
        for (int idx = 0; idx < n_exp && (int)mx4_exps.size() < want_mx4; idx++) {
            const int e = order[(size_t)idx];
            if (has_mx4_all_halves(e)) {
                pool_a_mask[(size_t)e] = 1;
                mx4_mask[(size_t)e] = 1;
                mx4_exps.push_back(e);
            }
        }
        const int want_warm = std::min(S->cfg.n_warm_per_layer, n_exp - (int)mx4_exps.size());
        std::vector<int> warm_1b_sorted;
        if (base_bits == 1 && use_full_lm) {
            // Shadow-Free Full-Dynamic LiveMix:
            // Per-layer d_pool_a holds ONLY the 168 rarest-routed non-initial experts (full-size in both halves) for 2-Pass Cold-Tail Arena,
            // while ALL remaining 728 experts/layer live in the global Shadow-Free Pair-Swap Pools (d_x1_pool[0..1] + d_x2_pool[0..1])!
            auto est_hit_freq = [&](int e) -> float {
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const float rs = rank_sc[k];
                const float wh = (k < sp_w_hit.size() && sp_w_hit[k] > 0.1f) ? sp_w_hit[k] : 1.0f;
                return rs / powf(wh, 2.857143f);
            };
            std::vector<int> non_init;
            non_init.reserve((size_t)n_exp);
            for (int e = 0; e < n_exp; e++) {
                pool_a_mask[(size_t)e] = 1; // 100% of 896 experts are permanently VRAM-resident across Arena + d_x1_pool + d_x2_pool
                if (!lm_init_x2_mask[(size_t)L * K31_E + (size_t)e]) non_init.push_back(e);
            }
            std::sort(non_init.begin(), non_init.end(), [&](int a, int b) {
                const float fa = est_hit_freq(a);
                const float fb = est_hit_freq(b);
                return (fa != fb) ? (fa > fb) : (a < b);
            });
            const int tail_n = (n_exp >= 512 && (int)non_init.size() >= 168) ? 168 : 0;
            const int start_i = (int)non_init.size() - tail_n;
            for (int idx = start_i; idx < (int)non_init.size(); idx++) {
                const int e = non_init[(size_t)idx];
                g_s8_lm.is_arena_tail[(size_t)L * K31_E + (size_t)e] = 1;
                warm_exps.push_back(e);
                warm_1b_sorted.push_back(e);
            }
        } else if (base_bits == 1) {
            // Plan B + 2-Pass Cold-Tail Arena:
            // Pack static_x2 experts first (by KL importance rank_sc), followed by 1-bit experts sorted strictly by
            // true routing hit frequency rcal_est = rank_sc / w_hit^(1/0.35) descending (identical across all 4 TP4 ranks!).
            // That ensures the borrowed 168-slot Cold-Tail Arena sits exclusively on the RAREST-routed 1-bit experts
            // (~6.4% hit share instead of ~20%), eliminating 1-bit tail misses and NVMe staging churn!
            std::vector<int> x1_ord((size_t)n_exp);
            std::iota(x1_ord.begin(), x1_ord.end(), 0);
            std::sort(x1_ord.begin(), x1_ord.end(), [&](int a, int b) {
                const float sa = rank_sc[(size_t)L * K31_E + (size_t)a];
                const float sb = rank_sc[(size_t)L * K31_E + (size_t)b];
                return (sa != sb) ? (sa > sb) : (a < b);
            });
            const int has_st2 = (S->n_static_x2 > 0 && all_layers_have_x2) ? 1 : 0;
            if (has_st2) {
                for (int idx = 0; idx < n_exp && (int)warm_exps.size() < want_warm; idx++) {
                    const int e = x1_ord[(size_t)idx];
                    if (!pool_a_mask[(size_t)e] && static_x2_mask[(size_t)L * K31_E + (size_t)e]) {
                        pool_a_mask[(size_t)e] = 1;
                        warm_exps.push_back(e);
                    }
                }
            }
            auto est_hit_freq = [&](int e) -> float {
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const float rs = rank_sc[k];
                const float wh = (k < sp_w_hit.size() && sp_w_hit[k] > 0.1f) ? sp_w_hit[k] : 1.0f;
                return rs / powf(wh, 2.857143f);
            };
            std::sort(x1_ord.begin(), x1_ord.end(), [&](int a, int b) {
                const float fa = est_hit_freq(a);
                const float fb = est_hit_freq(b);
                return (fa != fb) ? (fa > fb) : (a < b);
            });
            for (int idx = 0; idx < n_exp && (int)warm_exps.size() < want_warm; idx++) {
                const int e = x1_ord[(size_t)idx];
                if (!pool_a_mask[(size_t)e]) {
                    pool_a_mask[(size_t)e] = 1;
                    warm_exps.push_back(e);
                    warm_1b_sorted.push_back(e);
                }
            }
        } else {
            for (int idx = 0; idx < n_exp && (int)warm_exps.size() < want_warm; idx++) {
                const int e = order[(size_t)idx];
                if (!pool_a_mask[(size_t)e]) {
                    pool_a_mask[(size_t)e] = 1;
                    warm_exps.push_back(e);
                }
            }
        }
        const int eff_layer_warm = (base_bits == 1 && use_full_lm) ? n_exp : (int)warm_exps.size();
        const int want_ring = std::min(S->cfg.n_ring_per_layer, n_exp - (int)mx4_exps.size() - eff_layer_warm);
        for (int idx = 0; idx < n_exp && (int)ring_exps.size() < want_ring; idx++) {
            const int e = order[(size_t)idx];
            if (!pool_a_mask[(size_t)e]) ring_exps.push_back(e);
        }

        const int n_cold_max = n_exp - ((int)mx4_exps.size() + eff_layer_warm + want_ring);
        S->total_cold_experts += n_cold_max;
        if (n_cold_max > S->max_cold_per_layer) S->max_cold_per_layer = n_cold_max;
        sum_mx4  += (int)mx4_exps.size();
        sum_warm += eff_layer_warm;
        sum_ring += want_ring;

        std::vector<s8t_load_item> jobs;
        jobs.reserve((size_t)S->n_halves * (mx4_exps.size() + warm_exps.size() + (size_t)want_ring));
        std::vector<k31_exl3_mat> mats_h[2];
        std::vector<const uint8_t*> blobs_h[2];

        // Identify the 168 cold-tail 1-bit experts borrowed by 2-Pass Arena so they stay full-size in both halves!
        std::vector<uint8_t> arena_tail_mask((size_t)n_exp, 0);
        if (base_bits == 1 && use_full_lm) {
            for (int e : warm_exps) arena_tail_mask[(size_t)e] = 1;
        } else if (S->h1_scale_dedup && base_bits == 1) {
            // Startup self-check on first MoE layer: verify SU0/SU1/SV2 bit-equality between Half-0 and Half-1 on disk
            if (S->n_layers_loaded == 0 && TH[0]->x3_fd >= 0 && TH[1] && TH[1]->x3_fd >= 0) {
                void *chk0 = nullptr, *chk1 = nullptr;
                if (posix_memalign(&chk0, K31_S8_ALIGN, K31_S8_X1_RECORD_B) == 0 &&
                    posix_memalign(&chk1, K31_S8_ALIGN, K31_S8_X1_RECORD_B) == 0) {
                    const uint8_t* p0 = reinterpret_cast<const uint8_t*>(chk0);
                    const uint8_t* p1 = reinterpret_cast<const uint8_t*>(chk1);
                    if (s8t_pread_full(TH[0]->x3_fd, chk0, K31_S8_X1_RECORD_B, 0) != 0 ||
                        s8t_pread_full(TH[1]->x3_fd, chk1, K31_S8_X1_RECORD_B, 0) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SU0, p1 + K31_S8_X1_OFF_SU0, K31_S8_X1_SU_D_B) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SU1, p1 + K31_S8_X1_OFF_SU1, K31_S8_X1_SU_D_B) != 0 ||
                        memcmp(p0 + K31_S8_X1_OFF_SV2, p1 + K31_S8_X1_OFF_SV2, K31_S8_X1_SU_D_B) != 0) {
                        fprintf(stderr, "[rank %d] s8_tier_x1: Half-0/Half-1 SU0/SU1/SV2 differ; disabling h1_scale_dedup\n", m->rank);
                        S->h1_scale_dedup = 0;
                    }
                }
                if (chk0) free(chk0);
                if (chk1) free(chk1);
            }
            if (S->h1_scale_dedup) {
                const int n_1b_l = (int)warm_1b_sorted.size();
                const int tail_1b_l = (n_1b_l >= 512) ? (36 * 2 + 96) : ((n_1b_l >= 384) ? (32 * 2 + 80) : 0);
                const int head_1b_l = n_1b_l - tail_1b_l;
                for (int ti = head_1b_l; ti < n_1b_l; ti++) {
                    arena_tail_mask[(size_t)warm_1b_sorted[(size_t)ti]] = 1;
                }
            }
        }

        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* T = TH[h];
            T->is_pool_a = pool_a_mask;
            T->init_is_mx4 = mx4_mask;
            T->is_static_x2.assign((size_t)n_exp, 0);
            T->is_compact_h1.assign((size_t)n_exp, 0);
            T->pool_a_off.assign((size_t)n_exp, 0);
            T->n_static_x2_l = 0;
            T->exp_to_slot.assign((size_t)n_exp, -1);
            T->exp_score.assign((size_t)n_exp, 0.0f);
            T->exp_hits.assign((size_t)n_exp, 0u);
            T->n_mx4 = (int)mx4_exps.size();
            T->n_warm = eff_layer_warm;
            T->n_ring = want_ring;
            T->n_cold_max = n_cold_max;

            int n_compact_h1_l = 0;
            if (base_bits == 1) {
                const bool use_st2 = (!use_full_lm && S->n_static_x2 > 0 && all_layers_have_x2);
                for (int e : warm_exps) {
                    if (use_st2 && static_x2_mask[(size_t)L * K31_E + (size_t)e]) {
                        T->is_static_x2[(size_t)e] = 1;
                        T->n_static_x2_l++;
                    }
                    if (h == 1 && S->h1_scale_dedup && !arena_tail_mask[(size_t)e]) {
                        T->is_compact_h1[(size_t)e] = 1;
                        n_compact_h1_l++;
                    }
                }
                T->pool_a_bytes = (size_t)T->n_mx4 * K31_S8_MX4_PAYLOAD_B
                                + (size_t)T->n_static_x2_l * K31_S8_X2_PAYLOAD_B
                                + (size_t)((int)warm_exps.size() - T->n_static_x2_l) * K31_S8_X1_PAYLOAD_B
                                - (size_t)n_compact_h1_l * K31_S8_H1_DEDUP_SAVED_B;
                if (h == 1 && n_compact_h1_l > 0) {
                    S->dedup_saved_bytes += (size_t)n_compact_h1_l * K31_S8_H1_DEDUP_SAVED_B;
                }
            } else {
                T->pool_a_bytes = (size_t)T->n_mx4 * K31_S8_MX4_PAYLOAD_B + (size_t)T->n_warm * xb_pay_b;
            }
            if (T->pool_a_bytes > 0) {
                if (cudaMalloc((void**)&T->d_pool_a, T->pool_a_bytes) != cudaSuccess) {
                    fprintf(stderr, "[rank %d] s8_tier: cudaMalloc Pool A L%02d h%d (%.1f MB) failed\n",
                            m->rank, L, h, T->pool_a_bytes / 1e6);
                    close_mfds();
                    s8_tier_model_free(m);
                    return K31_ERR_CUDA;
                }
            }
            T->ring_bytes = (size_t)T->n_ring * xb_rec_b;
            if (T->ring_bytes > 0) {
                if (s8t_alloc_mapped_4k(T->ring_bytes, &T->h_ring_raw, &T->h_ring, &T->d_ring, &T->ring_registered) != K31_OK) {
                    fprintf(stderr, "[rank %d] s8_tier: alloc_mapped_4k Ring L%02d h%d (%.1f MB) failed\n",
                            m->rank, L, h, T->ring_bytes / 1e6);
                    close_mfds();
                    s8_tier_model_free(m);
                    return K31_ERR_CUDA;
                }
            }
            total_pool_a_b += T->pool_a_bytes;
            total_ring_b   += T->ring_bytes;

            T->slots.resize((size_t)T->n_ring);
            for (int s = 0; s < T->n_ring; s++) T->slots[(size_t)s] = {-1, 0, 0, 0, 0};

            mats_h[h].assign((size_t)n_exp * 3, k31_exl3_mat{});
            blobs_h[h].assign((size_t)n_exp * 3, nullptr);

            size_t pa_off = 0;
            for (int e : mx4_exps) {
                T->pool_a_off[(size_t)e] = pa_off;
                uint8_t* dp = T->d_pool_a + pa_off;
                pa_off += K31_S8_MX4_PAYLOAD_B;
                blobs_h[h][(size_t)e * 3 + 0] = dp + 0 * K31_S8_MX4_MAT_B;
                blobs_h[h][(size_t)e * 3 + 1] = dp + 2 * K31_S8_MX4_MAT_B;
                blobs_h[h][(size_t)e * 3 + 2] = dp + 1 * K31_S8_MX4_MAT_B;
                const int64_t foff = 4096ll + (int64_t)T->mx4_slot[(size_t)e] * (int64_t)K31_S8_MX4_RECORD_B;
                jobs.push_back({1, base_bits, mfds[h], foff, K31_S8_MX4_RECORD_B, K31_S8_MX4_PAYLOAD_B, L, e, T->slice, nullptr, dp, 0});
            }

            auto bind_xb_mat = [&](int e, const uint8_t* dp, int kb) {
                k31_moe_expert ex = (kb == 1) ? s8_x1_expert_from_rec(dp)
                                  : ((kb == 2) ? s8_x2_expert_from_rec(dp) : s8_x3_expert_from_rec(dp));
                mats_h[h][(size_t)e * 3 + 0] = {ex.tr[0], ex.suh[0], ex.svh[0], K31_D, K31_I_R, kb, 1};
                mats_h[h][(size_t)e * 3 + 1] = {ex.tr[2], ex.suh[2], ex.svh[2], K31_I_R, K31_D, kb, 1};
                mats_h[h][(size_t)e * 3 + 2] = {ex.tr[1], ex.suh[1], ex.svh[1], K31_D, K31_I_R, kb, 1};
            };

            for (int e : warm_exps) {
                T->pool_a_off[(size_t)e] = pa_off;
                uint8_t* dp = T->d_pool_a + pa_off;
                const int ch1 = (base_bits == 1 && h == 1 && T->is_compact_h1[(size_t)e]) ? 1 : 0;
                if (base_bits == 1 && T->is_static_x2[(size_t)e]) {
                    const size_t pay_b = ch1 ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
                    pa_off += pay_b;
                    if (!ch1) bind_xb_mat(e, dp, 2);
                    const int64_t foff = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                    jobs.push_back({0, 2, T->x2_fd, foff, K31_S8_X2_RECORD_B, pay_b, L, e, T->slice, nullptr, dp, ch1});
                } else {
                    const size_t pay_b = ch1 ? K31_S8_X1_COMPACT_H1_B : xb_pay_b;
                    pa_off += pay_b;
                    if (!ch1) bind_xb_mat(e, dp, base_bits);
                    const int64_t foff = (int64_t)e * (int64_t)xb_rec_b;
                    jobs.push_back({0, base_bits, T->x3_fd, foff, xb_rec_b, pay_b, L, e, T->slice, nullptr, dp, ch1});
                }
            }

            for (int s = 0; s < (int)ring_exps.size(); s++) {
                const int e = ring_exps[(size_t)s];
                uint8_t* hp = T->h_ring + (size_t)s * xb_rec_b;
                uint8_t* dp = T->d_ring + (size_t)s * xb_rec_b;
                bind_xb_mat(e, dp, base_bits);
                T->slots[(size_t)s] = {e, 0, 0, 1u, 0};
                T->exp_to_slot[(size_t)e] = s;
                T->exp_score[(size_t)e] = 1.0f;
                T->exp_hits[(size_t)e] = 1u;
                const int64_t foff = (int64_t)e * (int64_t)xb_rec_b;
                jobs.push_back({0, base_bits, T->x3_fd, foff, xb_rec_b, xb_pay_b, L, e, T->slice, hp, dp, 0});
            }
        }

        if (!jobs.empty()) {
            s8t_load_ctx ctx;
            ctx.items = jobs.data();
            ctx.n_items = (int)jobs.size();
            ctx.next_idx.store(0);
            ctx.err_count.store(0);
            ctx.cuda_dev = cuda_dev;
            const int nth = std::min(load_threads, (int)jobs.size());
            std::vector<pthread_t> ths((size_t)nth);
            for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, s8t_loader_thread, &ctx);
            for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
            if (ctx.err_count.load() > 0) {
                close_mfds();
                s8_tier_model_free(m);
                return K31_ERR_ARG;
            }
            total_crc_records += jobs.size();
        }
        close_mfds();
        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* T = TH[h];
            // Keep x3_fd (x1/L{L:02d}.s8) open when base_bits == 1 so borrowed cold-tail 1-bit slots can be restored via O_DIRECT!
            if (base_bits != 1 && T->n_cold_max == 0 && !want_lm && T->x3_fd >= 0) {
                close(T->x3_fd);
                T->x3_fd = -1;
            }
        }
        if (base_bits == 1) {
            s8t_tp2_init_layer(S, L, warm_1b_sorted, use_full_lm ? 1 : 0);
        }
        __sync_synchronize();

        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* T = TH[h];
            k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
            const int n_x3_init = T->n_warm + T->n_ring;
            const int use_mix_fmt = (base_bits == 3 && (T->n_mx4 > 0 || want_lm)) ? 1 : 0;
            int rc = K31_OK;
            if (base_bits == 1) {
                // Defer k31_moe_layer_init_mix_1b / _1b until global x2 pool is preloaded below!
                memset(md, 0, sizeof(*md));
            } else if (T->n_mx4 > 0 && n_x3_init > 0) {
                rc = k31_moe_layer_init_mix(md, mats_h[h].data(), blobs_h[h].data(), n_exp, K31_D, K31_I_R);
            } else if (T->n_mx4 == 0 && n_x3_init > 0) {
                rc = k31_moe_layer_init(md, mats_h[h].data(), n_exp);
                if (rc == K31_OK && use_mix_fmt) { md->fmt = K31_MOE_FMT_MIX; md->K = base_bits; }
            } else if (T->n_mx4 > 0 && n_x3_init == 0) {
                rc = k31_moe_layer_init_mx4(md, blobs_h[h].data(), n_exp, K31_D, K31_I_R);
                if (rc == K31_OK) { md->fmt = K31_MOE_FMT_MIX; md->K = base_bits; }
            } else {
                k31_moe_expert* dtab = nullptr;
                if (cudaMalloc((void**)&dtab, (size_t)n_exp * sizeof(k31_moe_expert)) != cudaSuccess ||
                    cudaMemset(dtab, 0, (size_t)n_exp * sizeof(k31_moe_expert)) != cudaSuccess) {
                    if (dtab) cudaFree(dtab);
                    rc = K31_ERR_CUDA;
                } else {
                    memset(md, 0, sizeof(*md));
                    md->experts = dtab; md->n_experts = n_exp; md->d = K31_D; md->i = K31_I_R; md->K = base_bits;
                    md->fmt = use_mix_fmt ? K31_MOE_FMT_MIX : 0;
                }
            }
            if (rc != K31_OK) {
                fprintf(stderr, "[rank %d] s8_tier: k31_moe_layer_init failed at L%02d h%d (rc=%d)\n", m->rank, L, h, rc);
                s8_tier_model_free(m);
                return rc;
            }
            if (base_bits != 1) {
                md->skip = 1;
                { const char* p16 = getenv("K31_MOE_PLANE16"); md->plane16 = !(p16 && !strcmp(p16, "0")); }
                { const char* p8  = getenv("K31_MOE_PLANE8");  if (md->plane16 && !(p8 && !strcmp(p8, "0"))) md->plane16 = 2; }
                if (h == 0 && md->fmt == K31_MOE_FMT_MIX) m->n_mix1++;
            }
            m->bytes += T->pool_a_bytes + T->ring_bytes;
        }
        S->n_layers_loaded++;
    }

    // ---- Plan B / Plan 1 (base_bits == 1): Static Deduplicated 2-bit + Dynamic 2-bit Pool + On-Demand Prefill 2-bit ----
    if (S->is_x1_mode) {
        S->has_x2_files = (all_layers_have_x2 && S->n_layers_loaded > 0) ? 1 : 0;
        const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
        S->x2_exp_slot.assign(nm, -1);
        S->x2_resident.assign(nm, 0);
        S->x2_in_pend.assign(nm, 0);
        S->x2_score.assign(nm, 0.0f);
        S->x2_w_hit = sp_w_hit;
        S->x2_hits.assign(nm, 0u);
        S->h_x1_pf_cnt.assign(nm, 0u);

        int actual_static_x2 = 0;
        for (int L = 1; L <= n_layers_hi; L++) {
            if (!S->layers[L]) continue;
            for (int e = 0; e < n_exp; e++) {
                if (S->layers[L]->is_static_x2[(size_t)e]) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    S->x2_exp_slot[k] = -3; // sentinel -3: permanently deduplicated 2-bit in d_pool_a
                    S->x2_resident[k] = 1;
                    S->x2_score[k] = 1e9f;
                    actual_static_x2++;
                }
            }
        }
        S->n_static_x2 = actual_static_x2;

        int eff_x2_budget_mb = S->cfg.x2_budget_mb;
        if (S->h1_scale_dedup && S->dedup_saved_bytes >= (512ULL << 20) && eff_x2_budget_mb > 0) {
            const int x2_bonus_mb = getenv("K31_S8_DEDUP_X2_BONUS_MB")
                ? std::max(0, atoi(getenv("K31_S8_DEDUP_X2_BONUS_MB")))
                : 560;
            eff_x2_budget_mb += x2_bonus_mb;
        }

        if (use_full_lm && S->has_x2_files && !lm_init_x2_order.empty()) {
            std::vector<std::pair<int, int>> main_x1_list;
            main_x1_list.reserve((size_t)S->n_layers_loaded * (size_t)n_exp);
            for (int L = 1; L <= n_layers_hi; L++) {
                if (!S->layers[L]) continue;
                for (int e = 0; e < n_exp; e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (!lm_init_x2_mask[k] && !g_s8_lm.is_arena_tail[k]) {
                        main_x1_list.push_back({L, e});
                    }
                }
            }
            const int q_spare = S->x2_async_mode ? (2 * std::max(1, S->cfg.x2_promote_per_step)) : 0;
            g_s8_lm.x1_resident_cap = (int)main_x1_list.size();
            g_s8_lm.x1_cap          = g_s8_lm.x1_resident_cap + q_spare;
            g_s8_lm.x1_active       = g_s8_lm.x1_resident_cap;
            g_s8_lm.x1_pool_bytes[0] = (size_t)g_s8_lm.x1_cap * K31_S8_X1_PAYLOAD_B;
            g_s8_lm.x1_pool_bytes[1] = (size_t)g_s8_lm.x1_cap * K31_S8_X1_COMPACT_H1_B;

            S->x2_resident_cap  = (int)lm_init_x2_order.size();
            S->x2_cap           = S->x2_resident_cap + q_spare;
            S->x2_pool_bytes    = (size_t)S->x2_cap * K31_S8_X2_PAYLOAD_B;
            S->x2_pool_bytes_h1 = (size_t)S->x2_cap * K31_S8_X2_COMPACT_H1_B;
            S->dedup_saved_bytes += (size_t)(g_s8_lm.x1_cap + S->x2_cap) * K31_S8_H1_DEDUP_SAVED_B;

            for (int h = 0; h < 2; h++) {
                if (cudaMalloc((void**)&g_s8_lm.d_x1_pool[h], g_s8_lm.x1_pool_bytes[h]) != cudaSuccess) {
                    fprintf(stderr, "[rank %d] s8_tier_x1: cudaMalloc d_x1_pool[%d] (%.2f GB) failed\n",
                            m->rank, h, (double)g_s8_lm.x1_pool_bytes[h] / 1e9);
                    s8_tier_model_free(m);
                    return K31_ERR_CUDA;
                }
                m->bytes += g_s8_lm.x1_pool_bytes[h];
            }
            for (int h = 0; h < 2; h++) {
                const size_t pb_h = (h == 1) ? S->x2_pool_bytes_h1 : S->x2_pool_bytes;
                if (cudaMalloc((void**)&S->d_x2_pool[h], pb_h) != cudaSuccess) {
                    fprintf(stderr, "[rank %d] s8_tier_x1: cudaMalloc d_x2_pool[%d] (%.2f GB) failed\n",
                            m->rank, h, (double)pb_h / 1e9);
                    s8_tier_model_free(m);
                    return K31_ERR_CUDA;
                }
                m->bytes += pb_h;
            }

            S->x2_stage_slots = std::max(1, std::max(S->cfg.x2_promote_per_step, g_s8_dyn.max_x2_promote));
            uint8_t* dummy_d = nullptr;
            uint8_t* dummy_d1 = nullptr;
            if (s8t_alloc_mapped_4k((size_t)S->n_halves * (size_t)S->x2_stage_slots * K31_S8_X2_RECORD_B,
                                    &S->h_x2_stage_raw, &S->h_x2_stage, &dummy_d, &S->h_x2_stage_reg) != K31_OK ||
                s8t_alloc_mapped_4k((size_t)S->n_halves * (size_t)S->x2_stage_slots * K31_S8_X1_RECORD_B,
                                    &g_s8_lm.h_x1_stage_raw, &g_s8_lm.h_x1_stage, &dummy_d1, &g_s8_lm.h_x1_stage_reg) != K31_OK ||
                cudaStreamCreateWithFlags(&S->x2_copy_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&S->x2_upload_ev, cudaEventDisableTiming) != cudaSuccess) {
                s8_tier_model_free(m);
                return K31_ERR_CUDA;
            }
            s8t_lm_init_io_helpers();

            S->x2_slots.assign((size_t)S->x2_cap, {0, 0, 0, 0, 0, 0.0f, 0, 0, 0});
            std::vector<s8t_load_item> lm_jobs;
            lm_jobs.reserve(((size_t)g_s8_lm.x1_resident_cap + (size_t)S->x2_resident_cap) * 2u);

            for (int x1_sid = 0; x1_sid < g_s8_lm.x1_resident_cap; x1_sid++) {
                const int L = main_x1_list[(size_t)x1_sid].first;
                const int e = main_x1_list[(size_t)x1_sid].second;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                g_s8_lm.x1_exp_slot[k] = x1_sid;
                for (int h = 0; h < 2; h++) {
                    s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                    const int ch1 = (h == 1) ? 1 : 0;
                    const size_t pay_b = ch1 ? K31_S8_X1_COMPACT_H1_B : K31_S8_X1_PAYLOAD_B;
                    uint8_t* dp = s8t_lm_x1_slot_dev_ptr(x1_sid, h);
                    const int64_t foff = (int64_t)e * (int64_t)K31_S8_X1_RECORD_B;
                    lm_jobs.push_back({0, 1, Th->x3_fd, foff, K31_S8_X1_RECORD_B, pay_b, L, e, Th->slice, nullptr, dp, ch1});
                }
            }
            for (int x2_sid = 0; x2_sid < S->x2_resident_cap; x2_sid++) {
                const int L = lm_init_x2_order[(size_t)x2_sid].first;
                const int e = lm_init_x2_order[(size_t)x2_sid].second;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const float init_pr = std::max(0.05f, g_s8_lm.prior[k]);
                g_s8_lm.x1_exp_slot[k] = -1;
                S->x2_exp_slot[k] = x2_sid;
                S->x2_resident[k] = 1;
                S->x2_score[k] = init_pr;
                S->x2_slots[(size_t)x2_sid] = {L, e, 1, 0, 1, init_pr, 0, 0, 0};
                for (int h = 0; h < 2; h++) {
                    s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                    const int ch1 = (h == 1) ? 1 : 0;
                    const size_t pay_b = ch1 ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
                    uint8_t* dp = s8t_x2_slot_dev_ptr(S, x2_sid, h);
                    const int64_t foff = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                    lm_jobs.push_back({0, 2, Th->x2_fd, foff, K31_S8_X2_RECORD_B, pay_b, L, e, Th->slice, nullptr, dp, ch1});
                }
            }

            if (!lm_jobs.empty()) {
                s8t_load_ctx ctx;
                ctx.items = lm_jobs.data();
                ctx.n_items = (int)lm_jobs.size();
                ctx.next_idx.store(0);
                ctx.err_count.store(0);
                ctx.cuda_dev = cuda_dev;
                const int nth = std::min(load_threads, (int)lm_jobs.size());
                std::vector<pthread_t> ths((size_t)nth);
                for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, s8t_loader_thread, &ctx);
                for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
                if (ctx.err_count.load() > 0) {
                    s8_tier_model_free(m);
                    return K31_ERR_ARG;
                }
                total_crc_records += lm_jobs.size();
            }
            for (int L = 1; L <= n_layers_hi; L++) {
                for (int h = 0; h < S->n_halves; h++) {
                    s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                    if (Th && Th->x2_fd >= 0 && !Th->x2_o_direct) posix_fadvise(Th->x2_fd, 0, 0, POSIX_FADV_DONTNEED);
                    if (Th && Th->x3_fd >= 0 && !Th->x3_o_direct) posix_fadvise(Th->x3_fd, 0, 0, POSIX_FADV_DONTNEED);
                }
            }

            S->x2_active = S->x2_resident_cap;
            for (int32_t sid = g_s8_lm.x1_cap - 1; sid >= g_s8_lm.x1_resident_cap; sid--) g_s8_lm.free_x1.push_back(sid);
            for (int32_t sid = S->x2_cap - 1; sid >= S->x2_resident_cap; sid--) g_s8_lm.free_x2.push_back(sid);
            for (int32_t sid = 0; sid < S->x2_cap; sid++) S->x2_dyn_slots.push_back(sid);
        } else if (S->has_x2_files && eff_x2_budget_mb > 0) {
            const int env_x2_slots = getenv("K31_S8_X2_PERM_SLOTS") ? std::max(0, atoi(getenv("K31_S8_X2_PERM_SLOTS"))) : 0;
            const size_t h1_x2_stride = S->h1_scale_dedup ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
            const size_t slot_rank_b = K31_S8_X2_PAYLOAD_B + (S->n_halves == 2 ? h1_x2_stride : 0);
            const int max_x2_avail = std::max(0, S->n_layers_loaded * n_exp - S->n_static_x2);
            int want_slots = env_x2_slots > 0 ? env_x2_slots : (int)(((size_t)eff_x2_budget_mb * 1024ULL * 1024ULL) / slot_rank_b);
            want_slots = std::min(want_slots, max_x2_avail);
            if (want_slots > 0) {
                const int q_spare = S->x2_async_mode ? (2 * S->cfg.x2_promote_per_step) : 0;
                if (env_x2_slots > 0 || want_slots < 32) {
                    S->x2_resident_cap = want_slots;
                    S->x2_cap = want_slots + q_spare;
                } else {
                    S->x2_cap = want_slots;
                    S->x2_resident_cap = std::max(1, want_slots - q_spare);
                }
                S->x2_pool_bytes    = (size_t)S->x2_cap * K31_S8_X2_PAYLOAD_B;
                S->x2_pool_bytes_h1 = (S->n_halves == 2) ? ((size_t)S->x2_cap * h1_x2_stride) : 0;
                if (S->n_halves == 2 && S->h1_scale_dedup) {
                    S->dedup_saved_bytes += (size_t)S->x2_cap * K31_S8_H1_DEDUP_SAVED_B;
                }
                for (int h = 0; h < S->n_halves; h++) {
                    const size_t pb_h = (h == 1) ? S->x2_pool_bytes_h1 : S->x2_pool_bytes;
                    if (cudaMalloc((void**)&S->d_x2_pool[h], pb_h) != cudaSuccess) {
                        fprintf(stderr, "[rank %d] s8_tier_x1: cudaMalloc d_x2_pool[%d] (%.2f GB) failed\n",
                                m->rank, h, (double)pb_h / 1e9);
                        s8_tier_model_free(m);
                        return K31_ERR_CUDA;
                    }
                    m->bytes += pb_h;
                }
                S->x2_stage_slots = std::max(1, std::max(S->cfg.x2_promote_per_step, g_s8_dyn.max_x2_promote));
                uint8_t* dummy_d = nullptr;
                if (s8t_alloc_mapped_4k((size_t)S->n_halves * (size_t)S->x2_stage_slots * K31_S8_X2_RECORD_B,
                                        &S->h_x2_stage_raw, &S->h_x2_stage, &dummy_d, &S->h_x2_stage_reg) != K31_OK ||
                    cudaStreamCreateWithFlags(&S->x2_copy_s, cudaStreamNonBlocking) != cudaSuccess ||
                    cudaEventCreateWithFlags(&S->x2_upload_ev, cudaEventDisableTiming) != cudaSuccess) {
                    s8_tier_model_free(m);
                    return K31_ERR_CUDA;
                }

                // Rank remaining non-static (L, e) across loaded MoE layers by Soft-Pin rank_sc descending!
                std::vector<s8_tier_model::s8_x2_cand> cands;
                cands.reserve((size_t)S->n_layers_loaded * (size_t)n_exp);
                for (int L = 1; L <= n_layers_hi; L++) {
                    if (!S->layers[L]) continue;
                    for (int e = 0; e < n_exp; e++) {
                        const size_t k = (size_t)L * K31_E + (size_t)e;
                        if (S->x2_exp_slot[k] == -3) continue; // already permanently 2-bit in d_pool_a!
                        cands.push_back({L, e, rank_sc[k]});
                    }
                }
                std::sort(cands.begin(), cands.end(), [](const s8_tier_model::s8_x2_cand& a, const s8_tier_model::s8_x2_cand& b) {
                    if (a.score != b.score) return a.score > b.score;
                    if (a.layer != b.layer) return a.layer < b.layer;
                    return a.expert < b.expert;
                });

                const int hard_pct = getenv("K31_ARQ_SOFTPIN_HARD_PCT") ? std::max(0, std::min(100, atoi(getenv("K31_ARQ_SOFTPIN_HARD_PCT")))) : 0;
                const int n_preload = std::min(S->x2_resident_cap, (int)cands.size());
                const int hard_x2 = (n_preload * hard_pct) / 100;

                S->x2_slots.assign((size_t)S->x2_cap, {0, 0, 0, 0, 0, 0.0f, 0, 0, 0});
                std::vector<s8t_load_item> x2_jobs;
                x2_jobs.reserve((size_t)n_preload * (size_t)S->n_halves);

                for (int sid = 0; sid < n_preload; sid++) {
                    const int L = cands[(size_t)sid].layer;
                    const int e = cands[(size_t)sid].expert;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    const uint8_t is_hard = (sid < hard_x2) ? 1 : 0;
                    const float init_pr = is_hard ? 1e9f : (sp_seed[k] > 0.01f ? sp_seed[k] : 0.01f);
                    S->x2_exp_slot[k] = sid;
                    S->x2_resident[k] = 1;
                    if (!is_hard) S->x2_score[k] = init_pr;
                    S->x2_slots[(size_t)sid] = {L, e, 1, is_hard, (uint8_t)(is_hard ? 0 : 1), init_pr, 0, 0, 0};

                    for (int h = 0; h < S->n_halves; h++) {
                        s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                        const int ch1 = (h == 1 && S->h1_scale_dedup) ? 1 : 0;
                        const size_t pay_b = ch1 ? K31_S8_X2_COMPACT_H1_B : K31_S8_X2_PAYLOAD_B;
                        uint8_t* dp = s8t_x2_slot_dev_ptr(S, sid, h);
                        const int64_t foff = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                        x2_jobs.push_back({0, 2, Th->x2_fd, foff, K31_S8_X2_RECORD_B, pay_b, L, e, Th->slice, nullptr, dp, ch1});
                    }
                }
                if (!x2_jobs.empty()) {
                    s8t_load_ctx ctx;
                    ctx.items = x2_jobs.data();
                    ctx.n_items = (int)x2_jobs.size();
                    ctx.next_idx.store(0);
                    ctx.err_count.store(0);
                    ctx.cuda_dev = cuda_dev;
                    const int nth = std::min(load_threads, (int)x2_jobs.size());
                    std::vector<pthread_t> ths((size_t)nth);
                    for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, s8t_loader_thread, &ctx);
                    for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
                    if (ctx.err_count.load() > 0) {
                        s8_tier_model_free(m);
                        return K31_ERR_ARG;
                    }
                    total_crc_records += x2_jobs.size();
                }
                for (int L = 1; L <= n_layers_hi; L++) {
                    for (int h = 0; h < S->n_halves; h++) {
                        s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                        if (Th && Th->x2_fd >= 0 && !Th->x2_o_direct) posix_fadvise(Th->x2_fd, 0, 0, POSIX_FADV_DONTNEED);
                    }
                }
                S->x2_active = n_preload;
                for (int32_t sid = S->x2_cap - 1; sid >= n_preload; sid--) S->x2_free.push_back(sid);
                for (int32_t sid = 0; sid < S->x2_cap; sid++) {
                    if (!S->x2_slots[(size_t)sid].pinned) S->x2_dyn_slots.push_back(sid);
                }
            }
        }

        // Plan 1 on-demand M>16 prefill 2-bit execution buffer + 10-thread O_DIRECT CRC64 I/O pool (also used by 2-pass Arena!)
        if (S->has_x2_files && (S->cfg.x1_prefill_x2 > 0 || S->world == 4)) {
            if (S->io.n_threads == 0 && s8t_io_pool_init(&S->io, S->cfg.io_threads) != K31_OK) {
                s8_tier_model_free(m);
                return K31_ERR_ARG;
            }
            const int pf_min = (S->world == 4) ? 368 : 256;
            S->x1_pf_cap = std::min(n_exp, std::max(pf_min, S->cfg.x1_prefill_x2));
            S->x1_pf_bytes = (size_t)S->n_halves * (size_t)S->x1_pf_cap * K31_S8_X2_RECORD_B;
            S->x1_pf_max_M = 2048;
            const size_t pf_r_elems = (size_t)S->x1_pf_max_M * K31_TOPK;
            if (s8t_alloc_mapped_4k(S->x1_pf_bytes, &S->h_x1_pf_raw, &S->h_x1_pf, &S->d_x1_pf, &S->x1_pf_reg) != K31_OK ||
                cudaHostAlloc((void**)&S->h_x1_pf_ridx, pf_r_elems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**)&S->h_x1_pf_rw,   pf_r_elems * sizeof(float),   cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**)&S->h_x1_patch_ids,  4 * (size_t)K31_E * sizeof(int32_t),        cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**)&S->h_x1_patch_ents, 4 * (size_t)K31_E * sizeof(k31_moe_expert), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**)&S->h_x1_patch_fmts, 4 * (size_t)K31_E * sizeof(uint8_t),        cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc((void**)&S->d_x1_patch_ids,  4 * (size_t)K31_E * sizeof(int32_t))        != cudaSuccess ||
                cudaMalloc((void**)&S->d_x1_patch_ents, 4 * (size_t)K31_E * sizeof(k31_moe_expert)) != cudaSuccess ||
                cudaMalloc((void**)&S->d_x1_patch_fmts, 4 * (size_t)K31_E * sizeof(uint8_t))        != cudaSuccess) {
                s8_tier_model_free(m);
                return K31_ERR_CUDA;
            }
            m->bytes += S->x1_pf_bytes;
        }

        // Extend virtual dynamic X2 slot table with lent Prefill_2bit slots + Free-KV X2 slabs (0 MB extra VRAM!),
        // then launch background X2 worker once virtual slot vectors are finalized!
        {
            S->x2_pf_slot_base = S->x2_cap;
            const int lend_pf_on = !(getenv("K31_S8_LEND_PF_X2") && atoi(getenv("K31_S8_LEND_PF_X2")) == 0);
            S->x2_pf_lend_cap = (S->has_x2_files && lend_pf_on && S->x1_pf_cap > 32) ? (S->x1_pf_cap - 32) : 0;
            S->x2_pf_lent_enabled = 0;
            S->x2_kv_slot_base = S->x2_pf_slot_base + S->x2_pf_lend_cap;
            const int lend_kv_on = !(getenv("K31_S8_LEND_KV_X2") && atoi(getenv("K31_S8_LEND_KV_X2")) == 0);
            S->x2_kv_max_cap = (S->has_x2_files && lend_kv_on && S->n_halves == 2) ? 4096 : 0;
            S->x2_tot_slots = S->x2_kv_slot_base + S->x2_kv_max_cap;
            if ((int)S->x2_slots.size() < S->x2_tot_slots) {
                S->x2_slots.resize((size_t)S->x2_tot_slots, {0, 0, 0, 0, 0, 0.0f, 0, 0, 0});
            }
            S->x2_slot_usable.assign((size_t)S->x2_tot_slots, 0);
            for (int32_t sid = 0; sid < S->x2_cap; sid++) S->x2_slot_usable[(size_t)sid] = 1;
            for (int32_t sid = S->x2_pf_slot_base; sid < S->x2_tot_slots; sid++) S->x2_dyn_slots.push_back(sid);
            if (S->x2_cap > 0 && S->x2_async_mode && !S->x2_bg_started) {
                if (pthread_create(&S->x2_bg_th, nullptr, s8t_x2_bg_worker, S) != 0) {
                    s8_tier_model_free(m);
                    return K31_ERR_ARG;
                }
                S->x2_bg_started = 1;
            }
        }

        if (!S->has_x2_files || (S->x2_cap == 0 && S->x1_pf_cap == 0)) {
            // Close any opened x2_fds if runtime x2 reads are disabled
            for (int L = 1; L <= n_layers_hi; L++) {
                for (int h = 0; h < S->n_halves; h++) {
                    s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                    if (Th && Th->x2_fd >= 0) { close(Th->x2_fd); Th->x2_fd = -1; }
                }
            }
        }

        // Initialize every loaded MoE layer as MIX_1B_EXL3 (when any 2-bit tier is enabled) or pure 1-bit EXL3
        const int use_mix_1b = (S->n_static_x2 > 0 || S->x2_cap > 0 || S->x1_pf_cap > 0) ? 1 : 0;
        std::vector<k31_exl3_mat> mats((size_t)n_exp * 3);
        for (int L = 1; L <= n_layers_hi; L++) {
            if (!S->layers[L]) continue;
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* T0 = S->layers[L];
                s8_layer_tier* Th = (h == 0) ? T0 : S->layers_h1[L];
                k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
                for (int e = 0; e < n_exp; e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (Th->is_static_x2[(size_t)e]) {
                        const uint8_t* dp2 = Th->d_pool_a + Th->pool_a_off[(size_t)e];
                        k31_moe_expert ex2 = (h == 1 && Th->is_compact_h1[(size_t)e])
                            ? s8_x2_expert_from_compact_h1(dp2, T0->d_pool_a + T0->pool_a_off[(size_t)e])
                            : s8_x2_expert_from_rec(dp2);
                        mats[(size_t)e * 3 + 0] = {ex2.tr[0], ex2.suh[0], ex2.svh[0], K31_D, K31_I_R, 2, 1};
                        mats[(size_t)e * 3 + 1] = {ex2.tr[2], ex2.suh[2], ex2.svh[2], K31_I_R, K31_D, 2, 1};
                        mats[(size_t)e * 3 + 2] = {ex2.tr[1], ex2.suh[1], ex2.svh[1], K31_D, K31_I_R, 2, 1};
                    } else if (S->x2_cap > 0 && S->x2_resident[k] && S->x2_exp_slot[k] >= 0) {
                        k31_moe_expert ex2 = s8t_x2_slot_expert(S, S->x2_exp_slot[k], h);
                        mats[(size_t)e * 3 + 0] = {ex2.tr[0], ex2.suh[0], ex2.svh[0], K31_D, K31_I_R, 2, 1};
                        mats[(size_t)e * 3 + 1] = {ex2.tr[2], ex2.suh[2], ex2.svh[2], K31_I_R, K31_D, 2, 1};
                        mats[(size_t)e * 3 + 2] = {ex2.tr[1], ex2.suh[1], ex2.svh[1], K31_D, K31_I_R, 2, 1};
                    } else {
                        k31_moe_expert ex1 = s8t_x1_base_entry(S, Th, L, e);
                        mats[(size_t)e * 3 + 0] = {ex1.tr[0], ex1.suh[0], ex1.svh[0], K31_D, K31_I_R, 1, 1};
                        mats[(size_t)e * 3 + 1] = {ex1.tr[2], ex1.suh[2], ex1.svh[2], K31_I_R, K31_D, 1, 1};
                        mats[(size_t)e * 3 + 2] = {ex1.tr[1], ex1.suh[1], ex1.svh[1], K31_D, K31_I_R, 1, 1};
                    }
                }
                int rc = use_mix_1b
                    ? k31_moe_layer_init_mix_1b(md, mats.data(), n_exp, K31_D, K31_I_R, 2, 1)
                    : k31_moe_layer_init_1b(md, mats.data(), n_exp, K31_D, K31_I_R, 1);
                if (rc != K31_OK) {
                    fprintf(stderr, "[rank %d] s8_tier_x1: layer init failed at L%02d h%d (rc=%d)\n", m->rank, L, h, rc);
                    s8_tier_model_free(m);
                    return rc;
                }
                md->skip = 0; // 100% of 896 experts valid in Decode CUDA Graph (prefill split pass sets local skip=1)
                { const char* p16 = getenv("K31_MOE_PLANE16"); md->plane16 = !(p16 && !strcmp(p16, "0")); }
                { const char* p8  = getenv("K31_MOE_PLANE8");  if (md->plane16 && !(p8 && !strcmp(p8, "0"))) md->plane16 = 2; }
                if (h == 0 && use_mix_1b) m->n_mix1++; // prepares side stream before CUDA Graph capture!
            }
        }
        s8t_write_x1_live_snapshot(S, m);
    }

    // Only allocate Cold NVMe streaming pool, Decode staging, scatter patch rings, and Prefill double-buffers when cold experts exist!
    if (S->max_cold_per_layer > 0) {
        if (s8t_io_pool_init(&S->io, S->cfg.io_threads) != K31_OK) {
            s8_tier_model_free(m);
            return K31_ERR_ARG;
        }
        S->stage_bytes = (size_t)S->n_halves * (size_t)S->cfg.stage_cap * xb_rec_b;
        if (s8t_alloc_mapped_4k(S->stage_bytes, &S->h_stage_raw, &S->h_stage, &S->d_stage, &S->stage_registered) != K31_OK) {
            s8_tier_model_free(m);
            return K31_ERR_CUDA;
        }

        const int max_ridx_M = std::max(S->cfg.max_decode_M, S->cfg.demand_prefill_M);
        const size_t rbytes_host = (size_t)max_ridx_M * K31_TOPK * sizeof(int32_t);
        const size_t rbytes = (size_t)S->cfg.max_decode_M * K31_TOPK * sizeof(int32_t);
        if (cudaHostAlloc((void**)&S->h_ridx, rbytes_host, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_ridx_hit, rbytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_ridx_miss, rbytes, cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**)&S->d_ridx_hit, rbytes) != cudaSuccess ||
            cudaMalloc((void**)&S->d_ridx_miss, rbytes) != cudaSuccess ||
            cudaMalloc((void**)&S->d_y_miss, (size_t)S->cfg.max_decode_M * K31_D * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_patch_ids, (size_t)K31_S8_PATCH_RING * K31_E * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_patch_ents, (size_t)K31_S8_PATCH_RING * K31_E * sizeof(k31_moe_expert), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc((void**)&S->d_patch_ids, (size_t)K31_S8_PATCH_RING * K31_E * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**)&S->d_patch_ents, (size_t)K31_S8_PATCH_RING * K31_E * sizeof(k31_moe_expert)) != cudaSuccess) {
            s8_tier_model_free(m);
            return K31_ERR_CUDA;
        }
        for (int r = 0; r < K31_S8_PATCH_RING; r++) {
            if (cudaEventCreateWithFlags(&S->patch_ev[r], cudaEventDisableTiming) != cudaSuccess) {
                s8_tier_model_free(m);
                return K31_ERR_CUDA;
            }
        }

        S->pf_cap_slots = S->max_cold_per_layer;
        S->pf_bytes = (size_t)S->n_halves * (size_t)S->pf_cap_slots * xb_rec_b;
        for (int b = 0; b < 2; b++) {
            if (s8t_alloc_mapped_4k(S->pf_bytes, &S->h_pf_raw[b], &S->h_pf[b], &S->d_pf[b], &S->pf_registered[b]) != K31_OK ||
                cudaEventCreateWithFlags(&S->pf_done[b], cudaEventDisableTiming) != cudaSuccess) {
                s8_tier_model_free(m);
                return K31_ERR_CUDA;
            }
        }
        m->bytes += 2 * S->pf_bytes + S->stage_bytes;
    }

    if (m->rank == 0) {
        const int nl = S->n_layers_loaded ? S->n_layers_loaded : 1;
        const double res_pct = 100.0 * (double)(sum_mx4 + sum_warm + sum_ring) / (double)(nl * n_exp);
        if (S->is_x1_mode) {
            if (s8t_lm_active(S)) {
                fprintf(stderr,
                        "[rank 0] s8_tier_x1 (world=%d, %d slices/rank, FULL_LIVEMIX=1): loaded %d Slice-8 MoE layers in %.2f s (100%% O_RDONLY, %llu records CRC64-verified): "
                        "Arena_Tail_1b=%.2f GB (%d exp) + PairSwap_1b=%.2f GB (%d/%d slots) + PairSwap_2b=%.2f GB (%d/%d slots, 0 static frozen, +%d pf_lend, h1_dedup_saved=%.2f GB) + "
                        "Prefill_2bit=%.2f GB (%d slots/L, cov=%.1f%%, io_helpers=%d, O_DIRECT=%d)\n",
                        S->world, S->n_halves, S->n_layers_loaded, (s8t_now_ms() - t0) * 1e-3, (unsigned long long)total_crc_records,
                        (double)total_pool_a_b / 1e9, S->n_layers_loaded * n_exp - g_s8_lm.x1_resident_cap - S->x2_resident_cap,
                        (double)(g_s8_lm.x1_pool_bytes[0] + g_s8_lm.x1_pool_bytes[1]) / 1e9, g_s8_lm.x1_active, g_s8_lm.x1_cap,
                        (double)(S->x2_pool_bytes + S->x2_pool_bytes_h1) / 1e9, S->x2_active, S->x2_cap, S->x2_pf_lend_cap,
                        (double)S->dedup_saved_bytes / 1e9,
                        (double)S->x1_pf_bytes / 1e9, S->x1_pf_cap, 100.0 * (double)S->cfg.x1_prefill_cov,
                        g_s8_lm.n_io_helpers,
                        (S->layers[1] && S->layers[1]->x2_fd >= 0) ? S->layers[1]->x2_o_direct : 0);
            } else {
                fprintf(stderr,
                        "[rank 0] s8_tier_x1 (world=%d, %d slice%s/rank): loaded %d Slice-8 MoE layers in %.2f s (100%% O_RDONLY, %llu records CRC64-verified): "
                        "Base_PoolA=%.2f GB (100.0%% VRAM resident [%d static 2b + %d 1b, h1_dedup_saved=%.2f GB], 0 decode NVMe wait, CUDA Graph ON) + "
                        "Dyn_2bit_Pool=%.2f GB (%d/%d slots [cap=%d, +pf_lend=%d], total >=2b=%d) + Prefill_2bit=%.2f GB (%d slots/L, cov=%.1f%%, async=%d, O_DIRECT=%d)\n",
                        S->world, S->n_halves, S->n_halves > 1 ? "s" : "",
                        S->n_layers_loaded, (s8t_now_ms() - t0) * 1e-3, (unsigned long long)total_crc_records,
                        (double)total_pool_a_b / 1e9,
                        S->n_static_x2, S->n_layers_loaded * n_exp - S->n_static_x2,
                        (double)S->dedup_saved_bytes / 1e9,
                        (double)(S->x2_pool_bytes + S->x2_pool_bytes_h1) / 1e9,
                        S->x2_active, S->x2_resident_cap, S->x2_cap, S->x2_pf_lend_cap, S->n_static_x2 + S->x2_active,
                        (double)S->x1_pf_bytes / 1e9, S->x1_pf_cap, 100.0 * (double)S->cfg.x1_prefill_cov,
                        S->x2_async_mode,
                        (S->layers[1] && S->layers[1]->x2_fd >= 0) ? S->layers[1]->x2_o_direct : 0);
            }
        } else {
            fprintf(stderr,
                    "[rank 0] s8_tier (world=%d, %d slice%s/rank): loaded %d Slice-8 MoE layers in %.2f s (100%% O_RDONLY, %llu records CRC64-verified): "
                    "PoolA=%.2f GB (avg %d MXFP4 + %d Warm EXL3-%d/L), PoolB_Ring=%.2f GB (avg %d EXL3-%d/L), "
                    "Cold_NVMe=%d/L (VRAM resident=%.1f%%, pf_dblbuf=%.2f GB, O_DIRECT=%d)\n",
                    S->world, S->n_halves, S->n_halves > 1 ? "s" : "",
                    S->n_layers_loaded, (s8t_now_ms() - t0) * 1e-3, (unsigned long long)total_crc_records,
                    (double)total_pool_a_b / 1e9, sum_mx4 / nl, sum_warm / nl, base_bits,
                    (double)total_ring_b / 1e9, sum_ring / nl, base_bits,
                    S->max_cold_per_layer, res_pct, (double)(2 * S->pf_bytes) / 1e9,
                    S->layers[1] ? S->layers[1]->x3_o_direct : 0);
        }
    }
    return K31_OK;
}

namespace {
struct s8_x1_pf_split_scratch {
    int             max_M      = 0;
    int32_t*        d_vram     = nullptr;
    int32_t*        d_nvme     = nullptr;
    int32_t*        d_wave     = nullptr;
    float*          d_ytmp     = nullptr;
    k31_moe_expert* d_p2_tab[2] = {nullptr, nullptr};
    uint8_t*        h_p2_stage = nullptr;
    uint8_t*        d_p2_stage = nullptr;
};
static s8_x1_pf_split_scratch g_x1_pf_split;

static void s8t_free_x1_pf_split(void) {
    if (g_x1_pf_split.d_vram)     { cudaFree(g_x1_pf_split.d_vram);         g_x1_pf_split.d_vram     = nullptr; }
    if (g_x1_pf_split.d_nvme)     { cudaFree(g_x1_pf_split.d_nvme);         g_x1_pf_split.d_nvme     = nullptr; }
    if (g_x1_pf_split.d_wave)     { cudaFree(g_x1_pf_split.d_wave);         g_x1_pf_split.d_wave     = nullptr; }
    if (g_x1_pf_split.d_ytmp)     { cudaFree(g_x1_pf_split.d_ytmp);         g_x1_pf_split.d_ytmp     = nullptr; }
    for (int h = 0; h < 2; h++) {
        if (g_x1_pf_split.d_p2_tab[h]) { cudaFree(g_x1_pf_split.d_p2_tab[h]); g_x1_pf_split.d_p2_tab[h] = nullptr; }
    }
    if (g_x1_pf_split.h_p2_stage) { cudaFreeHost(g_x1_pf_split.h_p2_stage); g_x1_pf_split.h_p2_stage = nullptr; }
    if (g_x1_pf_split.d_p2_stage) { cudaFree(g_x1_pf_split.d_p2_stage);     g_x1_pf_split.d_p2_stage = nullptr; }
    g_x1_pf_split.max_M = 0;
}

static int s8t_ensure_x1_pf_split(int M, int need_ytmp, int n_halves = 2) {
    if (M > g_x1_pf_split.max_M || (need_ytmp && !g_x1_pf_split.d_ytmp)) {
        const int cap_M = std::max(M, std::max(2048, g_x1_pf_split.max_M));
        s8t_free_x1_pf_split();
        const size_t rb = (size_t)cap_M * K31_TOPK * sizeof(int32_t);
        if (cudaMalloc((void**)&g_x1_pf_split.d_vram, rb) != cudaSuccess ||
            cudaMalloc((void**)&g_x1_pf_split.d_nvme, rb) != cudaSuccess ||
            cudaMalloc((void**)&g_x1_pf_split.d_wave, rb) != cudaSuccess ||
            (need_ytmp && cudaMalloc((void**)&g_x1_pf_split.d_ytmp, (size_t)cap_M * K31_D * sizeof(float)) != cudaSuccess)) {
            s8t_free_x1_pf_split();
            return K31_ERR_CUDA;
        }
        g_x1_pf_split.max_M = cap_M;
    }
    const int nh = (n_halves >= 2) ? 2 : 1;
    if (!g_x1_pf_split.d_p2_tab[0] || (nh == 2 && !g_x1_pf_split.d_p2_tab[1]) ||
        !g_x1_pf_split.h_p2_stage || !g_x1_pf_split.d_p2_stage) {
        const size_t tab_b = (size_t)K31_E * sizeof(k31_moe_expert);
        const size_t stg_b = (size_t)K31_E * (2 * sizeof(k31_moe_expert) + sizeof(int32_t));
        for (int h = 0; h < nh; h++) {
            if (!g_x1_pf_split.d_p2_tab[h]) {
                if (cudaMalloc((void**)&g_x1_pf_split.d_p2_tab[h], tab_b) != cudaSuccess ||
                    cudaMemset(g_x1_pf_split.d_p2_tab[h], 0, tab_b) != cudaSuccess) {
                    s8t_free_x1_pf_split();
                    return K31_ERR_CUDA;
                }
            }
        }
        if (!g_x1_pf_split.h_p2_stage &&
            cudaHostAlloc((void**)&g_x1_pf_split.h_p2_stage, stg_b, cudaHostAllocDefault) != cudaSuccess) {
            s8t_free_x1_pf_split();
            return K31_ERR_CUDA;
        }
        if (!g_x1_pf_split.d_p2_stage &&
            cudaMalloc((void**)&g_x1_pf_split.d_p2_stage, stg_b) != cudaSuccess) {
            s8t_free_x1_pf_split();
            return K31_ERR_CUDA;
        }
    }
    return K31_OK;
}
} // namespace

static void tp2_pfc_invalidate(s8_tier_model* S);
static void s8t_pf_stream_free(void);

void s8_tier_model_free(k31_model* m) {
    if (!m || !m->s8) return;
    s8_tier_prefill_wave_end(m);
    tp2_pfc_invalidate(m->s8);
    s8t_pf_stream_free();
    s8t_free_x1_pf_split();
    s8t_tp2_free();
    s8_tier_model* S = m->s8;
    if (S->x2_bg_started) {
        pthread_mutex_lock(&S->x2_bg_mu);
        S->x2_bg_stop = 1;
        pthread_cond_broadcast(&S->x2_bg_cv);
        pthread_mutex_unlock(&S->x2_bg_mu);
        pthread_join(S->x2_bg_th, nullptr);
        S->x2_bg_started = 0;
    }
    s8t_lm_free_all(S);
    if (S->x2_upload_ev) cudaEventDestroy(S->x2_upload_ev);
    if (S->x2_copy_s) cudaStreamDestroy(S->x2_copy_s);
    s8t_free_mapped_4k(S->h_x2_stage_raw, S->h_x2_stage_reg);
    s8t_free_mapped_4k(S->h_x1_pf_raw, S->x1_pf_reg);
    if (S->h_x1_pf_ridx) cudaFreeHost(S->h_x1_pf_ridx);
    if (S->h_x1_pf_rw) cudaFreeHost(S->h_x1_pf_rw);
    if (S->h_x1_patch_ids) cudaFreeHost(S->h_x1_patch_ids);
    if (S->h_x1_patch_ents) cudaFreeHost(S->h_x1_patch_ents);
    if (S->h_x1_patch_fmts) cudaFreeHost(S->h_x1_patch_fmts);
    if (S->d_x1_patch_ids) cudaFree(S->d_x1_patch_ids);
    if (S->d_x1_patch_ents) cudaFree(S->d_x1_patch_ents);
    if (S->d_x1_patch_fmts) cudaFree(S->d_x1_patch_fmts);
    for (int h = 0; h < 2; h++) {
        if (S->d_x2_pool[h]) { cudaFree(S->d_x2_pool[h]); S->d_x2_pool[h] = nullptr; }
    }
    pthread_mutex_destroy(&S->x2_bg_mu);
    pthread_cond_destroy(&S->x2_bg_cv);
    s8t_io_pool_free(&S->io);
    for (int L = 0; L < K31_LAYERS; L++) {
        if (S->layers[L]) {
            s8t_free_layer(S->layers[L]);
            S->layers[L] = nullptr;
        }
        if (S->layers_h1[L]) {
            s8t_free_layer(S->layers_h1[L]);
            S->layers_h1[L] = nullptr;
        }
    }
    s8t_free_mapped_4k(S->h_stage_raw, S->stage_registered);
    for (int b = 0; b < 2; b++) {
        if (S->pf_done[b]) cudaEventDestroy(S->pf_done[b]);
        s8t_free_mapped_4k(S->h_pf_raw[b], S->pf_registered[b]);
    }
    if (S->h_ridx) cudaFreeHost(S->h_ridx);
    if (S->h_ridx_hit) cudaFreeHost(S->h_ridx_hit);
    if (S->h_ridx_miss) cudaFreeHost(S->h_ridx_miss);
    if (S->d_ridx_hit) cudaFree(S->d_ridx_hit);
    if (S->d_ridx_miss) cudaFree(S->d_ridx_miss);
    if (S->d_y_miss) cudaFree(S->d_y_miss);
    if (S->d_pf_y_h1) cudaFree(S->d_pf_y_h1);
    for (int r = 0; r < K31_S8_PATCH_RING; r++) {
        if (S->patch_ev[r]) cudaEventDestroy(S->patch_ev[r]);
    }
    if (S->h_patch_ids) cudaFreeHost(S->h_patch_ids);
    if (S->h_patch_ents) cudaFreeHost(S->h_patch_ents);
    if (S->d_patch_ids) cudaFree(S->d_patch_ids);
    if (S->d_patch_ents) cudaFree(S->d_patch_ents);
    delete S;
    m->s8 = nullptr;
}

void s8_tier_model_print_stats(const k31_model* m) {
    if (!m || !m->s8 || m->rank != 0) return;
    const s8_tier_model* S = m->s8;
    uint64_t dec_calls = 0, pf_calls = 0, lookups = 0, pa_hits = 0, rg_hits = 0, misses = 0;
    uint64_t bypass = 0, promos = 0, evicts = 0, wasted = 0, pf_fetch = 0, crc_chk = 0, nvme_b = 0;
    double dec_io_ms = 0.0, pf_io_ms = 0.0;
    for (int L = 1; L < K31_LAYERS; L++) {
        const s8_layer_tier* T = S->layers[L];
        if (!T) continue;
        dec_calls += T->stats.decode_calls;
        pf_calls  += T->stats.prefill_calls;
        lookups   += T->stats.lookups;
        pa_hits   += T->stats.pool_a_hits;
        rg_hits   += T->stats.ring_hits;
        misses    += T->stats.cold_misses;
        bypass    += T->stats.bypass_stage;
        promos    += T->stats.promotions;
        evicts    += T->stats.evictions;
        wasted    += T->stats.wasted_evictions;
        pf_fetch  += T->stats.prefill_fetched;
        crc_chk   += T->stats.crc_checked;
        nvme_b    += T->stats.nvme_bytes_read;
        dec_io_ms += T->stats.decode_io_wait_ms;
        pf_io_ms  += T->stats.prefill_io_wait_ms;
    }
    if (S->is_x1_mode && S->x2_stat_steps > 0) {
        int nx2 = 0, cap2 = 0;
        s8_tier_x2_counts(S, &nx2, &cap2);
        fprintf(stderr,
                "[rank 0] S8_X1_LIVEMIX (steps=%llu full_lm=%d): >=2b=%d/%d hits=(2b:%llu 1b:%llu) "
                "prom=%llu ev=%llu pair_swaps=%llu d2d_upg=%llu ov_prom=%llu arq_vic_ev=%llu nvme=%.1f MB crc64_ok=%llu\n",
                (unsigned long long)S->x2_stat_steps, s8t_lm_active(S) ? 1 : 0, nx2, cap2,
                (unsigned long long)S->x2_stat_hits_2b, (unsigned long long)S->x2_stat_hits_1b,
                (unsigned long long)S->x2_stat_promotes, (unsigned long long)S->x2_stat_evictions,
                (unsigned long long)g_s8_lm.stat_pair_swaps, (unsigned long long)g_s8_lm.stat_d2d_upgrades,
                (unsigned long long)g_s8_lm.stat_ov_promotes, (unsigned long long)g_s8_lm.stat_arq_vic_evicts,
                (double)S->x2_stat_bytes_read / (1024.0 * 1024.0), (unsigned long long)S->x2_stat_crc_ok);
    }
    if (!dec_calls && !pf_calls) return;
    const double hit_pct = lookups ? 100.0 * (double)(pa_hits + rg_hits) / (double)lookups : 100.0;
    const double pa_pct  = lookups ? 100.0 * (double)pa_hits / (double)lookups : 0.0;
    const double rg_pct  = lookups ? 100.0 * (double)rg_hits / (double)lookups : 0.0;
    fprintf(stderr,
            "[rank 0] S8_TIER (dec_calls=%llu pf_calls=%llu): decode_hit=%.2f%% (PoolA=%.2f%% Ring=%.2f%%) "
            "cold_miss=%llu (promo=%llu bypass=%llu evict=%llu wasted=%llu) pf_fetched=%llu crc64_ok=%llu "
            "nvme=%.1f MB io_wait=(dec %.1f ms, pf %.1f ms)\n",
            (unsigned long long)dec_calls, (unsigned long long)pf_calls, hit_pct, pa_pct, rg_pct,
            (unsigned long long)misses, (unsigned long long)promos, (unsigned long long)bypass,
            (unsigned long long)evicts, (unsigned long long)wasted,
            (unsigned long long)pf_fetch, (unsigned long long)crc_chk,
            (double)nvme_b / (1024.0 * 1024.0), dec_io_ms, pf_io_ms);
}

int s8_tier_is_pool_a(const s8_tier_model* S, int L, int e) {
    if (!S || L < 1 || L >= K31_LAYERS) return 0;
    const s8_layer_tier* T = S->layers[L];
    if (!T || e < 0 || e >= T->n_experts) return 0;
    return T->is_pool_a[(size_t)e] ? 1 : 0;
}

int s8_tier_needs_xlive(const k31_model* m) {
    return (m && m->s8 && m->s8->is_x1_mode && (m->s8->x2_cap > 0 || m->s8->n_static_x2 > 0 || m->s8->x1_pf_cap > 0)) ? 1 : 0;
}

int s8_tier_is_x2_resident(const s8_tier_model* S, int L, int e) {
    if (!S || !S->is_x1_mode || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return 0;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    return (k < S->x2_resident.size() && S->x2_resident[k]) ? 1 : 0;
}

int s8_tier_is_x2_evicting(const s8_tier_model* S, int L, int e) {
    if (!s8t_lm_active(S) || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return 0;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    if (k >= g_s8_lm.exp_inflight.size() || !g_s8_lm.exp_inflight[k]) return 0;
    const int32_t sl = (k < S->x2_exp_slot.size()) ? S->x2_exp_slot[k] : -1;
    return (sl >= 0 && sl < S->x2_cap) ? 1 : 0;
}

int s8_tier_is_x2_promoting(const s8_tier_model* S, int L, int e) {
    if (!S || !S->is_x1_mode || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return 0;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    return (k < S->x2_exp_slot.size() && S->x2_exp_slot[k] == -2) ? 1 : 0;
}

int s8_tier_x2_counts(const s8_tier_model* S, int* out_n_x2, int* out_cap_x2,
                      uint64_t* out_hits_1b, uint64_t* out_promotes) {
    if (!S || !S->is_x1_mode) {
        if (out_n_x2) *out_n_x2 = 0;
        if (out_cap_x2) *out_cap_x2 = 0;
        if (out_hits_1b) *out_hits_1b = 0;
        if (out_promotes) *out_promotes = 0;
        return 0;
    }
    int n_res = 0;
    for (size_t k = K31_E; k < S->x2_resident.size(); k++) if (S->x2_resident[k]) n_res++;
    if (out_n_x2) *out_n_x2 = n_res;
    if (out_cap_x2) *out_cap_x2 = std::max(n_res, S->n_static_x2 + S->x2_resident_cap + S->x2_lent_usable_cap);
    if (out_hits_1b) *out_hits_1b = S->x2_stat_hits_1b;
    if (out_promotes) *out_promotes = S->x2_stat_promotes;
    return 1;
}

static int32_t s8t_x1_alloc_free_x2_slot(s8_tier_model* S) {
    // Prune any unusable revoked slots and prefer: Permanent d_x2_pool (tier 0) > Free-KV (tier 1) > Lent Prefill (tier 2)
    int best_idx = -1;
    int best_tier = 99;
    size_t w = 0;
    for (size_t i = 0; i < S->x2_free.size(); i++) {
        const int32_t sid = S->x2_free[i];
        if (sid < 0 || sid >= S->x2_tot_slots || !S->x2_slot_usable[(size_t)sid] || S->x2_slots[(size_t)sid].used) {
            continue;
        }
        int tier = 3;
        if (sid < S->x2_cap) {
            tier = 0;
        } else if (sid >= S->x2_kv_slot_base) {
            tier = 1;
        } else {
            const int pf_idx = sid - S->x2_pf_slot_base;
            const int bcap = std::max(1, S->x1_pf_cap / 2);
            const int boff = pf_idx % bcap;
            // Prefer persistent PF zones [88..183] / [272..335] (tier 2) over transient PF workspace [0..87] / [184..271] (tier 3)
            tier = (boff >= 88) ? 2 : 3;
        }
        S->x2_free[w] = sid;
        if (tier <= best_tier) {
            best_tier = tier;
            best_idx = (int)w;
        }
        w++;
    }
    S->x2_free.resize(w);
    if (best_idx < 0) return -1;
    const int32_t chosen = S->x2_free[(size_t)best_idx];
    S->x2_free[(size_t)best_idx] = S->x2_free.back();
    S->x2_free.pop_back();
    return chosen;
}

static void s8t_x1_push_free_unique(s8_tier_model* S, int32_t sid) {
    if (!S || sid < 0 || sid >= S->x2_tot_slots || !S->x2_slot_usable[(size_t)sid] || S->x2_slots[(size_t)sid].used) return;
    if (s8t_lm_active(S) && sid < S->x2_cap) {
        for (size_t i = 0; i < g_s8_lm.free_x2.size(); i++) if (g_s8_lm.free_x2[i] == sid) return;
        g_s8_lm.free_x2.push_back(sid);
        return;
    }
    for (size_t i = 0; i < S->x2_free.size(); i++) {
        if (S->x2_free[i] == sid) return;
    }
    S->x2_free.push_back(sid);
}

static void s8t_lm_push_free_x1_unique(int32_t x1_sid) {
    if (!g_s8_lm.enabled || x1_sid < 0 || x1_sid >= g_s8_lm.x1_cap) return;
    for (size_t i = 0; i < g_s8_lm.free_x1.size(); i++) if (g_s8_lm.free_x1[i] == x1_sid) return;
    g_s8_lm.free_x1.push_back(x1_sid);
}

static int s8t_x1_commit_one_bg_job(k31_model* m, s8_tier_model* S, size_t i, bool use_lm,
                                    cudaStream_t stream, int* out_changed, bool immediate_quar_release) {
    const uint8_t fmt_2b = K31_EXP_FMT_EXL3;
    const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
    const s8_tier_model::s8_x2_async_job& jb = S->x2_jobs[i];
    const size_t k = (size_t)jb.layer * K31_E + (size_t)jb.expert;
    if (use_lm) {
        S->x2_stat_crc_ok += __atomic_exchange_n(&g_s8_lm.job_ext[i].crc_ok_add, 0u, __ATOMIC_RELAXED);
    }
    if (!use_lm || g_s8_lm.job_ext[i].kind == 0) {
        if (use_lm && k < g_s8_lm.exp_inflight.size()) g_s8_lm.exp_inflight[k] = 0;
        const bool slot_ok = (jb.slot_id >= 0 && jb.slot_id < S->x2_tot_slots && S->x2_slot_usable[(size_t)jb.slot_id]);
        if (jb.ok && slot_ok) {
            for (int h = 0; h < S->n_halves; h++) {
                k31_moe_layer* md = (h == 0) ? &m->L[jb.layer].moe_dev : &m->L[jb.layer].h1->moe_dev;
                k31_moe_expert ex2 = s8t_x2_slot_expert(S, jb.slot_id, h);
                if (k31_moe_layer_update_experts(md, &jb.expert, &ex2, &fmt_2b, 1, stream) != K31_OK)
                    return K31_ERR_CUDA;
            }
            if (jb.slot_id >= S->x2_kv_slot_base) {
                s8t_kv_x2_note_decode_bind(jb.slot_id - S->x2_kv_slot_base, jb.layer, jb.expert, S->x2_score[k], S->x2_pf_epoch);
            }
            S->x2_exp_slot[k] = jb.slot_id;
            S->x2_resident[k] = 1;
            S->x2_slots[(size_t)jb.slot_id] = {jb.layer, jb.expert, 1, 0, 0, S->x2_score[k], S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
            S->x2_stat_promotes++;
            if (use_lm) g_s8_lm.stat_ov_promotes++;
            S->x2_stat_bytes_read += jb.bytes_read;
            arq_on_x2_committed(m, jb.layer, jb.expert);
            if (out_changed) *out_changed = 1;
        } else {
            if (S->x2_exp_slot[k] == -2) S->x2_exp_slot[k] = -1;
            s8t_x1_push_free_unique(S, jb.slot_id);
            if (S->x2_active > 0) S->x2_active--;
        }
        return K31_OK;
    }

    // Shadow-Free Atomic Pair-Swap commit (kind == 1: cold 1b -> perm 2b; kind == 2: overlay 2b -> perm 2b D2D)
    const s8_lm_job_ext& ext = g_s8_lm.job_ext[i];
    const size_t kd = (size_t)ext.vic_L * K31_E + (size_t)ext.vic_e;
    if (k < g_s8_lm.exp_inflight.size())  g_s8_lm.exp_inflight[k] = 0;
    if (kd < g_s8_lm.exp_inflight.size()) g_s8_lm.exp_inflight[kd] = 0;

    const bool state_ok = (jb.slot_id >= 0 && jb.slot_id < S->x2_cap &&
                           ext.new_x1_sid >= 0 && ext.new_x1_sid < g_s8_lm.x1_cap &&
                           ext.vic_x2_sid >= 0 && ext.vic_x2_sid < S->x2_cap &&
                           ext.src_x1_sid >= 0 && ext.src_x1_sid < g_s8_lm.x1_cap &&
                           S->x2_exp_slot[kd] == ext.vic_x2_sid &&
                           g_s8_lm.x1_exp_slot[k] == ext.src_x1_sid &&
                           ((ext.kind == 1 && S->x2_exp_slot[k] == -2) ||
                            (ext.kind == 2 && S->x2_exp_slot[k] == ext.d2d_src_vsid)));
    if (jb.ok && ext.x1_ok && state_ok) {
        if (arq_expert_holds_residual(m, ext.vic_L, ext.vic_e)) {
            if (arq_evict_expert(m, ext.vic_L, ext.vic_e, stream) < 0) return K31_ERR_CUDA;
            g_s8_lm.stat_arq_vic_evicts++;
        }
        // 1. Bind victim d to its newly uploaded 1-bit slot new_x1_sid in d_x1_pool
        g_s8_lm.x1_exp_slot[kd] = ext.new_x1_sid;
        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* Thd = (h == 0) ? S->layers[ext.vic_L] : S->layers_h1[ext.vic_L];
            k31_moe_layer* mdd = (h == 0) ? &m->L[ext.vic_L].moe_dev : &m->L[ext.vic_L].h1->moe_dev;
            k31_moe_expert ex1 = s8t_x1_base_entry(S, Thd, ext.vic_L, ext.vic_e);
            if (k31_moe_layer_update_experts(mdd, &ext.vic_e, &ex1, &fmt_1b, 1, stream) != K31_OK)
                return K31_ERR_CUDA;
        }
        S->x2_resident[kd] = 0;
        S->x2_exp_slot[kd] = -1;
        S->x2_slots[(size_t)ext.vic_x2_sid].used = 0;
        S->x2_stat_evictions++;

        // 2. Bind incoming expert u to its newly uploaded/D2D-copied permanent 2-bit slot jb.slot_id in d_x2_pool
        for (int h = 0; h < S->n_halves; h++) {
            k31_moe_layer* mdu = (h == 0) ? &m->L[jb.layer].moe_dev : &m->L[jb.layer].h1->moe_dev;
            k31_moe_expert ex2 = s8t_x2_slot_expert(S, jb.slot_id, h);
            if (k31_moe_layer_update_experts(mdu, &jb.expert, &ex2, &fmt_2b, 1, stream) != K31_OK)
                return K31_ERR_CUDA;
        }
        g_s8_lm.x1_exp_slot[k] = -1;
        if (ext.kind == 2 && ext.d2d_src_vsid >= S->x2_cap && ext.d2d_src_vsid < S->x2_tot_slots) {
            if (ext.d2d_src_vsid >= S->x2_kv_slot_base) {
                s8t_kv_x2_note_decode_evict(ext.d2d_src_vsid - S->x2_kv_slot_base);
            }
            S->x2_slots[(size_t)ext.d2d_src_vsid].used = 0;
            if (S->x2_active > S->x2_resident_cap) S->x2_active--;
            if (immediate_quar_release) s8t_x1_push_free_unique(S, ext.d2d_src_vsid);
            else                        S->x2_quar.push_back({ext.d2d_src_vsid, S->x2_stat_steps + 1});
            g_s8_lm.stat_d2d_upgrades++;
        } else if (ext.kind == 1 && ext.d2d_kv_idx >= 0) {
            s8t_kv_x2_drop_slot(ext.d2d_kv_idx);
            g_s8_lm.stat_d2d_upgrades++;
        }

        const float eff_sc = std::max(S->x2_score[k], g_s8_lm.prior[k]);
        S->x2_score[k] = eff_sc;
        S->x2_exp_slot[k] = jb.slot_id;
        S->x2_resident[k] = 1;
        S->x2_slots[(size_t)jb.slot_id] = {jb.layer, jb.expert, 1, 0, 0, eff_sc, S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
        S->x2_stat_promotes++;
        g_s8_lm.stat_pair_swaps++;
        S->x2_stat_bytes_read += jb.bytes_read + ext.x1_bytes_read;

        if (immediate_quar_release) {
            s8t_lm_push_free_x1_unique(ext.src_x1_sid);
            s8t_x1_push_free_unique(S, ext.vic_x2_sid);
        } else {
            g_s8_lm.quar_x1.push_back({ext.src_x1_sid, S->x2_stat_steps + 1});
            g_s8_lm.quar_x2.push_back({ext.vic_x2_sid, S->x2_stat_steps + 1});
        }
        arq_on_x2_committed(m, jb.layer, jb.expert);
        if (out_changed) *out_changed = 1;
    } else {
        if (ext.kind == 1 && S->x2_exp_slot[k] == -2) S->x2_exp_slot[k] = -1;
        s8t_lm_push_free_x1_unique(ext.new_x1_sid);
        s8t_x1_push_free_unique(S, jb.slot_id);
    }
    return K31_OK;
}

static int s8t_x1_harvest_ready_pairs(k31_model* m, s8_tier_model* S, cudaStream_t stream,
                                      int* out_changed, bool count_early) {
    if (!s8t_lm_active(S) || !g_s8_lm.pair_stream_active) return K31_OK;
    const size_t n = S->x2_jobs.size();
    if (g_s8_lm.job_ext.size() != n || n > (size_t)S8_LM_MAX_STAGE) return K31_OK;
    for (size_t i = 0; i < n; i++) {
        const uint8_t pst = g_s8_lm.pair_state[i].load(std::memory_order_acquire);
        if (pst == 0 || pst == 3) continue;
        if (pst == 1 && g_s8_lm.pair_ev[i] && cudaEventQuery(g_s8_lm.pair_ev[i]) != cudaSuccess) continue;
        int rc = s8t_x1_commit_one_bg_job(m, S, i, true, stream, out_changed, false);
        if (rc != K31_OK) return rc;
        g_s8_lm.pair_state[i].store(3, std::memory_order_release);
        if (count_early && pst == 1) g_s8_lm.stat_early_commits++;
    }
    return K31_OK;
}

static int s8t_x1_harvest_bg_jobs(k31_model* m, s8_tier_model* S, cudaStream_t stream,
                                  int* out_changed, bool immediate_quar_release) {
    const bool use_lm = (s8t_lm_active(S) && g_s8_lm.job_ext.size() == S->x2_jobs.size());
    const bool had_stream = (use_lm && g_s8_lm.pair_stream_active && S->x2_jobs.size() <= (size_t)S8_LM_MAX_STAGE);

    for (size_t i = 0; i < S->x2_jobs.size(); i++) {
        if (had_stream && g_s8_lm.pair_state[i].load(std::memory_order_acquire) == 3) continue;
        int rc = s8t_x1_commit_one_bg_job(m, S, i, use_lm, stream, out_changed, immediate_quar_release);
        if (rc != K31_OK) return rc;
        if (had_stream) g_s8_lm.pair_state[i].store(3, std::memory_order_release);
    }
    g_s8_lm.pair_stream_active = 0;
    S->x2_jobs.clear();
    g_s8_lm.job_ext.clear();
    return K31_OK;
}

static int s8t_x1_pick_x2_victim(const k31_model* m, const s8_tier_model* S) {
    const uint64_t min_age = 4;
    int best = -1;
    for (size_t i = 0; i < S->x2_dyn_slots.size(); i++) {
        const int32_t sl = S->x2_dyn_slots[i];
        if (sl < 0 || sl >= S->x2_tot_slots || !S->x2_slot_usable[(size_t)sl]) continue;
        const s8_tier_model::s8_x2_slot_entry& ent = S->x2_slots[(size_t)sl];
        if (!ent.used || ent.pinned) continue;
        // CRITICAL 4-tier invariant: never evict a 2-bit expert while ARQ holds (or is uploading) a 3/4-bit residual for it!
        if (arq_expert_holds_residual(m, ent.layer, ent.expert)) continue;
        if (S->x2_stat_steps >= ent.promoted_step && (S->x2_stat_steps - ent.promoted_step) < min_age) continue;
        if (best < 0 || ent.priority < S->x2_slots[(size_t)best].priority ||
            (ent.priority == S->x2_slots[(size_t)best].priority && ent.last_step < S->x2_slots[(size_t)best].last_step)) {
            best = sl;
        }
    }
    return best;
}

static int s8t_x1_schedule_promotions(k31_model* m, s8_tier_model* S, cudaStream_t compute_s, int* out_changed, int eff_promote_cap = 0) {
    if (eff_promote_cap <= 0) eff_promote_cap = (g_s8_dyn.cur_dyn_promote > 0) ? g_s8_dyn.cur_dyn_promote : S->cfg.x2_promote_per_step;
    const int stg_lim = (S->x2_stage_slots > 0) ? std::min(S8_LM_MAX_STAGE, S->x2_stage_slots) : S8_LM_MAX_STAGE;
    eff_promote_cap = std::max(1, std::min(eff_promote_cap, stg_lim));
    g_s8_dyn.cur_dyn_promote = eff_promote_cap;
    const bool use_lm = s8t_lm_active(S);
    if (!use_lm && S->x2_pending.empty()) return K31_OK;
    const int bg_busy = S->x2_async_mode && S->x2_bg_busy;
    if (bg_busy) {
        // Retain pending demand across busy worker steps instead of discarding active domain requests!
        return K31_OK;
    }

    size_t wp = 0;
    for (size_t i = 0; i < S->x2_pending.size(); i++) {
        const int L = S->x2_pending[i].layer;
        const int e = S->x2_pending[i].expert;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (S->x2_exp_slot[k] != -1) {
            S->x2_in_pend[k] = 0;
            continue;
        }
        S->x2_pending[wp++] = {L, e, S->x2_score[k]};
    }
    S->x2_pending.resize(wp);

    if (use_lm) {
        if (!S->x2_pending.empty()) {
            std::sort(S->x2_pending.begin(), S->x2_pending.end(),
                      [](const s8_tier_model::s8_x2_cand& a, const s8_tier_model::s8_x2_cand& b) {
                          if (a.score != b.score) return a.score > b.score;
                          if (a.layer != b.layer) return a.layer < b.layer;
                          return a.expert < b.expert;
                      });
        }
        const float admit_score = 1.0f;
        const float hyst_ov     = 1.15f;
        const float hyst_perm   = 1.25f;
        const int ov_spare = (S->x2_async_mode && S->x2_lent_usable_cap > 2 * S->cfg.x2_promote_per_step)
            ? S->cfg.x2_promote_per_step : 0;
        const int eff_ov_cap = std::max(0, S->x2_lent_usable_cap - ov_spare);
        int scheduled = 0;

        auto eff_perm_vic_pr = [&](int32_t sl) -> float {
            const auto& ent = S->x2_slots[(size_t)sl];
            float pr = ent.priority;
            const int bits = arq_get_expert_bits(m, ent.layer, ent.expert);
            if (bits >= 4)      pr *= 1.60f;
            else if (bits == 3) pr *= 1.35f;
            return pr;
        };

        auto pick_perm_victim = [&]() -> int32_t {
            const uint64_t min_age = 8;
            int32_t best = -1;
            float best_pr = 1e30f;
            for (int32_t sl = 0; sl < S->x2_cap; sl++) {
                const auto& ent = S->x2_slots[(size_t)sl];
                if (!ent.used || ent.pinned) continue;
                const size_t kd = (size_t)ent.layer * K31_E + (size_t)ent.expert;
                if (g_s8_lm.exp_inflight[kd]) continue;
                if (arq_expert_has_inflight_bg(m, ent.layer, ent.expert)) continue;
                const bool untouched_init = (ent.from_init && ent.last_step == 0 && (S->x2_stat_steps >= 2 || S->x2_pf_epoch >= 1));
                if (!untouched_init && S->x2_stat_steps >= ent.promoted_step && (S->x2_stat_steps - ent.promoted_step) < min_age) continue;
                const float pr = eff_perm_vic_pr(sl);
                if (best < 0 || pr < best_pr || (pr == best_pr && ent.last_step < S->x2_slots[(size_t)best].last_step)) {
                    best = sl;
                    best_pr = pr;
                }
            }
            return best;
        };

        auto pick_ov_victim = [&]() -> int32_t {
            const uint64_t min_age = 4;
            int32_t best = -1;
            for (int32_t sl = S->x2_cap; sl < S->x2_tot_slots; sl++) {
                if (!S->x2_slot_usable[(size_t)sl]) continue;
                const auto& ent = S->x2_slots[(size_t)sl];
                if (!ent.used || ent.pinned) continue;
                const size_t kv = (size_t)ent.layer * K31_E + (size_t)ent.expert;
                if (g_s8_lm.exp_inflight[kv]) continue;
                if (arq_expert_holds_residual(m, ent.layer, ent.expert) || arq_expert_has_inflight_bg(m, ent.layer, ent.expert)) continue;
                if (S->x2_stat_steps >= ent.promoted_step && (S->x2_stat_steps - ent.promoted_step) < min_age) continue;
                if (best < 0 || ent.priority < S->x2_slots[(size_t)best].priority ||
                    (ent.priority == S->x2_slots[(size_t)best].priority && ent.last_step < S->x2_slots[(size_t)best].last_step)) {
                    best = sl;
                }
            }
            return best;
        };

        static int max_joint_notify = -1;
        if (max_joint_notify < 0) {
            const char* je = getenv("K31_ARQ_JOINT_PER_STEP");
            max_joint_notify = (je && *je) ? std::max(0, atoi(je)) : 6;
        }
        int joint_notified = 0;
        auto notify_joint_if_top = [&](int L, int e) {
            if (joint_notified < max_joint_notify) {
                arq_on_x2_promoting_joint(m, L, e);
                joint_notified++;
            }
        };

        auto schedule_cold_pair_swap = [&](int L, int e, size_t k, float sc, int32_t vic_p) -> bool {
            if (g_s8_lm.free_x1.empty() || g_s8_lm.free_x2.empty()) return false;
            const int32_t x1_new = g_s8_lm.free_x1.back(); g_s8_lm.free_x1.pop_back();
            const int32_t x2_new = g_s8_lm.free_x2.back(); g_s8_lm.free_x2.pop_back();
            const int Lv = S->x2_slots[(size_t)vic_p].layer, ev = S->x2_slots[(size_t)vic_p].expert;
            const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
            const int kv_hit = s8t_kv_x2_lookup(L, e);
            S->x2_exp_slot[k] = -2;
            g_s8_lm.exp_inflight[k] = 1;
            g_s8_lm.exp_inflight[kv] = 1;
            S->x2_jobs.push_back({L, e, x2_new, sc, 0, 0});
            g_s8_lm.job_ext.push_back({1, Lv, ev, vic_p, x1_new, g_s8_lm.x1_exp_slot[k], -1, kv_hit, 0, 0, {0, 0}, {0, 0}, 0});
            scheduled++;
            notify_joint_if_top(L, e);
            return true;
        };

        // Pass A: Promote top 1-bit candidates into free Virtual Overlay slots OR Pair-Swap / evict weakest 2-bit resident!
        const int p1_budget = (S->x2_lent_usable_cap > 0 && eff_promote_cap > 6)
            ? (eff_promote_cap - 4) : eff_promote_cap;
        for (size_t ci = 0; ci < S->x2_pending.size() && scheduled < p1_budget; ci++) {
            const int L = S->x2_pending[ci].layer;
            const int e = S->x2_pending[ci].expert;
            const float sc = S->x2_pending[ci].score;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (S->x2_exp_slot[k] != -1 || g_s8_lm.exp_inflight[k]) continue;

            if ((S->x2_active - S->x2_resident_cap) < eff_ov_cap) {
                const int32_t ov_sid = s8t_x1_alloc_free_x2_slot(S);
                if (ov_sid >= S->x2_cap) {
                    S->x2_active++;
                    S->x2_exp_slot[k] = -2;
                    g_s8_lm.exp_inflight[k] = 1;
                    S->x2_jobs.push_back({L, e, ov_sid, sc, 0, 0});
                    g_s8_lm.job_ext.push_back({0, 0, 0, -1, -1, -1, -1, -1, 0, 0, {0, 0}, {0, 0}, 1});
                    scheduled++;
                    notify_joint_if_top(L, e);
                    continue;
                }
            }

            if (sc < admit_score) break;
            if ((int)S->x2_hits[k] < S->cfg.x2_admit_hits) continue;

            const bool can_pair = (!g_s8_lm.is_arena_tail[k] && g_s8_lm.x1_exp_slot[k] >= 0 &&
                                   !g_s8_lm.free_x1.empty() && !g_s8_lm.free_x2.empty());
            const int32_t vic_p = can_pair ? pick_perm_victim() : -1;
            const int32_t vic_o = pick_ov_victim();
            const float pr_p = (vic_p >= 0) ? eff_perm_vic_pr(vic_p) : 1e30f;
            const float pr_o = (vic_o >= 0) ? S->x2_slots[(size_t)vic_o].priority : 1e30f;

            if (vic_p >= 0 && (vic_o < 0 || pr_p <= pr_o) && sc >= hyst_perm * pr_p) {
                if (schedule_cold_pair_swap(L, e, k, sc, vic_p)) continue;
            }
            if (vic_o >= 0 && sc >= hyst_ov * pr_o) {
                const int32_t ov_sid = s8t_x1_alloc_free_x2_slot(S);
                if (ov_sid >= S->x2_cap) {
                    const int Lv = S->x2_slots[(size_t)vic_o].layer, ev = S->x2_slots[(size_t)vic_o].expert;
                    const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
                    const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
                    for (int h = 0; h < S->n_halves; h++) {
                        s8_layer_tier* Th = (h == 0) ? S->layers[Lv] : S->layers_h1[Lv];
                        k31_moe_layer* md = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
                        k31_moe_expert ex1 = s8t_x1_base_entry(S, Th, Lv, ev);
                        if (k31_moe_layer_update_experts(md, &ev, &ex1, &fmt_1b, 1, compute_s) != K31_OK) {
                            s8t_x1_push_free_unique(S, ov_sid);
                            return K31_ERR_CUDA;
                        }
                    }
                    if (vic_o >= S->x2_kv_slot_base) s8t_kv_x2_note_decode_evict(vic_o - S->x2_kv_slot_base);
                    S->x2_resident[kv] = 0;
                    S->x2_exp_slot[kv] = -1;
                    S->x2_slots[(size_t)vic_o].used = 0;
                    S->x2_stat_evictions++;
                    S->x2_quar.push_back({vic_o, S->x2_stat_steps + 1});
                    if (out_changed) *out_changed = 1;

                    S->x2_exp_slot[k] = -2;
                    g_s8_lm.exp_inflight[k] = 1;
                    S->x2_jobs.push_back({L, e, ov_sid, sc, 0, 0});
                    g_s8_lm.job_ext.push_back({0, 0, 0, -1, -1, -1, -1, -1, 0, 0, {0, 0}, {0, 0}, 1});
                    scheduled++;
                    notify_joint_if_top(L, e);
                    continue;
                }
            }
            if (vic_p >= 0 && sc >= hyst_perm * pr_p) {
                if (schedule_cold_pair_swap(L, e, k, sc, vic_p)) continue;
            }
        }

        // Pass B (Stage L2): Upgrade hot Virtual Overlay (Free-KV / Prefill_2bit) 2-bit experts into Shadow-Free Permanent d_x2_pool
        // via pure GPU D2D copy (0 B X2 NVMe read!), reading only the downgraded permanent victim's 1.08 MB X1 record!
        if (scheduled < eff_promote_cap && !g_s8_lm.free_x1.empty() && !g_s8_lm.free_x2.empty()) {
            struct ov_upg_cand { int32_t vsid; int L, e; float sort_sc; float raw_sc; };
            std::vector<ov_upg_cand> upgs;
            for (int32_t vsid = S->x2_cap; vsid < S->x2_tot_slots; vsid++) {
                if (!S->x2_slot_usable[(size_t)vsid]) continue;
                const auto& ent = S->x2_slots[(size_t)vsid];
                if (!ent.used || ent.pinned) continue;
                const size_t ku = (size_t)ent.layer * K31_E + (size_t)ent.expert;
                if (S->x2_exp_slot[ku] != vsid) continue;
                if (g_s8_lm.is_arena_tail[ku] || g_s8_lm.x1_exp_slot[ku] < 0 || g_s8_lm.exp_inflight[ku]) continue;
                const float rsc = S->x2_score[ku];
                if (rsc < admit_score || (int)S->x2_hits[ku] < S->cfg.x2_admit_hits) continue;
                const float arq_boost = arq_expert_holds_residual(m, ent.layer, ent.expert) ? 1.35f : 1.0f;
                upgs.push_back({vsid, ent.layer, ent.expert, rsc * arq_boost, rsc});
            }
            if (!upgs.empty()) {
                std::sort(upgs.begin(), upgs.end(), [](const ov_upg_cand& a, const ov_upg_cand& b) {
                    return (a.sort_sc != b.sort_sc) ? (a.sort_sc > b.sort_sc) : (a.vsid < b.vsid);
                });
                const int max_d2d = std::min(12, eff_promote_cap - scheduled);
                int n_d2d = 0;
                for (size_t ui = 0; ui < upgs.size() && n_d2d < max_d2d && scheduled < eff_promote_cap; ui++) {
                    if (g_s8_lm.free_x1.empty() || g_s8_lm.free_x2.empty()) break;
                    const int32_t vic_p = pick_perm_victim();
                    if (vic_p < 0) break;
                    const float pr_p = eff_perm_vic_pr(vic_p);
                    if (upgs[ui].sort_sc < hyst_perm * pr_p) break;

                    const int Lu = upgs[ui].L, eu = upgs[ui].e;
                    const size_t ku = (size_t)Lu * K31_E + (size_t)eu;
                    const int Lv = S->x2_slots[(size_t)vic_p].layer, ev = S->x2_slots[(size_t)vic_p].expert;
                    const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
                    const int32_t x1_new = g_s8_lm.free_x1.back(); g_s8_lm.free_x1.pop_back();
                    const int32_t x2_new = g_s8_lm.free_x2.back(); g_s8_lm.free_x2.pop_back();

                    g_s8_lm.exp_inflight[ku] = 1;
                    g_s8_lm.exp_inflight[kv] = 1;
                    S->x2_jobs.push_back({Lu, eu, x2_new, upgs[ui].raw_sc, 0, 0});
                    g_s8_lm.job_ext.push_back({2, Lv, ev, vic_p, x1_new, g_s8_lm.x1_exp_slot[ku], upgs[ui].vsid, -1, 0, 0, {0, 0}, {0, 0}, 0});
                    scheduled++;
                    n_d2d++;
                }
            }
        }

        // If Pass B didn't use all remaining slots, allow Pass A overflow candidates to use remaining slots!
        for (size_t ci = 0; ci < S->x2_pending.size() && scheduled < eff_promote_cap; ci++) {
            const int L = S->x2_pending[ci].layer;
            const int e = S->x2_pending[ci].expert;
            const float sc = S->x2_pending[ci].score;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (S->x2_exp_slot[k] != -1 || g_s8_lm.exp_inflight[k]) continue;
            if ((S->x2_active - S->x2_resident_cap) < eff_ov_cap) {
                const int32_t ov_sid = s8t_x1_alloc_free_x2_slot(S);
                if (ov_sid >= S->x2_cap) {
                    S->x2_active++;
                    S->x2_exp_slot[k] = -2;
                    g_s8_lm.exp_inflight[k] = 1;
                    S->x2_jobs.push_back({L, e, ov_sid, sc, 0, 0});
                    g_s8_lm.job_ext.push_back({0, 0, 0, -1, -1, -1, -1, -1, 0, 0, {0, 0}, {0, 0}, 1});
                    scheduled++;
                    continue;
                }
            }
            if (sc < admit_score) break;
            if ((int)S->x2_hits[k] < S->cfg.x2_admit_hits) continue;
            const bool can_pair = (!g_s8_lm.is_arena_tail[k] && g_s8_lm.x1_exp_slot[k] >= 0 &&
                                   !g_s8_lm.free_x1.empty() && !g_s8_lm.free_x2.empty());
            const int32_t vic_p = can_pair ? pick_perm_victim() : -1;
            if (vic_p >= 0 && sc >= hyst_perm * eff_perm_vic_pr(vic_p)) {
                (void)schedule_cold_pair_swap(L, e, k, sc, vic_p);
            }
        }

        {
            size_t keep_n = 0;
            for (size_t i = 0; i < S->x2_pending.size(); i++) {
                const int L = S->x2_pending[i].layer;
                const int e = S->x2_pending[i].expert;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (S->x2_exp_slot[k] == -1 && S->x2_score[k] >= 0.65f * admit_score && keep_n < 256) {
                    S->x2_pending[keep_n++] = {L, e, S->x2_score[k]};
                } else {
                    S->x2_in_pend[k] = 0;
                }
            }
            S->x2_pending.resize(keep_n);
        }

        if (!S->x2_jobs.empty()) {
            const bool can_stream = (S->x2_jobs.size() <= (size_t)S8_LM_MAX_STAGE);
            for (size_t i = 0; can_stream && i < S->x2_jobs.size(); i++) {
                g_s8_lm.pair_state[i].store(0, std::memory_order_relaxed);
            }
            g_s8_lm.pair_stream_active = can_stream ? 1 : 0;
            pthread_mutex_lock(&S->x2_bg_mu);
            S->x2_bg_busy = 1;
            S->x2_bg_done = 0;
            pthread_cond_signal(&S->x2_bg_cv);
            pthread_mutex_unlock(&S->x2_bg_mu);
        }
        return K31_OK;
    }

    if (S->x2_pending.empty()) return K31_OK;

    std::sort(S->x2_pending.begin(), S->x2_pending.end(),
              [](const s8_tier_model::s8_x2_cand& a, const s8_tier_model::s8_x2_cand& b) {
                  if (a.score != b.score) return a.score > b.score;
                  if (a.layer != b.layer) return a.layer < b.layer;
                  return a.expert < b.expert;
              });

    const float admit_score = 1.0f;
    const float hyst_ratio  = 1.15f;
    const int eff_res_cap   = S->x2_resident_cap + S->x2_lent_usable_cap;
    int scheduled = 0;

    for (size_t ci = 0; ci < S->x2_pending.size() && scheduled < eff_promote_cap; ci++) {
        const int L = S->x2_pending[ci].layer;
        const int e = S->x2_pending[ci].expert;
        const float sc = S->x2_pending[ci].score;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (S->x2_exp_slot[k] != -1) continue;

        int32_t sid = -1;
        if (S->x2_active < eff_res_cap) {
            sid = s8t_x1_alloc_free_x2_slot(S);
        }
        if (sid < 0) {
            if (sc < admit_score) break;
            if ((int)S->x2_hits[k] < S->cfg.x2_admit_hits) continue;
            const int vic_sl = s8t_x1_pick_x2_victim(m, S);
            if (vic_sl < 0) break;
            const s8_tier_model::s8_x2_slot_entry& vent = S->x2_slots[(size_t)vic_sl];
            if (!vent.from_init && sc < hyst_ratio * vent.priority) break;
            if (S->x2_async_mode) {
                sid = s8t_x1_alloc_free_x2_slot(S);
                if (sid < 0) break;
            }

            // Evict victim (L_v, e_v) back to its permanent 1-bit base entry in d_pool_a!
            const int Lv = vent.layer, ev = vent.expert;
            const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
            const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = (h == 0) ? S->layers[Lv] : S->layers_h1[Lv];
                k31_moe_layer* md = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
                k31_moe_expert ex1 = s8t_x1_base_entry(S, Th, Lv, ev);
                if (k31_moe_layer_update_experts(md, &ev, &ex1, &fmt_1b, 1, compute_s) != K31_OK) {
                    if (sid >= 0) s8t_x1_push_free_unique(S, sid);
                    return K31_ERR_CUDA;
                }
            }
            if (vic_sl >= S->x2_kv_slot_base) {
                s8t_kv_x2_note_decode_evict(vic_sl - S->x2_kv_slot_base);
            }
            S->x2_resident[kv] = 0;
            S->x2_exp_slot[kv] = -1;
            S->x2_slots[(size_t)vic_sl].used = 0;
            S->x2_active--;
            S->x2_stat_evictions++;
            if (S->x2_async_mode) {
                S->x2_quar.push_back({vic_sl, S->x2_stat_steps + 1});
            } else {
                sid = vic_sl;
            }
            if (out_changed) *out_changed = 1;
        }

        if (sid < 0) break;
        S->x2_active++;

        if (S->x2_async_mode) {
            S->x2_exp_slot[k] = -2;
            S->x2_jobs.push_back({L, e, sid, sc, 0, 0});
            scheduled++;
        } else {
            int ok = 1;
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
                uint8_t* hbuf = S->h_x2_stage + ((size_t)h * (size_t)S->x2_stage_slots + (size_t)scheduled) * K31_S8_X2_RECORD_B;
                const int64_t foff = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                if (s8t_pread_full(Th->x2_fd, hbuf, K31_S8_X2_RECORD_B, foff) != 0 ||
                    (S->cfg.verify_runtime_crc && s8_verify_x2_record(hbuf, L, e, Th->slice) != 0)) {
                    ok = 0; break;
                }
                if (s8t_copy_x2_to_slot_async(S, sid, h, hbuf, cudaMemcpyHostToDevice, compute_s) != cudaSuccess) {
                    ok = 0; break;
                }
                k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
                k31_moe_expert ex2 = s8t_x2_slot_expert(S, sid, h);
                const uint8_t fmt_2b = K31_EXP_FMT_EXL3;
                if (k31_moe_layer_update_experts(md, &e, &ex2, &fmt_2b, 1, compute_s) != K31_OK) { ok = 0; break; }
                S->x2_stat_bytes_read += K31_S8_X2_RECORD_B;
            }
            if (!ok) {
                s8t_x1_push_free_unique(S, sid);
                S->x2_active--;
                return K31_ERR_CUDA;
            }
            if (sid >= S->x2_kv_slot_base) {
                s8t_kv_x2_note_decode_bind(sid - S->x2_kv_slot_base, L, e, sc, S->x2_pf_epoch);
            }
            S->x2_exp_slot[k] = sid;
            S->x2_resident[k] = 1;
            S->x2_slots[(size_t)sid] = {L, e, 1, 0, 0, sc, S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
            S->x2_stat_promotes++;
            arq_on_x2_committed(m, L, e);
            if (out_changed) *out_changed = 1;
            scheduled++;
        }
    }

    // Retain top 128 unscheduled high-priority candidates so burst demand promotes across consecutive steps
    {
        size_t keep_n = 0;
        for (size_t i = 0; i < S->x2_pending.size(); i++) {
            const int L = S->x2_pending[i].layer;
            const int e = S->x2_pending[i].expert;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (S->x2_exp_slot[k] == -1 && S->x2_score[k] >= 0.65f * admit_score && keep_n < 256) {
                S->x2_pending[keep_n++] = {L, e, S->x2_score[k]};
            } else {
                S->x2_in_pend[k] = 0;
            }
        }
        S->x2_pending.resize(keep_n);
    }

    if (S->x2_async_mode && !S->x2_jobs.empty()) {
        pthread_mutex_lock(&S->x2_bg_mu);
        S->x2_bg_busy = 1;
        S->x2_bg_done = 0;
        pthread_cond_signal(&S->x2_bg_cv);
        pthread_mutex_unlock(&S->x2_bg_mu);
    } else if (!S->x2_async_mode && scheduled > 0) {
        K31_CUDA(cudaStreamSynchronize(compute_s));
    }
    return K31_OK;
}

int s8_tier_x1_pre_step_harvest(k31_model* m, cudaStream_t compute_s) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || m->s8->x2_cap <= 0) return 0;
    if (s8_tier_2pass_is_active() || s8_tier_2pass_in_draft() || s8_tier_2pass_in_verify()) return 0;
    s8_tier_model* S = m->s8;
    int changed = 0;
    if (S->x2_async_mode && S->x2_bg_busy) {
        int worker_done = 0;
        if (pthread_mutex_trylock(&S->x2_bg_mu) == 0) {
            worker_done = S->x2_bg_done;
            pthread_mutex_unlock(&S->x2_bg_mu);
        }
        if (s8t_x1_harvest_ready_pairs(m, S, compute_s, &changed, !worker_done) != K31_OK) return -1;
        if (worker_done && cudaEventQuery(S->x2_upload_ev) == cudaSuccess) {
            if (s8t_x1_harvest_bg_jobs(m, S, compute_s, &changed, false) != K31_OK) return -1;
            pthread_mutex_lock(&S->x2_bg_mu);
            S->x2_bg_busy = 0;
            S->x2_bg_done = 0;
            pthread_mutex_unlock(&S->x2_bg_mu);
        }
    }
    if (S->x2_async_mode && !S->x2_bg_busy && !S->x2_pending.empty()) {
        if (s8t_x1_schedule_promotions(m, S, compute_s, &changed) != K31_OK) return -1;
    }
    int arq_ch = 0;
    if (arq_pre_step_harvest_and_kick(m, compute_s, &arq_ch) < 0) return -1;
    if (changed) s8t_write_x1_live_snapshot(S, m);
    return (changed || arq_ch) ? 1 : 0;
}

void s8_tier_set_context_pos(k31_model* m, int kv_pos) {
    (void)m;
    if (kv_pos >= 0) g_s8_dyn.cur_kv_pos = kv_pos;
}

int s8_tier_x1_on_step_end(k31_model* m, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s,
                           const uint16_t* xl_wlog, uint32_t accepted_row_mask) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || m->s8->x2_cap <= 0 || !xl_log || M_rows <= 0) return K31_OK;
    if (s8_tier_2pass_in_draft()) return K31_OK;
    s8_tier_model* S = m->s8;
    const double now_ts = s8t_now_ms();
    if (g_s8_dyn.last_step_ts_ms > 0.0) {
        const double dt_ms = now_ts - g_s8_dyn.last_step_ts_ms;
        if (dt_ms >= 10.0 && dt_ms <= 350.0) {
            g_s8_dyn.ema_step_ms = 0.85 * g_s8_dyn.ema_step_ms + 0.15 * dt_ms;
        }
    }
    g_s8_dyn.last_step_ts_ms = now_ts;
    if (M_rows > 16) M_rows = 16;
    S->x2_stat_steps++;
    int changed = 0;

    if (!s8_tier_2pass_is_active() && !S->x2_pf_lent_enabled && (S->x2_pf_lend_cap > 0 || S->x2_kv_max_cap > 0)) {
        int lrc = s8t_x1_activate_1pass_lending(m, S, compute_s, &changed);
        if (lrc != K31_OK) return lrc;
    }

    // 1. Reclaim 1-step quarantined x2 & pair-swap slots
    if (!S->x2_quar.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < S->x2_quar.size(); i++) {
            if (S->x2_quar[i].release_step <= S->x2_stat_steps) s8t_x1_push_free_unique(S, S->x2_quar[i].slot_id);
            else S->x2_quar[w++] = S->x2_quar[i];
        }
        S->x2_quar.resize(w);
    }
    if (s8t_lm_active(S)) {
        if (!g_s8_lm.quar_x1.empty()) {
            size_t w = 0;
            for (size_t i = 0; i < g_s8_lm.quar_x1.size(); i++) {
                if (g_s8_lm.quar_x1[i].release_step <= S->x2_stat_steps) s8t_lm_push_free_x1_unique(g_s8_lm.quar_x1[i].slot_id);
                else g_s8_lm.quar_x1[w++] = g_s8_lm.quar_x1[i];
            }
            g_s8_lm.quar_x1.resize(w);
        }
        if (!g_s8_lm.quar_x2.empty()) {
            size_t w = 0;
            for (size_t i = 0; i < g_s8_lm.quar_x2.size(); i++) {
                if (g_s8_lm.quar_x2[i].release_step <= S->x2_stat_steps) s8t_x1_push_free_unique(S, g_s8_lm.quar_x2[i].slot_id);
                else g_s8_lm.quar_x2[w++] = g_s8_lm.quar_x2[i];
            }
            g_s8_lm.quar_x2.resize(w);
        }
    }

    // 2. Non-blocking harvest of completed background 1b <-> 2b DMA uploads (0.0 ms blocking wait!)
    if (S->x2_async_mode && S->x2_bg_busy) {
        int worker_done = 0;
        if (pthread_mutex_trylock(&S->x2_bg_mu) == 0) {
            worker_done = S->x2_bg_done;
            pthread_mutex_unlock(&S->x2_bg_mu);
        }
        int prc = s8t_x1_harvest_ready_pairs(m, S, compute_s, &changed, !worker_done);
        if (prc != K31_OK) return prc;
        if (worker_done && cudaEventQuery(S->x2_upload_ev) == cudaSuccess) {
            int hrc = s8t_x1_harvest_bg_jobs(m, S, compute_s, &changed, false);
            if (hrc != K31_OK) return hrc;
            pthread_mutex_lock(&S->x2_bg_mu);
            S->x2_bg_busy = 0;
            S->x2_bg_done = 0;
            pthread_mutex_unlock(&S->x2_bg_mu);
        }
    }

    // 3. O(1) score decay & gate-weight-squared * KL-weighted routing hit accounting
    const bool use_lm_step = s8t_lm_active(S);
    const bool has_short = (use_lm_step && g_s8_lm.short_sc.size() == S->x2_score.size());
    for (size_t i = 0; i < S->x2_score.size(); i++) {
        const int32_t sl = S->x2_exp_slot[i];
        if (sl == -3) continue;
        float sc = S->x2_score[i] * 0.98f;
        if (has_short && g_s8_lm.short_sc[i] > 0.0f) {
            const float prev_s = g_s8_lm.short_sc[i];
            const float next_s = prev_s * 0.88f;
            // Extra rapid decay on the short-term component (0.88 vs 0.98 -> -0.10 * prev_s)
            sc = std::max(0.0f, sc - 0.10f * prev_s);
            g_s8_lm.short_sc[i] = (next_s >= 1e-4f) ? next_s : 0.0f;
        }
        if (use_lm_step && sl >= 0 && sl < S->x2_cap && i < g_s8_lm.prior.size()) {
            if (sc < g_s8_lm.prior[i]) sc = g_s8_lm.prior[i];
        }
        S->x2_score[i] = sc;
    }
    for (size_t i = 0; i < S->x2_dyn_slots.size(); i++) {
        const int32_t sl = S->x2_dyn_slots[i];
        if (sl >= 0 && sl < S->x2_tot_slots && S->x2_slots[(size_t)sl].used) {
            const size_t k = (size_t)S->x2_slots[(size_t)sl].layer * K31_E + (size_t)S->x2_slots[(size_t)sl].expert;
            S->x2_slots[(size_t)sl].priority = S->x2_score[k];
        }
    }

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!S->layers[L]) continue;
        for (int r = 0; r < M_rows; r++) {
            if (((accepted_row_mask >> r) & 1u) == 0u) continue;
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            const uint16_t* wrow = xl_wlog ? (xl_wlog + ((size_t)L * 16 + (size_t)r) * K31_TOPK) : nullptr;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if (e >= K31_E) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const int32_t sl = S->x2_exp_slot[k];
                float w2_mult = 1.0f;
                uint32_t hit_inc = 1u;
                if (wrow) {
                    const float rw_f = __half2float(__ushort_as_half(wrow[kk]));
                    w2_mult = std::min(8.0f, std::max(0.08f, rw_f * rw_f * 128.0f));
                    hit_inc = (rw_f >= 0.11f) ? 2u : ((rw_f >= 0.025f) ? 1u : 0u);
                }
                if (sl != -3) {
                    float add_sc = s8t_kl_weight_for(S, k) * w2_mult;
                    if (use_lm_step && sl == -1 && S->x2_hits[k] == 0 && k < g_s8_lm.prior.size() && g_s8_lm.prior[k] > 0.5f) {
                        add_sc += 0.5f * g_s8_lm.prior[k];
                    }
                    if (has_short) {
                        const float sh_add = 0.35f * add_sc;
                        g_s8_lm.short_sc[k] += sh_add;
                        S->x2_score[k] += 0.90f * add_sc + sh_add;
                    } else {
                        S->x2_score[k] += add_sc;
                    }
                }
                S->x2_hits[k] += hit_inc;
                if (sl == -3) {
                    S->x2_stat_hits_2b++;
                } else if (sl >= 0) {
                    S->x2_stat_hits_2b++;
                    S->x2_slots[(size_t)sl].priority = S->x2_score[k];
                    S->x2_slots[(size_t)sl].last_step = S->x2_stat_steps;
                } else if (sl == -4) {
                    S->x2_stat_hits_2b++;
                } else {
                    S->x2_stat_hits_1b++;
                    if (sl == -1 && !S->x2_in_pend[k]) {
                        S->x2_in_pend[k] = 1;
                        S->x2_pending.push_back({L, e, S->x2_score[k]});
                    }
                }
            }
        }
    }

    if (s8_tier_2pass_is_active()) {
        for (const auto& cd : S->x2_pending) S->x2_in_pend[(size_t)cd.layer * K31_E + (size_t)cd.expert] = 0;
        S->x2_pending.clear();
    } else {
        const int dyn_cap = s8t_x1_compute_dyn_promote(S, M_rows, 0);
        int rc = s8t_x1_schedule_promotions(m, S, compute_s, &changed, dyn_cap);
        if (rc != K31_OK) return rc;
    }
    if (changed || (S->x2_stat_steps & 7u) == 0) s8t_write_x1_live_snapshot(S, m);
    if (use_lm_step && S->rank == 0 && (S->x2_stat_steps % 200u) == 0u) {
        int nx2 = 0, cap2 = 0;
        s8_tier_x2_counts(S, &nx2, &cap2);
        fprintf(stderr,
                "[rank 0] S8_LIVEMIX_TELEM step=%llu dyn_cap=%d/%d(step=%.1fms io=%.2fms kv=%d) >=2b=%d/%d (perm=%d ov_act=%d free_pair=%zu/%zu) "
                "hits=(2b:%llu 1b:%llu) prom=%llu ev=%llu pair_sw=%llu d2d_upg=%llu ov_prom=%llu early_cm=%llu arq_vic_ev=%llu nvme=%.1fMB crc64=%llu\n",
                (unsigned long long)S->x2_stat_steps,
                g_s8_dyn.cur_dyn_promote, g_s8_dyn.max_x2_promote, g_s8_dyn.ema_step_ms, g_s8_dyn.ema_io_pair_ms, g_s8_dyn.cur_kv_pos,
                nx2, cap2,
                S->x2_resident_cap, std::max(0, S->x2_active - S->x2_resident_cap),
                g_s8_lm.free_x1.size(), g_s8_lm.free_x2.size(),
                (unsigned long long)S->x2_stat_hits_2b, (unsigned long long)S->x2_stat_hits_1b,
                (unsigned long long)S->x2_stat_promotes, (unsigned long long)S->x2_stat_evictions,
                (unsigned long long)g_s8_lm.stat_pair_swaps, (unsigned long long)g_s8_lm.stat_d2d_upgrades,
                (unsigned long long)g_s8_lm.stat_ov_promotes, (unsigned long long)g_s8_lm.stat_early_commits,
                (unsigned long long)g_s8_lm.stat_arq_vic_evicts,
                (double)S->x2_stat_bytes_read / (1024.0 * 1024.0), (unsigned long long)S->x2_stat_crc_ok);
    }
    return K31_OK;
}

int s8_tier_x1_on_prefill_wave(k31_model* m, uint32_t* d_lm_cnt, int M_rows, cudaStream_t compute_s) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || m->s8->x2_cap <= 0 || !d_lm_cnt || M_rows <= 0) return K31_OK;
    s8_tier_model* S = m->s8;
    const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
    if (S->h_x1_pf_cnt.size() < nm) S->h_x1_pf_cnt.assign(nm, 0u);
    K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_cnt.data(), d_lm_cnt, nm * sizeof(uint32_t), cudaMemcpyDeviceToHost, compute_s));
    K31_CUDA(cudaMemsetAsync(d_lm_cnt, 0, nm * sizeof(uint32_t), compute_s));
    K31_CUDA(cudaStreamSynchronize(compute_s));

    int changed = 0;
    if (!s8_tier_2pass_is_active()) {
        // Bind all valid Free-KV X2 slabs populated during prefill into moe_dev BEFORE decode token #1 (0 NVMe reads!),
        // and lend idle Prefill_2bit slots + remaining Free-KV slabs to 1-Pass decode!
        int lrc = s8t_x1_activate_1pass_lending(m, S, compute_s, &changed);
        if (lrc != K31_OK) return lrc;
    } else {
        // 2-Pass mode: keep Prefill_2bit exclusively for tp2_pfc, while binding all valid Free-KV 2-bit slabs (+1,440 slots, 0 NVMe reads!)
        int krc = s8t_x1_bind_free_kv_slabs(m, S, compute_s, &changed, false);
        if (krc != K31_OK) return krc;
    }

    // Boost prompt-routed experts using tail-32 weighted g^2 so active turn-boundary experts promote first!
    const bool has_pf_g2 = (s8t_lm_active(S) && g_s8_lm.pf_tail_g2.size() == nm);
    const bool has_short_pf = (s8t_lm_active(S) && g_s8_lm.short_sc.size() == nm);
    const float row_scale = 4.0f / (float)std::max(16, M_rows);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!S->layers[L]) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const uint32_t cnt = S->h_x1_pf_cnt[k];
            const float g2 = has_pf_g2 ? g_s8_lm.pf_tail_g2[k] : 0.0f;
            if (!cnt && g2 <= 0.0f) continue;
            const int32_t sl = S->x2_exp_slot[k];
            if (sl != -3) {
                const float w = s8t_kl_weight_for(S, k);
                const float add_sc = (g2 > 0.0f)
                    ? (w * std::min(14.0f, std::max(0.60f, g2 * 180.0f)))
                    : (w * std::min(8.0f, 1.0f + (float)cnt * row_scale));
                S->x2_score[k] += add_sc;
                if (has_short_pf) g_s8_lm.short_sc[k] += 0.45f * add_sc;
            }
            uint32_t hit_add = cnt;
            if (g2 >= 0.012f && hit_add < 2u) hit_add = 2u;
            else if (g2 > 0.0f && hit_add == 0u) hit_add = 1u;
            S->x2_hits[k] += hit_add;
            if (sl >= 0) {
                S->x2_slots[(size_t)sl].priority = S->x2_score[k];
                S->x2_slots[(size_t)sl].last_step = S->x2_stat_steps;
            } else if (sl == -1 && !S->x2_in_pend[k]) {
                S->x2_in_pend[k] = 1;
                S->x2_pending.push_back({L, e, S->x2_score[k]});
            }
        }
    }
    if (has_pf_g2) {
        const int kicked_hi = g_s8_lm.pf_mid_arq_kicked;
        const int l_start = (kicked_hi > 0) ? (kicked_hi + 1) : 1;
        if (l_start <= K31_LAYERS - 1) {
            arq_boost_from_prefill_g2(m, g_s8_lm.pf_tail_g2.data(), S->h_x1_pf_cnt.data(), l_start, K31_LAYERS - 1);
        }
        // Also ensure any Free-KV experts newly bound in layers 1..kicked_hi enter ARQ pending queue
        if (kicked_hi > 0) {
            for (int L = 1; L <= kicked_hi && L < K31_LAYERS; L++) {
                for (int e = 0; e < K31_E; e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (g_s8_lm.pf_tail_g2[k] > 0.0f && S->x2_resident[k]) arq_on_x2_committed(m, L, e);
                }
            }
        }
        std::fill(g_s8_lm.pf_tail_g2.begin(), g_s8_lm.pf_tail_g2.end(), 0.0f);
        g_s8_lm.pf_mid_arq_kicked = 0;
    } else {
        arq_boost_from_prefill_counts(m, S->h_x1_pf_cnt.data());
    }
    int rc = K31_OK;
    if (!s8_tier_2pass_is_active()) {
        const int dyn_pf_cap = s8t_x1_compute_dyn_promote(S, M_rows, 1);
        if (S->x2_cap > 0) rc = s8t_x1_schedule_promotions(m, S, compute_s, &changed, dyn_pf_cap);
    } else {
        for (const auto& cd : S->x2_pending) S->x2_in_pend[(size_t)cd.layer * K31_E + (size_t)cd.expert] = 0;
        S->x2_pending.clear();
    }
    if (rc == K31_OK) {
        if (arq_schedule_from_prefill(m, compute_s, M_rows) != 0) rc = K31_ERR_CUDA;
    }
    if (changed || S->x1_pf_perm_promotes > 0) s8t_write_x1_live_snapshot(S, m);
    return rc;
}

static int s8t_x1_drain_async_before_prefill(k31_model* m, s8_tier_model* S, cudaStream_t stream) {
    if (S->x2_async_mode && S->x2_bg_busy) {
        pthread_mutex_lock(&S->x2_bg_mu);
        while (!S->x2_bg_done && !S->x2_bg_stop) {
            pthread_cond_wait(&S->x2_bg_cv, &S->x2_bg_mu);
        }
        pthread_mutex_unlock(&S->x2_bg_mu);
        if (S->x2_upload_ev) K31_CUDA(cudaEventSynchronize(S->x2_upload_ev));
        int dummy_changed = 0;
        int hrc = s8t_x1_harvest_bg_jobs(m, S, stream, &dummy_changed, true);
        if (hrc != K31_OK) return hrc;
        pthread_mutex_lock(&S->x2_bg_mu);
        S->x2_bg_busy = 0;
        S->x2_bg_done = 0;
        pthread_mutex_unlock(&S->x2_bg_mu);
    }
    if (!S->x2_quar.empty()) {
        for (size_t i = 0; i < S->x2_quar.size(); i++) s8t_x1_push_free_unique(S, S->x2_quar[i].slot_id);
        S->x2_quar.clear();
    }
    if (s8t_lm_active(S)) {
        if (!g_s8_lm.quar_x1.empty()) {
            for (size_t i = 0; i < g_s8_lm.quar_x1.size(); i++) s8t_lm_push_free_x1_unique(g_s8_lm.quar_x1[i].slot_id);
            g_s8_lm.quar_x1.clear();
        }
        if (!g_s8_lm.quar_x2.empty()) {
            for (size_t i = 0; i < g_s8_lm.quar_x2.size(); i++) s8t_x1_push_free_unique(S, g_s8_lm.quar_x2[i].slot_id);
            g_s8_lm.quar_x2.clear();
        }
    }
    return K31_OK;
}

static int32_t s8t_x1_alloc_perm_x2_slot_pf(k31_model* m, s8_tier_model* S, size_t k_incoming, cudaStream_t stream) {
    if (!S || S->x2_cap <= 0 || s8t_lm_active(S)) return -1;
    // 1. Check for a clean free permanent slot in [0 .. S->x2_cap)
    int perm_used = 0;
    for (int32_t sl = 0; sl < S->x2_cap; sl++) if (S->x2_slots[(size_t)sl].used) perm_used++;
    if (perm_used < S->x2_resident_cap) {
        for (size_t i = 0; i < S->x2_free.size(); i++) {
            const int32_t sid = S->x2_free[i];
            if (sid >= 0 && sid < S->x2_cap && !S->x2_slots[(size_t)sid].used) {
                S->x2_free[i] = S->x2_free.back();
                S->x2_free.pop_back();
                S->x2_active++;
                return sid;
            }
        }
    }
    // 2. Evict lowest-priority permanent non-ARQ slot in [0 .. S->x2_cap) not touched in current prefill epoch
    int best = -1;
    for (int32_t sl = 0; sl < S->x2_cap; sl++) {
        const s8_tier_model::s8_x2_slot_entry& ent = S->x2_slots[(size_t)sl];
        if (!ent.used || ent.pinned) continue;
        if (ent.last_pf_epoch == S->x2_pf_epoch) continue;
        if (arq_expert_holds_residual(m, ent.layer, ent.expert)) continue;
        if (best < 0 || ent.priority < S->x2_slots[(size_t)best].priority ||
            (ent.priority == S->x2_slots[(size_t)best].priority && ent.last_step < S->x2_slots[(size_t)best].last_step)) {
            best = sl;
        }
    }
    if (best < 0) return -1;
    const s8_tier_model::s8_x2_slot_entry& vent = S->x2_slots[(size_t)best];
    if (!vent.from_init && S->x2_score[k_incoming] < 1.05f * vent.priority) return -1;
    const int Lv = vent.layer, ev = vent.expert;
    const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
    const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
    for (int h = 0; h < S->n_halves; h++) {
        s8_layer_tier* Thv = (h == 0) ? S->layers[Lv] : S->layers_h1[Lv];
        k31_moe_layer* mdv = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
        k31_moe_expert ex1 = s8t_x1_base_entry(S, Thv, Lv, ev);
        if (k31_moe_layer_update_experts(mdv, &ev, &ex1, &fmt_1b, 1, stream) != K31_OK) return -2;
    }
    S->x2_resident[kv] = 0;
    S->x2_exp_slot[kv] = -1;
    S->x2_slots[(size_t)best].used = 0;
    S->x2_stat_evictions++;
    return best;
}

int s8_tier_x1_prefill_layer_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw, int M, cudaStream_t stream) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || m->s8->x1_pf_cap <= 0 || L < 1 || L >= K31_LAYERS || M <= 16) return K31_OK;
    s8_tier_model* S = m->s8;
    if (S->x2_pf_lent_enabled || g_s8_lm.pf_keep_ws_cap > 0) {
        int rrc = s8t_x1_revoke_pf_lending(m, S, stream);
        if (rrc != K31_OK) return rrc;
    }
    s8_layer_tier* T0 = S->layers[L];
    if (!T0 || T0->x2_fd < 0 || (S->n_halves == 2 && (!S->layers_h1[L] || S->layers_h1[L]->x2_fd < 0))) return K31_OK;
    S->x1_pf_temp_ids.clear();

    if (L == 1 || (S->x2_async_mode && S->x2_bg_busy)) {
        int drc = s8t_x1_drain_async_before_prefill(m, S, stream);
        if (drc != K31_OK) return drc;
    }
    if (L == 1) {
        const bool use_lm_pf = s8t_lm_active(S);
        S->x2_pf_epoch++;
        S->x2_stat_steps++;
        for (size_t i = 0; i < S->x2_score.size(); i++) {
            const int32_t sl = S->x2_exp_slot[i];
            if (sl == -3) continue;
            float sc = S->x2_score[i] * 0.90f;
            if (use_lm_pf && sl >= 0 && sl < S->x2_cap && i < g_s8_lm.prior.size() && sc < g_s8_lm.prior[i]) {
                sc = g_s8_lm.prior[i];
            }
            S->x2_score[i] = sc;
        }
        for (size_t i = 0; i < S->x2_dyn_slots.size(); i++) {
            const int32_t sl = S->x2_dyn_slots[i];
            if (S->x2_slots[(size_t)sl].used) {
                const size_t k = (size_t)S->x2_slots[(size_t)sl].layer * K31_E + (size_t)S->x2_slots[(size_t)sl].expert;
                S->x2_slots[(size_t)sl].priority = S->x2_score[k];
            }
        }
    }

    if (M > S->x1_pf_max_M) {
        if (S->h_x1_pf_ridx) { cudaFreeHost(S->h_x1_pf_ridx); S->h_x1_pf_ridx = nullptr; }
        if (S->h_x1_pf_rw)   { cudaFreeHost(S->h_x1_pf_rw);   S->h_x1_pf_rw   = nullptr; }
        const size_t elems = (size_t)M * K31_TOPK;
        if (cudaHostAlloc((void**)&S->h_x1_pf_ridx, elems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_x1_pf_rw,   elems * sizeof(float),   cudaHostAllocDefault) != cudaSuccess) {
            S->x1_pf_max_M = 0;
            return K31_ERR_CUDA;
        }
        S->x1_pf_max_M = M;
    }

    const int P = M * K31_TOPK;
    K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_rw,   d_rw,   (size_t)P * sizeof(float),   cudaMemcpyDeviceToHost, stream));
    K31_CUDA(cudaStreamSynchronize(stream));

    float rw2[K31_E];
    float rw1[K31_E];
    uint32_t cnt[K31_E];
    memset(rw2, 0, sizeof(rw2));
    memset(rw1, 0, sizeof(rw1));
    memset(cnt, 0, sizeof(cnt));
    for (int p = 0; p < P; p++) {
        const int e = S->h_x1_pf_ridx[p];
        if ((unsigned)e < (unsigned)T0->n_experts) {
            const float w = S->h_x1_pf_rw[p];
            rw2[e] += w * w;
            rw1[e] += w;
            cnt[e]++;
        }
    }

    const float norm_m = 32.0f / (float)std::max(16, M);
    double tot_imp = 0.0, cov_imp = 0.0;
    struct pf_cand { int e; float imp; };
    pf_cand cands[K31_E];
    int n_cands = 0;

    for (int e = 0; e < T0->n_experts; e++) {
        if (!cnt[e]) continue;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        const float wh = (k < S->x2_w_hit.size()) ? S->x2_w_hit[k] : 1.0f;
        const float imp = rw2[e] * wh;
        tot_imp += (double)imp;
        const int32_t sl = S->x2_exp_slot[k];
        if (sl != -3) {
            S->x2_score[k] += wh * std::min(12.0f, 0.75f + rw1[e] * norm_m);
        }
        if (S->x2_resident[k]) {
            cov_imp += (double)imp;
            if (sl >= 0) {
                S->x2_slots[(size_t)sl].priority = S->x2_score[k];
                S->x2_slots[(size_t)sl].last_step = S->x2_stat_steps;
                S->x2_slots[(size_t)sl].last_pf_epoch = S->x2_pf_epoch;
            }
        } else if (sl == -1) {
            cands[n_cands++] = {e, imp};
        }
    }

    if (n_cands == 0 || tot_imp <= 0.0 || cov_imp >= (double)S->cfg.x1_prefill_cov * tot_imp) {
        return K31_OK;
    }

    std::sort(cands, cands + n_cands, [](const pf_cand& a, const pf_cand& b) {
        return (a.imp != b.imp) ? (a.imp > b.imp) : (a.e < b.e);
    });

    const double want_cov = (double)S->cfg.x1_prefill_cov * tot_imp;
    static float min_imp = -1.0f;
    if (min_imp < 0.0f) {
        const char* me = getenv("K31_S8_X1_PREFILL_MIN_IMP");
        min_imp = (me && *me) ? std::max(0.0f, (float)atof(me)) : 0.008f;
    }
    int n_fetch = 0;
    while (n_fetch < n_cands && n_fetch < S->x1_pf_cap && cov_imp < want_cov && cands[n_fetch].imp >= min_imp) {
        cov_imp += (double)cands[n_fetch].imp;
        n_fetch++;
    }
    if (n_fetch <= 0) return K31_OK;

    s8_layer_tier* TH[2] = {T0, S->layers_h1[L]};
    tp2_pfc_invalidate(S);
    S->x1_pf_jobs.clear();
    S->x1_pf_jobs.reserve((size_t)n_fetch * (size_t)S->n_halves);
    for (int i = 0; i < n_fetch; i++) {
        const int e = cands[i].e;
        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* Th = TH[h];
            s8_io_verify_job jb;
            jb.fd = Th->x2_fd;
            jb.file_off = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
            jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)i) * K31_S8_X2_RECORD_B;
            jb.nbytes = K31_S8_X2_RECORD_B;
            jb.expect_L = L;
            jb.expect_e = e;
            jb.expect_s = Th->slice;
            jb.verify_crc = S->cfg.verify_runtime_crc;
            jb.base_bits = 2;
            S->x1_pf_jobs.push_back(jb);
        }
    }

    const double t_io0 = s8t_now_ms();
    if (s8t_io_pool_submit(&S->io, S->x1_pf_jobs.data(), (int)S->x1_pf_jobs.size()) != K31_OK ||
        s8t_io_pool_wait(&S->io) != K31_OK) {
        return K31_ERR_ARG;
    }
    S->x1_pf_io_ms += (s8t_now_ms() - t_io0);
    if (!T0->x2_o_direct || (S->n_halves == 2 && !TH[1]->x2_o_direct)) {
        for (const auto& jb : S->x1_pf_jobs) {
            posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
        }
    }
    __sync_synchronize();
    const uint64_t nj = (uint64_t)S->x1_pf_jobs.size();
    S->x1_pf_fetched_recs += nj;
    S->x2_stat_bytes_read += nj * (uint64_t)K31_S8_X2_RECORD_B;
    if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += nj;

    // Zero-extra-IO permanent pre-warming of d_x2_pool for top domain experts in this layer (fair per-layer quota)
    const int nl_eff = std::max(1, S->n_layers_loaded);
    const int perm_cap_l = (S->x2_cap > 0) ? std::max(4, (S->x2_resident_cap + nl_eff - 1) / nl_eff) : 0;
    int n_perm_l = 0;

    int32_t upd_ids[K31_E];
    uint8_t upd_fmts[K31_E];
    k31_moe_expert upd_ents[2][K31_E];
    for (int i = 0; i < n_fetch; i++) {
        const int e = cands[i].e;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        upd_ids[i] = e;
        upd_fmts[i] = K31_EXP_FMT_EXL3;

        int32_t perm_sid = -1;
        if (n_perm_l < perm_cap_l && S->x2_cap > 0) {
            perm_sid = s8t_x1_alloc_perm_x2_slot_pf(m, S, k, stream);
            if (perm_sid == -2) return K31_ERR_CUDA;
        }

        if (perm_sid >= 0) {
            for (int h = 0; h < S->n_halves; h++) {
                const uint8_t* hsrc = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)i) * K31_S8_X2_RECORD_B;
                K31_CUDA(s8t_copy_x2_to_slot_async(S, perm_sid, h, hsrc, cudaMemcpyHostToDevice, stream));
                upd_ents[h][i] = s8t_x2_slot_expert(S, perm_sid, h);
            }
            S->x2_exp_slot[k] = perm_sid;
            S->x2_resident[k] = 1;
            S->x2_slots[(size_t)perm_sid] = {L, e, 1, 0, 0, S->x2_score[k], S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
            S->x2_stat_promotes++;
            S->x1_pf_perm_promotes++;
            n_perm_l++;
        } else {
            for (int h = 0; h < S->n_halves; h++) {
                const uint8_t* dsrc = S->d_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)i) * K31_S8_X2_RECORD_B;
                upd_ents[h][i] = s8_x2_expert_from_rec(dsrc);
            }
            S->x1_pf_temp_ids.push_back(e);
        }
    }

    for (int h = 0; h < S->n_halves; h++) {
        k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
        int rc = s8t_x1_scatter_fmt(S, h, md, upd_ids, upd_ents[h], upd_fmts, n_fetch, stream);
        if (rc != K31_OK) return rc;
    }
    return K31_OK;
}

int s8_tier_x1_prefill_layer_end(k31_model* m, int L, cudaStream_t stream) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || m->s8->x1_pf_temp_ids.empty() || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_tier_model* S = m->s8;
    const int n_tmp = (int)S->x1_pf_temp_ids.size();
    uint8_t fmts_1b[K31_E];
    memset(fmts_1b, K31_EXP_FMT_GTCQ32, (size_t)n_tmp);
    k31_moe_expert ents_1b[K31_E];
    for (int h = 0; h < S->n_halves; h++) {
        s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
        k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
        for (int i = 0; i < n_tmp; i++) {
            const int e = S->x1_pf_temp_ids[(size_t)i];
            ents_1b[i] = s8t_x1_base_entry(S, Th, L, e);
        }
        int rc = s8t_x1_scatter_fmt(S, 2 + h, md, S->x1_pf_temp_ids.data(), ents_1b, fmts_1b, n_tmp, stream);
        if (rc != K31_OK) {
            S->x1_pf_temp_ids.clear();
            return rc;
        }
    }
    S->x1_pf_temp_ids.clear();
    return K31_OK;
}

static int   g_rt_pf_cap = -1;
static float g_rt_pf_cov = -1.0f;
static float g_rt_pf_min_imp = -1.0f;
static int   g_rt_pf_epoch_seen = -1;

static void s8t_x1_refresh_pf_rt(const s8_tier_model* S) {
    g_rt_pf_cap = -1;
    g_rt_pf_cov = -1.0f;
    g_rt_pf_min_imp = -1.0f;
    if (!S) return;
    if (access("/log/x1_pf_cap", R_OK) == 0) {
        if (FILE* fp = fopen("/log/x1_pf_cap", "r")) {
            int vc = -1; float vcov = -1.0f, vmin = -1.0f;
            const int nf = fscanf(fp, "%d %f %f", &vc, &vcov, &vmin);
            fclose(fp);
            if (nf >= 1 && vc >= 0) g_rt_pf_cap = std::min(S->x1_pf_cap, vc);
            if (nf >= 2 && vcov > 0.0f && vcov <= 1.0f) g_rt_pf_cov = vcov;
            if (nf >= 3 && vmin >= 0.0f) g_rt_pf_min_imp = vmin;
        }
    }
}

__global__ void s8t_k_add_f32_to_bf16_v4(const float* __restrict__ a, const float* __restrict__ b, __nv_bfloat16* __restrict__ out, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 va = reinterpret_cast<const float4*>(a)[i];
    const float4 vb = reinterpret_cast<const float4*>(b)[i];
    union { uint2 u; __nv_bfloat162 b2[2]; } pk;
    pk.b2[0] = __floats2bfloat162_rn(va.x + vb.x, va.y + vb.y);
    pk.b2[1] = __floats2bfloat162_rn(va.z + vb.z, va.w + vb.w);
    reinterpret_cast<uint2*>(out)[i] = pk.u;
}
__global__ void s8t_k_f32_to_bf16_v4(const float* __restrict__ a, __nv_bfloat16* __restrict__ out, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 va = reinterpret_cast<const float4*>(a)[i];
    union { uint2 u; __nv_bfloat162 b2[2]; } pk;
    pk.b2[0] = __floats2bfloat162_rn(va.x, va.y);
    pk.b2[1] = __floats2bfloat162_rn(va.z, va.w);
    reinterpret_cast<uint2*>(out)[i] = pk.u;
}

struct s8t_pf_bmask {
    uint64_t w[14];
};

__global__ void __launch_bounds__(256) s8t_k_split_pf_ridx(const int32_t* __restrict__ ridx, int P, int n_exp,
                                                           const __grid_constant__ s8t_pf_bmask fm,
                                                           int32_t* __restrict__ out_vram, int32_t* __restrict__ out_nvme) {
    const int i4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    if (i4 + 3 < P) {
        const int4 v = *reinterpret_cast<const int4*>(ridx + i4);
        const int e0 = v.x, e1 = v.y, e2 = v.z, e3 = v.w;
        const int f0 = ((unsigned)e0 < (unsigned)n_exp) && ((fm.w[e0 >> 6] >> (e0 & 63)) & 1ULL);
        const int f1 = ((unsigned)e1 < (unsigned)n_exp) && ((fm.w[e1 >> 6] >> (e1 & 63)) & 1ULL);
        const int f2 = ((unsigned)e2 < (unsigned)n_exp) && ((fm.w[e2 >> 6] >> (e2 & 63)) & 1ULL);
        const int f3 = ((unsigned)e3 < (unsigned)n_exp) && ((fm.w[e3 >> 6] >> (e3 & 63)) & 1ULL);
        *reinterpret_cast<int4*>(out_vram + i4) = make_int4(f0 ? -1 : e0, f1 ? -1 : e1, f2 ? -1 : e2, f3 ? -1 : e3);
        *reinterpret_cast<int4*>(out_nvme + i4) = make_int4(f0 ? e0 : -1, f1 ? e1 : -1, f2 ? e2 : -1, f3 ? e3 : -1);
        return;
    }
    for (int p = i4; p < P && p < i4 + 4; p++) {
        const int e = ridx[p];
        const int f = ((unsigned)e < (unsigned)n_exp) && ((fm.w[e >> 6] >> (e & 63)) & 1ULL);
        out_vram[p] = f ? -1 : e;
        out_nvme[p] = f ? e : -1;
    }
}

__global__ void __launch_bounds__(256) s8t_k_filter_pf_wave(const int32_t* __restrict__ ridx_nv, int P, int n_exp,
                                                            const __grid_constant__ s8t_pf_bmask wm,
                                                            int32_t* __restrict__ out_wave) {
    const int i4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
    if (i4 + 3 < P) {
        const int4 v = *reinterpret_cast<const int4*>(ridx_nv + i4);
        const int e0 = v.x, e1 = v.y, e2 = v.z, e3 = v.w;
        const int f0 = ((unsigned)e0 < (unsigned)n_exp) && ((wm.w[e0 >> 6] >> (e0 & 63)) & 1ULL);
        const int f1 = ((unsigned)e1 < (unsigned)n_exp) && ((wm.w[e1 >> 6] >> (e1 & 63)) & 1ULL);
        const int f2 = ((unsigned)e2 < (unsigned)n_exp) && ((wm.w[e2 >> 6] >> (e2 & 63)) & 1ULL);
        const int f3 = ((unsigned)e3 < (unsigned)n_exp) && ((wm.w[e3 >> 6] >> (e3 & 63)) & 1ULL);
        *reinterpret_cast<int4*>(out_wave + i4) = make_int4(f0 ? e0 : -1, f1 ? e1 : -1, f2 ? e2 : -1, f3 ? e3 : -1);
        return;
    }
    for (int p = i4; p < P && p < i4 + 4; p++) {
        const int e = ridx_nv[p];
        const int f = ((unsigned)e < (unsigned)n_exp) && ((wm.w[e >> 6] >> (e & 63)) & 1ULL);
        out_wave[p] = f ? e : -1;
    }
}

__global__ void __launch_bounds__(128) s8t_k_scatter_p2_dual(k31_moe_expert* __restrict__ d_tab0,
                                                             k31_moe_expert* __restrict__ d_tab1,
                                                             const k31_moe_expert* __restrict__ ents0,
                                                             const k31_moe_expert* __restrict__ ents1,
                                                             const int32_t* __restrict__ ids,
                                                             int count) {
    const int idx = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (idx < count) {
        const int e = ids[idx];
        if ((unsigned)e < (unsigned)K31_E) {
            d_tab0[e] = ents0[idx];
            if (d_tab1 && ents1) d_tab1[e] = ents1[idx];
        }
    }
}

static __nv_bfloat16* g_pf_ybf_dst = nullptr;
static int g_pf_ybf_done = 0;
extern "C" int k31_moe_experts_multi_ex(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx,
                                        const float* rw, int M, float* y, const float* y_add, __nv_bfloat16* y_bf16,
                                        void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                        const cudaEvent_t* evs);
extern "C" int k31_moe_can_reuse_x16(const k31_moe_layer* L_prev, const k31_moe_layer* L_cur, int M);
extern "C" int k31_moe_experts_multi_pf(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx,
                                        const float* rw, int M, float* y, const float* y_add, __nv_bfloat16* y_bf16,
                                        void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                        const cudaEvent_t* evs, int mode, int reuse_x16, int n_act_exp, int act_pairs);
static void* g_pf_ws_h1 = nullptr;
static size_t g_pf_ws_h1_bytes = 0;
static cudaStream_t g_pf_s_h1 = nullptr;
static const cudaEvent_t* g_pf_evs = nullptr;
int s8_tier_x1_prefill_set_ybf(__nv_bfloat16* d_ybf) { g_pf_ybf_dst = d_ybf; g_pf_ybf_done = 0; return 0; }
int s8_tier_x1_prefill_did_ybf(void) { return g_pf_ybf_done; }
int s8_tier_x1_prefill_set_multi(void* ws_h1, size_t ws_h1_bytes, cudaStream_t s_h1, const cudaEvent_t* evs) {
    g_pf_ws_h1 = ws_h1;
    g_pf_ws_h1_bytes = ws_h1_bytes;
    g_pf_s_h1 = s_h1;
    g_pf_evs = evs;
    return 0;
}

struct s8t_kl_budget_table {
    int inited = 0;
    int enabled = 1;
    std::vector<float> kl_w;                // [93 * 896] true unclamped per-expert KL weight (mean ~ 1.0 over cold experts)
    float cap_mult[K31_LAYERS];             // per-layer adaptive CAP multiplier in [0.30, 1.18], mean ~ 0.85 over cold layers
};
static s8t_kl_budget_table g_kl_bgt;

static void s8t_init_kl_budget(const s8_tier_model* S);

static float s8t_kl_weight_for(const s8_tier_model* S, size_t k) {
    if (!S) return 1.0f;
    if (!g_kl_bgt.inited) s8t_init_kl_budget(S);
    if (g_kl_bgt.enabled && k < g_kl_bgt.kl_w.size()) return g_kl_bgt.kl_w[k];
    return (k < S->x2_w_hit.size()) ? S->x2_w_hit[k] : 1.0f;
}

static void s8t_init_kl_budget(const s8_tier_model* S) {
    if (g_kl_bgt.inited || !S) return;
    g_kl_bgt.inited = 1;
    const char* ev = getenv("K31_S8_KL_CAP");
    g_kl_bgt.enabled = !(ev && atoi(ev) == 0);
    for (int L = 0; L < K31_LAYERS; L++) g_kl_bgt.cap_mult[L] = 1.0f;

    const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
    g_kl_bgt.kl_w = S->x2_w_hit;
    if (g_kl_bgt.kl_w.size() != nm) g_kl_bgt.kl_w.assign(nm, 1.0f);
    if (!g_kl_bgt.enabled) return;

    const char* kp = getenv("K31_ARQ_KL_FILE");
    if (!kp || !*kp) kp = "/log/kl_w2_pp.bin";
    std::vector<float> raw_kl;
    if (FILE* fp = fopen(kp, "rb")) {
        struct { char magic[8]; uint32_t nl; uint32_t ne; } hdr;
        std::vector<float> w2_tmp(nm), kl_tmp(nm);
        if (fread(&hdr, sizeof(hdr), 1, fp) == 1 &&
            memcmp(hdr.magic, "ARQKL001", 8) == 0 &&
            hdr.nl == (uint32_t)K31_LAYERS &&
            hdr.ne == (uint32_t)K31_E &&
            fread(w2_tmp.data(), sizeof(float), nm, fp) == nm &&
            fread(kl_tmp.data(), sizeof(float), nm, fp) == nm) {
            const char* gb_ev = getenv("K31_KL_GATE_BETA");
            const float gate_beta = (gb_ev && *gb_ev) ? std::max(0.0f, std::min(1.0f, (float)atof(gb_ev))) : 0.50f;
            if (gate_beta > 0.0f) {
                for (size_t idx = K31_E; idx < nm; idx++) {
                    if (kl_tmp[idx] > 0.0f) {
                        const float w2c = std::max(0.25f, std::min(4.0f, w2_tmp[idx] > 0.0f ? w2_tmp[idx] : 1.0f));
                        kl_tmp[idx] /= (gate_beta == 0.50f) ? sqrtf(w2c) : powf(w2c, gate_beta);
                    }
                }
            }
            raw_kl.swap(kl_tmp);
        }
        fclose(fp);
    }
    const std::vector<float>& src_w = !raw_kl.empty() ? raw_kl : g_kl_bgt.kl_w;

    const bool use_lm_kl = s8t_lm_active(S);
    double sum_cold = 0.0;
    size_t cnt_cold = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!S->layers[L]) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (k < S->x2_exp_slot.size() &&
                (S->x2_exp_slot[k] == -3 || (use_lm_kl && S->x2_exp_slot[k] >= 0 && S->x2_exp_slot[k] < S->x2_cap))) continue;
            const float v = src_w[k] > 0.0f ? src_w[k] : 0.0f;
            if (v > 0.0f) { sum_cold += (double)v; cnt_cold++; }
        }
    }
    const float mean_kl = (cnt_cold > 0 && sum_cold > 0.0) ? (float)(sum_cold / (double)cnt_cold) : 1.0f;
    for (size_t k = 0; k < nm; k++) {
        const float r = src_w[k] / std::max(1e-8f, mean_kl);
        g_kl_bgt.kl_w[k] = std::max(0.15f, std::min(12.0f, r));
    }

    double layer_mass[K31_LAYERS] = {};
    double tot_mass = 0.0;
    int n_cold_layers = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!S->layers[L]) continue;
        double mL = 0.0;
        int cL = 0;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (k < S->x2_exp_slot.size() &&
                (S->x2_exp_slot[k] == -3 || (use_lm_kl && S->x2_exp_slot[k] >= 0 && S->x2_exp_slot[k] < S->x2_cap))) continue;
            mL += (double)g_kl_bgt.kl_w[k];
            cL++;
        }
        layer_mass[L] = mL;
        if (cL > 0 && mL > 0.0) {
            tot_mass += mL;
            n_cold_layers++;
        } else {
            g_kl_bgt.cap_mult[L] = 0.0f;
        }
    }
    if (n_cold_layers > 0 && tot_mass > 0.0) {
        const double avg_mass = tot_mass / (double)n_cold_layers;
        double sum_m = 0.0;
        for (int L = 1; L < K31_LAYERS; L++) {
            if (layer_mass[L] <= 0.0) continue;
            const float rm = powf((float)(layer_mass[L] / avg_mass), 0.85f);
            g_kl_bgt.cap_mult[L] = std::max(0.28f, std::min(1.30f, rm));
            sum_m += (double)g_kl_bgt.cap_mult[L];
        }
        // Normalize active cold layers to 0.85 average budget (clamped at 1.18x so peak layers never spike exposed wait!)
        const float norm_scale = (sum_m > 0.0) ? (float)((0.85 * (double)n_cold_layers) / sum_m) : 1.0f;
        for (int L = 1; L < K31_LAYERS; L++) {
            if (layer_mass[L] <= 0.0) continue;
            g_kl_bgt.cap_mult[L] = std::max(0.25f, std::min(1.18f, g_kl_bgt.cap_mult[L] * norm_scale));
        }
    }
}

enum {
    PF_SRC_MISS = 0,
    PF_SRC_SPEC = 1,
    PF_SRC_KV   = 2
};

struct s8t_pf_exact_state {
    int io_inflight  = 0;
    int ready_layer  = -1;
    int ready_M      = 0;
    int n_fetch      = 0;
    int n_vram_exp   = 0;
    int vram_pairs   = 0;
    int fetch_pairs  = 0;
    int bank_used    = -1; // 0 or 1 for half-bank, 2 for full-buffer fallback
    double t_io0     = 0.0;
    int          cands_e[K31_E];
    float        cands_imp[K31_E];
    uint8_t      src_kind[K31_E];
    int16_t      src_slot[K31_E];
    int16_t      miss_jidx[K31_E][2];
    uint16_t     cnt[K31_E];
    uint8_t      fetch_mask[K31_E];
    s8t_pf_bmask fetch_bmask;
};
static s8t_pf_exact_state g_pf_exact;

// ---- Non-blocking Router Top-K D2H Stream ----
struct s8t_pf_d2h_state {
    cudaStream_t s  = nullptr;
    cudaEvent_t  ev = nullptr;
    int pending_L   = -1;
    int pending_M   = 0;
};
static s8t_pf_d2h_state g_pf_d2h;

// ---- 2-Bank Ping-Pong Guard Events & Preemptible Next-Layer Speculative X2 Prefetch ----
struct s8t_pf_bank_guard {
    cudaEvent_t ev[2] = {nullptr, nullptr};
    int ev_valid[2]   = {0, 0};

    int ensure_init() {
        for (int b = 0; b < 2; b++) {
            if (!ev[b] && cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming) != cudaSuccess) return -1;
        }
        return 0;
    }
    int sync_bank(int b) {
        if (b >= 0 && b < 2 && ev_valid[b] && ev[b]) {
            if (cudaEventSynchronize(ev[b]) != cudaSuccess) return -1;
            ev_valid[b] = 0;
        }
        return 0;
    }
    int record_bank(int b, cudaStream_t stream) {
        if (ensure_init() != 0) return -1;
        if (b == 2) {
            for (int k = 0; k < 2; k++) {
                if (cudaEventRecord(ev[k], stream) != cudaSuccess) return -1;
                ev_valid[k] = 1;
            }
        } else if (b >= 0 && b < 2) {
            if (cudaEventRecord(ev[b], stream) != cudaSuccess) return -1;
            ev_valid[b] = 1;
        }
        return 0;
    }
};
static s8t_pf_bank_guard g_pf_banks;

struct s8t_pf_spec_state {
    int inflight = 0;
    int layer    = -1;
    int bank     = 0;
    int n_cand   = 0;
    double t_io0 = 0.0;
    int cand_e[K31_E];
    int cand_slot[K31_E];
    int job_idx[K31_E][2];
    std::vector<s8_io_verify_job> jobs;
};
static s8t_pf_spec_state g_pf_spec;

// ---- Inter-Chunk X2 Overlap History & Zero-Sync GPU Exposed Gap Telemetry ----
struct s8t_pf_hist_stat {
    uint8_t  has_prev[K31_LAYERS];
    uint64_t prev_mask[K31_LAYERS][14];
    int16_t  prev_cands[K31_LAYERS][K31_E];
    int16_t  prev_n[K31_LAYERS];

    cudaEvent_t ev_p1[K31_LAYERS];
    cudaEvent_t ev_p2[K31_LAYERS];
    uint8_t     ev_rec[K31_LAYERS];

    int      chunk_M           = 0;
    int      chunk_layers      = 0;
    int      cur_sel           = 0;
    int      cur_prev_has      = 0;
    int      cur_prev_ov       = 0;
    int      cur_kv_hits       = 0;
    int      cur_spec_hits     = 0;
    int      cur_miss_nvme     = 0;
    int      cur_spec_issued   = 0;
    int      cur_spec_ready    = 0;
    int      cur_kv_admits     = 0;
    int      cur_strm_waves    = 0;
    int      cur_strm_early    = 0;
    double   cur_io_wait_ms    = 0.0;
    uint64_t seq_chunks        = 0;

    void clear_seq() {
        memset(has_prev, 0, sizeof(has_prev));
        memset(prev_mask, 0, sizeof(prev_mask));
        memset(prev_n, 0, sizeof(prev_n));
        seq_chunks = 0;
    }
    void reset_chunk(int M) {
        chunk_M = M;
        chunk_layers = 0;
        cur_sel = 0;
        cur_prev_has = 0;
        cur_prev_ov = 0;
        cur_kv_hits = 0;
        cur_spec_hits = 0;
        cur_miss_nvme = 0;
        cur_spec_issued = 0;
        cur_spec_ready = 0;
        cur_kv_admits = 0;
        cur_strm_waves = 0;
        cur_strm_early = 0;
        cur_io_wait_ms = 0.0;
        memset(ev_rec, 0, sizeof(ev_rec));
    }
    void ensure_layer_events(int L) {
        if (L < 1 || L >= K31_LAYERS) return;
        if (!ev_p1[L]) (void)cudaEventCreate(&ev_p1[L]);
        if (!ev_p2[L]) (void)cudaEventCreate(&ev_p2[L]);
    }
};
static s8t_pf_hist_stat g_pf_hist;

// ---- Free MLAT12 Physical Page Inter-Chunk X2 Payload Cache ----
struct s8t_kv_x2_slab {
    uint8_t* dev_ptr[2];
    int32_t  pg0;
    int16_t  npg;
    uint8_t  usable;
    uint8_t  valid;
    int16_t  layer;
    int16_t  expert;
    float    imp;
    uint64_t last_ep;
};

struct s8t_kv_x2_cache_state {
    int      inited     = 0;
    int      enabled    = 0;
    int      logged     = 0;
    int      n_pairs    = 0;
    int      pool_np    = 0;
    size_t   page_bytes = 0;
    int      npg        = 0;
    int      n_usable   = 0;
    int      n_valid    = 0;
    void*    pair_ptrs[32][2] = {};
    std::vector<s8t_kv_x2_slab> slabs;
    int16_t  lookup[K31_LAYERS][K31_E];
    int      layer_quota[K31_LAYERS];
    std::vector<int16_t> lslabs[K31_LAYERS];

    void clear_all() {
        for (int L = 0; L < K31_LAYERS; L++) {
            for (int e = 0; e < K31_E; e++) lookup[L][e] = -1;
            layer_quota[L] = 0;
            lslabs[L].clear();
        }
        for (auto& sl : slabs) {
            sl.valid = 0;
            sl.usable = 0;
            sl.layer = -1;
            sl.expert = -1;
            sl.imp = 0.0f;
        }
        n_usable = 0;
        n_valid = 0;
    }
};
static s8t_kv_x2_cache_state g_kv_x2;

static uint8_t* s8t_kv_x2_slab_dev_ptr(int kv_idx, int h) {
    if (!g_kv_x2.inited || kv_idx < 0 || (size_t)kv_idx >= g_kv_x2.slabs.size() || h < 0 || h >= 2) return nullptr;
    const s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)kv_idx];
    return sl.usable ? sl.dev_ptr[h] : nullptr;
}

static int s8t_kv_x2_lookup(int L, int e) {
    if (!g_kv_x2.enabled || g_kv_x2.n_usable <= 0 || L < 1 || L >= K31_LAYERS || (unsigned)e >= (unsigned)K31_E) return -1;
    const int16_t sid = g_kv_x2.lookup[L][e];
    if (sid < 0 || (size_t)sid >= g_kv_x2.slabs.size()) return -1;
    const s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)sid];
    return (sl.usable && sl.valid && sl.layer == L && sl.expert == e) ? (int)sid : -1;
}

static void s8t_kv_x2_drop_slot(int sid) {
    if (sid < 0 || (size_t)sid >= g_kv_x2.slabs.size()) return;
    s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)sid];
    if (!sl.valid) return;
    const int L = sl.layer, e = sl.expert;
    if (L >= 1 && L < K31_LAYERS) {
        if ((unsigned)e < (unsigned)K31_E && g_kv_x2.lookup[L][e] == sid) g_kv_x2.lookup[L][e] = -1;
        auto& vec = g_kv_x2.lslabs[L];
        for (size_t i = 0; i < vec.size(); i++) {
            if (vec[i] == (int16_t)sid) {
                vec[i] = vec.back();
                vec.pop_back();
                break;
            }
        }
    }
    sl.valid = 0;
    sl.layer = -1;
    sl.expert = -1;
    sl.imp = 0.0f;
    if (g_kv_x2.n_valid > 0) g_kv_x2.n_valid--;
}

static void s8t_kv_x2_note_decode_bind(int kv_idx, int L, int e, float imp, uint64_t ep) {
    if (!g_kv_x2.inited || kv_idx < 0 || (size_t)kv_idx >= g_kv_x2.slabs.size()) return;
    if (L < 1 || L >= K31_LAYERS || (unsigned)e >= (unsigned)K31_E) return;
    s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)kv_idx];
    if (!sl.usable) return;
    if (sl.valid && (sl.layer != L || sl.expert != e)) s8t_kv_x2_drop_slot(kv_idx);
    const int16_t prev = g_kv_x2.lookup[L][e];
    if (prev >= 0 && prev != (int16_t)kv_idx) s8t_kv_x2_drop_slot((int)prev);
    if (!sl.valid) {
        sl.valid = 1;
        sl.layer = (int16_t)L;
        sl.expert = (int16_t)e;
        g_kv_x2.lookup[L][e] = (int16_t)kv_idx;
        g_kv_x2.lslabs[L].push_back((int16_t)kv_idx);
        g_kv_x2.n_valid++;
    }
    // Normalize decode-bound slab importance onto the same [0.01, 0.25] scale as per-chunk prefill cands_imp
    // so new prompts' M>16 prefill (s8t_kv_x2_admit) cleanly refreshes stale slabs from earlier conversations.
    sl.imp = std::min(0.25f, std::max(0.01f, 0.015f * imp));
    sl.last_ep = ep;
}

static void s8t_kv_x2_note_decode_evict(int kv_idx) {
    if (!g_kv_x2.inited || kv_idx < 0 || (size_t)kv_idx >= g_kv_x2.slabs.size()) return;
    s8t_kv_x2_drop_slot(kv_idx);
}

static void s8t_x1_refresh_lent_usable_cap(s8_tier_model* S) {
    if (!S) return;
    int n_u = 0;
    for (int32_t sid = S->x2_cap; sid < S->x2_tot_slots && (size_t)sid < S->x2_slot_usable.size(); sid++) {
        if (S->x2_slot_usable[(size_t)sid]) n_u++;
    }
    S->x2_lent_usable_cap = n_u;
}

// Safely unbind a lent virtual X2 slot (Range 1 Prefill_2bit or Range 2 Free-KV) from moe_dev:
//   - If the expert holds a 3/4-bit ARQ residual, first try a zero-NVMe GPU D2D migration into a permanent d_x2_pool
//     slot (or usable Free-KV slab when revoking Range 1); if none is available, cleanly evict the ARQ residual via arq_evict_expert!
//   - Otherwise restore the expert in moe_dev back to its permanent 1-bit base entry.
static int s8t_x1_unbind_virtual_slot(k31_model* m, s8_tier_model* S, int32_t sid, int allow_kv_mig, cudaStream_t stream) {
    if (!m || !S || sid < S->x2_cap || sid >= S->x2_tot_slots) return K31_OK;
    if (!S->x2_slots[(size_t)sid].used) return K31_OK;
    const int Lv = S->x2_slots[(size_t)sid].layer;
    const int ev = S->x2_slots[(size_t)sid].expert;
    if (Lv < 1 || Lv >= K31_LAYERS || ev < 0 || ev >= K31_E) {
        S->x2_slots[(size_t)sid].used = 0;
        return K31_OK;
    }
    const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
    // If this Free-KV slot currently backs a 2-Pass Zone-2 external ARQ residual (-4), cleanly evict Zone-2 first!
    if (s8t_tp2_unbind_z2_if_ext(m, Lv, ev, stream) != K31_OK) return K31_ERR_CUDA;
    const bool has_arq = (arq_expert_holds_residual(m, Lv, ev) != 0);

    // Attempt zero-IO GPU D2D migration if this expert holds a permanent Mode-A 3/4-bit ARQ residual!
    if (has_arq) {
        const bool in_tp2_unb = (s8_tier_2pass_is_active() != 0);
        const bool use_lm_unb = s8t_lm_active(S);
        int32_t dst_sid = -1;
        // Look for a clean free permanent slot (when !use_lm_unb) or usable Free-KV slot (when allow_kv_mig == 1)
        if (!in_tp2_unb) {
            for (size_t i = 0; i < S->x2_free.size(); i++) {
                const int32_t fsid = S->x2_free[i];
                if (fsid < 0 || fsid >= S->x2_tot_slots || !S->x2_slot_usable[(size_t)fsid] || S->x2_slots[(size_t)fsid].used) continue;
                if ((!use_lm_unb && fsid < S->x2_cap) || (allow_kv_mig && fsid >= S->x2_kv_slot_base)) {
                    dst_sid = fsid;
                    S->x2_free[i] = S->x2_free.back();
                    S->x2_free.pop_back();
                    break;
                }
            }
        }
        // In Shadow-Free Full-Dynamic LiveMix (1-Pass only), synchronous Pair-Swap into permanent d_x2_pool preserves ARQ residual!
        if (!in_tp2_unb && dst_sid < 0 && use_lm_unb && !g_s8_lm.is_arena_tail[kv] && g_s8_lm.x1_exp_slot[kv] >= 0 &&
            !g_s8_lm.free_x1.empty() && !g_s8_lm.free_x2.empty() && g_s8_lm.h_x1_stage) {
            int best_p = -1;
            for (int32_t p = 0; p < S->x2_cap; p++) {
                const auto& pent = S->x2_slots[(size_t)p];
                if (!pent.used || pent.pinned) continue;
                if (arq_expert_holds_residual(m, pent.layer, pent.expert)) continue;
                if (best_p < 0 || pent.priority < S->x2_slots[(size_t)best_p].priority) best_p = p;
            }
            if (best_p >= 0) {
                const int Lp = S->x2_slots[(size_t)best_p].layer, ep = S->x2_slots[(size_t)best_p].expert;
                const size_t kp = (size_t)Lp * K31_E + (size_t)ep;
                const int32_t x1_new = g_s8_lm.free_x1.back(); g_s8_lm.free_x1.pop_back();
                const int32_t x2_new = g_s8_lm.free_x2.back(); g_s8_lm.free_x2.pop_back();
                int pair_ok = 1;
                for (int h = 0; h < S->n_halves; h++) {
                    s8_layer_tier* Thp = (h == 0) ? S->layers[Lp] : S->layers_h1[Lp];
                    uint8_t* h1buf = g_s8_lm.h_x1_stage + (size_t)h * K31_S8_X1_RECORD_B;
                    uint8_t* dp1 = s8t_lm_x1_slot_dev_ptr(x1_new, h);
                    const int64_t foff = (int64_t)ep * (int64_t)K31_S8_X1_RECORD_B;
                    if (!Thp || Thp->x3_fd < 0 || !dp1 ||
                        s8t_pread_full(Thp->x3_fd, h1buf, K31_S8_X1_RECORD_B, foff) != 0 ||
                        (S->cfg.verify_runtime_crc && s8_verify_x1_record(h1buf, Lp, ep, Thp->slice) != 0)) {
                        pair_ok = 0; break;
                    }
                    if (h == 1 && S->h1_scale_dedup) s8_pack_x1_compact_h1(h1buf, h1buf);
                    const size_t cp1_b = (h == 1 && S->h1_scale_dedup) ? K31_S8_X1_COMPACT_H1_B : K31_S8_X1_PAYLOAD_B;
                    const uint8_t* dsrc2 = s8t_x2_slot_dev_ptr(S, sid, h);
                    if (!dsrc2 ||
                        cudaMemcpyAsync(dp1, h1buf, cp1_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                        s8t_copy_x2_to_slot_async(S, x2_new, h, dsrc2, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        pair_ok = 0; break;
                    }
                }
                if (pair_ok) {
                    const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
                    const uint8_t fmt_2b = K31_EXP_FMT_EXL3;
                    const int32_t old_x1_u = g_s8_lm.x1_exp_slot[kv];
                    g_s8_lm.x1_exp_slot[kp] = x1_new;
                    for (int h = 0; h < S->n_halves; h++) {
                        s8_layer_tier* Thp = (h == 0) ? S->layers[Lp] : S->layers_h1[Lp];
                        k31_moe_layer* mdp = (h == 0) ? &m->L[Lp].moe_dev : &m->L[Lp].h1->moe_dev;
                        k31_moe_expert ex1 = s8t_x1_base_entry(S, Thp, Lp, ep);
                        if (k31_moe_layer_update_experts(mdp, &ep, &ex1, &fmt_1b, 1, stream) != K31_OK) return K31_ERR_CUDA;
                        k31_moe_layer* mdv = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
                        k31_moe_expert ex2 = s8t_x2_slot_expert(S, x2_new, h);
                        if (k31_moe_layer_update_experts(mdv, &ev, &ex2, &fmt_2b, 1, stream) != K31_OK) return K31_ERR_CUDA;
                    }
                    if (sid >= S->x2_kv_slot_base) {
                        s8t_kv_x2_note_decode_evict(sid - S->x2_kv_slot_base);
                    }
                    g_s8_lm.x1_exp_slot[kv] = -1;
                    S->x2_resident[kp] = 0;
                    S->x2_exp_slot[kp] = -1;
                    S->x2_slots[(size_t)best_p].used = 0;
                    S->x2_slots[(size_t)x2_new] = S->x2_slots[(size_t)sid];
                    S->x2_slots[(size_t)sid].used = 0;
                    S->x2_exp_slot[kv] = x2_new;
                    if (S->x2_active > S->x2_resident_cap) S->x2_active--;
                    S->x2_stat_evictions++;
                    S->x2_stat_bytes_read += (size_t)S->n_halves * K31_S8_X1_RECORD_B;
                    g_s8_lm.stat_pair_swaps++;
                    g_s8_lm.stat_d2d_upgrades++;
                    s8t_lm_push_free_x1_unique(old_x1_u);
                    s8t_x1_push_free_unique(S, best_p);
                    return K31_OK;
                }
                s8t_lm_push_free_x1_unique(x1_new);
                s8t_x1_push_free_unique(S, x2_new);
            }
        } else if (!in_tp2_unb && dst_sid < 0 && !use_lm_unb) {
            // Otherwise evict lowest-priority non-ARQ permanent d_x2_pool slot to house this ARQ-bearing expert
            int best_p = -1;
            for (int32_t p = 0; p < S->x2_cap; p++) {
                const auto& pent = S->x2_slots[(size_t)p];
                if (!pent.used || pent.pinned) continue;
                if (arq_expert_holds_residual(m, pent.layer, pent.expert)) continue;
                if (best_p < 0 || pent.priority < S->x2_slots[(size_t)best_p].priority) best_p = p;
            }
            if (best_p >= 0) {
                const int Lp = S->x2_slots[(size_t)best_p].layer, ep = S->x2_slots[(size_t)best_p].expert;
                const size_t kp = (size_t)Lp * K31_E + (size_t)ep;
                const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
                for (int h = 0; h < S->n_halves; h++) {
                    s8_layer_tier* Thp = (h == 0) ? S->layers[Lp] : S->layers_h1[Lp];
                    k31_moe_layer* mdp = (h == 0) ? &m->L[Lp].moe_dev : &m->L[Lp].h1->moe_dev;
                    k31_moe_expert ex1 = s8t_x1_base_entry(S, Thp, Lp, ep);
                    if (k31_moe_layer_update_experts(mdp, &ep, &ex1, &fmt_1b, 1, stream) != K31_OK) return K31_ERR_CUDA;
                }
                S->x2_resident[kp] = 0;
                S->x2_exp_slot[kp] = -1;
                S->x2_slots[(size_t)best_p].used = 0;
                if (S->x2_active > 0) S->x2_active--;
                S->x2_stat_evictions++;
                dst_sid = best_p;
            }
        }
        if (dst_sid >= 0) {
            const uint8_t fmt_2b = K31_EXP_FMT_EXL3;
            int mig_ok = 1;
            for (int h = 0; h < S->n_halves; h++) {
                const uint8_t* dsrc = s8t_x2_slot_dev_ptr(S, sid, h);
                if (!dsrc || s8t_copy_x2_to_slot_async(S, dst_sid, h, dsrc, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    mig_ok = 0; break;
                }
                k31_moe_layer* md = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
                k31_moe_expert ex2 = s8t_x2_slot_expert(S, dst_sid, h);
                if (k31_moe_layer_update_experts(md, &ev, &ex2, &fmt_2b, 1, stream) != K31_OK) {
                    mig_ok = 0; break;
                }
            }
            if (mig_ok) {
                if (sid >= S->x2_kv_slot_base && sid != dst_sid) {
                    s8t_kv_x2_note_decode_evict(sid - S->x2_kv_slot_base);
                }
                if (dst_sid >= S->x2_kv_slot_base) {
                    s8t_kv_x2_note_decode_bind(dst_sid - S->x2_kv_slot_base, Lv, ev, S->x2_score[kv], S->x2_pf_epoch);
                }
                S->x2_slots[(size_t)dst_sid] = S->x2_slots[(size_t)sid];
                S->x2_slots[(size_t)sid].used = 0;
                S->x2_exp_slot[kv] = dst_sid;
                return K31_OK;
            }
            s8t_x1_push_free_unique(S, dst_sid);
        }
        if (arq_evict_expert(m, Lv, ev, stream) < 0) return K31_ERR_CUDA;
    }

    const uint8_t fmt_1b = K31_EXP_FMT_GTCQ32;
    for (int h = 0; h < S->n_halves; h++) {
        s8_layer_tier* Th = (h == 0) ? S->layers[Lv] : S->layers_h1[Lv];
        k31_moe_layer* md = (h == 0) ? &m->L[Lv].moe_dev : &m->L[Lv].h1->moe_dev;
        k31_moe_expert ex1 = s8t_x1_base_entry(S, Th, Lv, ev);
        if (k31_moe_layer_update_experts(md, &ev, &ex1, &fmt_1b, 1, stream) != K31_OK) return K31_ERR_CUDA;
    }
    if (sid >= S->x2_kv_slot_base) {
        s8t_kv_x2_note_decode_evict(sid - S->x2_kv_slot_base);
    }
    if (S->x2_exp_slot[kv] == sid) {
        S->x2_resident[kv] = 0;
        S->x2_exp_slot[kv] = -1;
    }
    S->x2_slots[(size_t)sid].used = 0;
    if (S->x2_active > 0) S->x2_active--;
    S->x2_stat_evictions++;
    return K31_OK;
}

static int s8t_x1_revoke_pf_lending_ex(k31_model* m, s8_tier_model* S, int ws_per_bank, cudaStream_t stream) {
    if (!m || !S || !S->is_x1_mode || S->x2_pf_lend_cap <= 0) return K31_OK;
    const int bcap = S->x1_pf_cap / 2;
    const bool partial_keep = (ws_per_bank > 0 && ws_per_bank < bcap && S->x1_pf_cap >= 128 &&
                               !s8_tier_2pass_is_active() && s8t_lm_active(S));
    if (!partial_keep && !S->x2_pf_lent_enabled && g_s8_lm.pf_keep_ws_cap == 0) return K31_OK;
    if (partial_keep && !S->x2_pf_lent_enabled && g_s8_lm.pf_keep_ws_cap == ws_per_bank) return K31_OK;

    cudaStream_t eff_s = stream ? stream : S->x2_copy_s;
    int drc = s8t_x1_drain_async_before_prefill(m, S, eff_s);
    if (drc != K31_OK) return drc;

    auto is_ws_pf_idx = [&](int pf_idx) -> bool {
        if (!partial_keep) return true;
        const int boff = pf_idx % bcap;
        return boff < ws_per_bank;
    };

    int any_gpu_op = 0;
    if (partial_keep) {
        // Evacuate hottest active experts from transient workspace [0..87] / [184..271] into retained zones [88..183] / [272..335] via GPU D2D (0 NVMe reads!)
        struct ws_src { int32_t sid; float eff_pr; int has_arq; };
        std::vector<ws_src> srcs;
        for (int pf_idx = 0; pf_idx < S->x2_pf_lend_cap; pf_idx++) {
            if (!is_ws_pf_idx(pf_idx)) continue;
            const int32_t sid = S->x2_pf_slot_base + pf_idx;
            if (!S->x2_slots[(size_t)sid].used) continue;
            const auto& ent = S->x2_slots[(size_t)sid];
            const int harq = arq_expert_holds_residual(m, ent.layer, ent.expert) ? 1 : 0;
            srcs.push_back({sid, ent.priority * (harq ? 1.5f : 1.0f), harq});
        }
        std::sort(srcs.begin(), srcs.end(), [](const ws_src& a, const ws_src& b) {
            if (a.has_arq != b.has_arq) return a.has_arq > b.has_arq;
            return a.eff_pr > b.eff_pr;
        });

        const uint8_t fmt_2b = K31_EXP_FMT_EXL3;
        for (size_t si = 0; si < srcs.size(); si++) {
            const int32_t ssid = srcs[si].sid;
            if (!S->x2_slots[(size_t)ssid].used) continue;
            int32_t best_dst = -1;
            int dst_used = 0;
            float best_dst_pr = 1e30f;
            for (int pf_idx = 0; pf_idx < S->x2_pf_lend_cap; pf_idx++) {
                if (is_ws_pf_idx(pf_idx)) continue;
                const int32_t dsid = S->x2_pf_slot_base + pf_idx;
                if (!S->x2_slots[(size_t)dsid].used) {
                    best_dst = dsid;
                    dst_used = 0;
                    break;
                }
                const auto& dent = S->x2_slots[(size_t)dsid];
                if (dent.pinned || arq_expert_holds_residual(m, dent.layer, dent.expert) || arq_expert_has_inflight_bg(m, dent.layer, dent.expert)) continue;
                if (dent.priority < best_dst_pr) {
                    best_dst_pr = dent.priority;
                    best_dst = dsid;
                    dst_used = 1;
                }
            }
            if (best_dst < 0) break;
            if (dst_used && !srcs[si].has_arq && S->x2_slots[(size_t)ssid].priority <= 1.15f * best_dst_pr) continue;
            if (dst_used) {
                if (s8t_x1_unbind_virtual_slot(m, S, best_dst, 0, eff_s) != K31_OK) return K31_ERR_CUDA;
            }
            const int Ls = S->x2_slots[(size_t)ssid].layer, es = S->x2_slots[(size_t)ssid].expert;
            const size_t ks = (size_t)Ls * K31_E + (size_t)es;
            int copy_ok = 1;
            for (int h = 0; h < S->n_halves; h++) {
                const uint8_t* dsrc = s8t_x2_slot_dev_ptr(S, ssid, h);
                uint8_t* ddst = s8t_x2_slot_dev_ptr(S, best_dst, h);
                if (!dsrc || !ddst ||
                    cudaMemcpyAsync(ddst, dsrc, K31_S8_X2_PAYLOAD_B, cudaMemcpyDeviceToDevice, eff_s) != cudaSuccess) {
                    copy_ok = 0; break;
                }
                k31_moe_layer* md = (h == 0) ? &m->L[Ls].moe_dev : &m->L[Ls].h1->moe_dev;
                k31_moe_expert ex2 = s8t_x2_slot_expert(S, best_dst, h);
                if (k31_moe_layer_update_experts(md, &es, &ex2, &fmt_2b, 1, eff_s) != K31_OK) {
                    copy_ok = 0; break;
                }
            }
            if (!copy_ok) return K31_ERR_CUDA;
            S->x2_slots[(size_t)best_dst] = S->x2_slots[(size_t)ssid];
            S->x2_slots[(size_t)ssid].used = 0;
            S->x2_slot_usable[(size_t)best_dst] = 1;
            S->x2_exp_slot[ks] = best_dst;
            if (!dst_used) {
                // Moved from one active slot to an unused slot: active count stays unchanged!
            }
            any_gpu_op = 1;
        }
    }

    for (int pf_idx = 0; pf_idx < S->x2_pf_lend_cap; pf_idx++) {
        const int32_t sid = S->x2_pf_slot_base + pf_idx;
        if (!is_ws_pf_idx(pf_idx)) {
            S->x2_slot_usable[(size_t)sid] = 1;
            continue;
        }
        if (S->x2_slots[(size_t)sid].used) {
            int urc = s8t_x1_unbind_virtual_slot(m, S, sid, 1, eff_s);
            if (urc != K31_OK) return urc;
            any_gpu_op = 1;
        }
        S->x2_slot_usable[(size_t)sid] = 0;
    }
    g_s8_lm.pf_keep_ws_cap = partial_keep ? ws_per_bank : 0;
    S->x2_pf_lent_enabled = 0;
    s8t_x1_refresh_lent_usable_cap(S);
    if (any_gpu_op && eff_s) K31_CUDA(cudaStreamSynchronize(eff_s));
    return K31_OK;
}

static int s8t_x1_revoke_pf_lending(k31_model* m, s8_tier_model* S, cudaStream_t stream) {
    return s8t_x1_revoke_pf_lending_ex(m, S, 0, stream);
}

static int s8t_x1_bind_free_kv_slabs(k31_model* m, s8_tier_model* S, cudaStream_t stream, int* out_changed, bool push_empty_free) {
    if (!m || !S || !S->is_x1_mode) return K31_OK;
    cudaStream_t eff_s = stream ? stream : S->x2_copy_s;

    if (S->x2_kv_max_cap > 0 && g_kv_x2.enabled && g_kv_x2.n_usable > 0 && S->n_halves == 2) {
        const int max_kv = std::min((int)g_kv_x2.slabs.size(), S->x2_kv_max_cap);
        std::vector<int32_t> l_ids[K31_LAYERS];
        std::vector<k31_moe_expert> l_e0[K31_LAYERS], l_e1[K31_LAYERS];

        for (int kv_idx = 0; kv_idx < max_kv; kv_idx++) {
            const int32_t sid = S->x2_kv_slot_base + kv_idx;
            s8t_kv_x2_slab& ksl = g_kv_x2.slabs[(size_t)kv_idx];
            if (!ksl.usable) {
                S->x2_slot_usable[(size_t)sid] = 0;
                continue;
            }
            S->x2_slot_usable[(size_t)sid] = 1;
            if (S->x2_slots[(size_t)sid].used) continue;

            if (ksl.valid && ksl.layer >= 1 && ksl.layer < K31_LAYERS &&
                ksl.expert >= 0 && ksl.expert < K31_E && S->layers[ksl.layer]) {
                const int L = (int)ksl.layer, e = (int)ksl.expert;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!S->x2_resident[k] && S->x2_exp_slot[k] == -1) {
                    const float sc = std::max(S->x2_score[k], std::max(0.5f, ksl.imp));
                    S->x2_score[k] = sc;
                    if (S->x2_hits[k] == 0) S->x2_hits[k] = 1;
                    S->x2_exp_slot[k] = sid;
                    S->x2_resident[k] = 1;
                    S->x2_active++;
                    S->x2_stat_promotes++;
                    S->x2_slots[(size_t)sid] = {L, e, 1, 0, 0, sc, S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
                    arq_on_x2_committed(m, L, e);
                    l_ids[L].push_back(e);
                    l_e0[L].push_back(s8_x2_expert_from_rec(ksl.dev_ptr[0]));
                    l_e1[L].push_back(s8_x2_expert_from_rec(ksl.dev_ptr[1]));
                    if (out_changed) *out_changed = 1;
                } else {
                    // Already resident in static/permanent/Zone-1 X2: release duplicate KV cache entry
                    s8t_kv_x2_drop_slot(kv_idx);
                    if (push_empty_free) s8t_x1_push_free_unique(S, sid);
                }
            } else if (push_empty_free) {
                s8t_x1_push_free_unique(S, sid);
            }
        }

        std::vector<uint8_t> fmts_2b;
        for (int L = 1; L < K31_LAYERS; L++) {
            const int nu = (int)l_ids[L].size();
            if (nu <= 0) continue;
            if ((int)fmts_2b.size() < nu) fmts_2b.assign((size_t)nu, K31_EXP_FMT_EXL3);
            if (k31_moe_layer_update_experts(&m->L[L].moe_dev, l_ids[L].data(), l_e0[L].data(), fmts_2b.data(), nu, eff_s) != K31_OK)
                return K31_ERR_CUDA;
            if (m->L[L].h1 &&
                k31_moe_layer_update_experts(&m->L[L].h1->moe_dev, l_ids[L].data(), l_e1[L].data(), fmts_2b.data(), nu, eff_s) != K31_OK)
                return K31_ERR_CUDA;
        }
    }

    s8t_x1_refresh_lent_usable_cap(S);
    return K31_OK;
}

static int s8t_x1_activate_1pass_lending(k31_model* m, s8_tier_model* S, cudaStream_t stream, int* out_changed) {
    if (!m || !S || !S->is_x1_mode || s8_tier_2pass_is_active()) return K31_OK;

    // 1. Lend idle Prefill_2bit slots [x2_pf_slot_base .. x2_pf_slot_base + x2_pf_lend_cap) during 1-Pass decode
    g_s8_lm.pf_keep_ws_cap = 0;
    if (S->x2_pf_lend_cap > 0 && !S->x2_pf_lent_enabled) {
        S->x2_pf_lent_enabled = 1;
        for (int32_t sid = S->x2_pf_slot_base; sid < S->x2_pf_slot_base + S->x2_pf_lend_cap; sid++) {
            S->x2_slot_usable[(size_t)sid] = 1;
            if (!S->x2_slots[(size_t)sid].used) s8t_x1_push_free_unique(S, sid);
        }
    }

    // 2. Instantly bind all valid Free-KV X2 slabs populated during prefill (0 NVMe reads!), and lend empty usable slabs
    return s8t_x1_bind_free_kv_slabs(m, S, stream, out_changed, true);
}

static inline void s8t_kv_x2_drop(int L, int e) {
    if (!g_kv_x2.inited || L < 1 || L >= K31_LAYERS || (unsigned)e >= (unsigned)K31_E) return;
    const int16_t sid = g_kv_x2.lookup[L][e];
    if (sid >= 0) s8t_kv_x2_drop_slot((int)sid);
}

static int s8t_kv_x2_admit(k31_model* m, int L, int e, float imp, uint64_t ep,
                           const uint8_t* dsrc0, const uint8_t* dsrc1,
                           const uint8_t* layer_used_mask, cudaStream_t stream) {
    if (!g_kv_x2.enabled || g_kv_x2.n_usable <= 0 || L < 1 || L >= K31_LAYERS ||
        (unsigned)e >= (unsigned)K31_E || !dsrc0 || !dsrc1) return 0;
    if (g_kv_x2.layer_quota[L] <= 0 || g_kv_x2.lookup[L][e] >= 0) return 0;
    s8_tier_model* S = m ? m->s8 : nullptr;

    int use_sid = -1;
    bool unbound_vsid = false;
    auto& lvec = g_kv_x2.lslabs[L];
    if ((int)lvec.size() < g_kv_x2.layer_quota[L]) {
        for (size_t s = 0; s < g_kv_x2.slabs.size(); s++) {
            if (!g_kv_x2.slabs[s].usable || g_kv_x2.slabs[s].valid) continue;
            if (S && S->x2_kv_max_cap > 0 && (int)s < S->x2_kv_max_cap &&
                S->x2_slots[(size_t)(S->x2_kv_slot_base + (int)s)].used) continue;
            use_sid = (int)s;
            break;
        }
        // Cross-layer rebalance: when earlier decode bound >layer_quota Free-KV slabs on other layers,
        // reclaim the weakest stale-epoch slab (preferring over-quota layers first) so every layer warms its fair quota!
        if (use_sid < 0) {
            int vic_sid = -1;
            int vic_tier = 99;
            float vic_imp = 1e30f;
            for (size_t s = 0; s < g_kv_x2.slabs.size(); s++) {
                const s8t_kv_x2_slab& sl = g_kv_x2.slabs[s];
                if (!sl.usable) continue;
                const int32_t vsid = (S && S->x2_kv_max_cap > 0 && (int)s < S->x2_kv_max_cap)
                    ? (S->x2_kv_slot_base + (int)s) : -1;
                if (!sl.valid) {
                    // Reclaim any unindexed stale decode-bound virtual slot from a prior epoch
                    if (vsid >= 0 && S->x2_slots[(size_t)vsid].used) {
                        const auto& vent = S->x2_slots[(size_t)vsid];
                        if (vent.pinned || vent.last_pf_epoch >= ep) continue;
                        if (m && arq_expert_holds_residual(m, vent.layer, vent.expert)) continue;
                        const float eff_imp = std::min(0.25f, std::max(0.01f, 0.015f * vent.priority)) * 0.85f;
                        if (0 < vic_tier || (0 == vic_tier && eff_imp < vic_imp)) {
                            vic_sid = (int)s;
                            vic_tier = 0;
                            vic_imp = eff_imp;
                        }
                    }
                    continue;
                }
                if (sl.last_ep >= ep) continue;
                if (sl.layer == L && layer_used_mask && (unsigned)sl.expert < (unsigned)K31_E && layer_used_mask[sl.expert]) continue;
                if (m && (arq_expert_holds_residual(m, sl.layer, sl.expert) || arq_expert_has_inflight_bg(m, sl.layer, sl.expert))) continue;
                const bool over_q = (sl.layer >= 1 && sl.layer < K31_LAYERS &&
                                     (int)g_kv_x2.lslabs[sl.layer].size() > g_kv_x2.layer_quota[sl.layer]);
                const int tier = over_q ? 0 : 1;
                const float eff_imp = sl.imp * 0.85f;
                if (!over_q && imp <= 1.05f * eff_imp) continue;
                if (tier < vic_tier || (tier == vic_tier && eff_imp < vic_imp)) {
                    vic_sid = (int)s;
                    vic_tier = tier;
                    vic_imp = eff_imp;
                }
            }
            if (vic_sid >= 0) {
                if (S && S->x2_kv_max_cap > 0 && vic_sid < S->x2_kv_max_cap) {
                    const int32_t vsid = S->x2_kv_slot_base + vic_sid;
                    if (S->x2_slots[(size_t)vsid].used) {
                        if (s8t_x1_unbind_virtual_slot(m, S, vsid, 0, stream) != K31_OK) return -1;
                        unbound_vsid = true;
                    }
                }
                s8t_kv_x2_drop_slot(vic_sid);
                use_sid = vic_sid;
            }
        }
    } else {
        int vic_sid = -1;
        float vic_imp = 1e30f;
        bool vic_stale = false;
        for (size_t i = 0; i < lvec.size(); i++) {
            const int sid = (int)lvec[i];
            const s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)sid];
            if (!sl.valid || !sl.usable) continue;
            if (layer_used_mask && (unsigned)sl.expert < (unsigned)K31_E && layer_used_mask[sl.expert]) continue;
            if (m && arq_expert_holds_residual(m, sl.layer, sl.expert)) continue;
            const bool is_stale = (sl.last_ep < ep);
            const float eff_imp = is_stale ? (sl.imp * 0.85f) : sl.imp;
            if (vic_sid < 0 || eff_imp < vic_imp) {
                vic_sid = sid;
                vic_imp = eff_imp;
                vic_stale = is_stale;
            }
        }
        const float req_mult = vic_stale ? 1.05f : 1.15f;
        if (vic_sid >= 0 && imp > req_mult * vic_imp) {
            if (S && S->x2_kv_max_cap > 0 && vic_sid < S->x2_kv_max_cap) {
                const int32_t vsid = S->x2_kv_slot_base + vic_sid;
                if (S->x2_slots[(size_t)vsid].used) {
                    if (s8t_x1_unbind_virtual_slot(m, S, vsid, 0, stream) != K31_OK) return -1;
                    unbound_vsid = true;
                }
            }
            s8t_kv_x2_drop_slot(vic_sid);
            use_sid = vic_sid;
        }
    }
    if (use_sid < 0) return 0;

    s8t_kv_x2_slab& dst = g_kv_x2.slabs[(size_t)use_sid];
    if (cudaMemcpyAsync(dst.dev_ptr[0], dsrc0, K31_S8_X2_PAYLOAD_B, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(dst.dev_ptr[1], dsrc1, K31_S8_X2_PAYLOAD_B, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        if (unbound_vsid && S && S->x2_kv_max_cap > 0 && use_sid < S->x2_kv_max_cap) {
            s8t_x1_push_free_unique(S, S->x2_kv_slot_base + use_sid);
        }
        return -1;
    }
    dst.valid = 1;
    dst.layer = (int16_t)L;
    dst.expert = (int16_t)e;
    dst.imp = imp;
    dst.last_ep = ep;
    g_kv_x2.lookup[L][e] = (int16_t)use_sid;
    lvec.push_back((int16_t)use_sid);
    g_kv_x2.n_valid++;
    return 1;
}

void s8_tier_x1_kv_cache_update(k31_model* m, void* const* mlat_layers, int n_mla,
                                int pool_np, size_t page_bytes,
                                const uint64_t* free_bmap, int nwords, int reset_seq_pred,
                                cudaStream_t stream) {
    if (m && m->s8) s8_tier_prefill_wave_end(m);
    if (reset_seq_pred) {
        g_pf_hist.clear_seq();
        if (m && m->s8 && m->s8->is_x1_mode) {
            s8_tier_model* Sr = m->s8;
            if (g_kv_x2.inited) {
                for (size_t s = 0; s < g_kv_x2.slabs.size(); s++) {
                    if (g_kv_x2.slabs[s].valid) g_kv_x2.slabs[s].imp *= 0.20f;
                }
            }
            for (const auto& cd : Sr->x2_pending) {
                const size_t ck = (size_t)cd.layer * K31_E + (size_t)cd.expert;
                if (ck < Sr->x2_in_pend.size()) Sr->x2_in_pend[ck] = 0;
            }
            Sr->x2_pending.clear();
            const bool use_lm_rst = s8t_lm_active(Sr);
            if (use_lm_rst) {
                std::fill(g_s8_lm.short_sc.begin(), g_s8_lm.short_sc.end(), 0.0f);
                std::fill(g_s8_lm.pf_tail_g2.begin(), g_s8_lm.pf_tail_g2.end(), 0.0f);
                g_s8_lm.pf_mid_arq_kicked = 0;
            }
            for (size_t k = K31_E; k < Sr->x2_score.size(); k++) {
                const int32_t sl = Sr->x2_exp_slot[k];
                if (sl == -3 || sl == -4) continue;
                if (sl >= 0 && sl < Sr->x2_tot_slots && Sr->x2_slots[(size_t)sl].pinned) continue;
                float sc = Sr->x2_score[k] * 0.20f;
                if (use_lm_rst && sl >= 0 && sl < Sr->x2_cap && k < g_s8_lm.prior.size() && sc < g_s8_lm.prior[k]) {
                    sc = g_s8_lm.prior[k];
                }
                Sr->x2_score[k] = sc;
                if (k < Sr->x2_hits.size()) {
                    Sr->x2_hits[k] = (sl >= 0) ? 1u : 0u;
                }
            }
            for (size_t i = 0; i < Sr->x2_dyn_slots.size(); i++) {
                const int32_t sl = Sr->x2_dyn_slots[i];
                if (sl >= 0 && sl < Sr->x2_tot_slots && Sr->x2_slots[(size_t)sl].used && !Sr->x2_slots[(size_t)sl].pinned) {
                    const size_t k = (size_t)Sr->x2_slots[(size_t)sl].layer * K31_E + (size_t)Sr->x2_slots[(size_t)sl].expert;
                    if (k < Sr->x2_score.size()) Sr->x2_slots[(size_t)sl].priority = Sr->x2_score[k];
                }
            }
            arq_on_cold_seq_reset(m);
        }
    }

    static int env_on = -1;
    if (env_on < 0) {
        const char* v = getenv("K31_PF_KV_X2_CACHE");
        env_on = !(v && atoi(v) == 0);
    }
    if (!g_kv_x2.inited) {
        g_kv_x2.inited = 1;
        g_kv_x2.clear_all();
    }
    s8_tier_model* S = m ? m->s8 : nullptr;
    cudaStream_t eff_s = stream ? stream : (S ? S->x2_copy_s : nullptr);

    auto revoke_all_kv_virtual_slots = [&]() {
        if (!m || !S || !S->is_x1_mode || S->x2_kv_max_cap <= 0) return;
        int any_used = 0;
        for (int kv_i = 0; kv_i < S->x2_kv_max_cap; kv_i++) {
            const int32_t sid = S->x2_kv_slot_base + kv_i;
            if (sid < S->x2_tot_slots && (S->x2_slots[(size_t)sid].used || S->x2_slot_usable[(size_t)sid])) {
                any_used = 1; break;
            }
        }
        if (!any_used && !S->x2_bg_busy) return;
        (void)s8t_x1_drain_async_before_prefill(m, S, eff_s);
        (void)arq_2pass_drain_bg(m, eff_s);
        int did_unbind = 0;
        for (int kv_i = 0; kv_i < S->x2_kv_max_cap; kv_i++) {
            const int32_t sid = S->x2_kv_slot_base + kv_i;
            if (sid >= S->x2_tot_slots) break;
            if (S->x2_slots[(size_t)sid].used) {
                (void)s8t_x1_unbind_virtual_slot(m, S, sid, 0, eff_s);
                did_unbind = 1;
            }
            S->x2_slot_usable[(size_t)sid] = 0;
        }
        s8t_x1_refresh_lent_usable_cap(S);
        if (did_unbind && eff_s) cudaStreamSynchronize(eff_s);
    };

    if (!env_on || !S || !S->is_x1_mode || S->n_halves != 2 || !mlat_layers ||
        n_mla < 2 || pool_np <= 0 || page_bytes == 0 || !free_bmap || nwords <= 0) {
        revoke_all_kv_virtual_slots();
        g_kv_x2.clear_all();
        g_kv_x2.enabled = 0;
        return;
    }

    const int npg = (int)((K31_S8_X2_PAYLOAD_B + page_bytes - 1) / page_bytes);
    const int n_pairs = std::min(16, n_mla / 2);
    const int slabs_per_pair = pool_np / npg;
    if (npg <= 0 || n_pairs <= 0 || slabs_per_pair <= 0) {
        revoke_all_kv_virtual_slots();
        g_kv_x2.clear_all();
        g_kv_x2.enabled = 0;
        return;
    }

    bool geom_same = (g_kv_x2.n_pairs == n_pairs && g_kv_x2.pool_np == pool_np &&
                      g_kv_x2.page_bytes == page_bytes && g_kv_x2.npg == npg &&
                      (int)g_kv_x2.slabs.size() == n_pairs * slabs_per_pair);
    if (geom_same) {
        for (int g = 0; g < n_pairs; g++) {
            if (g_kv_x2.pair_ptrs[g][0] != mlat_layers[2 * g] ||
                g_kv_x2.pair_ptrs[g][1] != mlat_layers[2 * g + 1]) {
                geom_same = false;
                break;
            }
        }
    }
    if (!geom_same) {
        revoke_all_kv_virtual_slots();
        g_kv_x2.clear_all();
        g_kv_x2.n_pairs = n_pairs;
        g_kv_x2.pool_np = pool_np;
        g_kv_x2.page_bytes = page_bytes;
        g_kv_x2.npg = npg;
        for (int g = 0; g < n_pairs; g++) {
            g_kv_x2.pair_ptrs[g][0] = mlat_layers[2 * g];
            g_kv_x2.pair_ptrs[g][1] = mlat_layers[2 * g + 1];
        }
        g_kv_x2.slabs.clear();
        g_kv_x2.slabs.reserve((size_t)(n_pairs * slabs_per_pair));
        // Order slabs from highest physical page downward so pool.cpp lowest-first alloc_page touches them last!
        for (int k = slabs_per_pair - 1; k >= 0; k--) {
            const int pg0 = k * npg;
            for (int g = 0; g < n_pairs; g++) {
                s8t_kv_x2_slab sl;
                sl.dev_ptr[0] = (uint8_t*)mlat_layers[2 * g] + (size_t)pg0 * page_bytes;
                sl.dev_ptr[1] = (uint8_t*)mlat_layers[2 * g + 1] + (size_t)pg0 * page_bytes;
                sl.pg0 = pg0;
                sl.npg = (int16_t)npg;
                sl.usable = 0;
                sl.valid = 0;
                sl.layer = -1;
                sl.expert = -1;
                sl.imp = 0.0f;
                sl.last_ep = 0;
                g_kv_x2.slabs.push_back(sl);
            }
        }
    }

    // Drain async X2/ARQ workers first if any KV slab is losing free status or while an async KV upload is active
    bool drained_workers = false;
    int did_unbind_kv = 0;
    int n_usable = 0;
    for (size_t s = 0; s < g_kv_x2.slabs.size(); s++) {
        s8t_kv_x2_slab& sl = g_kv_x2.slabs[s];
        bool ok = (sl.pg0 >= 0 && sl.pg0 + sl.npg <= pool_np);
        for (int p = sl.pg0; ok && p < sl.pg0 + sl.npg; p++) {
            const int w = p >> 6;
            if (w >= nwords || ((free_bmap[w] >> (p & 63)) & 1ULL) == 0ULL) ok = false;
        }
        const int32_t vsid = (S->x2_kv_max_cap > 0 && (int)s < S->x2_kv_max_cap) ? (S->x2_kv_slot_base + (int)s) : -1;
        if (!ok) {
            if (vsid >= 0 && vsid < S->x2_tot_slots && (S->x2_slots[(size_t)vsid].used || S->x2_bg_busy)) {
                if (!drained_workers) {
                    (void)s8t_x1_drain_async_before_prefill(m, S, eff_s);
                    (void)arq_2pass_drain_bg(m, eff_s);
                    drained_workers = true;
                }
                if (S->x2_slots[(size_t)vsid].used) {
                    (void)s8t_x1_unbind_virtual_slot(m, S, vsid, 0, eff_s);
                    did_unbind_kv = 1;
                }
            }
            if (vsid >= 0 && vsid < S->x2_tot_slots) S->x2_slot_usable[(size_t)vsid] = 0;
            if (sl.valid) s8t_kv_x2_drop_slot((int)s);
            sl.usable = 0;
        } else {
            sl.usable = 1;
            n_usable++;
            if (vsid >= 0 && vsid < S->x2_tot_slots) {
                S->x2_slot_usable[(size_t)vsid] = 1;
            }
        }
    }
    s8t_x1_refresh_lent_usable_cap(S);
    if (did_unbind_kv && eff_s) cudaStreamSynchronize(eff_s);
    g_kv_x2.n_usable = n_usable;
    g_kv_x2.enabled = (n_usable > 0) ? 1 : 0;

    s8t_init_kl_budget(S);
    double w_sum = 0.0;
    float w_layer[K31_LAYERS] = {};
    for (int L = 1; L < K31_LAYERS; L++) {
        g_kv_x2.layer_quota[L] = 0;
        if (!S->layers[L]) continue;
        const float w = g_kl_bgt.enabled ? std::max(0.25f, g_kl_bgt.cap_mult[L]) : 1.0f;
        w_layer[L] = w;
        w_sum += (double)w;
    }
    if (n_usable > 0 && w_sum > 0.0) {
        int assigned = 0;
        struct lrem { int L; double frac; };
        lrem rems[K31_LAYERS];
        int n_rems = 0;
        for (int L = 1; L < K31_LAYERS; L++) {
            if (w_layer[L] <= 0.0f) continue;
            const double exact = (double)n_usable * (double)w_layer[L] / w_sum;
            const int q = (int)exact;
            g_kv_x2.layer_quota[L] = q;
            assigned += q;
            rems[n_rems++] = {L, exact - (double)q};
        }
        std::sort(rems, rems + n_rems, [](const lrem& a, const lrem& b) {
            return (a.frac != b.frac) ? (a.frac > b.frac) : (a.L < b.L);
        });
        for (int i = 0; i < n_rems && assigned < n_usable; i++, assigned++) {
            g_kv_x2.layer_quota[rems[i].L]++;
        }
    }
    // Trim any layer whose quota shrank (skipping currently decode-bound slabs so moe_dev stays 100% valid!)
    for (int L = 1; L < K31_LAYERS; L++) {
        auto& lvec = g_kv_x2.lslabs[L];
        while ((int)lvec.size() > g_kv_x2.layer_quota[L]) {
            int vic_sid = -1;
            float vic_imp = 1e30f;
            for (size_t i = 0; i < lvec.size(); i++) {
                const int cand_sid = (int)lvec[i];
                if (S->x2_kv_max_cap > 0 && cand_sid < S->x2_kv_max_cap &&
                    S->x2_slots[(size_t)(S->x2_kv_slot_base + cand_sid)].used) continue;
                const s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)cand_sid];
                if (vic_sid < 0 || sl.imp < vic_imp) {
                    vic_sid = cand_sid;
                    vic_imp = sl.imp;
                }
            }
            if (vic_sid < 0) break;
            s8t_kv_x2_drop_slot(vic_sid);
        }
    }
    if (!g_kv_x2.logged && n_usable > 0 && S->rank == 0) {
        g_kv_x2.logged = 1;
        fprintf(stderr, "[rank 0] s8_tier_x1: Free-KV X2 payload cache active (%d dual-half slots across %d MLA pairs, %d pages/half, 0.0 MB extra VRAM)\n",
                n_usable, n_pairs, npg);
    }
}

static int s8t_pf_reap_spec(s8_tier_model* S, int want_L, int16_t* out_ready_slot) {
    if (out_ready_slot) {
        for (int e = 0; e < K31_E; e++) out_ready_slot[e] = -1;
    }
    if (!g_pf_spec.inflight) return K31_OK;
    g_pf_spec.inflight = 0;
    if (!S) {
        g_pf_spec.layer = -1;
        g_pf_spec.n_cand = 0;
        return K31_OK;
    }
    const double t_w0 = s8t_now_ms();
    const int prc = s8t_io_pool_preempt_and_wait(&S->io);
    g_pf_hist.cur_io_wait_ms += (s8t_now_ms() - t_w0);
    if (prc != K31_OK) {
        g_pf_spec.layer = -1;
        g_pf_spec.n_cand = 0;
        return K31_ERR_ARG;
    }
    S->x1_pf_io_ms += (s8t_now_ms() - g_pf_spec.t_io0);

    const int Ls = g_pf_spec.layer;
    const bool need_fadv = (Ls >= 1 && Ls < K31_LAYERS && S->layers[Ls] &&
        (!S->layers[Ls]->x2_o_direct || (S->n_halves == 2 && S->layers_h1[Ls] && !S->layers_h1[Ls]->x2_o_direct)));
    uint64_t done_recs = 0;
    for (size_t j = 0; j < g_pf_spec.jobs.size(); j++) {
        if (j < S->io.job_ok.size() && S->io.job_ok[j]) {
            done_recs++;
            if (need_fadv) {
                const auto& jb = g_pf_spec.jobs[j];
                posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
            }
        }
    }
    __sync_synchronize();
    S->x1_pf_fetched_recs += done_recs;
    S->x2_stat_bytes_read += done_recs * (uint64_t)K31_S8_X2_RECORD_B;
    if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += done_recs;

    if (out_ready_slot && Ls == want_L) {
        for (int c = 0; c < g_pf_spec.n_cand; c++) {
            const int j0 = g_pf_spec.job_idx[c][0];
            const int j1 = g_pf_spec.job_idx[c][1];
            const bool ok0 = (j0 >= 0 && (size_t)j0 < S->io.job_ok.size() && S->io.job_ok[(size_t)j0]);
            const bool ok1 = (S->n_halves < 2) || (j1 >= 0 && (size_t)j1 < S->io.job_ok.size() && S->io.job_ok[(size_t)j1]);
            if (ok0 && ok1) {
                const int e = g_pf_spec.cand_e[c];
                if ((unsigned)e < (unsigned)K31_E) {
                    out_ready_slot[e] = (int16_t)g_pf_spec.cand_slot[c];
                    g_pf_hist.cur_spec_ready++;
                }
            }
        }
    }
    g_pf_spec.layer = -1;
    g_pf_spec.n_cand = 0;
    return K31_OK;
}

static void s8t_pf_kick_spec_next(s8_tier_model* S, int Ln) {
    if (!S || !S->is_x1_mode || Ln < 1 || Ln >= K31_LAYERS || S->x1_pf_cap < 64) return;
    if (g_pf_exact.io_inflight || g_pf_spec.inflight || (S->x2_async_mode && S->x2_bg_busy)) return;

    static int spec_cap = -1;
    static int spec_cold_cap = -1;
    static int pf_full_crc = -1;
    if (spec_cap < 0) {
        const char* v = getenv("K31_PF_SPEC_X2");
        spec_cap = (v && *v) ? std::max(0, atoi(v)) : 32;
    }
    if (spec_cold_cap < 0) {
        const char* v = getenv("K31_PF_SPEC_COLD");
        spec_cold_cap = (v && *v) ? std::max(0, atoi(v)) : 12;
    }
    if (pf_full_crc < 0) {
        const char* ce = getenv("K31_S8_X1_PREFILL_CRC");
        pf_full_crc = (ce && *ce) ? (atoi(ce) != 0) : 0;
    }
    if (spec_cap <= 0) return;

    const int base_pf_cap = (g_rt_pf_cap >= 0) ? g_rt_pf_cap : S->cfg.x1_prefill_x2;
    if (base_pf_cap <= 0) return;
    s8_layer_tier* T0 = S->layers[Ln];
    if (!T0 || T0->x2_fd < 0 || (S->n_halves == 2 && (!S->layers_h1[Ln] || S->layers_h1[Ln]->x2_fd < 0))) return;

    const int bank = Ln & 1;
    const int bank_cap = S->x1_pf_cap / 2;
    const int bank_off = bank * bank_cap;
    const int ws_cap = (s8t_lm_active(S) && g_s8_lm.pf_keep_ws_cap > 0) ? std::min(bank_cap, g_s8_lm.pf_keep_ws_cap) : bank_cap;
    const int max_want = std::min(spec_cap, std::min(ws_cap, base_pf_cap));
    if (max_want <= 0) return;

    int n_cand = 0;
    if (g_pf_hist.has_prev[Ln]) {
        const int pn = g_pf_hist.prev_n[Ln];
        for (int i = 0; i < pn && n_cand < max_want; i++) {
            const int e = g_pf_hist.prev_cands[Ln][i];
            if ((unsigned)e >= (unsigned)T0->n_experts) continue;
            const size_t k = (size_t)Ln * K31_E + (size_t)e;
            if (S->x2_resident[k] || S->x2_exp_slot[k] != -1) continue;
            if (s8_tier_is_x1_unavailable(S, Ln, e)) continue;
            if (s8t_kv_x2_lookup(Ln, e) >= 0) continue;
            g_pf_spec.cand_e[n_cand] = e;
            g_pf_spec.cand_slot[n_cand] = bank_off + n_cand;
            n_cand++;
        }
    } else if (spec_cold_cap > 0 && S->x2_pf_epoch > 0) {
        const int want_cold = std::min(spec_cold_cap, max_want);
        struct sc_pair { int e; float sc; };
        sc_pair top[K31_E];
        int n_top = 0;
        for (int e = 0; e < T0->n_experts; e++) {
            const size_t k = (size_t)Ln * K31_E + (size_t)e;
            if (S->x2_resident[k] || S->x2_exp_slot[k] != -1) continue;
            if (s8_tier_is_x1_unavailable(S, Ln, e)) continue;
            if (s8t_kv_x2_lookup(Ln, e) >= 0) continue;
            const float sc = S->x2_score[k];
            if (sc > 0.25f) top[n_top++] = {e, sc};
        }
        if (n_top > want_cold) {
            std::partial_sort(top, top + want_cold, top + n_top, [](const sc_pair& a, const sc_pair& b) {
                return (a.sc != b.sc) ? (a.sc > b.sc) : (a.e < b.e);
            });
            n_top = want_cold;
        }
        for (int i = 0; i < n_top; i++) {
            g_pf_spec.cand_e[n_cand] = top[i].e;
            g_pf_spec.cand_slot[n_cand] = bank_off + n_cand;
            n_cand++;
        }
    }
    if (n_cand <= 0) return;

    if (g_pf_banks.sync_bank(bank) != 0) return;
    tp2_pfc_invalidate(S);

    s8_layer_tier* TH[2] = {T0, S->layers_h1[Ln]};
    g_pf_spec.jobs.clear();
    g_pf_spec.jobs.reserve((size_t)n_cand * (size_t)S->n_halves);
    // Keep (Half 0, Half 1) paired in descending importance order so 16 threads always complete both halves of top-importance experts first!
    for (int c = 0; c < n_cand; c++) {
        const int e = g_pf_spec.cand_e[c];
        const int sl = g_pf_spec.cand_slot[c];
        g_pf_spec.job_idx[c][0] = -1;
        g_pf_spec.job_idx[c][1] = -1;
        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* Th = TH[h];
            s8_io_verify_job jb;
            jb.fd = Th->x2_fd;
            jb.file_off = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
            jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)sl) * K31_S8_X2_RECORD_B;
            jb.nbytes = K31_S8_X2_RECORD_B;
            jb.expect_L = Ln;
            jb.expect_e = e;
            jb.expect_s = Th->slice;
            jb.verify_crc = S->cfg.verify_runtime_crc ? (pf_full_crc ? 1 : 2) : 0;
            jb.base_bits = 2;
            g_pf_spec.job_idx[c][h] = (int)g_pf_spec.jobs.size();
            g_pf_spec.jobs.push_back(jb);
        }
    }

    g_pf_spec.t_io0 = s8t_now_ms();
    if (s8t_io_pool_submit(&S->io, g_pf_spec.jobs.data(), (int)g_pf_spec.jobs.size()) == K31_OK) {
        g_pf_spec.inflight = 1;
        g_pf_spec.layer = Ln;
        g_pf_spec.bank = bank;
        g_pf_spec.n_cand = n_cand;
        g_pf_hist.cur_spec_issued += n_cand;
    }
}

static void s8t_pf_stream_free(void) {
    if (g_pf_d2h.ev) { cudaEventDestroy(g_pf_d2h.ev); g_pf_d2h.ev = nullptr; }
    if (g_pf_d2h.s)  { cudaStreamDestroy(g_pf_d2h.s); g_pf_d2h.s = nullptr; }
    g_pf_d2h.pending_L = -1;
    for (int b = 0; b < 2; b++) {
        if (g_pf_banks.ev[b]) { cudaEventDestroy(g_pf_banks.ev[b]); g_pf_banks.ev[b] = nullptr; }
        g_pf_banks.ev_valid[b] = 0;
    }
    for (int L = 0; L < K31_LAYERS; L++) {
        if (g_pf_hist.ev_p1[L]) { cudaEventDestroy(g_pf_hist.ev_p1[L]); g_pf_hist.ev_p1[L] = nullptr; }
        if (g_pf_hist.ev_p2[L]) { cudaEventDestroy(g_pf_hist.ev_p2[L]); g_pf_hist.ev_p2[L] = nullptr; }
        g_pf_hist.ev_rec[L] = 0;
    }
    g_pf_hist.clear_seq();
    g_kv_x2.clear_all();
    g_kv_x2.slabs.clear();
    g_kv_x2.enabled = 0;
    g_kv_x2.logged = 0;
}

static int s8t_pf_exact_join(s8_tier_model* S, int L_hint) {
    if (!g_pf_exact.io_inflight) return K31_OK;
    g_pf_exact.io_inflight = 0;
    if (!S) return K31_OK;
    const double t_w0 = s8t_now_ms();
    if (s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;
    const double dt_w = s8t_now_ms() - t_w0;
    g_pf_hist.cur_io_wait_ms += dt_w;
    S->x1_pf_io_ms += (s8t_now_ms() - g_pf_exact.t_io0);
    if (L_hint >= 1 && L_hint < K31_LAYERS && S->layers[L_hint]) {
        s8_layer_tier* T0 = S->layers[L_hint];
        if (!T0->x2_o_direct || (S->n_halves == 2 && S->layers_h1[L_hint] && !S->layers_h1[L_hint]->x2_o_direct)) {
            for (const auto& jb : S->x1_pf_jobs) {
                posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
            }
        }
    }
    __sync_synchronize();
    const uint64_t nj = (uint64_t)S->x1_pf_jobs.size();
    S->x1_pf_fetched_recs += nj;
    S->x2_stat_bytes_read += nj * (uint64_t)K31_S8_X2_RECORD_B;
    if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += nj;
    return K31_OK;
}

int s8_tier_x1_prefill_router_d2h_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw,
                                        int M, cudaStream_t stream) {
    if (!m || !d_ridx || !d_rw || M <= 16 || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_tier_model* S = m->s8;
    if (!S || !S->is_x1_mode || S->x1_pf_cap <= 0) return K31_OK;
    if (M > S->x1_pf_max_M) {
        if (S->h_x1_pf_ridx) { cudaFreeHost(S->h_x1_pf_ridx); S->h_x1_pf_ridx = nullptr; }
        if (S->h_x1_pf_rw)   { cudaFreeHost(S->h_x1_pf_rw);   S->h_x1_pf_rw   = nullptr; }
        const size_t elems = (size_t)M * K31_TOPK;
        if (cudaHostAlloc((void**)&S->h_x1_pf_ridx, elems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_x1_pf_rw,   elems * sizeof(float),   cudaHostAllocDefault) != cudaSuccess) {
            S->x1_pf_max_M = 0;
            return K31_ERR_CUDA;
        }
        S->x1_pf_max_M = M;
    }
    if (!g_pf_d2h.s && cudaStreamCreateWithFlags(&g_pf_d2h.s, cudaStreamNonBlocking) != cudaSuccess) return K31_ERR_CUDA;
    if (!g_pf_d2h.ev && cudaEventCreateWithFlags(&g_pf_d2h.ev, cudaEventDisableTiming) != cudaSuccess) return K31_ERR_CUDA;

    const size_t P = (size_t)M * K31_TOPK;
    K31_CUDA(cudaEventRecord(g_pf_d2h.ev, stream));
    K31_CUDA(cudaStreamWaitEvent(g_pf_d2h.s, g_pf_d2h.ev, 0));
    K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_ridx, d_ridx, P * sizeof(int32_t), cudaMemcpyDeviceToHost, g_pf_d2h.s));
    K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_rw,   d_rw,   P * sizeof(float),   cudaMemcpyDeviceToHost, g_pf_d2h.s));
    g_pf_d2h.pending_L = L;
    g_pf_d2h.pending_M = M;
    return K31_OK;
}

int s8_tier_x1_pf_active(k31_model* m, int refresh, cudaStream_t stream) {
    if (!m || !m->s8) return 0;
    s8_tier_model* S = m->s8;
    if (!S->is_x1_mode || S->x1_pf_cap <= 0) return 0;
    if (refresh) {
        (void)s8t_pf_exact_join(S, 1);
        if (g_pf_spec.inflight && g_pf_spec.layer != 1) {
            (void)s8t_pf_reap_spec(S, -1, nullptr);
        }
        g_pf_exact.ready_layer = -1;
        if (!g_rt_pf_epoch_seen) {
            s8t_x1_refresh_pf_rt(S);
            g_rt_pf_epoch_seen = 1;
        }
        if (!(g_pf_spec.inflight && g_pf_spec.layer == 1)) {
            (void)s8t_x1_drain_async_before_prefill(m, S, stream);
        }
    }
    const int base_pf_cap = (g_rt_pf_cap >= 0) ? g_rt_pf_cap : S->cfg.x1_prefill_x2;
    int need_arena_guard = 0;
    for (int L = 1; L < K31_LAYERS && !need_arena_guard; L++) {
        if (S->layers[L]) {
            for (int e = 0; e < K31_E; e++) {
                if (s8_tier_is_x1_unavailable(S, L, e)) { need_arena_guard = 1; break; }
            }
        }
    }
    if (base_pf_cap <= 0 && !need_arena_guard) return 0;
    s8_layer_tier* T0 = S->layers[1];
    if (!T0 || T0->x2_fd < 0 || (S->n_halves == 2 && (!S->layers_h1[1] || S->layers_h1[1]->x2_fd < 0))) return 0;
    return base_pf_cap > 40 ? 2 : 1;
}

// Exact Early-Router NVMe Prefetch:
// Computes exact 0-waste cold 2-bit expert fetch list right after router AllGather + top-k (BEFORE lat_down, AllGather(lat_r),
// moe_shared, ReduceScatter, and Pass-1 MoE) and immediately kicks off 10-thread LBA-sorted O_DIRECT reads!
int s8_tier_x1_prefill_exact_begin(k31_model* m, int L, const int32_t* d_ridx, const float* d_rw,
                                   int M, cudaStream_t stream) {
    if (!m || !d_ridx || !d_rw || M <= 0 || L < 1 || L >= K31_LAYERS) return K31_ERR_ARG;
    s8_tier_model* S = m->s8;
    if (S && g_pf_exact.io_inflight) {
        int jrc = s8t_pf_exact_join(S, g_pf_exact.ready_layer);
        g_pf_exact.ready_layer = -1;
        if (jrc != K31_OK) return jrc;
    }
    g_pf_exact.ready_layer = -1;
    g_pf_exact.n_fetch = 0;
    g_pf_exact.bank_used = -1;

    if (!S || !S->is_x1_mode || S->x1_pf_cap <= 0 || M <= 16) {
        if (S && g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        return K31_OK;
    }
    if (L == 1 && !g_rt_pf_epoch_seen) {
        s8t_x1_refresh_pf_rt(S);
    }
    if (L == 1) g_rt_pf_epoch_seen = 0;
    const int rt_pf_cap = g_rt_pf_cap;
    const float rt_pf_cov = g_rt_pf_cov;
    const float rt_pf_min_imp = g_rt_pf_min_imp;
    const int base_pf_cap = (rt_pf_cap >= 0) ? rt_pf_cap : S->cfg.x1_prefill_x2;
    int layer_has_unavail = 0;
    for (int e = 0; e < K31_E; e++) {
        if (s8_tier_is_x1_unavailable(S, L, e)) { layer_has_unavail = 1; break; }
    }
    if (base_pf_cap <= 0 && !layer_has_unavail) {
        if (g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        g_pf_exact.ready_layer = L;
        g_pf_exact.ready_M = M;
        return K31_OK;
    }
    s8_layer_tier* T0 = S->layers[L];
    if (!T0 || T0->x2_fd < 0 || (S->n_halves == 2 && (!S->layers_h1[L] || S->layers_h1[L]->x2_fd < 0))) {
        if (g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        g_pf_exact.ready_layer = L;
        g_pf_exact.ready_M = M;
        return K31_OK;
    }

    if (S->x2_pf_lent_enabled || (s8t_lm_active(S) && g_s8_lm.pf_keep_ws_cap > 0 && (layer_has_unavail || s8_tier_2pass_is_active() || base_pf_cap > 76))) {
        if (g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        const int want_ws = (!layer_has_unavail && !s8_tier_2pass_is_active() && s8t_lm_active(S) && base_pf_cap <= 76) ? 88 : 0;
        int rrc = s8t_x1_revoke_pf_lending_ex(m, S, want_ws, stream);
        if (rrc != K31_OK) return rrc;
    }
    if (S->x2_async_mode && S->x2_bg_busy) {
        if (g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        int drc = s8t_x1_drain_async_before_prefill(m, S, stream);
        if (drc != K31_OK) return drc;
    }
    if (L == 1) {
        const bool use_lm_ex = s8t_lm_active(S);
        const bool has_short_ex = (use_lm_ex && g_s8_lm.short_sc.size() == S->x2_score.size());
        S->x2_pf_epoch++;
        S->x2_stat_steps++;
        for (size_t i = 0; i < S->x2_score.size(); i++) {
            const int32_t sl = S->x2_exp_slot[i];
            if (sl == -3) continue;
            float sc = S->x2_score[i] * 0.90f;
            if (has_short_ex && g_s8_lm.short_sc[i] > 0.0f) {
                const float ps = g_s8_lm.short_sc[i];
                sc = std::max(0.0f, sc - 0.65f * ps);
                g_s8_lm.short_sc[i] = ps * 0.25f;
            }
            if (use_lm_ex && sl >= 0 && sl < S->x2_cap && i < g_s8_lm.prior.size() && sc < g_s8_lm.prior[i]) {
                sc = g_s8_lm.prior[i];
            }
            S->x2_score[i] = sc;
        }
        for (size_t i = 0; i < S->x2_dyn_slots.size(); i++) {
            const int32_t sl = S->x2_dyn_slots[i];
            if (S->x2_slots[(size_t)sl].used) {
                const size_t k = (size_t)S->x2_slots[(size_t)sl].layer * K31_E + (size_t)S->x2_slots[(size_t)sl].expert;
                S->x2_slots[(size_t)sl].priority = S->x2_score[k];
            }
        }
        if (use_lm_ex) {
            for (size_t k = 0; k < g_s8_lm.pf_tail_g2.size(); k++) g_s8_lm.pf_tail_g2[k] *= 0.35f;
            g_s8_lm.pf_mid_arq_kicked = 0;
            arq_on_new_turn_decay(m);
        }
    }

    if (M > S->x1_pf_max_M) {
        if (S->h_x1_pf_ridx) { cudaFreeHost(S->h_x1_pf_ridx); S->h_x1_pf_ridx = nullptr; }
        if (S->h_x1_pf_rw)   { cudaFreeHost(S->h_x1_pf_rw);   S->h_x1_pf_rw   = nullptr; }
        const size_t elems = (size_t)M * K31_TOPK;
        if (cudaHostAlloc((void**)&S->h_x1_pf_ridx, elems * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**)&S->h_x1_pf_rw,   elems * sizeof(float),   cudaHostAllocDefault) != cudaSuccess) {
            S->x1_pf_max_M = 0;
            return K31_ERR_CUDA;
        }
        S->x1_pf_max_M = M;
    }

    const int P = M * K31_TOPK;
    if (g_pf_d2h.pending_L == L && g_pf_d2h.pending_M == M && g_pf_d2h.s) {
        g_pf_d2h.pending_L = -1;
        K31_CUDA(cudaStreamSynchronize(g_pf_d2h.s));
    } else {
        g_pf_d2h.pending_L = -1;
        K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_rw,   d_rw,   (size_t)P * sizeof(float),   cudaMemcpyDeviceToHost, stream));
        K31_CUDA(cudaStreamSynchronize(stream));
    }

    float rw2[K31_E];
    float tail32_rw2[K31_E];
    float rw1[K31_E];
    uint32_t cnt[K31_E];
    uint8_t tail_hit[K31_E];
    memset(rw2, 0, sizeof(rw2));
    memset(tail32_rw2, 0, sizeof(tail32_rw2));
    memset(rw1, 0, sizeof(rw1));
    memset(cnt, 0, sizeof(cnt));
    memset(tail_hit, 0, sizeof(tail_hit));
    const int tail_p0 = std::max(0, M - 8) * K31_TOPK;
    const int tail32_m = std::min(M, 32);
    const int tail32_p0 = std::max(0, M - tail32_m) * K31_TOPK;
    int tot_valid_pairs = 0;
    for (int p = 0; p < P; p++) {
        const int e = S->h_x1_pf_ridx[p];
        if ((unsigned)e < (unsigned)T0->n_experts) {
            const float w = S->h_x1_pf_rw[p];
            const float w2 = w * w;
            rw2[e] += w2;
            rw1[e] += w;
            cnt[e]++;
            tot_valid_pairs++;
            if (p >= tail32_p0) tail32_rw2[e] += w2;
            if (p >= tail_p0) tail_hit[e] = 1;
        }
    }
    if (s8t_lm_active(S) && g_s8_lm.pf_tail_g2.size() >= (size_t)(L + 1) * (size_t)K31_E) {
        const float inv_m = 1.0f / (float)std::max(1, M);
        const float inv_t32 = 1.0f / (float)std::max(1, tail32_m);
        for (int e = 0; e < T0->n_experts; e++) {
            if (!cnt[e]) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const float mix_g2 = 0.35f * (rw2[e] * inv_m) + 0.65f * (tail32_rw2[e] * inv_t32);
            if (mix_g2 > g_s8_lm.pf_tail_g2[k]) g_s8_lm.pf_tail_g2[k] = mix_g2;
        }
        // Overlap mid-prefill ARQ 3/4-bit background upload in 2 waves while remaining MoE layers execute on GPU!
        if (!s8_tier_2pass_is_active()) {
            if (M >= 1024 && L == 31 && g_s8_lm.pf_mid_arq_kicked == 0) {
                g_s8_lm.pf_mid_arq_kicked = 31;
                arq_boost_from_prefill_g2(m, g_s8_lm.pf_tail_g2.data(), nullptr, 1, 31);
                int dummy_arq_ch = 0;
                (void)arq_pre_step_harvest_and_kick(m, stream, &dummy_arq_ch);
            } else if (L == 62 && g_s8_lm.pf_mid_arq_kicked < 62) {
                const int l0_mid = (g_s8_lm.pf_mid_arq_kicked > 0) ? (g_s8_lm.pf_mid_arq_kicked + 1) : 1;
                g_s8_lm.pf_mid_arq_kicked = 62;
                arq_boost_from_prefill_g2(m, g_s8_lm.pf_tail_g2.data(), nullptr, l0_mid, 62);
                int dummy_arq_ch = 0;
                (void)arq_pre_step_harvest_and_kick(m, stream, &dummy_arq_ch);
            }
        }
    }
    int n_routed_exp = 0;
    for (int e = 0; e < T0->n_experts; e++) {
        g_pf_exact.cnt[e] = (uint16_t)std::min<uint32_t>(cnt[e], 65535u);
        if (cnt[e]) n_routed_exp++;
    }

    s8t_init_kl_budget(S);
    const float norm_m = 32.0f / (float)std::max(16, M);
    int16_t spec_ready_slot[K31_E];
    int spec_reaped = 0;
    for (int e = 0; e < K31_E; e++) spec_ready_slot[e] = -1;

    uint32_t mand_cnt[K31_E];
    memset(mand_cnt, 0, sizeof(mand_cnt));
    if (layer_has_unavail) {
        if (g_pf_spec.inflight) {
            if (s8t_pf_reap_spec(S, L, spec_ready_slot) != K31_OK) return K31_ERR_ARG;
            spec_reaped = 1;
        }
        for (int e = 0; e < T0->n_experts; e++) {
            if (!cnt[e] || !s8_tier_is_x1_unavailable(S, L, e)) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const float wh = (g_kl_bgt.enabled && k < g_kl_bgt.kl_w.size())
                ? g_kl_bgt.kl_w[k]
                : ((k < S->x2_w_hit.size()) ? S->x2_w_hit[k] : 1.0f);
            if (tail_hit[e] || rw2[e] * wh >= 0.008f || rw1[e] >= 0.14f) mand_cnt[e] = 1;
        }
        int prc = s8t_tp2_prepare_prefill_layer(m, L, mand_cnt, S->x1_pf_cap, stream);
        if (prc != K31_OK) return prc;
    }

    double tot_imp = 0.0, cov_imp = 0.0;
    struct pf_cand { int e; float imp; int mand; };
    pf_cand cands[K31_E];
    int n_cands = 0, n_mand = 0;

    for (int e = 0; e < T0->n_experts; e++) {
        if (!cnt[e]) continue;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        const float wh = (g_kl_bgt.enabled && k < g_kl_bgt.kl_w.size())
            ? g_kl_bgt.kl_w[k]
            : ((k < S->x2_w_hit.size()) ? S->x2_w_hit[k] : 1.0f);
        const float imp = rw2[e] * wh;
        tot_imp += (double)imp;
        const int32_t sl = S->x2_exp_slot[k];
        if (sl != -3) {
            S->x2_score[k] += wh * std::min(12.0f, 0.75f + rw1[e] * norm_m);
        }
        if (S->x2_resident[k]) {
            if (g_kv_x2.enabled) {
                if (sl >= S->x2_kv_slot_base && (size_t)(sl - S->x2_kv_slot_base) < g_kv_x2.slabs.size()) {
                    const int kv_idx = sl - S->x2_kv_slot_base;
                    s8t_kv_x2_slab& ksl = g_kv_x2.slabs[(size_t)kv_idx];
                    if (!ksl.valid || ksl.layer != L || ksl.expert != e) {
                        s8t_kv_x2_note_decode_bind(kv_idx, L, e, S->x2_score[k], S->x2_pf_epoch);
                    }
                    ksl.imp = std::max(ksl.imp, std::min(0.25f, imp));
                    ksl.last_ep = S->x2_pf_epoch;
                } else {
                    s8t_kv_x2_drop(L, e);
                }
            }
            cov_imp += (double)imp;
            if (sl >= 0) {
                S->x2_slots[(size_t)sl].priority = S->x2_score[k];
                S->x2_slots[(size_t)sl].last_step = S->x2_stat_steps;
                S->x2_slots[(size_t)sl].last_pf_epoch = S->x2_pf_epoch;
            }
        } else if (sl == -1) {
            const int mand = (mand_cnt[e] && s8_tier_is_x1_unavailable(S, L, e)) ? 1 : 0;
            if (mand) n_mand++;
            cands[n_cands++] = {e, imp, mand};
        }
    }

    g_pf_exact.ready_layer = L;
    g_pf_exact.ready_M = M;
    const float lmult = g_kl_bgt.enabled ? g_kl_bgt.cap_mult[L] : 1.0f;
    if (lmult <= 0.0f && n_mand == 0) return K31_OK;
    float base_cov_frac = (rt_pf_cov > 0.0f) ? rt_pf_cov : S->cfg.x1_prefill_cov;
    if (g_kl_bgt.enabled) {
        if (lmult < 0.80f)      base_cov_frac = std::max(0.55f, base_cov_frac - 0.06f * (0.80f - lmult));
        else if (lmult > 1.00f) base_cov_frac = std::min(0.985f, base_cov_frac + 0.03f * (lmult - 1.00f));
    }
    const double want_cov = (double)base_cov_frac * tot_imp;
    if (n_cands == 0 || ((tot_imp <= 0.0 || cov_imp >= want_cov) && n_mand == 0)) {
        if (!spec_reaped && g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        return K31_OK;
    }

    std::sort(cands, cands + n_cands, [](const pf_cand& a, const pf_cand& b) {
        if (a.mand != b.mand) return a.mand > b.mand;
        return (a.imp != b.imp) ? (a.imp > b.imp) : (a.e < b.e);
    });

    static float min_imp = -1.0f;
    if (min_imp < 0.0f) {
        const char* me = getenv("K31_S8_X1_PREFILL_MIN_IMP");
        min_imp = (me && *me) ? std::max(0.0f, (float)atof(me)) : 0.006f;
    }
    static int pf_full_crc = -1;
    if (pf_full_crc < 0) {
        const char* ce = getenv("K31_S8_X1_PREFILL_CRC");
        pf_full_crc = (ce && *ce) ? (atoi(ce) != 0) : 0;
    }
    static int adapt_m = -1;
    if (adapt_m < 0) {
        const char* ae = getenv("K31_S8_X1_PREFILL_ADAPT");
        adapt_m = (ae && *ae) ? atoi(ae) : 1;
    }
    static int adapt_short_floor = -1;
    if (adapt_short_floor < 0) {
        const char* fe = getenv("K31_S8_X1_PREFILL_SHORT_FLOOR");
        adapt_short_floor = (fe && *fe) ? std::max(16, atoi(fe)) : 40;
    }
    float use_min_imp = (rt_pf_min_imp >= 0.0f) ? rt_pf_min_imp : min_imp;
    if (g_kl_bgt.enabled && lmult > 0.0f) {
        use_min_imp /= std::max(0.35f, std::min(1.25f, lmult));
    }
    const int bank_cap = S->x1_pf_cap / 2;
    const int ws_bank_cap = (s8t_lm_active(S) && g_s8_lm.pf_keep_ws_cap > 0) ? std::min(bank_cap, g_s8_lm.pf_keep_ws_cap) : bank_cap;
    const int max_ws_cap = (s8t_lm_active(S) && g_s8_lm.pf_keep_ws_cap > 0) ? g_s8_lm.pf_keep_ws_cap : S->x1_pf_cap;
    const int pf_floor = (M <= 384) ? adapt_short_floor : 24;
    int eff_cap = (base_pf_cap <= 0) ? 0 : (adapt_m
        ? std::min(base_pf_cap, std::max(std::min(base_pf_cap, pf_floor), (M * base_pf_cap + 511) / 512))
        : base_pf_cap);
    if (eff_cap > 0 && g_s8_dyn.dyn_on && M >= 1024 && g_s8_dyn.cur_kv_pos >= 65536 && ws_bank_cap > eff_cap) {
        const float ctx_mult = 1.0f + std::min(0.35f, (float)(g_s8_dyn.cur_kv_pos - 65536) / 262144.0f);
        eff_cap = std::min(ws_bank_cap, (int)lroundf((float)eff_cap * ctx_mult));
    }
    if (eff_cap > 0 && g_kl_bgt.enabled) {
        eff_cap = std::min(S->x1_pf_cap, std::max(4, (int)lroundf((float)eff_cap * lmult)));
    }
    eff_cap = std::min(max_ws_cap, std::max(eff_cap, n_mand));

    if (!spec_reaped && g_pf_spec.inflight) {
        if (s8t_pf_reap_spec(S, L, spec_ready_slot) != K31_OK) return K31_ERR_ARG;
        spec_reaped = 1;
    }

    int n_fetch = 0;
    int bank_used_cnt = 0;
    for (int ci = 0; ci < n_cands; ci++) {
        const pf_cand c = cands[ci];
        if (!c.mand) {
            if (cov_imp >= want_cov || c.imp < use_min_imp) break;
        }
        const bool is_kv_hit = (s8t_kv_x2_lookup(L, c.e) >= 0);
        if (!c.mand && !is_kv_hit && bank_used_cnt >= eff_cap) continue;
        cands[n_fetch++] = c;
        cov_imp += (double)c.imp;
        if (!is_kv_hit) bank_used_cnt++;
    }
    g_pf_hist.chunk_layers++;
    if (n_fetch <= 0) {
        g_pf_hist.prev_n[L] = 0;
        memset(g_pf_hist.prev_mask[L], 0, sizeof(g_pf_hist.prev_mask[L]));
        g_pf_hist.has_prev[L] = 1;
        return K31_OK;
    }

    // P0: Measure exact inter-chunk X2 selection overlap and save importance-ordered list for next chunk's Plan A!
    uint64_t cur_mask[14] = {};
    for (int i = 0; i < n_fetch; i++) {
        const int e = cands[i].e;
        if ((unsigned)e < (unsigned)K31_E) cur_mask[e >> 6] |= (1ULL << (e & 63));
    }
    if (g_pf_hist.has_prev[L]) {
        g_pf_hist.cur_prev_has += n_fetch;
        for (int w = 0; w < 14; w++) {
            g_pf_hist.cur_prev_ov += __builtin_popcountll(cur_mask[w] & g_pf_hist.prev_mask[L][w]);
        }
    }
    memcpy(g_pf_hist.prev_mask[L], cur_mask, sizeof(cur_mask));
    for (int i = 0; i < n_fetch; i++) g_pf_hist.prev_cands[L][i] = (int16_t)cands[i].e;
    g_pf_hist.prev_n[L] = (int16_t)n_fetch;
    g_pf_hist.has_prev[L] = 1;
    g_pf_hist.cur_sel += n_fetch;

    const bool use_2bank = (S->x1_pf_cap >= 64 && bank_used_cnt <= ws_bank_cap);
    const int bank = use_2bank ? (L & 1) : 2;
    const int slot_base = use_2bank ? (bank * bank_cap) : 0;
    const int slot_lim  = use_2bank ? (slot_base + ws_bank_cap) : S->x1_pf_cap;
    if (bank == 2) {
        if (g_pf_banks.sync_bank(0) != 0 || g_pf_banks.sync_bank(1) != 0) return K31_ERR_CUDA;
    } else {
        if (g_pf_banks.sync_bank(bank) != 0) return K31_ERR_CUDA;
    }
    g_pf_exact.bank_used = bank;

    memset(g_pf_exact.fetch_mask, 0, sizeof(g_pf_exact.fetch_mask));
    memset(&g_pf_exact.fetch_bmask, 0, sizeof(g_pf_exact.fetch_bmask));
    uint8_t slot_taken[K31_E];
    memset(slot_taken, 0, sizeof(slot_taken));
    int16_t e_to_candi[K31_E];
    for (int e = 0; e < K31_E; e++) e_to_candi[e] = -1;

    int fetch_pairs = 0;
    // Pass A: Resolve Free-KV X2 Cache hits (Plan B) & Speculative Next-Layer Prefetch hits (Plan A)
    for (int i = 0; i < n_fetch; i++) {
        const int e = cands[i].e;
        g_pf_exact.cands_e[i] = e;
        g_pf_exact.cands_imp[i] = cands[i].imp;
        g_pf_exact.fetch_mask[e] = 1;
        g_pf_exact.fetch_bmask.w[e >> 6] |= (1ULL << (e & 63));
        g_pf_exact.miss_jidx[i][0] = -1;
        g_pf_exact.miss_jidx[i][1] = -1;
        e_to_candi[e] = (int16_t)i;
        fetch_pairs += (int)cnt[e];

        const int kv_sid = s8t_kv_x2_lookup(L, e);
        if (kv_sid >= 0) {
            s8t_kv_x2_slab& sl = g_kv_x2.slabs[(size_t)kv_sid];
            sl.imp = (sl.last_ep < S->x2_pf_epoch) ? (0.85f * sl.imp + cands[i].imp) : (sl.imp + cands[i].imp);
            sl.last_ep = S->x2_pf_epoch;
            g_pf_exact.src_kind[i] = PF_SRC_KV;
            g_pf_exact.src_slot[i] = (int16_t)kv_sid;
            g_pf_hist.cur_kv_hits++;
        } else if (use_2bank && spec_ready_slot[e] >= slot_base && spec_ready_slot[e] < slot_lim) {
            const int sl = (int)spec_ready_slot[e];
            slot_taken[sl] = 1;
            g_pf_exact.src_kind[i] = PF_SRC_SPEC;
            g_pf_exact.src_slot[i] = (int16_t)sl;
            g_pf_hist.cur_spec_hits++;
        } else {
            g_pf_exact.src_kind[i] = PF_SRC_MISS;
            g_pf_exact.src_slot[i] = -1;
        }
    }
    g_pf_exact.fetch_pairs = fetch_pairs;
    g_pf_exact.vram_pairs  = std::max(0, tot_valid_pairs - fetch_pairs);
    g_pf_exact.n_vram_exp  = std::max(0, n_routed_exp - n_fetch);

    // Pass B: Issue O_DIRECT NVMe reads ONLY for remaining true misses
    s8_layer_tier* TH[2] = {T0, S->layers_h1[L]};
    S->x1_pf_jobs.clear();
    S->x1_pf_jobs.reserve((size_t)n_fetch * (size_t)S->n_halves);
    int alloc_sl = slot_base;
    int n_miss = 0;
    for (int i = 0; i < n_fetch; i++) {
        if (g_pf_exact.src_kind[i] != PF_SRC_MISS) continue;
        while (alloc_sl < slot_lim && slot_taken[alloc_sl]) alloc_sl++;
        if (alloc_sl >= slot_lim) return K31_ERR_ARG;
        slot_taken[alloc_sl] = 1;
        g_pf_exact.src_slot[i] = (int16_t)alloc_sl;
        const int e = g_pf_exact.cands_e[i];
        g_pf_hist.cur_miss_nvme++;
        n_miss++;
        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* Th = TH[h];
            s8_io_verify_job jb;
            jb.fd = Th->x2_fd;
            jb.file_off = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
            jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)alloc_sl) * K31_S8_X2_RECORD_B;
            jb.nbytes = K31_S8_X2_RECORD_B;
            jb.expect_L = L;
            jb.expect_e = e;
            jb.expect_s = Th->slice;
            jb.verify_crc = S->cfg.verify_runtime_crc ? (pf_full_crc ? 1 : 2) : 0;
            jb.base_bits = 2;
            S->x1_pf_jobs.push_back(jb);
        }
        alloc_sl++;
    }

    g_pf_exact.n_fetch = n_fetch;
    if (!S->x1_pf_jobs.empty()) {
        tp2_pfc_invalidate(S);
        static int stream_p2_on = -1;
        if (stream_p2_on < 0) {
            const char* sv = getenv("K31_PF_STREAM_P2");
            stream_p2_on = !(sv && atoi(sv) == 0);
        }
        auto lba_cmp = [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
            return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
        };
        if (stream_p2_on && S->n_halves == 2 && n_miss > 12) {
            // Split into 2 LBA-sorted sub-batches [mid*H0, mid*H1] + [rem*H0, rem*H1]
            // so both halves of top-importance misses complete at 50% I/O progress while keeping preadv coalescing!
            const size_t split_jb = (size_t)((n_miss + 1) / 2) * 2u;
            std::sort(S->x1_pf_jobs.begin(), S->x1_pf_jobs.begin() + (ptrdiff_t)split_jb, lba_cmp);
            std::sort(S->x1_pf_jobs.begin() + (ptrdiff_t)split_jb, S->x1_pf_jobs.end(), lba_cmp);
        } else {
            std::sort(S->x1_pf_jobs.begin(), S->x1_pf_jobs.end(), lba_cmp);
        }
        for (size_t j = 0; j < S->x1_pf_jobs.size(); j++) {
            const int e = S->x1_pf_jobs[j].expect_e;
            if ((unsigned)e < (unsigned)K31_E && e_to_candi[e] >= 0) {
                const int h = (S->x1_pf_jobs[j].fd == T0->x2_fd) ? 0 : 1;
                g_pf_exact.miss_jidx[e_to_candi[e]][h] = (int16_t)j;
            }
        }
        g_pf_exact.t_io0 = s8t_now_ms();
        if (s8t_io_pool_submit(&S->io, S->x1_pf_jobs.data(), (int)S->x1_pf_jobs.size()) != K31_OK) {
            g_pf_exact.ready_layer = -1;
            return K31_ERR_ARG;
        }
        g_pf_exact.io_inflight = 1;
    }
    return K31_OK;
}

// Overlapped M > 16 Prefill Forward for base_bits == 1:
int s8_tier_x1_prefill_forward(k31_model* m, int L, const __nv_bfloat16* lat,
                               const int32_t* d_ridx, const float* d_rw,
                               int M, float* d_y, float* d_y_h1_opt,
                               void* ws, size_t ws_bytes, cudaStream_t stream,
                               int (*on_io_inflight)(void*), void* io_ctx) {
    if (!m || !lat || !d_ridx || !d_rw || !d_y || !ws || M <= 0 || L < 1 || L >= K31_LAYERS) return K31_ERR_ARG;
    s8_tier_model* S = m->s8;
    const size_t y_elems = (size_t)M * (size_t)K31_D;
    const size_t y_n4 = y_elems >> 2;
    const int blk = 256;
    const int grd = (int)((y_elems + blk - 1) / blk);
    const int grd4 = (int)((y_n4 + blk - 1) / blk);
    k31_moe_layer* md0 = &m->L[L].moe_dev;
    k31_moe_layer* md1 = (S && S->n_halves == 2 && m->L[L].h1) ? &m->L[L].h1->moe_dev : nullptr;
    int io_hook_ran = 0;
    g_pf_ybf_done = 0;

    auto run_io_hook = [&]() -> int {
        if (!io_hook_ran && on_io_inflight) {
            io_hook_ran = 1;
            if (on_io_inflight(io_ctx) != 0) return K31_ERR_CUDA;
        }
        return K31_OK;
    };

    auto run_full = [&]() -> int {
        if (S && g_pf_exact.io_inflight) {
            int jrc = s8t_pf_exact_join(S, L);
            g_pf_exact.ready_layer = -1;
            if (jrc != K31_OK) return jrc;
        }
        g_pf_exact.ready_layer = -1;
        if (S && S->is_x1_mode && M > 16 && L + 1 < K31_LAYERS) {
            s8t_pf_kick_spec_next(S, L + 1);
        }
        int hrc = run_io_hook();
        if (hrc != K31_OK) return hrc;
        static int multi_pf = -1;
        if (multi_pf < 0) { const char* v = getenv("K31_TP4_MULTI_PF"); multi_pf = !(v && atoi(v) == 0); }
        if (multi_pf && md1 && M > 16 && g_pf_ws_h1 && g_pf_s_h1 && g_pf_evs) {
            const k31_moe_layer* Ls[2] = {md0, md1};
            void* wss[2] = {ws, g_pf_ws_h1};
            const cudaStream_t ss[2] = {stream, g_pf_s_h1};
            const size_t ws_use = ws_bytes < g_pf_ws_h1_bytes ? ws_bytes : g_pf_ws_h1_bytes;
            if (k31_moe_experts_multi_ex(Ls, 2, lat, d_ridx, d_rw, M, g_pf_ybf_dst ? nullptr : d_y,
                                         nullptr, g_pf_ybf_dst, wss, ws_use, ss, stream, g_pf_evs) == K31_OK) {
                if (g_pf_ybf_dst) g_pf_ybf_done = 1;
                return K31_OK;
            }
        }
        int rc = k31_moe_experts_dev(md0, lat, d_ridx, d_rw, M, d_y, ws, ws_bytes, stream);
        if (rc != K31_OK || !md1) {
            if (rc == K31_OK && !md1 && g_pf_ybf_dst) {
                s8t_k_f32_to_bf16_v4<<<grd4, blk, 0, stream>>>(d_y, g_pf_ybf_dst, y_n4);
                K31_CUDA(cudaGetLastError());
                g_pf_ybf_done = 1;
            }
            return rc;
        }
        float* y1 = d_y_h1_opt;
        if (!y1) {
            rc = s8t_ensure_x1_pf_split(M, 1);
            if (rc != K31_OK) return rc;
            y1 = g_x1_pf_split.d_ytmp;
        }
        rc = k31_moe_experts_dev(md1, lat, d_ridx, d_rw, M, y1, ws, ws_bytes, stream);
        if (rc != K31_OK) return rc;
        if (g_pf_ybf_dst) {
            s8t_k_add_f32_to_bf16_v4<<<grd4, blk, 0, stream>>>(d_y, y1, g_pf_ybf_dst, y_n4);
            K31_CUDA(cudaGetLastError());
            g_pf_ybf_done = 1;
        } else {
            s8t_k_add_f32<<<grd, blk, 0, stream>>>(d_y, y1, y_elems);
            K31_CUDA(cudaGetLastError());
        }
        return K31_OK;
    };

    if (!S || !S->is_x1_mode || S->x1_pf_cap <= 0 || M <= 16) return run_full();
    S->x1_pf_temp_ids.clear();

    if (g_pf_exact.ready_layer != L || g_pf_exact.ready_M != M) {
        int brc = s8_tier_x1_prefill_exact_begin(m, L, d_ridx, d_rw, M, stream);
        if (brc != K31_OK) return brc;
    }
    const int n_fetch = g_pf_exact.n_fetch;
    if (n_fetch <= 0) return run_full();

    int src_rc = s8t_ensure_x1_pf_split(M, d_y_h1_opt == nullptr ? 1 : 0, S->n_halves);
    if (src_rc != K31_OK) { (void)s8t_pf_exact_join(S, L); g_pf_exact.ready_layer = -1; return src_rc; }
    float* y_tmp = d_y_h1_opt ? d_y_h1_opt : g_x1_pf_split.d_ytmp;

    // 1. Run any deferred hook AND GPU MoE Pass 1 CONCURRENTLY with exact O_DIRECT NVMe I/O (already started before lat_down!)
    {
        int hrc = run_io_hook();
        if (hrc != K31_OK) { (void)s8t_pf_exact_join(S, L); g_pf_exact.ready_layer = -1; return hrc; }
    }
    const int P = M * K31_TOPK;
    s8_layer_tier* T0 = S->layers[L];

    static int multi_pf = -1;
    if (multi_pf < 0) { const char* v = getenv("K31_TP4_MULTI_PF"); multi_pf = !(v && atoi(v) == 0); }
    static int p2_tab_on = -1;
    if (p2_tab_on < 0) { const char* v = getenv("K31_PF_P2_TAB"); p2_tab_on = !(v && atoi(v) == 0); }
    static int stream_p2_on = -1;
    if (stream_p2_on < 0) { const char* v = getenv("K31_PF_STREAM_P2"); stream_p2_on = !(v && atoi(v) == 0); }
    static int pf_stat_on = -1;
    if (pf_stat_on < 0) { const char* sv = getenv("K31_PF_STAT"); pf_stat_on = !(sv && atoi(sv) == 0); }

    const int can_multi = (multi_pf && md1 && M > 16 && g_pf_ws_h1 && g_pf_s_h1 && g_pf_evs);
    const size_t ws_use = ws_bytes < g_pf_ws_h1_bytes ? ws_bytes : g_pf_ws_h1_bytes;

    // Zero-H2D GPU ridx split using 112-byte __grid_constant__ fetch bitmask (eliminates 32K CPU loop + 256 KiB H2D!)
    const int split_grd = ((P + 3) / 4 + 255) / 256;
    s8t_k_split_pf_ridx<<<split_grd, 256, 0, stream>>>(d_ridx, P, T0->n_experts, g_pf_exact.fetch_bmask,
                                                       g_x1_pf_split.d_vram, g_x1_pf_split.d_nvme);
    K31_CUDA(cudaGetLastError());
    const int any_vram = (g_pf_exact.vram_pairs > 0) ? 1 : 0;

    // Populate dedicated Pass-2 temporary table d_p2_tab[0..1] in 1 packed H2D + 1 kernel (0 restore cost at layer_end!)
    if (p2_tab_on) {
        const int nh = S->n_halves;
        k31_moe_expert* h_e0 = reinterpret_cast<k31_moe_expert*>(g_x1_pf_split.h_p2_stage);
        k31_moe_expert* h_e1 = (nh == 2) ? (h_e0 + n_fetch) : nullptr;
        int32_t* h_id = reinterpret_cast<int32_t*>(h_e0 + (size_t)nh * (size_t)n_fetch);
        for (int i = 0; i < n_fetch; i++) {
            h_id[i] = g_pf_exact.cands_e[i];
            const uint8_t sk = g_pf_exact.src_kind[i];
            const int sl_idx = (int)g_pf_exact.src_slot[i];
            if (sk == PF_SRC_KV) {
                const s8t_kv_x2_slab& kv_sl = g_kv_x2.slabs[(size_t)sl_idx];
                h_e0[i] = s8_x2_expert_from_rec(kv_sl.dev_ptr[0]);
                if (h_e1) h_e1[i] = s8_x2_expert_from_rec(kv_sl.dev_ptr[1]);
            } else {
                h_e0[i] = s8_x2_expert_from_rec(S->d_x1_pf + (size_t)sl_idx * K31_S8_X2_RECORD_B);
                if (h_e1) h_e1[i] = s8_x2_expert_from_rec(S->d_x1_pf + ((size_t)S->x1_pf_cap + (size_t)sl_idx) * K31_S8_X2_RECORD_B);
            }
        }
        const size_t pack_b = (size_t)n_fetch * ((size_t)nh * sizeof(k31_moe_expert) + sizeof(int32_t));
        K31_CUDA(cudaMemcpyAsync(g_x1_pf_split.d_p2_stage, g_x1_pf_split.h_p2_stage, pack_b, cudaMemcpyHostToDevice, stream));
        const k31_moe_expert* d_e0 = reinterpret_cast<const k31_moe_expert*>(g_x1_pf_split.d_p2_stage);
        const k31_moe_expert* d_e1 = (nh == 2) ? (d_e0 + n_fetch) : nullptr;
        const int32_t* d_id = reinterpret_cast<const int32_t*>(d_e0 + (size_t)nh * (size_t)n_fetch);
        s8t_k_scatter_p2_dual<<<(n_fetch + 127) / 128, 128, 0, stream>>>(
            g_x1_pf_split.d_p2_tab[0], (nh == 2) ? g_x1_pf_split.d_p2_tab[1] : nullptr,
            d_e0, d_e1, d_id, n_fetch);
        K31_CUDA(cudaGetLastError());
    }

    k31_moe_layer md0_sk = *md0;
    md0_sk.skip = 1;
    int did_m1 = 0;
    if (any_vram) {
        if (can_multi) {
            k31_moe_layer md1_sk = *md1;
            md1_sk.skip = 1;
            const k31_moe_layer* Ls[2] = {&md0_sk, &md1_sk};
            void* wss[2] = {ws, g_pf_ws_h1};
            const cudaStream_t ss[2] = {stream, g_pf_s_h1};
            const int u_nexp = p2_tab_on ? g_pf_exact.n_vram_exp : 0;
            const int u_npair = p2_tab_on ? g_pf_exact.vram_pairs : -1;
            if (k31_moe_experts_multi_pf(Ls, 2, lat, g_x1_pf_split.d_vram, d_rw, M, d_y, nullptr, nullptr,
                                         wss, ws_use, ss, stream, g_pf_evs, 0, 0, u_nexp, u_npair) == K31_OK) {
                did_m1 = 1;
            }
        }
        if (!did_m1) {
            int rc0 = k31_moe_experts_dev(&md0_sk, lat, g_x1_pf_split.d_vram, d_rw, M, d_y, ws, ws_bytes, stream);
            if (rc0 != K31_OK) { (void)s8t_pf_exact_join(S, L); g_pf_exact.ready_layer = -1; return rc0; }
            if (md1) {
                k31_moe_layer md1_sk = *md1;
                md1_sk.skip = 1;
                int rc1 = k31_moe_experts_dev(&md1_sk, lat, g_x1_pf_split.d_vram, d_rw, M, y_tmp, ws, ws_bytes, stream);
                if (rc1 != K31_OK) { (void)s8t_pf_exact_join(S, L); g_pf_exact.ready_layer = -1; return rc1; }
                s8t_k_add_f32<<<grd, blk, 0, stream>>>(d_y, y_tmp, y_elems);
                K31_CUDA(cudaGetLastError());
            }
        }
    }

    k31_moe_layer md0_nv = *md0;
    md0_nv.skip = 1;
    md0_nv.fmt = K31_MOE_FMT_EXL3;
    md0_nv.exp_fmt = nullptr;
    memset(&md0_nv.arq, 0, sizeof(md0_nv.arq));
    if (p2_tab_on) md0_nv.experts = g_x1_pf_split.d_p2_tab[0];

    k31_moe_layer md1_nv;
    if (md1) {
        md1_nv = *md1;
        md1_nv.skip = 1;
        md1_nv.fmt = K31_MOE_FMT_EXL3;
        md1_nv.exp_fmt = nullptr;
        memset(&md1_nv.arq, 0, sizeof(md1_nv.arq));
        if (p2_tab_on) md1_nv.experts = g_x1_pf_split.d_p2_tab[1];
    }

    bool x16_ready = (p2_tab_on && did_m1 && k31_moe_can_reuse_x16(&md0_sk, &md0_nv, M) != 0);

    // 2. Streaming Pass-2 Pair-Plane Waves (100% bit-exact single combine at end!)
    //    While NVMe stragglers are still in flight, immediately run ready X2 groups (Free-KV + Spec-Hit + completed NVMe sub-batch) on GPU!
    uint8_t wave_done[K31_E] = {};
    int n_wave_done = 0;
    int n_strm_waves = 0;
    const bool had_io_inflight = (g_pf_exact.io_inflight != 0);

    auto is_cand_ready = [&](int i) -> bool {
        if (g_pf_exact.src_kind[i] != PF_SRC_MISS) return true;
        const int j0 = (int)g_pf_exact.miss_jidx[i][0];
        const int j1 = (int)g_pf_exact.miss_jidx[i][1];
        const bool ok0 = (j0 >= 0 && (size_t)j0 < S->io.job_ok.size() &&
                          __atomic_load_n(&S->io.job_ok[(size_t)j0], __ATOMIC_ACQUIRE) != 0u);
        const bool ok1 = (S->n_halves < 2) ||
                         (j1 >= 0 && (size_t)j1 < S->io.job_ok.size() &&
                          __atomic_load_n(&S->io.job_ok[(size_t)j1], __ATOMIC_ACQUIRE) != 0u);
        return ok0 && ok1;
    };

    if (stream_p2_on && p2_tab_on && can_multi && g_pf_exact.io_inflight && s8t_io_pool_is_busy(&S->io)) {
        void* wss[2] = {ws, g_pf_ws_h1};
        const cudaStream_t ss[2] = {stream, g_pf_s_h1};
        const k31_moe_layer* Ls_p2[2] = {&md0_nv, &md1_nv};

        while (n_strm_waves < 2 && (n_fetch - n_wave_done) >= 24 && s8t_io_pool_is_busy(&S->io)) {
            s8t_pf_bmask wm = {};
            int w_exp = 0, w_pairs = 0;
            for (int i = 0; i < n_fetch; i++) {
                if (!wave_done[i] && is_cand_ready(i)) {
                    const int e = g_pf_exact.cands_e[i];
                    wm.w[e >> 6] |= (1ULL << (e & 63));
                    w_exp++;
                    w_pairs += (int)g_pf_exact.cnt[e];
                }
            }
            const int rem_after = n_fetch - n_wave_done - w_exp;
            const int min_batch = (n_strm_waves == 0) ? 10 : std::min(14, (n_fetch - n_wave_done + 1) / 2);
            if (w_exp >= min_batch && rem_after >= 14) {
                for (int i = 0; i < n_fetch; i++) {
                    const int e = g_pf_exact.cands_e[i];
                    if ((wm.w[e >> 6] >> (e & 63)) & 1ULL) wave_done[i] = 1;
                }
                s8t_k_filter_pf_wave<<<split_grd, 256, 0, stream>>>(
                    g_x1_pf_split.d_nvme, P, T0->n_experts, wm, g_x1_pf_split.d_wave);
                if (cudaGetLastError() != cudaSuccess ||
                    k31_moe_experts_multi_pf(Ls_p2, 2, lat, g_x1_pf_split.d_wave, d_rw, M,
                                             nullptr, nullptr, nullptr, wss, ws_use, ss, stream, g_pf_evs,
                                             1, x16_ready ? 1 : 0, w_exp, w_pairs) != K31_OK) {
                    (void)s8t_pf_exact_join(S, L);
                    g_pf_exact.ready_layer = -1;
                    return K31_ERR_CUDA;
                }
                x16_ready = (k31_moe_can_reuse_x16(&md0_nv, &md0_nv, M) != 0);
                n_wave_done += w_exp;
                n_strm_waves++;
                g_pf_hist.cur_strm_waves++;
                g_pf_hist.cur_strm_early += w_exp;
                continue;
            }
            if (!s8t_io_pool_is_busy(&S->io)) break;
            usleep(120);
        }
    }

    const bool rec_gap = (pf_stat_on && S->rank == 0 && had_io_inflight);
    if (rec_gap) {
        g_pf_hist.ensure_layer_events(L);
        if (g_pf_hist.ev_p1[L]) (void)cudaEventRecord(g_pf_hist.ev_p1[L], stream);
    }
    g_pf_exact.ready_layer = -1;
    if (s8t_pf_exact_join(S, L) != K31_OK) return K31_ERR_ARG;
    if (rec_gap && g_pf_hist.ev_p1[L] && g_pf_hist.ev_p2[L]) {
        if (cudaEventRecord(g_pf_hist.ev_p2[L], stream) == cudaSuccess) g_pf_hist.ev_rec[L] = 1;
    }

    // Legacy fallback path when p2_tab_on == 0: patch md0/md1 directly before Pass-2
    const int nl_eff = std::max(1, S->n_layers_loaded);
    const int perm_cap_l = (S->x2_cap > 0) ? std::max(4, (S->x2_resident_cap + nl_eff - 1) / nl_eff) : 0;
    int n_perm_l = 0;
    struct kv_admit_cand { int e; float imp; int slot; };
    kv_admit_cand kv_cands[K31_E];
    int n_kv_cands = 0;

    auto run_promotions_and_kv_collect = [&](bool patch_temp_too) -> int {
        int32_t upd_ids[K31_E];
        uint8_t upd_fmts[K31_E];
        k31_moe_expert upd_ents[2][K31_E];
        int n_upd = 0;
        for (int i = 0; i < n_fetch; i++) {
            const int e = g_pf_exact.cands_e[i];
            const uint8_t sk = g_pf_exact.src_kind[i];
            const int sl_idx = (int)g_pf_exact.src_slot[i];
            const size_t k = (size_t)L * K31_E + (size_t)e;

            int32_t perm_sid = -1;
            if (n_perm_l < perm_cap_l && S->x2_cap > 0) {
                perm_sid = s8t_x1_alloc_perm_x2_slot_pf(m, S, k, stream);
                if (perm_sid == -2) return K31_ERR_CUDA;
            }

            if (perm_sid >= 0) {
                if (sk == PF_SRC_KV) {
                    const s8t_kv_x2_slab& kv_sl = g_kv_x2.slabs[(size_t)sl_idx];
                    for (int h = 0; h < S->n_halves; h++) {
                        K31_CUDA(s8t_copy_x2_to_slot_async(S, perm_sid, h, kv_sl.dev_ptr[h], cudaMemcpyDeviceToDevice, stream));
                        upd_ents[h][n_upd] = s8t_x2_slot_expert(S, perm_sid, h);
                    }
                    const int32_t kv_vsid = (S->x2_kv_max_cap > 0 && sl_idx < S->x2_kv_max_cap) ? (S->x2_kv_slot_base + sl_idx) : -1;
                    if (kv_vsid >= 0 && kv_vsid < S->x2_tot_slots && S->x2_slots[(size_t)kv_vsid].used) {
                        S->x2_slots[(size_t)kv_vsid].used = 0;
                        if (S->x2_active > 0) S->x2_active--;
                        s8t_x1_push_free_unique(S, kv_vsid);
                    }
                    s8t_kv_x2_drop_slot(sl_idx);
                } else {
                    for (int h = 0; h < S->n_halves; h++) {
                        const uint8_t* hsrc = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)sl_idx) * K31_S8_X2_RECORD_B;
                        K31_CUDA(s8t_copy_x2_to_slot_async(S, perm_sid, h, hsrc, cudaMemcpyHostToDevice, stream));
                        upd_ents[h][n_upd] = s8t_x2_slot_expert(S, perm_sid, h);
                    }
                }
                upd_ids[n_upd] = e;
                upd_fmts[n_upd] = K31_EXP_FMT_EXL3;
                n_upd++;
                S->x2_exp_slot[k] = perm_sid;
                S->x2_resident[k] = 1;
                S->x2_slots[(size_t)perm_sid] = {L, e, 1, 0, 0, S->x2_score[k], S->x2_stat_steps, S->x2_stat_steps, S->x2_pf_epoch};
                S->x2_stat_promotes++;
                S->x1_pf_perm_promotes++;
                n_perm_l++;
            } else {
                if (sk != PF_SRC_KV && g_kv_x2.enabled && S->n_halves == 2) {
                    kv_cands[n_kv_cands++] = {e, g_pf_exact.cands_imp[i], sl_idx};
                }
                if (patch_temp_too) {
                    if (sk == PF_SRC_KV) {
                        const s8t_kv_x2_slab& kv_sl = g_kv_x2.slabs[(size_t)sl_idx];
                        for (int h = 0; h < S->n_halves; h++) upd_ents[h][n_upd] = s8_x2_expert_from_rec(kv_sl.dev_ptr[h]);
                    } else {
                        for (int h = 0; h < S->n_halves; h++) {
                            const uint8_t* dsrc = S->d_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)sl_idx) * K31_S8_X2_RECORD_B;
                            upd_ents[h][n_upd] = s8_x2_expert_from_rec(dsrc);
                        }
                    }
                    upd_ids[n_upd] = e;
                    upd_fmts[n_upd] = K31_EXP_FMT_EXL3;
                    n_upd++;
                    S->x1_pf_temp_ids.push_back(e);
                }
            }
        }
        if (n_upd > 0) {
            for (int h = 0; h < S->n_halves; h++) {
                k31_moe_layer* md = (h == 0) ? md0 : md1;
                int rc = s8t_x1_scatter_fmt(S, h, md, upd_ids, upd_ents[h], upd_fmts, n_upd, stream);
                if (rc != K31_OK) return rc;
            }
        }
        return K31_OK;
    };

    if (!p2_tab_on) {
        int prc = run_promotions_and_kv_collect(true);
        if (prc != K31_OK) return prc;
        if (L + 1 < K31_LAYERS) s8t_pf_kick_spec_next(S, L + 1);
    }

    // Pass 2: every valid expert in d_nvme is pure EXL3 K=2 (no 1-bit cold stage, no ARQ table lookups needed!)
    if (n_strm_waves > 0) {
        void* wss[2] = {ws, g_pf_ws_h1};
        const cudaStream_t ss[2] = {stream, g_pf_s_h1};
        const k31_moe_layer* Ls_p2[2] = {&md0_nv, &md1_nv};
        if (n_wave_done < n_fetch) {
            s8t_pf_bmask wm = {};
            int w_exp = 0, w_pairs = 0;
            for (int i = 0; i < n_fetch; i++) {
                if (!wave_done[i]) {
                    const int e = g_pf_exact.cands_e[i];
                    wm.w[e >> 6] |= (1ULL << (e & 63));
                    w_exp++;
                    w_pairs += (int)g_pf_exact.cnt[e];
                }
            }
            if (w_exp > 0) {
                s8t_k_filter_pf_wave<<<split_grd, 256, 0, stream>>>(
                    g_x1_pf_split.d_nvme, P, T0->n_experts, wm, g_x1_pf_split.d_wave);
                K31_CUDA(cudaGetLastError());
                int wrc = k31_moe_experts_multi_pf(Ls_p2, 2, lat, g_x1_pf_split.d_wave, d_rw, M,
                                                   nullptr, nullptr, nullptr, wss, ws_use, ss, stream, g_pf_evs,
                                                   1, x16_ready ? 1 : 0, w_exp, w_pairs);
                if (wrc != K31_OK) return wrc;
            }
        }
        int crc = k31_moe_experts_multi_pf(Ls_p2, 2, lat, g_x1_pf_split.d_nvme, d_rw, M,
                                           g_pf_ybf_dst ? nullptr : d_y,
                                           any_vram ? d_y : nullptr,
                                           g_pf_ybf_dst,
                                           wss, ws_use, ss, stream, g_pf_evs, 2, 1, 0, 0);
        if (crc != K31_OK) return crc;
        if (g_pf_ybf_dst) g_pf_ybf_done = 1;
    } else {
        int did_m2 = 0;
        if (can_multi) {
            const k31_moe_layer* Ls[2] = {&md0_nv, &md1_nv};
            void* wss[2] = {ws, g_pf_ws_h1};
            const cudaStream_t ss[2] = {stream, g_pf_s_h1};
            const int u_nexp = p2_tab_on ? n_fetch : 0;
            const int u_npair = p2_tab_on ? g_pf_exact.fetch_pairs : -1;
            if (k31_moe_experts_multi_pf(Ls, 2, lat, g_x1_pf_split.d_nvme, d_rw, M,
                                         g_pf_ybf_dst ? nullptr : d_y,
                                         any_vram ? d_y : nullptr,
                                         g_pf_ybf_dst,
                                         wss, ws_use, ss, stream, g_pf_evs,
                                         0, x16_ready ? 1 : 0, u_nexp, u_npair) == K31_OK) {
                if (g_pf_ybf_dst) g_pf_ybf_done = 1;
                did_m2 = 1;
            }
        }
        if (!did_m2) {
            int rc0 = k31_moe_experts_dev(&md0_nv, lat, g_x1_pf_split.d_nvme, d_rw, M, any_vram ? y_tmp : d_y, ws, ws_bytes, stream);
            if (rc0 != K31_OK) { s8_tier_x1_prefill_layer_end(m, L, stream); return rc0; }
            if (any_vram && !md1 && g_pf_ybf_dst) {
                s8t_k_add_f32_to_bf16_v4<<<grd4, blk, 0, stream>>>(d_y, y_tmp, g_pf_ybf_dst, y_n4);
                K31_CUDA(cudaGetLastError());
                g_pf_ybf_done = 1;
            } else if (any_vram) {
                s8t_k_add_f32<<<grd, blk, 0, stream>>>(d_y, y_tmp, y_elems);
                K31_CUDA(cudaGetLastError());
            } else if (!md1 && g_pf_ybf_dst) {
                s8t_k_f32_to_bf16_v4<<<grd4, blk, 0, stream>>>(d_y, g_pf_ybf_dst, y_n4);
                K31_CUDA(cudaGetLastError());
                g_pf_ybf_done = 1;
            }

            if (md1) {
                int rc1 = k31_moe_experts_dev(&md1_nv, lat, g_x1_pf_split.d_nvme, d_rw, M, y_tmp, ws, ws_bytes, stream);
                if (rc1 != K31_OK) { s8_tier_x1_prefill_layer_end(m, L, stream); return rc1; }
                if (g_pf_ybf_dst) {
                    s8t_k_add_f32_to_bf16_v4<<<grd4, blk, 0, stream>>>(d_y, y_tmp, g_pf_ybf_dst, y_n4);
                    K31_CUDA(cudaGetLastError());
                    g_pf_ybf_done = 1;
                } else {
                    s8t_k_add_f32<<<grd, blk, 0, stream>>>(d_y, y_tmp, y_elems);
                    K31_CUDA(cudaGetLastError());
                }
            }
        }
    }

    if (p2_tab_on) {
        int prc = run_promotions_and_kv_collect(false);
        if (prc != K31_OK) return prc;
    }

    const int end_rc = s8_tier_x1_prefill_layer_end(m, L, stream);
    if (end_rc != K31_OK) return end_rc;

    // Plan B: After Pass-2 GEMM completes on `stream`, asynchronously cache top uncached X2 experts into Layer L's free-KV slabs!
    if (n_kv_cands > 0 && g_kv_x2.enabled && S->n_halves == 2) {
        for (int i = 0; i < n_kv_cands; i++) {
            const int sl_idx = kv_cands[i].slot;
            const uint8_t* dsrc0 = S->d_x1_pf + (size_t)sl_idx * K31_S8_X2_RECORD_B;
            const uint8_t* dsrc1 = S->d_x1_pf + ((size_t)S->x1_pf_cap + (size_t)sl_idx) * K31_S8_X2_RECORD_B;
            const int arc = s8t_kv_x2_admit(m, L, kv_cands[i].e, kv_cands[i].imp, S->x2_pf_epoch,
                                            dsrc0, dsrc1, g_pf_exact.fetch_mask, stream);
            if (arc < 0) return K31_ERR_CUDA;
            if (arc > 0) g_pf_hist.cur_kv_admits++;
        }
    }
    if (g_pf_exact.bank_used >= 0) {
        if (g_pf_banks.record_bank(g_pf_exact.bank_used, stream) != 0) return K31_ERR_CUDA;
        g_pf_exact.bank_used = -1;
    }
    if (p2_tab_on && L + 1 < K31_LAYERS) {
        s8t_pf_kick_spec_next(S, L + 1);
    }
    return K31_OK;
}

int s8_tier_livemix_info(const s8_tier_model* S, int L, int e,
                         std::string* mx4_file_out, int64_t* mx4_w1_off_out,
                         std::string* x3_file_out, int64_t* x3_rec_off_out) {
    if (!S || S->cfg.base_bits != 3 || L < 1 || L >= K31_LAYERS) return 0;
    const s8_layer_tier* T = S->layers[L];
    if (!T || e < 0 || e >= T->n_experts) return 0;
    // Strict Two-Pool Disjointness: ONLY permanent Pool A experts that have an MXFP4 record in s<rank>/mx4 are swappable!
    if (!T->is_pool_a[(size_t)e] || T->mx4_slot[(size_t)e] < 0) return 0;
    if (mx4_file_out)   *mx4_file_out   = T->mx4_path;
    if (mx4_w1_off_out) *mx4_w1_off_out = 4096ll + (int64_t)T->mx4_slot[(size_t)e] * (int64_t)K31_S8_MX4_RECORD_B;
    if (x3_file_out)    *x3_file_out    = T->x3_path;
    if (x3_rec_off_out) *x3_rec_off_out = (int64_t)e * (int64_t)K31_S8_X3_RECORD_B;
    return 1;
}

// =================================================================================================
// Double-Buffered Prefill Wave Hooks (Layer L+1 O_DIRECT + parallel CRC64 overlapped with Layer L)
// =================================================================================================

static int s8t_submit_prefill_layer(s8_tier_model* S, int L) {
    if (!S || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_layer_tier* T0 = S->layers[L];
    if (!T0 || T0->n_cold_max <= 0) return K31_OK;
    s8_layer_tier* TH[2] = {T0, S->layers_h1[L]};

    const int b = L & 1;
    // Wait until any previous layer (L-2) that used pf_buf[b] has finished reading from d_pf[b] on GPU!
    if (S->pf_done[b]) {
        K31_CUDA(cudaEventSynchronize(S->pf_done[b]));
    }
    const size_t xb_rec_b = (S->cfg.base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B;
    S->pf_cold_ids[b].clear();
    S->pf_jobs[b].clear();
    for (int e = 0; e < T0->n_experts; e++) {
        if (!T0->is_pool_a[(size_t)e] && T0->exp_to_slot[(size_t)e] < 0) {
            const int slot = (int)S->pf_cold_ids[b].size();
            if (slot >= S->pf_cap_slots) return K31_ERR_ARG;
            S->pf_cold_ids[b].push_back(e);
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = TH[h];
                if (!Th || Th->x3_fd < 0) return K31_ERR_ARG;
                s8_io_verify_job jb;
                jb.fd = Th->x3_fd;
                jb.file_off = (int64_t)e * (int64_t)xb_rec_b;
                jb.dst_host = S->h_pf[b] + ((size_t)h * (size_t)S->pf_cap_slots + (size_t)slot) * xb_rec_b;
                jb.nbytes = xb_rec_b;
                jb.expect_L = L;
                jb.expect_e = e;
                jb.expect_s = Th->slice;
                jb.verify_crc = S->cfg.verify_runtime_crc;
                jb.base_bits = S->cfg.base_bits;
                S->pf_jobs[b].push_back(jb);
            }
        }
    }
    if (S->pf_jobs[b].empty()) return K31_OK;
    S->pf_submit_t0 = s8t_now_ms();
    int rc = s8t_io_pool_submit(&S->io, S->pf_jobs[b].data(), (int)S->pf_jobs[b].size());
    if (rc == K31_OK) S->pf_inflight_layer = L;
    return rc;
}

static int s8t_find_next_moe_layer(const s8_tier_model* S, int after_L) {
    for (int Ln = after_L + 1; Ln < K31_LAYERS; Ln++) {
        if (S->layers[Ln] && S->layers[Ln]->n_cold_max > 0) return Ln;
    }
    return -1;
}

int s8_tier_prefill_wave_begin(k31_model* m, cudaStream_t stream, int M_wave) {
    if (!m || !m->s8) return K31_OK;
    s8_tier_model* S = m->s8;
    if (S->is_x1_mode) {
        s8_tier_prefill_wave_end(m);
        if (M_wave > 16 && S->x1_pf_cap > 0) {
            int drc = s8t_x1_drain_async_before_prefill(m, S, stream);
            if (drc != K31_OK) return drc;
            s8t_x1_refresh_pf_rt(S);
            g_rt_pf_epoch_seen = 1;
            const int cur_pf_cap = (g_rt_pf_cap >= 0) ? g_rt_pf_cap : S->cfg.x1_prefill_x2;
            const int want_ws = (!s8_tier_2pass_is_active() && s8t_lm_active(S) && cur_pf_cap <= 76) ? 88 : 0;
            if (S->x2_pf_lent_enabled || (s8t_lm_active(S) && g_s8_lm.pf_keep_ws_cap != want_ws)) {
                int rrc = s8t_x1_revoke_pf_lending_ex(m, S, want_ws, stream);
                if (rrc != K31_OK) return rrc;
            }
            g_pf_hist.reset_chunk(M_wave);
            // Prefetch Layer 1's X2 experts under Dense Layer 0 + Layer 1 Attention + Router!
            s8t_pf_kick_spec_next(S, 1);
        }
        return K31_OK;
    }
    if (S->total_cold_experts <= 0) return K31_OK;
    s8_tier_prefill_wave_end(m);
    if (M_wave > 0 && M_wave <= S->cfg.demand_prefill_M) return K31_OK;
    const int L_first = s8t_find_next_moe_layer(S, 0);
    if (L_first > 0) return s8t_submit_prefill_layer(S, L_first);
    return K31_OK;
}

int s8_tier_prefill_layer_begin(k31_model* m, int L, cudaStream_t stream) {
    if (!m || !m->s8 || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_tier_model* S = m->s8;
    s8_layer_tier* T = S->layers[L];
    if (!T) return K31_OK;
    T->stats.prefill_calls++;
    if (T->n_cold_max <= 0) return K31_OK;
    if (S->pf_layer_active[L]) return K31_OK;

    // 1. Ensure Layer L's cold experts are loaded into pf_buf[L & 1] and CRC64-verified!
    if (S->pf_inflight_layer != L && S->pf_ready_layer != L) {
        if (S->pf_inflight_layer >= 0) {
            if (s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;
            S->pf_inflight_layer = -1;
        }
        int rc = s8t_submit_prefill_layer(S, L);
        if (rc != K31_OK) return rc;
    }
    const size_t xb_rec_b = (S->cfg.base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B;
    const int b = L & 1;
    if (S->pf_inflight_layer == L) {
        const double t_w0 = s8t_now_ms();
        if (s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;
        T->stats.prefill_io_wait_ms += (s8t_now_ms() - t_w0);
        if (!T->x3_o_direct || (S->n_halves == 2 && S->layers_h1[L] && !S->layers_h1[L]->x3_o_direct)) {
            for (const auto& jb : S->pf_jobs[b]) {
                posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
            }
        }
        __sync_synchronize();
        S->pf_inflight_layer = -1;
        S->pf_ready_layer = L;
        const uint64_t nj = (uint64_t)S->pf_jobs[b].size();
        T->stats.prefill_fetched += nj;
        if (S->cfg.verify_runtime_crc) T->stats.crc_checked += nj;
        T->stats.nvme_bytes_read += nj * (uint64_t)xb_rec_b;
    }

    // 2. Kick off async O_DIRECT + parallel CRC64 prefetch for the NEXT MoE layer into pf_buf[(L_next) & 1]
    //    (Note: parity alternates 1 -> 2 -> 3 -> ... -> 92, so L_next = L + 1 always uses the OTHER buffer!)
    const int L_next = s8t_find_next_moe_layer(S, L);
    if (L_next > 0 && ((L_next & 1) != b)) {
        int rc = s8t_submit_prefill_layer(S, L_next);
        if (rc != K31_OK) return rc;
    }

    // 3. Scatter ONLY the n_cold temporary k31_moe_expert entries into l->moe_dev.experts (and h1->moe_dev in TP4)
    const int n_cold = (int)S->pf_cold_ids[b].size();
    if (n_cold > 0) {
        std::vector<k31_moe_expert> ents((size_t)n_cold);
        for (int h = 0; h < S->n_halves; h++) {
            k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
            for (int idx = 0; idx < n_cold; idx++) {
                const uint8_t* rp = S->d_pf[b] + ((size_t)h * (size_t)S->pf_cap_slots + (size_t)idx) * xb_rec_b;
                ents[(size_t)idx] = (S->cfg.base_bits == 2) ? s8_x2_expert_from_rec(rp) : s8_x3_expert_from_rec(rp);
            }
            int rc = s8t_scatter_experts_async(S, md, S->pf_cold_ids[b].data(), ents.data(), n_cold, stream);
            if (rc != K31_OK) return rc;
        }
    }
    S->pf_layer_active[L] = 1;
    S->pf_ready_layer = -1;
    return K31_OK;
}

int s8_tier_prefill_layer_end(k31_model* m, int L, cudaStream_t stream) {
    if (!m || !m->s8 || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_tier_model* S = m->s8;
    if (!S->pf_layer_active[L]) return K31_OK;
    const int b = L & 1;
    const int n_cold = (int)S->pf_cold_ids[b].size();
    if (n_cold > 0) {
        for (int h = 0; h < S->n_halves; h++) {
            k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
            int rc = s8t_clear_experts_async(S, md, S->pf_cold_ids[b].data(), n_cold, stream);
            if (rc != K31_OK) return rc;
        }
    }
    if (S->pf_done[b]) {
        K31_CUDA(cudaEventRecord(S->pf_done[b], stream));
    }
    S->pf_layer_active[L] = 0;
    return K31_OK;
}

void s8_tier_prefill_wave_end(k31_model* m) {
    if (!m || !m->s8) return;
    s8_tier_model* S = m->s8;
    if (S->is_x1_mode) {
        g_pf_d2h.pending_L = -1;
        if (g_pf_exact.io_inflight) (void)s8t_pf_exact_join(S, -1);
        if (g_pf_spec.inflight) (void)s8t_pf_reap_spec(S, -1, nullptr);
        g_pf_exact.ready_layer = -1;

        if (g_pf_hist.chunk_layers > 0) {
            g_pf_hist.seq_chunks++;
            static int pf_stat_on = -1;
            if (pf_stat_on < 0) {
                const char* sv = getenv("K31_PF_STAT");
                pf_stat_on = !(sv && atoi(sv) == 0);
            }
            if (pf_stat_on && S->rank == 0 &&
                (g_pf_hist.seq_chunks <= 2 || (g_pf_hist.seq_chunks & 7ULL) == 0ULL || g_pf_hist.chunk_M < 2048)) {
                double gap_ms = 0.0;
                for (int L = 1; L < K31_LAYERS; L++) {
                    if (g_pf_hist.ev_rec[L] && g_pf_hist.ev_p1[L] && g_pf_hist.ev_p2[L]) {
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, g_pf_hist.ev_p1[L], g_pf_hist.ev_p2[L]) == cudaSuccess && ms > 0.0f) {
                            gap_ms += (double)ms;
                        }
                    }
                }
                const double denom = std::max(1, g_pf_hist.cur_sel);
                const double ov_pct = g_pf_hist.cur_prev_has > 0
                    ? (100.0 * (double)g_pf_hist.cur_prev_ov / (double)g_pf_hist.cur_prev_has) : 0.0;
                fprintf(stderr,
                        "[rank 0] PF_X2_STAT ch=%llu M=%d sel=%d prev_ov=%.1f%% kv_hit=%d(%.1f%%) spec_hit=%d(%.1f%%) miss_nvme=%d(%.1f%%) strm=%d/%d kv_cache=%d/%d io_wait=%.1fms gpu_gap=%.1fms\n",
                        (unsigned long long)g_pf_hist.seq_chunks, g_pf_hist.chunk_M,
                        g_pf_hist.cur_sel, ov_pct,
                        g_pf_hist.cur_kv_hits, 100.0 * (double)g_pf_hist.cur_kv_hits / denom,
                        g_pf_hist.cur_spec_hits, 100.0 * (double)g_pf_hist.cur_spec_hits / denom,
                        g_pf_hist.cur_miss_nvme, 100.0 * (double)g_pf_hist.cur_miss_nvme / denom,
                        g_pf_hist.cur_strm_early, g_pf_hist.cur_strm_waves,
                        g_kv_x2.n_valid, g_kv_x2.n_usable,
                        g_pf_hist.cur_io_wait_ms, gap_ms);
            }
            g_pf_hist.chunk_layers = 0;
        }
        return;
    }
    if (S->pf_inflight_layer >= 0) {
        s8t_io_pool_wait(&S->io);
        S->pf_inflight_layer = -1;
    }
    S->pf_ready_layer = -1;
}

// =================================================================================================
// Unified Forward (Decode Overlapped Hit/Miss Split + Mode-A Ring Promotion / Prefill Fallback)
// =================================================================================================

int s8_tier_forward(k31_model* m, int L, const __nv_bfloat16* lat,
                    const int32_t* d_ridx, const int32_t* h_ridx_opt, const float* d_rw,
                    int M, float* d_y, void* ws, size_t ws_bytes, cudaStream_t stream,
                    float* d_y_h1_opt) {
    if (!m || !m->s8 || L < 1 || L >= K31_LAYERS || !lat || !d_ridx || !d_rw || !d_y || !ws || M <= 0)
        return K31_ERR_ARG;
    s8_tier_model* S = m->s8;
    s8_layer_tier* T = S->layers[L];
    s8_layer_tier* T1 = (S->n_halves == 2) ? S->layers_h1[L] : nullptr;
    k31_moe_layer* moe = &m->L[L].moe_dev;
    k31_moe_layer* moe1 = (S->n_halves == 2 && m->L[L].h1) ? &m->L[L].h1->moe_dev : nullptr;
    const size_t y_elems = (size_t)M * (size_t)K31_D;

    auto ensure_h1_scratch = [&](float** out_scr) -> int {
        if (!moe1) { *out_scr = nullptr; return K31_OK; }
        if (d_y_h1_opt) { *out_scr = d_y_h1_opt; return K31_OK; }
        if (M <= S->cfg.max_decode_M && S->d_y_miss) { *out_scr = S->d_y_miss; return K31_OK; }
        if (S->pf_y_h1_elems < y_elems) {
            if (S->d_pf_y_h1) { cudaFree(S->d_pf_y_h1); S->d_pf_y_h1 = nullptr; S->pf_y_h1_elems = 0; }
            if (cudaMalloc((void**)&S->d_pf_y_h1, y_elems * sizeof(float)) != cudaSuccess) return K31_ERR_CUDA;
            S->pf_y_h1_elems = y_elems;
        }
        *out_scr = S->d_pf_y_h1;
        return K31_OK;
    };

    auto run_moe_pair = [&](const int32_t* rx_dev, float* dst_y, int accumulate_into_dst) -> int {
        const int blk = 256;
        const int grd = (int)((y_elems + blk - 1) / blk);
        if (!accumulate_into_dst) {
            int rc = k31_moe_experts_dev(moe, lat, rx_dev, d_rw, M, dst_y, ws, ws_bytes, stream);
            if (rc != K31_OK || !moe1) return rc;
            float* h1_scr = nullptr;
            rc = ensure_h1_scratch(&h1_scr);
            if (rc != K31_OK) return rc;
            rc = k31_moe_experts_dev(moe1, lat, rx_dev, d_rw, M, h1_scr, ws, ws_bytes, stream);
            if (rc != K31_OK) return rc;
            s8t_k_add_f32<<<grd, blk, 0, stream>>>(dst_y, h1_scr, y_elems);
            K31_CUDA(cudaGetLastError());
            return K31_OK;
        }
        int rc = k31_moe_experts_dev(moe, lat, rx_dev, d_rw, M, S->d_y_miss, ws, ws_bytes, stream);
        if (rc != K31_OK) return rc;
        s8t_k_add_f32<<<grd, blk, 0, stream>>>(dst_y, S->d_y_miss, y_elems);
        K31_CUDA(cudaGetLastError());
        if (moe1) {
            rc = k31_moe_experts_dev(moe1, lat, rx_dev, d_rw, M, S->d_y_miss, ws, ws_bytes, stream);
            if (rc != K31_OK) return rc;
            s8t_k_add_f32<<<grd, blk, 0, stream>>>(dst_y, S->d_y_miss, y_elems);
            K31_CUDA(cudaGetLastError());
        }
        return K31_OK;
    };

    if (!T) return run_moe_pair(d_ridx, d_y, 0);

    // Prefill rows (M > max_decode_M): use temporary double-buffer without touching Decode ring!
    if (M > S->cfg.max_decode_M) {
        // Short / medium prefill (M <= demand_prefill_M, e.g. chat prompts & multi-turn continuations):
        // fetch ONLY the unique cold experts actually routed in this layer, avoiding full-layer NVMe sweeps!
        if (!S->pf_layer_active[L] && S->pf_inflight_layer != L && S->pf_ready_layer != L && M <= S->cfg.demand_prefill_M) {
            T->stats.prefill_calls++;
            if (T->n_cold_max <= 0) return run_moe_pair(d_ridx, d_y, 0);
            if (S->pf_inflight_layer >= 0) s8_tier_prefill_wave_end(m);

            const int P = M * K31_TOPK;
            const int32_t* ridx_h = h_ridx_opt;
            if (!ridx_h) {
                K31_CUDA(cudaMemcpyAsync(S->h_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                K31_CUDA(cudaStreamSynchronize(stream));
                ridx_h = S->h_ridx;
            }
            const int b = L & 1;
            if (S->pf_done[b]) {
                K31_CUDA(cudaEventSynchronize(S->pf_done[b]));
            }
            S->pf_cold_ids[b].clear();
            S->pf_jobs[b].clear();
            uint8_t seen[K31_E];
            memset(seen, 0, (size_t)T->n_experts);
            const size_t xb_rec_b = (S->cfg.base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B;
            s8_layer_tier* TH[2] = {T, T1};
            for (int p = 0; p < P; p++) {
                const int e = ridx_h[p];
                if (e < 0) continue;
                if (e >= T->n_experts) return K31_ERR_ARG;
                if (seen[e]) continue;
                seen[e] = 1;
                if (!T->is_pool_a[(size_t)e] && T->exp_to_slot[(size_t)e] < 0) {
                    const int slot = (int)S->pf_cold_ids[b].size();
                    if (slot >= S->pf_cap_slots) return K31_ERR_ARG;
                    S->pf_cold_ids[b].push_back(e);
                    for (int h = 0; h < S->n_halves; h++) {
                        s8_layer_tier* Th = TH[h];
                        if (!Th || Th->x3_fd < 0) return K31_ERR_ARG;
                        s8_io_verify_job jb;
                        jb.fd = Th->x3_fd;
                        jb.file_off = (int64_t)e * (int64_t)xb_rec_b;
                        jb.dst_host = S->h_pf[b] + ((size_t)h * (size_t)S->pf_cap_slots + (size_t)slot) * xb_rec_b;
                        jb.nbytes = xb_rec_b;
                        jb.expect_L = L;
                        jb.expect_e = e;
                        jb.expect_s = Th->slice;
                        jb.verify_crc = S->cfg.verify_runtime_crc;
                        jb.base_bits = S->cfg.base_bits;
                        S->pf_jobs[b].push_back(jb);
                    }
                }
            }
            const int n_cold = (int)S->pf_cold_ids[b].size();
            if (n_cold == 0) {
                return run_moe_pair(d_ridx, d_y, 0);
            }
            const double t_w0 = s8t_now_ms();
            if (s8t_io_pool_submit(&S->io, S->pf_jobs[b].data(), (int)S->pf_jobs[b].size()) != K31_OK ||
                s8t_io_pool_wait(&S->io) != K31_OK) {
                return K31_ERR_ARG;
            }
            T->stats.prefill_io_wait_ms += (s8t_now_ms() - t_w0);
            if (!T->x3_o_direct || (T1 && !T1->x3_o_direct)) {
                for (const auto& jb : S->pf_jobs[b]) {
                    posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
                }
            }
            __sync_synchronize();
            const uint64_t nj = (uint64_t)S->pf_jobs[b].size();
            T->stats.prefill_fetched += nj;
            if (S->cfg.verify_runtime_crc) T->stats.crc_checked += nj;
            T->stats.nvme_bytes_read += nj * (uint64_t)xb_rec_b;

            std::vector<k31_moe_expert> ents((size_t)n_cold);
            for (int h = 0; h < S->n_halves; h++) {
                k31_moe_layer* md = (h == 0) ? moe : moe1;
                for (int idx = 0; idx < n_cold; idx++) {
                    const uint8_t* rp = S->d_pf[b] + ((size_t)h * (size_t)S->pf_cap_slots + (size_t)idx) * xb_rec_b;
                    ents[(size_t)idx] = (S->cfg.base_bits == 2) ? s8_x2_expert_from_rec(rp) : s8_x3_expert_from_rec(rp);
                }
                int rc = s8t_scatter_experts_async(S, md, S->pf_cold_ids[b].data(), ents.data(), n_cold, stream);
                if (rc != K31_OK) return rc;
            }
            int rc = run_moe_pair(d_ridx, d_y, 0);
            for (int h = 0; h < S->n_halves; h++) {
                k31_moe_layer* md = (h == 0) ? moe : moe1;
                int rc2 = s8t_clear_experts_async(S, md, S->pf_cold_ids[b].data(), n_cold, stream);
                if (rc == K31_OK) rc = rc2;
            }
            if (S->pf_done[b]) {
                K31_CUDA(cudaEventRecord(S->pf_done[b], stream));
            }
            return rc;
        }
        const int need_bracket = !S->pf_layer_active[L];
        if (need_bracket) {
            int rc = s8_tier_prefill_layer_begin(m, L, stream);
            if (rc != K31_OK) return rc;
        }
        int rc = run_moe_pair(d_ridx, d_y, 0);
        if (need_bracket) {
            int rc2 = s8_tier_prefill_layer_end(m, L, stream);
            if (rc == K31_OK) rc = rc2;
        }
        return rc;
    }

    // Fast path when 100% of experts are resident in VRAM (0 cold experts in this layer)
    if (T->n_cold_max <= 0) {
        T->stats.decode_calls++;
        return run_moe_pair(d_ridx, d_y, 0);
    }

    // Drain any stray prefill prefetch before sharing S->io on a decode step
    if (S->pf_inflight_layer >= 0) s8_tier_prefill_wave_end(m);

    const int P = M * K31_TOPK;
    const int32_t* ridx_h = h_ridx_opt;
    if (!ridx_h) {
        K31_CUDA(cudaMemcpyAsync(S->h_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        K31_CUDA(cudaStreamSynchronize(stream));
        ridx_h = S->h_ridx;
    }

    T->step_counter++;
    T->decode_step++;
    T->epoch_counter++;
    const uint64_t cur_step = T->step_counter;
    const uint64_t cur_epoch = T->epoch_counter;
    T->stats.decode_calls++;

    // Uniform exponential decay across Pool B dynamic scores
    {
        const float dec = T->policy.decay;
        float* sc = T->exp_score.data();
        const int ne = T->n_experts;
        for (int e = 0; e < ne; e++) sc[e] *= dec;
    }

    uint8_t seen[K31_E];
    memset(seen, 0, (size_t)T->n_experts);
    int32_t miss_experts[16 * K31_TOPK];
    int n_miss_experts = 0;
    int n_hit_slots = 0;

    for (int p = 0; p < P; p++) {
        const int e = ridx_h[p];
        if (e < 0) continue;
        if (e >= T->n_experts) return K31_ERR_ARG;
        if (!seen[e]) {
            seen[e] = 1;
            T->stats.lookups++;
            if (T->is_pool_a[(size_t)e]) {
                T->stats.pool_a_hits++;
            } else {
                T->exp_score[(size_t)e] += 1.0f;
                T->exp_hits[(size_t)e]++;
                const int sl = T->exp_to_slot[(size_t)e];
                if (sl >= 0) {
                    T->slots[(size_t)sl].active_epoch = cur_epoch;
                    T->slots[(size_t)sl].last_step = cur_step;
                    T->slots[(size_t)sl].hits++;
                    T->stats.ring_hits++;
                } else {
                    miss_experts[n_miss_experts++] = e;
                    T->stats.cold_misses++;
                }
            }
        }
        if (T->is_pool_a[(size_t)e] || T->exp_to_slot[(size_t)e] >= 0) n_hit_slots++;
    }

    // 0 cold misses: single pair call (exact slot-order combine!)
    if (n_miss_experts == 0) {
        return run_moe_pair(d_ridx, d_y, 0);
    }
    if (T->x3_fd < 0 || (T1 && T1->x3_fd < 0)) return K31_ERR_ARG;

    for (int p = 0; p < P; p++) {
        const int e = ridx_h[p];
        S->h_ridx_hit[p] = (e >= 0 && (T->is_pool_a[(size_t)e] || T->exp_to_slot[(size_t)e] >= 0)) ? e : -1;
    }

    int miss_cursor = 0;
    int hit_launched = 0;

    const size_t xb_rec_b = (S->cfg.base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B;
    while (miss_cursor < n_miss_experts) {
        struct miss_plan {
            int32_t  expert;
            int32_t  slot;      // >= 0 ring slot; < 0 shared stage slot -(slot + 1)
            int32_t  evicted;
            uint8_t* h_dst[2];
            uint8_t* d_dst[2];
        };
        std::vector<miss_plan> batch;
        S->dec_jobs.clear();
        int ov_used = 0;

        while (miss_cursor < n_miss_experts) {
            const int e = miss_experts[miss_cursor];
            const int ring_slot = s8t_pick_ring_slot(T, e, cur_epoch, cur_step);
            miss_plan mp;
            mp.expert = e;
            mp.evicted = -1;
            mp.h_dst[0] = mp.h_dst[1] = nullptr;
            mp.d_dst[0] = mp.d_dst[1] = nullptr;
            if (ring_slot >= 0) {
                mp.slot = ring_slot;
                mp.evicted = T->slots[(size_t)ring_slot].expert_id;
                mp.h_dst[0] = T->h_ring + (size_t)ring_slot * xb_rec_b;
                mp.d_dst[0] = T->d_ring + (size_t)ring_slot * xb_rec_b;
                if (T1) {
                    mp.h_dst[1] = T1->h_ring + (size_t)ring_slot * xb_rec_b;
                    mp.d_dst[1] = T1->d_ring + (size_t)ring_slot * xb_rec_b;
                }
                T->slots[(size_t)ring_slot].active_epoch = cur_epoch;
                if (mp.evicted >= 0) {
                    if (T->slots[(size_t)ring_slot].hits <= 1u) T->stats.wasted_evictions++;
                    T->exp_to_slot[(size_t)mp.evicted] = -1;
                    T->exp_hits[(size_t)mp.evicted] = 0u;
                    if (T1) T1->exp_to_slot[(size_t)mp.evicted] = -1;
                    T->stats.evictions++;
                }
                T->slots[(size_t)ring_slot].expert_id = e;
                T->slots[(size_t)ring_slot].last_step = cur_step;
                T->slots[(size_t)ring_slot].admit_step = T->decode_step;
                T->slots[(size_t)ring_slot].hits = 1u;
                T->exp_to_slot[(size_t)e] = ring_slot;
                if (T1) {
                    T1->slots[(size_t)ring_slot] = T->slots[(size_t)ring_slot];
                    T1->exp_to_slot[(size_t)e] = ring_slot;
                }
                T->stats.promotions++;
            } else if (ov_used < S->cfg.stage_cap) {
                mp.slot = -(ov_used + 1);
                mp.h_dst[0] = S->h_stage + (size_t)ov_used * xb_rec_b;
                mp.d_dst[0] = S->d_stage + (size_t)ov_used * xb_rec_b;
                if (T1) {
                    mp.h_dst[1] = S->h_stage + ((size_t)S->cfg.stage_cap + (size_t)ov_used) * xb_rec_b;
                    mp.d_dst[1] = S->d_stage + ((size_t)S->cfg.stage_cap + (size_t)ov_used) * xb_rec_b;
                }
                ov_used++;
                T->stats.bypass_stage++;
            } else {
                break;
            }
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = (h == 0) ? T : T1;
                s8_io_verify_job jb;
                jb.fd = Th->x3_fd;
                jb.file_off = (int64_t)e * (int64_t)xb_rec_b;
                jb.dst_host = mp.h_dst[h];
                jb.nbytes = xb_rec_b;
                jb.expect_L = L;
                jb.expect_e = e;
                jb.expect_s = Th->slice;
                jb.verify_crc = S->cfg.verify_runtime_crc;
                jb.base_bits = S->cfg.base_bits;
                S->dec_jobs.push_back(jb);
            }
            batch.push_back(mp);
            miss_cursor++;
        }
        if (batch.empty()) return K31_ERR_ARG;

        if (h_ridx_opt != nullptr || hit_launched) {
            int need_sync = (ov_used > 0);
            for (const auto& mp : batch) if (mp.evicted >= 0) { need_sync = 1; break; }
            if (need_sync) K31_CUDA(cudaStreamSynchronize(stream));
        }

        // 1) Launch async O_DIRECT NVMe reads + parallel hardware CRC64 verification across all halves RIGHT NOW
        const double t_io0 = s8t_now_ms();
        if (s8t_io_pool_submit(&S->io, S->dec_jobs.data(), (int)S->dec_jobs.size()) != K31_OK) return K31_ERR_ARG;

        // 2) Concurrently on GPU stream: execute all HIT experts across all halves while NVMe streams!
        if (!hit_launched) {
            hit_launched = 1;
            if (n_hit_slots > 0) {
                if (cudaMemcpyAsync(S->d_ridx_hit, S->h_ridx_hit, (size_t)P * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    s8t_io_pool_wait(&S->io);
                    return K31_ERR_CUDA;
                }
                int rc = run_moe_pair(S->d_ridx_hit, d_y, 0);
                if (rc != K31_OK) {
                    s8t_io_pool_wait(&S->io);
                    return rc;
                }
            } else {
                if (cudaMemsetAsync(d_y, 0, y_elems * sizeof(float), stream) != cudaSuccess) {
                    s8t_io_pool_wait(&S->io);
                    return K31_ERR_CUDA;
                }
            }
        }

        // 3) Wait for O_DIRECT + parallel CRC64 verification to finish
        if (s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;
        if (!T->x3_o_direct || (T1 && !T1->x3_o_direct)) {
            for (const auto& jb : S->dec_jobs) {
                posix_fadvise(jb.fd, (off_t)jb.file_off, (off_t)jb.nbytes, POSIX_FADV_DONTNEED);
            }
        }
        __sync_synchronize();
        T->stats.decode_io_wait_ms += (s8t_now_ms() - t_io0);
        const uint64_t nj = (uint64_t)S->dec_jobs.size();
        T->stats.nvme_bytes_read += nj * (uint64_t)xb_rec_b;
        if (S->cfg.verify_runtime_crc) T->stats.crc_checked += nj;

        // 4) Patch moe_dev.experts (and h1->moe_dev.experts in TP4) via single-DMA + single-kernel scatter
        uint8_t in_batch[K31_E];
        memset(in_batch, 0, (size_t)T->n_experts);
        for (const auto& mp : batch) in_batch[mp.expert] = 1;
        k31_moe_expert zero_ex;
        memset(&zero_ex, 0, sizeof(zero_ex));

        for (int h = 0; h < S->n_halves; h++) {
            k31_moe_layer* md = (h == 0) ? moe : moe1;
            std::vector<int32_t> upd_ids;
            std::vector<k31_moe_expert> upd_ents;
            upd_ids.reserve(batch.size() * 2);
            upd_ents.reserve(batch.size() * 2);
            for (const auto& mp : batch) {
                if (mp.evicted >= 0) {
                    upd_ids.push_back(mp.evicted);
                    upd_ents.push_back(zero_ex);
                }
                upd_ids.push_back(mp.expert);
                upd_ents.push_back((S->cfg.base_bits == 2) ? s8_x2_expert_from_rec(mp.d_dst[h]) : s8_x3_expert_from_rec(mp.d_dst[h]));
            }
            int rc = s8t_scatter_experts_async(S, md, upd_ids.data(), upd_ents.data(), (int)upd_ids.size(), stream);
            if (rc != K31_OK) return rc;
        }

        // 5) Run GPU EXL3-2/3 directly on zero-copy mapped ring / stage slots & accumulate into d_y
        for (int p = 0; p < P; p++) {
            const int e = ridx_h[p];
            S->h_ridx_miss[p] = (e >= 0 && in_batch[e]) ? e : -1;
        }
        K31_CUDA(cudaMemcpyAsync(S->d_ridx_miss, S->h_ridx_miss, (size_t)P * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));

        int rc = K31_OK;
        if (n_hit_slots == 0 && miss_cursor == (int)batch.size() && miss_cursor == n_miss_experts) {
            rc = run_moe_pair(S->d_ridx_miss, d_y, 0);
        } else {
            rc = run_moe_pair(S->d_ridx_miss, d_y, 1);
        }
        if (rc != K31_OK) return rc;

        // 6) Clear temporary bypass stage entries from moe_dev.experts (and h1->moe_dev.experts)
        if (ov_used > 0) {
            std::vector<int32_t> clr_ids;
            clr_ids.reserve((size_t)ov_used);
            for (const auto& mp : batch) if (mp.slot < 0) clr_ids.push_back(mp.expert);
            for (int h = 0; h < S->n_halves; h++) {
                k31_moe_layer* md = (h == 0) ? moe : moe1;
                rc = s8t_clear_experts_async(S, md, clr_ids.data(), (int)clr_ids.size(), stream);
                if (rc != K31_OK) return rc;
            }
            if (miss_cursor < n_miss_experts) {
                K31_CUDA(cudaStreamSynchronize(stream));
            }
        }
    }

    return K31_OK;
}

// =================================================================================================
// TP4 Two-Pass Self-Speculative In-Place Cold-Tail 1-bit Lending Arena (Zone 1: 2-bit, Zone 2: 3/4-bit)
// =================================================================================================

namespace {

static constexpr int TP2_MAX_Z1_PAIRS    = 36;  // up to 36 x 2-bit slots/layer (= 72 ultra-cold 1-bit slots; + ~59 perm 2-bit = ~95 >=2b/L!)
static constexpr int TP2_MAX_Z2_1B_SLOTS = 96;  // up to 96 ultra-cold 1-bit slots/layer (ONLY 168 rarest-routed 1-bit slots/L borrowed; 93.6% of hits untouched!)
static constexpr int TP2_MAX_Z2_PAIRS    = 49;  // up to 49 buddy pairs = 98 1-bit ARQ units/layer (~65 simultaneous 3/4-bit experts/L!)

struct tp2_z1_pair {
    int      used;
    int      owner_e;
    int      host_e[2];
    size_t   pool_a_off_h[2];
    uint64_t last_epoch;
    uint64_t vpin_step;
    float    priority;
};

struct tp2_z2_pair {
    int      mode;          // 0 = free, 1 = up to two 3-bit R1 experts, 2 = one 4-bit R2 expert
    int      owner_e[2];
    uint64_t last_epoch[2];
    float    priority[2];
};

struct tp2_layer_arena {
    int         enabled;
    int         arq_bound;
    int         any_dirty;
    int         z1_pairs;
    int         z2_pairs;
    int         z2_units;
    int         z2_1b_slots;
    size_t      rel_gu_d1, rel_dn_d1, rel_gu_d1s, rel_dn_d1s;
    tp2_z1_pair z1[TP2_MAX_Z1_PAIRS];
    tp2_z2_pair z2[TP2_MAX_Z2_PAIRS];
    size_t      z2_base_off_h[2];
    int         z2_exps[TP2_MAX_Z2_1B_SLOTS];
    uint32_t*   d_gu_d1[2];
    __half*     d_gu_d1s[2];
    uint32_t*   d_dn_d1[2];
    __half*     d_dn_d1s[2];
    float       ewma[K31_E];
    int16_t     z1_of_exp[K31_E];
    uint16_t    borrow_ref[K31_E];
    uint8_t     dirty_1b[K31_E];
    uint8_t     zeroed_in_moe[K31_E];
};

static constexpr int TP2_PFC_CAP          = 336;
static constexpr int TP2_PFC_SCRATCH_CAP  = 32;

struct tp2_pfc_slot {
    int8_t   state; // 0 = FREE, 1 = INFLIGHT, 2 = READY, 3 = DMA_INFLIGHT
    int8_t   kind;  // -1 = X1, 0 = X2, 1 = R1, 2 = R2
    int16_t  L;
    int16_t  e;
    uint64_t epoch;
    uint64_t gen;
};

struct tp2_global_arena {
    int      inited = 0;
    int      n_enabled_layers = 0;
    int      n_arq_bound_layers = 0;
    int      tot_z1_cap = 0;
    int      tot_z2_cap = 0;
    uint8_t* d_zero_x1 = nullptr;
    int      sw_gu = 0, ss_gu = 0, sw_dn = 0, ss_dn = 0, is_234 = 0;
    uint64_t epoch = 1;
    uint64_t vpin_clock = 1;
    int      in_2pass = 0;
    int      in_draft = 0;
    int      in_verify = 0;
    int      ov_active = 1;
    int      is_chunk_begin = 0;
    int      branch_cap_per_l = 0;
    int      draft_severe_unavail = 0;
    uint64_t draft_w_tot = 0, draft_w_34b = 0, draft_w_ge2b = 0, draft_w_unavail = 0;
    int      mid_x2_prom = 0, mid_arq_prom = 0;
    uint16_t draft_picks[K31_LAYERS * K31_E];
    uint16_t draft_hit_cnt[K31_LAYERS * K31_E];
    uint8_t  draft_top8_hit[K31_LAYERS * K31_E];
    uint8_t  vmiss[K31_LAYERS * K31_E];
    tp2_layer_arena L[K31_LAYERS];
    std::unordered_map<std::string, std::pair<int, int>> arq_fds; // path -> {fd, is_odirect}

    // Async sub-step NVMe O_DIRECT + CRC64 prefetch cache (uses S->h_x1_pf[0..eff_cap-1], scratch at tail)
    int      pfc_inited = 0;
    int      pfc_wave_active = 0;
    int      pfc_dma_pending = 0;
    cudaEvent_t pfc_dma_ev = nullptr;
    uint64_t pfc_gen = 0;
    tp2_pfc_slot pfc[TP2_PFC_CAP];
    int16_t  pfc_idx[4][K31_LAYERS][K31_E];
    std::vector<int> pfc_wave_slots;
    std::vector<s8_io_verify_job> pfc_io_jobs;
    uint64_t pfc_hits = 0;
    uint64_t pfc_misses = 0;
    uint64_t pfc_waves = 0;
};

static tp2_global_arena g_tp2_arena;

static inline size_t tp2_align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static int tp2_get_arq_fd(const char* path, int* out_odirect) {
    if (!path || !*path) return -1;
    std::string key(path);
    auto it = g_tp2_arena.arq_fds.find(key);
    if (it != g_tp2_arena.arq_fds.end()) {
        if (out_odirect) *out_odirect = it->second.second;
        return it->second.first;
    }
    int od = 1;
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
        od = 0;
        fd = open(path, O_RDONLY | O_CLOEXEC);
    }
    if (fd >= 0) {
        g_tp2_arena.arq_fds[key] = std::make_pair(fd, od);
    }
    if (out_odirect) *out_odirect = od;
    return fd;
}

static void tp2_z2_collect_host_slots(const tp2_layer_arena& al, int u1_base, int mult, int* out_idx, int* out_n) {
    *out_n = 0;
    if (u1_base < 0 || mult <= 0 || u1_base + mult > al.z2_units) return;
    const size_t s_gu  = al.rel_gu_d1  + (size_t)u1_base * 6u * (size_t)g_tp2_arena.sw_gu * 4u;
    const size_t e_gu  = al.rel_gu_d1  + (size_t)(u1_base + mult) * 6u * (size_t)g_tp2_arena.sw_gu * 4u;
    const size_t s_dn  = al.rel_dn_d1  + (size_t)u1_base * 28u * (size_t)g_tp2_arena.sw_dn * 4u;
    const size_t e_dn  = al.rel_dn_d1  + (size_t)(u1_base + mult) * 28u * (size_t)g_tp2_arena.sw_dn * 4u;
    const size_t s_gus = al.rel_gu_d1s + (size_t)u1_base * 6u * (size_t)g_tp2_arena.ss_gu * 2u;
    const size_t e_gus = al.rel_gu_d1s + (size_t)(u1_base + mult) * 6u * (size_t)g_tp2_arena.ss_gu * 2u;
    const size_t s_dns = al.rel_dn_d1s + (size_t)u1_base * 28u * (size_t)g_tp2_arena.ss_dn * 2u;
    const size_t e_dns = al.rel_dn_d1s + (size_t)(u1_base + mult) * 28u * (size_t)g_tp2_arena.ss_dn * 2u;

    const size_t ranges[4][2] = {{s_gu, e_gu}, {s_dn, e_dn}, {s_gus, e_gus}, {s_dns, e_dns}};
    uint8_t seen[TP2_MAX_Z2_1B_SLOTS];
    memset(seen, 0, sizeof(seen));
    for (int r = 0; r < 4; r++) {
        if (ranges[r][1] <= ranges[r][0]) continue;
        int lo = (int)(ranges[r][0] / K31_S8_X1_PAYLOAD_B);
        int hi = (int)((ranges[r][1] - 1u) / K31_S8_X1_PAYLOAD_B);
        if (lo < 0) lo = 0;
        if (hi >= al.z2_1b_slots) hi = al.z2_1b_slots - 1;
        for (int idx = lo; idx <= hi; idx++) {
            if (!seen[idx]) {
                seen[idx] = 1;
                out_idx[(*out_n)++] = idx;
            }
        }
    }
}

struct tp2_layer_patch_buf {
    int16_t        pos[K31_E];
    int32_t        ids[K31_E];
    uint8_t        fmts[K31_E];
    k31_moe_expert ents[2][K31_E];
    int            n;
    void reset() {
        memset(pos, -1, sizeof(pos));
        n = 0;
    }
    void set(int e, const k31_moe_expert& e0, const k31_moe_expert& e1, uint8_t fmt) {
        int p = pos[e];
        if (p < 0) {
            p = n++;
            pos[e] = (int16_t)p;
            ids[p] = e;
        }
        fmts[p] = fmt;
        ents[0][p] = e0;
        ents[1][p] = e1;
    }
};

static void tp2_queue_base_state(const s8_tier_model* S, int L, int e, tp2_layer_patch_buf* pb) {
    tp2_layer_arena& al = g_tp2_arena.L[L];
    if (S->x2_resident[(size_t)L * K31_E + (size_t)e]) {
        al.zeroed_in_moe[e] = 0;
        return;
    }
    const s8_layer_tier* T0 = S->layers[L];
    const s8_layer_tier* T1 = (S->n_halves == 2) ? S->layers_h1[L] : nullptr;
    const k31_moe_expert ex0 = s8t_x1_base_entry(S, T0, L, e);
    const k31_moe_expert ex1 = T1 ? s8t_x1_base_entry(S, T1, L, e) : ex0;
    al.zeroed_in_moe[e] = (al.borrow_ref[e] > 0 || al.dirty_1b[e]) ? 1 : 0;
    pb->set(e, ex0, ex1, K31_EXP_FMT_GTCQ32);
}

static int tp2_flush_layer_patches(k31_model* m, s8_tier_model* S, int L,
                                   const tp2_layer_patch_buf& pb, cudaStream_t stream) {
    if (pb.n <= 0) return K31_OK;
    for (int h = 0; h < S->n_halves; h++) {
        k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
        if (k31_moe_layer_update_experts(md, pb.ids, pb.ents[h], pb.fmts, pb.n, stream) != K31_OK)
            return K31_ERR_CUDA;
    }
    return K31_OK;
}

static void tp2_evict_z2_expert(k31_model* m, int L, int target_e, uint8_t* dirty_rtab) {
    tp2_layer_arena& al = g_tp2_arena.L[L];
    if (!al.enabled || !al.arq_bound) return;
    for (int p = 0; p < al.z2_pairs; p++) {
        tp2_z2_pair& zp = al.z2[p];
        if (zp.mode == 2 && zp.owner_e[0] == target_e) {
            arq_2pass_unbind_ext_expert(m, L, target_e);
            dirty_rtab[L] = 1;
            int idxs[16], n_idx = 0;
            tp2_z2_collect_host_slots(al, 2 * p, 2, idxs, &n_idx);
            for (int i = 0; i < n_idx; i++) {
                const int ev = al.z2_exps[idxs[i]];
                if (al.borrow_ref[ev] > 0) al.borrow_ref[ev]--;
            }
            zp = {0, {-1, -1}, {0, 0}, {0.0f, 0.0f}};
            return;
        } else if (zp.mode == 1) {
            for (int sub = 0; sub < 2; sub++) {
                if (zp.owner_e[sub] == target_e) {
                    arq_2pass_unbind_ext_expert(m, L, target_e);
                    dirty_rtab[L] = 1;
                    int idxs[16], n_idx = 0;
                    tp2_z2_collect_host_slots(al, 2 * p + sub, 1, idxs, &n_idx);
                    for (int i = 0; i < n_idx; i++) {
                        const int ev = al.z2_exps[idxs[i]];
                        if (al.borrow_ref[ev] > 0) al.borrow_ref[ev]--;
                    }
                    zp.owner_e[sub] = -1;
                    zp.last_epoch[sub] = 0;
                    zp.priority[sub] = 0.0f;
                    if (zp.owner_e[0] < 0 && zp.owner_e[1] < 0) zp.mode = 0;
                    return;
                }
            }
        }
    }
}

} // namespace

static int s8t_tp2_unbind_z2_if_ext(k31_model* m, int L, int e, cudaStream_t stream) {
    if (!m || !g_tp2_arena.inited || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return K31_OK;
    if (!g_tp2_arena.L[L].enabled || !g_tp2_arena.L[L].arq_bound) return K31_OK;
    int am = 0, rt = 0, asl = -1;
    if (arq_2pass_expert_state(m, L, e, &am, &rt, &asl) && asl == -4) {
        uint8_t drt[K31_LAYERS];
        memset(drt, 0, sizeof(drt));
        tp2_evict_z2_expert(m, L, e, drt);
        if (drt[L] && arq_2pass_sync_dirty_rtab(m, drt, stream) != 0) return K31_ERR_CUDA;
    }
    return K31_OK;
}

static void s8t_tp2_init_layer(s8_tier_model* S, int L, const std::vector<int>& warm_1b_sorted, int is_tail_only) {
    if (!S || L < 1 || L >= K31_LAYERS) return;
    if (!g_tp2_arena.inited) {
        g_tp2_arena.inited = 1;
        g_tp2_arena.n_enabled_layers = 0;
        g_tp2_arena.n_arq_bound_layers = 0;
        g_tp2_arena.tot_z1_cap = 0;
        g_tp2_arena.tot_z2_cap = 0;
        g_tp2_arena.epoch = 1;
        g_tp2_arena.vpin_clock = 1;
        g_tp2_arena.in_2pass = 0;
        g_tp2_arena.in_draft = 0;
        g_tp2_arena.in_verify = 0;
        g_tp2_arena.is_chunk_begin = 0;
        memset(g_tp2_arena.draft_picks, 0, sizeof(g_tp2_arena.draft_picks));
        memset(g_tp2_arena.draft_hit_cnt, 0, sizeof(g_tp2_arena.draft_hit_cnt));
        memset(g_tp2_arena.draft_top8_hit, 0, sizeof(g_tp2_arena.draft_top8_hit));
        memset(g_tp2_arena.vmiss, 0, sizeof(g_tp2_arena.vmiss));
        for (int l = 0; l < K31_LAYERS; l++) {
            memset(&g_tp2_arena.L[l], 0, sizeof(tp2_layer_arena));
        }
        if (cudaMalloc((void**)&g_tp2_arena.d_zero_x1, K31_S8_X1_PAYLOAD_B) == cudaSuccess) {
            cudaMemset(g_tp2_arena.d_zero_x1, 0, K31_S8_X1_PAYLOAD_B);
        }
    }
    tp2_layer_arena& al = g_tp2_arena.L[L];
    memset(&al, 0, sizeof(al));
    memset(al.z1_of_exp, -1, sizeof(al.z1_of_exp));
    const int n_1b = (int)warm_1b_sorted.size();
    if (!g_tp2_arena.d_zero_x1 || (is_tail_only ? (n_1b < 168) : (n_1b < 384))) return;

    const s8_layer_tier* T0 = S->layers[L];
    const s8_layer_tier* T1 = (S->n_halves == 2) ? S->layers_h1[L] : nullptr;
    if (!T0 || !T0->d_pool_a) return;

    if (is_tail_only || n_1b >= 512) {
        al.z1_pairs    = 36;  // 72 ultra-cold 1-bit slots (+ ~59 perm/dyn 2-bit = ~95 simultaneous >=2b/L!)
        al.z2_pairs    = 49;  // 49 4-bit pairs / 98 3-bit units (~65 simultaneous 3/4-bit experts/layer!)
        al.z2_units    = 98;
        al.z2_1b_slots = 96;  // ONLY 168 rarest-routed 1-bit slots/layer borrowed (top ~728 [81.3%] experts = 93.6% of hits untouched!)
    } else {
        al.z1_pairs    = 32;  // 64 ultra-cold 1-bit slots
        al.z2_pairs    = 40;  // 40 4-bit pairs / 80 3-bit units
        al.z2_units    = 80;
        al.z2_1b_slots = 80;  // 144 rarest-routed 1-bit slots/layer
    }
    const int tail_1b = al.z1_pairs * 2 + al.z2_1b_slots;
    const int head_1b = n_1b - tail_1b;

    for (int p = 0; p < al.z1_pairs; p++) {
        const int e0 = warm_1b_sorted[(size_t)(head_1b + 2 * p)];
        const int e1 = warm_1b_sorted[(size_t)(head_1b + 2 * p + 1)];
        al.z1[p].used = 0;
        al.z1[p].owner_e = -1;
        al.z1[p].host_e[0] = e0;
        al.z1[p].host_e[1] = e1;
        al.z1[p].pool_a_off_h[0] = T0->pool_a_off[(size_t)e0];
        al.z1[p].pool_a_off_h[1] = T1 ? T1->pool_a_off[(size_t)e0] : al.z1[p].pool_a_off_h[0];
        al.z1[p].last_epoch = 0;
        al.z1[p].vpin_step = 0;
        al.z1[p].priority = 0.0f;
    }
    const int z2_start = head_1b + 2 * al.z1_pairs;
    al.z2_base_off_h[0] = T0->pool_a_off[(size_t)warm_1b_sorted[(size_t)z2_start]];
    al.z2_base_off_h[1] = T1 ? T1->pool_a_off[(size_t)warm_1b_sorted[(size_t)z2_start]] : al.z2_base_off_h[0];
    for (int i = 0; i < al.z2_1b_slots; i++) {
        al.z2_exps[i] = warm_1b_sorted[(size_t)(z2_start + i)];
    }
    for (int p = 0; p < al.z2_pairs; p++) {
        al.z2[p] = {0, {-1, -1}, {0, 0}, {0.0f, 0.0f}};
    }
    al.enabled = 1;
    g_tp2_arena.n_enabled_layers++;
    g_tp2_arena.tot_z1_cap += al.z1_pairs;
}

static void s8t_tp2_free(void) {
    for (auto& kv : g_tp2_arena.arq_fds) {
        if (kv.second.first >= 0) close(kv.second.first);
    }
    g_tp2_arena.arq_fds.clear();
    if (g_tp2_arena.pfc_dma_ev) {
        cudaEventDestroy(g_tp2_arena.pfc_dma_ev);
        g_tp2_arena.pfc_dma_ev = nullptr;
    }
    g_tp2_arena.pfc_dma_pending = 0;
    if (g_tp2_arena.d_zero_x1) {
        cudaFree(g_tp2_arena.d_zero_x1);
        g_tp2_arena.d_zero_x1 = nullptr;
    }
    g_tp2_arena.inited = 0;
    g_tp2_arena.n_enabled_layers = 0;
    g_tp2_arena.n_arq_bound_layers = 0;
}

static k31_moe_expert s8t_x1_base_entry(const s8_tier_model* S, const s8_layer_tier* Th, int L, int e) {
    if (g_tp2_arena.inited && g_tp2_arena.d_zero_x1 &&
        L >= 1 && L < K31_LAYERS && e >= 0 && e < K31_E) {
        const tp2_layer_arena& al = g_tp2_arena.L[L];
        if (al.enabled && (al.borrow_ref[e] > 0 || al.dirty_1b[e])) {
            return s8_x1_expert_from_rec(g_tp2_arena.d_zero_x1);
        }
    }
    if (s8t_lm_active(S) && L >= 1 && L < K31_LAYERS && e >= 0 && e < K31_E) {
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (k < g_s8_lm.is_arena_tail.size() && g_s8_lm.is_arena_tail[k]) {
            return s8_x1_expert_from_rec(Th->d_pool_a + Th->pool_a_off[(size_t)e]);
        }
        const int32_t x1_sid = (k < g_s8_lm.x1_exp_slot.size()) ? g_s8_lm.x1_exp_slot[k] : -1;
        if (x1_sid >= 0 && x1_sid < g_s8_lm.x1_cap) {
            const uint8_t* dp0 = s8t_lm_x1_slot_dev_ptr(x1_sid, 0);
            if (Th == S->layers_h1[L] && S->h1_scale_dedup) {
                return s8_x1_expert_from_compact_h1(s8t_lm_x1_slot_dev_ptr(x1_sid, 1), dp0);
            }
            return s8_x1_expert_from_rec((Th == S->layers_h1[L]) ? s8t_lm_x1_slot_dev_ptr(x1_sid, 1) : dp0);
        }
        if (g_tp2_arena.d_zero_x1) {
            static int logged_bad_x1 = 0;
            if (!logged_bad_x1) {
                logged_bad_x1 = 1;
                fprintf(stderr, "s8_tier_x1: WARNING s8t_x1_base_entry called on shadow-free X2 expert L%02d e%d (x1_sid=%d)\n",
                        L, e, x1_sid);
            }
            return s8_x1_expert_from_rec(g_tp2_arena.d_zero_x1);
        }
    }
    if (S && L >= 1 && L < K31_LAYERS && Th == S->layers_h1[L] &&
        (size_t)e < Th->is_compact_h1.size() && Th->is_compact_h1[(size_t)e] && S->layers[L]) {
        const s8_layer_tier* T0 = S->layers[L];
        return s8_x1_expert_from_compact_h1(Th->d_pool_a + Th->pool_a_off[(size_t)e],
                                            T0->d_pool_a + T0->pool_a_off[(size_t)e]);
    }
    return s8_x1_expert_from_rec(Th->d_pool_a + Th->pool_a_off[(size_t)e]);
}

int s8_tier_is_x1_unavailable(const s8_tier_model* S, int L, int e) {
    if (!S || !S->is_x1_mode || !g_tp2_arena.inited || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return 0;
    if (s8_tier_is_x2_resident(S, L, e)) return 0;
    const tp2_layer_arena& al = g_tp2_arena.L[L];
    return (al.enabled && (al.borrow_ref[e] > 0 || al.dirty_1b[e])) ? 1 : 0;
}

void s8_tier_2pass_ext_arq_caps(const s8_tier_model* S, int* out_ext_r2, int* out_ext_r1) {
    if (out_ext_r2) *out_ext_r2 = 0;
    if (out_ext_r1) *out_ext_r1 = 0;
    if (!S || !S->is_x1_mode || !g_tp2_arena.inited || g_tp2_arena.n_arq_bound_layers <= 0) return;
    int act_r2 = 0, act_r1 = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        const tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!al.enabled || !al.arq_bound) continue;
        for (int p = 0; p < al.z2_pairs; p++) {
            if (al.z2[p].mode == 2) act_r2++;
            else if (al.z2[p].mode == 1) {
                if (al.z2[p].owner_e[0] >= 0) act_r1++;
                if (al.z2[p].owner_e[1] >= 0) act_r1++;
            }
        }
    }
    if (act_r2 > 0 || act_r1 > 0) {
        if (out_ext_r2) *out_ext_r2 = g_tp2_arena.tot_z2_cap;
        if (out_ext_r1) *out_ext_r1 = std::max(act_r1, 0);
    }
}

void s8_tier_x1_arena_bind_arq(k31_model* m) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited) return;
    s8_tier_model* S = m->s8;
    int sw_gu = 0, ss_gu = 0, sw_dn = 0, ss_dn = 0, is_234 = 0;
    if (!arq_2pass_get_pool_strides(m, &sw_gu, &ss_gu, &sw_dn, &ss_dn, &is_234)) return;

    g_tp2_arena.sw_gu = sw_gu; g_tp2_arena.ss_gu = ss_gu;
    g_tp2_arena.sw_dn = sw_dn; g_tp2_arena.ss_dn = ss_dn;
    g_tp2_arena.is_234 = is_234;
    g_tp2_arena.n_arq_bound_layers = 0;
    g_tp2_arena.tot_z2_cap = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!al.enabled || !S->layers[L]) continue;
        const size_t u_cap      = (size_t)al.z2_units;
        const size_t len_gu_d1  = u_cap * 6u  * (size_t)sw_gu * 4u;
        const size_t len_dn_d1  = u_cap * 28u * (size_t)sw_dn * 4u;
        const size_t len_gu_d1s = u_cap * 6u  * (size_t)ss_gu * 2u;
        const size_t len_dn_d1s = u_cap * 28u * (size_t)ss_dn * 2u;

        al.rel_gu_d1  = 0;
        al.rel_dn_d1  = tp2_align256(al.rel_gu_d1 + len_gu_d1);
        al.rel_gu_d1s = tp2_align256(al.rel_dn_d1 + len_dn_d1);
        al.rel_dn_d1s = tp2_align256(al.rel_gu_d1s + len_gu_d1s);
        const size_t z2_cap_b = (size_t)al.z2_1b_slots * K31_S8_X1_PAYLOAD_B;
        if (al.rel_dn_d1s + len_dn_d1s > z2_cap_b) continue;

        for (int h = 0; h < S->n_halves; h++) {
            s8_layer_tier* Th = (h == 0) ? S->layers[L] : S->layers_h1[L];
            k31_moe_layer* md = (h == 0) ? &m->L[L].moe_dev : &m->L[L].h1->moe_dev;
            uint8_t* z2p = Th->d_pool_a + al.z2_base_off_h[h];
            al.d_gu_d1[h]  = reinterpret_cast<uint32_t*>(z2p + al.rel_gu_d1);
            al.d_dn_d1[h]  = reinterpret_cast<uint32_t*>(z2p + al.rel_dn_d1);
            al.d_gu_d1s[h] = reinterpret_cast<__half*>(z2p + al.rel_gu_d1s);
            al.d_dn_d1s[h] = reinterpret_cast<__half*>(z2p + al.rel_dn_d1s);
            k31_moe_set_arq_ext_pool(md, al.d_gu_d1[h], al.d_gu_d1s[h], al.d_dn_d1[h], al.d_dn_d1s[h]);
        }
        al.arq_bound = 1;
        g_tp2_arena.n_arq_bound_layers++;
        g_tp2_arena.tot_z2_cap += al.z2_pairs;
    }
    if (m->rank == 0 && g_tp2_arena.n_arq_bound_layers > 0) {
        fprintf(stderr,
                "[rank 0] s8_tier_x1: 2-pass Cold-Tail Arena bound across %d MoE layers "
                "(Zone1=+%d x 2b [up to %d/L], Zone2=+%d x 4b [up to %d/L] / +%d x 3b, 0.0 MB extra VRAM)\n",
                g_tp2_arena.n_arq_bound_layers,
                g_tp2_arena.tot_z1_cap, TP2_MAX_Z1_PAIRS,
                g_tp2_arena.tot_z2_cap, TP2_MAX_Z2_PAIRS, g_tp2_arena.tot_z2_cap * 2);
    }
}

static void tp2_pfc_ensure_init(void) {
    if (g_tp2_arena.pfc_inited) return;
    memset(g_tp2_arena.pfc, 0, sizeof(g_tp2_arena.pfc));
    memset(g_tp2_arena.pfc_idx, 0xFF, sizeof(g_tp2_arena.pfc_idx)); // -1 everywhere
    g_tp2_arena.pfc_wave_active = 0;
    g_tp2_arena.pfc_dma_pending = 0;
    if (!g_tp2_arena.pfc_dma_ev) {
        cudaEventCreateWithFlags(&g_tp2_arena.pfc_dma_ev, cudaEventDisableTiming);
    }
    g_tp2_arena.pfc_wave_slots.clear();
    g_tp2_arena.pfc_io_jobs.clear();
    g_tp2_arena.pfc_inited = 1;
}

static void tp2_pfc_reclaim_dma(bool wait_blocking) {
    if (!g_tp2_arena.pfc_inited || !g_tp2_arena.pfc_dma_pending) return;
    if (g_tp2_arena.pfc_dma_ev) {
        if (wait_blocking) {
            cudaEventSynchronize(g_tp2_arena.pfc_dma_ev);
        } else if (cudaEventQuery(g_tp2_arena.pfc_dma_ev) != cudaSuccess) {
            return;
        }
    }
    for (int sl = 0; sl < TP2_PFC_CAP; sl++) {
        if (g_tp2_arena.pfc[sl].state == 3) {
            g_tp2_arena.pfc[sl].state = 0;
        }
    }
    g_tp2_arena.pfc_dma_pending = 0;
}

static inline void tp2_pfc_mark_dma_busy(int sl) {
    if (!g_tp2_arena.pfc_inited || sl < 0 || sl >= TP2_PFC_CAP) return;
    tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
    const int ki = (int)ps.kind + 1;
    if (ki >= 0 && ki < 4 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
        if (g_tp2_arena.pfc_idx[ki][ps.L][ps.e] == sl) g_tp2_arena.pfc_idx[ki][ps.L][ps.e] = -1;
    }
    ps.state = 3;
}

static int tp2_pfc_reap(s8_tier_model* S, bool wait_blocking) {
    if (!g_tp2_arena.pfc_inited || !g_tp2_arena.pfc_wave_active) return 1;
    if (!S) return 0;
    int err = 0;
    if (wait_blocking) {
        err = (s8t_io_pool_wait(&S->io) != K31_OK) ? 1 : 0;
    } else {
        int done = 0;
        if (s8t_io_pool_try_reap(&S->io, &done, &err) != K31_OK) err = 1;
        if (!done) return 0;
    }
    for (int sl : g_tp2_arena.pfc_wave_slots) {
        if (sl < 0 || sl >= TP2_PFC_CAP) continue;
        tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        const int ki = (int)ps.kind + 1;
        if (err == 0 && ps.state == 1 && ki >= 0 && ki < 4 &&
            ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
            ps.state = 2; // PFC_READY
            g_tp2_arena.pfc_idx[ki][ps.L][ps.e] = (int16_t)sl;
        } else {
            if (ki >= 0 && ki < 4 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
                if (g_tp2_arena.pfc_idx[ki][ps.L][ps.e] == sl) g_tp2_arena.pfc_idx[ki][ps.L][ps.e] = -1;
            }
            ps.state = 0;
        }
    }
    g_tp2_arena.pfc_wave_slots.clear();
    g_tp2_arena.pfc_wave_active = 0;
    return 1;
}

static void tp2_pfc_invalidate(s8_tier_model* S) {
    if (!g_tp2_arena.pfc_inited) return;
    if (S && g_tp2_arena.pfc_wave_active) {
        tp2_pfc_reap(S, true);
    }
    tp2_pfc_reclaim_dma(true);
    for (int sl = 0; sl < TP2_PFC_CAP; sl++) {
        tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        if (ps.state != 0) {
            const int ki = (int)ps.kind + 1;
            if (ki >= 0 && ki < 4 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
                if (g_tp2_arena.pfc_idx[ki][ps.L][ps.e] == sl) g_tp2_arena.pfc_idx[ki][ps.L][ps.e] = -1;
            }
            ps.state = 0;
        }
    }
}

static inline int tp2_pfc_lookup(int kind, int L, int e) {
    if (!g_tp2_arena.pfc_inited) return -1;
    const int ki = kind + 1;
    if (ki < 0 || ki >= 4 || L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return -1;
    const int sl = (int)g_tp2_arena.pfc_idx[ki][L][e];
    if (sl >= 0 && sl < TP2_PFC_CAP && g_tp2_arena.pfc[sl].state == 2 &&
        g_tp2_arena.pfc[sl].kind == kind && g_tp2_arena.pfc[sl].L == L && g_tp2_arena.pfc[sl].e == e) {
        return sl;
    }
    return -1;
}

static inline void tp2_pfc_free_slot(int sl) {
    if (!g_tp2_arena.pfc_inited || sl < 0 || sl >= TP2_PFC_CAP) return;
    tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
    const int ki = (int)ps.kind + 1;
    if (ki >= 0 && ki < 4 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
        if (g_tp2_arena.pfc_idx[ki][ps.L][ps.e] == sl) g_tp2_arena.pfc_idx[ki][ps.L][ps.e] = -1;
    }
    ps.state = 0;
}

static int tp2_pfc_alloc_slot(int eff_cap, uint64_t cur_ep, uint64_t cur_gen, int scan_L_lo, int scan_L_hi) {
    tp2_pfc_reclaim_dma(false);
    if (eff_cap > TP2_PFC_CAP) eff_cap = TP2_PFC_CAP;
    for (int sl = 0; sl < eff_cap; sl++) {
        if (g_tp2_arena.pfc[sl].state == 0) return sl;
    }
    int best_sl = -1;
    uint64_t best_ep = ~0ULL;
    for (int sl = 0; sl < eff_cap; sl++) {
        const tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        if (ps.state == 2 && ps.epoch < cur_ep) {
            if (best_sl < 0 || ps.epoch < best_ep) {
                best_sl = sl;
                best_ep = ps.epoch;
            }
        }
    }
    if (best_sl >= 0) {
        tp2_pfc_free_slot(best_sl);
        return best_sl;
    }
    // Reclaim any earlier sub-step prefetch from cur_ep in [scan_L_lo..scan_L_hi] no longer selected in cur_gen
    uint64_t best_gen = ~0ULL;
    for (int sl = 0; sl < eff_cap; sl++) {
        const tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        if (ps.state == 2 && ps.epoch == cur_ep && ps.gen < cur_gen &&
            ps.L >= scan_L_lo && ps.L <= scan_L_hi) {
            if (best_sl < 0 || ps.gen < best_gen) {
                best_sl = sl;
                best_gen = ps.gen;
            }
        }
    }
    if (best_sl >= 0) tp2_pfc_free_slot(best_sl);
    return best_sl;
}

static int tp2_flush_all_layer_patches(k31_model* m, s8_tier_model* S,
                                       const std::vector<tp2_layer_patch_buf>& pbs,
                                       cudaStream_t stream) {
    if (!S->h_x1_patch_ids || !S->d_x1_patch_ids) {
        for (int L = 1; L < K31_LAYERS; L++) {
            if (pbs[(size_t)L].n > 0) {
                int frc = tp2_flush_layer_patches(m, S, L, pbs[(size_t)L], stream);
                if (frc != K31_OK) return frc;
            }
        }
        return K31_OK;
    }
    const int cap_per_h = (S->n_halves == 2) ? (2 * K31_E) : (4 * K31_E);
    struct lspan { int L; int off; int n; };
    std::vector<lspan> spans;
    spans.reserve(K31_LAYERS);
    int cur_off = 0;

    auto flush_spans = [&]() -> int {
        if (cur_off <= 0) return K31_OK;
        for (int h = 0; h < S->n_halves; h++) {
            const size_t hbase = (size_t)(h * cap_per_h);
            K31_CUDA(cudaMemcpyAsync(S->d_x1_patch_ids  + hbase, S->h_x1_patch_ids  + hbase, (size_t)cur_off * sizeof(int32_t),        cudaMemcpyHostToDevice, stream));
            K31_CUDA(cudaMemcpyAsync(S->d_x1_patch_ents + hbase, S->h_x1_patch_ents + hbase, (size_t)cur_off * sizeof(k31_moe_expert), cudaMemcpyHostToDevice, stream));
            K31_CUDA(cudaMemcpyAsync(S->d_x1_patch_fmts + hbase, S->h_x1_patch_fmts + hbase, (size_t)cur_off * sizeof(uint8_t),        cudaMemcpyHostToDevice, stream));
            for (const lspan& sp : spans) {
                k31_moe_layer* moe = (h == 0) ? &m->L[sp.L].moe_dev : &m->L[sp.L].h1->moe_dev;
                const int blk = 128;
                const int grd = (sp.n + blk - 1) / blk;
                s8t_k_scatter_experts_fmt<<<grd, blk, 0, stream>>>(
                    const_cast<k31_moe_expert*>(moe->experts),
                    const_cast<uint8_t*>(moe->exp_fmt),
                    S->d_x1_patch_ids  + hbase + sp.off,
                    S->d_x1_patch_ents + hbase + sp.off,
                    S->d_x1_patch_fmts + hbase + sp.off,
                    sp.n);
                K31_CUDA(cudaGetLastError());
            }
        }
        spans.clear();
        cur_off = 0;
        return K31_OK;
    };

    for (int L = 1; L < K31_LAYERS; L++) {
        const tp2_layer_patch_buf& pb = pbs[(size_t)L];
        if (pb.n <= 0) continue;
        if (cur_off + pb.n > cap_per_h) {
            int frc = flush_spans();
            if (frc != K31_OK) return frc;
            K31_CUDA(cudaStreamSynchronize(stream));
        }
        for (int h = 0; h < S->n_halves; h++) {
            const size_t dst = (size_t)(h * cap_per_h + cur_off);
            memcpy(S->h_x1_patch_ids  + dst, pb.ids,     (size_t)pb.n * sizeof(int32_t));
            memcpy(S->h_x1_patch_ents + dst, pb.ents[h], (size_t)pb.n * sizeof(k31_moe_expert));
            memcpy(S->h_x1_patch_fmts + dst, pb.fmts,    (size_t)pb.n * sizeof(uint8_t));
        }
        spans.push_back({L, cur_off, pb.n});
        cur_off += pb.n;
    }
    return flush_spans();
}

static int s8t_tp2_restore_1b_experts_layer(k31_model* m, int L, const int* exps, int n_exps, cudaStream_t stream) {
    if (!m || !m->s8 || n_exps <= 0) return K31_OK;
    s8_tier_model* S = m->s8;
    tp2_pfc_invalidate(S);
    tp2_layer_arena& al = g_tp2_arena.L[L];
    if (!al.enabled || !S->h_x1_pf || S->x1_pf_cap <= 0 || S->io.n_threads <= 0) return K31_ERR_ARG;

    uint8_t dirty_rtab[K31_LAYERS];
    memset(dirty_rtab, 0, sizeof(dirty_rtab));
    tp2_layer_patch_buf pb;
    pb.reset();

    // Evict any Zone-1 or Zone-2 occupant currently borrowing bytes of the target 1-bit experts
    uint8_t want_mask[K31_E];
    memset(want_mask, 0, sizeof(want_mask));
    for (int i = 0; i < n_exps; i++) want_mask[exps[i]] = 1;

    for (int p = 0; p < al.z1_pairs; p++) {
        tp2_z1_pair& zp = al.z1[p];
        if (!zp.used) continue;
        if (want_mask[zp.host_e[0]] || want_mask[zp.host_e[1]]) {
            const int oe = zp.owner_e;
            if (oe >= 0) {
                if (arq_expert_holds_residual(m, L, oe)) {
                    tp2_evict_z2_expert(m, L, oe, dirty_rtab);
                    arq_2pass_unbind_ext_expert(m, L, oe);
                    dirty_rtab[L] = 1;
                }
                const size_t ko = (size_t)L * K31_E + (size_t)oe;
                if (S->x2_exp_slot[ko] == -4) {
                    S->x2_resident[ko] = 0;
                    S->x2_exp_slot[ko] = -1;
                    S->x2_stat_evictions++;
                }
            }
            for (int j = 0; j < 2; j++) {
                if (al.borrow_ref[zp.host_e[j]] > 0) al.borrow_ref[zp.host_e[j]]--;
            }
            if (oe >= 0) al.z1_of_exp[oe] = -1;
            zp.used = 0;
            zp.owner_e = -1;
            if (oe >= 0) tp2_queue_base_state(S, L, oe, &pb);
        }
    }

    if (al.arq_bound) {
        for (int p = 0; p < al.z2_pairs; p++) {
            tp2_z2_pair& zp = al.z2[p];
            if (zp.mode == 0) continue;
            int idxs[16], n_idx = 0, hit = 0;
            tp2_z2_collect_host_slots(al, 2 * p, 2, idxs, &n_idx);
            for (int i = 0; i < n_idx; i++) if (want_mask[al.z2_exps[idxs[i]]]) { hit = 1; break; }
            if (!hit) continue;
            if (zp.mode == 2 && zp.owner_e[0] >= 0) {
                tp2_evict_z2_expert(m, L, zp.owner_e[0], dirty_rtab);
            } else if (zp.mode == 1) {
                if (zp.owner_e[0] >= 0) tp2_evict_z2_expert(m, L, zp.owner_e[0], dirty_rtab);
                if (zp.owner_e[1] >= 0) tp2_evict_z2_expert(m, L, zp.owner_e[1], dirty_rtab);
            }
        }
    }

    if (dirty_rtab[L]) {
        if (arq_2pass_sync_dirty_rtab(m, dirty_rtab, stream) != 0) return K31_ERR_CUDA;
    }
    K31_CUDA(cudaStreamSynchronize(stream));

    s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
    std::vector<s8_io_verify_job> jobs;
    int cur = 0;
    while (cur < n_exps) {
        const int batch_n = std::min(S->x1_pf_cap, n_exps - cur);
        jobs.clear();
        jobs.reserve((size_t)batch_n * (size_t)S->n_halves);
        for (int i = 0; i < batch_n; i++) {
            const int e = exps[cur + i];
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = TH[h];
                s8_io_verify_job jb;
                jb.fd = Th->x3_fd;
                jb.file_off = (int64_t)e * (int64_t)K31_S8_X1_RECORD_B;
                jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)i) * K31_S8_X2_RECORD_B;
                jb.nbytes = K31_S8_X1_RECORD_B;
                jb.expect_L = L;
                jb.expect_e = e;
                jb.expect_s = Th->slice;
                jb.verify_crc = S->cfg.verify_runtime_crc ? 2 : 0;
                jb.base_bits = 1;
                jobs.push_back(jb);
            }
        }
        std::sort(jobs.begin(), jobs.end(), [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
            return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
        });
        if (s8t_io_pool_submit(&S->io, jobs.data(), (int)jobs.size()) != K31_OK ||
            s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;

        for (int i = 0; i < batch_n; i++) {
            const int e = exps[cur + i];
            for (int h = 0; h < S->n_halves; h++) {
                s8_layer_tier* Th = TH[h];
                const uint8_t* hsrc = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)i) * K31_S8_X2_RECORD_B;
                uint8_t* ddst = Th->d_pool_a + Th->pool_a_off[(size_t)e];
                K31_CUDA(cudaMemcpyAsync(ddst, hsrc, K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            }
            al.dirty_1b[e] = 0;
            tp2_queue_base_state(S, L, e, &pb);
        }
        K31_CUDA(cudaStreamSynchronize(stream));
        cur += batch_n;
    }

    int frc = tp2_flush_layer_patches(m, S, L, pb, stream);
    if (frc != K31_OK) return frc;
    K31_CUDA(cudaStreamSynchronize(stream));
    int still_dirty = 0;
    for (int e = 0; e < K31_E; e++) {
        if (al.borrow_ref[e] > 0 || al.dirty_1b[e]) { still_dirty = 1; break; }
    }
    al.any_dirty = still_dirty;
    return K31_OK;
}

static int s8t_tp2_prepare_prefill_layer(k31_model* m, int L, const uint32_t* cnt,
                                         int max_pf_tmp, cudaStream_t stream) {
    if (!m || !m->s8 || !cnt || L < 1 || L >= K31_LAYERS) return K31_OK;
    s8_tier_model* S = m->s8;
    const tp2_layer_arena& al = g_tp2_arena.L[L];
    if (!al.enabled) return K31_OK;

    int unborrowed_routed[K31_E], n_unb = 0;
    int borrowed_routed[K31_E], n_bor = 0;
    for (int e = 0; e < K31_E; e++) {
        if (!cnt[e] || !s8_tier_is_x1_unavailable(S, L, e)) continue;
        if (al.borrow_ref[e] == 0) unborrowed_routed[n_unb++] = e;
        else                       borrowed_routed[n_bor++] = e;
    }
    const int tot = n_unb + n_bor;
    if (tot <= max_pf_tmp) return K31_OK;

    const int need = std::min(tot, (tot - max_pf_tmp) + 16);
    int to_restore[K31_E], nr = 0;
    for (int i = 0; i < n_unb && nr < need; i++) to_restore[nr++] = unborrowed_routed[i];
    for (int i = 0; i < n_bor && nr < need; i++) to_restore[nr++] = borrowed_routed[i];
    return s8t_tp2_restore_1b_experts_layer(m, L, to_restore, nr, stream);
}

int s8_tier_2pass_in_draft(void) { return g_tp2_arena.in_draft; }
int s8_tier_2pass_in_verify(void) { return g_tp2_arena.in_verify; }
int s8_tier_2pass_is_active(void) { return g_tp2_arena.in_2pass; }
void s8_tier_2pass_draft_end(void) { g_tp2_arena.in_draft = 0; }
void s8_tier_2pass_verify_begin(void) { g_tp2_arena.in_verify = 1; }
void s8_tier_2pass_verify_end(void) { g_tp2_arena.in_verify = 0; }

int s8_tier_2pass_verify_moe_forward(k31_model* m, int L, const uint16_t* xl_log,
                                     const __nv_bfloat16* lat, const int32_t* d_ridx, const float* d_rw,
                                     int M, float* d_y,
                                     void* ws0, size_t ws0_b, void* ws1, size_t ws1_b,
                                     cudaStream_t s0, cudaStream_t s1, const cudaEvent_t* evs) {
    if (!m || !lat || !d_ridx || !d_rw || !d_y || !ws0 || !ws1 || M < 1 || M > 16 || L < 1 || L >= K31_LAYERS)
        return K31_ERR_ARG;
    s8_tier_model* S = m->s8;
    k31_moe_layer* md0 = &m->L[L].moe_dev;
    k31_moe_layer* md1 = (m->L[L].h1) ? &m->L[L].h1->moe_dev : nullptr;
    if (!md1) return k31_moe_experts_dev(md0, lat, d_ridx, d_rw, M, d_y, ws0, ws0_b, s0);

    const size_t ws_use = ws0_b < ws1_b ? ws0_b : ws1_b;
    const k31_moe_layer* Ls[2] = {md0, md1};
    void* wss[2] = {ws0, ws1};
    const cudaStream_t ss[2] = {s0, s1};

    if (!S || !S->is_x1_mode || !g_tp2_arena.inited || !g_tp2_arena.L[L].enabled || !g_tp2_arena.L[L].any_dirty ||
        !S->h_x1_pf || !S->d_x1_pf || S->x1_pf_cap <= 0 || S->io.n_threads <= 0) {
        return k31_moe_experts_multi_dec(Ls, 2, lat, d_ridx, d_rw, M, d_y, nullptr, wss, ws_use, ss, s0, evs, 1);
    }

    int32_t miss_e[K31_E];
    int n_miss = 0;
    uint8_t seen[K31_E];
    memset(seen, 0, sizeof(seen));
    if (xl_log) {
        K31_CUDA(cudaStreamSynchronize(s0));
        const uint16_t* base_row = xl_log + (size_t)L * 16 * K31_TOPK;
        for (int r = 0; r < M; r++) {
            const uint16_t* row = base_row + (size_t)r * K31_TOPK;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e < (unsigned)K31_E && !seen[e]) {
                    seen[e] = 1;
                    if (s8_tier_is_x1_unavailable(S, L, e) && n_miss < S->x1_pf_cap) {
                        miss_e[n_miss++] = e;
                    }
                }
            }
        }
    } else if (S->h_x1_pf_ridx) {
        const int P = M * K31_TOPK;
        K31_CUDA(cudaMemcpyAsync(S->h_x1_pf_ridx, d_ridx, (size_t)P * sizeof(int32_t), cudaMemcpyDeviceToHost, s0));
        K31_CUDA(cudaStreamSynchronize(s0));
        for (int p = 0; p < P; p++) {
            const int e = S->h_x1_pf_ridx[p];
            if ((unsigned)e < (unsigned)K31_E && !seen[e]) {
                seen[e] = 1;
                if (s8_tier_is_x1_unavailable(S, L, e) && n_miss < S->x1_pf_cap) {
                    miss_e[n_miss++] = e;
                }
            }
        }
    }

    if (n_miss == 0) {
        return k31_moe_experts_multi_dec(Ls, 2, lat, d_ridx, d_rw, M, d_y, nullptr, wss, ws_use, ss, s0, evs, 1);
    }

    // Stream ONLY the 1..3 rare unpromoted cold-tail experts into temporary zero-copy d_x1_pf at 2-bit (0 Zone-1 evictions, 0 retries!)
    const int v_sc_base = S->x1_pf_cap - TP2_PFC_SCRATCH_CAP;
    const int v_base = (v_sc_base >= 64 && n_miss <= TP2_PFC_SCRATCH_CAP) ? v_sc_base : 0;
    if (v_base == 0) tp2_pfc_invalidate(S);
    s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
    const bool use_x2 = (TH[0]->x2_fd >= 0 && TH[1] && TH[1]->x2_fd >= 0);
    if (v_base > 0 && g_tp2_arena.pfc_wave_active) tp2_pfc_reap(S, true);
    S->x1_pf_jobs.clear();
    S->x1_pf_jobs.reserve((size_t)n_miss * 2u);
    for (int i = 0; i < n_miss; i++) {
        const int e = miss_e[i];
        for (int h = 0; h < 2; h++) {
            s8_layer_tier* Th = TH[h];
            s8_io_verify_job jb;
            jb.fd = use_x2 ? Th->x2_fd : Th->x3_fd;
            jb.file_off = (int64_t)e * (int64_t)(use_x2 ? K31_S8_X2_RECORD_B : K31_S8_X1_RECORD_B);
            jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)(v_base + i)) * K31_S8_X2_RECORD_B;
            jb.nbytes = use_x2 ? K31_S8_X2_RECORD_B : K31_S8_X1_RECORD_B;
            jb.expect_L = L;
            jb.expect_e = e;
            jb.expect_s = Th->slice;
            jb.verify_crc = S->cfg.verify_runtime_crc ? 2 : 0;
            jb.base_bits = use_x2 ? 2 : 1;
            S->x1_pf_jobs.push_back(jb);
        }
    }
    std::sort(S->x1_pf_jobs.begin(), S->x1_pf_jobs.end(), [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
        return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
    });
    if (s8t_io_pool_submit(&S->io, S->x1_pf_jobs.data(), (int)S->x1_pf_jobs.size()) != K31_OK ||
        s8t_io_pool_wait(&S->io) != K31_OK) {
        return K31_ERR_ARG;
    }

    uint8_t tmp_fmts[K31_E];
    memset(tmp_fmts, use_x2 ? K31_EXP_FMT_EXL3 : K31_EXP_FMT_GTCQ32, (size_t)n_miss);
    k31_moe_expert tmp_ents[K31_E];
    for (int h = 0; h < 2; h++) {
        k31_moe_layer* md = (h == 0) ? md0 : md1;
        for (int i = 0; i < n_miss; i++) {
            const uint8_t* dsrc = S->d_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)(v_base + i)) * K31_S8_X2_RECORD_B;
            tmp_ents[i] = use_x2 ? s8_x2_expert_from_rec(dsrc) : s8_x1_expert_from_rec(dsrc);
        }
        int src = s8t_x1_scatter_fmt(S, h, md, miss_e, tmp_ents, tmp_fmts, n_miss, s0);
        if (src != K31_OK) return src;
    }

    int mrc = k31_moe_experts_multi_dec(Ls, 2, lat, d_ridx, d_rw, M, d_y, nullptr, wss, ws_use, ss, s0, evs, 1);

    uint8_t base_fmts[K31_E];
    memset(base_fmts, K31_EXP_FMT_GTCQ32, (size_t)n_miss);
    k31_moe_expert base_ents[K31_E];
    for (int h = 0; h < 2; h++) {
        s8_layer_tier* Th = TH[h];
        k31_moe_layer* md = (h == 0) ? md0 : md1;
        for (int i = 0; i < n_miss; i++) {
            base_ents[i] = s8t_x1_base_entry(S, Th, L, miss_e[i]);
        }
        int rrc = s8t_x1_scatter_fmt(S, 2 + h, md, miss_e, base_ents, base_fmts, n_miss, s0);
        if (rrc != K31_OK && mrc == K31_OK) mrc = rrc;
    }
    K31_CUDA(cudaStreamSynchronize(s0));
    return mrc;
}

static uint8_t s_tp2_last_chunk_act[K31_LAYERS * K31_E] = {0};

int s8_tier_2pass_was_chunk_active(size_t k) {
    return (k < (size_t)K31_LAYERS * K31_E) ? (int)s_tp2_last_chunk_act[k] : 0;
}

void s8_tier_2pass_on_cold_job(const k31_model* m) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited) return;
    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!al.enabled) continue;
        // Cap saturated EWMA from long prior jobs (e.g. 1000-token traces) without crushing warm-rerun [0.5..3.2] residency!
        for (int e = 0; e < K31_E; e++) {
            if (al.ewma[e] > 3.20f) al.ewma[e] = 3.20f;
        }
        for (int p = 0; p < al.z1_pairs; p++) {
            if (al.z1[p].used && al.z1[p].owner_e >= 0) al.z1[p].priority = al.ewma[al.z1[p].owner_e];
        }
        if (al.arq_bound) {
            for (int p = 0; p < al.z2_pairs; p++) {
                if (al.z2[p].mode == 2 && al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                else if (al.z2[p].mode == 1) {
                    if (al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                    if (al.z2[p].owner_e[1] >= 0) al.z2[p].priority[1] = al.ewma[al.z2[p].owner_e[1]];
                }
            }
        }
    }
}

void s8_tier_2pass_draft_begin(int branch_cap_per_l) {
    g_tp2_arena.epoch++;
    g_tp2_arena.in_2pass = 1;
    g_tp2_arena.in_draft = 1;
    g_tp2_arena.is_chunk_begin = 1;
    g_tp2_arena.branch_cap_per_l = branch_cap_per_l > 0 ? branch_cap_per_l : 0;
    g_tp2_arena.draft_severe_unavail = 0;
    g_tp2_arena.draft_w_tot = 0;
    g_tp2_arena.draft_w_34b = 0;
    g_tp2_arena.draft_w_ge2b = 0;
    g_tp2_arena.draft_w_unavail = 0;
    g_tp2_arena.mid_x2_prom = 0;
    g_tp2_arena.mid_arq_prom = 0;
    memset(g_tp2_arena.draft_picks, 0, sizeof(g_tp2_arena.draft_picks));
    memset(g_tp2_arena.draft_hit_cnt, 0, sizeof(g_tp2_arena.draft_hit_cnt));
    memset(g_tp2_arena.draft_top8_hit, 0, sizeof(g_tp2_arena.draft_top8_hit));
}

static inline uint16_t tp2_unc_wk(int kk, uint8_t q4) {
    if (q4 >= 5u) {
        // Near-tie / critical decision token: priority boost while keeping 1-hit < 16u (zero 1-hit eviction thrash!)
        return (kk < 4) ? 15u : ((kk < 8) ? 11u : ((kk < 12) ? 9u : 5u));
    }
    // Never down-weight confident tokens below baseline (14, 10, 8, 5) so cross-topic EWMA eviction stays responsive!
    return (kk < 4) ? 14u : ((kk < 8) ? 10u : ((kk < 12) ? 8u : 5u));
}

static inline float tp2_kl_weight_for(const s8_tier_model* S, size_t k) {
    const float w = s8t_kl_weight_for(S, k);
    return std::min(2.35f, std::max(0.55f, w));
}

static inline uint16_t tp2_unc_wlog_wk(int kk, uint8_t q4, uint16_t w_fp16, bool has_wlog, bool is_unavail) {
    if (!has_wlog) return is_unavail ? std::max<uint16_t>(10u, tp2_unc_wk(kk, q4)) : tp2_unc_wk(kk, q4);
    const float rw = __half2float(__ushort_as_half(w_fp16));
    if (!(rw > 0.0f)) return is_unavail ? 10u : 0u;
    if (rw < 0.024f && !is_unavail && kk >= 8) {
        // Micro-weight single tail pick (< 0.06% token output energy): only promotes when hit multiple times!
        const uint16_t micro = (rw >= 0.016f) ? 4u : 2u;
        return (q4 >= 5u && rw >= 0.019f) ? (uint16_t)(micro + 1u) : micro;
    }
    // Strictly keep single-hit wk in [5..15] (< 16u!) to preserve zero 1-hit eviction thrash,
    // while ordering true gate-weight-squared energy accurately across [5..15]:
    float base_f = 5.0f + std::min(9.2f, rw * 52.0f + rw * rw * 60.0f);
    if (q4 >= 5u) base_f += 0.9f;
    uint16_t wk = (uint16_t)std::min<uint32_t>(15u, std::max<uint32_t>(5u, (uint32_t)(base_f + 0.5f)));
    if (is_unavail && wk < 10u) wk = 10u;
    return wk;
}

void s8_tier_2pass_record_picks_w(const uint16_t* xl_log, int M_rows, uint16_t w_add) {
    if (!xl_log || M_rows <= 0 || !w_add) return;
    if (M_rows > 16) M_rows = 16;
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int r = 0; r < M_rows; r++) {
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e < (unsigned)K31_E) {
                    const uint16_t wk = (w_add >= 8u)
                        ? (kk < 4 ? 14u : (kk < 8 ? 10u : (kk < 12 ? 8u : 5u)))
                        : (kk < 8 ? w_add : 0u);
                    if (!wk) continue;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    const uint32_t nv = (uint32_t)g_tp2_arena.draft_picks[k] + (uint32_t)wk;
                    g_tp2_arena.draft_picks[k] = nv > 60000u ? 60000u : (uint16_t)nv;
                    if (w_add >= 8u) {
                        if (g_tp2_arena.draft_hit_cnt[k] < 60000u) g_tp2_arena.draft_hit_cnt[k]++;
                        if (kk < 8) g_tp2_arena.draft_top8_hit[k] = 1;
                    }
                }
            }
        }
    }
}

void s8_tier_2pass_record_picks(const uint16_t* xl_log, int M_rows) {
    s8_tier_2pass_record_picks_w(xl_log, M_rows, 8u);
}

void s8_tier_2pass_record_picks_unc(const k31_model* m, const uint16_t* xl_log, const uint8_t* row_q4, int M_rows, const uint16_t* xl_wlog) {
    if (!xl_log || M_rows <= 0) return;
    if (!row_q4 && !xl_wlog) { s8_tier_2pass_record_picks_w(xl_log, M_rows, 8u); return; }
    if (M_rows > 16) M_rows = 16;
    const s8_tier_model* S = (m && m->s8 && m->s8->is_x1_mode) ? m->s8 : nullptr;
    for (int L = 1; L < K31_LAYERS; L++) {
        const int chk_u = (S && g_tp2_arena.L[L].enabled && g_tp2_arena.L[L].any_dirty) ? 1 : 0;
        for (int r = 0; r < M_rows; r++) {
            const uint8_t q4 = (row_q4 && row_q4[r]) ? row_q4[r] : 4u;
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            const uint16_t* wrow = xl_wlog ? (xl_wlog + ((size_t)L * 16 + (size_t)r) * K31_TOPK) : nullptr;
            int row_u = 0, top8_u = 0;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e < (unsigned)K31_E) {
                    const bool is_u = (chk_u && s8_tier_is_x1_unavailable(S, L, e));
                    const uint16_t wk = tp2_unc_wlog_wk(kk, q4, wrow ? wrow[kk] : 0u, wrow != nullptr, is_u);
                    if (!wk) continue;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    const uint32_t nv = (uint32_t)g_tp2_arena.draft_picks[k] + (uint32_t)wk;
                    g_tp2_arena.draft_picks[k] = nv > 60000u ? 60000u : (uint16_t)nv;
                    if (g_tp2_arena.draft_hit_cnt[k] < 60000u) g_tp2_arena.draft_hit_cnt[k]++;
                    if (kk < 8) g_tp2_arena.draft_top8_hit[k] = 1;
                    if (S) {
                        g_tp2_arena.draft_w_tot += wk;
                        if (is_u) {
                            row_u++;
                            if (kk < 8) top8_u++;
                            g_tp2_arena.draft_w_unavail += wk;
                        } else {
                            int am = 0, rt = 0, asl = -1;
                            (void)arq_2pass_expert_state(m, L, e, &am, &rt, &asl);
                            if (rt > 0 || S->x2_resident[k]) g_tp2_arena.draft_w_ge2b += wk;
                            if (rt > 0) g_tp2_arena.draft_w_34b += wk;
                        }
                    }
                }
            }
            if (top8_u >= 6 || row_u >= 11) g_tp2_arena.draft_severe_unavail = 1;
        }
    }
}

void s8_tier_2pass_record_rows_w(const uint16_t* xl_log, const int32_t* rows, int n_rows, uint16_t w_add) {
    if (!xl_log || !rows || n_rows <= 0 || !w_add) return;
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int i = 0; i < n_rows; i++) {
            const int r = rows[i];
            if ((unsigned)r >= 16u) continue;
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e < (unsigned)K31_E) {
                    const uint16_t wk = (w_add >= 8u)
                        ? (kk < 4 ? 14u : (kk < 8 ? 10u : (kk < 12 ? 8u : 5u)))
                        : (kk < 8 ? w_add : 0u);
                    if (!wk) continue;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    const uint32_t nv = (uint32_t)g_tp2_arena.draft_picks[k] + (uint32_t)wk;
                    g_tp2_arena.draft_picks[k] = nv > 60000u ? 60000u : (uint16_t)nv;
                    if (w_add >= 8u) {
                        if (g_tp2_arena.draft_hit_cnt[k] < 60000u) g_tp2_arena.draft_hit_cnt[k]++;
                        if (kk < 8) g_tp2_arena.draft_top8_hit[k] = 1;
                    }
                }
            }
        }
    }
}

void s8_tier_2pass_record_rows(const uint16_t* xl_log, const int32_t* rows, int n_rows) {
    s8_tier_2pass_record_rows_w(xl_log, rows, n_rows, 8u);
}

void s8_tier_2pass_record_rows_unc(const k31_model* m, const uint16_t* xl_log, const int32_t* rows, const uint8_t* row_q4, int n_rows, const uint16_t* xl_wlog) {
    if (!xl_log || !rows || n_rows <= 0) return;
    if (!row_q4 && !xl_wlog) { s8_tier_2pass_record_rows_w(xl_log, rows, n_rows, 8u); return; }
    const s8_tier_model* S = (m && m->s8 && m->s8->is_x1_mode) ? m->s8 : nullptr;
    for (int L = 1; L < K31_LAYERS; L++) {
        const int chk_u = (S && g_tp2_arena.L[L].enabled && g_tp2_arena.L[L].any_dirty) ? 1 : 0;
        for (int i = 0; i < n_rows; i++) {
            const int r = rows[i];
            if ((unsigned)r >= 16u) continue;
            const uint8_t q4 = (row_q4 && row_q4[i]) ? row_q4[i] : 4u;
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            const uint16_t* wrow = xl_wlog ? (xl_wlog + ((size_t)L * 16 + (size_t)r) * K31_TOPK) : nullptr;
            int row_u = 0, top8_u = 0;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e < (unsigned)K31_E) {
                    const bool is_u = (chk_u && s8_tier_is_x1_unavailable(S, L, e));
                    const uint16_t wk = tp2_unc_wlog_wk(kk, q4, wrow ? wrow[kk] : 0u, wrow != nullptr, is_u);
                    if (!wk) continue;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    const uint32_t nv = (uint32_t)g_tp2_arena.draft_picks[k] + (uint32_t)wk;
                    g_tp2_arena.draft_picks[k] = nv > 60000u ? 60000u : (uint16_t)nv;
                    if (g_tp2_arena.draft_hit_cnt[k] < 60000u) g_tp2_arena.draft_hit_cnt[k]++;
                    if (kk < 8) g_tp2_arena.draft_top8_hit[k] = 1;
                    if (S) {
                        g_tp2_arena.draft_w_tot += wk;
                        if (is_u) {
                            row_u++;
                            if (kk < 8) top8_u++;
                            g_tp2_arena.draft_w_unavail += wk;
                        } else {
                            int am = 0, rt = 0, asl = -1;
                            (void)arq_2pass_expert_state(m, L, e, &am, &rt, &asl);
                            if (rt > 0 || S->x2_resident[k]) g_tp2_arena.draft_w_ge2b += wk;
                            if (rt > 0) g_tp2_arena.draft_w_34b += wk;
                        }
                    }
                }
            }
            if (top8_u >= 6 || row_u >= 11) g_tp2_arena.draft_severe_unavail = 1;
        }
    }
}

int s8_tier_2pass_can_bypass_chunk(const k31_model* m) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited || g_tp2_arena.n_arq_bound_layers <= 0) return 0;
    if (g_tp2_arena.draft_severe_unavail) return 0; // instant veto if ANY single (layer, token) row had top8_u >= 4 or row_u >= 8!
    const s8_tier_model* S = m->s8;
    uint64_t w_tot = 0, w_34b = 0, w_ge2b = 0, w_unavail = 0;
    int n_hot_top8_miss = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        const tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const uint16_t hc = g_tp2_arena.draft_hit_cnt[k];
            if (!hc) continue;
            const uint64_t w = (uint64_t)g_tp2_arena.draft_picks[k];
            const int is_t8 = g_tp2_arena.draft_top8_hit[k] ? 1 : 0;
            w_tot += w;
            if (s8_tier_is_x1_unavailable(S, L, e)) {
                w_unavail += w;
                continue;
            }
            int avail_mask = 0, res_tier = 0, arq_slot = -1;
            const int has_arq = (arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot) && avail_mask != 0) ? 1 : 0;
            if (res_tier > 0 || S->x2_resident[k]) w_ge2b += w;
            if (res_tier > 0) w_34b += w;
            if (is_t8 && has_arq && res_tier == 0 && hc >= 4) {
                n_hot_top8_miss++;
            }
        }
    }
    if (w_tot == 0) return 0;
    if (w_unavail * 100ULL > w_tot * 8ULL) return 0;    // <= 8.0% borrowed 0-bit tail weight
    if (w_34b * 100ULL < w_tot * 22ULL) return 0;       // >= 22% pre-promotion Top-16 routed weight already at 3/4-bit (cold=6.4%, warm min-rank=~23-32%)
    if (w_ge2b * 100ULL < w_tot * 35ULL) return 0;      // >= 35% pre-promotion Top-16 routed weight already >= 2-bit (cold=~18%, warm min-rank=~36-46%)
    if (n_hot_top8_miss > 400) return 0;                // veto major topic shifts with recurring unpromoted Top-8 ARQ experts
    return 1;
}

int s8_tier_2pass_can_bypass_copy_chunk(const k31_model* m) {
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited || g_tp2_arena.n_arq_bound_layers <= 0) return 0;
    const s8_tier_model* S = m->s8;
    uint64_t w_tot = 0, w_ge2b = 0, w_unavail = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        const tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (!g_tp2_arena.draft_hit_cnt[k]) continue;
            const uint64_t w = (uint64_t)g_tp2_arena.draft_picks[k];
            w_tot += w;
            if (s8_tier_is_x1_unavailable(S, L, e)) {
                w_unavail += w;
                continue;
            }
            int avail_mask = 0, res_tier = 0, arq_slot = -1;
            (void)arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot);
            if (res_tier > 0 || S->x2_resident[k]) w_ge2b += w;
        }
    }
    if (w_tot == 0) return 0;
    if (w_unavail * 100ULL > w_tot * 18ULL) return 0;   // <= 18% borrowed 0-bit tail weight on unanimous >=6-gram exact copy
    if (w_ge2b * 100ULL < w_tot * 18ULL) return 0;      // >= 18% routed weight at >= 2-bit
    return 1;
}

void s8_tier_2pass_commit_bypass_chunk(k31_model* m) {
    g_tp2_arena.in_draft = 0;
    if (m && m->s8 && m->s8->is_x1_mode && g_tp2_arena.inited) {
        s8_tier_model* S = m->s8;
        const uint64_t cur_ep = g_tp2_arena.epoch;
        S->x2_stat_steps++;
        for (int L = 1; L < K31_LAYERS; L++) {
            tp2_layer_arena& al = g_tp2_arena.L[L];
            if (!S->layers[L] || !al.enabled) continue;
            if (g_tp2_arena.is_chunk_begin) {
                for (int e = 0; e < K31_E; e++) al.ewma[e] *= 0.88f;
            }
            for (int e = 0; e < K31_E; e++) {
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const uint16_t hc = g_tp2_arena.draft_hit_cnt[k];
                const uint16_t pk = g_tp2_arena.draft_picks[k];
                if (hc) {
                    S->x2_hits[k] += hc;
                    if (S->x2_resident[k] || S->x2_exp_slot[k] == -3) S->x2_stat_hits_2b += hc;
                    else                                               S->x2_stat_hits_1b += hc;
                }
                if (!pk) continue;
                const float wh = tp2_kl_weight_for(S, k);
                al.ewma[e] += ((float)pk * 0.125f) * wh;
                const int z1p = al.z1_of_exp[e];
                if (z1p >= 0 && z1p < al.z1_pairs && al.z1[z1p].used && al.z1[z1p].owner_e == e) {
                    al.z1[z1p].last_epoch = cur_ep;
                    al.z1[z1p].priority = al.ewma[e];
                }
                if (al.arq_bound) {
                    for (int p = 0; p < al.z2_pairs; p++) {
                        if (al.z2[p].mode == 2 && al.z2[p].owner_e[0] == e) {
                            al.z2[p].last_epoch[0] = cur_ep;
                            al.z2[p].priority[0] = al.ewma[e];
                            break;
                        } else if (al.z2[p].mode == 1) {
                            if (al.z2[p].owner_e[0] == e) { al.z2[p].last_epoch[0] = cur_ep; al.z2[p].priority[0] = al.ewma[e]; break; }
                            if (al.z2[p].owner_e[1] == e) { al.z2[p].last_epoch[1] = cur_ep; al.z2[p].priority[1] = al.ewma[e]; break; }
                        }
                    }
                }
            }
            for (int p = 0; p < al.z1_pairs; p++) {
                if (al.z1[p].used && al.z1[p].owner_e >= 0) al.z1[p].priority = al.ewma[al.z1[p].owner_e];
            }
            if (al.arq_bound) {
                for (int p = 0; p < al.z2_pairs; p++) {
                    if (al.z2[p].mode == 2 && al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                    else if (al.z2[p].mode == 1) {
                        if (al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                        if (al.z2[p].owner_e[1] >= 0) al.z2[p].priority[1] = al.ewma[al.z2[p].owner_e[1]];
                    }
                }
            }
        }
        arq_2pass_account_bypass_hits(m, g_tp2_arena.draft_hit_cnt);
        if ((S->x2_stat_steps & 7u) == 0 && !m->arq) s8t_write_x1_live_snapshot(S, m);
    }
    memset(g_tp2_arena.draft_picks, 0, sizeof(g_tp2_arena.draft_picks));
    memset(g_tp2_arena.draft_hit_cnt, 0, sizeof(g_tp2_arena.draft_hit_cnt));
    memset(g_tp2_arena.draft_top8_hit, 0, sizeof(g_tp2_arena.draft_top8_hit));
    g_tp2_arena.is_chunk_begin = 0;
}

int s8_tier_2pass_check_unavailable_hit(k31_model* m, const uint16_t* xl_log,
                                        int M_rows, int* out_first_bad_row) {
    if (out_first_bad_row) *out_first_bad_row = -1;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited || !xl_log || M_rows <= 0) return 0;
    if (M_rows > 16) M_rows = 16;
    const s8_tier_model* S = m->s8;
    int first_r = -1;
    int severe_hits = 0;
    uint8_t layer_severe[K31_LAYERS];
    memset(layer_severe, 0, sizeof(layer_severe));
    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!al.enabled || !al.any_dirty) continue;
        for (int r = 0; r < M_rows; r++) {
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            int row_u = 0, top8_u = 0;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if ((unsigned)e >= (unsigned)K31_E) continue;
                if (s8_tier_is_x1_unavailable(S, L, e)) {
                    row_u++;
                    if (kk < 8) top8_u++;
                    if (kk < 8 && al.ewma[e] < 0.90f) al.ewma[e] += 0.30f;
                }
            }
            // K31_TOPK == 16 sorted descending by gate weight: trigger retry ONLY on genuine dominant-expert miss
            if (top8_u >= 5 || row_u >= 10) {
                if (first_r < 0 || r < first_r) first_r = r;
                severe_hits += row_u;
                layer_severe[L] = 1;
            }
        }
    }
    if (severe_hits > 0) {
        // Scope vmiss strictly to the affected layer(s) so other layers' Zone-1/Zone-2 caches stay 100% untouched!
        const uint64_t vp = ++g_tp2_arena.vpin_clock;
        memset(g_tp2_arena.vmiss, 0, sizeof(g_tp2_arena.vmiss));
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!layer_severe[L]) continue;
            tp2_layer_arena& al = g_tp2_arena.L[L];
            if (!al.enabled || !al.any_dirty) continue;
            uint8_t row_seen[K31_E];
            memset(row_seen, 0, sizeof(row_seen));
            for (int r = 0; r < M_rows; r++) {
                const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
                for (int kk = 0; kk < 8; kk++) {
                    const int e = (int)row[kk];
                    if ((unsigned)e < (unsigned)K31_E) {
                        row_seen[e] = 1;
                        if (s8_tier_is_x1_unavailable(S, L, e)) {
                            g_tp2_arena.vmiss[(size_t)L * K31_E + (size_t)e] = 1;
                        }
                    }
                }
            }
            for (int p = 0; p < al.z1_pairs; p++) {
                if (al.z1[p].used && al.z1[p].owner_e >= 0 && row_seen[al.z1[p].owner_e])
                    al.z1[p].vpin_step = vp;
            }
        }
    }
    if (out_first_bad_row) *out_first_bad_row = first_r;
    return severe_hits;
}

int s8_tier_2pass_stage_verify_misses(k31_model* m, cudaStream_t stream, int* out_nx2_prom) {
    if (out_nx2_prom) *out_nx2_prom = 0;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited) return K31_OK;
    s8_tier_model* S = m->s8;
    if (!S->h_x1_pf || S->x1_pf_cap <= 0 || S->io.n_threads <= 0) return K31_OK;

    struct vmiss_op {
        int kind; // -1 = 1b self-heal, 0 = 2b staging slot
        int L, e, slot_idx;
        int fd[2], od[2], slice[2];
        int64_t off[2];
        size_t rec_b;
    };
    std::vector<vmiss_op> ops;
    uint8_t dirty_rtab[K31_LAYERS];
    memset(dirty_rtab, 0, sizeof(dirty_rtab));
    std::vector<tp2_layer_patch_buf> pbs((size_t)K31_LAYERS);
    for (int L = 0; L < K31_LAYERS; L++) pbs[(size_t)L].reset();

    const uint64_t vp = g_tp2_arena.vpin_clock;
    const uint64_t cur_ep = g_tp2_arena.epoch;
    int nx2 = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled || !al.any_dirty) continue;
        s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
        const bool can_read_x2 = (TH[0]->x2_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x2_fd >= 0)));
        const bool can_read_x1 = (TH[0]->x3_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x3_fd >= 0)));
        tp2_layer_patch_buf& pb = pbs[(size_t)L];

        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (!g_tp2_arena.vmiss[k]) continue;
            g_tp2_arena.vmiss[k] = 0;
            if (S->x2_resident[k] || !s8_tier_is_x1_unavailable(S, L, e)) continue;

            if (al.borrow_ref[e] == 0 && al.dirty_1b[e] && can_read_x1) {
                al.dirty_1b[e] = 0;
                tp2_queue_base_state(S, L, e, &pb);
                vmiss_op op;
                memset(&op, 0, sizeof(op));
                op.kind = -1; op.L = L; op.e = e; op.slot_idx = e; op.rec_b = K31_S8_X1_RECORD_B;
                for (int h = 0; h < S->n_halves; h++) {
                    op.fd[h] = TH[h]->x3_fd; op.od[h] = TH[h]->x3_o_direct;
                    op.off[h] = (int64_t)e * (int64_t)K31_S8_X1_RECORD_B; op.slice[h] = TH[h]->slice;
                }
                ops.push_back(op);
            } else if (can_read_x2) {
                int stg_p = -1;
                for (int p = 0; p < al.z1_pairs; p++) {
                    if (!al.z1[p].used) { stg_p = p; break; }
                }
                if (stg_p < 0) {
                    for (int p = 0; p < al.z1_pairs; p++) {
                        if (al.z1[p].vpin_step == vp) continue;
                        if (al.z1[p].owner_e >= 0 && arq_expert_holds_residual(m, L, al.z1[p].owner_e)) continue;
                        if (stg_p < 0 || al.z1[p].last_epoch < al.z1[stg_p].last_epoch ||
                            (al.z1[p].last_epoch == al.z1[stg_p].last_epoch &&
                             al.z1[p].priority < al.z1[stg_p].priority)) {
                            stg_p = p;
                        }
                    }
                }
                if (stg_p >= 0) {
                    tp2_z1_pair& zp = al.z1[stg_p];
                    if (zp.used && zp.owner_e >= 0) {
                        const int oe = zp.owner_e;
                        if (arq_expert_holds_residual(m, L, oe)) {
                            tp2_evict_z2_expert(m, L, oe, dirty_rtab);
                            arq_2pass_unbind_ext_expert(m, L, oe);
                            dirty_rtab[L] = 1;
                        }
                        const size_t ko = (size_t)L * K31_E + (size_t)oe;
                        S->x2_resident[ko] = 0;
                        S->x2_exp_slot[ko] = -1;
                        S->x2_stat_evictions++;
                        al.z1_of_exp[oe] = -1;
                        tp2_queue_base_state(S, L, oe, &pb);
                    } else if (!zp.used) {
                        al.any_dirty = 1;
                        for (int j = 0; j < 2; j++) {
                            const int he = zp.host_e[j];
                            al.borrow_ref[he]++;
                            al.dirty_1b[he] = 1;
                            if (!S->x2_resident[(size_t)L * K31_E + (size_t)he] && !al.zeroed_in_moe[he]) {
                                tp2_queue_base_state(S, L, he, &pb);
                            }
                        }
                    }
                    zp.used = 1;
                    zp.owner_e = e;
                    zp.last_epoch = cur_ep;
                    zp.vpin_step = vp;
                    zp.priority = al.ewma[e];
                    al.z1_of_exp[e] = (int16_t)stg_p;
                    S->x2_resident[k] = 1;
                    S->x2_exp_slot[k] = -4;
                    S->x2_stat_promotes++;
                    al.zeroed_in_moe[e] = 0;

                    k31_moe_expert ex0 = s8_x2_expert_from_rec(TH[0]->d_pool_a + zp.pool_a_off_h[0]);
                    k31_moe_expert ex1 = (S->n_halves == 2) ? s8_x2_expert_from_rec(TH[1]->d_pool_a + zp.pool_a_off_h[1]) : ex0;
                    pb.set(e, ex0, ex1, K31_EXP_FMT_EXL3);

                    vmiss_op op;
                    memset(&op, 0, sizeof(op));
                    op.kind = 0; op.L = L; op.e = e; op.slot_idx = stg_p; op.rec_b = K31_S8_X2_RECORD_B;
                    for (int h = 0; h < S->n_halves; h++) {
                        op.fd[h] = TH[h]->x2_fd; op.od[h] = TH[h]->x2_o_direct;
                        op.off[h] = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B; op.slice[h] = TH[h]->slice;
                    }
                    ops.push_back(op);
                    nx2++;
                }
            }
        }
    }

    if (ops.empty()) return K31_OK;
    if (g_tp2_arena.pfc_wave_active) tp2_pfc_reap(S, true);
    tp2_pfc_reclaim_dma(true);
    std::vector<int> free_pf_slots;
    free_pf_slots.reserve((size_t)S->x1_pf_cap);
    for (int sl = 0; sl < S->x1_pf_cap; sl++) {
        if (!g_tp2_arena.pfc_inited || sl >= TP2_PFC_CAP || g_tp2_arena.pfc[sl].state == 0)
            free_pf_slots.push_back(sl);
    }
    if (free_pf_slots.empty()) {
        tp2_pfc_invalidate(S);
        for (int sl = 0; sl < S->x1_pf_cap; sl++) free_pf_slots.push_back(sl);
    }
    K31_CUDA(cudaStreamSynchronize(stream));

    std::vector<s8_io_verify_job> io_jobs;
    size_t cursor = 0;
    while (cursor < ops.size()) {
        const size_t wave_n = std::min(free_pf_slots.size(), ops.size() - cursor);
        io_jobs.clear();
        io_jobs.reserve(wave_n * (size_t)S->n_halves);
        for (size_t i = 0; i < wave_n; i++) {
            const vmiss_op& op = ops[cursor + i];
            const size_t psl = (size_t)free_pf_slots[i];
            for (int h = 0; h < S->n_halves; h++) {
                s8_io_verify_job jb;
                jb.fd = op.fd[h];
                jb.file_off = op.off[h];
                jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B;
                jb.nbytes = op.rec_b;
                jb.expect_L = op.L;
                jb.expect_e = op.e;
                jb.expect_s = op.slice[h];
                jb.verify_crc = S->cfg.verify_runtime_crc ? 2 : 0;
                jb.base_bits = (op.kind == -1) ? 1 : 2;
                io_jobs.push_back(jb);
            }
        }
        std::sort(io_jobs.begin(), io_jobs.end(), [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
            return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
        });
        if (s8t_io_pool_submit(&S->io, io_jobs.data(), (int)io_jobs.size()) != K31_OK ||
            s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;

        for (size_t i = 0; i < wave_n; i++) {
            const vmiss_op& op = ops[cursor + i];
            const size_t psl = (size_t)free_pf_slots[i];
            uint8_t* hbuf0 = S->h_x1_pf + (0 * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B;
            uint8_t* hbuf1 = (S->n_halves == 2) ? (S->h_x1_pf + (1 * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B) : nullptr;
            if (op.kind == -1) {
                const size_t dst_off0 = S->layers[op.L]->pool_a_off[(size_t)op.e];
                K31_CUDA(cudaMemcpyAsync(S->layers[op.L]->d_pool_a + dst_off0, hbuf0, K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
                if (S->n_halves == 2) {
                    const size_t dst_off1 = S->layers_h1[op.L]->pool_a_off[(size_t)op.e];
                    K31_CUDA(cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + dst_off1, hbuf1, K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
                }
            } else {
                const tp2_z1_pair& zp = g_tp2_arena.L[op.L].z1[op.slot_idx];
                K31_CUDA(cudaMemcpyAsync(S->layers[op.L]->d_pool_a + zp.pool_a_off_h[0], hbuf0, K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
                if (S->n_halves == 2)
                    K31_CUDA(cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + zp.pool_a_off_h[1], hbuf1, K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            }
        }
        K31_CUDA(cudaStreamSynchronize(stream));
        cursor += wave_n;
    }

    if (tp2_flush_all_layer_patches(m, S, pbs, stream) != K31_OK) return K31_ERR_CUDA;
    if (arq_2pass_sync_dirty_rtab(m, dirty_rtab, stream) != 0) return K31_ERR_CUDA;
    K31_CUDA(cudaStreamSynchronize(stream));
    if (out_nx2_prom) *out_nx2_prom = nx2;
    return K31_OK;
}

int s8_tier_2pass_promote_batch(k31_model* m, cudaStream_t stream,
                                int* out_nx2_prom, int* out_narq_prom, double* out_ms) {
    if (out_nx2_prom)  *out_nx2_prom = 0;
    if (out_narq_prom) *out_narq_prom = 0;
    if (out_ms)        *out_ms = 0.0;
    g_tp2_arena.in_draft = 0;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited) return K31_OK;
    s8_tier_model* S = m->s8;
    if (!S->h_x1_pf || S->x1_pf_cap <= 0 || S->io.n_threads <= 0) return K31_OK;

    const double t0 = s8t_now_ms();
    int drc = s8t_x1_drain_async_before_prefill(m, S, stream);
    if (drc != K31_OK) return drc;
    if (S->x2_pf_lent_enabled || g_s8_lm.pf_keep_ws_cap > 0) {
        int rrc = s8t_x1_revoke_pf_lending(m, S, stream);
        if (rrc != K31_OK) return rrc;
    }
    if (arq_2pass_drain_bg(m, stream) < 0) return K31_ERR_CUDA;
    K31_CUDA(cudaStreamSynchronize(stream));
    tp2_pfc_reclaim_dma(true);

    struct tp2_read_op {
        int     kind;       // 0 = Zone-1 EXL3 2-bit, 1 = Zone-2 ARQ R1 (3-bit), 2 = Zone-2 ARQ R2 (4-bit)
        int     L;
        int     e;
        int     slot_idx;   // Zone-1 pair index p, or Zone-2 u1_base
        int     fd[2];
        int     od[2];
        int64_t off[2];
        int     slice[2];
        size_t  rec_b;
    };

    std::vector<tp2_read_op> ops;
    ops.reserve(4096);
    uint8_t dirty_rtab[K31_LAYERS];
    memset(dirty_rtab, 0, sizeof(dirty_rtab));
    std::vector<tp2_layer_patch_buf> pbs((size_t)K31_LAYERS);
    for (int L = 0; L < K31_LAYERS; L++) pbs[(size_t)L].reset();

    const uint64_t cur_ep = g_tp2_arena.epoch;
    int n_x2_queued = 0, n_arq_queued = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled) continue;

        if (g_tp2_arena.is_chunk_begin) {
            for (int e = 0; e < K31_E; e++) al.ewma[e] *= 0.88f;
            for (int p = 0; p < al.z1_pairs; p++) {
                if (al.z1[p].used && al.z1[p].owner_e >= 0) al.z1[p].priority = al.ewma[al.z1[p].owner_e];
            }
            if (al.arq_bound) {
                for (int p = 0; p < al.z2_pairs; p++) {
                    if (al.z2[p].mode == 2 && al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                    else if (al.z2[p].mode == 1) {
                        if (al.z2[p].owner_e[0] >= 0) al.z2[p].priority[0] = al.ewma[al.z2[p].owner_e[0]];
                        if (al.z2[p].owner_e[1] >= 0) al.z2[p].priority[1] = al.ewma[al.z2[p].owner_e[1]];
                    }
                }
            }
        }

        struct act_cand { int e; float pri; uint16_t pk; int is_prim; };
        act_cand cands[K31_E];
        int nc = 0;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const uint16_t pk = g_tp2_arena.draft_picks[k];
            if (!pk) continue;
            const float wh = tp2_kl_weight_for(S, k);
            al.ewma[e] += ((float)pk * 0.125f) * wh;
            cands[nc++] = {e, al.ewma[e], pk, pk >= 8u ? 1 : 0};
        }
        if (nc == 0) continue;

        std::sort(cands, cands + nc, [](const act_cand& a, const act_cand& b) {
            if (a.is_prim != b.is_prim) return a.is_prim > b.is_prim;
            return (a.pri != b.pri) ? (a.pri > b.pri) : (a.e < b.e);
        });
        if (g_tp2_arena.branch_cap_per_l >= 0) {
            int n_prim = 0;
            while (n_prim < nc && cands[n_prim].is_prim) n_prim++;
            const int keep_tot = std::min(nc, n_prim + g_tp2_arena.branch_cap_per_l);
            nc = keep_tot;
        }

        // Mark already-resident Zone-1 and Zone-2 active experts with cur_ep so they are never evicted this chunk!
        for (int i = 0; i < nc; i++) {
            const int e = cands[i].e;
            const float pri = cands[i].pri;
            const int z1p = al.z1_of_exp[e];
            if (z1p >= 0 && z1p < al.z1_pairs && al.z1[z1p].used && al.z1[z1p].owner_e == e) {
                al.z1[z1p].last_epoch = cur_ep;
                al.z1[z1p].priority = pri;
            }
            if (al.arq_bound) {
                for (int p = 0; p < al.z2_pairs; p++) {
                    if (al.z2[p].mode == 2 && al.z2[p].owner_e[0] == e) {
                        al.z2[p].last_epoch[0] = cur_ep;
                        al.z2[p].priority[0] = pri;
                        break;
                    } else if (al.z2[p].mode == 1) {
                        if (al.z2[p].owner_e[0] == e) { al.z2[p].last_epoch[0] = cur_ep; al.z2[p].priority[0] = pri; break; }
                        if (al.z2[p].owner_e[1] == e) { al.z2[p].last_epoch[1] = cur_ep; al.z2[p].priority[1] = pri; break; }
                    }
                }
            }
        }

        s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
        tp2_layer_patch_buf& pb = pbs[(size_t)L];
        int free_z2_pairs = 0;
        if (al.arq_bound) {
            for (int p = 0; p < al.z2_pairs; p++) if (al.z2[p].mode == 0) free_z2_pairs++;
        }

        const bool can_read_x2 = (TH[0]->x2_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x2_fd >= 0)));
        const bool can_read_x1 = (TH[0]->x3_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x3_fd >= 0)));

        auto find_unified_z1_slot = [&](float pri, uint16_t pk, bool is_unavail) -> int {
            for (int p = 0; p < al.z1_pairs; p++) {
                if (!al.z1[p].used) return p;
            }
            // Never thrash full Zone-1 for a 1-hit marginal candidate without multi-chunk EWMA,
            // while immediately healing any primary borrowed 0-bit (is_unavail) active expert!
            if (is_unavail) {
                if (pk < 8u && pri < 0.85f) return -1;
            } else {
                if (pk < 16u && pri < 1.85f) return -1;
            }
            int best_non_arq = -1;
            int best_with_arq = -1;
            for (int p = 0; p < al.z1_pairs; p++) {
                if (al.z1[p].last_epoch == cur_ep) continue;
                const int harq = (al.z1[p].owner_e >= 0 && arq_expert_holds_residual(m, L, al.z1[p].owner_e)) ? 1 : 0;
                if (!harq) {
                    if (best_non_arq < 0 || al.z1[p].last_epoch < al.z1[best_non_arq].last_epoch ||
                        (al.z1[p].last_epoch == al.z1[best_non_arq].last_epoch && al.z1[p].priority < al.z1[best_non_arq].priority)) {
                        best_non_arq = p;
                    }
                } else {
                    if (best_with_arq < 0 || al.z1[p].priority < al.z1[best_with_arq].priority ||
                        (al.z1[p].priority == al.z1[best_with_arq].priority && al.z1[p].last_epoch < al.z1[best_with_arq].last_epoch)) {
                        best_with_arq = p;
                    }
                }
            }
            if (best_non_arq >= 0) {
                const uint64_t age = (cur_ep > al.z1[best_non_arq].last_epoch) ? (cur_ep - al.z1[best_non_arq].last_epoch) : 0;
                if ((is_unavail && age >= 1) ||
                    (age >= 2 && pri >= 1.20f * al.z1[best_non_arq].priority) ||
                    pri >= 1.80f * al.z1[best_non_arq].priority || pk >= 24u) {
                    return best_non_arq;
                }
                return -1;
            }
            if (best_with_arq >= 0 && pk >= 16u) {
                const uint64_t age = (cur_ep > al.z1[best_with_arq].last_epoch) ? (cur_ep - al.z1[best_with_arq].last_epoch) : 0;
                if ((age >= 6 && pri >= 1.65f * al.z1[best_with_arq].priority) || pri >= 2.40f * al.z1[best_with_arq].priority) {
                    return best_with_arq;
                }
            }
            return -1;
        };

        auto alloc_z1_and_queue = [&](int best_p, int e, float pri) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            tp2_z1_pair& zp = al.z1[best_p];
            if (zp.used && zp.owner_e >= 0) {
                const int oe = zp.owner_e;
                if (arq_expert_holds_residual(m, L, oe)) {
                    tp2_evict_z2_expert(m, L, oe, dirty_rtab);
                    arq_2pass_unbind_ext_expert(m, L, oe);
                    dirty_rtab[L] = 1;
                }
                const size_t ko = (size_t)L * K31_E + (size_t)oe;
                S->x2_resident[ko] = 0;
                S->x2_exp_slot[ko] = -1;
                S->x2_stat_evictions++;
                al.z1_of_exp[oe] = -1;
                tp2_queue_base_state(S, L, oe, &pb);
            } else if (!zp.used) {
                al.any_dirty = 1;
                for (int j = 0; j < 2; j++) {
                    const int he = zp.host_e[j];
                    al.borrow_ref[he]++;
                    al.dirty_1b[he] = 1;
                    if (!S->x2_resident[(size_t)L * K31_E + (size_t)he] && !al.zeroed_in_moe[he]) {
                        tp2_queue_base_state(S, L, he, &pb);
                    }
                }
            }
            zp.used = 1;
            zp.owner_e = e;
            zp.last_epoch = cur_ep;
            zp.priority = pri;
            al.z1_of_exp[e] = (int16_t)best_p;
            S->x2_resident[k] = 1;
            S->x2_exp_slot[k] = -4;
            S->x2_stat_promotes++;
            al.zeroed_in_moe[e] = 0;

            k31_moe_expert ex0 = s8_x2_expert_from_rec(TH[0]->d_pool_a + zp.pool_a_off_h[0]);
            k31_moe_expert ex1 = (S->n_halves == 2) ? s8_x2_expert_from_rec(TH[1]->d_pool_a + zp.pool_a_off_h[1]) : ex0;
            pb.set(e, ex0, ex1, K31_EXP_FMT_EXL3);

            tp2_read_op op;
            memset(&op, 0, sizeof(op));
            op.kind = 0;
            op.L = L;
            op.e = e;
            op.slot_idx = best_p;
            op.rec_b = K31_S8_X2_RECORD_B;
            for (int h = 0; h < S->n_halves; h++) {
                op.fd[h] = TH[h]->x2_fd;
                op.od[h] = TH[h]->x2_o_direct;
                op.off[h] = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                op.slice[h] = TH[h]->slice;
            }
            ops.push_back(op);
            n_x2_queued++;
        };

        // Step A: Unified Zone-1 2-bit promotion + unborrowed 1-bit self-heal (zero conveyor-belt swaps, zero 1-hit thrash!)
        if (can_read_x2) {
            // Pass A0: Self-heal any unborrowed dirty 1-bit slots first (0 evictions, permanently healed)
            if (can_read_x1) {
                for (int i = 0; i < nc; i++) {
                    if (!cands[i].is_prim && cands[i].pk < 4u) continue;
                    const int e = cands[i].e;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (S->x2_resident[k]) continue;
                    if (al.borrow_ref[e] == 0 && al.dirty_1b[e]) {
                        al.dirty_1b[e] = 0;
                        tp2_queue_base_state(S, L, e, &pb);
                        tp2_read_op op;
                        memset(&op, 0, sizeof(op));
                        op.kind = -1;
                        op.L = L;
                        op.e = e;
                        op.slot_idx = e;
                        op.rec_b = K31_S8_X1_RECORD_B;
                        for (int h = 0; h < S->n_halves; h++) {
                            op.fd[h] = TH[h]->x3_fd;
                            op.od[h] = TH[h]->x3_o_direct;
                            op.off[h] = (int64_t)e * (int64_t)K31_S8_X1_RECORD_B;
                            op.slice[h] = TH[h]->slice;
                        }
                        ops.push_back(op);
                    }
                }
            }

            // Pass A1: Promote active primary & strong candidates into unified Zone-1 [0 .. z1_pairs-1]
            // Avoid borrowing brand-new cold-tail 1-bit slots for weak 1-hit tail picks (pk < 10 && pri < 1.50)!
            for (int i = 0; i < nc; i++) {
                const int e = cands[i].e;
                const float pri = cands[i].pri;
                const uint16_t pk = cands[i].pk;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (S->x2_resident[k]) continue;
                const bool is_unavail = (s8_tier_is_x1_unavailable(S, L, e) != 0);
                if (!cands[i].is_prim && pri < 2.20f) continue;
                if (!is_unavail && pk < 10u && pri < 1.50f) continue;
                const int best_p = find_unified_z1_slot(pri, pk, is_unavail);
                if (best_p >= 0) {
                    alloc_z1_and_queue(best_p, e, pri);
                }
            }
        }

        // Step B: Hybrid 4-bit Direct R2 (core active experts) + 3-bit R1 (medium/tail active experts) in Zone 2!
        // Keep 6 Zone-1 slots non-ARQ so tail 2-bit promotions never evict a 4-bit Zone-2 residual!
        const int z1_arq_cap = std::max(20, al.z1_pairs - 6);
        for (int i = 0; i < nc; i++) {
            const int e = cands[i].e;
            const float pri = cands[i].pri;
            const uint16_t pk = cands[i].pk;
            if (!cands[i].is_prim && pri < 2.20f) continue;
            if (pk < 10u && pri < 1.50f) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const int z1p = al.z1_of_exp[e];
            const int can_bind_z2 = (S->x2_resident[k] && (S->x2_exp_slot[k] != -4 || (z1p >= 0 && z1p < z1_arq_cap))) ? 1 : 0;
            if (can_bind_z2 && al.arq_bound) {
                int avail_mask = 0, res_tier = 0, arq_slot = -1;
                if (arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot) && avail_mask != 0) {
                    const int want_k2 = (avail_mask & 2) ? 1 : 0; // Direct 4-bit R2 load (eliminates 3b->4b double-NVMe-read churn!)
                    const int target_tier = want_k2 ? 2 : 1;
                    if (res_tier == 1 && target_tier == 2 && pk < 16u && pri < 3.0f) {
                        continue; // Keep existing 3-bit residency for 1-hit marginal expert without extra NVMe I/O
                    }
                    if (res_tier < target_tier) {
                        const char* p0 = nullptr; const char* p1 = nullptr;
                        int64_t o0 = 0, o1 = 0;
                        int sl0 = 0, sl1 = 0;
                        const int ok0 = arq_2pass_get_s8_rec_info(m, 0, L, e, want_k2, &p0, &o0, &sl0);
                        const int ok1 = (S->n_halves == 1) ? 1 : arq_2pass_get_s8_rec_info(m, 1, L, e, want_k2, &p1, &o1, &sl1);
                        int od0 = 0, od1 = 0;
                        const int fd0 = ok0 ? tp2_get_arq_fd(p0, &od0) : -1;
                        const int fd1 = (S->n_halves == 1) ? 0 : (ok1 ? tp2_get_arq_fd(p1, &od1) : -1);

                        if (fd0 >= 0 && (S->n_halves == 1 || fd1 >= 0)) {
                            int alloc_p = -1, alloc_sub = 0;
                            if (want_k2) {
                                for (int p = 0; p < al.z2_pairs; p++) {
                                    if (al.z2[p].mode == 0) { alloc_p = p; break; }
                                }
                                if (alloc_p < 0) {
                                    if (pk < 16u && pri < 1.80f) continue; // 1-hit marginal experts never evict resident 3/4-bit experts!
                                    float best_vpri = 1e30f;
                                    uint64_t best_vep = ~0ULL;
                                    for (int p = 0; p < al.z2_pairs; p++) {
                                        const tp2_z2_pair& zp = al.z2[p];
                                        uint64_t pep = 0; float ppri = 0.0f;
                                        if (zp.mode == 2) {
                                            if (zp.last_epoch[0] == cur_ep) continue;
                                            pep = zp.last_epoch[0]; ppri = zp.priority[0];
                                        } else {
                                            if (zp.last_epoch[0] == cur_ep || zp.last_epoch[1] == cur_ep) continue;
                                            pep = std::max(zp.last_epoch[0], zp.last_epoch[1]);
                                            ppri = std::max(zp.priority[0], zp.priority[1]);
                                        }
                                        if (alloc_p < 0 || ppri < best_vpri || (ppri == best_vpri && pep < best_vep)) {
                                            alloc_p = p; best_vep = pep; best_vpri = ppri;
                                        }
                                    }
                                    if (alloc_p >= 0) {
                                        const uint64_t age = (cur_ep > best_vep) ? (cur_ep - best_vep) : 0;
                                        if (!((age >= 6 && pri >= 1.45f * best_vpri) || pri >= 2.10f * best_vpri)) {
                                            alloc_p = -1;
                                        }
                                    }
                                    if (alloc_p >= 0) {
                                        if (arq_slot == -4 && res_tier == 1) tp2_evict_z2_expert(m, L, e, dirty_rtab);
                                        if (al.z2[alloc_p].mode == 2 && al.z2[alloc_p].owner_e[0] >= 0)
                                            tp2_evict_z2_expert(m, L, al.z2[alloc_p].owner_e[0], dirty_rtab);
                                        else if (al.z2[alloc_p].mode == 1) {
                                            if (al.z2[alloc_p].owner_e[0] >= 0) tp2_evict_z2_expert(m, L, al.z2[alloc_p].owner_e[0], dirty_rtab);
                                            if (al.z2[alloc_p].owner_e[1] >= 0) tp2_evict_z2_expert(m, L, al.z2[alloc_p].owner_e[1], dirty_rtab);
                                        }
                                    }
                                } else if (arq_slot == -4 && res_tier == 1) {
                                    tp2_evict_z2_expert(m, L, e, dirty_rtab);
                                }
                            } else {
                                for (int p = 0; p < al.z2_pairs && alloc_p < 0; p++) {
                                    if (al.z2[p].mode == 1) {
                                        if (al.z2[p].owner_e[0] < 0) { alloc_p = p; alloc_sub = 0; }
                                        else if (al.z2[p].owner_e[1] < 0) { alloc_p = p; alloc_sub = 1; }
                                    }
                                }
                                if (alloc_p < 0) {
                                    for (int p = 0; p < al.z2_pairs; p++) {
                                        if (al.z2[p].mode == 0) { alloc_p = p; alloc_sub = 0; break; }
                                    }
                                }
                                if (alloc_p < 0) {
                                    if (pk < 16u && pri < 1.80f) continue; // 1-hit marginal experts never evict resident 3/4-bit experts!
                                    float best_vpri = 1e30f;
                                    uint64_t best_vep = ~0ULL;
                                    for (int p = 0; p < al.z2_pairs; p++) {
                                        const tp2_z2_pair& zp = al.z2[p];
                                        if (zp.mode == 1) {
                                            for (int s = 0; s < 2; s++) {
                                                if (zp.last_epoch[s] == cur_ep) continue;
                                                if (alloc_p < 0 || zp.priority[s] < best_vpri ||
                                                    (zp.priority[s] == best_vpri && zp.last_epoch[s] < best_vep)) {
                                                    alloc_p = p; alloc_sub = s; best_vep = zp.last_epoch[s]; best_vpri = zp.priority[s];
                                                }
                                            }
                                        } else if (zp.mode == 2 && zp.last_epoch[0] != cur_ep) {
                                            if (alloc_p < 0 || zp.priority[0] < best_vpri ||
                                                (zp.priority[0] == best_vpri && zp.last_epoch[0] < best_vep)) {
                                                alloc_p = p; alloc_sub = 0; best_vep = zp.last_epoch[0]; best_vpri = zp.priority[0];
                                            }
                                        }
                                    }
                                    if (alloc_p >= 0) {
                                        const uint64_t age = (cur_ep > best_vep) ? (cur_ep - best_vep) : 0;
                                        if (!((age >= 6 && pri >= 1.45f * best_vpri) || pri >= 2.10f * best_vpri)) {
                                            alloc_p = -1;
                                        }
                                    }
                                    if (alloc_p >= 0) {
                                        if (al.z2[alloc_p].mode == 2 && al.z2[alloc_p].owner_e[0] >= 0)
                                            tp2_evict_z2_expert(m, L, al.z2[alloc_p].owner_e[0], dirty_rtab);
                                        else if (al.z2[alloc_p].mode == 1 && al.z2[alloc_p].owner_e[alloc_sub] >= 0)
                                            tp2_evict_z2_expert(m, L, al.z2[alloc_p].owner_e[alloc_sub], dirty_rtab);
                                    }
                                }
                            }

                            if (alloc_p >= 0) {
                                if (al.z2[alloc_p].mode == 0 && free_z2_pairs > 0) free_z2_pairs--;
                                const int u1_base = want_k2 ? (2 * alloc_p) : (2 * alloc_p + alloc_sub);
                                const int mult = want_k2 ? 2 : 1;
                                int idxs[16], n_idx = 0;
                                tp2_z2_collect_host_slots(al, u1_base, mult, idxs, &n_idx);
                                al.any_dirty = 1;
                                for (int ii = 0; ii < n_idx; ii++) {
                                    const int he = al.z2_exps[idxs[ii]];
                                    al.borrow_ref[he]++;
                                    al.dirty_1b[he] = 1;
                                    if (!S->x2_resident[(size_t)L * K31_E + (size_t)he] && !al.zeroed_in_moe[he]) {
                                        tp2_queue_base_state(S, L, he, &pb);
                                    }
                                }
                                if (want_k2) {
                                    al.z2[alloc_p].mode = 2;
                                    al.z2[alloc_p].owner_e[0] = e;
                                    al.z2[alloc_p].owner_e[1] = -1;
                                    al.z2[alloc_p].last_epoch[0] = cur_ep;
                                    al.z2[alloc_p].priority[0] = pri;
                                } else {
                                    al.z2[alloc_p].mode = 1;
                                    al.z2[alloc_p].owner_e[alloc_sub] = e;
                                    al.z2[alloc_p].last_epoch[alloc_sub] = cur_ep;
                                    al.z2[alloc_p].priority[alloc_sub] = pri;
                                }
                                dirty_rtab[L] = 1;

                                tp2_read_op op;
                                memset(&op, 0, sizeof(op));
                                op.kind = want_k2 ? 2 : 1;
                                op.L = L;
                                op.e = e;
                                op.slot_idx = u1_base;
                                op.rec_b = want_k2 ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
                                op.fd[0] = fd0; op.od[0] = od0; op.off[0] = o0; op.slice[0] = sl0;
                                if (S->n_halves == 2) {
                                    op.fd[1] = fd1; op.od[1] = od1; op.off[1] = o1; op.slice[1] = sl1;
                                }
                                ops.push_back(op);
                                n_arq_queued++;
                            }
                        }
                    }
                }
            }
        }
    }

    // Reap any in-flight background NVMe prefetch wave launched during Pass-1 sub-steps!
    if (g_tp2_arena.pfc_wave_active) {
        tp2_pfc_reap(S, true);
    }

    auto upload_one_op = [&](const tp2_read_op& op, uint8_t* hbuf0, uint8_t* hbuf1) -> int {
        if (op.kind == -1) {
            const size_t dst_off0 = S->layers[op.L]->pool_a_off[(size_t)op.e];
            K31_CUDA(cudaMemcpyAsync(S->layers[op.L]->d_pool_a + dst_off0, hbuf0,
                                     K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            if (S->n_halves == 2) {
                const size_t dst_off1 = S->layers_h1[op.L]->pool_a_off[(size_t)op.e];
                K31_CUDA(cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + dst_off1, hbuf1,
                                         K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            }
            S->x2_stat_bytes_read += (uint64_t)S->n_halves * K31_S8_X1_RECORD_B;
            if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += (uint64_t)S->n_halves;
        } else if (op.kind == 0) {
            tp2_layer_arena& al = g_tp2_arena.L[op.L];
            const tp2_z1_pair& zp = al.z1[op.slot_idx];
            K31_CUDA(cudaMemcpyAsync(S->layers[op.L]->d_pool_a + zp.pool_a_off_h[0], hbuf0,
                                     K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            if (S->n_halves == 2) {
                K31_CUDA(cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + zp.pool_a_off_h[1], hbuf1,
                                         K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream));
            }
            S->x2_stat_bytes_read += (uint64_t)S->n_halves * K31_S8_X2_RECORD_B;
            if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += (uint64_t)S->n_halves;
        } else {
            tp2_layer_arena& al = g_tp2_arena.L[op.L];
            if (arq_2pass_upload_and_bind_ext(m, op.L, op.e, op.slot_idx, (op.kind == 2) ? 1 : 0,
                                              hbuf0, hbuf1,
                                              al.d_gu_d1, al.d_gu_d1s, al.d_dn_d1, al.d_dn_d1s,
                                              K31_S8_X2_RECORD_B, stream) != 0)
                return K31_ERR_CUDA;
        }
        return K31_OK;
    };

    // Fast path: directly enqueue H2D DMA from pinned tp2_pf_cache for all prefetched records (0 NVMe reads, 0 CRC64)!
    std::vector<tp2_read_op> miss_ops;
    miss_ops.reserve(ops.size());
    std::vector<int> consumed_slots;
    consumed_slots.reserve(TP2_PFC_CAP);
    for (const tp2_read_op& op : ops) {
        const int sl = tp2_pfc_lookup(op.kind, op.L, op.e);
        if (sl >= 0) {
            uint8_t* hbuf0 = S->h_x1_pf + (0 * (size_t)S->x1_pf_cap + (size_t)sl) * K31_S8_X2_RECORD_B;
            uint8_t* hbuf1 = (S->n_halves == 2)
                ? (S->h_x1_pf + (1 * (size_t)S->x1_pf_cap + (size_t)sl) * K31_S8_X2_RECORD_B)
                : nullptr;
            int urc = upload_one_op(op, hbuf0, hbuf1);
            if (urc != K31_OK) return urc;
            consumed_slots.push_back(sl);
            g_tp2_arena.pfc_hits++;
        } else {
            miss_ops.push_back(op);
            g_tp2_arena.pfc_misses++;
        }
    }

    // Execute un-prefetched misses in large LBA-sorted waves using all currently free h_x1_pf slots (preserving unconsumed PFC_READY slots!)
    if (!consumed_slots.empty() && !miss_ops.empty()) {
        K31_CUDA(cudaStreamSynchronize(stream));
        for (int sl : consumed_slots) tp2_pfc_free_slot(sl);
        consumed_slots.clear();
    }
    std::vector<int> stage_slots;
    if (!miss_ops.empty()) {
        stage_slots.reserve((size_t)S->x1_pf_cap);
        for (int sl = 0; sl < S->x1_pf_cap; sl++) {
            if (!g_tp2_arena.pfc_inited || sl >= TP2_PFC_CAP || g_tp2_arena.pfc[sl].state == 0)
                stage_slots.push_back(sl);
        }
        if (stage_slots.size() < 32) {
            K31_CUDA(cudaStreamSynchronize(stream));
            consumed_slots.clear();
            tp2_pfc_invalidate(S);
            stage_slots.clear();
            for (int sl = 0; sl < S->x1_pf_cap; sl++) stage_slots.push_back(sl);
        }
    }

    std::vector<s8_io_verify_job> io_jobs;
    size_t cursor = 0;
    while (cursor < miss_ops.size()) {
        const size_t wave_n = std::min(stage_slots.size(), miss_ops.size() - cursor);
        io_jobs.clear();
        io_jobs.reserve(wave_n * (size_t)S->n_halves);
        for (size_t i = 0; i < wave_n; i++) {
            const tp2_read_op& op = miss_ops[cursor + i];
            const size_t psl = (size_t)stage_slots[i];
            for (int h = 0; h < S->n_halves; h++) {
                s8_io_verify_job jb;
                jb.fd = op.fd[h];
                jb.file_off = op.off[h];
                jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B;
                jb.nbytes = op.rec_b;
                jb.expect_L = op.L;
                jb.expect_e = op.e;
                jb.expect_s = op.slice[h];
                jb.verify_crc = S->cfg.verify_runtime_crc ? 2 : 0;
                jb.base_bits = (op.kind == -1) ? 1 : ((op.kind == 0) ? 2 : ((op.kind == 1) ? 11 : 12));
                io_jobs.push_back(jb);
            }
        }
        std::sort(io_jobs.begin(), io_jobs.end(), [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
            return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
        });
        if (s8t_io_pool_submit(&S->io, io_jobs.data(), (int)io_jobs.size()) != K31_OK ||
            s8t_io_pool_wait(&S->io) != K31_OK) return K31_ERR_ARG;

        for (size_t i = 0; i < wave_n; i++) {
            const tp2_read_op& op = miss_ops[cursor + i];
            const size_t psl = (size_t)stage_slots[i];
            for (int h = 0; h < S->n_halves; h++) {
                if (!op.od[h]) posix_fadvise(op.fd[h], (off_t)op.off[h], (off_t)op.rec_b, POSIX_FADV_DONTNEED);
            }
            uint8_t* hbuf0 = S->h_x1_pf + (0 * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B;
            uint8_t* hbuf1 = (S->n_halves == 2)
                ? (S->h_x1_pf + (1 * (size_t)S->x1_pf_cap + psl) * K31_S8_X2_RECORD_B)
                : nullptr;
            int urc = upload_one_op(op, hbuf0, hbuf1);
            if (urc != K31_OK) return urc;
        }
        K31_CUDA(cudaStreamSynchronize(stream));
        cursor += wave_n;
    }

    if (tp2_flush_all_layer_patches(m, S, pbs, stream) != K31_OK) return K31_ERR_CUDA;
    if (arq_2pass_sync_dirty_rtab(m, dirty_rtab, stream) != 0) return K31_ERR_CUDA;
    K31_CUDA(cudaStreamSynchronize(stream));
    for (int sl : consumed_slots) tp2_pfc_free_slot(sl);

    if (n_x2_queued > 0 || n_arq_queued > 0) {
        if (m->arq) arq_2pass_write_snapshot(m);
        else        s8t_write_x1_live_snapshot(S, m);
    }

    // (Overlap ③) Launch next-chunk speculative SSD prefetch in the background while GPU runs Pass-2 verification (~230 ms)!
    extern int s8_tier_2pass_prefetch_next_chunk_spec(k31_model* m, int max_new_ops);
    if (g_tp2_arena.ov_active > 0) {
        (void)s8_tier_2pass_prefetch_next_chunk_spec(m, 144);
    }

    if (m->rank == 0) {
        for (size_t k = K31_E; k < (size_t)K31_LAYERS * K31_E; k++) {
            s_tp2_last_chunk_act[k] = (g_tp2_arena.draft_hit_cnt[k] > 0) ? 1u : 0u;
        }
    }
    // Clear draft_picks after batch promotion so any verification-block unavailable-hit retry promotes ONLY the 1..3 missing experts!
    memset(g_tp2_arena.draft_picks, 0, sizeof(g_tp2_arena.draft_picks));
    memset(g_tp2_arena.draft_hit_cnt, 0, sizeof(g_tp2_arena.draft_hit_cnt));
    memset(g_tp2_arena.draft_top8_hit, 0, sizeof(g_tp2_arena.draft_top8_hit));
    g_tp2_arena.is_chunk_begin = 0;

    const int tot_x2_prom  = n_x2_queued  + g_tp2_arena.mid_x2_prom;
    const int tot_arq_prom = n_arq_queued + g_tp2_arena.mid_arq_prom;
    g_tp2_arena.mid_x2_prom  = 0;
    g_tp2_arena.mid_arq_prom = 0;

    if (out_nx2_prom)  *out_nx2_prom  = tot_x2_prom;
    if (out_narq_prom) *out_narq_prom = tot_arq_prom;
    if (out_ms)        *out_ms        = s8t_now_ms() - t0;
    return K31_OK;
}

static int tp2_env_midprom_on(void) {
    static int mp_on = -1;
    if (mp_on < 0) {
        const char* ev = getenv("K31_TP4_2PASS_MIDPROM");
        mp_on = (ev && *ev) ? (atoi(ev) > 0 ? 1 : 0) : 1;
    }
    return mp_on;
}

extern int s8_tier_2pass_overlap_active(void);

int s8_tier_2pass_poll_pfc_ready(k31_model* m) {
    if (!tp2_env_midprom_on() || !s8_tier_2pass_overlap_active()) return 0;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited || !g_tp2_arena.pfc_inited) return 0;
    s8_tier_model* S = m->s8;
    if (!S->h_x1_pf || S->x1_pf_cap <= 0) return 0;
    tp2_pfc_reclaim_dma(false);
    if (!tp2_pfc_reap(S, false)) return 0;
    int n_rdy = 0;
    for (int sl = 0; sl < TP2_PFC_CAP; sl++) {
        const tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        if (ps.state == 2 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
            if (++n_rdy >= 8) return 1;
        }
    }
    return 0;
}

// Non-blocking lockstep mid-Pass-1 H2D installer: promotes ALREADY-READY (state==2) pfc records
// for confirmed high-confidence current-chunk primary spine hits onto GPU Zone-1 / Zone-2 without
// evicting active working-set experts or stalling Pass-1!
int s8_tier_2pass_install_ready_pfc(k31_model* m, cudaStream_t stream, int at_chunk_start) {
    if (at_chunk_start) return 0;
    if (!tp2_env_midprom_on() || !s8_tier_2pass_overlap_active()) return 0;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited || !g_tp2_arena.pfc_inited) return 0;
    s8_tier_model* S = m->s8;
    if (!S->h_x1_pf || S->x1_pf_cap <= 0) return 0;

    tp2_pfc_reclaim_dma(false);
    (void)tp2_pfc_reap(S, false);

    uint8_t layer_ready[K31_LAYERS];
    memset(layer_ready, 0, sizeof(layer_ready));
    int n_ready_slots = 0;
    for (int sl = 0; sl < TP2_PFC_CAP; sl++) {
        const tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        if (ps.state == 2 && ps.L >= 1 && ps.L < K31_LAYERS && ps.e >= 0 && ps.e < K31_E) {
            layer_ready[ps.L] = 1;
            n_ready_slots++;
        }
    }
    if (n_ready_slots == 0) return 0;

    if (s8t_x1_drain_async_before_prefill(m, S, stream) != K31_OK) return 0;
    if (arq_2pass_drain_bg(m, stream) < 0) return 0;

    struct mid_op {
        int kind;
        int L;
        int e;
        int slot_idx;
        int pfc_sl;
    };
    std::vector<mid_op> ops;
    ops.reserve((size_t)n_ready_slots);
    uint8_t dirty_rtab[K31_LAYERS];
    memset(dirty_rtab, 0, sizeof(dirty_rtab));
    std::vector<tp2_layer_patch_buf> pbs((size_t)K31_LAYERS);
    for (int L = 0; L < K31_LAYERS; L++) pbs[(size_t)L].reset();

    const uint64_t cur_ep  = g_tp2_arena.epoch;
    const uint64_t soft_ep = (cur_ep > 1) ? (cur_ep - 1) : 1;
    const float ewma_mul   = g_tp2_arena.is_chunk_begin ? 0.88f : 1.0f;
    int n_x2 = 0, n_arq = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled || !layer_ready[L]) continue;

        int has_free_z1 = 0, has_free_z2 = 0;
        for (int p = 0; p < al.z1_pairs; p++) {
            if (!al.z1[p].used) { has_free_z1 = 1; break; }
        }
        if (al.arq_bound) {
            for (int p = 0; p < al.z2_pairs; p++) {
                if (al.z2[p].mode == 0 || (al.z2[p].mode == 1 && (al.z2[p].owner_e[0] < 0 || al.z2[p].owner_e[1] < 0))) {
                    has_free_z2 = 1;
                    break;
                }
            }
        }
        if (!has_free_z1 && !has_free_z2) continue;

        s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
        tp2_layer_patch_buf& pb = pbs[(size_t)L];

        auto bind_z1_pfc = [&](int best_p, int e, float pri, int pfc_sl) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            tp2_z1_pair& zp = al.z1[best_p];
            al.any_dirty = 1;
            for (int j = 0; j < 2; j++) {
                const int he = zp.host_e[j];
                al.borrow_ref[he]++;
                al.dirty_1b[he] = 1;
                if (!S->x2_resident[(size_t)L * K31_E + (size_t)he] && !al.zeroed_in_moe[he]) {
                    tp2_queue_base_state(S, L, he, &pb);
                }
            }
            zp.used = 1;
            zp.owner_e = e;
            zp.last_epoch = soft_ep;
            zp.vpin_step = cur_ep;
            zp.priority = pri;
            al.z1_of_exp[e] = (int16_t)best_p;
            S->x2_resident[k] = 1;
            S->x2_exp_slot[k] = -4;
            S->x2_stat_promotes++;
            al.zeroed_in_moe[e] = 0;

            k31_moe_expert ex0 = s8_x2_expert_from_rec(TH[0]->d_pool_a + zp.pool_a_off_h[0]);
            k31_moe_expert ex1 = (S->n_halves == 2) ? s8_x2_expert_from_rec(TH[1]->d_pool_a + zp.pool_a_off_h[1]) : ex0;
            pb.set(e, ex0, ex1, K31_EXP_FMT_EXL3);
            ops.push_back({0, L, e, best_p, pfc_sl});
            n_x2++;
        };

        struct act_cand { int e; float pri; uint16_t pk; int is_prim; };
        act_cand cands[K31_E];
        int nc = 0;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const uint16_t pk = g_tp2_arena.draft_picks[k];
            if (pk < 24u) continue;
            const float wh = tp2_kl_weight_for(S, k);
            const float pri = al.ewma[e] * ewma_mul + ((float)pk * 0.125f) * wh;
            cands[nc++] = {e, pri, pk, 1};
        }
        if (nc == 0) continue;

        std::sort(cands, cands + nc, [](const act_cand& a, const act_cand& b) {
            return (a.pri != b.pri) ? (a.pri > b.pri) : (a.e < b.e);
        });

        if (has_free_z1) {
            for (int i = 0; i < nc; i++) {
                const int e = cands[i].e;
                const float pri = cands[i].pri;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (S->x2_resident[k]) continue;
                const int pfc_sl = tp2_pfc_lookup(0, L, e);
                if (pfc_sl < 0) continue;

                int best_p = -1;
                for (int p = 0; p < al.z1_pairs; p++) {
                    if (!al.z1[p].used) { best_p = p; break; }
                }
                if (best_p < 0) break;
                bind_z1_pfc(best_p, e, pri, pfc_sl);
            }
        }

        if (al.arq_bound && has_free_z2) {
            const int z1_arq_cap = std::max(20, al.z1_pairs - 6);
            for (int i = 0; i < nc; i++) {
                const int e = cands[i].e;
                const float pri = cands[i].pri;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const int z1p = al.z1_of_exp[e];
                const int can_bind_z2 = (S->x2_resident[k] && (S->x2_exp_slot[k] != -4 || (z1p >= 0 && z1p < z1_arq_cap))) ? 1 : 0;
                if (!can_bind_z2) continue;

                int avail_mask = 0, res_tier = 0, arq_slot = -1;
                if (!arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot) || avail_mask == 0) continue;
                const int want_k2 = (avail_mask & 2) ? 1 : 0;
                const int target_tier = want_k2 ? 2 : 1;
                if (res_tier >= target_tier) continue;
                if (arq_slot == -4 && res_tier == 1) continue;
                const int pfc_sl = tp2_pfc_lookup(want_k2 ? 2 : 1, L, e);
                if (pfc_sl < 0) continue;

                int alloc_p = -1, alloc_sub = 0;
                if (want_k2) {
                    for (int p = 0; p < al.z2_pairs; p++) {
                        if (al.z2[p].mode == 0) { alloc_p = p; break; }
                    }
                } else {
                    for (int p = 0; p < al.z2_pairs && alloc_p < 0; p++) {
                        if (al.z2[p].mode == 1) {
                            if (al.z2[p].owner_e[0] < 0) { alloc_p = p; alloc_sub = 0; }
                            else if (al.z2[p].owner_e[1] < 0) { alloc_p = p; alloc_sub = 1; }
                        }
                    }
                    if (alloc_p < 0) {
                        for (int p = 0; p < al.z2_pairs; p++) {
                            if (al.z2[p].mode == 0) { alloc_p = p; alloc_sub = 0; break; }
                        }
                    }
                }

                if (alloc_p >= 0) {
                    const int u1_base = want_k2 ? (2 * alloc_p) : (2 * alloc_p + alloc_sub);
                    const int mult = want_k2 ? 2 : 1;
                    int idxs[16], n_idx = 0;
                    tp2_z2_collect_host_slots(al, u1_base, mult, idxs, &n_idx);
                    al.any_dirty = 1;
                    for (int ii = 0; ii < n_idx; ii++) {
                        const int he = al.z2_exps[idxs[ii]];
                        al.borrow_ref[he]++;
                        al.dirty_1b[he] = 1;
                        if (!S->x2_resident[(size_t)L * K31_E + (size_t)he] && !al.zeroed_in_moe[he]) {
                            tp2_queue_base_state(S, L, he, &pb);
                        }
                    }
                    if (want_k2) {
                        al.z2[alloc_p] = {2, {e, -1}, {soft_ep, 0}, {pri, 0.0f}};
                    } else {
                        al.z2[alloc_p].mode = 1;
                        al.z2[alloc_p].owner_e[alloc_sub] = e;
                        al.z2[alloc_p].last_epoch[alloc_sub] = soft_ep;
                        al.z2[alloc_p].priority[alloc_sub] = pri;
                    }
                    dirty_rtab[L] = 1;
                    ops.push_back({want_k2 ? 2 : 1, L, e, u1_base, pfc_sl});
                    n_arq++;
                }
            }
        }
    }

    if (ops.empty()) return 0;

    for (const mid_op& op : ops) {
        uint8_t* hbuf0 = S->h_x1_pf + (0 * (size_t)S->x1_pf_cap + (size_t)op.pfc_sl) * K31_S8_X2_RECORD_B;
        uint8_t* hbuf1 = (S->n_halves == 2)
            ? (S->h_x1_pf + (1 * (size_t)S->x1_pf_cap + (size_t)op.pfc_sl) * K31_S8_X2_RECORD_B)
            : nullptr;
        if (op.kind == -1) {
            const size_t dst_off0 = S->layers[op.L]->pool_a_off[(size_t)op.e];
            if (cudaMemcpyAsync(S->layers[op.L]->d_pool_a + dst_off0, hbuf0, K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -1;
            if (S->n_halves == 2) {
                const size_t dst_off1 = S->layers_h1[op.L]->pool_a_off[(size_t)op.e];
                if (cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + dst_off1, hbuf1, K31_S8_X1_PAYLOAD_B, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -1;
            }
            S->x2_stat_bytes_read += (uint64_t)S->n_halves * K31_S8_X1_RECORD_B;
            if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += (uint64_t)S->n_halves;
        } else if (op.kind == 0) {
            tp2_layer_arena& al = g_tp2_arena.L[op.L];
            const tp2_z1_pair& zp = al.z1[op.slot_idx];
            if (cudaMemcpyAsync(S->layers[op.L]->d_pool_a + zp.pool_a_off_h[0], hbuf0, K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -1;
            if (S->n_halves == 2 && cudaMemcpyAsync(S->layers_h1[op.L]->d_pool_a + zp.pool_a_off_h[1], hbuf1, K31_S8_X2_PAYLOAD_B, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -1;
            S->x2_stat_bytes_read += (uint64_t)S->n_halves * K31_S8_X2_RECORD_B;
            if (S->cfg.verify_runtime_crc) S->x2_stat_crc_ok += (uint64_t)S->n_halves;
        } else {
            tp2_layer_arena& al = g_tp2_arena.L[op.L];
            if (arq_2pass_upload_and_bind_ext(m, op.L, op.e, op.slot_idx, (op.kind == 2) ? 1 : 0,
                                              hbuf0, hbuf1,
                                              al.d_gu_d1, al.d_gu_d1s, al.d_dn_d1, al.d_dn_d1s,
                                              K31_S8_X2_RECORD_B, stream) != 0)
                return -1;
        }
        tp2_pfc_mark_dma_busy(op.pfc_sl);
        g_tp2_arena.pfc_hits++;
    }

    if (tp2_flush_all_layer_patches(m, S, pbs, stream) != K31_OK) return -1;
    if (arq_2pass_sync_dirty_rtab(m, dirty_rtab, stream) != 0) return -1;
    if (g_tp2_arena.pfc_dma_ev) {
        cudaEventRecord(g_tp2_arena.pfc_dma_ev, stream);
        g_tp2_arena.pfc_dma_pending = 1;
    }
    g_tp2_arena.mid_x2_prom  += n_x2;
    g_tp2_arena.mid_arq_prom += n_arq;
    return (int)ops.size();
}

int s8_tier_2pass_enter_job(k31_model* m, cudaStream_t stream) {
    g_tp2_arena.in_2pass = 1;
    if (!m || !m->s8 || !m->s8->is_x1_mode) return K31_OK;
    s8_tier_model* S = m->s8;
    if (S->x2_pf_lent_enabled || g_s8_lm.pf_keep_ws_cap > 0) {
        int rrc = s8t_x1_revoke_pf_lending(m, S, stream);
        if (rrc != K31_OK) return rrc;
    }
    return K31_OK;
}

int s8_tier_2pass_restore_all(k31_model* m, cudaStream_t stream) {
    g_tp2_arena.in_2pass = 0;
    g_tp2_arena.in_draft = 0;
    g_tp2_arena.in_verify = 0;
    if (!m || !m->s8 || !m->s8->is_x1_mode) return K31_OK;
    s8_tier_model* S = m->s8;
    if (S->x2_kv_max_cap > 0 && g_kv_x2.inited && S->n_halves == 2) {
        const int max_kv = std::min((int)g_kv_x2.slabs.size(), S->x2_kv_max_cap);
        for (int kv_i = 0; kv_i < max_kv; kv_i++) {
            const int32_t vsid = S->x2_kv_slot_base + kv_i;
            if (vsid < S->x2_tot_slots) {
                S->x2_slot_usable[(size_t)vsid] = g_kv_x2.slabs[(size_t)kv_i].usable ? 1 : 0;
            }
        }
        s8t_x1_refresh_lent_usable_cap(S);
    }
    if (!g_tp2_arena.inited) return K31_OK;
    tp2_pfc_invalidate(m->s8);
    int any_dirty = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!al.enabled) continue;
        memset(al.ewma, 0, sizeof(al.ewma));
        int exps[K31_E], n_exps = 0;
        for (int e = 0; e < K31_E; e++) {
            if (al.borrow_ref[e] > 0 || al.dirty_1b[e]) exps[n_exps++] = e;
        }
        if (n_exps > 0) {
            any_dirty = 1;
            int rc = s8t_tp2_restore_1b_experts_layer(m, L, exps, n_exps, stream);
            if (rc != K31_OK) return rc;
        }
    }
    if (any_dirty) {
        if (m->arq) arq_2pass_write_snapshot(m);
        else        s8t_write_x1_live_snapshot(m->s8, m);
    }
    return K31_OK;
}

void s8_tier_2pass_pfc_stats(uint64_t* out_hits, uint64_t* out_misses, uint64_t* out_waves) {
    if (out_hits)   *out_hits   = g_tp2_arena.pfc_hits;
    if (out_misses) *out_misses = g_tp2_arena.pfc_misses;
    if (out_waves)  *out_waves  = g_tp2_arena.pfc_waves;
}

void s8_tier_2pass_pfc_clear(k31_model* m) {
    if (m && m->s8) tp2_pfc_invalidate(m->s8);
}

static int tp2_env_overlap_on(void) {
    static int ov_on = -1;
    if (ov_on < 0) {
        const char* ev = getenv("K31_TP4_2PASS_OVERLAP");
        ov_on = (ev && *ev) ? (atoi(ev) > 0 ? 1 : 0) : 1;
    }
    return ov_on;
}

void s8_tier_2pass_set_overlap(int on) {
    g_tp2_arena.ov_active = (on > 0 && tp2_env_overlap_on() > 0) ? 1 : 0;
}

int s8_tier_2pass_overlap_active(void) {
    return (g_tp2_arena.ov_active > 0 && tp2_env_overlap_on() > 0) ? 1 : 0;
}

// Unified exact per-layer Step-A + Step-B Arena slot-allocation simulator & async NVMe O_DIRECT dispatcher.
// mode:
//   0 = normal Pass-1 sub-step boundary (uses g_tp2_arena.draft_picks)
//   1 = live mid-graph layer polling (combines draft_picks + live xl_log rows [0..M_rows-1] for L in [1..live_L_hi])
//   2 = post-prefill before DSpark feed (uses S->h_x1_pf_cnt or xl_log for next_ep = epoch + 1, stamps epoch)
//   3 = pre-Pass-2 verification background prefetch (uses current chunk's unpromoted hits for next_ep = epoch + 1, stamps epoch)
// Returns 1 if I/O pool was ready (wave submitted or nothing needed), 0 if previous I/O wave is still busy.
static int tp2_pfc_run_sim(k31_model* m, int mode, const uint16_t* xl_log, int M_rows,
                           int live_L_hi, int max_new_ops) {
    if (!s8_tier_2pass_overlap_active() || max_new_ops <= 0) return 1;
    if (!m || !m->s8 || !m->s8->is_x1_mode || !g_tp2_arena.inited) return 1;
    s8_tier_model* S = m->s8;
    if (S->x2_pf_lent_enabled || g_s8_lm.pf_keep_ws_cap > 0) {
        if (s8t_x1_revoke_pf_lending(m, S, S->x2_copy_s) != K31_OK) return 1;
    }
    const int eff_pfc_cap = std::min(TP2_PFC_CAP, S->x1_pf_cap - TP2_PFC_SCRATCH_CAP);
    if (!S->h_x1_pf || eff_pfc_cap < 64 || S->io.n_threads <= 0)
        return 1;

    tp2_pfc_ensure_init();
    // Never stall GPU compute: if previous NVMe wave is still in flight, let it continue!
    if (!tp2_pfc_reap(S, false)) return 0;

    struct pf_cand_op {
        int8_t   kind;
        uint8_t  cert;
        int16_t  rank_in_l;
        int16_t  L;
        int16_t  e;
        float    pri;
        int      fd[2];
        int      slice[2];
        int64_t  off[2];
        size_t   rec_b;
    };

    std::vector<pf_cand_op> cands;
    cands.reserve(384);
    const bool is_next_chunk_spec = (mode == 2 || mode == 3);
    const uint64_t sim_ep   = is_next_chunk_spec ? (g_tp2_arena.epoch + 1) : g_tp2_arena.epoch;
    const uint64_t stamp_ep = g_tp2_arena.epoch;
    const uint64_t cur_gen  = ++g_tp2_arena.pfc_gen;
    const bool do_decay     = is_next_chunk_spec || (g_tp2_arena.is_chunk_begin != 0);
    const float ewma_mul    = do_decay ? 0.88f : 1.0f;
    const int scan_hi       = (mode == 1) ? std::max(1, std::min(live_L_hi, K31_LAYERS - 1)) : (K31_LAYERS - 1);

    auto sim_evict_z2 = [](tp2_z2_pair* sz2, int z2_pairs, uint8_t* has_z2, int8_t* z2_tier, int target_e) {
        if ((unsigned)target_e < (unsigned)K31_E) {
            has_z2[target_e] = 0;
            z2_tier[target_e] = 0;
        }
        for (int p = 0; p < z2_pairs; p++) {
            tp2_z2_pair& zp = sz2[p];
            if (zp.mode == 2 && zp.owner_e[0] == target_e) {
                zp = {0, {-1, -1}, {0, 0}, {0.0f, 0.0f}};
                return;
            } else if (zp.mode == 1) {
                for (int sub = 0; sub < 2; sub++) {
                    if (zp.owner_e[sub] == target_e) {
                        zp.owner_e[sub] = -1;
                        zp.last_epoch[sub] = 0;
                        zp.priority[sub] = 0.0f;
                        if (zp.owner_e[0] < 0 && zp.owner_e[1] < 0) zp.mode = 0;
                        return;
                    }
                }
            }
        }
    };

    const bool pf_has_cnt = (mode == 2 && M_rows > 16 && S->h_x1_pf_cnt.size() >= (size_t)K31_LAYERS * K31_E);

    for (int L = 1; L < K31_LAYERS; L++) {
        const tp2_layer_arena& al = g_tp2_arena.L[L];
        if (!S->layers[L] || !al.enabled) continue;

        uint16_t l_pk[K31_E];
        memset(l_pk, 0, sizeof(l_pk));

        if (mode == 0 || mode == 1) {
            const uint16_t* dp_l = g_tp2_arena.draft_picks + (size_t)L * K31_E;
            memcpy(l_pk, dp_l, sizeof(l_pk));
            if (mode == 1 && L <= live_L_hi && xl_log && M_rows > 0) {
                const int mr = std::min(M_rows, 16);
                for (int r = 0; r < mr; r++) {
                    const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
                    for (int kk = 0; kk < K31_TOPK; kk++) {
                        const uint16_t e = __atomic_load_n(&row[kk], __ATOMIC_ACQUIRE);
                        if (e >= (uint16_t)K31_E) continue;
                        uint16_t wk = 0;
                        if (r == 0) {
                            wk = (kk < 4) ? 14u : ((kk < 8) ? 10u : ((kk < 12) ? 8u : 5u));
                        } else if (r < 6) {
                            wk = (kk < 4) ? 11u : ((kk < 8) ? 8u : ((kk < 12) ? 5u : 3u));
                        } else {
                            wk = (kk < 4) ? 4u : ((kk < 8) ? 2u : 0u);
                        }
                        const uint32_t nv = (uint32_t)l_pk[e] + (uint32_t)wk;
                        l_pk[e] = nv > 60000u ? 60000u : (uint16_t)nv;
                    }
                }
            }
        } else if (mode == 2) {
            if (pf_has_cnt) {
                const uint32_t* cnt_l = S->h_x1_pf_cnt.data() + (size_t)L * K31_E;
                for (int e = 0; e < K31_E; e++) {
                    const uint32_t c = cnt_l[e];
                    if (!c) continue;
                    l_pk[e] = (c >= 4u) ? 28u : ((c >= 2u) ? 18u : 12u);
                }
            } else if (xl_log && M_rows > 0) {
                const int mr = std::min(M_rows, 16);
                for (int r = 0; r < mr; r++) {
                    const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
                    for (int kk = 0; kk < K31_TOPK; kk++) {
                        const uint16_t e = row[kk];
                        if (e >= (uint16_t)K31_E) continue;
                        const uint16_t wk = (kk < 4) ? 14u : ((kk < 8) ? 10u : ((kk < 12) ? 8u : 5u));
                        const uint32_t nv = (uint32_t)l_pk[e] + (uint32_t)wk;
                        l_pk[e] = nv > 60000u ? 60000u : (uint16_t)nv;
                    }
                }
            }
        } else { // mode == 3: next-chunk near-threshold continuation candidates during Pass-2 verification
            const uint16_t* dp_l = g_tp2_arena.draft_picks + (size_t)L * K31_E;
            for (int e = 0; e < K31_E; e++) {
                const uint16_t pk0 = dp_l[e];
                if (!pk0) continue;
                // Simulate 1 primary hit in next_ep (do NOT mark already-resident experts with sim_ep if they don't need promotion)
                const size_t k = (size_t)L * K31_E + (size_t)e;
                bool needs_prom = (S->x2_resident[k] == 0);
                if (!needs_prom && al.arq_bound) {
                    int avail_mask = 0, res_tier = 0, arq_slot = -1;
                    if (arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot) && avail_mask != 0) {
                        const int target_tier = (avail_mask & 2) ? 2 : 1;
                        if (res_tier < target_tier) needs_prom = true;
                    }
                }
                if (needs_prom) l_pk[e] = (pk0 >= 16u) ? 16u : 14u;
            }
        }

        struct act_cand { int e; float pri; uint16_t pk; int is_prim; };
        act_cand lcands[K31_E];
        int nc = 0;
        for (int e = 0; e < K31_E; e++) {
            const uint16_t pk = l_pk[e];
            if (!pk) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const float wh = tp2_kl_weight_for(S, k);
            const float pri = al.ewma[e] * ewma_mul + ((float)pk * 0.125f) * wh;
            lcands[nc++] = {e, pri, pk, pk >= 8u ? 1 : 0};
        }
        if (nc == 0) continue;

        std::sort(lcands, lcands + nc, [](const act_cand& a, const act_cand& b) {
            if (a.is_prim != b.is_prim) return a.is_prim > b.is_prim;
            return (a.pri != b.pri) ? (a.pri > b.pri) : (a.e < b.e);
        });
        if (g_tp2_arena.branch_cap_per_l >= 0 && (mode == 0 || mode == 1)) {
            int n_prim = 0;
            while (n_prim < nc && lcands[n_prim].is_prim) n_prim++;
            nc = std::min(nc, n_prim + g_tp2_arena.branch_cap_per_l);
        } else if (is_next_chunk_spec && nc > 12) {
            nc = 12;
        }

        tp2_z1_pair sim_z1[TP2_MAX_Z1_PAIRS];
        tp2_z2_pair sim_z2[TP2_MAX_Z2_PAIRS];
        int16_t     sim_z1_of_exp[K31_E];
        uint8_t     sim_x2_res[K31_E];
        uint8_t     sim_x2_is_z1[K31_E];
        uint8_t     sim_has_arq[K31_E];
        int8_t      sim_z2_tier[K31_E];

        memcpy(sim_z1, al.z1, (size_t)al.z1_pairs * sizeof(tp2_z1_pair));
        if (al.arq_bound) memcpy(sim_z2, al.z2, (size_t)al.z2_pairs * sizeof(tp2_z2_pair));
        memcpy(sim_z1_of_exp, al.z1_of_exp, sizeof(sim_z1_of_exp));
        memset(sim_has_arq, 0, sizeof(sim_has_arq));
        memset(sim_z2_tier, 0xFF, sizeof(sim_z2_tier));

        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            sim_x2_res[e]   = S->x2_resident[k] ? 1u : 0u;
            sim_x2_is_z1[e] = (S->x2_exp_slot[k] == -4) ? 1u : 0u;
        }
        for (int p = 0; p < al.z1_pairs; p++) {
            if (sim_z1[p].used && sim_z1[p].owner_e >= 0) {
                const int oe = sim_z1[p].owner_e;
                if (do_decay) sim_z1[p].priority = al.ewma[oe] * 0.88f;
                if (arq_expert_holds_residual(m, L, oe)) sim_has_arq[oe] = 1u;
            }
        }
        if (al.arq_bound) {
            for (int p = 0; p < al.z2_pairs; p++) {
                if (sim_z2[p].mode == 2 && sim_z2[p].owner_e[0] >= 0) {
                    const int oe = sim_z2[p].owner_e[0];
                    if (do_decay) sim_z2[p].priority[0] = al.ewma[oe] * 0.88f;
                    sim_has_arq[oe] = 1u;
                } else if (sim_z2[p].mode == 1) {
                    for (int s = 0; s < 2; s++) {
                        const int oe = sim_z2[p].owner_e[s];
                        if (oe >= 0) {
                            if (do_decay) sim_z2[p].priority[s] = al.ewma[oe] * 0.88f;
                            sim_has_arq[oe] = 1u;
                        }
                    }
                }
            }
        }

        if (!is_next_chunk_spec) {
            for (int i = 0; i < nc; i++) {
                const int e = lcands[i].e;
                const float pri = lcands[i].pri;
                const int z1p = sim_z1_of_exp[e];
                if (z1p >= 0 && z1p < al.z1_pairs && sim_z1[z1p].used && sim_z1[z1p].owner_e == e) {
                    sim_z1[z1p].last_epoch = sim_ep;
                    sim_z1[z1p].priority = pri;
                }
                if (al.arq_bound) {
                    for (int p = 0; p < al.z2_pairs; p++) {
                        if (sim_z2[p].mode == 2 && sim_z2[p].owner_e[0] == e) {
                            sim_z2[p].last_epoch[0] = sim_ep;
                            sim_z2[p].priority[0] = pri;
                            break;
                        } else if (sim_z2[p].mode == 1) {
                            if (sim_z2[p].owner_e[0] == e) { sim_z2[p].last_epoch[0] = sim_ep; sim_z2[p].priority[0] = pri; break; }
                            if (sim_z2[p].owner_e[1] == e) { sim_z2[p].last_epoch[1] = sim_ep; sim_z2[p].priority[1] = pri; break; }
                        }
                    }
                }
            }
        }

        s8_layer_tier* TH[2] = {S->layers[L], S->layers_h1[L]};
        const bool can_read_x2 = (TH[0]->x2_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x2_fd >= 0)));
        const bool can_read_x1 = (TH[0]->x3_fd >= 0 && (S->n_halves == 1 || (TH[1] && TH[1]->x3_fd >= 0)));

        auto sim_find_z1 = [&](float pri, uint16_t pk, bool is_unavail) -> int {
            for (int p = 0; p < al.z1_pairs; p++) {
                if (!sim_z1[p].used) return p;
            }
            if (is_unavail) {
                if (pk < 8u && pri < 0.85f) return -1;
            } else {
                if (pk < 16u && pri < 1.85f) return -1;
            }
            int best_non_arq = -1;
            int best_with_arq = -1;
            for (int p = 0; p < al.z1_pairs; p++) {
                if (sim_z1[p].last_epoch == sim_ep) continue;
                const int oe = sim_z1[p].owner_e;
                const int harq = (oe >= 0 && sim_has_arq[oe]) ? 1 : 0;
                if (!harq) {
                    if (best_non_arq < 0 || sim_z1[p].last_epoch < sim_z1[best_non_arq].last_epoch ||
                        (sim_z1[p].last_epoch == sim_z1[best_non_arq].last_epoch && sim_z1[p].priority < sim_z1[best_non_arq].priority)) {
                        best_non_arq = p;
                    }
                } else {
                    if (best_with_arq < 0 || sim_z1[p].priority < sim_z1[best_with_arq].priority ||
                        (sim_z1[p].priority == sim_z1[best_with_arq].priority && sim_z1[p].last_epoch < sim_z1[best_with_arq].last_epoch)) {
                        best_with_arq = p;
                    }
                }
            }
            if (best_non_arq >= 0) {
                const uint64_t age = (sim_ep > sim_z1[best_non_arq].last_epoch) ? (sim_ep - sim_z1[best_non_arq].last_epoch) : 0;
                if ((is_unavail && age >= 1) ||
                    (age >= 2 && pri >= 1.20f * sim_z1[best_non_arq].priority) ||
                    pri >= 1.80f * sim_z1[best_non_arq].priority || pk >= 24u) {
                    return best_non_arq;
                }
                return -1;
            }
            if (best_with_arq >= 0 && pk >= 16u) {
                const uint64_t age = (sim_ep > sim_z1[best_with_arq].last_epoch) ? (sim_ep - sim_z1[best_with_arq].last_epoch) : 0;
                if ((age >= 6 && pri >= 1.65f * sim_z1[best_with_arq].priority) || pri >= 2.40f * sim_z1[best_with_arq].priority) {
                    return best_with_arq;
                }
            }
            return -1;
        };

        uint8_t sim_healed_1b[K31_E];
        memset(sim_healed_1b, 0, sizeof(sim_healed_1b));
        if (can_read_x2) {
            if (can_read_x1) {
                for (int i = 0; i < nc; i++) {
                    if (!lcands[i].is_prim && lcands[i].pk < 4u) continue;
                    const int e = lcands[i].e;
                    if (sim_x2_res[e]) continue;
                    if (al.borrow_ref[e] == 0 && al.dirty_1b[e]) {
                        sim_healed_1b[e] = 1u;
                        const int sl = tp2_pfc_lookup(-1, L, e);
                        if (sl >= 0) {
                            g_tp2_arena.pfc[sl].epoch = stamp_ep;
                            g_tp2_arena.pfc[sl].gen   = cur_gen;
                        } else {
                            pf_cand_op op;
                            memset(&op, 0, sizeof(op));
                            op.kind = -1; op.cert = 3; op.rank_in_l = (int16_t)i;
                            op.L = (int16_t)L; op.e = (int16_t)e; op.pri = lcands[i].pri;
                            op.rec_b = K31_S8_X1_RECORD_B;
                            for (int h = 0; h < S->n_halves; h++) {
                                op.fd[h] = TH[h]->x3_fd;
                                op.off[h] = (int64_t)e * (int64_t)K31_S8_X1_RECORD_B;
                                op.slice[h] = TH[h]->slice;
                            }
                            cands.push_back(op);
                        }
                    }
                }
            }
            for (int i = 0; i < nc; i++) {
                const int e = lcands[i].e;
                const float pri = lcands[i].pri;
                const uint16_t pk = lcands[i].pk;
                if (sim_x2_res[e]) continue;
                const bool is_unavail = !sim_healed_1b[e] && (s8_tier_is_x1_unavailable(S, L, e) != 0);
                if (!lcands[i].is_prim && pri < 2.20f) continue;
                if (!is_unavail && pk < 10u && pri < 1.50f) continue;
                const int best_p = sim_find_z1(pri, pk, is_unavail);
                if (best_p >= 0) {
                    tp2_z1_pair& zp = sim_z1[best_p];
                    if (zp.used && zp.owner_e >= 0) {
                        const int oe = zp.owner_e;
                        if (al.arq_bound && sim_has_arq[oe]) {
                            sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, oe);
                        }
                        sim_x2_res[oe] = 0;
                        sim_x2_is_z1[oe] = 0;
                        sim_z1_of_exp[oe] = -1;
                    }
                    zp.used = 1;
                    zp.owner_e = e;
                    zp.last_epoch = sim_ep;
                    zp.priority = pri;
                    sim_z1_of_exp[e] = (int16_t)best_p;
                    sim_x2_res[e] = 1u;
                    sim_x2_is_z1[e] = 1u;

                    const int sl = tp2_pfc_lookup(0, L, e);
                    if (sl >= 0) {
                        g_tp2_arena.pfc[sl].epoch = stamp_ep;
                        g_tp2_arena.pfc[sl].gen   = cur_gen;
                    } else {
                        pf_cand_op op;
                        memset(&op, 0, sizeof(op));
                        op.kind = 0;
                        op.cert = (is_unavail || pk >= 16u) ? 3 : (pk >= 14u ? 2 : 1);
                        op.rank_in_l = (int16_t)i;
                        op.L = (int16_t)L; op.e = (int16_t)e; op.pri = pri;
                        op.rec_b = K31_S8_X2_RECORD_B;
                        for (int h = 0; h < S->n_halves; h++) {
                            op.fd[h] = TH[h]->x2_fd;
                            op.off[h] = (int64_t)e * (int64_t)K31_S8_X2_RECORD_B;
                            op.slice[h] = TH[h]->slice;
                        }
                        cands.push_back(op);
                    }
                }
            }
        }

        if (!al.arq_bound) continue;
        const int z1_arq_cap = std::max(20, al.z1_pairs - 6);
        for (int i = 0; i < nc; i++) {
            const int e = lcands[i].e;
            const float pri = lcands[i].pri;
            const uint16_t pk = lcands[i].pk;
            if (!lcands[i].is_prim && pri < 2.20f) continue;
            if (pk < 10u && pri < 1.50f) continue;
            const int z1p = sim_z1_of_exp[e];
            const int can_bind_z2 = (sim_x2_res[e] && (!sim_x2_is_z1[e] || (z1p >= 0 && z1p < z1_arq_cap))) ? 1 : 0;
            if (!can_bind_z2) continue;

            int avail_mask = 0, res_tier = 0, arq_slot = -1;
            if (!arq_2pass_expert_state(m, L, e, &avail_mask, &res_tier, &arq_slot) || avail_mask == 0) continue;
            if (sim_z2_tier[e] >= 0) {
                res_tier = sim_z2_tier[e];
                if (res_tier == 0) arq_slot = -1;
            }
            const int want_k2 = (avail_mask & 2) ? 1 : 0;
            const int target_tier = want_k2 ? 2 : 1;
            if (res_tier == 1 && target_tier == 2 && pk < 16u && pri < 3.0f) continue;
            if (res_tier >= target_tier) continue;

            int alloc_p = -1, alloc_sub = 0;
            if (want_k2) {
                for (int p = 0; p < al.z2_pairs; p++) {
                    if (sim_z2[p].mode == 0) { alloc_p = p; break; }
                }
                if (alloc_p < 0) {
                    if (pk < 16u && pri < 1.80f) continue;
                    float best_vpri = 1e30f;
                    uint64_t best_vep = ~0ULL;
                    for (int p = 0; p < al.z2_pairs; p++) {
                        const tp2_z2_pair& zp = sim_z2[p];
                        uint64_t pep = 0; float ppri = 0.0f;
                        if (zp.mode == 2) {
                            if (zp.last_epoch[0] == sim_ep) continue;
                            pep = zp.last_epoch[0]; ppri = zp.priority[0];
                        } else {
                            if (zp.last_epoch[0] == sim_ep || zp.last_epoch[1] == sim_ep) continue;
                            pep = std::max(zp.last_epoch[0], zp.last_epoch[1]);
                            ppri = std::max(zp.priority[0], zp.priority[1]);
                        }
                        if (alloc_p < 0 || ppri < best_vpri || (ppri == best_vpri && pep < best_vep)) {
                            alloc_p = p; best_vep = pep; best_vpri = ppri;
                        }
                    }
                    if (alloc_p >= 0) {
                        const uint64_t age = (sim_ep > best_vep) ? (sim_ep - best_vep) : 0;
                        if (!((age >= 6 && pri >= 1.45f * best_vpri) || pri >= 2.10f * best_vpri)) {
                            alloc_p = -1;
                        }
                    }
                    if (alloc_p >= 0) {
                        if (arq_slot == -4 && res_tier == 1) sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, e);
                        if (sim_z2[alloc_p].mode == 2 && sim_z2[alloc_p].owner_e[0] >= 0)
                            sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, sim_z2[alloc_p].owner_e[0]);
                        else if (sim_z2[alloc_p].mode == 1) {
                            if (sim_z2[alloc_p].owner_e[0] >= 0) sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, sim_z2[alloc_p].owner_e[0]);
                            if (sim_z2[alloc_p].owner_e[1] >= 0) sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, sim_z2[alloc_p].owner_e[1]);
                        }
                    }
                } else if (arq_slot == -4 && res_tier == 1) {
                    sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, e);
                }
            } else {
                for (int p = 0; p < al.z2_pairs && alloc_p < 0; p++) {
                    if (sim_z2[p].mode == 1) {
                        if (sim_z2[p].owner_e[0] < 0) { alloc_p = p; alloc_sub = 0; }
                        else if (sim_z2[p].owner_e[1] < 0) { alloc_p = p; alloc_sub = 1; }
                    }
                }
                if (alloc_p < 0) {
                    for (int p = 0; p < al.z2_pairs; p++) {
                        if (sim_z2[p].mode == 0) { alloc_p = p; alloc_sub = 0; break; }
                    }
                }
                if (alloc_p < 0) {
                    if (pk < 16u && pri < 1.80f) continue;
                    float best_vpri = 1e30f;
                    uint64_t best_vep = ~0ULL;
                    for (int p = 0; p < al.z2_pairs; p++) {
                        const tp2_z2_pair& zp = sim_z2[p];
                        if (zp.mode == 1) {
                            for (int s = 0; s < 2; s++) {
                                if (zp.last_epoch[s] == sim_ep) continue;
                                if (alloc_p < 0 || zp.priority[s] < best_vpri ||
                                    (zp.priority[s] == best_vpri && zp.last_epoch[s] < best_vep)) {
                                    alloc_p = p; alloc_sub = s; best_vep = zp.last_epoch[s]; best_vpri = zp.priority[s];
                                }
                            }
                        } else if (zp.mode == 2 && zp.last_epoch[0] != sim_ep) {
                            if (alloc_p < 0 || zp.priority[0] < best_vpri ||
                                (zp.priority[0] == best_vpri && zp.last_epoch[0] < best_vep)) {
                                alloc_p = p; alloc_sub = 0; best_vep = zp.last_epoch[0]; best_vpri = zp.priority[0];
                            }
                        }
                    }
                    if (alloc_p >= 0) {
                        const uint64_t age = (sim_ep > best_vep) ? (sim_ep - best_vep) : 0;
                        if (!((age >= 6 && pri >= 1.45f * best_vpri) || pri >= 2.10f * best_vpri)) {
                            alloc_p = -1;
                        }
                    }
                    if (alloc_p >= 0) {
                        if (sim_z2[alloc_p].mode == 2 && sim_z2[alloc_p].owner_e[0] >= 0)
                            sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, sim_z2[alloc_p].owner_e[0]);
                        else if (sim_z2[alloc_p].mode == 1 && sim_z2[alloc_p].owner_e[alloc_sub] >= 0)
                            sim_evict_z2(sim_z2, al.z2_pairs, sim_has_arq, sim_z2_tier, sim_z2[alloc_p].owner_e[alloc_sub]);
                    }
                }
            }

            if (alloc_p >= 0) {
                if (want_k2) {
                    sim_z2[alloc_p].mode = 2;
                    sim_z2[alloc_p].owner_e[0] = e;
                    sim_z2[alloc_p].owner_e[1] = -1;
                    sim_z2[alloc_p].last_epoch[0] = sim_ep;
                    sim_z2[alloc_p].priority[0] = pri;
                } else {
                    sim_z2[alloc_p].mode = 1;
                    sim_z2[alloc_p].owner_e[alloc_sub] = e;
                    sim_z2[alloc_p].last_epoch[alloc_sub] = sim_ep;
                    sim_z2[alloc_p].priority[alloc_sub] = pri;
                }
                sim_has_arq[e] = 1u;
                sim_z2_tier[e] = (int8_t)target_tier;

                const int8_t akind = want_k2 ? 2 : 1;
                const int sl = tp2_pfc_lookup(akind, L, e);
                if (sl >= 0) {
                    g_tp2_arena.pfc[sl].epoch = stamp_ep;
                    g_tp2_arena.pfc[sl].gen   = cur_gen;
                } else {
                    const char* p0 = nullptr; const char* p1 = nullptr;
                    int64_t o0 = 0, o1 = 0;
                    int sl0 = 0, sl1 = 0;
                    const int ok0 = arq_2pass_get_s8_rec_info(m, 0, L, e, want_k2, &p0, &o0, &sl0);
                    const int ok1 = (S->n_halves == 1) ? 1 : arq_2pass_get_s8_rec_info(m, 1, L, e, want_k2, &p1, &o1, &sl1);
                    int od0 = 0, od1 = 0;
                    const int fd0 = ok0 ? tp2_get_arq_fd(p0, &od0) : -1;
                    const int fd1 = (S->n_halves == 1) ? 0 : (ok1 ? tp2_get_arq_fd(p1, &od1) : -1);
                    if (fd0 >= 0 && (S->n_halves == 1 || fd1 >= 0)) {
                        pf_cand_op op;
                        memset(&op, 0, sizeof(op));
                        op.kind = akind;
                        op.cert = (pk >= 16u) ? 3 : (pk >= 14u ? 2 : 1);
                        op.rank_in_l = (int16_t)i;
                        op.L = (int16_t)L; op.e = (int16_t)e; op.pri = pri;
                        op.rec_b = want_k2 ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
                        op.fd[0] = fd0; op.off[0] = o0; op.slice[0] = sl0;
                        if (S->n_halves == 2) {
                            op.fd[1] = fd1; op.off[1] = o1; op.slice[1] = sl1;
                        }
                        cands.push_back(op);
                    }
                }
            }
        }
    }

    if (cands.empty()) return 1;
    std::sort(cands.begin(), cands.end(), [](const pf_cand_op& a, const pf_cand_op& b) {
        if (a.cert != b.cert)           return a.cert > b.cert;
        if (a.rank_in_l != b.rank_in_l) return a.rank_in_l < b.rank_in_l;
        if (a.pri != b.pri)             return a.pri > b.pri;
        if (a.L != b.L)                 return a.L < b.L;
        return a.e < b.e;
    });

    const int limit = std::min((int)cands.size(), std::min(max_new_ops, eff_pfc_cap));
    g_tp2_arena.pfc_wave_slots.clear();
    g_tp2_arena.pfc_io_jobs.clear();
    g_tp2_arena.pfc_io_jobs.reserve((size_t)limit * (size_t)S->n_halves);

    for (int i = 0; i < limit; i++) {
        const pf_cand_op& op = cands[(size_t)i];
        const int sl = tp2_pfc_alloc_slot(eff_pfc_cap, stamp_ep, cur_gen, 1, scan_hi);
        if (sl < 0) break;
        tp2_pfc_slot& ps = g_tp2_arena.pfc[sl];
        ps.state = 1; // PFC_INFLIGHT
        ps.kind  = op.kind;
        ps.L     = op.L;
        ps.e     = op.e;
        ps.epoch = stamp_ep;
        ps.gen   = cur_gen;
        g_tp2_arena.pfc_wave_slots.push_back(sl);

        for (int h = 0; h < S->n_halves; h++) {
            s8_io_verify_job jb;
            jb.fd = op.fd[h];
            jb.file_off = op.off[h];
            jb.dst_host = S->h_x1_pf + ((size_t)h * (size_t)S->x1_pf_cap + (size_t)sl) * K31_S8_X2_RECORD_B;
            jb.nbytes = op.rec_b;
            jb.expect_L = op.L;
            jb.expect_e = op.e;
            jb.expect_s = op.slice[h];
            jb.verify_crc = S->cfg.verify_runtime_crc ? 2 : 0;
            jb.base_bits = (op.kind == -1) ? 1 : ((op.kind == 0) ? 2 : ((op.kind == 1) ? 11 : 12));
            g_tp2_arena.pfc_io_jobs.push_back(jb);
        }
    }

    if (g_tp2_arena.pfc_io_jobs.empty()) return 1;
    std::sort(g_tp2_arena.pfc_io_jobs.begin(), g_tp2_arena.pfc_io_jobs.end(),
              [](const s8_io_verify_job& a, const s8_io_verify_job& b) {
                  return (a.fd != b.fd) ? (a.fd < b.fd) : (a.file_off < b.file_off);
              });
    if (s8t_io_pool_submit(&S->io, g_tp2_arena.pfc_io_jobs.data(), (int)g_tp2_arena.pfc_io_jobs.size()) != K31_OK) {
        for (int sl : g_tp2_arena.pfc_wave_slots) g_tp2_arena.pfc[sl].state = 0;
        g_tp2_arena.pfc_wave_slots.clear();
        return 1;
    }
    g_tp2_arena.pfc_wave_active = 1;
    g_tp2_arena.pfc_waves++;
    return 1;
}

int s8_tier_2pass_prefetch_step(k31_model* m, int max_new_ops) {
    (void)tp2_pfc_run_sim(m, 0, nullptr, 0, 0, max_new_ops);
    return K31_OK;
}

int s8_tier_2pass_prefetch_live_layers(k31_model* m, const uint16_t* xl_log, int M_rows,
                                       int L_lo, int L_hi, int max_new_ops) {
    (void)L_lo;
    if (!xl_log || M_rows <= 0 || L_hi < 1) return 1;
    return tp2_pfc_run_sim(m, 1, xl_log, M_rows, L_hi, max_new_ops);
}

int s8_tier_2pass_prefetch_from_prefill(k31_model* m, const uint16_t* xl_log, int last_seg_M, int max_new_ops) {
    return tp2_pfc_run_sim(m, 2, xl_log, last_seg_M, K31_LAYERS - 1, max_new_ops);
}

int s8_tier_2pass_prefetch_next_chunk_spec(k31_model* m, int max_new_ops) {
    return tp2_pfc_run_sim(m, 3, nullptr, 0, K31_LAYERS - 1, max_new_ops);
}
