// host/livemix.cpp: Unified N-slice (1-slice TP8 / 8-slice Pendant) real-time asynchronous
// EXL3-3 <-> MXFP4 live expert swapper with Soft-Pin 100% scoring and 1-step VRAM Quarantine.
#include "livemix.h"
#include "fwd.h"
#include "model.h"
#include "pex.h"
#include "bits.h"
#include "st.h"
#include "s8_tier.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <pthread.h>
#include <math.h>
#include <atomic>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>

namespace {

static const int LM_MAX_SLICES = 8;
static const int LM_MAX_BATCH  = 32;
static const int LM_NM = K31_LAYERS * K31_E;   // 93 * 896 = 83,328 (layer 0 unused)
static const size_t LM_MX_ONE = K31_MX4_SLICE_BYTES;                   // 731,136 B (256-B aligned)
static const size_t LM_TR_ONE = ((size_t)K31_D * K31_I_R * 3) / 8;     // 516,096 B (256-B aligned)
static const size_t LM_SD_ONE = (size_t)K31_D * 2;                     //   7,168 B (256-B aligned)
static const size_t LM_SI_ONE = (size_t)K31_I_R * 2;                   //     768 B (256-B aligned)
static const size_t LM_MX_SLICE = 3 * LM_MX_ONE;                       // 2,193,408 B
static const size_t LM_X3_SLICE = 3 * (LM_TR_ONE + LM_SD_ONE + LM_SI_ONE); // 1,572,096 B
static const size_t LM_PAIR_SLICE = LM_MX_SLICE + LM_X3_SLICE;         // 3,765,504 B

struct lm_fsrc {
    int32_t file;
    int64_t off;
    int32_t bytes;
};

struct lm_mx_ptrs {
    const int16_t* p[3];
};

struct lm_x3_ptrs {
    const int16_t* tr[3];
    const __half*  suh[3];
    const __half*  svh[3];
};

struct lm_pair_ptrs {
    lm_mx_ptrs mx[LM_MAX_SLICES];
    lm_x3_ptrs x3[LM_MAX_SLICES];
};

struct lm_job_item {
    int Lu, u, Ld, d;
    lm_pair_ptrs pair;
};

struct lm_quarantine {
    lm_pair_ptrs pair;
    uint64_t release_step;
};

struct lm_exp_loc {
    // 0..2: u's MXFP4 (w1, w3, w2); 3..11: d's EXL3-3 (w1, w3, w2) x (trellis, suh, svh)
    lm_fsrc s[LM_MAX_SLICES][12];
};

struct lm_io_chunk {
    int32_t file;
    int     fd;
    int64_t off;
    int32_t bytes;
    uint8_t* h_ptr;
    void*   d_dst;
    int     rc;
};

struct lm_io_pool {
    int n_helpers;
    pthread_t th[15];
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    int stop;
    uint64_t gen;
    int active;
    std::atomic<size_t> next_idx;
    std::vector<lm_io_chunk> chunks;
    std::vector<size_t> order;
};

static void lm_io_run_chunks(lm_io_pool* P) {
    const size_t n = P->order.size();
    for (;;) {
        const size_t oi = P->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (oi >= n) break;
        lm_io_chunk& c = P->chunks[P->order[oi]];
        if (c.fd < 0 || c.bytes <= 0) { c.rc = -1; continue; }
        int64_t got = 0;
        int bad = 0;
        while (got < c.bytes) {
            ssize_t g = pread(c.fd, c.h_ptr + got, (size_t)(c.bytes - got), c.off + got);
            if (g <= 0) {
                if (g < 0 && errno == EINTR) continue;
                bad = 1;
                break;
            }
            got += g;
        }
        if (!bad) {
            posix_fadvise(c.fd, c.off, c.bytes, POSIX_FADV_DONTNEED);
            c.rc = 0;
        } else {
            c.rc = -1;
        }
    }
}

static void* lm_io_helper_main(void* arg) {
    lm_io_pool* P = (lm_io_pool*)arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&P->mu);
    while (!P->stop) {
        while (!P->stop && P->gen == seen) {
            pthread_cond_wait(&P->cv_go, &P->mu);
        }
        if (P->stop) break;
        seen = P->gen;
        pthread_mutex_unlock(&P->mu);

        lm_io_run_chunks(P);

        pthread_mutex_lock(&P->mu);
        if (--P->active == 0) pthread_cond_signal(&P->cv_done);
    }
    pthread_mutex_unlock(&P->mu);
    return 0;
}

struct lm_sp_hdr {
    char magic[8];
    uint32_t nl;
    uint32_t ne;
};

static int lm_load_softpin(const char* path, std::vector<float>* w_hit, std::vector<float>* seed) {
    if (!path || !*path) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    lm_sp_hdr hdr;
    const size_t nm = (size_t)LM_NM;
    std::vector<float> rank_dummy(nm, 0.0f);
    w_hit->assign(nm, 1.0f);
    seed->assign(nm, 0.0f);
    const bool ok = fread(&hdr, sizeof(hdr), 1, f) == 1 &&
                    memcmp(hdr.magic, "ARQSP001", 8) == 0 &&
                    hdr.nl == (uint32_t)K31_LAYERS &&
                    hdr.ne == (uint32_t)K31_E &&
                    fread(w_hit->data(), sizeof(float), nm, f) == nm &&
                    fread(rank_dummy.data(), sizeof(float), nm, f) == nm &&
                    fread(seed->data(), sizeof(float), nm, f) == nm &&
                    fgetc(f) == EOF;
    fclose(f);
    return ok ? 0 : -1;
}

static inline int64_t lm_want_bytes(int q) {
    if (q < 3) return (int64_t)LM_MX_ONE;
    const int j = (q - 3) / 3, part = (q - 3) % 3;
    if (part == 0) return (int64_t)LM_TR_ONE;
    const int64_t k_b = (j < 2) ? (int64_t)LM_SD_ONE : (int64_t)LM_SI_ONE;
    const int64_t n_b = (j < 2) ? (int64_t)LM_SI_ONE : (int64_t)LM_SD_ONE;
    return (part == 1) ? k_b : n_b;
}

static inline k31_moe_expert lm_make_mx_entry(const lm_mx_ptrs& m) {
    k31_moe_expert e;
    for (int j = 0; j < 3; j++) {
        e.tr[j] = m.p[j];
        e.suh[j] = (const __half*)m.p[j];
        e.svh[j] = (const __half*)m.p[j];
    }
    return e;
}

static inline k31_moe_expert lm_make_x3_entry(const lm_x3_ptrs& x) {
    k31_moe_expert e;
    for (int j = 0; j < 3; j++) {
        e.tr[j] = x.tr[j];
        e.suh[j] = x.suh[j];
        e.svh[j] = x.svh[j];
    }
    return e;
}

static inline int lm_is_mx_entry(const k31_moe_expert& e) {
    for (int j = 0; j < 3; j++) {
        if (!e.tr[j] || (const void*)e.suh[j] != (const void*)e.tr[j]) return 0;
    }
    return 1;
}

static inline int lm_is_x3_entry(const k31_moe_expert& e) {
    for (int j = 0; j < 3; j++) {
        if (!e.tr[j] || !e.suh[j] || !e.svh[j] || (const void*)e.suh[j] == (const void*)e.tr[j]) return 0;
    }
    return 1;
}

} // namespace

struct k31_livemix {
    int is_pex;                 // 0 = TP8 rank, 1 = Pendant daemon
    int who;                    // rank id or pex slot id
    int n_slices;               // 1 on TP8, 8 on Pendant
    int cuda_dev;
    int first_layer;            // lowest active layer on this node (triggers step-start decay on Pendant)
    int last_layer;             // highest active layer on this node (triggers step-end on Pendant)

    // Policy knobs
    int period;                 // minimum decode steps between swap dispatches (deterministic lockstep)
    int min_age;                // minimum steps a 4-bit expert is protected before eviction
    int admit_hits;             // minimum hits required before a cold 3-bit expert can promote
    float decay;                // per-decode-step score decay (default 0.99f)
    float evict_ratio;          // hysteresis: score[u] >= evict_ratio * score[d]
    float admit_score;          // minimum score required to promote
    int log_every;
    int softpin_on;
    int decode_batch;           // base pairs per decode swap dispatch on TP8 (default 4; Pendant 1)
    int max_decode_batch;       // dynamic long-context ceiling per decode dispatch on TP8 (default 12)
    int cur_dyn_batch;          // most recent dynamic batch quota selected
    int dyn_batch_on;           // 1 = deterministic (M_rows, kv_pos) dynamic batch scaling enabled
    int cur_kv_pos;             // active KV context position (identical across all TP8 ranks)
    int pf_on;                  // enable zero-wait background swapping during Prefill (default 1)
    int pf_batch;               // max pairs per prefill wave batch on TP8 (default 24)
    int pf_lperiod;             // active layers between nonblocking prefill harvests on Pendant (default 6)
    int stage_pairs;            // concurrent pairs fit in h_stage without mid-batch sync
    uint64_t pf_lcalls;
    float pf_last_hscale;

    // Pointers to live device MoE tables [93][n_slices]
    k31_moe_layer* tab[K31_LAYERS][LM_MAX_SLICES];
    uint8_t active_layer[K31_LAYERS];

    // File registry, persistent open fds & O(1) tensor offset table
    std::vector<std::string> files;
    std::vector<int> fds;
    int n_open_fds;
    std::unordered_map<std::string, int32_t> fidx;
    std::vector<lm_exp_loc> loc;            // [93 * 896]
    lm_io_pool* io_pool;

    // Spare device memory pool, pinned staging buffer, pinned table-entry patch ring
    void* d_spare_pool;
    size_t d_spare_bytes;
    uint8_t* h_stage;
    size_t h_stage_bytes;
    k31_moe_expert* h_patch;                // [64 * 2 * LM_MAX_SLICES] pinned ring
    uint32_t patch_pos;
    cudaStream_t copy_s;
    cudaEvent_t bg_ev;

    std::vector<lm_pair_ptrs> free_pairs;
    std::vector<lm_quarantine> quarantine;

    // Per-expert state [93 * 896]
    std::vector<uint8_t> avail;
    std::vector<uint8_t> is_mx;
    std::vector<uint8_t> from_init;
    std::vector<lm_mx_ptrs> cur_mx;         // [LM_NM * n_slices]
    std::vector<lm_x3_ptrs> cur_x3;         // [LM_NM * n_slices]
    std::vector<float> exp_score;
    std::vector<float> w_hit;
    std::vector<uint32_t> exp_hits;
    std::vector<uint64_t> promoted_step;
    std::vector<uint64_t> last_hit_step;
    std::vector<uint32_t> post_step_hits;
    std::vector<uint32_t> post_row_hits;

    int n_owned;
    int n_mx4;
    int n_init_mx4;
    int n_init_evicted;

    // Background worker thread state
    pthread_t bg_th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int bg_started;
    int bg_stop;
    int in_flight;
    int bg_req;
    int bg_done;
    int bg_err;
    int job_n;
    int job_from_pf;
    lm_job_item jobs[LM_MAX_BATCH];
    uint64_t job_bytes;
    uint64_t dispatch_step;
    uint64_t harvest_step;

    // Host staging buffer for per-wave prefill routing counts [93 * 896]
    std::vector<uint32_t> h_pfcnt;

    // Step mutex for pexd thread-safety
    pthread_mutex_t step_mu;

    // Telemetry
    uint64_t step_num;
    uint64_t stat_hits;
    uint64_t stat_pin_hits;
    uint64_t stat_dyn_hits;
    uint64_t stat_misses;
    uint64_t stat_pf_hits;
    uint64_t stat_pf_misses;
    uint64_t stat_pf_swaps;
    uint64_t stat_swaps;
    uint64_t stat_bytes_read;
    uint64_t stat_ev_0h;
    uint64_t stat_ev_sum_sh;
    uint64_t stat_ev_sum_life;
};

int livemix_want(void) {
    const char* lm = getenv("K31_LIVE_MIX");
    const char* xm = getenv("K31_XMIX");
    const char* s8 = getenv("K31_S8_CACHE");
    return (lm && atoi(lm) > 0 && ((xm && *xm) || (s8 && *s8))) ? 1 : 0;
}

int livemix_prefill_want(void) {
    if (!livemix_want()) return 0;
    const char* pf = getenv("K31_LIVEMIX_PREFILL");
    return (pf && *pf) ? (atoi(pf) != 0) : 1;
}

static int32_t lm_add_file(k31_livemix* M, const std::string& path) {
    auto it = M->fidx.find(path);
    if (it != M->fidx.end()) return it->second;
    int32_t id = (int32_t)M->files.size();
    M->files.push_back(path);
    M->fidx[path] = id;
    return id;
}

static void* lm_bg_worker(void* arg) {
    k31_livemix* M = (k31_livemix*)arg;
    cudaSetDevice(M->cuda_dev);
    const int wave_pairs = std::max(1, M->stage_pairs);
    for (;;) {
        pthread_mutex_lock(&M->mu);
        while (!M->bg_stop && !M->bg_req) {
            pthread_cond_wait(&M->cv, &M->mu);
        }
        if (M->bg_stop) {
            pthread_mutex_unlock(&M->mu);
            break;
        }
        const int jn = M->job_n;
        lm_job_item loc_jobs[LM_MAX_BATCH];
        for (int i = 0; i < jn; i++) loc_jobs[i] = M->jobs[i];
        M->bg_req = 0;
        pthread_mutex_unlock(&M->mu);

        std::unordered_map<int32_t, int> tmp_fds;
        int bad = 0;
        uint64_t total_read = 0;

        auto resolve_fd = [&](int32_t fid) -> int {
            if (fid < 0 || (size_t)fid >= M->files.size()) return -1;
            if ((size_t)fid < M->fds.size() && M->fds[(size_t)fid] >= 0) return M->fds[(size_t)fid];
            auto it = tmp_fds.find(fid);
            if (it != tmp_fds.end()) return it->second;
            int fd = open(M->files[(size_t)fid].c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                fprintf(stderr, "livemix(%s %d): open %s failed: %s\n",
                        M->is_pex ? "pex" : "rank", M->who, M->files[(size_t)fid].c_str(), strerror(errno));
                return -1;
            }
            tmp_fds[fid] = fd;
            return fd;
        };

        lm_io_pool* P = M->io_pool;
        for (int w0 = 0; w0 < jn && !bad; w0 += wave_pairs) {
            const int w1 = std::min(jn, w0 + wave_pairs);
            size_t stg_off = 0;
            P->chunks.clear();
            P->chunks.reserve((size_t)(w1 - w0) * (size_t)M->n_slices * 12u);

            auto push_chunk = [&](const lm_fsrc& r, void* d_dst) -> int {
                if (r.file < 0 || r.bytes <= 0 || stg_off + (size_t)r.bytes > M->h_stage_bytes) return -1;
                const int fd = resolve_fd(r.file);
                if (fd < 0) return -1;
                lm_io_chunk c;
                c.file  = r.file;
                c.fd    = fd;
                c.off   = r.off;
                c.bytes = r.bytes;
                c.h_ptr = M->h_stage + stg_off;
                c.d_dst = d_dst;
                c.rc    = -1;
                P->chunks.push_back(c);
                stg_off += ((size_t)r.bytes + 255u) & ~(size_t)255u;
                return 0;
            };

            for (int ji = w0; ji < w1 && !bad; ji++) {
                const lm_job_item& it = loc_jobs[ji];
                const size_t ku = (size_t)it.Lu * K31_E + (size_t)it.u;
                const size_t kd = (size_t)it.Ld * K31_E + (size_t)it.d;
                for (int sl = 0; sl < M->n_slices && !bad; sl++) {
                    for (int j = 0; j < 3 && !bad; j++) {
                        if (push_chunk(M->loc[ku].s[sl][j], (void*)it.pair.mx[sl].p[j])) bad = 1;
                    }
                    for (int j = 0; j < 3 && !bad; j++) {
                        const lm_fsrc* xs = &M->loc[kd].s[sl][3 + 3 * j];
                        if (push_chunk(xs[0], (void*)it.pair.x3[sl].tr[j]) ||
                            push_chunk(xs[1], (void*)it.pair.x3[sl].suh[j]) ||
                            push_chunk(xs[2], (void*)it.pair.x3[sl].svh[j])) {
                            bad = 1;
                        }
                    }
                }
            }
            if (bad) break;

            const size_t nc = P->chunks.size();
            P->order.resize(nc);
            for (size_t i = 0; i < nc; i++) P->order[i] = i;
            std::sort(P->order.begin(), P->order.end(), [&](size_t ia, size_t ib) {
                const lm_io_chunk& a = P->chunks[ia];
                const lm_io_chunk& b = P->chunks[ib];
                return (a.file != b.file) ? (a.file < b.file) : (a.off < b.off);
            });

            P->next_idx.store(0, std::memory_order_release);
            if (P->n_helpers > 0 && nc > 1) {
                pthread_mutex_lock(&P->mu);
                P->active = P->n_helpers;
                P->gen++;
                pthread_cond_broadcast(&P->cv_go);
                pthread_mutex_unlock(&P->mu);

                lm_io_run_chunks(P);

                pthread_mutex_lock(&P->mu);
                while (P->active > 0) pthread_cond_wait(&P->cv_done, &P->mu);
                pthread_mutex_unlock(&P->mu);
            } else {
                lm_io_run_chunks(P);
            }

            for (size_t i = 0; i < nc; i++) {
                const lm_io_chunk& c = P->chunks[i];
                if (c.rc != 0 ||
                    cudaMemcpyAsync(c.d_dst, c.h_ptr, (size_t)c.bytes, cudaMemcpyHostToDevice, M->copy_s) != cudaSuccess) {
                    bad = 1;
                    break;
                }
                total_read += (uint64_t)c.bytes;
            }
            if (!bad && w1 < jn && cudaStreamSynchronize(M->copy_s) != cudaSuccess) {
                bad = 1;
            }
        }
        for (auto& kv : tmp_fds) close(kv.second);

        if (!bad && cudaEventRecord(M->bg_ev, M->copy_s) != cudaSuccess) {
            bad = 1;
        }

        pthread_mutex_lock(&M->mu);
        M->job_bytes = total_read;
        M->bg_err = bad;
        M->bg_done = 1;
        pthread_cond_broadcast(&M->cv);
        pthread_mutex_unlock(&M->mu);
    }
    return 0;
}

static int lm_alloc_runtime(k31_livemix* M, int n_spare, const char* sp_path) {
    {
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 16384) {
            rlim_t target = (rl.rlim_max == RLIM_INFINITY || rl.rlim_max > 16384) ? 16384 : rl.rlim_max;
            if (target > rl.rlim_cur) { rl.rlim_cur = target; setrlimit(RLIMIT_NOFILE, &rl); }
        }
    }
    M->fds.assign(M->files.size(), -1);
    M->n_open_fds = 0;
    const size_t max_preopen = 4096;
    for (size_t fi = 0; fi < M->files.size() && fi < max_preopen; fi++) {
        int fd = open(M->files[fi].c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) break;
        M->fds[fi] = fd;
        M->n_open_fds++;
    }

    const size_t pair_bytes = (size_t)M->n_slices * LM_PAIR_SLICE;
    M->d_spare_bytes = (size_t)n_spare * pair_bytes;
    if (cudaMalloc(&M->d_spare_pool, M->d_spare_bytes) != cudaSuccess) {
        fprintf(stderr, "livemix(%s %d): cudaMalloc %.1f MB failed\n",
                M->is_pex ? "pex" : "rank", M->who, M->d_spare_bytes / 1e6);
        return -1;
    }
    const int want_stg_pairs = M->is_pex
        ? 1
        : std::max(1, std::min(n_spare, std::min(24, std::max(M->max_decode_batch, M->pf_on ? M->pf_batch : M->max_decode_batch))));
    M->stage_pairs = want_stg_pairs;
    const size_t one_stg_bytes = pair_bytes + (size_t)M->n_slices * 12u * 256u;
    M->h_stage_bytes = (size_t)M->stage_pairs * one_stg_bytes;
    if (cudaMallocHost((void**)&M->h_stage, M->h_stage_bytes) != cudaSuccess ||
        cudaMallocHost((void**)&M->h_patch, sizeof(k31_moe_expert) * 512 * (size_t)M->n_slices) != cudaSuccess) {
        fprintf(stderr, "livemix(%s %d): cudaMallocHost failed\n", M->is_pex ? "pex" : "rank", M->who);
        return -1;
    }
    if (cudaStreamCreateWithFlags(&M->copy_s, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&M->bg_ev, cudaEventDisableTiming) != cudaSuccess) {
        return -1;
    }

    int io_nth = 8;
    if (const char* ith = getenv("K31_LIVEMIX_IO_THREADS")) {
        if (*ith) io_nth = std::max(1, std::min(16, atoi(ith)));
    }
    lm_io_pool* P = new lm_io_pool();
    P->n_helpers = 0;
    P->stop = 0;
    P->gen = 0;
    P->active = 0;
    P->next_idx.store(0, std::memory_order_relaxed);
    pthread_mutex_init(&P->mu, 0);
    pthread_cond_init(&P->cv_go, 0);
    pthread_cond_init(&P->cv_done, 0);
    for (int t = 0; t < io_nth - 1; t++) {
        if (pthread_create(&P->th[t], 0, lm_io_helper_main, P) != 0) break;
        P->n_helpers++;
    }
    M->io_pool = P;

    uint8_t* ptr = (uint8_t*)M->d_spare_pool;
    for (int i = 0; i < n_spare; i++) {
        lm_pair_ptrs pr;
        memset(&pr, 0, sizeof(pr));
        for (int sl = 0; sl < M->n_slices; sl++) {
            for (int j = 0; j < 3; j++) {
                pr.mx[sl].p[j] = (const int16_t*)ptr;
                ptr += LM_MX_ONE;
            }
            for (int j = 0; j < 3; j++) {
                const size_t su_b = (j < 2) ? LM_SD_ONE : LM_SI_ONE;
                const size_t sv_b = (j < 2) ? LM_SI_ONE : LM_SD_ONE;
                pr.x3[sl].tr[j]  = (const int16_t*)ptr; ptr += LM_TR_ONE;
                pr.x3[sl].suh[j] = (const __half*)ptr;  ptr += su_b;
                pr.x3[sl].svh[j] = (const __half*)ptr;  ptr += sv_b;
            }
        }
        M->free_pairs.push_back(pr);
    }

    // Load Soft-Pin w_hit and initial decaying seed scores
    std::vector<float> seed;
    if (lm_load_softpin(sp_path, &M->w_hit, &seed) == 0) {
        M->softpin_on = 1;
        for (int k = K31_E; k < LM_NM; k++) {
            if (M->avail[(size_t)k] && M->is_mx[(size_t)k]) {
                M->exp_score[(size_t)k] = seed[(size_t)k] > 0.0f ? seed[(size_t)k] : 2.0f;
            }
        }
    } else {
        M->softpin_on = 0;
        M->w_hit.assign((size_t)LM_NM, 1.0f);
        for (int k = K31_E; k < LM_NM; k++) {
            if (M->avail[(size_t)k] && M->is_mx[(size_t)k]) M->exp_score[(size_t)k] = 3.0f;
        }
    }

    pthread_mutex_init(&M->mu, 0);
    pthread_cond_init(&M->cv, 0);
    pthread_mutex_init(&M->step_mu, 0);
    if (pthread_create(&M->bg_th, 0, lm_bg_worker, M) != 0) {
        return -1;
    }
    M->bg_started = 1;
    return 0;
}

static void lm_destroy(k31_livemix* M) {
    if (!M) return;
    if (M->bg_started) {
        pthread_mutex_lock(&M->mu);
        M->bg_stop = 1;
        pthread_cond_broadcast(&M->cv);
        pthread_mutex_unlock(&M->mu);
        pthread_join(M->bg_th, 0);
        pthread_mutex_destroy(&M->mu);
        pthread_cond_destroy(&M->cv);
        pthread_mutex_destroy(&M->step_mu);
        M->bg_started = 0;
    }
    if (M->step_num > 0 && (M->is_pex || M->who == 0)) {
        const uint64_t tot = M->stat_hits + M->stat_misses;
        const double hr = tot ? (100.0 * (double)M->stat_hits / (double)tot) : 0.0;
        const double bpw = 3.005 + (4.250 - 3.005) * (hr / 100.0);
        const uint64_t pft = M->stat_pf_hits + M->stat_pf_misses;
        const double pf_hr = pft ? (100.0 * (double)M->stat_pf_hits / (double)pft) : 0.0;
        const double pf_bpw = 3.005 + (4.250 - 3.005) * (pf_hr / 100.0);
        fprintf(stderr, "[%s %d] livemix (shutdown): steps=%llu hits=%llu/%llu (%.2f%% -> %.3f bpw) pf=%.2f%% (%.3f bpw, pf_swaps=%llu) swaps=%llu nvme=%.1f MB\n",
                M->is_pex ? "pex" : "rank", M->who, (unsigned long long)M->step_num,
                (unsigned long long)M->stat_hits, (unsigned long long)tot, hr, bpw,
                pf_hr, pf_bpw, (unsigned long long)M->stat_pf_swaps,
                (unsigned long long)M->stat_swaps, (double)M->stat_bytes_read / (1024.0 * 1024.0));
    }
    if (M->io_pool) {
        lm_io_pool* P = M->io_pool;
        M->io_pool = 0;
        if (P->n_helpers > 0) {
            pthread_mutex_lock(&P->mu);
            P->stop = 1;
            pthread_cond_broadcast(&P->cv_go);
            pthread_mutex_unlock(&P->mu);
            for (int t = 0; t < P->n_helpers; t++) pthread_join(P->th[t], 0);
        }
        pthread_mutex_destroy(&P->mu);
        pthread_cond_destroy(&P->cv_go);
        pthread_cond_destroy(&P->cv_done);
        delete P;
    }
    for (size_t fi = 0; fi < M->fds.size(); fi++) {
        if (M->fds[fi] >= 0) close(M->fds[fi]);
    }
    M->fds.clear();
    if (M->bg_ev) cudaEventDestroy(M->bg_ev);
    if (M->copy_s) cudaStreamDestroy(M->copy_s);
    if (M->h_patch) cudaFreeHost(M->h_patch);
    if (M->h_stage) cudaFreeHost(M->h_stage);
    if (M->d_spare_pool) cudaFree(M->d_spare_pool);
    delete M;
}

static int lm_harvest_and_dispatch(k31_livemix* M, cudaStream_t compute_s, int nonblocking = 0) {
    const uint64_t S = M->step_num;

    // 1. Reclaim quarantined slot pairs
    if (!M->quarantine.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < M->quarantine.size(); i++) {
            if (M->quarantine[i].release_step <= S) {
                M->free_pairs.push_back(M->quarantine[i].pair);
            } else {
                M->quarantine[w++] = M->quarantine[i];
            }
        }
        M->quarantine.resize(w);
    }

    // 2. Harvest completed background DMA batch:
    //    - nonblocking == 1 (Pendant Prefill): zero-wait peek via bg_done + cudaEventQuery(bg_ev)
    //    - nonblocking == 0 (TP8 deterministic lockstep & Decode): harvest at S >= harvest_step
    if (M->in_flight && (nonblocking || S >= M->harvest_step)) {
        int err = 0;
        uint64_t rb = 0;
        bool ev_ok = false;
        if (nonblocking) {
            pthread_mutex_lock(&M->mu);
            const int rdy = M->bg_done;
            err = M->bg_err;
            rb = M->job_bytes;
            pthread_mutex_unlock(&M->mu);
            if (!rdy) return 0;
            if (!err) {
                cudaError_t qe = cudaEventQuery(M->bg_ev);
                if (qe == cudaErrorNotReady) return 0;
                ev_ok = (qe == cudaSuccess);
            }
            pthread_mutex_lock(&M->mu);
            M->bg_done = 0;
            pthread_mutex_unlock(&M->mu);
        } else {
            pthread_mutex_lock(&M->mu);
            while (!M->bg_done) pthread_cond_wait(&M->cv, &M->mu);
            err = M->bg_err;
            rb = M->job_bytes;
            M->bg_done = 0;
            pthread_mutex_unlock(&M->mu);
            if (!err) ev_ok = (cudaEventSynchronize(M->bg_ev) == cudaSuccess);
        }

        const int jn = M->job_n;
        if (!err && ev_ok) {
            const uint32_t ring_cap = 512 * (uint32_t)M->n_slices;
            for (int ji = 0; ji < jn; ji++) {
                const int Lu = M->jobs[ji].Lu, u = M->jobs[ji].u, Ld = M->jobs[ji].Ld, d = M->jobs[ji].d;
                const size_t ku = (size_t)Lu * K31_E + (size_t)u;
                const size_t kd = (size_t)Ld * K31_E + (size_t)d;
                const lm_pair_ptrs& np = M->jobs[ji].pair;

                lm_pair_ptrs oldp;
                memset(&oldp, 0, sizeof(oldp));
                for (int sl = 0; sl < M->n_slices; sl++) {
                    oldp.x3[sl] = M->cur_x3[ku * (size_t)M->n_slices + (size_t)sl];
                    oldp.mx[sl] = M->cur_mx[kd * (size_t)M->n_slices + (size_t)sl];

                    M->cur_mx[ku * (size_t)M->n_slices + (size_t)sl] = np.mx[sl];
                    M->cur_x3[kd * (size_t)M->n_slices + (size_t)sl] = np.x3[sl];

                    k31_moe_expert* pu = &M->h_patch[M->patch_pos % ring_cap]; M->patch_pos++;
                    k31_moe_expert* pd = &M->h_patch[M->patch_pos % ring_cap]; M->patch_pos++;
                    *pu = lm_make_mx_entry(np.mx[sl]);
                    *pd = lm_make_x3_entry(np.x3[sl]);

                    k31_moe_expert* dtab_u = (k31_moe_expert*)M->tab[Lu][sl]->experts;
                    k31_moe_expert* dtab_d = (k31_moe_expert*)M->tab[Ld][sl]->experts;
                    if (cudaMemcpyAsync(dtab_u + u, pu, sizeof(k31_moe_expert), cudaMemcpyHostToDevice, compute_s) != cudaSuccess ||
                        cudaMemcpyAsync(dtab_d + d, pd, sizeof(k31_moe_expert), cudaMemcpyHostToDevice, compute_s) != cudaSuccess) {
                        return -1;
                    }
                }

                // Eviction telemetry on d
                if (M->from_init[kd]) {
                    M->from_init[kd] = 0;
                    M->n_init_evicted++;
                } else {
                    const uint32_t sh = M->post_step_hits[kd];
                    if (sh == 0) M->stat_ev_0h++;
                    M->stat_ev_sum_sh += sh;
                    M->stat_ev_sum_life += (S >= M->promoted_step[kd]) ? (S - M->promoted_step[kd]) : 0;
                }
                M->is_mx[kd] = 0;
                M->exp_hits[kd] = 0;
                M->post_step_hits[kd] = 0;
                M->post_row_hits[kd] = 0;

                // Promotion state on u
                M->is_mx[ku] = 1;
                M->from_init[ku] = 0;
                M->promoted_step[ku] = S;
                M->last_hit_step[ku] = 0;
                M->post_step_hits[ku] = 0;
                M->post_row_hits[ku] = 0;

                M->quarantine.push_back({oldp, S + 1});
                M->stat_swaps++;
                if (M->job_from_pf) M->stat_pf_swaps++;
            }
            M->stat_bytes_read += rb;
        } else {
            for (int ji = 0; ji < jn; ji++) M->free_pairs.push_back(M->jobs[ji].pair);
        }
        M->in_flight = 0;
        M->job_n = 0;
    }

    return 0;
}

static void lm_select_and_kick(k31_livemix* M, int max_batch = 1, int from_pf = 0) {
    const uint64_t S = M->step_num;
    if (M->in_flight || M->free_pairs.empty() || M->n_mx4 <= 0 || max_batch <= 0) return;
    if (!from_pf && (S % (uint64_t)M->period) != 0) return;

    const int cap = std::min(std::min(max_batch, LM_MAX_BATCH), (int)M->free_pairs.size());
    if (cap <= 0) return;

    int chosen = 0;
    int sel_u[LM_MAX_BATCH], sel_d[LM_MAX_BATCH];

    if (cap == 1) {
        int best_u = -1;
        float best_sc = -1.0f;
        int worst_d = -1;
        float worst_sc = 1e30f;

        for (int k = K31_E; k < LM_NM; k++) {
            if (!M->avail[(size_t)k]) continue;
            const float sc = M->exp_score[(size_t)k];
            if (!M->is_mx[(size_t)k]) {
                if (M->exp_hits[(size_t)k] >= (uint32_t)M->admit_hits && sc >= M->admit_score) {
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_u = k;
                    }
                }
            } else {
                if (S >= M->promoted_step[(size_t)k] + (uint64_t)M->min_age) {
                    if (sc < worst_sc) {
                        worst_sc = sc;
                        worst_d = k;
                    }
                }
            }
        }
        if (best_u >= 0 && worst_d >= 0 && best_sc >= M->evict_ratio * worst_sc) {
            sel_u[0] = best_u;
            sel_d[0] = worst_d;
            chosen = 1;
        }
    } else {
        std::vector<int> cold, warm;
        cold.reserve(2048);
        warm.reserve(2048);
        for (int k = K31_E; k < LM_NM; k++) {
            if (!M->avail[(size_t)k]) continue;
            const float sc = M->exp_score[(size_t)k];
            if (!M->is_mx[(size_t)k]) {
                if (M->exp_hits[(size_t)k] >= (uint32_t)M->admit_hits && sc >= M->admit_score) cold.push_back(k);
            } else {
                if (S >= M->promoted_step[(size_t)k] + (uint64_t)M->min_age) warm.push_back(k);
            }
        }
        const int nb = std::min(cap, (int)std::min(cold.size(), warm.size()));
        if (nb > 0) {
            auto cmp_cold = [&](int a, int b) {
                const float sa = M->exp_score[(size_t)a], sb = M->exp_score[(size_t)b];
                return (sa != sb) ? (sa > sb) : (a < b);
            };
            auto cmp_warm = [&](int a, int b) {
                const float sa = M->exp_score[(size_t)a], sb = M->exp_score[(size_t)b];
                return (sa != sb) ? (sa < sb) : (a < b);
            };
            if ((int)cold.size() > nb) std::partial_sort(cold.begin(), cold.begin() + nb, cold.end(), cmp_cold);
            else std::sort(cold.begin(), cold.end(), cmp_cold);
            if ((int)warm.size() > nb) std::partial_sort(warm.begin(), warm.begin() + nb, warm.end(), cmp_warm);
            else std::sort(warm.begin(), warm.end(), cmp_warm);

            for (int i = 0; i < nb; i++) {
                if (!(M->exp_score[(size_t)cold[(size_t)i]] >= M->evict_ratio * M->exp_score[(size_t)warm[(size_t)i]])) break;
                sel_u[chosen] = cold[(size_t)i];
                sel_d[chosen] = warm[(size_t)i];
                chosen++;
            }
        }
    }

    if (chosen <= 0) return;

    pthread_mutex_lock(&M->mu);
    M->job_n = chosen;
    M->job_from_pf = from_pf;
    for (int i = 0; i < chosen; i++) {
        lm_pair_ptrs pr = M->free_pairs.back();
        M->free_pairs.pop_back();
        M->jobs[i].Lu = sel_u[i] / K31_E;
        M->jobs[i].u  = sel_u[i] % K31_E;
        M->jobs[i].Ld = sel_d[i] / K31_E;
        M->jobs[i].d  = sel_d[i] % K31_E;
        M->jobs[i].pair = pr;
    }
    M->job_bytes = 0;
    M->bg_err = 0;
    M->bg_done = 0;
    M->bg_req = 1;
    M->in_flight = 1;
    M->dispatch_step = S;
    const uint64_t hmargin = from_pf ? std::max((uint64_t)M->period, (uint64_t)((chosen > 1) ? 8 : M->period))
                                     : (uint64_t)M->period;
    M->harvest_step = S + hmargin;
    pthread_cond_signal(&M->cv);
    pthread_mutex_unlock(&M->mu);
}

static void lm_print_summary(const k31_livemix* M, const char* tag) {
    if (!M || (M->who != 0 && !M->is_pex)) return;
    const uint64_t tot = M->stat_hits + M->stat_misses;
    const double hr = tot ? (100.0 * (double)M->stat_hits / (double)tot) : 0.0;
    const double bpw = 3.005 + (4.250 - 3.005) * (hr / 100.0);
    const uint64_t pft = M->stat_pf_hits + M->stat_pf_misses;
    const double pf_hr = pft ? (100.0 * (double)M->stat_pf_hits / (double)pft) : 0.0;
    const double pf_bpw = 3.005 + (4.250 - 3.005) * (pf_hr / 100.0);
    const uint64_t dyn_ev = (M->stat_swaps > (uint64_t)M->n_init_evicted) ? (M->stat_swaps - (uint64_t)M->n_init_evicted) : 0;
    fprintf(stderr,
            "[%s %d] livemix (%s): steps=%llu dyn_b=%d/%d(kv=%d) mx4=%d/%d (init_ev=%d/%d %.1f%%) hits=%llu/%llu (%.2f%% -> %.3f bpw; init=%.2f%% dyn=%.2f%%) "
            "pf=%.2f%% (%.3f bpw, pf_swaps=%llu) swaps=%llu (0h=%.2f%% avg_sh=%.1f life=%.0f) nvme=%.1f MB\n",
            M->is_pex ? "pex" : "rank", M->who, tag,
            (unsigned long long)M->step_num, M->cur_dyn_batch, M->max_decode_batch, M->cur_kv_pos,
            M->n_mx4, M->n_owned,
            M->n_init_evicted, M->n_init_mx4, M->n_init_mx4 ? (100.0 * M->n_init_evicted / M->n_init_mx4) : 0.0,
            (unsigned long long)M->stat_hits, (unsigned long long)tot, hr, bpw,
            tot ? (100.0 * M->stat_pin_hits / (double)tot) : 0.0,
            tot ? (100.0 * M->stat_dyn_hits / (double)tot) : 0.0,
            pf_hr, pf_bpw, (unsigned long long)M->stat_pf_swaps,
            (unsigned long long)M->stat_swaps,
            dyn_ev ? (100.0 * M->stat_ev_0h / (double)dyn_ev) : 0.0,
            dyn_ev ? ((double)M->stat_ev_sum_sh / (double)dyn_ev) : 0.0,
            dyn_ev ? ((double)M->stat_ev_sum_life / (double)dyn_ev) : 0.0,
            (double)M->stat_bytes_read / (1024.0 * 1024.0));
}

// =================================================================================================
// TP8 Rank Implementation (1 slice per expert)
// =================================================================================================

static int lm_parse_tp_index(k31_livemix* M, const std::string& root, const std::string& idx_rel, int is_mx) {
    std::string txt;
    const std::string path = root + "/" + idx_rel;
    if (read_text(path.c_str(), &txt)) {
        fprintf(stderr, "[rank %d] livemix: cannot read %s\n", M->who, path.c_str());
        return -1;
    }
    size_t p = txt.find("\"weight_map\"");
    if (p == std::string::npos) return -1;
    p = txt.find('{', p);
    if (p == std::string::npos) return -1;
    p++;

    // Group keys by relative file so each safetensors header is opened only once
    struct want_entry { int k; int q; std::string key; };
    std::unordered_map<std::string, std::vector<want_entry> > by_file;
    const char* pfx = "language_model.model.layers.";
    const size_t pfx_len = strlen(pfx);

    for (;;) {
        while (p < txt.size() && (txt[p] == ' ' || txt[p] == ',' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == '\t')) p++;
        if (p >= txt.size() || txt[p] == '}') break;
        if (txt[p] != '"') return -1;
        const size_t k0 = p + 1;
        const size_t k1 = txt.find('"', k0);
        if (k1 == std::string::npos) return -1;
        const size_t v0 = txt.find('"', k1 + 1);
        if (v0 == std::string::npos) return -1;
        const size_t v1 = txt.find('"', v0 + 1);
        if (v1 == std::string::npos) return -1;

        if (k1 - k0 > pfx_len && !memcmp(txt.data() + k0, pfx, pfx_len)) {
            const char* s = txt.data() + k0 + pfx_len;
            char* end = 0;
            long L = strtol(s, &end, 10);
            const char* mid = ".block_sparse_moe.experts.";
            const size_t mid_len = strlen(mid);
            if (L >= 1 && L < K31_LAYERS && (size_t)(txt.data() + k1 - end) > mid_len && !memcmp(end, mid, mid_len)) {
                char* end2 = 0;
                long e = strtol(end + mid_len, &end2, 10);
                if (e >= 0 && e < K31_E && *end2 == '.') {
                    const int idx = (int)L * K31_E + (int)e;
                    if (M->avail[(size_t)idx]) {
                        const std::string sfx(end2 + 1, (size_t)(txt.data() + k1 - (end2 + 1)));
                        int j = -1;
                        if (sfx.compare(0, 3, "w1.") == 0) j = 0;
                        else if (sfx.compare(0, 3, "w3.") == 0) j = 1;
                        else if (sfx.compare(0, 3, "w2.") == 0) j = 2;
                        if (j >= 0) {
                            const std::string part = sfx.substr(3);
                            int q = -1;
                            if (is_mx && part == "mx4") q = j;
                            else if (!is_mx && part == "trellis") q = 3 + 3 * j + 0;
                            else if (!is_mx && part == "suh")     q = 3 + 3 * j + 1;
                            else if (!is_mx && part == "svh")     q = 3 + 3 * j + 2;
                            if (q >= 0) {
                                by_file[txt.substr(v0 + 1, v1 - v0 - 1)].push_back({idx, q, txt.substr(k0, k1 - k0)});
                            }
                        }
                    }
                }
            }
        }
        p = v1 + 1;
    }

    for (auto& kv : by_file) {
        const std::string full = root + "/" + kv.first;
        st_file sf;
        if (st_open(full.c_str(), &sf)) {
            fprintf(stderr, "[rank %d] livemix: cannot open %s\n", M->who, full.c_str());
            return -1;
        }
        const int32_t fid = lm_add_file(M, full);
        const char* want_dt_mx = "U8";
        for (const want_entry& w : kv.second) {
            auto it = sf.tensors.find(w.key);
            if (it == sf.tensors.end()) return -1;
            const char* want_dt = (w.q < 3) ? want_dt_mx : (((w.q - 3) % 3 == 0) ? "I16" : "F16");
            const int64_t nb = it->second.end - it->second.begin;
            if (it->second.dtype != want_dt || nb != lm_want_bytes(w.q)) {
                fprintf(stderr, "[rank %d] livemix: bad tensor %s in %s (%s %lld B)\n",
                        M->who, w.key.c_str(), full.c_str(), it->second.dtype.c_str(), (long long)nb);
                return -1;
            }
            M->loc[(size_t)w.k].s[0][w.q] = {fid, sf.data_base + it->second.begin, (int32_t)nb};
        }
    }
    return 0;
}

int livemix_tp_init(k31_engine* E) {
    if (!E || !E->m) return -1;
    E->livemix = 0;
    if (!livemix_want() || E->m->world == 4) return 0;
    k31_model* m = E->m;
    if (!m->s8 && (m->root.empty() || m->x3_index.empty() || m->mx_index.empty())) {
        fprintf(stderr, "[rank %d] livemix: missing x3/mx4 weight indexes in %s\n", m->rank, m->root.c_str());
        return -1;
    }

    k31_livemix* M = new k31_livemix();
    memset(M->tab, 0, sizeof(M->tab));
    memset(M->active_layer, 0, sizeof(M->active_layer));
    M->is_pex = 0;
    M->who = m->rank;
    M->n_slices = 1;
    M->cuda_dev = 0;
    cudaGetDevice(&M->cuda_dev);
    M->first_layer = 1;
    M->last_layer = 92;

    M->period      = getenv("K31_LIVEMIX_PERIOD")      ? std::max(1, atoi(getenv("K31_LIVEMIX_PERIOD"))) : 2;
    M->min_age     = getenv("K31_LIVEMIX_MIN_AGE")     ? std::max(1, atoi(getenv("K31_LIVEMIX_MIN_AGE"))) : 16;
    M->admit_hits  = getenv("K31_LIVEMIX_ADMIT_HITS")  ? std::max(1, atoi(getenv("K31_LIVEMIX_ADMIT_HITS"))) : 2;
    M->decay       = getenv("K31_LIVEMIX_DECAY")       ? (float)atof(getenv("K31_LIVEMIX_DECAY")) : 0.99f;
    M->evict_ratio = getenv("K31_LIVEMIX_EVICT_RATIO") ? (float)atof(getenv("K31_LIVEMIX_EVICT_RATIO")) : 1.50f;
    M->admit_score = getenv("K31_LIVEMIX_ADMIT_SCORE") ? (float)atof(getenv("K31_LIVEMIX_ADMIT_SCORE")) : 2.10f;
    M->log_every   = getenv("K31_LIVEMIX_LOG_EVERY")   ? atoi(getenv("K31_LIVEMIX_LOG_EVERY")) : 200;
    M->decode_batch = getenv("K31_LIVEMIX_BATCH")      ? std::max(1, std::min(LM_MAX_BATCH, atoi(getenv("K31_LIVEMIX_BATCH")))) : 4;
    const char* db_s = getenv("K31_LIVEMIX_DYN_BATCH");
    M->dyn_batch_on = (db_s && *db_s) ? (atoi(db_s) != 0) : 1;
    M->max_decode_batch = getenv("K31_LIVEMIX_MAX_BATCH")
        ? std::max(M->decode_batch, std::min(LM_MAX_BATCH, atoi(getenv("K31_LIVEMIX_MAX_BATCH"))))
        : (M->dyn_batch_on ? std::max(M->decode_batch, 12) : M->decode_batch);
    M->cur_dyn_batch = M->decode_batch;
    M->cur_kv_pos  = 0;
    M->pf_on       = livemix_prefill_want();
    M->pf_batch    = getenv("K31_LIVEMIX_PF_BATCH")    ? std::max(1, std::min(LM_MAX_BATCH, atoi(getenv("K31_LIVEMIX_PF_BATCH")))) : 24;
    M->pf_lperiod  = 0;
    M->stage_pairs = 1;
    M->pf_lcalls   = 0;
    M->pf_last_hscale = 1.0f;
    M->n_open_fds  = 0;
    M->io_pool     = 0;
    const int dec_spare = 2 * M->max_decode_batch + 4;
    const int def_spare = M->pf_on ? std::max(dec_spare, 2 * M->pf_batch + 4) : dec_spare;
    const int n_spare   = getenv("K31_LIVEMIX_SPARE")  ? std::max(2, atoi(getenv("K31_LIVEMIX_SPARE"))) : def_spare;
    M->h_pfcnt.assign((size_t)LM_NM, 0);

    M->loc.resize((size_t)LM_NM);
    for (int k = 0; k < LM_NM; k++)
        for (int sl = 0; sl < LM_MAX_SLICES; sl++)
            for (int q = 0; q < 12; q++) M->loc[(size_t)k].s[sl][q] = {-1, 0, 0};

    M->avail.assign((size_t)LM_NM, 0);
    M->is_mx.assign((size_t)LM_NM, 0);
    M->from_init.assign((size_t)LM_NM, 0);
    M->cur_mx.resize((size_t)LM_NM);
    M->cur_x3.resize((size_t)LM_NM);
    M->exp_score.assign((size_t)LM_NM, 0.0f);
    M->exp_hits.assign((size_t)LM_NM, 0);
    M->promoted_step.assign((size_t)LM_NM, 0);
    M->last_hit_step.assign((size_t)LM_NM, 0);
    M->post_step_hits.assign((size_t)LM_NM, 0);
    M->post_row_hits.assign((size_t)LM_NM, 0);

    std::vector<k31_moe_expert> h((size_t)K31_E);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (m->L[L].mixed) continue;
        k31_moe_layer* t = &m->L[L].moe_dev;
        if (!t->experts || t->n_experts != K31_E) continue;
        // Promote pure EXL3/MX4 single-form layers to K31_MOE_FMT_MIX (K=3) so any layer can accept swaps
        if (t->fmt == K31_MOE_FMT_EXL3 || t->fmt == K31_MOE_FMT_MX4) {
            t->fmt = K31_MOE_FMT_MIX;
            if (t->K == 4 || t->K == 0) t->K = 3;
        }
        if (t->fmt != K31_MOE_FMT_MIX) continue;

        if (cudaMemcpy(h.data(), t->experts, sizeof(k31_moe_expert) * (size_t)K31_E, cudaMemcpyDeviceToHost) != cudaSuccess) {
            lm_destroy(M); return -1;
        }
        M->tab[L][0] = t;
        M->active_layer[L] = 1;
        M->last_layer = L;

        for (int e = 0; e < K31_E; e++) {
            const k31_moe_expert& ex = h[(size_t)e];
            if (!ex.tr[0]) continue; // owned by Pendant or cold on NVMe
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (m->s8) {
                std::string mx_f, x3_f;
                int64_t mx_off = 0, x3_off = 0;
                if (!s8_tier_livemix_info(m->s8, L, e, &mx_f, &mx_off, &x3_f, &x3_off)) continue;
                const int32_t fid_mx = lm_add_file(M, mx_f);
                const int32_t fid_x3 = lm_add_file(M, x3_f);
                for (int j = 0; j < 3; j++) {
                    M->loc[k].s[0][j] = {fid_mx, mx_off + (int64_t)j * (int64_t)K31_S8_MX4_MAT_B, (int32_t)K31_S8_MX4_MAT_B};
                }
                M->loc[k].s[0][3]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_TR0, (int32_t)K31_S8_X3_TR_B};
                M->loc[k].s[0][4]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SU0, (int32_t)K31_S8_X3_SU_D_B};
                M->loc[k].s[0][5]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SV0, (int32_t)K31_S8_X3_SV_I_B};
                M->loc[k].s[0][6]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_TR1, (int32_t)K31_S8_X3_TR_B};
                M->loc[k].s[0][7]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SU1, (int32_t)K31_S8_X3_SU_D_B};
                M->loc[k].s[0][8]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SV1, (int32_t)K31_S8_X3_SV_I_B};
                M->loc[k].s[0][9]  = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_TR2, (int32_t)K31_S8_X3_TR_B};
                M->loc[k].s[0][10] = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SU2, (int32_t)K31_S8_X3_SV_I_B};
                M->loc[k].s[0][11] = {fid_x3, x3_off + (int64_t)K31_S8_X3_OFF_SV2, (int32_t)K31_S8_X3_SU_D_B};
            }
            M->avail[k] = 1;
            M->n_owned++;
            if (lm_is_mx_entry(ex)) {
                M->is_mx[k] = 1;
                M->from_init[k] = 1;
                M->cur_mx[k] = {{ex.tr[0], ex.tr[1], ex.tr[2]}};
                M->n_mx4++;
                M->n_init_mx4++;
            } else if (lm_is_x3_entry(ex)) {
                M->is_mx[k] = 0;
                M->cur_x3[k] = {{ex.tr[0], ex.tr[1], ex.tr[2]}, {ex.suh[0], ex.suh[1], ex.suh[2]}, {ex.svh[0], ex.svh[1], ex.svh[2]}};
            } else {
                lm_destroy(M); return -1;
            }
        }
    }

    if (!m->s8) {
        if (lm_parse_tp_index(M, m->root, m->mx_index, 1) ||
            lm_parse_tp_index(M, m->root, m->x3_index, 0)) {
            lm_destroy(M); return -1;
        }
    }

    for (int k = K31_E; k < LM_NM; k++) {
        if (!M->avail[(size_t)k]) continue;
        for (int q = 0; q < 12; q++) {
            if (M->loc[(size_t)k].s[0][q].file < 0) {
                fprintf(stderr, "[rank %d] livemix: L%d e%d source %d missing from index\n",
                        m->rank, k / K31_E, k % K31_E, q);
                lm_destroy(M); return -1;
            }
        }
    }

    const char* sp = getenv("K31_LIVE_MIX_SOFTPIN");
    if (!sp || !*sp) sp = getenv("K31_ARQ_SOFTPIN_FILE");
    if (lm_alloc_runtime(M, n_spare, sp)) {
        lm_destroy(M); return -1;
    }

    E->livemix = M;
    if (m->rank == 0) {
        const int io_nth = M->io_pool ? (1 + M->io_pool->n_helpers) : 1;
        fprintf(stderr,
                "[rank 0] livemix: TP8 async EXL3-3 <-> MXFP4 ready (owned=%d, mx4=%d, spare=%d [%.1f MB VRAM], stg_pairs=%d, io_threads=%d, fds=%d/%zu, "
                "softpin=%d, batch=%d..%d [dyn=%d], pf_on=%d, pf_batch=%d, period=%d, decay=%.3f, hyst=%.2f, min_age=%d)\n",
                M->n_owned, M->n_mx4, n_spare, M->d_spare_bytes / (1024.0 * 1024.0),
                M->stage_pairs, io_nth, M->n_open_fds, M->files.size(),
                M->softpin_on, M->decode_batch, M->max_decode_batch, M->dyn_batch_on,
                M->pf_on, M->pf_batch, M->period, M->decay, M->evict_ratio, M->min_age);
    }
    return 0;
}

void livemix_tp_free(k31_engine* E) {
    if (!E || !E->livemix) return;
    lm_destroy(E->livemix);
    E->livemix = 0;
}

static int lm_tp_compute_dyn_decode_batch(k31_livemix* M, int M_rows, int kv_pos) {
    const int base_b = std::max(1, M->decode_batch);
    const int max_b  = std::max(base_b, std::min(LM_MAX_BATCH, M->max_decode_batch));
    if (!M->dyn_batch_on || max_b <= base_b) {
        M->cur_dyn_batch = base_b;
        return base_b;
    }
    int pos_bonus = 0;
    if (kv_pos >= 16384) {
        const double f = std::min(1.0, (double)(kv_pos - 16384) / 180224.0);
        pos_bonus = (int)llround(f * (double)(max_b - base_b));
    }
    const int m_bonus = (M_rows > 1) ? std::min(max_b - base_b, M_rows - 1) : 0;
    const int want = std::max(base_b, std::min(max_b, base_b + pos_bonus + m_bonus));
    M->cur_dyn_batch = want;
    return want;
}

static int lm_tp_compute_dyn_pf_batch(k31_livemix* M, int M_rows, int kv_pos) {
    const int max_pf = std::max(1, std::min(LM_MAX_BATCH, M->pf_batch));
    if (!M->dyn_batch_on) {
        M->cur_dyn_batch = max_pf;
        return max_pf;
    }
    const int min_pf = std::min(max_pf, std::max(M->decode_batch, (max_pf + 2) / 3));
    int want = max_pf;
    if (M_rows < 1024 && kv_pos < 32768) {
        const double f = std::max(0.0, std::min(1.0, (double)(M_rows - 64) / 960.0));
        want = min_pf + (int)llround(f * (double)(max_pf - min_pf));
    }
    want = std::max(min_pf, std::min(max_pf, want));
    M->cur_dyn_batch = want;
    return want;
}

int livemix_tp_on_step_end(k31_engine* E, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s, int kv_pos) {
    if (!E || !E->livemix || !xl_log || M_rows <= 0 || M_rows > 16) return 0;
    if (eng_bits_active()) return 0;
    k31_livemix* M = E->livemix;
    const int eff_kv_pos = (kv_pos > 0) ? kv_pos : E->pos;
    M->cur_kv_pos = eff_kv_pos;
    const uint64_t next_S = M->step_num + 1;

    // 1. Score decay + routed hits against the 3/4-bit table state actually executed during this step
    const float dec = M->decay;
    for (int k = K31_E; k < LM_NM; k++) M->exp_score[(size_t)k] *= dec;

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!M->active_layer[L]) continue;
        for (int r = 0; r < M_rows; r++) {
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if (e >= K31_E) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!M->avail[k]) {
                    if (E->m->s8 && !E->pex) M->stat_misses++;
                    continue;
                }
                M->exp_score[k] += M->w_hit[k];
                M->exp_hits[k]++;
                if (M->is_mx[k]) {
                    M->stat_hits++;
                    if (M->from_init[k]) {
                        M->stat_pin_hits++;
                    } else {
                        M->stat_dyn_hits++;
                        M->post_row_hits[k]++;
                        if (M->last_hit_step[k] != next_S) {
                            M->post_step_hits[k]++;
                            M->last_hit_step[k] = next_S;
                        }
                    }
                } else {
                    M->stat_misses++;
                }
            }
        }
    }

    // 2. Advance step counter, harvest completed background DMA swap, and dispatch next swap on cadence
    M->step_num = next_S;
    if (lm_harvest_and_dispatch(M, compute_s)) return -1;
    const int dec_batch = lm_tp_compute_dyn_decode_batch(M, M_rows, eff_kv_pos);
    lm_select_and_kick(M, dec_batch, 0);

    if (M->log_every > 0 && M->who == 0 && (M->step_num % (uint64_t)M->log_every) == 0) {
        lm_print_summary(M, "step");
    }
    return 0;
}

int livemix_tp_on_prefill_wave(k31_engine* E, uint32_t* d_cnt, int M_rows, cudaStream_t compute_s, int kv_pos) {
    if (!E || !E->livemix || !d_cnt || M_rows <= 0) return 0;
    k31_livemix* M = E->livemix;
    const int eff_kv_pos = (kv_pos > 0) ? kv_pos : E->pos;
    M->cur_kv_pos = eff_kv_pos;
    if (cudaMemcpy(M->h_pfcnt.data(), d_cnt, (size_t)LM_NM * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemset(d_cnt, 0, (size_t)LM_NM * sizeof(uint32_t)) != cudaSuccess) {
        return -1;
    }
    if (eng_bits_active()) return 0;

    if (!M->pf_on || M_rows <= 16) {
        for (int k = K31_E; k < LM_NM; k++) {
            const uint32_t c = M->h_pfcnt[(size_t)k];
            if (!c) continue;
            if (!M->avail[(size_t)k]) {
                if (E->m->s8 && !E->pex) M->stat_pf_misses += c;
                continue;
            }
            if (M->is_mx[(size_t)k]) M->stat_pf_hits += c; else M->stat_pf_misses += c;
        }
        return 0;
    }

    const float eff_steps = std::min(16.0f, std::max(1.0f, (float)M_rows / 96.0f));
    const float wdec      = powf(M->decay, eff_steps);
    const float hscale    = std::min(1.0f, (4.0f * eff_steps) / (float)M_rows);
    const uint64_t prev_S = M->step_num;
    const uint64_t next_S = prev_S + (uint64_t)llroundf(eff_steps);

    for (int k = K31_E; k < LM_NM; k++) M->exp_score[(size_t)k] *= wdec;
    for (int k = K31_E; k < LM_NM; k++) {
        const uint32_t c = M->h_pfcnt[(size_t)k];
        if (!c || !M->avail[(size_t)k]) continue;
        M->exp_score[(size_t)k] += (float)c * hscale * M->w_hit[(size_t)k];
        M->exp_hits[(size_t)k] += c;
        if (M->is_mx[(size_t)k]) {
            M->stat_pf_hits += c;
            if (!M->from_init[(size_t)k]) {
                M->post_row_hits[(size_t)k] += c;
                if (M->last_hit_step[(size_t)k] != next_S) {
                    M->post_step_hits[(size_t)k]++;
                    M->last_hit_step[(size_t)k] = next_S;
                }
            }
        } else {
            M->stat_pf_misses += c;
        }
    }

    M->step_num = next_S;
    if (lm_harvest_and_dispatch(M, compute_s, 0)) return -1;
    const int dyn_pf_b = lm_tp_compute_dyn_pf_batch(M, M_rows, eff_kv_pos);
    lm_select_and_kick(M, dyn_pf_b, 1);

    if (M->log_every > 0 && M->who == 0 && (prev_S / (uint64_t)M->log_every) != (next_S / (uint64_t)M->log_every)) {
        lm_print_summary(M, "pf_wave");
    }
    return 0;
}

void livemix_tp_print_stats(const k31_engine* E) {
    if (!E || !E->livemix) return;
    lm_print_summary(E->livemix, "final");
}

// =================================================================================================
// Pendant Daemon Implementation (8 slices per expert)
// =================================================================================================

static void lm_pex_fpath(char* path, size_t n, const char* dir, int p, int L, char k, int i) {
    snprintf(path, n, "%s/p%d/L%02d.%c%d.safetensors", dir, p, L, k, i);
    const char* d2 = getenv("K31_PEX_DIR2");
    if (!d2 || !*d2 || !access(path, R_OK)) return;
    char alt[512];
    snprintf(alt, sizeof(alt), "%s/p%d/L%02d.%c%d.safetensors", d2, p, L, k, i);
    if (!access(alt, R_OK)) snprintf(path, n, "%s", alt);
}

static int lm_pex_fpath3(char* path, size_t n, int p, int L, char k, int i) {
    const char* d3 = getenv("K31_PEX_DIR3");
    if (!d3 || !*d3) return -1;
    snprintf(path, n, "%s/p%d/L%02d.%c%d.safetensors", d3, p, L, k, i);
    return access(path, R_OK) ? -1 : 0;
}

int livemix_pex_init(k31_pex_tables* T, const char* dir, int pex, const k31_pex_map* map) {
    if (!T || !dir || !map) return -1;
    T->livemix = 0;
    if (!livemix_want() || T->whole) return 0;

    k31_livemix* M = new k31_livemix();
    memset(M->tab, 0, sizeof(M->tab));
    memset(M->active_layer, 0, sizeof(M->active_layer));
    M->is_pex = 1;
    M->who = pex;
    M->n_slices = 8;
    M->cuda_dev = 0;
    cudaGetDevice(&M->cuda_dev);
    M->first_layer = 0;
    M->last_layer = 0;

    M->period      = getenv("K31_PEX_LIVEMIX_PERIOD")      ? std::max(1, atoi(getenv("K31_PEX_LIVEMIX_PERIOD"))) : 3;
    M->min_age     = getenv("K31_PEX_LIVEMIX_MIN_AGE")     ? std::max(1, atoi(getenv("K31_PEX_LIVEMIX_MIN_AGE"))) : 24;
    M->admit_hits  = getenv("K31_PEX_LIVEMIX_ADMIT_HITS")  ? std::max(1, atoi(getenv("K31_PEX_LIVEMIX_ADMIT_HITS"))) : 2;
    M->decay       = getenv("K31_PEX_LIVEMIX_DECAY")       ? (float)atof(getenv("K31_PEX_LIVEMIX_DECAY")) : 0.99f;
    M->evict_ratio = getenv("K31_PEX_LIVEMIX_EVICT_RATIO") ? (float)atof(getenv("K31_PEX_LIVEMIX_EVICT_RATIO")) : 1.80f;
    M->admit_score = getenv("K31_PEX_LIVEMIX_ADMIT_SCORE") ? (float)atof(getenv("K31_PEX_LIVEMIX_ADMIT_SCORE")) : 2.20f;
    M->log_every   = getenv("K31_PEX_LIVEMIX_LOG_EVERY")   ? atoi(getenv("K31_PEX_LIVEMIX_LOG_EVERY")) : 200;
    M->decode_batch = 1;
    M->max_decode_batch = 1;
    M->cur_dyn_batch = 1;
    M->dyn_batch_on = 0;
    M->cur_kv_pos  = 0;
    const char* pex_pf = getenv("K31_PEX_LIVEMIX_PREFILL");
    M->pf_on       = (pex_pf && *pex_pf) ? (atoi(pex_pf) != 0) : livemix_prefill_want();
    M->pf_batch    = 1;
    M->pf_lperiod  = getenv("K31_PEX_LIVEMIX_PF_LPERIOD")  ? std::max(1, atoi(getenv("K31_PEX_LIVEMIX_PF_LPERIOD"))) : 6;
    M->stage_pairs = 1;
    M->pf_lcalls   = 0;
    M->pf_last_hscale = 1.0f;
    M->n_open_fds  = 0;
    M->io_pool     = 0;
    const int n_spare = getenv("K31_PEX_LIVEMIX_SPARE")    ? std::max(2, atoi(getenv("K31_PEX_LIVEMIX_SPARE"))) : 2;

    M->loc.resize((size_t)LM_NM);
    for (int k = 0; k < LM_NM; k++)
        for (int sl = 0; sl < LM_MAX_SLICES; sl++)
            for (int q = 0; q < 12; q++) M->loc[(size_t)k].s[sl][q] = {-1, 0, 0};

    M->avail.assign((size_t)LM_NM, 0);
    M->is_mx.assign((size_t)LM_NM, 0);
    M->from_init.assign((size_t)LM_NM, 0);
    M->cur_mx.resize((size_t)LM_NM * 8);
    M->cur_x3.resize((size_t)LM_NM * 8);
    M->exp_score.assign((size_t)LM_NM, 0.0f);
    M->exp_hits.assign((size_t)LM_NM, 0);
    M->promoted_step.assign((size_t)LM_NM, 0);
    M->last_hit_step.assign((size_t)LM_NM, 0);
    M->post_step_hits.assign((size_t)LM_NM, 0);
    M->post_row_hits.assign((size_t)LM_NM, 0);

    const char* wj[3] = {"w1", "w3", "w2"};
    const char* part[3] = {"trellis", "suh", "svh"};
    std::vector<k31_moe_expert> h((size_t)K31_E);

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!T->have[L] || T->mixed[L]) continue;
        M->active_layer[L] = 1;
        if (!M->first_layer) M->first_layer = L;
        M->last_layer = L;

        for (int sl = 0; sl < 8; sl++) {
            k31_moe_layer* t = &T->t[L][sl];
            if (!t->experts || t->n_experts != K31_E) { lm_destroy(M); return -1; }
            if (t->fmt == K31_MOE_FMT_EXL3 || t->fmt == K31_MOE_FMT_MX4) {
                t->fmt = K31_MOE_FMT_MIX;
                if (t->K == 4 || t->K == 0) t->K = 3;
            }
            if (t->fmt != K31_MOE_FMT_MIX) { lm_destroy(M); return -1; }
            M->tab[L][sl] = t;

            if (cudaMemcpy(h.data(), t->experts, sizeof(k31_moe_expert) * (size_t)K31_E, cudaMemcpyDeviceToHost) != cudaSuccess) {
                lm_destroy(M); return -1;
            }
            for (int e = 0; e < K31_E; e++) {
                if (map->owner[L][e] != pex) continue;
                const k31_moe_expert& ex = h[(size_t)e];
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (sl == 0) {
                    M->avail[k] = 1;
                    M->n_owned++;
                }
                if (lm_is_mx_entry(ex)) {
                    if (sl == 0) { M->is_mx[k] = 1; M->from_init[k] = 1; M->n_mx4++; M->n_init_mx4++; }
                    M->cur_mx[k * 8 + (size_t)sl] = {{ex.tr[0], ex.tr[1], ex.tr[2]}};
                } else if (lm_is_x3_entry(ex)) {
                    if (sl == 0) M->is_mx[k] = 0;
                    M->cur_x3[k * 8 + (size_t)sl] = {{ex.tr[0], ex.tr[1], ex.tr[2]}, {ex.suh[0], ex.suh[1], ex.suh[2]}, {ex.svh[0], ex.svh[1], ex.svh[2]}};
                } else {
                    lm_destroy(M); return -1;
                }
            }
        }

        // Index MXFP4 q-files (base + K31_PEX_DIR3) for layer L
        char pre[160];
        snprintf(pre, sizeof(pre), "language_model.model.layers.%d.block_sparse_moe.experts.", L);
        for (int qq = 0; qq < 16; qq++) {
            char path[512];
            if (qq < 8) { lm_pex_fpath(path, sizeof(path), dir, pex, L, 'q', qq); if (access(path, R_OK)) continue; }
            else if (lm_pex_fpath3(path, sizeof(path), pex, L, 'q', qq - 8)) continue;
            st_file sf;
            if (st_open(path, &sf)) { lm_destroy(M); return -1; }
            const int32_t fid = lm_add_file(M, path);
            for (int e = 0; e < K31_E; e++) {
                if (map->owner[L][e] != pex) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                for (int j = 0; j < 3; j++) {
                    for (int sl = 0; sl < 8; sl++) {
                        if (M->loc[k].s[sl][j].file >= 0) continue;
                        char kb[200];
                        snprintf(kb, sizeof(kb), "%s%d.%s.mx4@tp%d", pre, e, wj[j], sl);
                        auto it = sf.tensors.find(kb);
                        if (it == sf.tensors.end()) continue;
                        const int64_t nb = it->second.end - it->second.begin;
                        if (it->second.dtype != "U8" || nb != (int64_t)LM_MX_ONE) { lm_destroy(M); return -1; }
                        M->loc[k].s[sl][j] = {fid, sf.data_base + it->second.begin, (int32_t)nb};
                    }
                }
            }
        }

        // Index EXL3-3 s-files (base + K31_PEX_DIR3) for layer L
        for (int sl = 0; sl < 8; sl++) {
            for (int pass = 0; pass < 2; pass++) {
                char path[512];
                if (pass == 0) { lm_pex_fpath(path, sizeof(path), dir, pex, L, 's', sl); if (access(path, R_OK)) continue; }
                else if (lm_pex_fpath3(path, sizeof(path), pex, L, 's', sl)) continue;
                st_file sf;
                if (st_open(path, &sf)) { lm_destroy(M); return -1; }
                const int32_t fid = lm_add_file(M, path);
                for (int e = 0; e < K31_E; e++) {
                    if (map->owner[L][e] != pex) continue;
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    for (int j = 0; j < 3; j++) {
                        for (int q = 0; q < 3; q++) {
                            const int idx = 3 + 3 * j + q;
                            if (M->loc[k].s[sl][idx].file >= 0) continue;
                            char kb[200];
                            snprintf(kb, sizeof(kb), "%s%d.%s.%s", pre, e, wj[j], part[q]);
                            auto it = sf.tensors.find(kb);
                            if (it == sf.tensors.end()) continue;
                            const int64_t nb = it->second.end - it->second.begin;
                            const char* want_dt = (q == 0) ? "I16" : "F16";
                            if (it->second.dtype != want_dt || nb != lm_want_bytes(idx)) { lm_destroy(M); return -1; }
                            M->loc[k].s[sl][idx] = {fid, sf.data_base + it->second.begin, (int32_t)nb};
                        }
                    }
                }
            }
        }
    }

    for (int k = K31_E; k < LM_NM; k++) {
        if (!M->avail[(size_t)k]) continue;
        for (int sl = 0; sl < 8; sl++) {
            for (int q = 0; q < 12; q++) {
                if (M->loc[(size_t)k].s[sl][q].file < 0) {
                    fprintf(stderr, "pex p%d livemix: L%d e%d slice %d source %d missing\n",
                            pex, k / K31_E, k % K31_E, sl, q);
                    lm_destroy(M); return -1;
                }
            }
        }
    }

    const char* sp = getenv("K31_LIVE_MIX_SOFTPIN");
    if (!sp || !*sp) sp = getenv("K31_PEX_ARQ_SOFTPIN_FILE");
    if (lm_alloc_runtime(M, n_spare, sp)) {
        lm_destroy(M); return -1;
    }

    int n_layers_mix = 0;
    for (int L = 1; L < K31_LAYERS; L++) if (M->active_layer[L]) n_layers_mix++;
    if (n_layers_mix > T->n_mix1) T->n_mix1 = n_layers_mix;
    T->bytes += M->d_spare_bytes;
    T->livemix = M;
    const int pex_io_nth = M->io_pool ? (1 + M->io_pool->n_helpers) : 1;
    fprintf(stderr,
            "pex p%d: livemix async EXL3-3 <-> MXFP4 ready (owned=%d, mx4=%d, spare=%d [%.1f MB VRAM], io_threads=%d, fds=%d/%zu, "
            "softpin=%d, pf_on=%d, pf_lperiod=%d, period=%d, decay=%.3f, hyst=%.2f, min_age=%d)\n",
            pex, M->n_owned, M->n_mx4, n_spare, M->d_spare_bytes / (1024.0 * 1024.0),
            pex_io_nth, M->n_open_fds, M->files.size(),
            M->softpin_on, M->pf_on, M->pf_lperiod, M->period, M->decay, M->evict_ratio, M->min_age);
    return 0;
}

void livemix_pex_free(k31_pex_tables* T) {
    if (!T || !T->livemix) return;
    lm_destroy(T->livemix);
    T->livemix = 0;
}

int livemix_pex_on_req(k31_pex_tables* T, int L, const int32_t* ridx, int M_rows, cudaStream_t s) {
    if (!T || !T->livemix || L < 1 || L >= K31_LAYERS || !ridx || M_rows <= 0) return 0;
    k31_livemix* M = T->livemix;
    pthread_mutex_lock(&M->step_mu);

    const int is_dec = (M_rows <= 16) ? 1 : 0;
    if (is_dec && L == M->first_layer) {
        const float dec = M->decay;
        for (int k = K31_E; k < LM_NM; k++) M->exp_score[(size_t)k] *= dec;
    } else if (!is_dec && M->pf_on && L == M->first_layer) {
        const float eff_steps = std::min(16.0f, std::max(1.0f, (float)M_rows / 96.0f));
        const float wdec      = powf(M->decay, eff_steps);
        M->pf_last_hscale     = std::min(1.0f, (4.0f * eff_steps) / (float)M_rows);
        for (int k = K31_E; k < LM_NM; k++) M->exp_score[(size_t)k] *= wdec;
    }
    if (M->active_layer[L]) {
        const int P = M_rows * K31_TOPK;
        if (!is_dec) {
            const uint64_t cur_S = M->step_num + 1;
            for (int i = 0; i < P; i++) {
                const int e = ridx[i];
                if (e < 0 || e >= K31_E) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!M->avail[k]) continue;
                if (M->pf_on) {
                    M->exp_score[k] += M->pf_last_hscale * M->w_hit[k];
                    M->exp_hits[k]++;
                }
                if (M->is_mx[k]) {
                    M->stat_pf_hits++;
                    if (M->pf_on && !M->from_init[k]) {
                        M->post_row_hits[k]++;
                        if (M->last_hit_step[k] != cur_S) {
                            M->post_step_hits[k]++;
                            M->last_hit_step[k] = cur_S;
                        }
                    }
                } else {
                    M->stat_pf_misses++;
                }
            }
            int pf_rc = 0;
            if (M->pf_on) {
                M->pf_lcalls++;
                if ((M->pf_lcalls % (uint64_t)M->pf_lperiod) == 0) {
                    const uint64_t prev_S = M->step_num;
                    M->step_num += 2;
                    pf_rc = lm_harvest_and_dispatch(M, s, /*nonblocking=*/1);
                    if (!pf_rc) {
                        lm_select_and_kick(M, 1, /*from_pf=*/1);
                        if (M->log_every > 0 && (prev_S / (uint64_t)M->log_every) != (M->step_num / (uint64_t)M->log_every)) {
                            lm_print_summary(M, "pf_layer");
                        }
                    }
                }
            }
            pthread_mutex_unlock(&M->step_mu);
            return pf_rc;
        }
        const uint64_t next_S = M->step_num + 1;
        for (int i = 0; i < P; i++) {
            const int e = ridx[i];
            if (e < 0 || e >= K31_E) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (!M->avail[k]) continue;
            M->exp_score[k] += M->w_hit[k];
            M->exp_hits[k]++;
            if (M->is_mx[k]) {
                M->stat_hits++;
                if (M->from_init[k]) {
                    M->stat_pin_hits++;
                } else {
                    M->stat_dyn_hits++;
                    M->post_row_hits[k]++;
                    if (M->last_hit_step[k] != next_S) {
                        M->post_step_hits[k]++;
                        M->last_hit_step[k] = next_S;
                    }
                }
            } else {
                M->stat_misses++;
            }
        }
    }

    int rc = 0;
    if (is_dec && L == M->last_layer) {
        M->step_num++;
        rc = lm_harvest_and_dispatch(M, s);
        if (!rc) {
            lm_select_and_kick(M);
            if (M->log_every > 0 && (M->step_num % (uint64_t)M->log_every) == 0) {
                lm_print_summary(M, "step");
            }
        }
    }
    pthread_mutex_unlock(&M->step_mu);
    return rc;
}

void livemix_pex_print_stats(const k31_pex_tables* T) {
    if (!T || !T->livemix) return;
    lm_print_summary(T->livemix, "final");
}
