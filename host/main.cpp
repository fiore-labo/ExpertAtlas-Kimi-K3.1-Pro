// main.cpp: k31 stage-1 CLI (one process per rank, spark-(4+rank)).
//   k31 --rank R --world 8 --master <rank 0's NCCL address> --port 29700 --tp8 /w/tp8 golden --eval FILE --rows 0,1 --out DIR
//       prefill eval rows (one at a time, fresh caches), write the final normalized hidden of every position
//       (rank 0: DIR/final_row<i>.bin bf16 [len, 7168]) and the greedy next token of every position (DIR/next_row<i>.txt)
//       --split P [--step S]: prefill only [0, P), then feed the rest teacher-forced S tokens per call (decode/verify)
//   k31 ... generate --ids 1,2,3 --n 32      prefill the ids, then greedy-decode n tokens (printed by rank 0)
//   k31 ... serve [--serve-port 8132]          the engine side of the OpenAI endpoint (host/serve.h)
#include "fwd.h"
#include "arq.h"
#include "dspark.h"
#include "vision.h"
#include "serve.h"
#include "cores.h"
#include "s8_store.h"
#include "s8_tier.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "copyd.h"
#include <time.h>
#include <vector>
#include <string>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <signal.h>
#include <execinfo.h>

// crash report: where in the forward (k31_trace_L / k31_trace_op, set by fwd.cpp) and a raw backtrace
// (resolve with addr2line -e build/k31 <offset>)
static void on_fatal(int sig) {
    char b[160]; int n = snprintf(b, sizeof b, "FATAL signal %d in layer %d op %s\n", sig, k31_trace_L, k31_trace_op ? k31_trace_op : "?");
    if (write(2, b, (size_t)n) < 0) {}
    void* fr[48]; int k = backtrace(fr, 48); backtrace_symbols_fd(fr, k, 2);
    _exit(128 + sig);
}

static double now_s() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
// memory headroom: the device's free memory (GB10: one pool with the host) and MemAvailable
static void mem_report(int rank, const char* tag) {
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    long av = -1;
    FILE* f = fopen("/proc/meminfo", "r");
    if (f) { char k[64], u[16]; long v; while (fscanf(f, "%63s %ld %15s", k, &v, u) == 3) if (!strcmp(k, "MemAvailable:")) { av = v; break; } fclose(f); }
    fprintf(stderr, "[rank %d] MEM %s: device free %.2f GB of %.2f GB, host MemAvailable %.2f GB\n", rank, tag, fr / 1e9, tot / 1e9, av / 1e6);
}

static const char* arg(int argc, char** argv, const char* name, const char* def) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return argv[i + 1];
    return def;
}
static int has(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], name)) return 1;
    return 0;
}
static std::vector<int> parse_list(const char* s) {
    std::vector<int> v; if (!s) return v;
    const char* p = s;
    while (*p) { v.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p == ',') p++; }
    return v;
}

// prompt-lookup draft: the longest suffix of ctx (n tokens, n = nmax .. nmin) that also occurs earlier in ctx; returns up to
// maxd tokens that followed its most recent earlier occurrence (0 if none)
static int draft_lookup(const std::vector<int32_t>& ctx, int nmin, int nmax, int maxd, int32_t* out) {
    int len = (int)ctx.size();
    if (maxd <= 0) return 0;
    for (int n = nmax; n >= nmin; n--) {
        if (len < n + 1) continue;
        const int32_t* suf = &ctx[(size_t)(len - n)];
        for (int s = len - n - 1; s >= 0; s--) {
            if (memcmp(&ctx[(size_t)s], suf, (size_t)n * 4)) continue;
            int k = 0;
            for (int j = s + n; j < len && k < maxd; j++) out[k++] = ctx[(size_t)j];
            if (k > 0) return k;
        }
    }
    return 0;
}

// read input_ids [R, T] int32 and lengths [R] int32 of the eval safetensors file
static int read_eval(const char* path, std::vector<int32_t>* ids, std::vector<int32_t>* lens, int* R, int* T) {
    st_file f;
    if (st_open(path, &f)) return -1;
    const st_tensor& a = f.tensors["input_ids"]; const st_tensor& b = f.tensors["lengths"];
    if (a.dtype != "I32" || b.dtype != "I32" || a.shape.size() != 2) { fprintf(stderr, "eval: unexpected dtypes\n"); return -1; }
    *R = (int)a.shape[0]; *T = (int)a.shape[1];
    ids->resize((size_t)(*R) * (*T)); lens->resize((size_t)(*R));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n1 = pread(fd, &(*ids)[0], (size_t)(a.end - a.begin), f.data_base + a.begin);
    ssize_t n2 = pread(fd, &(*lens)[0], (size_t)(b.end - b.begin), f.data_base + b.begin);
    close(fd);
    return (n1 == a.end - a.begin && n2 == b.end - b.begin) ? 0 : -1;
}

// one greedy generation of up to n tokens after the prompt; tmax > 1: speculative steps (see main). Rank 0 prints the
// tokens (GEN_IDS <prompt> <tmax> ...) and the timing / acceptance statistics.
// DSpark draft length: dsp_choose_k (dspark.cpp)

static int run_generate(k31_engine* E, int rank, int pi, const std::vector<int32_t>& ids, int n, int tmax, int nmin, int stop,
                        std::vector<int32_t>* out, k31_dsp* D = 0, int adapt = 0, int spec_tree = 0) {
    std::vector<int32_t> next(ids.size() > 16 ? ids.size() : 16);
    std::vector<int32_t>& outv = *out;
    eng_reset(E);
    double ts = now_s();
    if (D && dsp_prefill_begin(D, (int)ids.size())) return -1;
    if (eng_forward(E, &ids[0], (int)ids.size(), 0, &next[0])) return -1;
    if (D && dsp_prefill_end(D, (int)ids.size())) return -1;
    double tp = now_s() - ts;
    mem_report(rank, "after prefill");
    long dsp_hist[17], dsp_n = 0; double dsp_ms = 0; memset(dsp_hist, 0, sizeof dsp_hist);
    long tree_steps_cnt = 0, tree_rescues = 0, tree_rescue_toks = 0, tree_ahist[17]; memset(tree_ahist, 0, sizeof tree_ahist);
    k31_dsp_tree_gate tgate;
    const int nvme_tiered = (E->m && E->m->s8 && E->m->s8->total_cold_experts > 0) ? 1 : 0;
    dsp_tree_gate_init(&tgate, dsp_get_qkind(D), 0, ids.empty() ? 0 : &ids[0], (int)ids.size(), nvme_tiered);
    const int tree_lookup = getenv("K31_TREE_LOOKUP") ? atoi(getenv("K31_TREE_LOOKUP")) : 1;
    const double dsp_cost = getenv("K31_DSP_DRAFT_MS") ? atof(getenv("K31_DSP_DRAFT_MS")) : 0.0;
    const int dsp_log = getenv("K31_DSP_LOG") ? atoi(getenv("K31_DSP_LOG")) : 0;
    std::vector<int32_t> ctx(ids);                      // every known token (the last one not fed yet)
    int32_t y = next[ids.size() - 1];
    ctx.push_back(y); outv.push_back(y);
    long steps = 0, drafted = 0, accepted = 0, rollbacks = 0, hist[17]; memset(hist, 0, sizeof hist);
    int cap = tmax > 4 ? 3 : tmax - 1, cool = 0, misses = 0;
    // K31_DSP_COPY=N,P with DSpark (default off here; serve's K31_SV_COPY): when the last tokens occurred before
    // and what followed them there gives P or more drafts (host/copyd.h: grams of 12, 8, N, longest first, up to the
    // step's kmax), the step takes that copy instead of drafting (no draft run); else DSpark. The drafter's context still
    // grows by every kept row (dsp_commit). The same choice on every rank: every rank knows the tokens.
    int copy_n = 0, copy_p = 0;
    if (const char* ce = getenv("K31_DSP_COPY")) { copy_n = atoi(ce); const char* c2 = strchr(ce, ','); copy_p = c2 ? atoi(c2 + 1) : 1; }
    if (copy_n > 0 && copy_n < 2) copy_n = 2;
    long copy_steps = 0, copy_drafted = 0, copy_kept = 0;
    static copyd CD; if (copy_n > 0) { if (!CD.mask) CD.init(copy_n, copy_p); CD.reset(); }
    ts = now_s();
    while ((int)outv.size() < n && y != stop) {
        if (D && tmax > 1 && dsp_tree_gate_want(&tgate, spec_tree)) {
            const int room = n - (int)outv.size() - 1;
            const int ctx_room = E->Cmax - E->pos - 1;
            const int eff_tmax = (tmax == K31_DSP_BLOCK + 1 && !(getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0)) ? 12 : tmax;
            int tree_tmax = eff_tmax <= K31_TREE_MAX ? eff_tmax : K31_TREE_MAX;
            if (room <= 0) tree_tmax = 1;
            if (tree_tmax > ctx_room + 1) tree_tmax = ctx_room + 1;
            int32_t cp_buf[K31_DSP_BLOCK] = {0}, p[K31_TREE_MAX], path[K31_TREE_MAX];
            int n_cp = 0;
            if (tree_tmax > 1 && tree_lookup && ctx.size() <= 16384) {
                const int maxd = room < K31_DSP_BLOCK ? room : K31_DSP_BLOCK;
                n_cp = draft_lookup(ctx, 4, 12, maxd, cp_buf);
            }
            k31_spec_tree tree;
            const double t0 = now_s();
            if (dsp_draft_tree(D, y, tree_tmax, adapt, dsp_cost, cp_buf, n_cp, &tree)) return -1;
            const double t1 = now_s();
            const double cur_dms = 1000 * (t1 - t0);
            dsp_ms += cur_dms;
            if (tree_tmax > 1) dsp_n++;
            const int T = tree.M, nd = T - 1;
            dsp_hist[nd]++;
            if (eng_forward_tree(E, tree.tokens, tree.parents, T, 0, p)) return -1;
            const double t2 = now_s();
            if (dsp_record_step(D, T, 1000 * (t2 - t1), tree_tmax > 1 ? cur_dms : 0.0)) return -1;
            int32_t bonus = 0;
            const int a_raw = dsp_verify_tree_greedy(&tree, p, path, &bonus);
            // Compute how far primary spine alone would have gone, to measure branch-rescue gains
            int spine_a = 1;
            while (spine_a < tree.spine_len && tree.tokens[spine_a] == p[spine_a - 1]) spine_a++;
            const int a_use = (a_raw - 1 > room) ? (room + 1) : a_raw;
            int branched = 0;
            for (int k = 1; k < a_use; k++) if (path[k] != k) branched = 1;
            if (branched) {
                tree_rescues++;
                if (a_use > spine_a) tree_rescue_toks += (a_use - spine_a);
            }
            tree_ahist[a_use]++;
            if (dsp_log && rank == 0) {
                fprintf(stderr, "DTREE %d %d %d M=%d spine=%d a=%d branch=%d\n", pi, adapt, E->pos - T, T, tree.spine_len, a_use, branched);
            }
            const int m = a_use - 1;
            int32_t emitted_toks[K31_TREE_MAX];
            for (int k = 1; k < a_use; k++) {
                const int32_t tk = tree.tokens[path[k]];
                emitted_toks[k - 1] = tk;
                ctx.push_back(tk); outv.push_back(tk);
            }
            y = (a_use < a_raw) ? tree.tokens[path[a_use]] : bonus;
            emitted_toks[m] = y;
            ctx.push_back(y); outv.push_back(y);
            if (D && dsp_commit_tree(D, path, a_use)) return -1;
            if (eng_commit_tree(E, T, path, a_use)) return -1;
            dsp_tree_gate_update(&tgate, 1, a_use, branched, -1, -1, emitted_toks, a_use);
            if (a_use < T) rollbacks++;
            steps++; tree_steps_cnt++; drafted += nd; accepted += m; hist[T]++;
            for (size_t i = 0; i + 1 < outv.size(); i++) if (outv[i] == stop) { outv.resize(i + 1); y = stop; break; }
            continue;
        }
        int32_t in[16], d[16] = {0}, p[16];
        int nd = 0, copied = 0, c0_milli = -1, c2_milli = -1;
        double cur_dms = 0.0;
        if (D && tmax > 1) {      // DSpark: 7 drafts and their confidences, then the draft length
            int room = n - (int)outv.size() - 1, kmax = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
            if (kmax > room) kmax = room > 0 ? room : 0;
            if (kmax > 0 && copy_n > 0) {
                const int k = CD.draft(&ctx[0], (int)ctx.size(), kmax, d);
                if (k >= copy_p) { nd = k; copied = 1; copy_steps++; copy_drafted += k; }
                else memset(d, 0, sizeof d);
            }
            if (kmax > 0 && !copied) {
                float cf[K31_DSP_BLOCK];
                const double t0 = now_s();
                if (dsp_draft(D, y, d, cf)) return -1;
                cur_dms = 1000 * (now_s() - t0);
                dsp_ms += cur_dms; dsp_n++;
                c0_milli = cf[0] >= 0.0f && cf[0] <= 1.0f ? (int)(cf[0] * 1000.0f + 0.5f) : -1;
                c2_milli = cf[2] >= 0.0f && cf[2] <= 1.0f ? (int)(cf[2] * 1000.0f + 0.5f) : -1;
                // the choice must be the same on every rank (the step's rows): only rank-identical inputs (the confidences
                // come from all-reduced states), synchronized cost model instead of unsynchronized per-rank clock
                nd = dsp_choose_k(cf, kmax, adapt, dsp_cost);
                dsp_hist[nd]++;
            }
        } else if (tmax > 1 && cool == 0) {
            int room = n - (int)outv.size() - 1;        // a step yields at most nd + 1 new tokens
            nd = draft_lookup(ctx, nmin, 12, cap < room ? cap : (room > 0 ? room : 0), d);
        }
        if (cool > 0) cool--;
        int T = 1 + nd;
        in[0] = y; for (int i = 0; i < nd; i++) in[1 + i] = d[i];
        const double tv0 = now_s();
        if (eng_forward(E, in, T, 0, p)) return -1;
        if (D && tmax > 1 && !copied) {
            const double tv1 = now_s();
            if (dsp_record_step(D, T, 1000 * (tv1 - tv0), T > 1 ? cur_dms : 0.0)) return -1;
        }
        int m = 0; while (m < nd && d[m] == p[m]) m++;
        if (copied) copy_kept += m;
        if (D && dsp_log && rank == 0) {      // K31_DSP_LOG=1: every step (anchor position, draft length, accepted, the 7 drafts)
            fprintf(stderr, "DSTEP %d %d %d %d %d", pi, adapt, E->pos - T, nd, m);
            for (int i = 0; i < K31_DSP_BLOCK; i++) fprintf(stderr, " %d", d[i]);
            fprintf(stderr, "\n");
        }
        int32_t lin_toks[16];
        for (int i = 0; i < m; i++) { lin_toks[i] = d[i]; ctx.push_back(d[i]); outv.push_back(d[i]); }
        y = p[m]; lin_toks[m] = y; ctx.push_back(y); outv.push_back(y);
        if (D && dsp_commit(D, 1 + m)) return -1;      // the step's first 1 + m rows (their aux rows) join the drafter's context
        if (1 + m < T) { if (eng_rollback(E, T, 1 + m)) return -1; rollbacks++; }
        if (D && tmax > 1 && !copied) dsp_tree_gate_update(&tgate, 0, 1 + m, 0, c0_milli, c2_milli, lin_toks, 1 + m);
        steps++; drafted += nd; accepted += m; hist[T]++;
        if (!D && nd > 0) {      // adapt the draft length: grow on full acceptance, shrink to what was accepted, pause on misses
            if (m == nd) { cap = 2 * cap + 1; if (cap > tmax - 1) cap = tmax - 1; misses = 0; }
            else { cap = m > 0 ? m : 1; if (m == 0 && ++misses >= 2) { cool = 4; misses = 0; } }
        }
        for (size_t i = 0; i + 1 < outv.size(); i++) if (outv[i] == stop) { outv.resize(i + 1); y = stop; break; }
    }
    cudaStreamSynchronize(E->s);
    double td = now_s() - ts;
    mem_report(rank, "after decode");
    if (rank == 0) {
        printf("GEN_IDS %d %d", pi, tmax);
        for (size_t i = 0; i < outv.size(); i++) printf(" %d", outv[i]);
        printf("\n"); fflush(stdout);
        size_t ng = outv.size() - 1;
        fprintf(stderr, "GEN prompt %d spec %d: prefill %zu tok %.2f s, decode %zu tok %.2f s (%.1f ms/tok, %.1f tok/s)\n", pi, tmax, ids.size(), tp,
                ng, td, ng ? 1000 * td / ng : 0.0, ng ? ng / td : 0.0);
        if (tmax > 1) {
            fprintf(stderr, "SPEC prompt %d tmax %d ngram>=%d: %ld steps (%.2f tok/step, %.1f ms/step), drafts %ld accepted %ld (%.0f %%), rollbacks %ld, steps by T:",
                    pi, tmax, nmin, steps, steps ? (double)ng / steps : 0.0, steps ? 1000 * td / steps : 0.0, drafted, accepted,
                    drafted ? 100.0 * accepted / drafted : 0.0, rollbacks);
            for (int t = 1; t <= 16; t++) if (hist[t]) fprintf(stderr, " %d:%ld", t, hist[t]);
            fprintf(stderr, "\n");
            if (D) {
                fprintf(stderr, "%s prompt %d tmax %d adapt %d (mode=%s, tree=%ld/%ld): acceptance length %.3f (tokens a step), drafted %ld accepted %ld (%.1f %%), draft %.2f ms a step, draft nodes:",
                        spec_tree ? "SPECTREE" : "DSPARK", pi, tmax, adapt, dsp_tree_mode_name(spec_tree), tree_steps_cnt, steps,
                        steps ? (double)ng / steps : 0.0, drafted, accepted,
                        drafted ? 100.0 * accepted / drafted : 0.0, dsp_n ? dsp_ms / dsp_n : 0.0);
                for (int k = 0; k < 16; k++) if (dsp_hist[k]) fprintf(stderr, " %d:%ld", k, dsp_hist[k]);
                fprintf(stderr, "\n");
                if (spec_tree) {
                    fprintf(stderr, "SPECTREE_RESCUE prompt %d tmax %d adapt %d: tree steps %ld / %ld, branch rescues %ld / %ld steps (%.1f %%, +%ld rescued tok), emitted/step:",
                            pi, tmax, adapt, tree_steps_cnt, steps, tree_rescues, steps, steps ? 100.0 * tree_rescues / steps : 0.0, tree_rescue_toks);
                    for (int a = 1; a <= 16; a++) if (tree_ahist[a]) fprintf(stderr, " %d:%ld", a, tree_ahist[a]);
                    fprintf(stderr, "\n");
                }
                if (copy_n > 0)
                    fprintf(stderr, "DCOPY prompt %d K31_DSP_COPY %d,%d: %ld copy steps of %ld (%.1f %%), drafted %ld kept %ld (%.1f %%), %.2f tokens a copy step, %ld DSpark drafts\n",
                            pi, copy_n, copy_p, copy_steps, steps, steps ? 100.0 * copy_steps / steps : 0.0, copy_drafted, copy_kept,
                            copy_drafted ? 100.0 * copy_kept / copy_drafted : 0.0, copy_steps ? 1.0 + (double)copy_kept / copy_steps : 0.0, dsp_n);
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    int rank = atoi(arg(argc, argv, "--rank", "0"));
    int world = atoi(arg(argc, argv, "--world", "8"));
    const char* master = arg(argc, argv, "--master", "127.0.0.1");      // k31ctl always passes topology.yaml's
    int port = atoi(arg(argc, argv, "--port", "29700"));
    const char* tp8 = arg(argc, argv, "--tp8", "/w/tp8");
    const char* s8_cache_cli = arg(argc, argv, "--s8-cache", "");
    const char* s8_src_cli   = arg(argc, argv, "--s8-source", "");
    if (*s8_cache_cli) setenv("K31_S8_CACHE", s8_cache_cli, 1);
    if (*s8_src_cli)   setenv("K31_S8_SOURCE", s8_src_cli, 1);
    const char* s8_cache = getenv("K31_S8_CACHE");
    const char* s8_src   = getenv("K31_S8_SOURCE");
    int Mmax = atoi(arg(argc, argv, "--mmax", "7936"));       // prefill pieces: waves of 4 x 1984 rows (default )
    int Cmax = atoi(arg(argc, argv, "--cmax", "2048"));
    signal(SIGSEGV, on_fatal); signal(SIGBUS, on_fatal); signal(SIGABRT, on_fatal);
    { char who[32]; snprintf(who, sizeof who, "rank %d", rank); if (k31_cores_init(who)) return 1; }   // before CUDA / NCCL threads
    if (cudaSetDevice(0) != cudaSuccess) return 1;
    cudaFree(0); eng_memtrace(rank, "cuda context");
    double t0 = now_s();
    k31_comm comm;
    if (comm_init(&comm, rank, world, master, port)) return 1;
    eng_memtrace(rank, "comm");
    fprintf(stderr, "[rank %d] NCCL ready (%.1f s)\n", rank, now_s() - t0);
    if (has(argc, argv, "s8-verify")) {
        if (!s8_cache || !*s8_cache) {
            if (rank == 0) fprintf(stderr, "s8-verify requires --s8-cache / K31_S8_CACHE\n");
            comm_destroy(&comm);
            return 1;
        }
        int l_lo = 1, l_hi = K31_LAYERS - 1;
        const char* lr = arg(argc, argv, "--layers", "1-92");
        if (const char* dash = strchr(lr, '-')) { l_lo = atoi(lr); l_hi = atoi(dash + 1); }
        else { l_lo = l_hi = atoi(lr); }
        const int vrc = s8_verify_cluster_against_source(&comm, s8_cache, s8_src, l_lo, l_hi);
        comm_destroy(&comm);
        return vrc == 0 ? 0 : 1;
    }
    std::string s8_ne_dir;
    if (s8_cache && *s8_cache) {
        s8_boot_stats bstats;
        if (s8_bootstrap(&comm, s8_cache, s8_src, nullptr, Cmax > 2048, K31_LAYERS - 1, K31_E, &bstats) != 0) {
            fprintf(stderr, "[rank %d] s8_bootstrap failed\n", rank);
            comm_destroy(&comm);
            return 1;
        }
        // Plan B (K31_S8_BASE_BITS=1): also ensure x2 (+ k2r1/r2 ARQ) Slice-8 caches are verified/distributed when x2 hot pool is enabled
        if (getenv("K31_S8_BASE_BITS") && atoi(getenv("K31_S8_BASE_BITS")) == 1 &&
            !(getenv("K31_S8_X2_BUDGET_MB") && atoi(getenv("K31_S8_X2_BUDGET_MB")) == 0)) {
            setenv("K31_S8_BASE_BITS", "2", 1);
            s8_boot_stats bstats_x2;
            const int rc2 = s8_bootstrap(&comm, s8_cache, s8_src, nullptr, -1, K31_LAYERS - 1, K31_E, &bstats_x2);
            setenv("K31_S8_BASE_BITS", "1", 1);
            if (rc2 != 0 && rank == 0) {
                fprintf(stderr, "[rank 0] note: x2 hot pool bootstrap skipped/unavailable (pure 1-bit fallback if s<s>/x2 absent)\n");
            }
        }
        s8_ne_dir = std::string(s8_cache) + "/ne";
        if (!has(argc, argv, "--tp8")) tp8 = s8_ne_dir.c_str();
    }
    static k31_model model;
    if (model_load(&model, tp8, rank, world, Cmax > 2048)) return 1;
    eng_memtrace(rank, "weights");
    static k31_engine E;
    if (eng_init(&E, &model, &comm, Mmax, Cmax)) { fprintf(stderr, "[rank %d] eng_init failed\n", rank); return 1; }
    eng_memtrace(rank, "eng rest");
    if (eng_init_pipeline(&E)) { fprintf(stderr, "[rank %d] eng_init_pipeline failed\n", rank); return 1; }
    eng_memtrace(rank, "pipeline");
    if (comm_barrier(&comm, E.s)) { fprintf(stderr, "[rank %d] barrier after load failed\n", rank); return 1; }
    fprintf(stderr, "[rank %d] engine ready (%.1f s)\n", rank, now_s() - t0);
    mem_report(rank, "engine ready");

    // the OpenAI endpoint's engine side (host/serve.h; front: tools/k31_openai.py)
    if (has(argc, argv, "serve")) {
        const char* st_cli = arg(argc, argv, "--spec-tree", "");
        if (*st_cli) setenv("K31_SPEC_TREE", st_cli, 1);
        const int tree_mode = dsp_parse_tree_mode(getenv("K31_SPEC_TREE"), K31_TREE_AUTO);
        k31_dsp* D = 0;
        int tmax = atoi(arg(argc, argv, "--spec", tree_mode != K31_TREE_OFF ? "12" : "8")), adapt = atoi(arg(argc, argv, "--dsp-adapt", "1"));
        if (tmax < 1) tmax = 1;
        if (tmax > K31_SV_TMAX) tmax = K31_SV_TMAX;
        const char* dsd = arg(argc, argv, "--dspark", "");
        if (*dsd && tmax > 1) {
            if (world != 8 && world != 4) {
                if (rank == 0) fprintf(stderr, "[serve] --dspark ignored for world=%d (TP8/TP4 only)\n", world);
            } else {
                D = dsp_create(&E, dsd);
                if (!D) { fprintf(stderr, "[rank %d] dspark load failed\n", rank); return 1; }
                E.spec_on = 1;
                mem_report(rank, "dspark loaded");
            }
        }
        k31_vision* V = 0;
        const char* vis_path = arg(argc, argv, "--vision", "");
        const char* vis_ondemand_path = 0;
        const int vis_req = atoi(arg(argc, argv, "--vision-req", "0"));
        const int vis_ondemand = getenv("K31_VISION_ONDEMAND") ? atoi(getenv("K31_VISION_ONDEMAND")) : 1;
        const int vis_rank = k31_vision_pick_rank(world);
        if (*vis_path && rank == vis_rank) {
            if (access(vis_path, R_OK) == 0) {
                if (vis_ondemand) {
                    size_t vis_wb = 0;
                    if (k31_vision_validate(vis_path, &vis_wb) != 0) {
                        fprintf(stderr, "[rank %d] vision header validation failed (%s)\n", rank, vis_path);
                        return 1;
                    }
                    vis_ondemand_path = vis_path;
                    fprintf(stderr, "[rank %d] vision MoonViT + PatchMergerV2 validated for on-demand load (%s, %.1f MiB weights + 92.5 MiB ws saved at idle)\n",
                            rank, vis_path, vis_wb / (1024.0 * 1024.0));
                } else {
                    const double tv0 = now_s();
                    V = k31_vision_load(vis_path, E.cb);
                    if (!V) {
                        fprintf(stderr, "[rank %d] vision load failed (%s)\n", rank, vis_path);
                        return 1;
                    }
                    fprintf(stderr, "[rank %d] vision MoonViT + PatchMergerV2 loaded from %s in %.2f s\n", rank, vis_path, now_s() - tv0);
                    mem_report(rank, "vision loaded");
                }
            } else if (vis_req) {
                fprintf(stderr, "[rank %d] required vision weights missing: %s\n", rank, vis_path);
                return 1;
            }
        }
        const int r = k31_serve(&E, &comm, rank, world, master, port, atoi(arg(argc, argv, "--serve-port", "8132")), D, tmax, adapt, V, vis_ondemand_path);
        cudaStreamSynchronize(E.s);
        k31_vision_free(V);
        tp4_model_print_stats(&model);
        tp4_model_free(&model);
        arq_model_free(&model);
        comm_destroy(&comm);
        return r;
    }
    if (has(argc, argv, "golden")) {
        std::vector<int32_t> ids, lens; int R = 0, T = 0;
        if (read_eval(arg(argc, argv, "--eval", "/w/work/eval_kimi31_64x2048.safetensors"), &ids, &lens, &R, &T)) return 1;
        std::vector<int> rows = parse_list(arg(argc, argv, "--rows", "0"));
        const char* out = arg(argc, argv, "--out", "/w/k31out");
        int split = atoi(arg(argc, argv, "--split", "0"));      // > 0: prefill [0, split), then steps of --step tokens
        int step = atoi(arg(argc, argv, "--step", "1")); if (step < 1) step = 1;
        mkdir(out, 0755);
        BF16* fh = 0; cudaMalloc((void**)&fh, (size_t)T * K31_H * 2);
        std::vector<uint16_t> host((size_t)T * K31_H);
        std::vector<int32_t> next((size_t)T);
        // --variants s1g1,s1g0,s4g1: per row, one run per variant (s = tokens per step, g = CUDA graph on/off,
        // b = batched MoE of the host path); output
        // files get the suffix _<variant>. Without --variants: one run with the env / --step settings, no suffix.
        std::vector<std::string> vars;
        { const char* v = arg(argc, argv, "--variants", ""); std::string cur;
          for (const char* c = v; ; c++) { if (*c == ',' || !*c) { if (!cur.empty()) vars.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; } }
        if (vars.empty()) vars.push_back("");
        int moe_batch0 = E.moe_batch, step0 = step, graph0 = E.graph_on;
        for (size_t ri = 0; ri < rows.size(); ri++) for (size_t vi = 0; vi < vars.size(); vi++) {
            int r = rows[ri], len = lens[(size_t)r];
            const std::string& var = vars[vi];
            E.moe_batch = moe_batch0; step = step0; E.graph_on = graph0;
            if (!var.empty()) { const char* b = strchr(var.c_str(), 'b'); const char* st = strchr(var.c_str(), 's'); const char* gq = strchr(var.c_str(), 'g');
                                if (b) E.moe_batch = atoi(b + 1); if (st) { step = atoi(st + 1); if (step < 1) step = 1; }
                                if (gq) E.graph_on = graph0 && atoi(gq + 1); }   // g0: plain launches, g1: CUDA graph (if available)
            std::string sfx = var.empty() ? "" : "_" + var;
            eng_reset(&E); E.dump_row = r;
            double ts = now_s(), tdec = 0;
            int P = split > 0 && split < len ? split : len;
            if (eng_forward(&E, &ids[(size_t)r * T], P, fh, &next[0])) { fprintf(stderr, "[rank %d] forward failed\n", rank); return 1; }
            double dt = now_s() - ts;
            // K31_PROF_ALL=1: every rank prints its profile (the PEX home ranks 2 / 5 / 6 / 7 wait for the PEX answers)
            const int pall = getenv("K31_PROF_ALL") && atoi(getenv("K31_PROF_ALL")) > 0;
            if (rank == 0 || pall) { char t[64]; snprintf(t, sizeof t, "rank %d row %d prefill %d tok", rank, r, P); eng_prof_print(&E, t); } else eng_prof_print(&E, "");
            E.t_enq_ms = E.t_wall_ms = 0; E.t_calls = 0;
            // teacher-forced continuation in steps of `step` tokens (decode / verify path)
            ts = now_s();
            for (int p = P; p < len; p += step) {
                int c = len - p < step ? len - p : step;
                if (eng_forward(&E, &ids[(size_t)r * T + p], c, fh + (size_t)p * K31_H, &next[(size_t)p])) { fprintf(stderr, "[rank %d] step %d failed\n", rank, p); return 1; }
            }
            tdec = now_s() - ts;
            if (rank == 0 || pall) { char t[64]; snprintf(t, sizeof t, "rank %d row %d steps of %d", rank, r, step); eng_prof_print(&E, t); } else eng_prof_print(&E, "");
            if (rank == 0) {
                cudaMemcpy(&host[0], fh, (size_t)len * K31_H * 2, cudaMemcpyDeviceToHost);
                char p[512]; snprintf(p, sizeof p, "%s/final_row%d%s.bin", out, r, sfx.c_str());
                FILE* f = fopen(p, "wb"); fwrite(&host[0], 2, (size_t)len * K31_H, f); fclose(f);
                snprintf(p, sizeof p, "%s/next_row%d%s.txt", out, r, sfx.c_str());
                f = fopen(p, "w"); for (int i = 0; i < len; i++) fprintf(f, "%d\n", next[(size_t)i]); fclose(f);
                fprintf(stderr, "GOLDEN_ROW %d%s len %d prefill %d tok %.2f s (%.0f tok/s)", r, sfx.c_str(), len, P, dt, P / dt);
                if (P < len) fprintf(stderr, " + %d tok in steps of %d: %.2f s (%.1f ms/step; host enqueue %.1f of %.1f ms)", len - P, step, tdec,
                                     1000 * tdec / ((len - P + step - 1) / step), E.t_enq_ms / (E.t_calls ? E.t_calls : 1), E.t_wall_ms / (E.t_calls ? E.t_calls : 1));
                fprintf(stderr, "\n");
            }
        }
        if (rank == 0) fprintf(stderr, "GOLDEN_DONE\n");
    } else if (has(argc, argv, "qa")) {
        // qa --ctx-file C1[,C2..] --q-file Q [--stop ID]: per context file (one
        // comma-separated id line, e.g. chat head + a long document) one prefill, then the sequence state is saved; per
        // line of Q ("<max new tokens> <comma-separated ids>": the question + the generation prompt) the state is restored,
        // the question fed and the answer decoded greedily (up to the max or the stop token). Rank 0 prints
        // QA_CTX <c> <tokens> <prefill s> and QA_IDS <c> <q> <question tokens> <answer ms> <ids..>.
        std::vector<std::string> cfs;
        { std::string cur; for (const char* c = arg(argc, argv, "--ctx-file", ""); ; c++) { if (*c == ',' || !*c) { if (!cur.empty()) cfs.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; } }
        // --q-file Q1[,Q2..]: one question file for every context, or one per context (paired by order)
        std::vector<std::string> qfs;
        { std::string cur; for (const char* c = arg(argc, argv, "--q-file", ""); ; c++) { if (*c == ',' || !*c) { if (!cur.empty()) qfs.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; } }
        if (qfs.empty() || (qfs.size() != 1 && qfs.size() != cfs.size())) { fprintf(stderr, "qa: --q-file: one file or one per context\n"); return 1; }
        std::vector<std::vector<int> > qmaxs(qfs.size()); std::vector<std::vector<std::vector<int32_t> > > qss(qfs.size());
        for (size_t fi = 0; fi < qfs.size(); fi++) {
            std::string txt;
            if (read_text(qfs[fi].c_str(), &txt)) { fprintf(stderr, "qa: cannot read %s\n", qfs[fi].c_str()); return 1; }
            size_t p0 = 0;
            while (p0 < txt.size()) {
                size_t p1 = txt.find('\n', p0); if (p1 == std::string::npos) p1 = txt.size();
                std::string line = txt.substr(p0, p1 - p0); p0 = p1 + 1;
                size_t sp = line.find(' ');
                if (sp == std::string::npos) continue;
                std::vector<int> v = parse_list(line.c_str() + sp + 1);
                if (v.empty()) continue;
                qmaxs[fi].push_back(atoi(line.c_str())); qss[fi].push_back(std::vector<int32_t>(v.begin(), v.end()));
            }
        }
        const int stop = atoi(arg(argc, argv, "--stop", "163586"));
        void* st = 0; size_t stb = eng_state_bytes(&E);
        if (cudaMalloc(&st, stb) != cudaSuccess) { fprintf(stderr, "[rank %d] qa: state buffer %zu B\n", rank, stb); return 1; }
        if (rank == 0) fprintf(stderr, "QA %zu contexts, %zu question files, state %.1f MB\n", cfs.size(), qfs.size(), stb / 1e6);
        for (size_t ci = 0; ci < cfs.size(); ci++) {
            std::string txt;
            if (read_text(cfs[ci].c_str(), &txt)) { fprintf(stderr, "qa: cannot read %s\n", cfs[ci].c_str()); return 1; }
            std::vector<int> v = parse_list(txt.c_str());
            std::vector<int32_t> ctx(v.begin(), v.end());
            std::vector<int32_t> nx(ctx.size() > 16 ? ctx.size() : 16);
            eng_reset(&E);
            double ts = now_s();
            if (eng_forward(&E, &ctx[0], (int)ctx.size(), 0, 0)) { fprintf(stderr, "[rank %d] qa: context %zu failed\n", rank, ci); return 1; }
            double tp = now_s() - ts;
            int pos0 = 0;
            if (eng_state_save(&E, st, &pos0)) return 1;
            if (rank == 0) { fprintf(stderr, "QA_CTX %zu %zu %.2f\n", ci, ctx.size(), tp); fflush(stderr); }
            mem_report(rank, "after context");
            const std::vector<int>& qmax = qmaxs[qfs.size() == 1 ? 0 : ci];
            const std::vector<std::vector<int32_t> >& qs = qss[qfs.size() == 1 ? 0 : ci];
            for (size_t qi = 0; qi < qs.size(); qi++) {
                if (eng_state_load(&E, st, pos0)) return 1;
                const std::vector<int32_t>& q = qs[qi];
                std::vector<int32_t> qn(q.size() > 16 ? q.size() : 16), out;
                ts = now_s();
                if (eng_forward(&E, &q[0], (int)q.size(), 0, &qn[0])) { fprintf(stderr, "[rank %d] qa: question %zu failed\n", rank, qi); return 1; }
                int32_t y = qn[q.size() - 1];
                while ((int)out.size() < qmax[qi]) {
                    out.push_back(y);
                    if (y == stop || E.pos + 1 > E.Cmax) break;
                    int32_t nn = 0;
                    if (eng_forward(&E, &y, 1, 0, &nn)) return 1;
                    y = nn;
                }
                double ta = now_s() - ts;
                if (rank == 0) {
                    printf("QA_IDS %zu %zu %zu %.0f", ci, qi, q.size(), 1000 * ta);
                    for (size_t i = 0; i < out.size(); i++) printf(" %d", out[i]);
                    printf("\n"); fflush(stdout);
                }
            }
        }
        if (rank == 0) fprintf(stderr, "QA_DONE\n");
    } else if (has(argc, argv, "mbcheck")) {
        // mbcheck --ids-file F --out DIR [--variants s1,s4,m1,m4]: the batched decode's numbers against the
        // single path, teacher-forced. F: one sequence a line "P:id,id,..." (prefill [0, P), the rest is fed in steps);
        // line l = lane l (1..8 lines, its pool pages from l * pool_np / 8). Short lanes (P <= 2048 + 16: the single path
        // starts dense) run the s / p variants only (their dense region rebuilt, eng_pool_dense). Per variant, rank 0 writes the final
        // normed hidden of every fed position: DIR/fh_l<l>_<v>.bin (bf16 [n - P, H]) and DIR/next_l<l>_<v>.txt.
        // Variant <kind><T>[r][x]: kind s = single steps (eng_forward, one lane after the other), p = the whole fed range in
        // one prefill-path forward (eng_forward of n - P rows; T is ignored), m = batched steps of every
        // lane (eng_forward_mb), o = batched steps of one lane at a time; T rows a lane a step; r = after a random a in
        // [1, T] the rows get wrong tokens and are rolled back (eng_rollback / eng_mb_rollback), as rejected drafts;
        // x = a random row count in [1, T] a lane a step (m: 16 rows a step at most); g = the batched steps of this variant
        // as CUDA graphs whatever their rows (K31_MB_GRAPH=2 for it). The same seeds on every rank.
        if (!E.pool) { fprintf(stderr, "mbcheck: needs K31_POOL=1\n"); return 1; }
        const char* idf = arg(argc, argv, "--ids-file", ""); const char* out = arg(argc, argv, "--out", "/w/k31mb");
        std::string txt;
        if (read_text(idf, &txt)) { fprintf(stderr, "mbcheck: cannot read %s\n", idf); return 1; }
        std::vector<std::vector<int32_t> > seq; std::vector<int> P0;
        for (size_t p0 = 0; p0 < txt.size(); ) {
            size_t p1 = txt.find('\n', p0); if (p1 == std::string::npos) p1 = txt.size();
            std::string line = txt.substr(p0, p1 - p0); p0 = p1 + 1;
            const size_t cl = line.find(':'); if (cl == std::string::npos) continue;
            std::vector<int> v = parse_list(line.c_str() + cl + 1);
            const int P = atoi(line.c_str());
            if (P < 1 || P >= (int)v.size()) { fprintf(stderr, "mbcheck: line %zu: split %d of %zu\n", seq.size(), P, v.size()); return 1; }
            seq.push_back(std::vector<int32_t>(v.begin(), v.end())); P0.push_back(P);
        }
        const int nl = (int)seq.size();
        if (nl < 1 || nl > 8) { fprintf(stderr, "mbcheck: %d sequences (1..8)\n", nl); return 1; }
        auto shortl = [&](int l) { return P0[(size_t)l] <= 2048 + 16; };      // the single path starts dense
        std::vector<std::string> vars;
        { const char* v = arg(argc, argv, "--variants", "s1,s4,m1,m4"); std::string cur;
          for (const char* c = v; ; c++) { if (*c == ',' || !*c) { if (!cur.empty()) vars.push_back(cur); cur.clear(); if (!*c) break; } else cur += *c; } }
        E.spec_on = 1;
        mkdir(out, 0755);
        // pages a lane;
        // positions a page
        const int per = E.pool_np / nl, prow = 64 * E.dcp;
        std::vector<std::vector<int> > tbl((size_t)nl);
        const size_t sbytes = eng_state_bytes(&E);
        std::vector<void*> sb0((size_t)nl), sbw((size_t)nl);
        for (int l = 0; l < nl; l++) {
            const int np = ((int)seq[(size_t)l].size() + 16 + prow - 1) / prow;
            if (np > per) { fprintf(stderr, "mbcheck: lane %d needs %d pages (%d a lane)\n", l, np, per); return 1; }
            for (int i = 0; i < np; i++) tbl[(size_t)l].push_back(l * per + i);
            if (cudaMalloc(&sb0[(size_t)l], sbytes) != cudaSuccess || cudaMalloc(&sbw[(size_t)l], sbytes) != cudaSuccess) { fprintf(stderr, "mbcheck: state buffers\n"); return 1; }
        }
        for (int l = 0; l < nl; l++) {      // the prefills, each in its own pages, the KDA state at P kept
            eng_reset(&E);
            if (eng_pool_set_table(&E, &tbl[(size_t)l][0], (int)tbl[(size_t)l].size())) return 1;
            const double ts = now_s();
            if (eng_forward(&E, &seq[(size_t)l][0], P0[(size_t)l], 0, 0)) { fprintf(stderr, "[rank %d] mbcheck: prefill %d failed\n", rank, l); return 1; }
            int sp = 0;
            if (eng_state_save(&E, sb0[(size_t)l], &sp)) return 1;
            if (rank == 0) fprintf(stderr, "MBCHECK prefill lane %d: %d of %zu tokens, %.1f s, pages %d..%d\n", l, P0[(size_t)l], seq[(size_t)l].size(),
                                   now_s() - ts, tbl[(size_t)l][0], tbl[(size_t)l].back());
        }
        size_t nmax = 16; for (int l = 0; l < nl; l++) if (seq[(size_t)l].size() - (size_t)P0[(size_t)l] > nmax) nmax = seq[(size_t)l].size() - (size_t)P0[(size_t)l];
        // K31_ROUTE_TOK: the variants' rows only (the fed positions, lane after lane). K31_ROUTE_TOK_ALL=1:
        // the prefills' rows too (first, lane after lane): every expert the run routes (the K31_XMIX bit checks' "never routed")
        if (!(getenv("K31_ROUTE_TOK_ALL") && atoi(getenv("K31_ROUTE_TOK_ALL")) > 0)) eng_route_tok_reset(&E);
        BF16* fh = 0; cudaMalloc((void**)&fh, nmax * K31_H * 2);
        std::vector<int32_t> nxp(nmax);
        std::vector<uint16_t> hb((size_t)16 * K31_H);
        for (size_t vi = 0; vi < vars.size(); vi++) {
            const std::string& v = vars[vi];
            const char kind = v[0];
            const int T = atoi(v.c_str() + 1), rej = strchr(v.c_str(), 'r') != 0, rx = strchr(v.c_str(), 'x') != 0, vg = strchr(v.c_str(), 'g') != 0;
            const int mbg0 = E.mb_graph;
            if (vg) E.mb_graph = 2;
            if ((kind != 's' && kind != 'p' && kind != 'm' && kind != 'o') || (kind != 'p' && (T < 1 || T > 16))) { fprintf(stderr, "mbcheck: variant %s\n", v.c_str()); return 1; }
            unsigned lcg = 12345u + (unsigned)vi * 7919u;
            auto rnd = [&](int n) { lcg = lcg * 1103515245u + 12345u; return (int)((lcg >> 16) % (unsigned)n); };
            auto wrong = [&](int32_t t) { int32_t w = (int32_t)((t + 7 + rnd(5000)) % 150000); return w == t ? (w + 1) % 150000 : w; };
            std::vector<std::vector<uint16_t> > H((size_t)nl); std::vector<std::vector<int32_t> > NX((size_t)nl);
            for (int l = 0; l < nl; l++) { const size_t n = seq[(size_t)l].size() - (size_t)P0[(size_t)l]; H[(size_t)l].assign(n * K31_H, 0); NX[(size_t)l].assign(n, -1); }
            int steps = 0, rows = 0, rolled = 0;
            std::vector<int> ran((size_t)nl, kind == 's' || kind == 'p');
            const double ts = now_s();
            if (kind == 'p') {      // the fed range in one forward of the prefill path
                for (int l = 0; l < nl; l++) {
                    const std::vector<int32_t>& s = seq[(size_t)l];
                    const int n = (int)s.size() - P0[(size_t)l];
                    if (eng_state_load(&E, sb0[(size_t)l], P0[(size_t)l]) || eng_pool_set_table(&E, &tbl[(size_t)l][0], (int)tbl[(size_t)l].size())) return 1;
                    if (shortl(l) && eng_pool_dense(&E, P0[(size_t)l])) { fprintf(stderr, "[rank %d] mbcheck: dense region\n", rank); return 1; }
                    if (eng_forward(&E, &s[(size_t)P0[(size_t)l]], n, fh, &nxp[0])) { fprintf(stderr, "[rank %d] mbcheck: prefill-path forward failed\n", rank); return 1; }
                    if (rank == 0) {
                        cudaMemcpy(&H[(size_t)l][0], fh, (size_t)n * K31_H * 2, cudaMemcpyDeviceToHost);
                        for (int i = 0; i < n; i++) NX[(size_t)l][(size_t)i] = nxp[(size_t)i];
                    }
                    steps++; rows += n;
                }
            } else if (kind == 's') {
                for (int l = 0; l < nl; l++) {
                    const std::vector<int32_t>& s = seq[(size_t)l];
                    if (eng_state_load(&E, sb0[(size_t)l], P0[(size_t)l]) || eng_pool_set_table(&E, &tbl[(size_t)l][0], (int)tbl[(size_t)l].size())) return 1;
                    if (shortl(l) && eng_pool_dense(&E, P0[(size_t)l])) { fprintf(stderr, "[rank %d] mbcheck: dense region\n", rank); return 1; }
                    for (int p = P0[(size_t)l]; p < (int)s.size(); ) {
                        int t = rx ? 1 + rnd(T) : T; if (t > (int)s.size() - p) t = (int)s.size() - p;
                        const int a = rej && t >= 2 ? 1 + rnd(t) : t;
                        int32_t in[16], nx[16];
                        for (int i = 0; i < t; i++) in[i] = i < a ? s[(size_t)(p + i)] : wrong(s[(size_t)(p + i)]);
                        if (eng_forward(&E, in, t, fh, nx)) { fprintf(stderr, "[rank %d] mbcheck: step failed\n", rank); return 1; }
                        if (a < t) { if (eng_rollback(&E, t, a)) { fprintf(stderr, "[rank %d] mbcheck: rollback failed\n", rank); return 1; } rolled++; }
                        if (rank == 0) {
                            cudaMemcpy(&hb[0], fh, (size_t)a * K31_H * 2, cudaMemcpyDeviceToHost);
                            memcpy(&H[(size_t)l][(size_t)(p - P0[(size_t)l]) * K31_H], &hb[0], (size_t)a * K31_H * 2);
                            for (int i = 0; i < a; i++) NX[(size_t)l][(size_t)(p - P0[(size_t)l] + i)] = nx[i];
                        }
                        p += a; steps++; rows += t;
                    }
                }
            } else {
                for (int l = 0; l < nl; l++) {
                    if (shortl(l)) continue;      // the batched path: long lanes only (as serve: no dense lane here)
                    ran[(size_t)l] = 1;
                    if (cudaMemcpy(sbw[(size_t)l], sb0[(size_t)l], sbytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return 1;
                    if (eng_mb_lane(&E, l, sbw[(size_t)l], &tbl[(size_t)l][0], (int)tbl[(size_t)l].size())) { fprintf(stderr, "[rank %d] mbcheck: lane %d\n", rank, l); return 1; }
                }
                std::vector<int> p(P0);
                for (int g = 0; g < (kind == 'm' ? 1 : nl); g++) {      // m: one group of every lane; o: lane g alone
                    for (;;) {
                        unsigned mask = 0; int Tl[8], pos[8], al[8], ln[8], c = 0, M = 0;
                        int32_t in[16], nx[16];
                        int left = 0;
                        for (int l = 0; l < nl; l++) if (ran[(size_t)l] && (kind == 'm' || l == g) && p[(size_t)l] < (int)seq[(size_t)l].size()) left++;
                        if (!left) break;
                        for (int l = 0; l < nl; l++) {
                            if (!ran[(size_t)l] || !(kind == 'm' || l == g) || p[(size_t)l] >= (int)seq[(size_t)l].size()) continue;
                            const std::vector<int32_t>& s = seq[(size_t)l];
                            left--;
                            int t = rx ? 1 + rnd(T) : T;
                            if (t > (int)s.size() - p[(size_t)l]) t = (int)s.size() - p[(size_t)l];
                            if (t > 16 - M - left) t = 16 - M - left;      // every later lane keeps a row
                            const int a = rej && t >= 2 ? 1 + rnd(t) : t;
                            for (int i = 0; i < t; i++) in[M + i] = i < a ? s[(size_t)(p[(size_t)l] + i)] : wrong(s[(size_t)(p[(size_t)l] + i)]);
                            mask |= 1u << l; Tl[c] = t; pos[c] = p[(size_t)l]; al[c] = a; ln[c] = l; c++; M += t;
                        }
                        if (eng_forward_mb(&E, mask, Tl, -1, in, pos, nx)) { fprintf(stderr, "[rank %d] mbcheck: batched step failed\n", rank); return 1; }
                        if (rank == 0) cudaMemcpy(&hb[0], E.xn, (size_t)M * K31_H * 2, cudaMemcpyDeviceToHost);
                        for (int bk = 0, r0 = 0; bk < c; r0 += Tl[bk], bk++) {
                            const int l = ln[bk], a = al[bk];
                            if (a < Tl[bk]) { if (eng_mb_rollback(&E, l, a)) { fprintf(stderr, "[rank %d] mbcheck: batched rollback failed\n", rank); return 1; } rolled++; }
                            if (rank == 0) {
                                memcpy(&H[(size_t)l][(size_t)(p[(size_t)l] - P0[(size_t)l]) * K31_H], &hb[(size_t)r0 * K31_H], (size_t)a * K31_H * 2);
                                for (int i = 0; i < a; i++) NX[(size_t)l][(size_t)(p[(size_t)l] - P0[(size_t)l] + i)] = nx[r0 + i];
                            }
                            p[(size_t)l] += a;
                        }
                        steps++; rows += M;
                    }
                }
                cudaStreamSynchronize(E.s);
            }
            if (rank == 0) {
                for (int l = 0; l < nl; l++) {
                    if (!ran[(size_t)l]) continue;
                    char fn[512]; snprintf(fn, sizeof fn, "%s/fh_l%d_%s.bin", out, l, v.c_str());
                    FILE* f = fopen(fn, "wb"); if (!f) { fprintf(stderr, "mbcheck: cannot write %s\n", fn); return 1; }
                    fwrite(&H[(size_t)l][0], 2, H[(size_t)l].size(), f); fclose(f);
                    snprintf(fn, sizeof fn, "%s/next_l%d_%s.txt", out, l, v.c_str());
                    f = fopen(fn, "w"); for (size_t i = 0; i < NX[(size_t)l].size(); i++) fprintf(f, "%d\n", NX[(size_t)l][i]); fclose(f);
                }
                fprintf(stderr, "MBCHECK variant %s: %d steps, %d rows, %d rolled back, %.1f s (%.1f ms a step)\n", v.c_str(), steps, rows, rolled,
                        now_s() - ts, 1000 * (now_s() - ts) / (steps ? steps : 1));
            }
            E.mb_graph = mbg0;
        }
        if (rank == 0) fprintf(stderr, "MBCHECK_DONE\n");
    } else if (has(argc, argv, "generate")) {
        // generate (--ids P | --ids-file F) --n N [--spec T1,T2,..] [--ngram NMIN] [--stop ID]: greedy decode of every
        // prompt (F: one comma-separated prompt per line), once per --spec value (1 = plain; 2..16 = speculative steps of
        // up to T tokens: the known next token + prompt-lookup drafts). Rank 0 prints GEN_IDS per run.
        std::vector<std::vector<int32_t> > prompts;
        const char* idf = arg(argc, argv, "--ids-file", "");
        if (*idf) {
            std::string txt;
            if (read_text(idf, &txt)) { fprintf(stderr, "cannot read %s\n", idf); return 1; }
            size_t p0 = 0;
            while (p0 < txt.size()) {
                size_t p1 = txt.find('\n', p0); if (p1 == std::string::npos) p1 = txt.size();
                std::string line = txt.substr(p0, p1 - p0); p0 = p1 + 1;
                std::vector<int> v = parse_list(line.c_str());
                if (!v.empty()) prompts.push_back(std::vector<int32_t>(v.begin(), v.end()));
            }
        } else {
            std::vector<int> v = parse_list(arg(argc, argv, "--ids", "1"));
            prompts.push_back(std::vector<int32_t>(v.begin(), v.end()));
        }
        int n = atoi(arg(argc, argv, "--n", "16"));
        std::vector<int> specs = parse_list(arg(argc, argv, "--spec", "1"));
        int nmin = atoi(arg(argc, argv, "--ngram", "3"));
        int stop = atoi(arg(argc, argv, "--stop", "-1"));
        for (size_t i = 0; i < specs.size(); i++) { if (specs[i] < 1) specs[i] = 1; if (specs[i] > 16) specs[i] = 16; if (specs[i] > 1) E.spec_on = 1; }
        // --dspark DIR: speculative steps draft with DSpark (T <= 8) instead of prompt lookup; --dsp-adapt 0,1: one run per
        // value (0 = always T, 1 = the draft length from the confidences, dsp_choose_k)
        k31_dsp* D = 0;
        const char* dsd = arg(argc, argv, "--dspark", "");
        if (*dsd) { D = dsp_create(&E, dsd); if (!D) { fprintf(stderr, "[rank %d] dspark load failed\n", rank); return 1; } mem_report(rank, "dspark loaded"); eng_memtrace(rank, "dspark"); }
        std::vector<int> adapts = parse_list(arg(argc, argv, "--dsp-adapt", "0"));
        if (adapts.empty()) adapts.push_back(0);
        const char* st_def = (getenv("K31_SPEC_TREE") && *getenv("K31_SPEC_TREE")) ? getenv("K31_SPEC_TREE") : "auto";
        std::vector<int> strees;
        {
            const char* sv = arg(argc, argv, "--spec-tree", st_def);
            std::string cur;
            for (const char* c = sv; ; c++) {
                if (*c == ',' || !*c) {
                    if (!cur.empty()) strees.push_back(dsp_parse_tree_mode(cur.c_str(), K31_TREE_AUTO));
                    cur.clear();
                    if (!*c) break;
                } else cur += *c;
            }
        }
        if (strees.empty()) strees.push_back(K31_TREE_AUTO);
        for (size_t pi = 0; pi < prompts.size(); pi++) {
            std::vector<int32_t> base;
            for (size_t si = 0; si < specs.size(); si++)
            for (size_t ti = 0; ti < (D && specs[si] > 1 ? strees.size() : 1); ti++)
            for (size_t ai = 0; ai < (D && specs[si] > 1 ? adapts.size() : 1); ai++) {
                std::vector<int32_t> outv;
                const int ad = D && specs[si] > 1 ? adapts[ai] : 0;
                const int st = D && specs[si] > 1 ? strees[ti] : K31_TREE_OFF;
                const int eff_spec = (st == K31_TREE_OFF && D && specs[si] > K31_DSP_BLOCK + 1) ? (K31_DSP_BLOCK + 1) : specs[si];
                if (run_generate(&E, rank, (int)pi, prompts[pi], n, eff_spec, nmin, stop, &outv, specs[si] > 1 ? D : 0, ad, st)) return 1;
                if (si == 0 && ti == 0 && ai == 0) base = outv;
                else if (rank == 0) {
                    size_t k = 0; while (k < base.size() && k < outv.size() && base[k] == outv[k]) k++;
                    char st_tag[32] = "";
                    if (D && specs[si] > 1) {
                        if (st == K31_TREE_OFF) snprintf(st_tag, sizeof st_tag, " dspark");
                        else snprintf(st_tag, sizeof st_tag, " spectree(%s)", dsp_tree_mode_name(st));
                    }
                    fprintf(stderr, "SPEC_CHECK prompt %d spec %d%s%s vs spec %d: %s (first %zu of %zu / %zu tokens equal)\n", (int)pi, eff_spec,
                            st_tag,
                            D && specs[si] > 1 && ad ? " adapt" : "", specs[0],
                            k == base.size() && k == outv.size() ? "IDENTICAL" : "DIFFERENT", k, outv.size(), base.size());
                }
            }
        }
        if (rank == 0) fprintf(stderr, "GEN_DONE\n");
    }
    // routing counts (K31_ROUTE_COUNT, every mode: golden, qa, generate)
    if (rank == 0 && getenv("K31_ROUTE_COUNT") && *getenv("K31_ROUTE_COUNT")) eng_route_dump(&E, getenv("K31_ROUTE_COUNT"));
    if (rank == 0 && getenv("K31_ROUTE_TOK") && *getenv("K31_ROUTE_TOK")) eng_route_tok_dump(&E, getenv("K31_ROUTE_TOK"));
    cudaStreamSynchronize(E.s);
    tp4_model_print_stats(&model);
    tp4_model_free(&model);
    arq_model_free(&model);
    comm_destroy(&comm);
    return 0;
}
