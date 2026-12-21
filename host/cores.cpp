// cores.cpp: host/cores.h. (§3, §4.4).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "cores.h"
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

static long long mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000LL + t.tv_nsec; }

enum { KIND_UNKNOWN = 0, KIND_A725 = 1, KIND_X925 = 2 };
enum { SYNC_SPIN = 0, SYNC_HYBRID = 1, SYNC_BLOCK = 2, SYNC_PREDICT = 3 };

static int g_init;                      // k31_cores_init ran
static int g_strict;
static int g_proxy_kind;                // 0 = auto (the caller's own rule), else KIND_*
static int g_plist[CPU_SETSIZE], g_np;  // the proxy kind's cores in the allowed set, highest first
static int g_explicit[2], g_override[2]; // K31_ROCE_CPU / K31_PEX_CPU given; ignored (not of the kind, defaulted a725)
static int g_sync = SYNC_SPIN;
static long long g_spin_ns = 200000;
static int g_sync_pex;                  // K31_CUDA_SYNC_PEX
static long long g_margin_ns = 1000000;  // K31_SYNC_MARGIN_US (predict)

static const char* env_or(const char* k, const char* d) { const char* v = getenv(k); return v && *v ? v : d; }

// every CPU's kind from /proc/cpuinfo's "CPU part" (A725 0xd87, X925 0xd85), the sysfs MIDR when that is missing
static void core_kinds(int* kind) {
    for (int i = 0; i < CPU_SETSIZE; i++) kind[i] = KIND_UNKNOWN;
    FILE* f = fopen("/proc/cpuinfo", "r");
    int cpu = -1, any = 0;
    char line[256];
    while (f && fgets(line, sizeof line, f)) {
        unsigned part;
        if (sscanf(line, "processor : %d", &cpu) == 1) continue;
        if (cpu >= 0 && cpu < CPU_SETSIZE && sscanf(line, "CPU part : %x", &part) == 1) {
            kind[cpu] = part == 0xd87 ? KIND_A725 : part == 0xd85 ? KIND_X925 : KIND_UNKNOWN;
            any = 1;
        }
    }
    if (f) fclose(f);
    if (any) return;
    for (int i = 0; i < CPU_SETSIZE; i++) {
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", i);
        FILE* m = fopen(path, "r");
        if (!m) continue;
        unsigned long long midr = 0;
        if (fscanf(m, "%llx", &midr) == 1) {
            const unsigned part = (unsigned)(midr >> 4) & 0xfffu;
            kind[i] = part == 0xd87 ? KIND_A725 : part == 0xd85 ? KIND_X925 : KIND_UNKNOWN;
        }
        fclose(m);
    }
}

// "0-4,10-14" -> set; returns -1 on a bad list
static int parse_list(const char* s, cpu_set_t* set) {
    CPU_ZERO(set);
    while (*s) {
        char* e;
        long a = strtol(s, &e, 10), b;
        if (e == s || a < 0 || a >= CPU_SETSIZE) return -1;
        b = a;
        if (*e == '-') { s = e + 1; b = strtol(s, &e, 10); if (e == s || b < a || b >= CPU_SETSIZE) return -1; }
        for (long i = a; i <= b; i++) CPU_SET((int)i, set);
        s = e;
        if (*s == ',') s++;
        else if (*s) return -1;
    }
    return 0;
}

static void fmt_list(const cpu_set_t* set, char* out, size_t n) {
    size_t k = 0;
    out[0] = 0;
    for (int i = 0; i < CPU_SETSIZE && k + 16 < n; i++) {
        if (!CPU_ISSET(i, set)) continue;
        int j = i;
        while (j + 1 < CPU_SETSIZE && CPU_ISSET(j + 1, set)) j++;
        k += (size_t)snprintf(out + k, n - k, k ? ",%d" : "%d", i);
        if (j > i) k += (size_t)snprintf(out + k, n - k, "-%d", j);
        i = j;
    }
    if (!k) snprintf(out, n, "(none)");
}

static int kind_of_name(const char* v) { return !strcmp(v, "a725") ? KIND_A725 : !strcmp(v, "x925") ? KIND_X925 : 0; }

int k31_cores_init(const char* who) {
    g_init = 1;
    const char* ec_env = getenv("K31_ENGINE_CORES");
    const int ec_default = !(ec_env && *ec_env);          // default a725 where there are A725 cores
    const char* ec = ec_default ? "os" : ec_env;
    const char* pc = env_or("K31_PROXY_CORES", "auto");
    const char* cs = env_or("K31_CUDA_SYNC", "spin");
    g_spin_ns = atoll(env_or("K31_SYNC_SPIN_US", "200")) * 1000LL;
    if (g_spin_ns < 0) g_spin_ns = 0;
    g_sync = !strcmp(cs, "hybrid") ? SYNC_HYBRID : !strcmp(cs, "block") ? SYNC_BLOCK : !strcmp(cs, "predict") ? SYNC_PREDICT : SYNC_SPIN;
    g_margin_ns = atoll(env_or("K31_SYNC_MARGIN_US", "1000")) * 1000LL;
    g_sync_pex = atoi(env_or("K31_CUDA_SYNC_PEX", "0")) == 1;
    if (strcmp(cs, "spin") && g_sync == SYNC_SPIN) { fprintf(stderr, "[cores] %s: K31_CUDA_SYNC=%s: spin, hybrid, predict or block\n", who, cs); return -1; }
    int kind[CPU_SETSIZE];
    core_kinds(kind);
    cpu_set_t allowed, eng;
    if (sched_getaffinity(0, sizeof allowed, &allowed)) { perror("[cores] sched_getaffinity"); return -1; }
    if (ec_default) {                 // a725 when the allowed set has at least 4 A725 cores (GB10: 10), else as before
        int na = 0;
        for (int i = 0; i < CPU_SETSIZE; i++) na += CPU_ISSET(i, &allowed) && kind[i] == KIND_A725;
        ec = na >= 4 ? "a725" : "os";
    }
    const int ec_os = !strcmp(ec, "os"), pc_auto = !strcmp(pc, "auto");
    g_strict = (!ec_os && !ec_default) || !pc_auto || atoi(env_or("K31_PIN_STRICT", "0")) == 1;
    eng = allowed;
    int ekind = kind_of_name(ec);
    if (!ec_os) {
        CPU_ZERO(&eng);
        if (ekind) { for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &allowed) && kind[i] == ekind) CPU_SET(i, &eng); }
        else {
            cpu_set_t want;
            if (parse_list(ec, &want)) { fprintf(stderr, "[cores] %s: K31_ENGINE_CORES=%s: os, a725, x925 or a list like 0-4,10-14\n", who, ec); return -1; }
            CPU_AND(&eng, &want, &allowed);
        }
        if (!CPU_COUNT(&eng)) {
            char a[256]; fmt_list(&allowed, a, sizeof a);
            fprintf(stderr, "[cores] %s: K31_ENGINE_CORES=%s leaves no core of the allowed %s\n", who, ec, a);
            return -1;
        }
    }
    g_proxy_kind = pc_auto ? ekind : kind_of_name(pc);
    if (!pc_auto && !g_proxy_kind) { fprintf(stderr, "[cores] %s: K31_PROXY_CORES=%s: auto, a725 or x925\n", who, pc); return -1; }
    if (ekind && g_proxy_kind && g_proxy_kind != ekind) { fprintf(stderr, "[cores] %s: K31_ENGINE_CORES=%s with K31_PROXY_CORES=%s\n", who, ec, pc); return -1; }
    g_np = 0;
    if (g_proxy_kind) {
        for (int i = CPU_SETSIZE - 1; i >= 0; i--) if (CPU_ISSET(i, &eng) && kind[i] == g_proxy_kind) g_plist[g_np++] = i;
        if (g_np < 2) { fprintf(stderr, "[cores] %s: K31_PROXY_CORES: %d core(s) of the kind, 2 needed (RoCE, PEX)\n", who, g_np); return -1; }
    }
    // explicit proxy cores must lie in the allowed set (else pthread_setaffinity_np fails and the proxy runs unpinned)
    const char* names[2] = {"K31_ROCE_CPU", "K31_PEX_CPU"};
    int pcore[2];
    for (int k = 0; k < 2; k++) {
        const char* v = getenv(names[k]);
        pcore[k] = v && *v ? atoi(v) : -2;
        g_explicit[k] = pcore[k] >= 0; g_override[k] = 0;
        if (g_explicit[k] && g_proxy_kind && (pcore[k] >= CPU_SETSIZE || kind[pcore[k]] != g_proxy_kind)) {
            // a pin of the other kind (older scripts pass the X925 cores 18 / 17): ignored under the defaulted a725,
            // refused when the kind was asked for
            if (ec_default && pc_auto) {
                fprintf(stderr, "[cores] %s: %s=%d is not an %s core: ignored (the default K31_ENGINE_CORES=a725; =os for the old placement)\n",
                        who, names[k], pcore[k], ec);
                g_override[k] = 1; pcore[k] = -2;
            } else {
                fprintf(stderr, "[cores] %s: %s=%d is not an %s core (K31_ENGINE_CORES=%s, K31_PROXY_CORES=%s)\n", who, names[k], pcore[k],
                        g_proxy_kind == KIND_A725 ? "a725" : "x925", ec, pc);
                return -1;
            }
        }
        if (pcore[k] < 0) pcore[k] = g_proxy_kind ? g_plist[k] : -1;
        if (pcore[k] >= 0 && (pcore[k] >= CPU_SETSIZE || !CPU_ISSET(pcore[k], &allowed))) {
            char a[256]; fmt_list(&allowed, a, sizeof a);
            fprintf(stderr, "[cores] %s: %s core %d is outside the allowed %s%s\n", who, names[k], pcore[k], a, g_strict ? "" : " (it runs unpinned)");
            if (g_strict) return -1;
            pcore[k] = -1;
        }
    }
    const int excl = atoi(env_or("K31_PROXY_EXCL", ec_os ? "0" : "1"));
    if (excl) {
        for (int k = 0; k < 2; k++) if (pcore[k] >= 0) CPU_CLR(pcore[k], &eng);
        if (!CPU_COUNT(&eng)) { fprintf(stderr, "[cores] %s: K31_PROXY_EXCL leaves no core for the other threads\n", who); return -1; }
    }
    if (!ec_os || excl) {
        if (sched_setaffinity(0, sizeof eng, &eng)) { perror("[cores] sched_setaffinity"); return -1; }
    }
    if (g_sync == SYNC_BLOCK && cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) != cudaSuccess) {
        fprintf(stderr, "[cores] %s: cudaSetDeviceFlags(BlockingSync): %s\n", who, cudaGetErrorString(cudaGetLastError()));
        return -1;
    }
    if (!ec_os || !pc_auto || excl || g_sync != SYNC_SPIN) {
        char m[256]; cpu_set_t now; sched_getaffinity(0, sizeof now, &now); fmt_list(&now, m, sizeof m);
        fprintf(stderr, "[cores] %s: threads on %s (K31_ENGINE_CORES=%s%s%s), proxies RoCE %d PEX %d (%s), CUDA sync %s", who, m, ec,
                ec_default ? " by default" : "", excl ? ", proxy cores excluded" : "", pcore[0], pcore[1], g_proxy_kind == KIND_A725 ? "a725" : g_proxy_kind == KIND_X925 ? "x925" : "auto",
                cs);
        if (g_sync == SYNC_HYBRID) fprintf(stderr, " (spin %lld us)", g_spin_ns / 1000);
        if (g_sync == SYNC_PREDICT) fprintf(stderr, " (sleep to the last wait - %lld us, then spin, block after %lld us more)", g_margin_ns / 1000, g_spin_ns / 1000);
        if (g_sync == SYNC_HYBRID && g_sync_pex) fprintf(stderr, ", also the PEX wait");
        fprintf(stderr, "\n");
    }
    return 0;
}

int k31_cores_proxy(int kind, int slot) {
    if (!g_init || !g_proxy_kind || slot < 0) return -2;
    if (kind >= 0 && kind < 2 && g_explicit[kind] && !g_override[kind]) return -2;     // an explicit pin of the kind: the caller's
    const int i = kind == 0 ? slot : 1 + slot;
    return i < g_np ? g_plist[i] : -1;
}

int k31_cores_strict(void) { return g_strict || atoi(env_or("K31_PIN_STRICT", "0")) == 1; }

int k31_cores_here(void) { return sched_getcpu(); }


// predict: per call site (return address) two lengths of its recent waits, both from waits whose end was seen (the
// spin caught it, or the block below returned):
//   lo, the short end (a shorter wait takes its place, a longer one moves it up by 1/8 of the gap): sleep until margin
//       before lo, so a step a little shorter than the last one is not overslept;
//   hi, the long end (a longer wait takes its place, a shorter one moves it down by 1/8): spin until hi + spin_ns, then
//       block in the event.
// A wait already over when the nap ends was overslept (its length unknown, at most the nap): lo shrinks by a quarter and
// the wait is not measured.
static cudaError_t sync_predict(cudaStream_t s, const void* site) {
    struct ent { const void* site; long long lo, hi; };
    static thread_local ent tab[16];
    static thread_local cudaEvent_t ev = 0;
    if (!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) { ev = 0; return cudaStreamSynchronize(s); }
    cudaError_t e = cudaEventRecord(ev, s);
    if (e != cudaSuccess) return e;
    const long long t0 = mono_ns();
    ent* en = 0;
    for (int i = 0; i < 16 && !en; i++) if (tab[i].site == site || !tab[i].site) en = &tab[i];
    if (!en) en = &tab[((uintptr_t)site >> 4) & 15];
    if (en->site != site) { en->site = site; en->lo = en->hi = 0; }
    e = cudaEventQuery(ev);
    int seen = 1;                   // the wait's end is seen (not hidden by a nap)
    if (e == cudaErrorNotReady && en->lo > 2 * g_margin_ns) {
        const long long nap = en->lo - g_margin_ns;
        struct timespec ts = {(time_t)(nap / 1000000000LL), (long)(nap % 1000000000LL)};
        nanosleep(&ts, 0);
        e = cudaEventQuery(ev);
        if (e != cudaErrorNotReady) { en->lo -= en->lo / 4; seen = 0; }      // overslept
    }
    const long long until = t0 + en->hi + g_spin_ns;
    while (e == cudaErrorNotReady) {
        if (mono_ns() > until) { e = cudaEventSynchronize(ev); break; }
        e = cudaEventQuery(ev);
    }
    if (seen) {
        const long long d = mono_ns() - t0;
        en->lo = !en->lo || d < en->lo ? d : en->lo + (d - en->lo) / 8;
        en->hi = d > en->hi ? d : en->hi - (en->hi - d) / 8;
    }
    if (cudaPeekAtLastError() == cudaErrorNotReady) (void)cudaGetLastError();
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(s);
}

cudaError_t k31_sync(cudaStream_t s) {
    if (g_sync == SYNC_PREDICT) return sync_predict(s, __builtin_return_address(0));
    if (g_sync != SYNC_HYBRID) return cudaStreamSynchronize(s);
    static thread_local cudaEvent_t ev = 0;
    if (!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) { ev = 0; return cudaStreamSynchronize(s); }
    cudaError_t e = cudaEventRecord(ev, s);
    if (e != cudaSuccess) return e;
    const long long t0 = mono_ns();
    while ((e = cudaEventQuery(ev)) == cudaErrorNotReady)
        if (mono_ns() - t0 > g_spin_ns) { e = cudaEventSynchronize(ev); break; }
    if (cudaPeekAtLastError() == cudaErrorNotReady) (void)cudaGetLastError();     // the polls' "not ready" is no error
    if (e != cudaSuccess) return e;
    return cudaStreamSynchronize(s);          // the stream is done: returns at once, with any error of its work
}

cudaError_t k31_sync_pex(cudaStream_t s) { return g_sync_pex ? k31_sync(s) : cudaStreamSynchronize(s); }
