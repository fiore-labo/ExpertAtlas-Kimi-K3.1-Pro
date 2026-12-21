// svstep.h: the serve step's all-gathered row (sv_step) and the helpers that fill and
// read it, moved out of host/serve.cpp so that the step logic of lanes with a grammar (host/gramstep.h) and the host-only
// test (tests/host/gramstep_test.cpp) use the same code as the serve loop. No CUDA headers.
//
// Moved from host/serve.cpp:97-138 (tree 226ca26) character for character: the two comments, sv_shard_lse, sv_logz,
// sv_qlogz, sv_gather, sv_fill. The only change is in sv_step: two fields at its end for jobs with a grammar
// ( 5.2), 3,088 -> 3,104 bytes a row; the first 8 bytes (stop, n) stay where they are (the
// greedy one-lane exchange and the pool check send only them).
//   mh    the hash of the row's whole mask on this rank (host/gram.h gram_mask_hash); 0: no grammar, or no mask for the row
//   gerr  0 none; 1 this rank's matcher is dead or its compile failed
//   grsv  0
// Every full row carries them every step: the send buffer is reused, so whoever fills a row writes them (0 for a lane
// without a grammar).
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "specsamp.h"      // sv_cand; K31_SV_CAND (serve.h)
#include "gram.h"          // K31_VOCAB_R (include/k31.h needs CUDA headers; gram.h gives the same numbers host-only)

// lse = log sum_v exp(logit_v / T) over the rank's WHOLE vocabulary shard, so the
// sampler normalizes over the full vocabulary (SGLang samples from all 163,840 tokens) while only K31_SV_CAND candidates
// a rank travel
// a draft row also carries the drafter's slot: qlse = log sum exp(score / T) over the
// rank's shard (-inf: no draft on this row), qv[i] = the drafter's score at id[i]
typedef struct { int32_t stop, n; float lse; float v[K31_SV_CAND]; int32_t id[K31_SV_CAND]; float qlse; float qv[K31_SV_CAND]; uint64_t mh; int32_t gerr, grsv; } sv_step;   // all-gathered each step
static_assert(sizeof(sv_step) == 3104 && offsetof(sv_step, n) == 4 && offsetof(sv_step, mh) == 3088 && offsetof(sv_step, gerr) == 3096, "the step row (every rank, the same layout)");
static float sv_shard_lse(const float* lv, int n, double T) {
    double m = -INFINITY; for (int i = 0; i < n; i++) if (lv[i] > m) m = lv[i];
    if (!(m > -INFINITY)) return -INFINITY;
    double s = 0; for (int i = 0; i < n; i++) s += exp((lv[i] - m) / T);
    return (float)(m / T + log(s));
}
static double sv_logz(const void* h_recv, size_t xb, int world, int row) {   // log Z over all ranks' shards of this row
    double m = -INFINITY, s = 0;
    for (int w = 0; w < world; w++) { const double l = ((const sv_step*)((const char*)h_recv + (size_t)w * xb) + row)->lse; if (l > m) m = l; }
    for (int w = 0; w < world; w++) s += exp(((const sv_step*)((const char*)h_recv + (size_t)w * xb) + row)->lse - m);
    return m + log(s);
}
static double sv_qlogz(const void* h_recv, size_t xb, int world, int row) {   // the drafter's log Z of this row's slot
    double m = -INFINITY, s = 0;
    for (int w = 0; w < world; w++) { const double l = ((const sv_step*)((const char*)h_recv + (size_t)w * xb) + row)->qlse; if (l > m) m = l; }
    if (!(m > -INFINITY)) return m;
    for (int w = 0; w < world; w++) s += exp(((const sv_step*)((const char*)h_recv + (size_t)w * xb) + row)->qlse - m);
    return m + log(s);
}
// a row's candidates of every rank (q: the drafter's scores when the row verifies a drawn draft)
static void sv_gather(std::vector<sv_cand>& cand, const void* h_recv, size_t xb, int world, int row, int with_q) {
    cand.clear();
    for (int w = 0; w < world; w++) {
        const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * xb) + row;
        for (int i = 0; i < rw->n; i++) cand.push_back(sv_cand{rw->v[i], rw->id[i], with_q ? rw->qv[i] : 0.0f});
    }
}
// this rank's candidates of one row: the K31_SV_CAND best target logits of the shard (lv, the order scratch), its log Z;
// ql (0: none) = the drafter's slot scores over the shard (the row verifies a drawn draft)
static void sv_fill(sv_step* hs, std::vector<float>& lv, std::vector<int>& order, int rank, double T, const float* ql,
                    int vocab_r = K31_VOCAB_R) {
    std::nth_element(order.begin(), order.begin() + K31_SV_CAND, order.end(), [&](int a, int b) { return lv[a] != lv[b] ? lv[a] > lv[b] : a < b; });
    for (int i = 0; i < K31_SV_CAND; i++) { hs->v[i] = lv[order[i]]; hs->id[i] = rank * vocab_r + order[i]; }
    hs->n = K31_SV_CAND; hs->lse = sv_shard_lse(&lv[0], vocab_r, T);
    if (ql) { hs->qlse = sv_shard_lse(ql, vocab_r, T); for (int i = 0; i < K31_SV_CAND; i++) hs->qv[i] = ql[order[i]]; }
    else hs->qlse = -INFINITY;
}
