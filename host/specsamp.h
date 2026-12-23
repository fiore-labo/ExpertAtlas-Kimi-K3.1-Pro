// specsamp.h: the serve sampler's keyed draws, shared by serve.cpp and
// tests/host/specsamp_test.cpp (host only, no CUDA).
//
// sv_choose: a draw from the target's distribution over the gathered candidates (as SGLang's sampler: probs over the
// whole vocabulary, top_k / top_p / min_p masks, renormalized), keyed Gumbel-max on (seed, position, token id).
// sv_verify: speculative sampling, token-wise (Leviathan et al. 2023; Chen et al. 2023): the draft d was drawn from the
// drafter's q (softmax of its scores / T over the whole vocabulary); accept it with min(1, P(d) / q(d)), else draw from
// max(P - q, 0) renormalized. The token that comes out is distributed as P whatever q is (P = sv_choose's distribution).
// The accept draw and the residual draw use their own salted seeds (independent of the drafter's draw, SV_SALT_DRAFT on
// the GPU, and of sv_choose's), so every rank makes the same choices.
#pragma once
#include <stdint.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "serve.h"

#define SV_SALT_DRAFT   0x3c6ef372fe94f82bull     // the drafter's draws (kernels/dspark k31_dsp_markov_key)
#define SV_SALT_ACCEPT  0x6a09e667f3bcc909ull
#define SV_SALT_RESID   0xbb67ae8584caa73bull

static inline uint64_t sv_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
static inline uint64_t sv_hash(uint64_t seed, int64_t pos, int32_t id) {      // the GPU's k_dsp_markov_key computes the same
    return sv_mix(seed ^ sv_mix(((uint64_t)pos << 20) ^ (uint64_t)(uint32_t)id ^ 0x5851f42d4c957f2dull));
}
static inline double sv_uniform(uint64_t seed, int64_t pos, int32_t id) {
    return ((double)(sv_hash(seed, pos, id) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline uint64_t sv_salt(uint64_t seed, uint64_t salt) { return sv_mix(seed ^ salt); }

typedef struct { float v; int32_t id; float q; } sv_cand;      // q: the drafter's score at id (sv_verify only)

// sorts c (value, then id) and gives p[i] = exp(v_i / T - logz) (logz over the whole vocabulary); returns how many of
// the first candidates the masks keep (when the candidates hold less than top_p of the mass, all of them)
static inline size_t sv_kept(std::vector<sv_cand>& c, const k31_sv_job* j, double logz, std::vector<double>& p) {
    std::sort(c.begin(), c.end(), [](const sv_cand& a, const sv_cand& b) { return a.v != b.v ? a.v > b.v : a.id < b.id; });
    const size_t n = c.size();
    const double T = j->temperature;
    p.resize(n);
    for (size_t i = 0; i < n; i++) p[i] = exp(c[i].v / T - logz);
    size_t keep = n;
    if (j->top_k > 0 && (size_t)j->top_k < keep) keep = (size_t)j->top_k;
    if (j->top_p > 0 && j->top_p < 1) {
        double acc = 0; size_t kp = 0;
        while (kp < n) { acc += p[kp]; kp++; if (acc >= j->top_p) break; }
        if (kp < keep) keep = kp;
    }
    if (j->min_p > 0) { size_t k = 1; while (k < keep && p[k] >= j->min_p * p[0]) k++; keep = k; }
    return keep;
}
typedef struct {
    int32_t winner;
    int32_t alt1;
    int32_t alt2;
    float   m1;      // effective logit margin (s0 - s1) * T (same logit scale as greedy v0 - v1)
    float   m2;      // effective logit margin (s0 - s2) * T
} sv_gumbel_rank;

static inline sv_gumbel_rank sv_choose_ranked(std::vector<sv_cand>& c, const k31_sv_job* j, int64_t pos, double logz) {
    std::vector<double> p;
    const size_t keep = sv_kept(c, j, logz, p);
    const double T = j->temperature;
    int32_t id0 = -1, id1 = -1, id2 = -1;
    double s0 = -1e300, s1 = -1e300, s2 = -1e300;
    for (size_t i = 0; i < keep; i++) {
        const double g = -log(-log(sv_uniform(j->seed, pos, c[i].id)));
        const double sc = c[i].v / T + g;
        if (sc > s0) {
            s2 = s1; id2 = id1;
            s1 = s0; id1 = id0;
            s0 = sc; id0 = c[i].id;
        } else if (sc > s1) {
            s2 = s1; id2 = id1;
            s1 = sc; id1 = c[i].id;
        } else if (sc > s2) {
            s2 = sc; id2 = c[i].id;
        }
    }
    if (id0 < 0 && !c.empty()) id0 = c[0].id;
    // If top_p / min_p / top_k masked down to 1 candidate in Pass-1, record raw-logit runner-up for boundary sensitivity
    if (id1 < 0 && c.size() > 1 && c[1].id != id0 && c[1].v > -INFINITY) {
        id1 = c[1].id;
        const float lm = c[0].v > c[1].v ? (c[0].v - c[1].v) : 0.0f;
        return {id0, id1, -1, lm, 1e9f};
    }
    const float m1 = (id1 >= 0) ? (float)((s0 - s1) * T) : 1e9f;
    const float m2 = (id2 >= 0) ? (float)((s0 - s2) * T) : 1e9f;
    return {id0, id1, id2, m1 >= 0.0f ? m1 : 0.0f, m2 >= 0.0f ? m2 : 0.0f};
}

static inline int32_t sv_choose(std::vector<sv_cand>& c, const k31_sv_job* j, int64_t pos, double logz) {
    std::vector<double> p;
    const size_t keep = sv_kept(c, j, logz, p);
    const double T = j->temperature;
    int32_t best = c[0].id; double bs = -1e300;
    for (size_t i = 0; i < keep; i++) {
        const double g = -log(-log(sv_uniform(j->seed, pos, c[i].id)));
        const double sc = c[i].v / T + g;
        if (sc > bs) { bs = sc; best = c[i].id; }
    }
    return best;
}
// d: the draft (drawn from q); qlogz: log sum_v exp(score_v / T) of the drafter over the whole vocabulary; c[i].q: the
// drafter's score at c[i].id. 1: d accepted (*out = d); 0: *out = the residual draw.
static inline int sv_verify(std::vector<sv_cand>& c, const k31_sv_job* j, int64_t pos, double logz, double qlogz, int32_t d, int32_t* out) {
    std::vector<double> p;
    const size_t keep = sv_kept(c, j, logz, p);
    const double T = j->temperature;
    double S = 0; for (size_t i = 0; i < keep; i++) S += p[i];
    if (!(S > 0)) { *out = sv_choose(c, j, pos, logz); return *out == d; }      // not expected (logz above every candidate)
    for (size_t i = 0; i < keep; i++) {
        if (c[i].id != d) continue;
        const double Pd = p[i] / S, qd = exp(c[i].q / T - qlogz);
        if (Pd > 0.0 && (qd <= Pd || sv_uniform(sv_salt(j->seed, SV_SALT_ACCEPT), pos, d) * qd < Pd)) { *out = d; return 1; }
        break;
    }
    // rejected (or d outside the kept set: P(d) = 0): a draw from max(P - q, 0), whose support is inside the kept set
    const uint64_t sr = sv_salt(j->seed, SV_SALT_RESID);
    int32_t best = -1; double bs = -1e300;
    for (size_t i = 0; i < keep; i++) {
        const double r = p[i] / S - exp(c[i].q / T - qlogz);
        if (!(r > 0)) continue;
        const double sc = log(r) - log(-log(sv_uniform(sr, pos, c[i].id)));
        if (sc > bs) { bs = sc; best = c[i].id; }
    }
    if (best < 0) {      // P <= q on the whole kept set: only rounding (then P = q and d is accepted); a draw from P
        for (size_t i = 0; i < keep; i++) {
            if (!(p[i] > 0.0)) continue;
            const double sc = c[i].v / T - log(-log(sv_uniform(sr, pos, c[i].id)));
            if (sc > bs) { bs = sc; best = c[i].id; }
        }
    }
    if (best < 0 && !c.empty()) best = c[0].id;
    *out = best;
    return 0;
}

// Multi-branch SpecInfer residual verification for K >= 0 without-replacement Gumbel-top-K draft children at one tree node.
// Preserves the exact target distribution P (for K == 1, bit-identical to sv_verify).
// Returns accepted child index in [0, n_child) (*out = ch_tok[idx]), or -1 if all children reject (*out = residual draw).
static inline int sv_verify_tree_node(std::vector<sv_cand>& c, const k31_sv_job* j, int64_t pos, double logz, double qlogz,
                                      int n_child, const int32_t* ch_tok, const float* ch_qprob, int32_t* out) {
    if (n_child <= 0 || !(qlogz > -INFINITY)) {
        *out = sv_choose(c, j, pos, logz);
        return -1;
    }
    std::vector<double> p;
    const size_t keep = sv_kept(c, j, logz, p);
    const double T = j->temperature;
    double S = 0.0;
    for (size_t i = 0; i < keep; i++) S += p[i];
    if (!(S > 0.0)) {
        *out = sv_choose(c, j, pos, logz);
        for (int k = 0; k < n_child; k++) if (*out == ch_tok[k]) return k;
        return -1;
    }
    std::vector<double> P_rem(keep), q_keep(keep);
    std::vector<uint8_t> excl(keep, 0);
    for (size_t i = 0; i < keep; i++) {
        P_rem[i] = p[i] / S;
        q_keep[i] = exp(c[i].v == -INFINITY ? -INFINITY : (c[i].q / T - qlogz));
    }
    double Q_rem = 1.0;
    for (int k = 0; k < n_child; k++) {
        if (!(Q_rem > 1e-12)) break;
        const int32_t dk = ch_tok[k];
        int idx_k = -1;
        for (size_t i = 0; i < keep; i++) {
            if (c[i].id == dk) { idx_k = (int)i; break; }
        }
        const double P_d = (idx_k >= 0 && !excl[(size_t)idx_k]) ? P_rem[(size_t)idx_k] : 0.0;
        const double q_raw = (idx_k >= 0) ? q_keep[(size_t)idx_k] : (double)(ch_qprob ? ch_qprob[k] : 0.0f);
        const double q_cond = q_raw / Q_rem;
        const int64_t apos = (k == 0) ? pos : (pos ^ ((int64_t)k << 44));
        if (P_d > 0.0 && (q_cond <= P_d || sv_uniform(sv_salt(j->seed, SV_SALT_ACCEPT), apos, dk) * q_cond < P_d)) {
            *out = dk;
            return k;
        }
        double sum_r = 0.0;
        for (size_t i = 0; i < keep; i++) {
            const double q_i = excl[i] ? 0.0 : (q_keep[i] / Q_rem);
            const double r = P_rem[i] - q_i;
            P_rem[i] = r > 0.0 ? r : 0.0;
            sum_r += P_rem[i];
        }
        if (idx_k >= 0) excl[(size_t)idx_k] = 1;
        Q_rem -= q_raw;
        if (!(sum_r > 0.0)) {
            P_rem.assign(keep, 0.0);
            break;
        }
        const double inv_r = 1.0 / sum_r;
        for (size_t i = 0; i < keep; i++) P_rem[i] *= inv_r;
    }
    const uint64_t sr = sv_salt(j->seed, SV_SALT_RESID);
    int32_t best = -1;
    double bs = -1e300;
    for (size_t i = 0; i < keep; i++) {
        if (!(P_rem[i] > 0.0)) continue;
        const double sc = log(P_rem[i]) - log(-log(sv_uniform(sr, pos, c[i].id)));
        if (sc > bs) { bs = sc; best = c[i].id; }
    }
    if (best < 0) {
        for (size_t i = 0; i < keep; i++) {
            if (!(p[i] > 0.0)) continue;
            const double sc = c[i].v / T - log(-log(sv_uniform(sr, pos, c[i].id)));
            if (sc > bs) { bs = sc; best = c[i].id; }
        }
    }
    if (best < 0 && !c.empty()) best = c[0].id;
    *out = best;
    return -1;
}
