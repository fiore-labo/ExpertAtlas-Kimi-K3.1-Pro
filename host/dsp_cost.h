// dsp_cost.h: Topology-aware (TP x Pen x Quantization) verify cost profiles and Rank-0 synchronized auto-calibration
// for DSpark linear & SpecTree adaptive speculative decoding. Pure host C++17 (shared by engine, simulator, and unit tests).
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

enum {
    K31_DSP_Q_X2     = 0,   // All-2bit (EXL3-2bit, no ARQ)
    K31_DSP_Q_X2_ARQ = 1,   // EXL3-2bit + ARQ residual (r1 / r2)
    K31_DSP_Q_X3_MIX = 2,   // EXL3-3bit or EXL3-3bit + MXFP4 (LiveMix / PEX)
    K31_DSP_Q_MX4    = 3    // 4-bit / MXFP4 dominant
};

typedef struct {
    int tp, pen, qkind;
    float pex_share;
    int pinned, auto_on, draft_pinned;
    double base_draft_ms;
    double base_cost[17];       // initial curve for (tp, pen, pex_share, qkind)
    double draft_ms;            // active rank-identical draft cost (ms)
    double cost[17];            // active rank-identical verify step cost for M = 1..16 (ms)
    long cal_steps;             // lockstep decode step count (identical on all TP ranks)
    int cal_syncs;              // number of Rank-0 -> all-ranks broadcasts applied
    // Rank-0 local steady-state timing accumulators (skips first 2 runs per T to exclude CUDA graph capture spikes)
    int r0_draft_seen, r0_draft_n;
    double r0_draft_ema;
    int r0_seen[17], r0_n[17];
    double r0_ema[17];
} k31_dsp_cost_model;

static inline const char* dsp_qkind_name(int qkind) {
    switch (qkind) {
        case K31_DSP_Q_X2:     return "x2";
        case K31_DSP_Q_X2_ARQ: return "x2+arq";
        case K31_DSP_Q_X3_MIX: return "x3+mx4";
        default:               return "mx4";
    }
}

static inline int dsp_parse_cost_csv(const char* e, double tab[17]) {
    if (!e || !*e) return 0;
    const char* p = e;
    int last_t = 0;
    for (int t = 1; t <= 16 && *p; t++) {
        const double v = atof(p);
        if (!(v > 0.0)) break;
        tab[t] = v;
        last_t = t;
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    if (last_t < 1) return 0;
    if (last_t == 1) {
        for (int t = 2; t <= 16; t++) tab[t] = tab[1] * (1.0 + 0.11 * (double)(t - 1));
    } else if (last_t < 16) {
        const double slope = (tab[last_t] - tab[1]) / (double)(last_t - 1);
        const double pos_slope = slope > 0.5 ? slope : 0.5;
        for (int t = last_t + 1; t <= 16; t++) tab[t] = tab[last_t] + pos_slope * (double)(t - last_t);
    }
    tab[0] = 0.0;
    return last_t;
}

static inline void dsp_cost_init_profile(k31_dsp_cost_model* cm, int tp, int pen, float pex_share, int qkind) {
    if (!cm) return;
    memset(cm, 0, sizeof *cm);
    if (tp < 1) tp = 8;
    if (pen < 0) pen = 0;
    if (qkind < 0 || qkind > 3) qkind = K31_DSP_Q_X3_MIX;

    cm->tp = tp;
    cm->pen = pen;
    cm->qkind = qkind;
    const float s = (pen > 0) ? (pex_share > 0.0f && pex_share < 0.95f ? pex_share : (float)pen / (float)(pen + tp)) : 0.0f;
    cm->pex_share = s;

    // Measured TP8 + Pen0 reference curves (ms for M = 1..16)
    static const double ref_curves[4][17] = {
        // K31_DSP_Q_X2: All-2bit
        {0.0, 54.6, 61.1, 67.5, 74.0, 79.3, 84.5, 89.8, 95.0, 100.1, 105.3, 110.4, 115.5, 120.6, 125.8, 130.9, 136.0},
        // K31_DSP_Q_X2_ARQ: EXL3-2bit + ARQ
        {0.0, 58.6, 67.5, 76.5, 85.0, 93.5, 102.0, 110.5, 119.1, 125.5, 132.0, 138.4, 144.8, 151.0, 157.1, 163.2, 169.3},
        // K31_DSP_Q_X3_MIX: EXL3-3bit / EXL3-3bit + MXFP4
        {0.0, 51.4, 60.4, 68.2, 76.0, 81.4, 86.7, 93.1, 99.4, 105.0, 110.5, 116.0, 121.5, 127.0, 132.5, 138.0, 143.5},
        // K31_DSP_Q_MX4: 4-bit / MXFP4
        {0.0, 53.5, 62.8, 71.0, 79.2, 85.0, 90.8, 97.4, 104.0, 110.0, 116.0, 122.0, 128.0, 134.0, 140.0, 146.0}
    };
    static const double ref_draft[4] = {7.4, 7.5, 7.2, 7.2};

    const double tp_scale = (tp != 8) ? pow(8.0 / (double)tp, 0.80) : 1.0;
    cm->base_draft_ms = ref_draft[qkind] * tp_scale;
    cm->base_cost[0] = 0.0;

    for (int t = 1; t <= 16; t++) {
        const double c8 = ref_curves[qkind][t] * tp_scale;
        if (pen <= 0) {
            cm->base_cost[t] = c8;
        } else {
            // Overlap between TP ranks (1 - 0.55*s of routed load) and `pen` Pendant nodes (RoCE RTT + whole-expert parallel compute)
            const double t_nonmoe = (23.5 + 1.15 * (double)(t - 1)) * tp_scale;
            const double t_moe = (c8 - t_nonmoe > 4.0) ? (c8 - t_nonmoe) : 4.0;
            const double t_tp_moe = t_moe * (1.0 - 0.55 * (double)s);
            const double t_pen_moe = 3.2 + t_moe * (0.60 * (double)s * ((double)tp / (double)pen)) * 0.55;
            cm->base_cost[t] = t_nonmoe + (t_tp_moe > t_pen_moe ? t_tp_moe : t_pen_moe);
        }
    }

    // Check topology-specific env K31_DSP_COST_TP<tp>_PEN<pen>, then global K31_DSP_COST
    char env_key[64];
    snprintf(env_key, sizeof env_key, "K31_DSP_COST_TP%d_PEN%d", tp, pen);
    if (const char* et = getenv(env_key)) {
        if (dsp_parse_cost_csv(et, cm->base_cost) > 0) cm->pinned = 1;
    }
    if (const char* eg = getenv("K31_DSP_COST")) {
        if (dsp_parse_cost_csv(eg, cm->base_cost) > 0) cm->pinned = 1;
    }
    if (const char* ed = getenv("K31_DSP_DRAFT_MS")) {
        const double dv = atof(ed);
        if (dv > 0.0) { cm->base_draft_ms = dv; cm->draft_pinned = 1; }
    }
    if (const char* ea = getenv("K31_DSP_COST_AUTO")) {
        cm->auto_on = atoi(ea) > 0 ? 1 : 0;
    } else {
        cm->auto_on = cm->pinned ? 0 : 1;
    }

    cm->draft_ms = cm->base_draft_ms;
    for (int t = 0; t <= 16; t++) cm->cost[t] = cm->base_cost[t];
}

// Record Rank-0 steady-state observation (filtering out first 2 calls per T so CUDA graph capture never pollutes EMA).
static inline void dsp_cost_observe_r0(k31_dsp_cost_model* cm, int T, double verify_ms, double draft_ms) {
    if (!cm) return;
    if (draft_ms >= 0.2 && draft_ms <= 200.0) {
        cm->r0_draft_seen++;
        if (cm->r0_draft_seen > 2 && !(cm->r0_draft_n == 0 && draft_ms > 2.5 * cm->base_draft_ms)) {
            cm->r0_draft_ema = (cm->r0_draft_n == 0) ? draft_ms : (0.80 * cm->r0_draft_ema + 0.20 * draft_ms);
            cm->r0_draft_n++;
        }
    }
    if (T >= 1 && T <= 16 && verify_ms >= 2.0 && verify_ms <= 3000.0) {
        cm->r0_seen[T]++;
        if (cm->r0_seen[T] > 2 && !(cm->r0_n[T] == 0 && verify_ms > 5.0 * cm->base_cost[T])) {
            cm->r0_ema[T] = (cm->r0_n[T] == 0) ? verify_ms : (0.75 * cm->r0_ema[T] + 0.25 * verify_ms);
            cm->r0_n[T]++;
        }
    }
}

// Fit strictly monotone curve out_cost[1..16] from base_cost + Rank-0 steady-state EMA observations.
// Returns 1 if >= 2 steady-state verify observations exist (ready to broadcast), else 0.
static inline int dsp_cost_fit_curve(const k31_dsp_cost_model* cm, double out_cost[17], double* out_draft_ms) {
    if (!cm || !out_cost || !out_draft_ms) return 0;
    out_cost[0] = 0.0;
    *out_draft_ms = (!cm->draft_pinned && cm->r0_draft_n >= 2) ? cm->r0_draft_ema : cm->base_draft_ms;
    if (*out_draft_ms < 0.5) *out_draft_ms = 0.5;
    if (*out_draft_ms > 100.0) *out_draft_ms = 100.0;

    int tot_n = 0;
    double num = 0.0, den = 0.0;
    for (int t = 1; t <= 16; t++) {
        if (cm->r0_n[t] > 0) {
            const double w = cm->r0_n[t] < 12 ? (double)cm->r0_n[t] : 12.0;
            num += w * cm->r0_ema[t];
            den += w * cm->base_cost[t];
            tot_n += cm->r0_n[t];
        }
    }
    if (tot_n < 2 || den <= 1e-6) {
        for (int t = 1; t <= 16; t++) out_cost[t] = cm->base_cost[t];
        return 0;
    }

    double alpha = num / den;
    if (alpha < 0.35) alpha = 0.35;
    if (alpha > 4.50) alpha = 4.50;

    // Regularized 2-parameter affine fit over blended shape x(t), shrunk gently toward (alpha * base[1], alpha)
    const double b1 = cm->base_cost[1];
    const double lin_slope = (cm->base_cost[16] - b1) / 15.0;
    auto x_of = [&](int t) -> double {
        return 0.5 * (cm->base_cost[t] - b1) + 0.5 * lin_slope * (double)(t - 1);
    };
    const double x_ref = x_of(8) > 5.0 ? x_of(8) : 20.0;
    int n_buckets = 0;
    for (int t = 1; t <= 16; t++) if (cm->r0_n[t] > 0) n_buckets++;
    const double prior_w = (n_buckets >= 2) ? 0.35 : 2.0;
    const double wp_a = prior_w, wp_b = prior_w * x_ref * x_ref;
    const double a_prior = alpha * b1, b_prior = alpha;

    double s00 = wp_a, s01 = 0.0, s11 = wp_b;
    double y0 = wp_a * a_prior, y1 = wp_b * b_prior;
    for (int t = 1; t <= 16; t++) {
        if (cm->r0_n[t] <= 0) continue;
        const double w = cm->r0_n[t] < 12 ? (double)cm->r0_n[t] : 12.0;
        const double x = x_of(t);
        const double y = cm->r0_ema[t];
        s00 += w;
        s01 += w * x;
        s11 += w * x * x;
        y0  += w * y;
        y1  += w * x * y;
    }
    const double det = s00 * s11 - s01 * s01;
    double a_hat = a_prior, b_hat = b_prior;
    if (det > 1e-6) {
        a_hat = (s11 * y0 - s01 * y1) / det;
        b_hat = (s00 * y1 - s01 * y0) / det;
    }
    if (a_hat < 0.30 * b1) a_hat = 0.30 * b1;
    if (a_hat > 4.50 * b1) a_hat = 4.50 * b1;
    const double b_lo = 0.25 * alpha > 0.20 ? 0.25 * alpha : 0.20;
    const double b_hi = 2.50 * alpha < 4.50 ? 2.50 * alpha : 4.50;
    if (b_hat < b_lo) b_hat = b_lo;
    if (b_hat > b_hi) b_hat = b_hi;

    for (int t = 1; t <= 16; t++) {
        const double fit = a_hat + b_hat * x_of(t);
        const double g = cm->r0_n[t] > 0 ? ((double)cm->r0_n[t] / ((double)cm->r0_n[t] + 3.0)) : 0.0;
        double val = (1.0 - g) * fit + g * cm->r0_ema[t];
        if (t > 1) {
            const double base_inc = cm->base_cost[t] - cm->base_cost[t - 1];
            double min_inc = 0.25 * b_hat * (base_inc > 0.5 ? base_inc : 0.5);
            if (min_inc < 0.20) min_inc = 0.20;
            if (val < out_cost[t - 1] + min_inc) val = out_cost[t - 1] + min_inc;
        }
        out_cost[t] = val;
    }
    return 1;
}

// Quantize to 0.05 ms uint16 units (40 bytes = 20 x u16) so Rank 0 and Ranks 1..W-1 unpack 0-bit identical doubles.
static inline uint16_t dsp_ms_to_u16(double ms) {
    if (!(ms > 0.05)) return 1u;
    if (ms >= 3270.0) return 65400u;
    return (uint16_t)(ms * 20.0 + 0.5);
}

static inline void dsp_cost_pack_u16(const double cost[17], double draft_ms, int valid, uint16_t pkt[20]) {
    memset(pkt, 0, 20 * sizeof(uint16_t));
    if (!valid || !cost) return;
    pkt[0] = 1u;
    pkt[1] = dsp_ms_to_u16(draft_ms);
    for (int t = 1; t <= 16; t++) pkt[1 + t] = dsp_ms_to_u16(cost[t]);
}

static inline int dsp_cost_unpack_u16(k31_dsp_cost_model* cm, const uint16_t pkt[20]) {
    if (!cm || !pkt || pkt[0] != 1u) return 0;
    cm->draft_ms = (double)pkt[1] * 0.05;
    cm->cost[0] = 0.0;
    for (int t = 1; t <= 16; t++) cm->cost[t] = (double)pkt[1 + t] * 0.05;
    cm->cal_syncs++;
    return 1;
}

static inline int dsp_choose_k_tab(const float* conf, int kmax, int adapt, const double cost[17], double draft_ms) {
    if (!adapt || kmax <= 0) return adapt ? 0 : kmax;
    int best = 0;
    double bv = 1.0 / (cost[1] + draft_ms), e = 1.0, run = 1.0;
    for (int k = 1; k <= kmax; k++) {
        run *= conf[k - 1];
        e += run;
        const double v = e / (cost[k + 1] + draft_ms);
        if (v > bv) { bv = v; best = k; }
    }
    return best;
}

// ---- SpecTree mode selection & content-aware step-by-step gate (100% integer arithmetic: zero rank drift)
enum {
    K31_TREE_OFF    = 0,   // "0" | "off"    : Always Linear DSpark
    K31_TREE_ON     = 1,   // "1" | "on"     : Always SpecTree
    K31_TREE_CONFIG = 2,   // "2" | "config" : Config/temp aware (2-bit / 2-bit+ARQ or temp > 0 -> ON, 3/4-bit temp==0 -> OFF)
    K31_TREE_AUTO   = 3    // "3" | "auto"   : Config + live inference content auto-detection
};

enum {
    K31_TREE_CH_UNKNOWN = 0,
    K31_TREE_CH_THINK   = 1,   // XTML <|open|>think<|sep|> (163587, 12092)
    K31_TREE_CH_RESP    = 2,   // XTML <|close|>think or <|open|>response (25385)
    K31_TREE_CH_TOOLS   = 3    // XTML <|open|>tools (39964)
};

static inline const char* dsp_tree_mode_name(int mode) {
    switch (mode) {
        case K31_TREE_OFF:    return "off";
        case K31_TREE_ON:     return "on";
        case K31_TREE_CONFIG: return "config";
        default:              return "auto";
    }
}

static inline int dsp_parse_tree_mode(const char* s, int dflt) {
    if (!s || !*s) return dflt;
    while (*s == ' ' || *s == '\t') s++;
    if (!strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "linear") || !strcasecmp(s, "false")) return K31_TREE_OFF;
    if (!strcmp(s, "1") || !strcasecmp(s, "on")  || !strcasecmp(s, "tree")   || !strcasecmp(s, "true"))  return K31_TREE_ON;
    if (!strcmp(s, "2") || !strcasecmp(s, "config") || !strcasecmp(s, "cfg")) return K31_TREE_CONFIG;
    if (!strcmp(s, "3") || !strcasecmp(s, "auto")) return K31_TREE_AUTO;
    return dflt;
}

typedef struct {
    int qkind;          // K31_DSP_Q_*
    int is_sampling;    // 1 if job temperature > 0
    int nvme_tiered;    // 1 if cold experts stream from NVMe (e.g. TP4 s8_tier), where multi-branch fan-out doubles O_DIRECT reads
    int channel;        // K31_TREE_CH_*
    int32_t prev_tok;   // last token seen (for 2-token XTML tag detection across step boundaries)
    int steps;          // total speculative decode steps observed
    int tree_steps;     // steps executed with SpecTree
    int lin_streak;     // consecutive Linear DSpark steps
    int probe_cd;       // cooldown steps before re-probing SpecTree
    int ema_emit;       // fixed-point (x1000) rolling emitted tokens/step
    int ema_rescue;     // fixed-point (x1000) rolling branch rescue rate
    int last_c0;        // quantized (0..1000) DSpark slot-0 confidence from last linear step
    int last_c2;        // quantized (0..1000) DSpark slot-2 confidence from last linear step
} k31_dsp_tree_gate;

static inline int dsp_tree_gate_scan_tokens(k31_dsp_tree_gate* g, const int32_t* toks, int n) {
    if (!g || !toks || n <= 0) return 0;
    int changed = 0;
    for (int i = 0; i < n; i++) {
        const int32_t t = toks[i];
        int next_ch = g->channel;
        if (g->prev_tok == 163587) {           // <|open|>
            if (t == 12092)      next_ch = K31_TREE_CH_THINK;
            else if (t == 25385) next_ch = K31_TREE_CH_RESP;
            else if (t == 39964) next_ch = K31_TREE_CH_TOOLS;
        } else if (g->prev_tok == 163588) {    // <|close|>
            if (t == 12092)      next_ch = K31_TREE_CH_RESP;
        }
        if (next_ch != g->channel) {
            g->channel = next_ch;
            changed = 1;
        }
        g->prev_tok = t;
    }
    return changed;
}

static inline void dsp_tree_gate_init(k31_dsp_tree_gate* g, int qkind, int is_sampling,
                                      const int32_t* prompt_ids, int prompt_len, int nvme_tiered = 0) {
    if (!g) return;
    memset(g, 0, sizeof *g);
    g->qkind = qkind;
    g->is_sampling = is_sampling ? 1 : 0;
    g->nvme_tiered = nvme_tiered ? 1 : 0;
    g->prev_tok = -1;
    g->ema_emit = 3600;
    g->ema_rescue = 0;
    g->last_c0 = 650;
    g->last_c2 = 350;
    if (prompt_ids && prompt_len > 0) {
        const int start = prompt_len > 96 ? (prompt_len - 96) : 0;
        dsp_tree_gate_scan_tokens(g, prompt_ids + start, prompt_len - start);
    }
    g->probe_cd = 0;
}

static inline int dsp_tree_gate_want(const k31_dsp_tree_gate* g, int mode) {
    if (mode <= K31_TREE_OFF) return 0;
    if (mode == K31_TREE_ON)  return 1;
    if (!g) return mode == K31_TREE_AUTO ? 1 : 0;
    if (mode == K31_TREE_CONFIG) {
        if (g->nvme_tiered) return 0;
        return (g->qkind <= K31_DSP_Q_X2_ARQ || g->is_sampling) ? 1 : 0;
    }
    // NVMe-tiered MoE (e.g. TP4): multi-branch tree touches ~2x unique cold experts/layer; use Linear DSpark on greedy
    // decode (+26% faster) and only keep tree under sampling when branch rescue rate justifies the extra NVMe I/O.
    if (g->nvme_tiered) {
        if (!g->is_sampling) return 0;
        return (g->steps < 3 || g->ema_rescue >= 180) ? 1 : 0;
    }
    // K31_TREE_AUTO: combine hardware/quantization profile, sampling temperature, XTML semantic phase, and live content predictability
    if (g->is_sampling) {
        return (g->steps >= 3 && g->ema_emit >= 6200) ? 0 : 1;
    }
    if (g->qkind <= K31_DSP_Q_X2_ARQ) {
        // 2-bit / 2-bit+ARQ: tree branches are cheap and quantization gap rescues ~15-22%; turn off only on 100%-certain code or pure-noise prose
        if (g->steps >= 1 && g->ema_emit >= 6000) return 0;
        if (g->steps >= 6 && g->ema_emit <= 1900 && g->ema_rescue < 30) return 0;
        if (g->probe_cd > 0) return 0;
        return 1;
    }
    // 3/4-bit (EXL3-3 + MXFP4 / Pen4) at temp == 0:
    // 1. Initial 1-step probe on non-response blocks (or if prompt already closed thinking into response, check if response is code vs ambiguous)
    if (g->steps == 0) {
        return (g->channel == K31_TREE_CH_RESP) ? 0 : 1;
    }
    // 2. High-confidence deterministic code / JSON: drop to Linear DSpark immediately for maximum ~60+ tok/s speed
    const int hi_th = (g->channel == K31_TREE_CH_RESP) ? 4900 : 5350;
    if (g->ema_emit >= hi_th) return 0;
    // 3. Low-confidence free-form creative prose: drop to Linear DSpark to save 4-beam draft time
    if (g->steps >= 3 && g->ema_emit <= 2350 && g->ema_rescue < 75) return 0;
    // 4. Cooldown check when recent tree steps yielded no branch rescues
    if (g->probe_cd > 0) return 0;
    // 5. Medium-entropy branching zone (2.35 < ema_emit < 5.35 tok/step)
    if (g->channel == K31_TREE_CH_THINK || g->channel == K31_TREE_CH_TOOLS) {
        return (g->tree_steps < 8 || g->ema_rescue >= 30) ? 1 : 0;
    }
    return (g->ema_rescue >= 55 || (g->lin_streak >= 3 && g->last_c0 >= 520 && g->last_c2 <= 430)) ? 1 : 0;
}

static inline void dsp_tree_gate_update(k31_dsp_tree_gate* g, int used_tree, int emitted, int branched,
                                        int c0_milli, int c2_milli, const int32_t* kept_toks, int n_kept) {
    if (!g) return;
    if (emitted < 1) emitted = 1;
    if (emitted > 16) emitted = 16;
    const int ch_changed = dsp_tree_gate_scan_tokens(g, kept_toks, n_kept);
    g->steps++;
    g->ema_emit = (g->steps == 1) ? (emitted * 1000) : ((3 * g->ema_emit + emitted * 1000) / 4);
    if (used_tree) {
        g->tree_steps++;
        g->lin_streak = 0;
        g->ema_rescue = (g->tree_steps == 1) ? (branched ? 240 : 85) : ((7 * g->ema_rescue + (branched ? 1000 : 0)) / 8);
        if (g->qkind >= K31_DSP_Q_X3_MIX && !g->is_sampling && g->tree_steps >= 8 && g->ema_rescue < 30 && !branched) {
            g->probe_cd = 10;
        }
    } else {
        g->lin_streak++;
        if (g->probe_cd > 0) g->probe_cd--;
        if (c0_milli >= 0) g->last_c0 = c0_milli;
        if (c2_milli >= 0) g->last_c2 = c2_milli;
        if (g->probe_cd > 0 && g->lin_streak >= 4 && g->last_c0 >= 550 && g->last_c2 <= 420) {
            g->probe_cd = 0;
        }
    }
    if (ch_changed) {
        g->probe_cd = 0;
        g->ema_emit = (g->ema_emit + 3600) / 2;
        if (g->channel == K31_TREE_CH_RESP) {
            g->ema_rescue = 0;
            g->lin_streak = 0;
        } else if ((g->channel == K31_TREE_CH_THINK || g->channel == K31_TREE_CH_TOOLS) && g->ema_rescue < 85) {
            g->ema_rescue = 85;
        }
    }
}
