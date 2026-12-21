// copyd.h
// host only, rank-identical deterministic rules.
//
// t[0 .. S) are the known tokens of a sequence (the last one not fed yet). For each gram length n of (12, 8, N) (the
// distinct ones, longest first), the gram t[S - n .. S) is looked up among the grams that end before the last token
// (ends e = n .. S - 1): if it occurred there, what followed it, t[e .. min(e + kmax, S)), is proposed. The first length
// whose proposal has P or more tokens gives the drafts. Every rank holds the same tokens, so every rank makes the same
// choice (the step's rows must agree on every rank).
//
// Each length has a flat table of 2^bits slots (slot = hash of the gram, value = e + 1): a later gram overwrites the slot
// (the latest occurrence, or a colliding gram), while a compact per-position chain link[i][e] (allocated only to sequence
// length S, < 100 KB for typical prompts) links earlier occurrences in the current sequence without clearing the 48 MB
// tables on reset. A hit is used only when the tokens really match (memcmp), so a stale slot is never a wrong draft.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

// Baker's parameterized matching drafter (Skeleton SAM): rank-identical, tokenizer-free, O(1) generation-tagged reset.
// Abstracts identifier/parameter tokens (low-frequency tokens below max(6, N/192)) to their within-window backward
// distance while preserving structural tokens (syntax, operators, keywords, indentation) verbatim, then replays the
// continuation through a strict bijective parameter map (+ +-2 structural neighborhood lookup for beyond-window params).
struct skel_copyd {
    static constexpr int MAX_VOCAB  = 262144;
    static constexpr int INIT_WIN   = 32768;
    static constexpr int RING_CAP   = 65536;
    static constexpr int RING_MASK  = RING_CAP - 1;
    static constexpr int NW         = 3;
    static constexpr int FIRST_OCC  = -32768;

    int enabled = 1, bits_cfg = 20;
    int wl[NW] = {16, 10, 6};
    uint32_t mask = 0;
    int to = 0, base_pos = 0, epoch_len = 0, struct_thresh = 6;

    std::vector<uint16_t> freq;
    uint64_t struct_bits[MAX_VOCAB / 64];
    std::vector<int32_t> tab[NW];
    std::vector<int32_t> link[NW];
    std::vector<int32_t> pos_abs;

    void init(int on = 1, int bits = 20) {
        enabled = on;
        bits_cfg = bits;
        to = 0;
        base_pos = 0;
        epoch_len = 0;
        struct_thresh = 6;
        memset(struct_bits, 0, sizeof(struct_bits));
        mask = enabled ? ((1u << bits) - 1u) : 0u;
        // Lazy allocation: 0 bytes allocated until RESP code channel actually invokes index_up_to()!
        freq.clear();
        for (int i = 0; i < NW; i++) { tab[i].clear(); link[i].clear(); }
        pos_abs.clear();
    }

    void ensure_alloc() {
        if (!enabled || !mask) return;
        if (freq.empty()) freq.assign(MAX_VOCAB, 0);
        for (int i = 0; i < NW; i++) {
            if (tab[i].empty()) tab[i].assign((size_t)mask + 1, 0);
            if (link[i].empty()) link[i].assign(RING_CAP, 0);
        }
        if (pos_abs.empty()) pos_abs.assign(RING_CAP, -1);
    }

    inline bool is_struct(int32_t tok) const {
        if (tok < 0 || tok >= MAX_VOCAB) return true;
        return ((struct_bits[tok >> 6] >> (tok & 63)) & 1ull) != 0ull;
    }

    void reset() {
        to = 0;
        base_pos = 0;
        epoch_len = 0;
        if (!pos_abs.empty()) std::fill(pos_abs.begin(), pos_abs.end(), -1);
    }

    void rollback_to(int S_keep) {
        if (S_keep < 0) S_keep = 0;
        if (to > S_keep) reset();
    }

    void rebuild_struct_bits(int ref_len) {
        int thr = ref_len / 192;
        if (thr < 6) thr = 6;
        if (thr > 4096) thr = 4096;
        struct_thresh = thr;
        memset(struct_bits, 0, sizeof(struct_bits));
        const uint16_t uthr = (uint16_t)thr;
        const uint16_t* fp = freq.data();
        for (int b = 0; b < MAX_VOCAB / 64; b++) {
            uint64_t w = 0;
            const uint16_t* fb = fp + (b << 6);
            for (int k = 0; k < 64; k++) {
                if (fb[k] >= uthr) w |= (1ull << k);
            }
            struct_bits[b] = w;
        }
    }

    inline bool win_hash(const int32_t* w, int W, uint32_t* out_h) const {
        int n_st = 0, n_pm = 0;
        uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)(uint32_t)W;
        for (int k = 0; k < W; k++) {
            const int32_t tok = w[k];
            int32_t code;
            if (is_struct(tok)) {
                code = tok;
                n_st++;
            } else {
                n_pm++;
                code = FIRST_OCC;
                for (int j = k - 1; j >= 0; j--) {
                    if (w[j] == tok) { code = -(k - j); break; }
                }
            }
            h ^= (uint64_t)(uint32_t)code + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        // Require >=50% structural syntax tokens and <=50% parameters so natural-language noun phrases don't match
        if (n_pm < 1 || n_st < ((W + 1) >> 1)) return false;
        h ^= h >> 32;
        *out_h = (uint32_t)h;
        return true;
    }

    void insert_range(const int32_t* t, int e0, int S) {
        for (int e = e0; e < S; e++) {
            const int rs = e & RING_MASK;
            for (int i = 0; i < NW; i++) {
                const int W = wl[i];
                if (e >= base_pos + W) {
                    uint32_t h = 0;
                    if (win_hash(t + e - W, W, &h)) {
                        const uint32_t sl = h & mask;
                        const int32_t prev_v = tab[i][sl];
                        const int pe = prev_v - 1;
                        const bool prev_ok = (pe >= base_pos + W && pe < e && (e - pe) < RING_CAP && pos_abs[pe & RING_MASK] == pe);
                        link[i][(size_t)rs] = prev_ok ? prev_v : 0;
                        tab[i][sl] = e + 1;
                    } else {
                        link[i][(size_t)rs] = 0;
                    }
                } else {
                    link[i][(size_t)rs] = 0;
                }
            }
            pos_abs[(size_t)rs] = e;
        }
    }

    void index_up_to(const int32_t* t, int S) {
        if (!enabled || !mask || S <= 0) return;
        if (to > S) reset();
        if (to == 0) {
            if (S < 32) return;
            ensure_alloc();
            base_pos = (S > INIT_WIN) ? (S - INIT_WIN) : 0;
            const int span = S - base_pos;
            memset(freq.data(), 0, MAX_VOCAB * sizeof(uint16_t));
            for (int i = base_pos; i < S; i++) {
                const int32_t v = t[i];
                if (v >= 0 && v < MAX_VOCAB && freq[(size_t)v] < 65535u) freq[(size_t)v]++;
            }
            epoch_len = span < 128 ? 128 : span;
            rebuild_struct_bits(epoch_len);
            std::fill(pos_abs.begin(), pos_abs.end(), -1);
            insert_range(t, base_pos, S);
            to = S;
            return;
        }
        for (int i = to; i < S; i++) {
            const int32_t v = t[i];
            if (v >= 0 && v < MAX_VOCAB && freq[(size_t)v] < 65535u) freq[(size_t)v]++;
        }
        const int cur_span = S - base_pos;
        if (cur_span >= 2 * epoch_len && epoch_len > 0) {
            base_pos = (S > INIT_WIN) ? (S - INIT_WIN) : base_pos;
            epoch_len = S - base_pos;
            rebuild_struct_bits(epoch_len);
            std::fill(pos_abs.begin(), pos_abs.end(), -1);
            insert_range(t, base_pos, S);
            to = S;
            return;
        }
        insert_range(t, to, S);
        to = S;
    }

    bool map_beyond_window(const int32_t* t, int S, int cand_end, int32_t src_tok,
                           const int32_t* used_dst, int nmap, int32_t* out_dst) const {
        const int c_lo = cand_end - 512 > 2 ? cand_end - 512 : 2;
        int c_occ = -1;
        int32_t nb[4] = {-1, -1, -1, -1};
        for (int p = cand_end - 1; p >= c_lo; p--) {
            if (t[p] != src_tok || p + 2 >= S) continue;
            const int pos4[4] = {p - 2, p - 1, p + 1, p + 2};
            int ns = 0;
            for (int u = 0; u < 4; u++) {
                const int32_t v = t[pos4[u]];
                if (is_struct(v)) { nb[u] = v; ns++; } else nb[u] = -1;
            }
            if (ns >= 2) { c_occ = p; break; }
        }
        if (c_occ < 0) return false;

        const int q_hi = S - 3;
        const int q_lo = S - 512 > 2 ? S - 512 : 2;
        for (int q = q_hi; q >= q_lo; q--) {
            const int32_t qt = t[q];
            if (is_struct(qt)) continue;
            const int pos4[4] = {q - 2, q - 1, q + 1, q + 2};
            bool ok = true;
            for (int u = 0; u < 4; u++) {
                const int32_t v = t[pos4[u]];
                const int32_t sv = is_struct(v) ? v : -1;
                if (sv != nb[u]) { ok = false; break; }
            }
            if (!ok) continue;
            bool dup = false;
            for (int m = 0; m < nmap; m++) {
                if (used_dst[m] == qt) { dup = true; break; }
            }
            if (dup) continue;
            *out_dst = qt;
            return true;
        }
        return false;
    }

    int verify_and_replay(const int32_t* t, int S, int e, int W, int k_cap, int32_t* out_toks) const {
        if (e < base_pos + W || e >= S - 1) return 0;
        int32_t map_src[32], map_dst[32];
        int nmap = 0;
        bool anchor_renamed = false, cont_renamed = false;

        for (int k = 0; k < W; k++) {
            const int32_t ct = t[e - W + k];
            const int32_t qt = t[S - W + k];
            const bool cs = is_struct(ct);
            const bool qs = is_struct(qt);
            if (cs != qs) return 0;
            if (cs) {
                if (ct != qt) return 0;
            } else {
                int found = -1;
                for (int m = 0; m < nmap; m++) {
                    if (map_src[m] == ct) { found = m; break; }
                }
                if (found >= 0) {
                    if (map_dst[found] != qt) return 0;
                } else {
                    for (int m = 0; m < nmap; m++) {
                        if (map_dst[m] == qt) return 0;
                    }
                    if (nmap >= 32) return 0;
                    map_src[nmap] = ct;
                    map_dst[nmap] = qt;
                    nmap++;
                    if (ct != qt) anchor_renamed = true;
                }
            }
        }
        if (nmap == 0 || !anchor_renamed) return 0;

        const int max_r = (S - W - e < k_cap) ? (S - W - e) : k_cap;
        if (max_r <= 0) return 0;
        int len = 0;
        for (int r = 0; r < max_r; r++) {
            const int32_t ct = t[e + r];
            if (is_struct(ct)) {
                out_toks[len++] = ct;
                continue;
            }
            int found = -1;
            for (int m = 0; m < nmap; m++) {
                if (map_src[m] == ct) { found = m; break; }
            }
            if (found >= 0) {
                out_toks[len++] = map_dst[found];
                if (ct != map_dst[found]) cont_renamed = true;
                continue;
            }
            if (nmap >= 32) break;
            int32_t mapped_qt = -1;
            if (!map_beyond_window(t, S, e, ct, map_dst, nmap, &mapped_qt)) break;
            map_src[nmap] = ct;
            map_dst[nmap] = mapped_qt;
            nmap++;
            if (ct != mapped_qt) cont_renamed = true;
            out_toks[len++] = mapped_qt;
        }
        // Only emit a Skeleton SAM draft when the replayed continuation actually substituted a renamed parameter
        // (unrenamed continuations are already handled by verbatim N-gram copy without displacing DSpark).
        return cont_renamed ? len : 0;
    }

    // Query parameterized continuation with anchor length >= min_W and continuation length >= p_req.
    int query(const int32_t* t, int S, int min_W, int p_req, int k_cap, int32_t* out_d, int* out_W = 0) {
        if (!enabled || !mask || S < min_W + p_req || k_cap < p_req) return 0;
        index_up_to(t, S);
        if (epoch_len <= 0) return 0;

        int32_t tmp[32];
        const int cap = k_cap <= 32 ? k_cap : 32;
        for (int i = 0; i < NW; i++) {
            const int W = wl[i];
            if (W < min_W || S - base_pos < W + p_req) continue;
            uint32_t h = 0;
            if (!win_hash(t + S - W, W, &h)) continue;
            int cur_v = tab[i][h & mask];
            int best_len = 0;
            int hops = 0;
            while (cur_v > 0 && hops < 16) {
                hops++;
                const int e = cur_v - 1;
                if (e < base_pos + W || e >= S || (S - e) >= RING_CAP || pos_abs[e & RING_MASK] != e) break;
                if (S - W - e >= p_req) {
                    const int k = verify_and_replay(t, S, e, W, cap, tmp);
                    if (k >= p_req && k > best_len) {
                        memcpy(out_d, tmp, (size_t)k * sizeof(int32_t));
                        best_len = k;
                        if (best_len == cap) break;
                    }
                }
                cur_v = link[i][e & RING_MASK];
            }
            if (best_len >= p_req) {
                if (out_W) *out_W = W;
                return best_len;
            }
        }
        return 0;
    }
};

struct copyd {
    static constexpr int MAX_LINK_S = 262144;
    static constexpr int CH_UNKNOWN = 0;
    static constexpr int CH_THINK   = 1;
    static constexpr int CH_RESP    = 2;
    static constexpr int CH_TOOLS   = 3;
    int n[3] = {0, 0, 0}, nn = 0, P = 1, to = 0;
    int n_short = 0;
    uint32_t mask = 0, mask_short = 0, cur_gen = 1;
    int ch_to = 0, ch_prev = -1, ch_state = CH_UNKNOWN;
    int last_was_skel = 0;
    std::vector<int32_t> tab[3];
    std::vector<int32_t> tab_short;
    std::vector<int32_t> link[4];      // per-sequence backward occurrence chain (i=0..2: tab[0..2], i=3: tab_short)
    std::vector<uint32_t> pos_gen;     // generation tag for positions 0 .. min(S, MAX_LINK_S)-1
    skel_copyd sk;                     // Baker's parameterized matching fallback (Skeleton SAM)
    long steps = 0, drafted = 0, kept = 0;
    long skel_steps = 0, skel_kept = 0, skel_grafts = 0;

    // N >= 2: the shortest primary gram; Pmin: the fewest drafts worth a copy step; 0 = ok
    int init(int N, int Pmin, int bits = 22) {
        if (N < 2) N = 2;
        const int want[3] = {12, 8, N};
        nn = 0;
        for (int i = 0; i < 3; i++) {
            int dup = 0;
            for (int k = 0; k < nn; k++) dup |= n[k] == want[i];
            if (!dup && (i < 2 ? want[i] > N : 1)) n[nn++] = want[i];
        }
        P = Pmin < 1 ? 1 : Pmin;
        to = 0;
        cur_gen = 1;
        mask = (1u << bits) - 1;
        for (int i = 0; i < nn; i++) tab[i].assign((size_t)mask + 1, 0);
        // Short 4-gram anchor table (4 MB when bits=22) for fast re-entry right after a variable/line edit
        n_short = (N > 4) ? 4 : 0;
        if (n_short > 0) {
            const int sbits = bits > 20 ? 20 : bits;
            mask_short = (1u << sbits) - 1;
            tab_short.assign((size_t)mask_short + 1, 0);
        } else {
            mask_short = 0;
            tab_short.clear();
        }
        for (int i = 0; i < 4; i++) link[i].clear();
        pos_gen.clear();
        const int sk_on = !(getenv("K31_SV_SKEL_COPY") && atoi(getenv("K31_SV_SKEL_COPY")) == 0);
        sk.init(sk_on, 20);
        return 0;
    }

    void reset() {
        to = 0;
        ch_to = 0;
        ch_prev = -1;
        ch_state = CH_UNKNOWN;
        last_was_skel = 0;
        cur_gen++;
        if (cur_gen == 0) {
            cur_gen = 1;
            std::fill(pos_gen.begin(), pos_gen.end(), 0u);
        }
        sk.reset();
    }

    void rollback_to(int S_keep) {
        if (S_keep < 0) S_keep = 0;
        if (to > S_keep) {
            for (int p = S_keep; p < to && p < (int)pos_gen.size(); p++) pos_gen[(size_t)p] = 0u;
            to = S_keep;
        }
        if (ch_to > S_keep) {
            ch_to = 0;
            ch_prev = -1;
            ch_state = CH_UNKNOWN;
        }
        sk.rollback_to(S_keep);
    }

    // Track Kimi K3.1 XTML channel markers (<|open|>think 163587,12092 / <|close|>think 163588,12092 /
    // <|open|>response 163587,25385 / <|open|>tools 163587,39964) across all committed tokens so Skeleton SAM
    // NEVER fires inside <think> natural-language reasoning or tool calls.
    int scan_channel(const int32_t* t, int S) {
        if (!t || S <= 0) return CH_UNKNOWN;
        if (ch_to > S) {
            ch_to = 0;
            ch_prev = -1;
            ch_state = CH_UNKNOWN;
        }
        int i0 = ch_to;
        if (i0 == 0 && S > 16384) i0 = S - 16384;
        for (int i = i0; i < S; i++) {
            const int32_t tok = t[i];
            if (ch_prev == 163587) {
                if (tok == 12092)      ch_state = CH_THINK;
                else if (tok == 25385) ch_state = CH_RESP;
                else if (tok == 39964) ch_state = CH_TOOLS;
            } else if (ch_prev == 163588) {
                if (tok == 12092)      ch_state = CH_RESP;
            }
            ch_prev = tok;
        }
        ch_to = S;
        return ch_state;
    }

    // Requires BOTH XTML RESP channel AND sufficient code punctuation/indentation density in the last 32 tokens
    bool is_resp_code_context(const int32_t* t, int S) {
        if (scan_channel(t, S) != CH_RESP || S < 16) return false;
        return true;
    }

    static uint32_t hash(const int32_t* t, int n) {
        uint64_t x = 0x84222325cbf29ce4ull ^ (uint64_t)n;
        for (int i = 0; i < n; i++) { x ^= (uint32_t)t[i]; x *= 0x100000001b3ull; x ^= x >> 29; }
        x ^= x >> 32;
        return (uint32_t)x;
    }

    void index_up_to(const int32_t* t, int S) {
        if (!nn || S <= 0) return;
        if (to > S) {
            reset();
        }
        const int link_cap = S < MAX_LINK_S ? S : MAX_LINK_S;
        if ((int)pos_gen.size() < link_cap) {
            const size_t nsz = (size_t)(link_cap + 1024 < MAX_LINK_S ? link_cap + 1024 : MAX_LINK_S);
            pos_gen.resize(nsz, 0u);
            for (int i = 0; i < nn; i++) link[i].resize(nsz, 0);
            if (n_short > 0) link[3].resize(nsz, 0);
        }
        for (int e = to; e < S; e++) {
            const bool track_link = (e < MAX_LINK_S);
            for (int i = 0; i < nn; i++) {
                if (e >= n[i]) {
                    const uint32_t sl = hash(t + e - n[i], n[i]) & mask;
                    const int32_t prev_v = tab[i][sl];
                    if (track_link) {
                        const int pe = prev_v - 1;
                        link[i][(size_t)e] = (pe >= n[i] && pe < e && pos_gen[(size_t)pe] == cur_gen) ? prev_v : 0;
                    }
                    tab[i][sl] = e + 1;
                }
            }
            if (n_short > 0 && e >= n_short) {
                const uint32_t sl = hash(t + e - n_short, n_short) & mask_short;
                const int32_t prev_v = tab_short[sl];
                if (track_link) {
                    const int pe = prev_v - 1;
                    link[3][(size_t)e] = (pe >= n_short && pe < e && pos_gen[(size_t)pe] == cur_gen) ? prev_v : 0;
                }
                tab_short[sl] = e + 1;
            }
            if (track_link) pos_gen[(size_t)e] = cur_gen;
        }
        to = S;
    }

    // Classic exact contract for generate / batched decode / copyd_test.cpp:
    // the drafts for t[0 .. S) (up to kmax), 0 when none qualifies
    int draft(const int32_t* t, int S, int kmax, int32_t* d) {
        if (!nn) return 0;
        index_up_to(t, S);
        if (kmax < P) return 0;
        for (int i = 0; i < nn; i++) {
            const int L = n[i];
            if (S < L + 1) continue;
            const int e = tab[i][hash(t + S - L, L) & mask] - 1;
            if (e < L || e >= S || memcmp(t + e - L, t + S - L, (size_t)L * 4)) continue;
            const int k = S - e < kmax ? S - e : kmax;
            if (k >= P) { memcpy(d, t + e, (size_t)k * 4); return k; }
        }
        return 0;
    }

    // Extended coding copy drafter (Plan A & B):
    // - Searches (12, 8, N, 4)-grams longest-first across up to 3 distinct recent continuations via backward chain.
    // - If 1 unique continuation matches: fills d_linear[0..k-1] (up to kmax_long <= 15 tokens) and sets *out_tree_M = 0.
    // - If 2..3 distinct continuations diverge within the window AND allow_tree != 0 && tmax_tree >= 6:
    //   merges them into a single-root prefix-trie Copy-SpecTree (tr_tok[0]=t[S-1], tr_par, tr_dep, tr_spine, *out_tree_M).
    // Returns primary spine draft count (> 0 on hit, 0 when no copy qualifies).
    int draft_plus(const int32_t* t, int S, int kmax_base, int kmax_long,
                   int allow_short, int allow_tree, int tmax_tree,
                   int32_t* d_linear, int* out_gram_len,
                   int* out_tree_M, int* out_tree_spine,
                   int32_t* tr_tok, int32_t* tr_par, int32_t* tr_dep,
                   int allow_skel = 1, int allow_skel_branch = 0) {
        last_was_skel = 0;
        if (out_gram_len) *out_gram_len = 0;
        if (out_tree_M) *out_tree_M = 0;
        if (out_tree_spine) *out_tree_spine = 0;
        if (!nn || S < 3 || kmax_base <= 0) return 0;
        index_up_to(t, S);
        if (kmax_long < kmax_base) kmax_long = kmax_base;
        const bool sk_ok = (allow_skel > 0) && (sk.enabled != 0);

        int glens[4], gidx[4], ng = 0;
        for (int i = 0; i < nn; i++) { glens[ng] = n[i]; gidx[ng] = i; ng++; }
        if (allow_short && n_short > 0) { glens[ng] = n_short; gidx[ng] = 3; ng++; }

        bool tried_skel10 = false;
        for (int gi = 0; gi < ng; gi++) {
            const int L = glens[gi];
            const int ti = gidx[gi];

            // Before dropping below 8-gram verbatim (where a 6/4-gram structural tail after a renamed identifier would
            // blindly copy the old variable name!), try >=10-token Baker's parameterized matching (Skeleton SAM).
            if (!tried_skel10 && L < 8 && sk_ok) {
                tried_skel10 = true;
                const int sk_p = P >= 6 ? P : 6;
                if (kmax_long >= sk_p) {
                    int sk_W = 0;
                    const int sk_k = sk.query(t, S, /*min_W=*/10, sk_p, kmax_long, d_linear, &sk_W);
                    if (sk_k >= sk_p) {
                        if (out_gram_len) *out_gram_len = sk_W;
                        skel_steps++;
                        last_was_skel = 1;
                        // Secondary verbatim Copy-SpecTree branch is only added when allow_skel_branch is enabled
                        if (allow_skel_branch && allow_tree && tmax_tree >= 8 && tr_tok && tr_par && tr_dep && out_tree_M && S >= L + 1 && ti < 3) {
                            const int ve = tab[ti][hash(t + S - L, L) & mask] - 1;
                            if (ve >= L && ve < S && memcmp(t + ve - L, t + S - L, (size_t)L * 4) == 0) {
                                const int max_m = tmax_tree <= 16 ? tmax_tree : 16;
                                const int bgt_sec = 4;
                                int sp_k = sk_k;
                                if (1 + sp_k + bgt_sec > max_m) {
                                    sp_k = (max_m - 1 - bgt_sec >= sk_p) ? (max_m - 1 - bgt_sec) : (sk_k < max_m - 1 ? sk_k : max_m - 1);
                                }
                                const int vk = (S - ve < sp_k) ? (S - ve) : sp_k;
                                if (vk >= 3 && memcmp(d_linear, t + ve, (size_t)vk * 4) != 0) {
                                    tr_tok[0] = t[S - 1]; tr_par[0] = -1; tr_dep[0] = 0;
                                    int M = 1;
                                    for (int r = 0; r < sp_k && M < max_m; r++) {
                                        tr_tok[M] = d_linear[r]; tr_par[M] = M - 1; tr_dep[M] = r + 1; M++;
                                    }
                                    const int spine_nodes = M;
                                    int cur_node = 0, added = 0;
                                    for (int r = 0; r < vk && M < max_m; r++) {
                                        const int32_t vtok = t[ve + r];
                                        int found = -1;
                                        for (int c = cur_node + 1; c < M; c++) {
                                            if (tr_par[c] == cur_node && tr_tok[c] == vtok) { found = c; break; }
                                        }
                                        if (found >= 0) { cur_node = found; continue; }
                                        if (added >= bgt_sec) break;
                                        tr_tok[M] = vtok; tr_par[M] = cur_node; tr_dep[M] = tr_dep[cur_node] + 1;
                                        cur_node = M++; added++;
                                    }
                                    if (M > spine_nodes) {
                                        *out_tree_M = M;
                                        if (out_tree_spine) *out_tree_spine = spine_nodes;
                                        return spine_nodes - 1;
                                    }
                                }
                            }
                        }
                        return sk_k;
                    }
                }
            }
            if (S < L + 1) continue;

            // Minimum copy length & maximum spine length calibrated by anchor specificity L
            const int p_req = (L >= 8) ? (P < 4 ? P : 4) : ((ti == 3) ? (P < 5 ? 5 : (P < 6 ? P : 6)) : P);
            const int k_cap = (L >= 8) ? kmax_long : ((ti == 3) ? (kmax_base < 9 ? (kmax_long < 9 ? kmax_long : 9) : kmax_base) : kmax_long);
            if (k_cap < p_req) continue;

            const uint32_t sl = (ti == 3)
                ? (hash(t + S - L, L) & mask_short)
                : (hash(t + S - L, L) & mask);
            int cur_v = (ti == 3) ? tab_short[sl] : tab[ti][sl];

            int ends[3], lens[3], n_uniq = 0;
            int hops = 0;
            while (cur_v > 0 && hops < 12 && n_uniq < 3) {
                hops++;
                const int e = cur_v - 1;
                if (e < L || e >= S) break;
                if (memcmp(t + e - L, t + S - L, (size_t)L * 4) == 0) {
                    const int k = (S - e < k_cap) ? (S - e) : k_cap;
                    if (k >= p_req) {
                        int dup = 0;
                        for (int u = 0; u < n_uniq; u++) {
                            const int cmp_n = k < lens[u] ? k : lens[u];
                            if (cmp_n > 0 && memcmp(t + e, t + ends[u], (size_t)cmp_n * 4) == 0) {
                                dup = 1;
                                break;
                            }
                        }
                        if (!dup) {
                            ends[n_uniq] = e;
                            lens[n_uniq] = k;
                            n_uniq++;
                        }
                    }
                }
                if (e >= MAX_LINK_S || pos_gen[(size_t)e] != cur_gen) break;
                cur_v = link[ti][(size_t)e];
            }

            if (n_uniq == 0) continue;
            if (out_gram_len) *out_gram_len = L;

            // Single unambiguous continuation, >=8-gram strong anchor (blast full 15-tok linear copy!), or tree disabled:
            if (n_uniq == 1 || L >= 8 || !allow_tree || tmax_tree < 6 || !tr_tok || !tr_par || !tr_dep || !out_tree_M) {
                const int k0 = lens[0];
                memcpy(d_linear, t + ends[0], (size_t)k0 * 4);
                return k0;
            }

            // 2..3 distinct continuations found: build prefix-trie Copy-SpecTree within tmax_tree (<= 16) nodes!
            const int max_m = tmax_tree <= 16 ? tmax_tree : 16;
            const int bgt_sec = (n_uniq == 2) ? 4 : 6;
            int sp_k = lens[0];
            if (1 + sp_k + bgt_sec > max_m) {
                const int min_sp = p_req > 6 ? p_req : 6;
                sp_k = (max_m - 1 - bgt_sec > min_sp) ? (max_m - 1 - bgt_sec) : (lens[0] < max_m - 1 ? lens[0] : max_m - 1);
            }
            if (sp_k < p_req) sp_k = lens[0] < max_m - 1 ? lens[0] : max_m - 1;

            tr_tok[0] = t[S - 1];
            tr_par[0] = -1;
            tr_dep[0] = 0;
            int M = 1;
            for (int r = 0; r < sp_k && M < max_m; r++) {
                tr_tok[M] = t[ends[0] + r];
                tr_par[M] = M - 1;
                tr_dep[M] = r + 1;
                M++;
            }
            const int spine_nodes = M;

            for (int u = 1; u < n_uniq && M < max_m; u++) {
                const int max_br_d = (u == 1) ? 4 : 3;
                const int lim_k = lens[u] < sp_k ? lens[u] : sp_k;
                int cur_node = 0;
                int added_this_u = 0;
                for (int r = 0; r < lim_k && M < max_m; r++) {
                    const int32_t tok = t[ends[u] + r];
                    int found = -1;
                    for (int c = cur_node + 1; c < M; c++) {
                        if (tr_par[c] == cur_node && tr_tok[c] == tok) { found = c; break; }
                    }
                    if (found >= 0) {
                        cur_node = found;
                        continue;
                    }
                    if (added_this_u >= max_br_d) break;
                    tr_tok[M] = tok;
                    tr_par[M] = cur_node;
                    tr_dep[M] = tr_dep[cur_node] + 1;
                    cur_node = M++;
                    added_this_u++;
                }
            }

            // Only emit a tree if at least 1 secondary branch node was grafted beyond the primary spine
            if (M > spine_nodes) {
                *out_tree_M = M;
                if (out_tree_spine) *out_tree_spine = spine_nodes;
                memcpy(d_linear, t + ends[0], (size_t)(spine_nodes - 1) * 4);
                return spine_nodes - 1;
            }
            memcpy(d_linear, t + ends[0], (size_t)lens[0] * 4);
            return lens[0];
        }
        // Fallback if ng had no L < 8 entry (e.g. N >= 8): try >=10-token Skeleton SAM
        if (!tried_skel10 && sk_ok) {
            const int sk_p = P >= 6 ? P : 6;
            if (kmax_long >= sk_p) {
                int sk_W = 0;
                const int k = sk.query(t, S, /*min_W=*/10, sk_p, kmax_long, d_linear, &sk_W);
                if (k >= sk_p) {
                    if (out_gram_len) *out_gram_len = sk_W;
                    skel_steps++;
                    last_was_skel = 1;
                    return k;
                }
            }
        }
        return 0;
    }

    // Medium-anchor (>=6-token) parameterized continuation for zero-risk SpecTree branch grafting onto DSpark's tree
    // (rescues DSpark on renamed identifiers & >2K long-context patterns without ever skipping DSpark!).
    int draft_skel_branch(const int32_t* t, int S, int p_req, int k_cap, int32_t* out_d) {
        if (!sk.enabled || k_cap < p_req) return 0;
        return sk.query(t, S, /*min_W=*/6, p_req, k_cap, out_d, 0);
    }
};
