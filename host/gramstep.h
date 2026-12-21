// gramstep.h: what a decode step does for a lane whose job has a
// grammar (k31_sv_job.flags bit 3). Host only, no CUDA and no library: the grammar is behind gs_matcher (host/gram.h's
// gram_gs is one over gram_m, tests/host/gramstep_test.cpp has toys), so the whole step logic runs under g++ alone.
//
// Why a file of its own: lanes without a grammar keep the code path of host/serve.cpp untouched (sv_fill, sv_choose,
// sv_verify, the GPU's argmax), so their tokens cannot change. A lane with a grammar calls these five instead:
//
//   before the forward   gs_masks   the mask of every row the drafts can reach (the matcher walks the drafts and comes back)
//   after the forward    gs_fill    this rank's row: the mask on the shard's logits, the candidates, the mask's hash
//   after the all-gather gs_accept  row by row: do the ranks agree, is anything allowed, the token; the same on every rank
//   after the emit loop  gs_advance the kept tokens into the matcher
//
// The rules (the design's 3.6 - 3.9; the review r1_sampling_lockstep.md):
//
// - A rank's matcher changes only what that rank writes into its own rows (candidates, mh, gerr). The step's shape (rows,
//   the exchange's size, host path or GPU argmax) comes from the job and the drafts, which every rank has alike; the
//   verdict comes from the gathered rows. So a rank whose matcher went wrong cannot break a collective: every rank sees
//   it in the same data and fails that one job (gs_out.fail), the engine goes on.
// - A check is made only at a row the accept loop reaches. Rows behind a rejected draft, or behind a stop id, hold
//   whatever the ranks wrote and are never read.
// - A token that is one of the job's stop ids ends the run at its row. The matcher is never given a stop id, and nothing
//   once it has stopped (the library counts the end token as consumable in validate, but consuming it leaves the
//   matcher in an error that no rollback undoes).
// - A masked entry is -inf, never left as it was (lv is one buffer for every row). A rank sends min(allowed, 256)
//   candidates, 0 possible; the sum is over the allowed entries only. "Allowed" below always means: the bit is set AND
//   the logit is above -inf (a NaN logit was made -inf by the caller, as the fill loops of host/serve.cpp do).
// - Greedy rows (gs_sampling 0: a temperature at or below GS_TMIN, so 0 and below, or NaN) use no sum (it would divide
//   by the temperature): a rank sends its best allowed entry or nothing, the largest wins.
// - A failure is the request's own (GS_FAIL, it will repeat) only when the gathered rows say so alike: nothing allowed
//   anywhere, or EVERY rank reports its matcher dead. What only some ranks report (a dead matcher, another mask) is a
//   difference between ranks (GS_RETRY), not a property of the request (IMPL.md 11.2 h).
// - The two holes of today's sampler are closed for these lanes only: nothing allowed anywhere is a failure (today:
//   token 0 comes out), and a draft of probability 0 is never accepted (today: accepted when the drafter's probability
//   underflows too). host/specsamp.h is not changed; gs_verify below is sv_verify with that one guard.
// - The draws use today's keys: sv_choose with (seed, pos0 + r + 1), the accept and residual draws with their salts. A
//   grammar that allows every token therefore gives the tokens of the plain path (tests/host/gramstep_test.cpp part a),
//   but for the two closed holes, a row whose log Z is not finite (a +inf logit: a failure here) and a tie for the best
//   logit at a temperature at or below GS_TMIN (the lower id here, a draw among the tied there).
//
// What the caller (host/serve.cpp) does around them. The four calls are the same in x_decode (one lane a step) and in
// x_decode_mb (several lanes in one exchange), but the loops' names are not: x_decode's r is the lane's row, x_decode_mb's
// r is the STEP's row (r = r0s[i] + k) and the lane's row is k.
// The edits of both loops, compiled and run on the host:
//   0. "The lane has a grammar" is the job's flag (k31_sv_job.flags bit 3) wherever it decides the step's shape: the
//      host path, full rows, no drafts when the blob says so (its flags bit 0). Never the matcher, gram_dead or
//      gs_rows.nmask: those may differ between ranks.
//   1. drafts as today (or none: stage 2); then, before the forward, for every lane with a grammar, also when there is
//      no drafter (nd = 0; in x_decode_mb outside "if (drafts)"): gs_masks(m, dead, j, d, nd, &R).
//      R is the LANE's gs_rows and is kept in the lane: x_decode_mb makes the rows of every lane before it fills any.
//   2. the logits of the lane's rows come to the host also when the job is greedy (x_decode_mb: the copy runs when a
//      lane samples OR has a grammar), and the exchange is full rows. For every row of the lane: lv[] from the bf16 bits
//      (NaN -> -inf), hs->stop as today, gs_fill(hs, lv, order, rank, j, &R, k, ql) with the lane's R and k = the row's
//      number IN THE LANE (0: the row that was fed the lane's last token). x_decode: k = r. x_decode_mb: the inner
//      loop's k; the step's row r names the slot h_send + r and the logits' row, never the mask.
//      Rows of lanes without a grammar: the caller writes mh = gerr = grsv = 0 behind sv_fill (which does not), and in
//      the rows of a greedy plain lane of a batched step (IMPL.md 5.2: every full row carries them).
//   3. after the all-gather: the stop word first, as today; else gs_accept(h_recv, xb, world, b0, T, j, pos0, d, nd,
//      drawn, &o) with b0 = the lane's first row in the step (0 / r0s[i]), T = the lane's rows, pos0 = the lane's
//      position BEFORE the forward (x_decode's pos0, taken before eng_forward moves E->pos / pos[i]) and
//      drawn = ss && !copied / ssl[i] && qrow[i]. o.fail != 0: the cancel form with L.reason = o.fail (keep 1 row, no
//      token, no gs_advance; the other lanes of a batched step go on). Else m = o.m and today's emit loop over
//      o.c[0 .. o.m];
//   4. gs_advance(m, j, c, keep) with the tokens the emit loop kept, in the branch that emitted only (behind a cancel
//      or a failure keep is 1 and c holds nothing). Its answer is for a log line and nothing else: it differs between
//      ranks. Behind a -1 the matcher is dead by itself (gram_dead), this rank's rows of the next step carry gerr = 1
//      and the job ends there on every rank; in a job's last step there is no next step.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "svstep.h"        // sv_step, sv_logz, sv_qlogz, sv_gather, sv_shard_lse; specsamp.h; gram.h (K31_GRAM_WORDS, gram_mask_hash)

static_assert(K31_VOCAB_R % 64 == 0 && K31_VOCAB == 8 * K31_VOCAB_R, "a rank's shard starts at a mask word");

#define GS_ROWS 16         // rows of one lane in a step at most (K31_SV_TMAX is 8; a batched step holds 16 rows in all)

// gs_out.fail. These are the DONE reasons K31_SV_R_GRAM_RETRY = 5 and K31_SV_R_GRAM_FAIL = 6 of the contract (5.2).
// host/serve.h gets them with the serve integration; until then this header (and its test) carries the numbers under
// its own names. serve.cpp should then say (with the casts: both sides are unnamed enums, and without them the line
// warns twice under the Makefile's -Wall, -Wenum-compare; review_gramstep finding 3):
//   static_assert((int)GS_RETRY == (int)K31_SV_R_GRAM_RETRY && (int)GS_FAIL == (int)K31_SV_R_GRAM_FAIL, "...");
enum { GS_RETRY = 5,       // the ranks differ at a reached row (their masks, or only some report a dead matcher): may pass on a retry
       GS_FAIL = 6 };      // no token allowed, or every rank's matcher is dead / failed to compile: the request itself, will repeat

// A sampling row carries the shard's sum as a float (sv_step.lse), about the
// best logit / T. At T 6e-38 a logit of 21 does not fit (+inf): log Z was not finite and the job ended with GS_FAIL at
// its first step, where the plain path gives the best token (sv_choose draws over logit / T in double; log Z only
// feeds its filters). So a job whose temperature is at or below GS_TMIN has greedy rows. The bound leaves the float
// room for logits up to 3.4e8, and at such a temperature the distribution has long shrunk to its best token: the token
// is the plain path's unless the best allowed logit is tied (the plain path draws among the tied, a greedy row takes
// the lower id). Job data, so the same on every rank; drawn drafts of such a job are compared exactly. gs_fill and
// gs_accept both ask here and nowhere else.
#define GS_TMIN 1e-30f
static inline int gs_sampling(const k31_sv_job* j) { return j->temperature > GS_TMIN; }      // 0: greedy rows (0, below 0, NaN too)

struct gs_matcher {        // what a step needs from a grammar (the returns as host/gram.h: gram_mask, gram_validate, ...)
    virtual int mask(uint32_t* bits) = 0;                         // the allowed set now, K31_GRAM_WORDS words; 0 ok, -1 error
    virtual int validate(const int32_t* ids, int n) = 0;          // how many of ids could be consumed from here, -1 error; the state stays
    virtual int consume(int32_t id) = 0;                          // 0 ok; -1 refused or error (the matcher is dead from then on)
    virtual int rollback(int n) = 0;                              // undo the last n consumed tokens; 0 ok
    virtual int stopped() = 0;                                    // the grammar is complete: nothing but the end token may follow
    virtual ~gs_matcher() {}
};

// this rank, ONE LANE, this step: the lane's rows 0 .. nmask - 1 have a mask (bits: row r at r * K31_GRAM_WORDS), mh[r]
// its hash. One a lane, kept in the lane (a batched step makes every lane's rows before it fills any: the plan above)
struct gs_rows { int nmask; int err; uint64_t mh[GS_ROWS]; std::vector<uint32_t> bits; };

// the step's verdict and tokens, the same on every rank. fail: 0, GS_RETRY or GS_FAIL (then frow = the row it was seen
// at, and m / c are not to be used); else c[0 .. m] are the step's tokens
struct gs_out { int m; int fail; int frow; int32_t c[GS_ROWS]; };

static inline int gs_is_stop(const k31_sv_job* j, int32_t t) {      // as the emit loop of host/serve.cpp
    for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) return 1;
    return 0;
}

// The GPU's greedy order, for the host. Read in host/hk.cu:119-125 (am_key): key = (the float's bits made
// order-preserving) << 32 | (0xffffffff - global id), and the largest key wins: the largest value, the LOWER id on a
// tie. k_argmax_key (host/hk.cu:126-142) takes a rank's best key over its shard of the bf16 logits, the keys are
// all-gathered (host/fwd.cpp:2002-2006, step_end) and k_argmax_pick (host/hk.cu:144-150) takes the largest of the
// ranks. The same key here, so a greedy row under a mask that allows everything picks the GPU's token. It differs from
// a float compare in two places: +0 is above -0 (a float compare calls them equal), and a NaN with the sign bit clear
// is above +inf on the GPU, while the caller of gs_fill has made every NaN -inf (such a row picks differently here;
// under a grammar a NaN logit must not win anyway).
static inline uint64_t gs_key(float v, int32_t id) {
    uint32_t u; memcpy(&u, &v, 4);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t)u << 32) | (uint64_t)(0xffffffffu - (uint32_t)id);
}

// Before the forward, once for each lane with a grammar, into that lane's R. m may be 0 or dead (then err = 1 and no
// masks). d[0 .. nd - 1]: the lane's drafts of this step (its row r + 1 is fed d[r]). Row 0 = the mask now; row r = the
// mask after d[0 .. r - 1], for as many drafts as the matcher would take: validate's count, cut at the first draft that
// is a stop id of the job and at the grammar's end. The matcher is back in its state afterwards (rollback). Any error:
// err = 1, nmask = 0 (every row of the lane's step then carries gerr = 1).
static inline void gs_masks(gs_matcher* m, int dead, const k31_sv_job* j, const int32_t* d, int nd, gs_rows* R) {
    R->nmask = 0; R->err = 0;
    for (int r = 0; r < GS_ROWS; r++) R->mh[r] = 0;
    if (!m || dead) { R->err = 1; return; }
    if (nd < 0) nd = 0;
    if (nd > GS_ROWS - 1) nd = GS_ROWS - 1;
    if (R->bits.size() < (size_t)(1 + nd) * K31_GRAM_WORDS) R->bits.resize((size_t)(1 + nd) * K31_GRAM_WORDS);
    uint32_t* b = &R->bits[0];
    int bad = 0, nv = 0, fed = 0;
    if (m->mask(b)) bad = 1;
    if (!bad && nd > 0 && !m->stopped()) {      // (stopped: nothing may be fed, so no row behind row 0 has a mask)
        nv = m->validate(d, nd);
        if (nv < 0) bad = 1;
        if (nv > nd) nv = nd;
        for (int i = 0; i < nv; i++) if (gs_is_stop(j, d[i])) { nv = i; break; }      // validate counts the end token; feeding it kills the matcher
    }
    for (int r = 1; r <= nv && !bad; r++) {
        if (m->stopped()) { nv = r - 1; break; }      // complete after d[0 .. r - 2]: the rows behind have no mask
        if (m->consume(d[r - 1])) { bad = 1; break; }
        fed++;
        if (m->mask(b + (size_t)r * K31_GRAM_WORDS)) bad = 1;
    }
    if (fed && m->rollback(fed)) bad = 1;      // (after a refused consume the matcher is dead and this fails too)
    if (bad) { R->err = 1; return; }
    R->nmask = 1 + nv;
    for (int r = 0; r < R->nmask; r++) R->mh[r] = gram_mask_hash(b + (size_t)r * K31_GRAM_WORDS);
}

// This rank's row of the exchange. lv = the shard's logits as floats (NaN already -inf), masked in place; order = scratch.
// R = the lane's rows of this step, row = the row's number in the LANE (0: the row fed the lane's last token), also in a
// batched step, where the slot hs and the logits are named by the step's row.
// Fills n, v, id, lse, qlse, qv, mh, gerr, grsv (not stop: the caller's). ql (0: none) = the drafter's slot scores over
// the shard, when the row verifies a drawn draft: qlse / qv as sv_fill (the drafter's q is NOT masked: the drafts were
// drawn from it as it is).
//   a row without a mask (row >= nmask): n = 0, lse = qlse = -inf, mh = 0: nothing can be chosen from it
//   a sampling row: the best min(allowed, K31_SV_CAND) entries by (value, then the lower id), lse over the allowed
//     entries (-inf when none). With every bit set and K31_SV_CAND or more entries above -inf this is sv_fill's row:
//     the same candidates, the same lse to the bit (the masked entries add exp(-inf) = 0 to the same sum in the same order)
//   a greedy row (gs_sampling 0): n = 1 with the best allowed entry in the GPU's order (gs_key), or 0; lse = qlse = -inf (not used)
static inline void gs_fill(sv_step* hs, std::vector<float>& lv, std::vector<int>& order, int rank, const k31_sv_job* j,
                           const gs_rows* R, int row, const float* ql, int vocab_r = K31_VOCAB_R) {
    hs->n = 0; hs->lse = -INFINITY; hs->qlse = -INFINITY;
    hs->mh = 0; hs->gerr = R->err; hs->grsv = 0;      // written every step: the send buffer is reused
    if (row < 0 || row >= R->nmask) return;
    hs->mh = R->mh[row];
    const uint32_t* mw = &R->bits[(size_t)row * K31_GRAM_WORDS] + (size_t)rank * ((size_t)vocab_r / 32);
    if (order.size() < (size_t)vocab_r) order.resize((size_t)vocab_r);
    float* v = &lv[0]; int* o = &order[0];
    const int id0 = rank * vocab_r;
    if (!gs_sampling(j)) {      // greedy
        uint64_t best = 0; int bi = -1;
        for (int w = 0; w < vocab_r / 32; w++) {
            const uint32_t b = mw[w];
            for (int k = 0, i = w * 32; k < 32; k++, i++) {
                if (!(b >> k & 1)) { v[i] = -INFINITY; continue; }
                if (!(v[i] > -INFINITY)) continue;
                const uint64_t key = gs_key(v[i], id0 + i);
                if (key > best) { best = key; bi = i; }
            }
        }
        if (bi >= 0) { hs->v[0] = v[bi]; hs->id[0] = id0 + bi; hs->n = 1; }
        return;
    }
    const double T = j->temperature;
    int cnt = 0; double mx = -INFINITY;      // the allowed entries (ascending), their largest value
    for (int w = 0; w < vocab_r / 32; w++) {
        const uint32_t b = mw[w];
        const int i0 = w * 32;
        if (!b) { for (int i = i0; i < i0 + 32; i++) v[i] = -INFINITY; continue; }
        for (int k = 0, i = i0; k < 32; k++, i++) {
            if (!(b >> k & 1)) { v[i] = -INFINITY; continue; }
            if (v[i] > -INFINITY) { o[cnt++] = i; if (v[i] > mx) mx = v[i]; }
        }
    }
    if (cnt) {
        double s = 0; for (int k = 0; k < cnt; k++) s += exp((v[o[k]] - mx) / T);      // sv_shard_lse without its zero terms
        hs->lse = (float)(mx / T + log(s));
        const int n = cnt < K31_SV_CAND ? cnt : K31_SV_CAND;
        if (cnt > K31_SV_CAND) std::nth_element(o, o + K31_SV_CAND, o + cnt, [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
        for (int i = 0; i < n; i++) { hs->v[i] = v[o[i]]; hs->id[i] = id0 + o[i]; }
        hs->n = n;
    }
    if (ql) { hs->qlse = sv_shard_lse(ql, vocab_r, T); for (int i = 0; i < hs->n; i++) hs->qv[i] = ql[o[i]]; }
}

// sv_verify (host/specsamp.h) with one guard: a draft whose probability under the target is 0 is never accepted
// (sv_verify accepts it when the drafter's probability is 0 too: qd <= Pd with both 0). A draft that is not among the
// kept candidates (masked, or outside top_k / top_p / min_p) was already never accepted. Everything else is the same
// arithmetic with the same keys, so with Pd > 0 the two give the same token.
// d: the draft (drawn from q); 1: d accepted (*out = d); 0: *out = the residual draw. c must not be empty.
static inline int gs_verify(std::vector<sv_cand>& c, const k31_sv_job* j, int64_t pos, double logz, double qlogz, int32_t d, int32_t* out) {
    std::vector<double> p;
    const size_t keep = sv_kept(c, j, logz, p);
    const double T = j->temperature;
    double S = 0; for (size_t i = 0; i < keep; i++) S += p[i];
    if (!(S > 0)) { *out = sv_choose(c, j, pos, logz); return *out == d; }      // not expected (logz above every candidate); a kept candidate either way
    for (size_t i = 0; i < keep; i++) {
        if (c[i].id != d) continue;
        const double Pd = p[i] / S, qd = exp(c[i].q / T - qlogz);
        if (Pd > 0 && (qd <= Pd || sv_uniform(sv_salt(j->seed, SV_SALT_ACCEPT), pos, d) * qd < Pd)) { *out = d; return 1; }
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
    if (best < 0) {      // P <= q on the whole kept set: only rounding; a draw from P
        for (size_t i = 0; i < keep; i++) {
            const double sc = c[i].v / T - log(-log(sv_uniform(sr, pos, c[i].id)));
            if (sc > bs) { bs = sc; best = c[i].id; }
        }
    }
    *out = best;
    return 0;
}

static inline const sv_step* gs_row(const void* h_recv, size_t xb, int w, int row) {
    return (const sv_step*)((const char*)h_recv + (size_t)w * xb) + row;
}

// After the all-gather; the same result on every rank (a function of h_recv, the job and the drafts only). Rows
// b0 .. b0 + T - 1 of each rank's block (xb bytes a rank) are the lane's; pos0 = the lane's position before the step
// (row r's token gets the key position pos0 + r + 1, as today); d[0 .. nd - 1] the drafts (row r < nd verifies d[r]);
// drawn: they were drawn from the drafter's q (speculative sampling), else they are compared exactly (copy drafts,
// greedy drafts, greedy jobs: gs_sampling 0).
// Row by row, each check only when the row is reached, every rank's row looked at (IMPL.md 11.2 h for 1 and 2):
//   1. a rank's count outside 0 .. K31_SV_CAND, or gerr set on EVERY rank   -> GS_FAIL (the request itself: it repeats)
//   2. gerr set on some ranks only, or the ranks' mh not all equal          -> GS_RETRY (a difference between ranks)
//   3. sampling: log Z over the ranks not finite; greedy: no candidate   -> GS_FAIL (nothing allowed anywhere)
//   4. the token: gs_verify (drawn draft), sv_choose (other sampling rows), the largest gs_key (greedy)
//   5. a stop id of the job ends the run at this row; a rejected or differing draft ends it too
// A row no rank has a mask for (every mh 0, every n 0) fails at 3 when it is reached: nothing is ever chosen from it.
static inline void gs_accept(const void* h_recv, size_t xb, int world, int b0, int T, const k31_sv_job* j, int64_t pos0,
                             const int32_t* d, int nd, int drawn, gs_out* o) {
    o->m = 0; o->fail = 0; o->frow = -1;
    for (int r = 0; r < GS_ROWS; r++) o->c[r] = -1;
    const int sampling = gs_sampling(j);
    if (T > GS_ROWS) T = GS_ROWS;
    std::vector<sv_cand> cand;
    for (int r = 0; r < T; r++) {
        const int row = b0 + r;
        const sv_step* r0 = gs_row(h_recv, xb, 0, row);
        int nerr = 0, bad = 0, diff = 0;      // ranks with gerr; a count no gs_fill writes (it would take sv_gather out of the row); another mh
        for (int w = 0; w < world; w++) {
            const sv_step* rw = gs_row(h_recv, xb, w, row);
            nerr += rw->gerr != 0;
            bad |= rw->n < 0 || rw->n > K31_SV_CAND;
            diff |= rw->mh != r0->mh;
        }
        if (bad || nerr == world) { o->fail = GS_FAIL; o->frow = r; o->m = 0; return; }
        if (nerr || diff) { o->fail = GS_RETRY; o->frow = r; o->m = 0; return; }
        const int sv = sampling && drawn && r < nd;      // this row verifies a drawn draft
        int32_t t = -1; int acc = 0;
        if (sampling) {
            const double logz = sv_logz(h_recv, xb, world, row);
            if (std::isfinite(logz)) sv_gather(cand, h_recv, xb, world, row, sv); else cand.clear();
            if (cand.empty()) { o->fail = GS_FAIL; o->frow = r; o->m = 0; return; }
            if (sv) acc = gs_verify(cand, j, pos0 + r + 1, logz, sv_qlogz(h_recv, xb, world, row), d[r], &t);
            else t = sv_choose(cand, j, pos0 + r + 1, logz);      // key = the chosen token's position
        } else {
            uint64_t best = 0;
            for (int w = 0; w < world; w++) {
                const sv_step* rw = gs_row(h_recv, xb, w, row);
                for (int i = 0; i < rw->n; i++) {
                    if (!(rw->v[i] > -INFINITY)) continue;
                    const uint64_t key = gs_key(rw->v[i], rw->id[i]);
                    if (key > best) { best = key; t = rw->id[i]; }
                }
            }
            if (!best) { o->fail = GS_FAIL; o->frow = r; o->m = 0; return; }
        }
        o->c[r] = t; o->m = r;
        if (gs_is_stop(j, t)) break;                     // the job ends here: the rows behind are not looked at
        if (sv ? !acc : (r < nd && d[r] != t)) break;    // the draft was rejected / differs: the step ends with this row's token
    }
}

// After the emit loop: the n tokens it kept (c[0 .. n - 1]) go into the matcher. A stop id is never fed (the job ends
// there, nothing behind it is fed either), and nothing is fed once the grammar is complete. 0 ok; -1: no matcher, or
// it refused a token (it is dead from then on: this rank's rows of the next step carry gerr = 1). The answer differs
// between ranks: the caller may log it, nothing else.
static inline int gs_advance(gs_matcher* m, const k31_sv_job* j, const int32_t* c, int n) {
    if (!m) return -1;
    for (int i = 0; i < n; i++) {
        if (gs_is_stop(j, c[i])) break;
        if (m->stopped()) break;
        if (m->consume(c[i])) return -1;
    }
    return 0;
}
