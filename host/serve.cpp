// serve.cpp: the engine side of the OpenAI-compatible endpoint, see serve.h. Better C: POD structs, plain
// sockets, no exceptions; the design follows Expert Atlas's lockstep (one header + the prompt ids to every rank, every
// rank picks the same token, a stop word all-gathered each step).
#include <map>
#include "serve.h"
#include "fwd.h"
#include "comm.h"
#include "dspark.h"
#include "pool.h"
#include "pex.h"
#include "cores.h"
#include "bits.h"
#include "arq.h"
#include "s8_tier.h"

extern void s8_tier_2pass_draft_begin(int branch_cap_per_l);
extern void s8_tier_2pass_draft_end(void);
extern void s8_tier_2pass_verify_begin(void);
extern void s8_tier_2pass_verify_end(void);
extern const uint16_t* eng_xlive_wlog(const k31_engine* E);
extern void s8_tier_2pass_record_picks(const uint16_t* xl_log, int M_rows);
extern void s8_tier_2pass_record_picks_w(const uint16_t* xl_log, int M_rows, uint16_t w_add);
extern void s8_tier_2pass_record_picks_unc(const k31_model* m, const uint16_t* xl_log, const uint8_t* row_q4, int M_rows, const uint16_t* xl_wlog = 0);
extern void s8_tier_2pass_record_rows(const uint16_t* xl_log, const int32_t* rows, int n_rows);
extern void s8_tier_2pass_record_rows_w(const uint16_t* xl_log, const int32_t* rows, int n_rows, uint16_t w_add);
extern void s8_tier_2pass_record_rows_unc(const k31_model* m, const uint16_t* xl_log, const int32_t* rows, const uint8_t* row_q4, int n_rows, const uint16_t* xl_wlog = 0);
extern int  s8_tier_2pass_can_bypass_chunk(const k31_model* m);
extern int  s8_tier_2pass_can_bypass_copy_chunk(const k31_model* m);
extern void s8_tier_2pass_commit_bypass_chunk(k31_model* m);
extern int  s8_tier_2pass_check_unavailable_hit(k31_model* m, const uint16_t* xl_log, int M_rows, int* out_first_bad_row);
extern int  s8_tier_2pass_stage_verify_misses(k31_model* m, cudaStream_t stream, int* out_nx2_prom);
extern int  s8_tier_2pass_promote_batch(k31_model* m, cudaStream_t stream, int* out_nx2_prom, int* out_narq_prom, double* out_ms);
extern int  s8_tier_2pass_restore_all(k31_model* m, cudaStream_t stream);
extern int  s8_tier_2pass_enter_job(k31_model* m, cudaStream_t stream);
extern int  s8_tier_2pass_is_active(void);
extern int  s8_tier_2pass_poll_pfc_ready(k31_model* m);
extern int  s8_tier_2pass_install_ready_pfc(k31_model* m, cudaStream_t stream, int at_chunk_start);
extern int  s8_tier_2pass_prefetch_step(k31_model* m, int max_new_ops);
extern int  s8_tier_2pass_prefetch_from_prefill(k31_model* m, const uint16_t* xl_log, int last_seg_M, int max_new_ops);
extern void s8_tier_2pass_set_overlap(int on);
extern void s8_tier_2pass_pfc_stats(uint64_t* out_hits, uint64_t* out_misses, uint64_t* out_waves);
extern void s8_tier_2pass_pfc_clear(k31_model* m);
extern int  arq_2pass_collect_panel_deltas(const k31_model* m, int force_reset, uint32_t* out_items, int max_items);
extern "C" int eng_forward_async_begin(k31_engine* E, const int32_t* ids, const int32_t* parents, int M, BF16* final_h, int32_t* next,
                                       double* out_tw0, double* out_tw1);
extern "C" int eng_forward_async_finish(k31_engine* E, int M, int32_t* next, double tw0, double tw1);
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <vector>
#include <algorithm>

static double sv_now() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

// ---------------------------------------------------------------------------------------------- sockets
static int sv_send(int fd, const void* p, size_t n) {
    const char* c = (const char*)p;
    while (n) { ssize_t k = send(fd, c, n, MSG_NOSIGNAL); if (k < 0 && errno == EINTR) continue; if (k <= 0) return -1; c += k; n -= (size_t)k; }
    return 0;
}
static int sv_recv(int fd, void* p, size_t n) {
    char* c = (char*)p;
    while (n) { ssize_t k = recv(fd, c, n, 0); if (k < 0 && errno == EINTR) continue; if (k <= 0) return -1; c += k; n -= (size_t)k; }
    return 0;
}
static int sv_listen(const char* ip, int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, ip, &a.sin_addr) != 1 || bind(fd, (struct sockaddr*)&a, sizeof a) || listen(fd, 16)) { close(fd); return -1; }
    return fd;
}
static void sv_nodelay(int fd) { int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); }
static int sv_connect(const char* ip, int port, double timeout_s) {
    const double t0 = sv_now();
    while (sv_now() - t0 < timeout_s) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, ip, &a.sin_addr);
        if (connect(fd, (struct sockaddr*)&a, sizeof a) == 0) { sv_nodelay(fd); return fd; }
        close(fd); usleep(200 * 1000);
    }
    return -1;
}
static int sv_event(int fd, uint32_t type, int a, int b, double t, int job_id = 0, int lane = -1) {
    if (fd < 0) return -1;
    k31_sv_ev e; memset(&e, 0, sizeof e); e.magic = K31_SV_MAGIC; e.type = type; e.a = a; e.b = b; e.t = t; e.job_id = job_id; e.lane = lane;
    return sv_send(fd, &e, sizeof e);
}
// the last word to the front before the engine goes: no more from this side, then what the front still sent is read and
// dropped (1 s at most). A socket closed with unread bytes sends a reset, and the front may then lose the events
// that were on their way (seen with the stand-in engine).
static void sv_farewell(int fd) {
    if (fd < 0) return;
    shutdown(fd, SHUT_WR);
    char buf[4096];
    const double t0 = sv_now();
    while (sv_now() - t0 < 1.0) {
        struct pollfd p = {fd, POLLIN, 0};
        if (poll(&p, 1, 100) <= 0) continue;
        if (recv(fd, buf, sizeof buf, 0) <= 0) break;
    }
}
// ---------------------------------------------------------------------------------------------- sampling
// The same on every rank: the gathered candidates arrive in the same order everywhere and the arithmetic is the
// same code on the same CPU type. Keyed draw = splitmix64 of (seed, position, token id) -> Gumbel; the argmax of
// logit / T + Gumbel over the kept candidates is a draw from their renormalized distribution.
// sv_choose / sv_verify (speculative sampling): specsamp.h.
#include "specsamp.h"
#include "copyd.h"
// the step's all-gathered row (sv_step, now with the mask hash and
// the error word of a lane whose job has a grammar) and the helpers that fill and read it are in svstep.h, moved from
// here as they were; gramstep.h is what a decode step does for such a lane (gs_masks, gs_fill, gs_accept, gs_advance).
// Both are host only and tested under g++ alone (tests/host/gramstep_test.cpp), gram.h is the library behind them
#include "svstep.h"
#include "gramstep.h"
static_assert((int)GS_RETRY == (int)K31_SV_R_GRAM_RETRY && (int)GS_FAIL == (int)K31_SV_R_GRAM_FAIL, "the DONE reasons of a failed grammar step (serve.h, gramstep.h)");

// ---------------------------------------------------------------------------------------------- XTML mask (tool-less replies)
// Kimi K3.1's 163,840 vocabulary places all ordinary BPE text tokens at 0 .. 163583 and all 256 special tokens at
// 163584 .. 163839 ([EOS]=163585, <|end_of_msg|>=163586, <|open|>=163587, <|close|>=163588, <|sep|>=163589).
// On a tool-less assistant reply (K31_SV_F_NO_TOOLS, without an llguidance grammar), enforcing the XTML state transitions
// directly on the special-token logits (hk_mask_special) guarantees with zero runtime overhead that:
//   - an empty <|open|>response<|sep|><|close|>response<|sep|> never occurs (at least one non-whitespace token is emitted,
//     bounded at 4 leading whitespace tokens);
//   - <|open|> (e.g. <|open|>tools / <|open|>call / <|open|>argument) can never be sampled inside think, response, or close.
enum {
    SV_XT_OFF           = 0,
    SV_XT_THINK         = 1,   // inside <|open|>think<|sep|> ...
    SV_XT_THINK_CL_NAME = 2,   // after <|close|> of think
    SV_XT_THINK_CL_SEP  = 3,   // after <|close|>think, waiting for <|sep|>
    SV_XT_WAIT_RESP_OP  = 4,   // after <|close|>think<|sep|>, waiting for <|open|>
    SV_XT_RESP_OP_NAME  = 5,   // after <|open|> of response
    SV_XT_RESP_OP_SEP   = 6,   // after <|open|>response, waiting for <|sep|>
    SV_XT_RESP_EMPTY0   = 7,   // inside <|open|>response<|sep|>, 0 leading whitespace tokens, no content yet
    SV_XT_RESP_EMPTY3   = 10,  // ... up to 3 leading whitespace tokens
    SV_XT_RESP_BODY     = 11,  // inside <|open|>response<|sep|>, content emitted, waiting for <|close|>
    SV_XT_RESP_CLOSING  = 12   // after <|close|> of response through <|close|>message<|sep|><|end_of_msg|>
};

static const int32_t SV_WS_TOKS[285] = {
    197, 198, 199, 200, 201, 216, 217, 218, 219, 220, 256, 257, 274, 282, 337, 353,
    382, 427, 462, 530, 535, 702, 842, 1086, 1140, 1217, 1420, 1659, 1747, 1954, 2298, 2464,
    2836, 3365, 3536, 3755, 3898, 4170, 4516, 4521, 4527, 4624, 4698, 5273, 5406, 5417, 5427, 5715,
    6850, 7304, 7591, 7759, 7847, 7939, 8058, 8303, 8440, 9132, 9759, 9969, 10497, 11539, 11618, 11909,
    12041, 12356, 13099, 13435, 13915, 14224, 14698, 15374, 15385, 15403, 15737, 17355, 17558, 17579, 17745, 17851,
    17914, 18089, 18779, 19578, 19640, 20157, 20282, 20852, 21036, 21479, 22407, 22478, 22625, 22677, 23118, 23286,
    23839, 24480, 24745, 24885, 25456, 25552, 25795, 25819, 26752, 27003, 27078, 28160, 28227, 28925, 29164, 29780,
    30060, 30080, 30135, 30257, 32173, 32255, 32315, 33880, 34849, 35335, 35552, 35745, 36062, 36257, 37510, 37880,
    38419, 38459, 38973, 39523, 40024, 40236, 40257, 42397, 42877, 43708, 43798, 44697, 44767, 44949, 47498, 47585,
    47726, 47780, 47864, 48652, 49456, 50400, 50556, 50946, 51464, 52103, 52384, 52690, 53078, 53940, 54447, 55019,
    55101, 55320, 55565, 55910, 56244, 56426, 56839, 57299, 59358, 59930, 60761, 61057, 62245, 62923, 63052, 63548,
    63666, 64731, 64816, 65762, 66225, 67667, 67962, 70807, 71396, 72300, 74017, 75831, 76195, 76255, 76357, 76922,
    77133, 77234, 77406, 77581, 77829, 78703, 78881, 79623, 81575, 82455, 83660, 83714, 83896, 84501, 84798, 84860,
    85035, 86521, 86652, 89468, 90952, 90961, 91258, 91394, 93273, 93295, 93351, 93599, 94993, 96176, 96717, 96799,
    97837, 99000, 99103, 102609, 103136, 104245, 104319, 104877, 107717, 107791, 111079, 111605, 112453, 112695, 113179, 114112,
    114204, 118951, 119114, 119664, 119911, 121482, 122276, 123598, 124447, 124987, 126855, 126873, 127926, 129051, 129305, 129737,
    130938, 131059, 131698, 132426, 132806, 133200, 134239, 134807, 136078, 136095, 137506, 138804, 139687, 141369, 141417, 141545,
    142458, 142482, 143304, 148521, 150190, 154722, 155632, 156475, 158155, 160406, 160994, 161415, 163546
};

static inline int sv_is_ws_tok(int32_t id) {
    return std::binary_search(SV_WS_TOKS, SV_WS_TOKS + 285, id) ? 1 : 0;
}

static inline uint8_t sv_xtml_mask(uint8_t st) {
    if (st == SV_XT_OFF) return 0;
    if (st == SV_XT_THINK || st == SV_XT_RESP_BODY) return 2;                       // <|close|> only
    if (st == SV_XT_THINK_CL_SEP || st == SV_XT_RESP_OP_SEP) return 3;              // <|sep|> only
    if (st == SV_XT_WAIT_RESP_OP) return 4;                                         // <|open|> only
    if (st == SV_XT_RESP_CLOSING) return 5;                                         // closing tags & end token (no <|open|>)
    return 1;                                                                       // ordinary BPE tokens only (no specials)
}

static inline uint8_t sv_xtml_next(uint8_t st, int32_t tok) {
    switch (st) {
        case SV_XT_OFF:           return SV_XT_OFF;
        case SV_XT_THINK:         return tok == 163588 ? SV_XT_THINK_CL_NAME : SV_XT_THINK;
        case SV_XT_THINK_CL_NAME: return (tok >= 0 && tok < 163584) ? SV_XT_THINK_CL_SEP : SV_XT_THINK_CL_NAME;
        case SV_XT_THINK_CL_SEP:  return tok == 163589 ? SV_XT_WAIT_RESP_OP : SV_XT_THINK_CL_SEP;
        case SV_XT_WAIT_RESP_OP:  return tok == 163587 ? SV_XT_RESP_OP_NAME : SV_XT_WAIT_RESP_OP;
        case SV_XT_RESP_OP_NAME:  return (tok >= 0 && tok < 163584) ? SV_XT_RESP_OP_SEP : SV_XT_RESP_OP_NAME;
        case SV_XT_RESP_OP_SEP:   return tok == 163589 ? SV_XT_RESP_EMPTY0 : SV_XT_RESP_OP_SEP;
        case SV_XT_RESP_BODY:     return tok == 163588 ? SV_XT_RESP_CLOSING : SV_XT_RESP_BODY;
        case SV_XT_RESP_CLOSING:  return SV_XT_RESP_CLOSING;
        default:
            if (st >= SV_XT_RESP_EMPTY0 && st <= SV_XT_RESP_EMPTY3) {
                if (tok >= 0 && tok < 163584) {
                    if (!sv_is_ws_tok(tok)) return SV_XT_RESP_BODY;
                    return st < SV_XT_RESP_EMPTY3 ? (uint8_t)(st + 1) : SV_XT_RESP_BODY;
                }
            }
            return st;
    }
}

static uint8_t sv_xtml_init(const std::vector<int32_t>& ids) {
    const int n = (int)ids.size();
    int m0 = n - 1;
    while (m0 >= 0 && ids[(size_t)m0] != 163586) m0--;
    if (m0 + 3 >= n || ids[(size_t)(m0 + 1)] != 163587 || ids[(size_t)(m0 + 2)] != 2778) return SV_XT_OFF;
    int p = m0 + 3;
    while (p < n && ids[(size_t)p] != 163589) p++;
    if (p + 3 >= n || ids[(size_t)(p + 1)] != 163587 || ids[(size_t)(p + 3)] != 163589) return SV_XT_OFF;
    uint8_t st = SV_XT_OFF;
    if (ids[(size_t)(p + 2)] == 12092) st = SV_XT_RESP_EMPTY0;      // <|open|>response<|sep|>
    else if (ids[(size_t)(p + 2)] == 39964) st = SV_XT_THINK;       // <|open|>think<|sep|>
    else return SV_XT_OFF;
    for (int k = p + 4; k < n; k++) st = sv_xtml_next(st, ids[(size_t)k]);
    return st;
}

static inline void sv_stage_xmask(k31_engine* E, uint8_t xst0, const int32_t* toks, const int32_t* parents, int T) {
    if (!xst0 || T <= 0 || T > 16) return;
    uint8_t st[16], xm[16];
    st[0] = xst0;
    xm[0] = sv_xtml_mask(st[0]);
    for (int r = 1; r < T; r++) {
        const int p = parents ? parents[r] : (r - 1);
        const uint8_t pst = (p >= 0 && p < r) ? st[p] : st[r - 1];
        st[r] = sv_xtml_next(pst, toks[r]);
        xm[r] = sv_xtml_mask(st[r]);
    }
    eng_set_xmask(E, xm, T);
}

// ---------------------------------------------------------------------------------------------- the loop
typedef struct {                 // the pool plan as sent (host/pool.h pool_plan), then ntbl table entries after the ids
    int32_t action, slot, start, load, save_live, save_live_pos, ncopy, copy_src[2], copy_dst[2], dense, nsave, save_pos[4], save_buf[4], ntbl, nfree_words;
} sv_pw;
typedef struct { k31_sv_job job; int32_t mode, start, gram_bytes, n_vis_imgs, vis_patches; sv_pw pw; } sv_bc;
enum { SV_COLD = 0, SV_SNAP = 1, SV_LIVE = 2 };
// the work items rank 0 sends to every rank (every rank runs the same items in the same order)
enum { SV_W_ADMIT = 1, SV_W_PREFILL = 2, SV_W_DECODE = 3, SV_W_END = 4, SV_W_SHUTDOWN = 5, SV_W_DECODE_MB = 6, SV_W_SWAP = 7,
       SV_W_BITS = 8, SV_W_BITS_COMMIT = 9,        // BITS: a = the int32s that follow, b = the front's id; BITS_COMMIT: a = the batch      // DECODE_MB: a = the lane mask; SWAP: a = the int32s that follow, b = the front's id
       SV_W_GRAM = 10 };                           // GRAM: a = the bytes of the vocabulary table that follows, b = the front's id
typedef struct { uint32_t magic, type; int32_t lane, a, b, c; } sv_w;          // PREFILL: rows [a, b); END: a = park buffer
enum { SV_L_FREE = 0, SV_L_PREFILL = 1, SV_L_DECODE = 2, SV_L_DONE = 3 };
static_assert(sizeof(k31_sv_job) == 120 && sizeof(k31_sv_ev) == 32, "the wire (tools/k31_openai.py JOB / EV)");
typedef struct { int32_t ok, version; uint64_t hash; } sv_gv;      // what the ranks compare after a vocabulary table
static_assert(sizeof(sv_gv) == 16 && sizeof(k31_sv_graminfo) == 32, "the vocabulary table's exchange; the wire (GRAMINFO)");

struct sv_lane {
    int phase;                   // SV_L_*
    k31_sv_job job;
    int mode, start, n;          // the admission (non-pool reuse mode), the resume row, the prompt length
    sv_pw pw;
    std::vector<int32_t> ids;    // the prompt (every rank)
    std::vector<int> tbl;        // its pool table
    std::vector<uint64_t> free_bmap; // ref==0 free physical pages bitmap at admission
    int from, sk;                // prefill: the next row, the next save point
    int from0;                   // the prefill's first row (it has begun once from > from0)
    void *sb, *db;               // its parked state (KDA + drafter)
    int parked, ppos, pctx;      // parked: the state is in sb / db at ppos (drafter context pctx)
    int32_t y; int gen, reason, cancel;
    long steps, drafted, accepted, mbsteps, tree_steps, tree_rescues, tree_rescue_toks; double draft_s, t0, t1;
    k31_dsp_tree_gate tgate;
    int mbset;                   // the lane's buffers and table are set for batched decode (eng_mb_lane) for this job
    // copy drafts: the known tokens (the whole prompt, which rank 0 then sends every rank, and
    // every kept token: every rank knows a step's tokens) and their gram tables (host/copyd.h); the job's copy steps and
    // the drafts they kept
    std::vector<int32_t> seq; copyd cp; long copy_steps, copy_kept;
    // a job with a grammar (job.flags bit 3), on every rank: the bytes as the front sent
    // them (k31_sv_gram + the text; kept with the job like the ids), this rank's matcher (0: no grammar started here,
    // this rank's rows then carry the error word), may drafts be used (the blob's flags bit 0: job data), this rank's
    // masks of the lane's rows in the running step (kept between the steps: no allocation a step), and for the job's
    // line the host seconds the grammar took here (masks, fill, accept, advance) over grows rows
    std::vector<char> gblob; gram_m* gm; int gdrafts; gs_rows gR; double gt[4]; long grows;
    uint8_t xst;                 // tool-less XTML state (SV_XT_*; 0 = off)
    // rank 0
    std::vector<int32_t> fed;
    pool_plan plan;
    uint64_t order;              // admission order (the prefill queue is first come first served)
    int eval_dump;               // rank 0: 1=prefill eval_hid, 2=decode-chunked asst (with skip), 3=decode-chunked asst (no skip)
    std::vector<uint8_t> eval_asst; // rank 0: [n-1] 1 if position t predicts an XTML assistant token
    // TP4 2-pass self-speculative arena telemetry
    long tp2_chunks, tp2_drafted, tp2_accepted, tp2_x2_prom, tp2_arq_prom, tp2_retries;
    long tp2_tree_chunks, tp2_rescues, tp2_rescue_toks, tp2_skip_cands, tp2_skip_chunks, tp2_skip_toks;
    long tp2_pfc_hits, tp2_pfc_misses, tp2_pfc_waves;
    long tp2_p1_steps, tp2_p1_gen, tp2_p2_steps;
    int  tp2_split_backoff;
    double tp2_draft_s, tp2_prom_s, tp2_ver_s;
    // Vision (MoonViT + PatchMergerV2) per-lane uncached visual spans & embeddings (freed on SV_L_PREFILL -> SV_L_DECODE)
    std::vector<k31_sv_vis_img> vis_imgs;
    std::vector<uint16_t> vis_patches;
    BF16* d_vis;
    std::vector<k31_vis_span> vis_spans;
};
static size_t sv_common(const std::vector<int32_t>& a, const int32_t* b, size_t nb) {
    size_t k = 0; while (k < a.size() && k < nb && a[k] == b[k]) k++;
    return k;
}

static void sv_build_xtml_asst_mask(const std::vector<int32_t>& ids, std::vector<uint8_t>* out_pos) {
    const int N = (int)ids.size();
    if (N <= 1) { out_pos->clear(); return; }
    out_pos->assign((size_t)(N - 1), 0u);
    const int32_t OPEN = 163587, SEP = 163589, EOM = 163586;
    const int32_t TOK_MSG = 2778, TOK_ROLE = 6244, TOK_EQQ = 878, TOK_ASST = 69702;
    std::vector<uint8_t> is_asst_tok((size_t)N, 0u);

    int pre_msg_asst = 0;
    int j = 0;
    while (j < N) {
        if (ids[(size_t)j] == EOM) break;
        if (ids[(size_t)j] == OPEN) {
            int k = j + 1;
            const int lim = (N < j + 24) ? N : (j + 24);
            while (k < lim && ids[(size_t)k] != SEP) k++;
            if (k < lim && ids[(size_t)k] == SEP && j + 1 < k) {
                const int32_t t1 = ids[(size_t)(j + 1)];
                if (t1 == TOK_MSG) break;
                if (t1 == 39964 || t1 == 12092 || t1 == 25385 || t1 == 10257 || t1 == 20960) pre_msg_asst = 1;
            }
        }
        j++;
    }
    int in_asst = (j > 0 && pre_msg_asst) ? 1 : 0;
    int i = 0;
    while (i < N) {
        const int32_t tid = ids[(size_t)i];
        if (tid == OPEN) {
            int k = i + 1;
            const int lim = (N < i + 24) ? N : (i + 24);
            while (k < lim && ids[(size_t)k] != SEP) k++;
            if (k < lim && ids[(size_t)k] == SEP && i + 1 < k && ids[(size_t)(i + 1)] == TOK_MSG) {
                int role_asst = 0;
                for (int p = i + 2; p + 2 < k; p++) {
                    if (ids[(size_t)p] == TOK_ROLE && ids[(size_t)(p + 1)] == TOK_EQQ && ids[(size_t)(p + 2)] == TOK_ASST) {
                        role_asst = 1;
                        break;
                    }
                }
                in_asst = role_asst;
                for (int p = i; p <= k; p++) is_asst_tok[(size_t)p] = 0u;
                i = k + 1;
                continue;
            }
        }
        if (in_asst) is_asst_tok[(size_t)i] = 1u;
        if (tid == EOM) in_asst = 0;
        i++;
    }
    for (int t = 0; t < N - 1; t++) (*out_pos)[(size_t)t] = is_asst_tok[(size_t)(t + 1)];
}

struct tp2_row_top3 { int32_t id[3]; float v[3]; };
struct tp2_top3_pkt { int32_t stop, nrows; tp2_row_top3 row[K31_SV_TMAX]; };

__device__ __forceinline__ float sv_bf16_to_f32_dev(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__global__ void sv_k_fill_shard_top3(const uint16_t* __restrict__ logits, int vr, int rank,
                                     int32_t stop_flag, int32_t nrows, tp2_top3_pkt* __restrict__ out_pkt) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (r == 0 && tid == 0) {
        out_pkt->stop = stop_flag;
        out_pkt->nrows = nrows;
    }
    if (r >= nrows) return;

    const uint16_t* __restrict__ hl = logits + (size_t)r * (size_t)vr;
    uint64_t k0 = 0, k1 = 0, k2 = 0;
    uint16_t h0 = 0xFF80u, h1 = 0xFF80u, h2 = 0xFF80u;

    for (int i = tid; i < vr; i += 256) {
        const uint16_t h = hl[i];
        if ((h & 0x7FFFu) > 0x7F80u) continue; // skip NaN
        const int32_t skey = (h & 0x8000u) ? -(int32_t)(h & 0x7FFFu) : (int32_t)h;
        const uint64_t ord = (uint64_t)(uint32_t)(skey + 0x10000);
        const uint64_t pk  = (ord << 20) | (uint64_t)(0xFFFFFu - (uint32_t)i);
        if (pk > k2) {
            if (pk > k0) {
                k2 = k1; h2 = h1;
                k1 = k0; h1 = h0;
                k0 = pk; h0 = h;
            } else if (pk > k1) {
                k2 = k1; h2 = h1;
                k1 = pk; h1 = h;
            } else {
                k2 = pk; h2 = h;
            }
        }
    }

    __shared__ uint64_t s_k[256 * 3];
    __shared__ uint16_t s_h[256 * 3];
    s_k[tid * 3 + 0] = k0; s_h[tid * 3 + 0] = h0;
    s_k[tid * 3 + 1] = k1; s_h[tid * 3 + 1] = h1;
    s_k[tid * 3 + 2] = k2; s_h[tid * 3 + 2] = h2;
    __syncthreads();

    if (tid < 32) {
        uint64_t wk0 = 0, wk1 = 0, wk2 = 0;
        uint16_t wh0 = 0xFF80u, wh1 = 0xFF80u, wh2 = 0xFF80u;
        for (int src = tid; src < 256; src += 32) {
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                const uint64_t pk = s_k[src * 3 + c];
                const uint16_t hh = s_h[src * 3 + c];
                if (pk > wk2) {
                    if (pk > wk0) {
                        wk2 = wk1; wh2 = wh1;
                        wk1 = wk0; wh1 = wh0;
                        wk0 = pk;  wh0 = hh;
                    } else if (pk > wk1) {
                        wk2 = wk1; wh2 = wh1;
                        wk1 = pk;  wh1 = hh;
                    } else {
                        wk2 = pk;  wh2 = hh;
                    }
                }
            }
        }
        s_k[tid * 3 + 0] = wk0; s_h[tid * 3 + 0] = wh0;
        s_k[tid * 3 + 1] = wk1; s_h[tid * 3 + 1] = wh1;
        s_k[tid * 3 + 2] = wk2; s_h[tid * 3 + 2] = wh2;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t fk0 = 0, fk1 = 0, fk2 = 0;
        uint16_t fh0 = 0xFF80u, fh1 = 0xFF80u, fh2 = 0xFF80u;
        for (int src = 0; src < 32; src++) {
            #pragma unroll
            for (int c = 0; c < 3; c++) {
                const uint64_t pk = s_k[src * 3 + c];
                const uint16_t hh = s_h[src * 3 + c];
                if (pk > fk2) {
                    if (pk > fk0) {
                        fk2 = fk1; fh2 = fh1;
                        fk1 = fk0; fh1 = fh0;
                        fk0 = pk;  fh0 = hh;
                    } else if (pk > fk1) {
                        fk2 = fk1; fh2 = fh1;
                        fk1 = pk;  fh1 = hh;
                    } else {
                        fk2 = pk;  fh2 = hh;
                    }
                }
            }
        }
        const int base_id = rank * vr;
        const int i0 = fk0 ? (int)(0xFFFFFu - (uint32_t)(fk0 & 0xFFFFFu)) : 0;
        const int i1 = fk1 ? (int)(0xFFFFFu - (uint32_t)(fk1 & 0xFFFFFu)) : 0;
        const int i2 = fk2 ? (int)(0xFFFFFu - (uint32_t)(fk2 & 0xFFFFFu)) : 0;
        out_pkt->row[r].id[0] = base_id + i0; out_pkt->row[r].v[0] = sv_bf16_to_f32_dev(fh0);
        out_pkt->row[r].id[1] = base_id + i1; out_pkt->row[r].v[1] = sv_bf16_to_f32_dev(fh1);
        out_pkt->row[r].id[2] = base_id + i2; out_pkt->row[r].v[2] = sv_bf16_to_f32_dev(fh2);
    }
}

extern "C" void dsp_set_gpu_qlog(k31_dsp* D, int on);
extern "C" const float* dsp_qlog_dev(const k31_dsp* D);
extern "C" const float* dsp_tree_qlog_dev(const k31_dsp* D, int qslot);

__device__ __forceinline__ uint16_t sv_bf16_ord_key(uint16_t h, float* out_f) {
    if ((h & 0x7FFFu) > 0x7F80u) {
        *out_f = -INFINITY;
        return 0x007Fu;
    }
    if (h == 0x8000u) h = 0x0000u;
    *out_f = sv_bf16_to_f32_dev(h);
    return (h & 0x8000u) ? (uint16_t)(~h) : (uint16_t)(h | 0x8000u);
}

__global__ void sv_k_fill_sampling(const uint16_t* __restrict__ logits, int vr, int rank, double temp,
                                   int32_t stop_row0, int32_t nrows,
                                   const float* __restrict__ qlog_base, int32_t qlog_mode, int32_t qlog_lim,
                                   uint64_t qslot_pack0, uint64_t qslot_pack1,
                                   sv_step* __restrict__ out_rows) {
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (r >= nrows) return;

    sv_step* hs = out_rows + r;
    if (tid == 0) {
        hs->stop = (r == 0) ? stop_row0 : 0;
        hs->n = K31_SV_CAND;
        hs->mh = 0;
        hs->gerr = 0;
        hs->grsv = 0;
    }

    const uint16_t* __restrict__ hl = logits + (size_t)r * (size_t)vr;
    const float* __restrict__ ql = 0;
    if (qlog_mode == 1) {
        if (r < qlog_lim && qlog_base) ql = qlog_base + (size_t)r * (size_t)vr;
    } else if (qlog_mode == 2) {
        const uint64_t qw = (r < 8) ? qslot_pack0 : qslot_pack1;
        const int qsl = (int)(int8_t)((qw >> ((r & 7) * 8)) & 0xFFu);
        if (qsl >= 0 && qlog_base) ql = qlog_base + (size_t)qsl * (size_t)vr;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ double   s_d[256];
    __shared__ uint64_t s_win[256];
    __shared__ uint32_t s_sc[8];
    __shared__ double   s_row_max;

    s_hist[tid] = 0u;
    __syncthreads();
    double tmax = -INFINITY;
    for (int i = tid; i < vr; i += 256) {
        float f;
        const uint16_t ok = sv_bf16_ord_key(hl[i], &f);
        if ((double)f > tmax) tmax = (double)f;
        atomicAdd(&s_hist[ok >> 8], 1u);
    }
    s_d[tid] = tmax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && s_d[tid + st] > s_d[tid]) s_d[tid] = s_d[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        s_row_max = s_d[0];
        uint32_t acc = 0u, thi = 0u, pacc = 0u;
        for (int b = 255; b >= 0; b--) {
            const uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)K31_SV_CAND) { thi = (uint32_t)b; pacc = acc; break; }
            acc += c;
        }
        s_sc[0] = thi;
        s_sc[1] = pacc;
    }
    __syncthreads();

    const uint32_t thi = s_sc[0];
    const double rmax = s_row_max;
    const double inv_T = 1.0 / temp;
    s_hist[tid] = 0u;
    __syncthreads();
    double tsum = 0.0;
    for (int i = tid; i < vr; i += 256) {
        float f;
        const uint16_t ok = sv_bf16_ord_key(hl[i], &f);
        if (rmax > -INFINITY && f > -INFINITY) tsum += exp(((double)f - rmax) * inv_T);
        if ((uint32_t)(ok >> 8) == thi) atomicAdd(&s_hist[ok & 0xFFu], 1u);
    }
    s_d[tid] = tsum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_d[tid] += s_d[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        hs->lse = (rmax > -INFINITY && s_d[0] > 0.0) ? (float)(rmax * inv_T + log(s_d[0])) : -INFINITY;
        uint32_t acc = s_sc[1], tlo = 0u, gtc = acc;
        for (int b = 255; b >= 0; b--) {
            const uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)K31_SV_CAND) { tlo = (uint32_t)b; gtc = acc; break; }
            acc += c;
        }
        s_sc[2] = (thi << 8) | tlo;
        s_sc[3] = gtc;
        s_sc[4] = (uint32_t)K31_SV_CAND - gtc;
        s_sc[5] = 0u;
        s_sc[6] = 0u;
    }
    __syncthreads();

    const uint16_t thresh_ok = (uint16_t)s_sc[2];
    const uint32_t gt_base   = s_sc[3];
    const uint32_t need_eq   = s_sc[4];
    for (int base = 0; base < vr; base += 256) {
        const int i = base + tid;
        uint16_t ok = 0u;
        int is_gt = 0, is_eq = 0;
        if (i < vr) {
            float f;
            ok = sv_bf16_ord_key(hl[i], &f);
            is_gt = (ok > thresh_ok);
            is_eq = (ok == thresh_ok);
        }
        if (is_gt) {
            const uint32_t pos = atomicAdd(&s_sc[5], 1u);
            if (pos < (uint32_t)K31_SV_CAND) {
                s_win[pos] = ((uint64_t)ok << 32) | (uint64_t)(0xFFFFFFFFu - (uint32_t)i);
            }
        }
        if (__syncthreads_or(is_eq && s_sc[6] < need_eq)) {
            s_hist[tid] = is_eq ? (uint32_t)(i + 1) : 0u;
            __syncthreads();
            if (tid == 0) {
                uint32_t ceq = s_sc[6];
                for (int t = 0; t < 256 && ceq < need_eq; t++) {
                    const uint32_t ip1 = s_hist[t];
                    if (ip1) {
                        s_win[gt_base + ceq] = ((uint64_t)thresh_ok << 32) | (uint64_t)(0xFFFFFFFFu - (ip1 - 1u));
                        ceq++;
                    }
                }
                s_sc[6] = ceq;
            }
            __syncthreads();
        }
    }
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const uint64_t a = s_win[tid], b = s_win[ixj];
                if ((desc && a < b) || (!desc && a > b)) {
                    s_win[tid] = b;
                    s_win[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    const int win_idx = (int)(0xFFFFFFFFu - (uint32_t)(s_win[tid] & 0xFFFFFFFFull));
    float win_f;
    (void)sv_bf16_ord_key(hl[win_idx], &win_f);
    hs->v[tid]  = win_f;
    hs->id[tid] = rank * vr + win_idx;
    hs->qv[tid] = ql ? ql[win_idx] : 0.0f;

    if (ql) {
        double qmax = -INFINITY;
        for (int i = tid; i < vr; i += 256) {
            const double qv = (double)ql[i];
            if (qv > qmax) qmax = qv;
        }
        s_d[tid] = qmax;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st && s_d[tid + st] > s_d[tid]) s_d[tid] = s_d[tid + st];
            __syncthreads();
        }
        if (tid == 0) s_row_max = s_d[0];
        __syncthreads();
        const double qm = s_row_max;
        double qsum = 0.0;
        if (qm > -INFINITY) {
            for (int i = tid; i < vr; i += 256) {
                qsum += exp(((double)ql[i] - qm) * inv_T);
            }
        }
        s_d[tid] = qsum;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) s_d[tid] += s_d[tid + st];
            __syncthreads();
        }
        if (tid == 0) {
            hs->qlse = (qm > -INFINITY && s_d[0] > 0.0) ? (float)(qm * inv_T + log(s_d[0])) : -INFINITY;
        }
    } else if (tid == 0) {
        hs->qlse = -INFINITY;
    }
}

int k31_serve(k31_engine* E, k31_comm* comm, int rank, int world, const char* master, int port, int sport, k31_dsp* D, int tmax,
              int adapt, k31_vision* V, const char* vis_path) {
    const int cport = port + 41;
    int front_lfd = -1, ctl_lfd = -1;
    std::vector<int> ctl(world, -1);           // rank 0: a socket to each rank; rank r: ctl[0] to rank 0
    if (rank == 0) {
        if ((ctl_lfd = sv_listen("0.0.0.0", cport)) < 0) { fprintf(stderr, "[serve] cannot listen on control port %d\n", cport); return 1; }
        for (int i = 1; i < world; i++) {
            int fd = accept(ctl_lfd, 0, 0);
            int32_t r = -1;
            if (fd < 0 || sv_recv(fd, &r, 4) || r < 1 || r >= world || ctl[r] >= 0) { fprintf(stderr, "[serve] bad control connection\n"); return 1; }
            sv_nodelay(fd); ctl[r] = fd;
        }
        if ((front_lfd = sv_listen("127.0.0.1", sport)) < 0) { fprintf(stderr, "[serve] cannot listen on 127.0.0.1:%d\n", sport); return 1; }
    } else {
        int fd = sv_connect(master, cport, 120);
        int32_t r = rank;
        if (fd < 0 || sv_send(fd, &r, 4)) { fprintf(stderr, "[rank %d] serve: no control connection to %s:%d\n", rank, master, cport); return 1; }
        ctl[0] = fd;
    }
    // every rank: the snapshot buffer and the step exchange buffers
    const size_t stb = eng_state_bytes(E), dsb = D ? dsp_state_bytes(D) : 0;
    const int VR = E->m->vocab_r > 0 ? E->m->vocab_r : K31_VOCAB_R;      // TP8: 20480, TP4: 40960
    const int TX = 16;      // rows a step: DSpark's 8, a batched step's 16
    void *snap = 0, *dsnap = 0;
    sv_step *d_send = 0, *d_recv = 0, *h_send = 0, *h_recv = 0;
    uint16_t* h_logit = 0;
    if (cudaMalloc(&snap, stb ? stb : 16) != cudaSuccess || cudaMalloc(&dsnap, dsb ? dsb : 16) != cudaSuccess ||
        cudaMalloc((void**)&d_send, sizeof(sv_step) * TX) != cudaSuccess ||
        cudaMalloc((void**)&d_recv, sizeof(sv_step) * TX * world) != cudaSuccess ||
        cudaMallocHost((void**)&h_send, sizeof(sv_step) * TX) != cudaSuccess || cudaMallocHost((void**)&h_recv, sizeof(sv_step) * TX * world) != cudaSuccess ||
        cudaMallocHost((void**)&h_logit, (size_t)VR * 2 * TX) != cudaSuccess) { fprintf(stderr, "[rank %d] serve: buffers failed\n", rank); return 1; }
    // this rank's grammar library (host/gram.h: llguidance 1.9.1, opened at run time;
    // K31_LLG_LIB, else libllguidance.so beside the binary). Without it the engine runs as before and rank 0 refuses
    // jobs with a grammar (serve.h): never a reason to stop
    gram_test_rank(rank);
    { char ge[320]; if (gram_open(0, ge, sizeof ge)) fprintf(stderr, "[rank %d] serve: no grammar library (%s): structured output is off\n", rank, ge); }
    const int vis_rank = k31_vision_pick_rank(world);
    const int vis_ondemand = (V == 0 && vis_path && *vis_path) ? 1 : 0;
    int vis_ready = 0;
    {
        h_send[0].stop = (rank == vis_rank) ? (V != 0 ? 1 : (vis_ondemand && k31_vision_validate(vis_path, 0) == 0 ? 2 : 0)) : 0;
        h_send[0].n = rank;
        if (cudaMemcpyAsync(d_send, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess ||
            comm_allgather(comm, d_send, d_recv, 8, E->s) ||
            cudaMemcpyAsync(h_recv, d_recv, 8 * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
            k31_sync(E->s) != cudaSuccess) { fprintf(stderr, "[rank %d] serve: vision handshake failed\n", rank); return 1; }
        const sv_step* vrw = (const sv_step*)((const char*)h_recv + (size_t)vis_rank * 8);
        vis_ready = (vrw->stop != 0) ? 1 : 0;
        if (rank == 0) {
            if (vis_ready) fprintf(stderr, "[serve] vision: MoonViT + PatchMergerV2 BF16 ready on rank %d%s\n",
                                   vis_rank, vrw->stop == 2 ? " (on-demand, 0 MiB idle VRAM)" : "");
            else fprintf(stderr, "[serve] vision: off\n");
        }
    }
    struct sv_vis_lru_item { uint64_t sha64; int32_t n_toks; uint64_t tick; std::vector<uint16_t> emb; };
    std::vector<sv_vis_lru_item> vis_lru;
    size_t vis_lru_bytes = 0;
    uint64_t vis_lru_tick = 0;
    const size_t VIS_LRU_CAP = (size_t)64 << 20;
    const double dsp_cost = getenv("K31_DSP_DRAFT_MS") ? atof(getenv("K31_DSP_DRAFT_MS")) : 0.0;
    // batched drafts (dsp_draft_mb): the lanes of a batched step draft in one forward (K31_SV_MB_DRAFTB=0:
    // one after the other, as before); their cost for the row choice = K31_DSP_DRAFT_MS + K31_DSP_DRAFT_MB_MS a further
    // lane (fixed values: the choice must be rank-identical)
    const int MBDRAFTB = getenv("K31_SV_MB_DRAFTB") ? atoi(getenv("K31_SV_MB_DRAFTB")) : 1;
    const double dsp_cost_mb = getenv("K31_DSP_DRAFT_MB_MS") ? atof(getenv("K31_DSP_DRAFT_MB_MS")) : 1.0;
    const int dsp_log = getenv("K31_DSP_LOG") ? atoi(getenv("K31_DSP_LOG")) : 0;
    // sampling jobs verify DSpark drafts by speculative sampling: the
    // drafter draws its drafts from its softmax(score / T), a draft is accepted with min(1, P / q), a rejected row draws
    // from max(P - q, 0) (specsamp.h sv_verify; the output is distributed as without drafts). K31_DSP_SAMPLE=0, or a job
    // with flags bit 1 (the front's "k31_spec_exact"), keeps the earlier rule: greedy drafts accepted while equal to the
    // target's keyed draw. Greedy jobs are unchanged.
    const int specs_env = !(getenv("K31_DSP_SAMPLE") && !strcmp(getenv("K31_DSP_SAMPLE"), "0"));
    int TREE_MODE = dsp_parse_tree_mode(getenv("K31_SPEC_TREE"), K31_TREE_AUTO);
    const int TREE_MODE0 = TREE_MODE;
    if (rank == 0 && D) fprintf(stderr, "[serve] DSpark speculative verification: mode=%s (tmax %d, adapt %d)\n",
                                dsp_tree_mode_name(TREE_MODE), tmax, adapt);
    const int two_pass_sup = (E->m && E->m->s8 && E->m->s8->is_x1_mode) ? 1 : 0;
    const int two_pass_env = (two_pass_sup && getenv("K31_TP4_2PASS") && atoi(getenv("K31_TP4_2PASS")) > 0) ? 1 : 0;
    int TWO_PASS = two_pass_env;
    int TWO_PASS_K = getenv("K31_TP4_2PASS_K") ? atoi(getenv("K31_TP4_2PASS_K")) : 16;
    if (TWO_PASS_K < 4) TWO_PASS_K = 4;
    if (TWO_PASS_K > 128) TWO_PASS_K = 128;
    int TWO_PASS_BR = getenv("K31_TP4_2PASS_BR") ? atoi(getenv("K31_TP4_2PASS_BR")) : 16;
    if (TWO_PASS_BR < 0) TWO_PASS_BR = 0;
    if (TWO_PASS_BR > 128) TWO_PASS_BR = 128;
    const float TWO_PASS_MT = getenv("K31_TP4_2PASS_MT") ? (float)atof(getenv("K31_TP4_2PASS_MT")) : 0.75f;
    const float TWO_PASS_SKIP_M = getenv("K31_TP4_2PASS_SKIP_M") ? (float)atof(getenv("K31_TP4_2PASS_SKIP_M")) : 2.40f;
    const float TWO_PASS_SKIP_A = getenv("K31_TP4_2PASS_SKIP_A") ? (float)atof(getenv("K31_TP4_2PASS_SKIP_A")) : 4.00f;
    const int   TWO_PASS_UNC    = getenv("K31_TP4_2PASS_UNC")    ? atoi(getenv("K31_TP4_2PASS_UNC"))          : 1;
    const int   TWO_PASS_DYNSEG = getenv("K31_TP4_2PASS_DYNSEG") ? (atoi(getenv("K31_TP4_2PASS_DYNSEG")) > 0 ? 1 : 0) : 1;
    const int   TWO_PASS_DUALBR = getenv("K31_TP4_2PASS_DUALBR") ? (atoi(getenv("K31_TP4_2PASS_DUALBR")) > 0 ? 1 : 0) : 1;
    const int   TWO_PASS_COPY   = getenv("K31_TP4_2PASS_COPY")   ? (atoi(getenv("K31_TP4_2PASS_COPY"))   > 0 ? 1 : 0) : 1;
    int         TWO_PASS_OVERLAP = getenv("K31_TP4_2PASS_OVERLAP") ? (atoi(getenv("K31_TP4_2PASS_OVERLAP")) > 0 ? 1 : 0) : 1;
    int         TWO_PASS_K0      = getenv("K31_TP4_2PASS_K0")      ? atoi(getenv("K31_TP4_2PASS_K0"))      : 0;
    if (TWO_PASS_K0 < 0) TWO_PASS_K0 = 0;
    if (TWO_PASS_K0 > 128) TWO_PASS_K0 = 128;
    const int two_pass_k0 = TWO_PASS_K, two_pass_br0 = TWO_PASS_BR;
    const int two_pass_ov0 = TWO_PASS_OVERLAP, two_pass_k0_init = TWO_PASS_K0;
    long tp2_file_mt = -1;
    auto refresh_tp2_file = [&]() {
        if (rank != 0 || !two_pass_sup) return;
        struct stat st;
        if (stat("/log/tp4_2pass", &st) == 0) {
            const long mt = (long)st.st_mtim.tv_sec * 1000000L + (long)(st.st_mtim.tv_nsec / 1000L);
            if (mt != tp2_file_mt) {
                tp2_file_mt = mt;
                if (FILE* fp = fopen("/log/tp4_2pass", "r")) {
                    int v = 0, vk = 0, vbr = -1, vov = -1, vk0 = -1;
                    const int nf = fscanf(fp, "%d %d %d %d %d", &v, &vk, &vbr, &vov, &vk0);
                    fclose(fp);
                    if (nf >= 1) TWO_PASS = (v > 0) ? 1 : 0;
                    if (nf >= 2 && vk >= 4 && vk <= 128) TWO_PASS_K = vk;
                    if (nf >= 3 && vbr >= 0 && vbr <= 128) TWO_PASS_BR = vbr;
                    if (nf >= 4) TWO_PASS_OVERLAP = (vov > 0) ? 1 : 0;
                    if (nf >= 5 && vk0 >= 0 && vk0 <= 128) TWO_PASS_K0 = vk0;
                }
            }
        } else if (tp2_file_mt != -1) {
            tp2_file_mt = -1;
            TWO_PASS = two_pass_env;
            TWO_PASS_K = two_pass_k0;
            TWO_PASS_BR = two_pass_br0;
            TWO_PASS_OVERLAP = two_pass_ov0;
            TWO_PASS_K0 = two_pass_k0_init;
        }
    };
    refresh_tp2_file();
    const int TWO_PASS0 = TWO_PASS;
    void *tp2_snap = 0, *tp2_dsnap = 0;
    if (rank == 0 && two_pass_sup) {
        fprintf(stderr, "[serve] TP4 2-pass self-speculative 3/4-bit Arena ready (default=%s, chunk K=%d, K0=%d, overlap=%s)\n",
                TWO_PASS ? "ON" : "OFF", TWO_PASS_K, TWO_PASS_K0, TWO_PASS_OVERLAP ? "ON" : "OFF");
    }
    auto spec_samp = [&](const k31_sv_job* j) { return D && specs_env && j->temperature > 0 && !(j->flags & 2); };
    // pool cache (E->pool, K31_POOL=1): the saved states on every rank (K31_POOL_SNAPS buffers of KDA + DSpark state),
    // the planner on rank 0 (K31_POOL_SLOTS conversations at most)
    const int pool = E->pool;
    std::vector<void*> sbuf, dbuf;
    k31_pool PL;
    if (pool) {
        // 12 -> 32: up to 4 states a conversation; 12 again: S1 / S3 (a regenerated prompt,
        // an edited last message) are saved only with K31_POOL_EDIT=1, so 2 a conversation (S0, the end S2): 2 jobs at once and
        // about 4 kept conversations
        const int nsnap = getenv("K31_POOL_SNAPS") ? atoi(getenv("K31_POOL_SNAPS")) : 12;
        const int nslot = getenv("K31_POOL_SLOTS") ? atoi(getenv("K31_POOL_SLOTS")) : 32;
        for (int i = 0; i < nsnap; i++) {
            void *a_ = 0, *b_ = 0;
            if (cudaMalloc(&a_, stb ? stb : 16) != cudaSuccess || cudaMalloc(&b_, dsb ? dsb : 16) != cudaSuccess) { fprintf(stderr, "[rank %d] serve: pool state buffers failed\n", rank); return 1; }
            sbuf.push_back(a_); dbuf.push_back(b_);
        }
        if (rank == 0) {
            pool_init(&PL, E->pool_np, 64 * E->dcp, E->Cmax, nslot, nsnap);
            fprintf(stderr, "[serve] pool cache: %d blocks of %d positions, %d conversations at most, %d saved states (%.1f MB a rank), %s, %s\n",
                    E->pool_np, 64 * E->dcp, nslot, nsnap, nsnap * (stb + dsb) / 1e6,
                    PL.points ? "points: tail, request start, backup, shared at the branches (K31_POOL_POINTS=1)" : "the fixed states (K31_POOL_POINTS=0)",
                    PL.edit ? "S1 at the prompt - 1 (K31_POOL_EDIT=1)" : "no S1 (K31_POOL_EDIT=0)");
        }
    }
    // the lanes: several jobs at once need the pool (every conversation in its own pages)
    int NLANE = getenv("K31_LANES") ? atoi(getenv("K31_LANES")) : (pool ? 4 : 1);
    if (NLANE < 1) NLANE = 1;
    if (NLANE > 8) NLANE = 8;
    if (!pool && NLANE > 1) { if (rank == 0) fprintf(stderr, "[serve] K31_LANES=%d needs K31_POOL=1: one lane\n", NLANE); NLANE = 1; }
    const int CHUNK = getenv("K31_SV_CHUNK") ? atoi(getenv("K31_SV_CHUNK")) : E->Mmax;           // a prefill chunk beside decoding lanes
    int SHORT = getenv("K31_SV_SHORT") ? atoi(getenv("K31_SV_SHORT")) : 8192;                    // a prompt with at most this many new rows: in one go
    int SHARE = getenv("K31_SV_DECODE_SHARE") ? atoi(getenv("K31_SV_DECODE_SHARE")) : 30;        // decode's percent of the time beside a prefill
    // a running prefill gives way to a priority prompt at its chunk's end (1, as before), or finishes first (0)
    int PREEMPT = getenv("K31_SV_SHORT_PREEMPT") ? atoi(getenv("K31_SV_SHORT_PREEMPT")) != 0 : 1;
    if (SHARE < 0) SHARE = 0;
    if (SHARE > 100) SHARE = 100;
    if (SHORT < 0) SHORT = 0;
    // SHARE, SHORT and PREEMPT change while running (the front's K31_SV_SCHED, the control panel); the start
    // values are kept for its answer. The measured decode share: the time of the decoding turns and of the long chunks run
    // while both had work, each fading over ~10 s
    const int SHARE0 = SHARE, SHORT0 = SHORT, PREEMPT0 = PREEMPT;
    double cont_dec = 0, cont_pre = 0, cont_at = -1;
    auto cont_add = [&](int dec, double dt) {
        const double now = sv_now();
        if (cont_at >= 0) { const double k = exp(-(now - cont_at) / 10.0); cont_dec *= k; cont_pre *= k; }
        cont_at = now; (dec ? cont_dec : cont_pre) += dt;
    };
    const int SLICE = getenv("K31_SV_SLICE") ? atoi(getenv("K31_SV_SLICE")) : 4;                 // decode steps a lane per turn
    // batched decode: whenever BATCH (default 2) or more lanes decode, one step runs them all
    // (eng_forward_mb), with DSpark drafts in it (stage 3, K31_SV_MB_DRAFT=1 default with a drafter) or one row a lane.
    // Concurrent jobs are always run concurrently, even where time slicing would be faster;
    // K31_SV_BATCH=0 (time slicing only) is for measurements. Needs the pool and the indexer.
    const int MBDRAFT = getenv("K31_SV_MB_DRAFT") ? atoi(getenv("K31_SV_MB_DRAFT")) : 1;
    // K31_SV_COPY=N,P (with DSpark; default 6,7, 0 = off; lab 20261202-dec2: copy-heavy
    // requests -18 % (temperature 0) .. -24 % (two at a time) a token, plain text the same): a lane whose last N or more tokens occurred before and gives P or
    // more drafts that way (host/copyd.h: grams of 12, 8, N, longest first, up to the step's kmax) takes them instead of
    // drafting. The rows stay within today's 8 a lane (16 a batched step). Sampled jobs verify a copy row by drawing the
    // target's token and comparing (a copy is one token for sure: accepted with P(d), the drafter's q is not used).
    int COPY_N = 6, COPY_P = 7;
    if (const char* ce = getenv("K31_SV_COPY")) { COPY_N = atoi(ce); const char* c2 = strchr(ce, ','); COPY_P = c2 ? atoi(c2 + 1) : 1; }
    if (!D || COPY_N < 0) COPY_N = 0;
    if (COPY_N > 0 && COPY_N < 2) COPY_N = 2;
    const int COPY_EXT = getenv("K31_SV_COPY_EXT") ? atoi(getenv("K31_SV_COPY_EXT")) : 1;
    if (COPY_N > 0 && rank == 0) fprintf(stderr, "[serve] copy drafts on (K31_SV_COPY %d,%d, ext=%d)\n", COPY_N, COPY_P, COPY_EXT);
    int BATCH = getenv("K31_SV_BATCH") ? atoi(getenv("K31_SV_BATCH")) : 2;
    if (NLANE < 2 || !pool || !E->long_ctx || E->mla_expanded || BATCH < 2) BATCH = 0;
    // the rows of a batched step with drafts (mb_choose): a step of c lanes and R rows takes about BASE + (c - 1) CONV +
    // (R - c) ROW ms [estimate: t15 2 / 4 lanes 75 / 105 ms; DSpark verify +7..9 ms a row]; rows are given one by one to
    // the lane whose next draft adds the most expected tokens while that raises the expected tokens a ms
    const int mb_base_pin = getenv("K31_SV_MB_BASE") != 0;
    const int mb_row_pin  = getenv("K31_SV_MB_ROW") != 0;
    const double MB_BASE0 = mb_base_pin ? atof(getenv("K31_SV_MB_BASE")) : 58.0;
    const double MB_CONV = getenv("K31_SV_MB_CONV") ? atof(getenv("K31_SV_MB_CONV")) : 16.0;
    const double MB_ROW0  = mb_row_pin  ? atof(getenv("K31_SV_MB_ROW"))  : 8.0;
    auto mb_choose = [&](int c, const int* kmx, float (*cf)[K31_DSP_BLOCK], int ad, double draft_ms, int* nd) {
        for (int i = 0; i < c; i++) nd[i] = 0;
        if (!ad) {      // fixed: the most each lane may have, the rows shared evenly
            const int each = 16 / c - 1;
            for (int i = 0; i < c; i++) nd[i] = kmx[i] < each ? kmx[i] : each;
            return;
        }
        const double* ctab = D ? dsp_get_cost_table(D) : 0;
        const double mb_base = (!mb_base_pin && ctab) ? ctab[1] : MB_BASE0;
        const double mb_row  = (!mb_row_pin  && ctab) ? ((ctab[8] - ctab[1]) / 7.0 > 1.0 ? (ctab[8] - ctab[1]) / 7.0 : 1.0) : MB_ROW0;
        double run[K31_MB_MAX], tok = c, t = mb_base + (c - 1) * MB_CONV + draft_ms;
        int rows = c;
        for (int i = 0; i < c; i++) run[i] = 1.0;
        while (rows < 16) {
            int best = -1; double bg = 0;
            for (int i = 0; i < c; i++) {
                if (nd[i] >= kmx[i]) continue;
                const double g = run[i] * cf[i][nd[i]];
                if (g > bg) { bg = g; best = i; }
            }
            if (best < 0 || bg / mb_row <= tok / t) break;
            run[best] *= cf[best][nd[best]]; nd[best]++; tok += bg; t += mb_row; rows++;
        }
    };
    std::vector<sv_lane> lanes((size_t)NLANE);
    for (int l = 0; l < NLANE; l++) {
        sv_lane& L = lanes[(size_t)l];
        L.phase = SV_L_FREE; L.sb = L.db = 0; L.d_vis = 0; L.parked = 0; L.copy_steps = L.copy_kept = 0; L.gm = 0; L.gdrafts = 0; L.xst = 0; L.eval_dump = 0;
        if (COPY_N > 0) L.cp.init(COPY_N, COPY_P);
        if (NLANE > 1 && (cudaMalloc(&L.sb, stb ? stb : 16) != cudaSuccess || cudaMalloc(&L.db, dsb ? dsb : 16) != cudaSuccess)) {
            fprintf(stderr, "[rank %d] serve: lane buffers failed\n", rank); return 1;
        }
    }
    if (eng_prewarm_decode_graphs(E) != 0) {
        fprintf(stderr, "[rank %d] serve: decode graph prewarm failed\n", rank); return 1;
    }
    if (rank == 0) fprintf(stderr, "[serve] ready: front on 127.0.0.1:%d, %d ranks, context %d, state snapshot %.1f MB, %s, %d lane%s%s\n", sport, world, E->Cmax,
                           (stb + dsb) / 1e6, D ? (adapt ? "DSpark drafts (adaptive length)" : "DSpark drafts (fixed length)") : "no drafts", NLANE, NLANE > 1 ? "s" : "",
                           NLANE > 1 ? "" : " (one job at a time)");
    if (rank == 0 && NLANE > 1) fprintf(stderr, "[serve] lanes: prefill chunks of %d rows beside decoding lanes, decode share %d %%, short prompts <= %d rows%s, %d steps a turn\n",
                                        CHUNK, SHARE, SHORT, PREEMPT ? " (they overtake a running prefill at its chunk's end)" : " (a running prefill finishes first)", SLICE);
    if (rank == 0 && gram_state()) fprintf(stderr, "[serve] grammar library llguidance %d.%d.%d: jobs with a grammar once the front has sent the vocabulary table\n",
                                           gram_version() >> 16, gram_version() >> 8 & 255, gram_version() & 255);
    if (rank == 0 && D) fprintf(stderr, "[serve] DSpark: up to %d rows a step; sampling jobs: %s\n", tmax,
                                specs_env ? "speculative sampling (drawn drafts, min(1, P / q), residual)" : "greedy drafts accepted while equal to the draw (K31_DSP_SAMPLE=0)");
    if (rank == 0 && NLANE > 1) {
        if (!BATCH) fprintf(stderr, "[serve] batched decode off\n");
        else fprintf(stderr, "[serve] batched decode: one step for every decoding lane when %d or more decode, %s\n", BATCH,
                     D && MBDRAFT ? (MBDRAFTB ? "with DSpark drafts (stage 3), the lanes' drafts in one forward" : "with DSpark drafts (stage 3), drafted lane by lane") : "one row a lane (stage 2)");
    }
    fflush(stderr);

    // rank 0's view of the sequences without the pool (the other ranks follow the mode and start it sends)
    std::vector<int32_t> live, snap_ids;
    int live_ok = 0, snap_ok = 0, snap_pos = 0;
    int front = -1;
    std::vector<int> order((size_t)VR);
    std::vector<sv_cand> cand;
    std::vector<float> lv((size_t)VR);
    std::vector<float> qlane(D && specs_env ? (size_t)K31_MB_MAX * K31_DSP_BLOCK * VR : 0);   // drafter scores, lane by lane drafts
    int cur = -1, mden_owner = -1;            // the lane whose state the engine holds; the lane the dense region is of
    uint64_t admit_clock = 0;
    int poison = 0;                            // rank 0: a refused pool write: no admission until every lane has ended
    auto die = [&](const char* what, sv_lane* L) {
        fprintf(stderr, "[rank %d] serve: %s failed\n", rank, what);
        if (rank == 0 && L) sv_event(front, K31_SV_DONE, K31_SV_R_ERROR, L->gen, 0, L->job.job_id, (int)(L - &lanes[0]));
        _exit(70);
    };

    // K31_PROF=1 (plain launches): rank 0 sums the engine's phase profile per decode form (key: T = the rows
    // of a single step; 100 + c: a batched step of c lanes) and prints every form at a job's end
    struct sv_prof { double ms[32]; double host; long calls; };
    std::map<int, sv_prof> profs;
    auto prof_take = [&](int key) {      // after a forward: the engine's sums to key (key < 0: dropped), engine reset
        if (rank != 0 || E->prof_on != 1) return;
        if (key >= 0 && E->prof_calls) {
            sv_prof& p = profs[key];
            for (int i = 0; i < P_NCAT; i++) p.ms[i] += E->prof_ms[i];
            p.host += E->prof_host_ms; p.calls += E->prof_calls;
        }
        eng_prof_print(E, "");
    };
    auto prof_dump = [&]() {
        if (rank != 0 || E->prof_on != 1) return;
        for (auto& kv : profs) {
            for (int i = 0; i < P_NCAT; i++) E->prof_ms[i] = kv.second.ms[i];
            E->prof_host_ms = kv.second.host; E->prof_calls = kv.second.calls;
            char t[64];
            if (kv.first >= 100) snprintf(t, sizeof t, "serve: batched step of %d lanes", kv.first - 100);
            else snprintf(t, sizeof t, "serve: single step of %d rows", kv.first);
            eng_prof_print(E, t);
        }
        profs.clear(); fflush(stderr);
    };

    // ---- the executor (every rank)
    auto park_cur = [&]() {      // the running lane's state into its buffers
        if (cur < 0 || NLANE == 1) { cur = -1; return; }
        sv_lane& L = lanes[(size_t)cur];
        if (L.phase != SV_L_FREE) {
            if (eng_state_save(E, L.sb, &L.ppos)) die("park", &L);
            if (D) { if (dsp_state_save(D, L.db)) die("park (drafter)", &L); L.pctx = dsp_ctx_len(D); }
            L.parked = 1;
        }
        cur = -1;
    };
    auto activate = [&](int l) {      // lane l's state into the engine
        if (cur == l) return;
        park_cur();
        sv_lane& L = lanes[(size_t)l];
        if (L.parked) {
            if (eng_state_load(E, L.sb, L.ppos)) die("lane load", &L);
            if (D && dsp_state_load(D, L.db, L.pctx)) die("lane load (drafter)", &L);
            if (eng_pool_set_table(E, L.tbl.empty() ? 0 : &L.tbl[0], (int)L.tbl.size())) die("lane table", &L);
            if (E->pos < 2048 + K31_SV_TMAX && mden_owner != l && eng_pool_dense(E, E->pos)) die("lane dense region", &L);
            L.parked = 0;
        }
        if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;
        cur = l;
    };
    // the prefill rows [a, b) of a lane (the drafter follows), then the save points at b
    // K31_SV_DSP_SKIP (default 1): a chunk that ends a whole
    // window (2048 positions) or more before the next point whose drafter window is used (the prompt's end, the next
    // saved state) is not fed to the drafter (dsp_skip_*: no capture, no 147 MB gather, no appends); the later chunks
    // write every slot of that window, so the drafter's k / v there are the same. A prefill cancelled after such a
    // chunk leaves a stale window in its end state (only the drafts of a later continuation are affected).
    static const int dsp_skip = getenv("K31_SV_DSP_SKIP") ? atoi(getenv("K31_SV_DSP_SKIP")) : 1;
    if (rank == 0 && D && NLANE > 1) fprintf(stderr, "[serve] drafter feeds of the prefill chunks %s\n",
                                             dsp_skip ? "far before a used window skipped (K31_SV_DSP_SKIP=1)" : "all kept (K31_SV_DSP_SKIP=0)");
    // K31_XLIVE (host/fwd.h, serve.h): rank 0 sends every step's picks (XROWS) and every prompt segment's
    // counts (XCHUNK) to the front, on this thread: 3 KB a row, 330 KB a segment
    const int XL = rank == 0 && eng_xlive_on(E);
    std::vector<uint8_t> xlb(XL ? (size_t)8 + (size_t)(K31_LAYERS - 1) * K31_E * 4 : 0);
    std::vector<uint32_t> xltp2(XL ? (size_t)(K31_LAYERS - 1) * K31_E : 0);
    auto xl_rows = [&](const sv_lane& L, int lane, int row0, int T, int keep, int pos0,
                       const k31_spec_tree* tr = 0, const int32_t* path = 0, int extra_flags = 0) {
        if (!XL || front < 0 || T < 1 || row0 + T > 16) return;
        const uint16_t* lg = eng_xlive_log(E);
        const size_t rb = (size_t)(K31_LAYERS - 1) * K31_TOPK * 2, bytes = (size_t)T * (8 + rb);
        uint8_t* b = xlb.data();
        for (int r = 0; r < T; r++) {
            int p_r = pos0 + r, kept_r = (r < keep ? 1 : 0);
            if (tr && path) {
                p_r = pos0 + tr->depth[r];
                kept_r = 0;
                for (int k = 0; k < keep; k++) if (path[k] == r) { kept_r = 1; break; }
            }
            const int32_t h[2] = {p_r, (kept_r ? 1 : 0) | extra_flags};
            memcpy(b + (size_t)r * 8, h, 8);
        }
        uint8_t* q = b + (size_t)T * 8;
        for (int r = 0; r < T; r++)
            for (int Ly = 1; Ly < K31_LAYERS; Ly++, q += K31_TOPK * 2) memcpy(q, lg + ((size_t)Ly * 16 + row0 + r) * K31_TOPK, K31_TOPK * 2);
        if (!sv_event(front, K31_SV_XROWS, (int)bytes, T, 0, L.job.job_id, lane)) sv_send(front, b, bytes);
    };
    auto xl_tp2 = [&](int job_id, int lane, int force_reset) {
        if (!XL || front < 0 || xltp2.empty()) return;
        const int n_it = arq_2pass_collect_panel_deltas(E->m, force_reset, xltp2.data(), (int)xltp2.size());
        if (n_it < 0) {
            sv_event(front, K31_SV_XTP2, 0, -1, 0, job_id, lane);
        } else if (n_it > 0) {
            const size_t bytes = (size_t)n_it * sizeof(uint32_t);
            if (!sv_event(front, K31_SV_XTP2, (int)bytes, n_it, 0, job_id, lane)) sv_send(front, xltp2.data(), bytes);
        }
    };
    auto xl_chunk = [&](const sv_lane& L, int lane, int a, int b, double secs) {
        if (!XL) return;
        uint8_t* q = xlb.data();
        const long rows = eng_xlive_counts(E, (uint32_t*)(q + 8));      // also empties the counts when no front listens
        if (rows <= 0 || front < 0) return;
        const int32_t h[2] = {a, b >= L.n - 1 ? 1 : 0}; memcpy(q, h, 8);
        const size_t bytes = (size_t)8 + (size_t)(K31_LAYERS - 1) * K31_E * 4;
        if (!sv_event(front, K31_SV_XCHUNK, (int)bytes, (int)rows, secs, L.job.job_id, lane)) sv_send(front, q, bytes);
    };
    // the exchange of experts between a PEX node and the TP ranks (serve.h SWAP), on every rank, no lane active
    auto x_swap = [&](const std::vector<int32_t>& v, int job_id) {
        const int n = (int)(v.size() / 4);
        const double t0 = sv_now(); double tl = t0;
        const int why = v.size() % 4 || n < 1 ? 1 : eng_swap_check(E, v.data(), n);
        if (why) {
            fprintf(stderr, "[rank %d] serve: exchange of %d pairs refused (%d), nothing changed\n", rank, n, why);
            if (rank == 0) sv_event(front, K31_SV_XSWAP, why, n, 0, job_id, 2);
            return;
        }
        int done = 0;
        while (done < n) {
            int e = done + 1;
            while (e < n && e - done < K31_PEX_SWAP_MAX && v[(size_t)4 * e] == v[(size_t)4 * done] && v[(size_t)4 * e + 1] == v[(size_t)4 * done + 1]) e++;
            if (eng_swap_batch(E, comm, v.data(), done, e)) {      // the ranks may differ now: every rank stops
                fprintf(stderr, "[rank %d] serve: exchange failed at pair %d of %d (layer %d, node %d)\n", rank, done, n, v[(size_t)4 * done], v[(size_t)4 * done + 1]);
                if (rank == 0) { sv_event(front, K31_SV_XSWAP, done, n, sv_now() - t0, job_id, 3); sv_farewell(front); }      // the front hears it before the engine goes
                die("exchange of experts", 0);
            }
            done = e;
            if (rank == 0 && sv_now() - tl > 0.3) { tl = sv_now(); sv_event(front, K31_SV_XSWAP, done, n, tl - t0, job_id, 0); }
        }
        if (rank == 0) {
            sv_event(front, K31_SV_XSWAP, done, n, sv_now() - t0, job_id, 1);
            fprintf(stderr, "[serve] %d pairs of experts exchanged between PEX and TP in %.1f s\n", n, sv_now() - t0); fflush(stderr);
        }
    };
    // the 3 / 4 bit exchange (serve.h BITS), on every rank in step: the plan, then its
    // batches between steps (rank 0 sends a batch when its own reads of it are done). Rank 0 keeps the front informed.
    int bits_on = 0, bits_nb = 0, bits_next = 0, bits_job = 0, bits_np = 0, bits_done = 0; double bits_t0 = 0, bits_tl = 0;
    auto x_bits_start = [&](const std::vector<int32_t>& v, int job_id) {
        int nb = 0, np = 0;
        const int code = eng_bits_start(E, comm, v, &nb, &np);
        if (code < 0) die("the plan of a bit exchange", 0);
        if (code) {
            fprintf(stderr, "[rank %d] serve: bit exchange of %d pairs refused (%d: %s), nothing changed\n", rank, np, code, bits_why(code));
            if (rank == 0) sv_event(front, K31_SV_XBITS, code, np, 0, job_id, 2);
            return;
        }
        bits_on = 1; bits_nb = nb; bits_next = 0; bits_job = job_id; bits_np = np; bits_done = 0; bits_t0 = bits_tl = sv_now();
        if (rank == 0) { sv_event(front, K31_SV_XBITS, 0, np, 0, job_id, 0); fprintf(stderr, "[serve] bit exchange of %d pairs in %d batches begins\n", np, nb); fflush(stderr); }
    };
    auto x_bits_commit = [&](int k) {
        int pairs = 0;
        if (!bits_on || k != bits_next || eng_bits_commit(E, k, &pairs)) {      // the ranks may differ now: every rank stops
            fprintf(stderr, "[rank %d] serve: bit exchange failed at batch %d of %d (%d of %d pairs done)\n", rank, k, bits_nb, bits_done, bits_np);
            if (rank == 0) { sv_event(front, K31_SV_XBITS, bits_done, bits_np, sv_now() - bits_t0, bits_job, 3); sv_farewell(front); }
            die("bit exchange", 0);
        }
        bits_done += pairs; bits_next++;
        if (bits_next == bits_nb) {
            bits_on = 0;
            if (rank == 0) {
                sv_event(front, K31_SV_XBITS, bits_done, bits_np, sv_now() - bits_t0, bits_job, 1);
                fprintf(stderr, "[serve] bit exchange of %d pairs done in %.1f s\n", bits_done, sv_now() - bits_t0); fflush(stderr);
            }
        } else if (rank == 0 && sv_now() - bits_tl > 0.3) { bits_tl = sv_now(); sv_event(front, K31_SV_XBITS, bits_done, bits_np, bits_tl - bits_t0, bits_job, 0); }
    };
    // the vocabulary table (serve.h GRAM). g_state / g_bad: what rank 0 tells the front
    // (serve.h k31_sv_graminfo); only rank 0 decides about jobs, so only rank 0 keeps them. g_bad is a bit mask, not a
    // count (IMPL.md 14.1): bit r set = rank r did not take the last table (ranks 0 .. 30 have a bit)
    int g_state = gram_state() ? 1 : 0, g_bad = 0;
    auto gram_info = [&](int job_id) {
        k31_sv_graminfo gi; memset(&gi, 0, sizeof gi);
        gi.state = g_state; gi.version = gram_version(); gi.table_hash = g_state == 2 ? gram_table_hash() : 0; gi.bad = g_state == 3 ? g_bad : 0; gi.world = world;
        if (!sv_event(front, K31_SV_GRAMINFO, (int)sizeof gi, 0, 0, job_id, -1)) sv_send(front, &gi, sizeof gi);
    };
    // on every rank, no lane active: this rank's tokenizer from the front's bytes (a table that is not taken leaves the
    // rank without one), then the ranks compare what they have in ONE all-gather, through the device buffers as the pool
    // check of x_end; a rank that could not build takes part and says so. Rank 0 answers the front and logs the verdict;
    // a rank without a table starts no matcher, its rows of a grammar job carry the error word
    auto x_gram = [&](const std::vector<char>& tb, int job_id) {
        char ge[320]; ge[0] = 0;
        const uint64_t had = gram_table_hash();      // the table this rank had: gram_table takes the same one again without a build
        sv_gv mine; mine.ok = gram_table(tb.data(), tb.size(), ge, sizeof ge) == 0; mine.version = gram_version(); mine.hash = gram_table_hash();
        if (!mine.ok) fprintf(stderr, "[rank %d] serve: the vocabulary table of %zu bytes is not in use here (%s)\n", rank, tb.size(), ge);
        memcpy(h_send, &mine, sizeof mine);
        if (cudaMemcpyAsync(d_send, h_send, sizeof mine, cudaMemcpyHostToDevice, E->s) != cudaSuccess || comm_allgather(comm, d_send, d_recv, sizeof mine, E->s) ||
            cudaMemcpyAsync(h_recv, d_recv, sizeof mine * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess || k31_sync(E->s) != cudaSuccess) die("vocabulary table exchange", 0);
        if (rank != 0) return;
        const uint64_t want = gram_fnv(tb.data(), tb.size());      // the front's bytes as rank 0 got them
        int good = 0; g_bad = 0;
        for (int w = 0; w < world; w++) {
            sv_gv g; memcpy(&g, (const char*)h_recv + (size_t)w * sizeof g, sizeof g);
            if (g.ok && g.version == K31_GRAM_VERSION && g.hash == want) good++;
            else if (w < 31) g_bad |= 1 << w;
        }
        g_state = good == world ? 2 : 3;
        gram_info(job_id);
        // the build time only when this call built a tokenizer (gram_stats.table_s is the last build's, also when this
        // table was refused or was the one in use already: review serve/rev_serve-3). A refused table with a hash left:
        // gram_table refused it before dropping the one in use (matchers still live: a fault, no lane runs here)
        gram_stats st; gram_stat(&st);
        char built[64];
        if (mine.ok && mine.hash != had) snprintf(built, sizeof built, "tokenizer built in %.0f ms here", 1000 * st.table_s);
        else snprintf(built, sizeof built, "%s", mine.ok ? "tokenizer kept from before here" : mine.hash ? "the table before kept here" : "no tokenizer here");
        fprintf(stderr, "[serve] vocabulary table of %zu bytes, hash %016llx: %s (state %d, %d of %d ranks, the others 0x%x; llguidance %d.%d.%d; %s; "
                        "test switches: flip %d, failcompile %d)\n", tb.size(), (unsigned long long)want,
                g_state == 2 ? "in use on every rank, jobs with a grammar are taken" : "NOT in use on every rank, jobs with a grammar are refused", g_state, good, world, g_bad,
                gram_version() >> 16, gram_version() >> 8 & 255, gram_version() & 255, built, st.flip, st.failc);
        fflush(stderr);
    };
    // rank 0's line for a step that could not go on under a grammar: the kind, the lane, the step, the row,
    // and what each rank wrote for that row (its mask's hash / its error word / its candidates): a difference between the
    // ranks and "nothing is allowed" are told apart by it. b0: the lane's first row in the exchange of xb bytes a rank
    auto gram_fail_line = [&](const sv_lane& L, int l, const gs_out& go, int pos0, int T, int b0, size_t xb) {
        if (rank != 0) return;
        char rows[640]; size_t n = 0; rows[0] = 0;
        for (int w = 0; w < world && n + 48 < sizeof rows; w++) {
            const sv_step* rw = gs_row(h_recv, xb, w, b0 + go.frow);
            n += (size_t)snprintf(rows + n, sizeof rows - n, " %d:%016llx/%d/%d", w, (unsigned long long)rw->mh, rw->gerr, rw->n);
        }
        fprintf(stderr, "[serve] job %d lane %d: grammar %s at step %ld, position %d, row %d of %d: the step gives no token, the job ends; "
                        "the ranks' mask hash / error word / candidates:%s\n", L.job.job_id, l,
                go.fail == GS_RETRY ? "difference between the ranks (reason 5)" : "failure (reason 6)", L.steps, pos0, go.frow, T, rows);
        fflush(stderr);
    };
    // any rank's line when its matcher refuses a token the step kept (a token every rank's mask allowed: not expected).
    // The matcher is dead from then on: this rank's rows of the next step carry the error word and that step ends the job
    auto gram_refused_line = [&](const sv_lane& L, int l, int pos0, int done) {
        fprintf(stderr, "[rank %d] serve: job %d lane %d: the grammar refused a kept token of the step at position %d (%s)%s\n", rank, L.job.job_id, l, pos0, gram_why(L.gm),
                done ? ", in the job's last step" : "");
    };
    BF16* d_eval_fh = 0;
    int eval_fh_cap = 0;
    auto seg = [&](sv_lane& L, int a, int b, int pf_ov_on = 0) -> int {
        int need = L.n - 1;
        if (pool) for (int k = L.sk; k < L.pw.nsave; k++) if (L.pw.save_pos[k] >= b && L.pw.save_pos[k] < need) need = L.pw.save_pos[k];
        const int skip = D && dsp_skip && b > a && need - b >= K31_DSP_WIN;
        if (D && (skip ? dsp_skip_begin(D, a, b) : a == 0 ? dsp_prefill_begin(D, b) : dsp_feed_begin(D, a, b))) return -1;
        BF16* fh_dst = (rank == 0 && L.eval_dump && d_eval_fh && b <= eval_fh_cap) ? (d_eval_fh + (size_t)a * K31_H) : 0;
        if (L.d_vis && !L.vis_spans.empty()) eng_bind_vision(E, L.d_vis, L.vis_spans.data(), (int)L.vis_spans.size());
        const int rc_fw = (b > a) ? eng_forward(E, &L.ids[(size_t)a], b - a, fh_dst, 0) : 0;
        eng_bind_vision(E, 0, 0, 0);
        if (rc_fw) return -1;
        // (Overlap ②) Pre-stage prompt-tail experts into pinned pfc while DSpark digests prompt KV + state saves!
        if (pf_ov_on && b == L.n - 1 && b > a && two_pass_sup && (L.job.flags & 16) && !L.eval_dump) {
            s8_tier_2pass_set_overlap(1);
            uint64_t w0 = 0, w1 = 0;
            s8_tier_2pass_pfc_stats(0, 0, &w0);
            (void)s8_tier_2pass_prefetch_from_prefill(E->m, eng_xlive_log(E), b - a, 288);
            s8_tier_2pass_pfc_stats(0, 0, &w1);
            L.tp2_pfc_waves += (long)(w1 - w0);
        }
        if (D && (skip ? dsp_skip_end(D, a, b) : a == 0 ? dsp_prefill_end(D, b) : dsp_feed_end(D, a, b))) return -1;
        return 0;
    };
    auto seg_eval_dec = [&](sv_lane& L, int a, int b, int dec_mode) -> int {
        const int M = b - a;
        if (M <= 0 || M > K31_SV_TMAX) return -1;
        if (D && a == 0 && (dsp_prefill_begin(D, 0) || dsp_prefill_end(D, 0))) return -1;
        BF16* fh_dst = (rank == 0 && L.eval_dump && d_eval_fh && b <= eval_fh_cap) ? (d_eval_fh + (size_t)a * K31_H) : 0;
        if (dec_mode == 1 || !two_pass_sup) {
            int32_t dp[K31_SV_TMAX];
            if (eng_forward(E, &L.ids[(size_t)a], M, fh_dst, dp)) return -1;
            if (D && dsp_commit(D, M)) return -1;
            return 0;
        }
        void* s2p = snap;
        void* d2p = dsnap;
        if (!pool) {
            if (!tp2_snap && (cudaMalloc(&tp2_snap, stb ? stb : 16) != cudaSuccess ||
                              cudaMalloc(&tp2_dsnap, dsb ? dsb : 16) != cudaSuccess))
                return -1;
            s2p = tp2_snap;
            d2p = tp2_dsnap;
        }
        const int dctx0 = D ? dsp_ctx_len(D) : 0;
        int sp_dummy = 0;
        if (eng_state_save(E, s2p, &sp_dummy) || (D && dsp_state_save(D, d2p))) return -1;

        const double t_dr0 = sv_now();
        s8_tier_2pass_set_overlap(TWO_PASS_OVERLAP);
        s8_tier_2pass_draft_begin(TWO_PASS_BR);
        int32_t dp[K31_SV_TMAX];
        if (eng_forward(E, &L.ids[(size_t)a], M, fh_dst, dp)) return -1;
        if (D && dsp_commit(D, M)) return -1;

        sv_k_fill_shard_top3<<<M, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, 0, M, (tp2_top3_pkt*)d_send);
        if (cudaGetLastError() != cudaSuccess) return -1;
        const size_t xb = offsetof(tp2_top3_pkt, row) + sizeof(tp2_row_top3) * (size_t)M;
        if (comm_allgather(comm, d_send, d_recv, xb, E->s) ||
            cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
            k31_sync(E->s) != cudaSuccess) return -1;

        uint8_t row_q4[K31_SV_TMAX];
        int all_hi_conf = 1;
        float c_min_m1 = 1e9f, c_sum_m1 = 0.0f;
        for (int r = 0; r < M; r++) {
            struct idv { int32_t id; float v; };
            idv pool_c[64];
            int np = 0;
            for (int w = 0; w < world; w++) {
                const tp2_top3_pkt* pk = (const tp2_top3_pkt*)((const char*)h_recv + (size_t)w * xb);
                if (r < pk->nrows) {
                    for (int c = 0; c < 3 && np < 64; c++) pool_c[np++] = {pk->row[r].id[c], pk->row[r].v[c]};
                }
            }
            float m1_c = 1e9f;
            if (np >= 2) {
                std::sort(pool_c, pool_c + np, [](const idv& x, const idv& y) {
                    return (x.v != y.v) ? (x.v > y.v) : (x.id < y.id);
                });
                float v_top = pool_c[0].v;
                for (int i = 0; i < np; i++) if (pool_c[i].id == dp[r]) { v_top = pool_c[i].v; break; }
                for (int i = 0; i < np; i++) {
                    if (pool_c[i].id == dp[r]) continue;
                    m1_c = v_top > pool_c[i].v ? (v_top - pool_c[i].v) : 0.0f;
                    break;
                }
            }
            row_q4[r] = (!TWO_PASS_UNC) ? 4u : ((m1_c < 0.85f) ? 5u : 4u);
            if (m1_c < TWO_PASS_SKIP_M) all_hi_conf = 0;
            if (m1_c < c_min_m1) c_min_m1 = m1_c;
            c_sum_m1 += (m1_c < 12.0f ? m1_c : 12.0f);
        }
        s8_tier_2pass_record_picks_unc(E->m, eng_xlive_log(E), row_q4, M, eng_xlive_wlog(E));
        const double t_dr1 = sv_now();
        L.tp2_draft_s += (t_dr1 - t_dr0);

        int do_bypass = 0;
        if (dec_mode == 2 && TWO_PASS_SKIP_M > 0.0f && L.tp2_chunks >= 1 && M >= 9 && b < L.n - 1 &&
            all_hi_conf && c_min_m1 >= TWO_PASS_SKIP_M && c_sum_m1 >= TWO_PASS_SKIP_A * (float)M) {
            L.tp2_skip_cands++;
            const int local_byp = s8_tier_2pass_can_bypass_chunk(E->m) ? 1 : 0;
            h_send[0].stop = local_byp;
            h_send[0].n = 0;
            if (cudaMemcpyAsync(d_send, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess ||
                comm_allgather(comm, d_send, d_recv, 8, E->s) ||
                cudaMemcpyAsync(h_recv, d_recv, 8 * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                k31_sync(E->s) != cudaSuccess) return -1;
            int all_ok = 1;
            for (int w = 0; w < world; w++) {
                const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * 8);
                if ((rw->stop & 1) == 0) all_ok = 0;
            }
            if (all_ok) do_bypass = 1;
        }
        if (do_bypass) {
            s8_tier_2pass_commit_bypass_chunk(E->m);
            L.tp2_chunks++;
            L.tp2_skip_chunks++;
            L.tp2_skip_toks += M;
            L.tp2_drafted += M;
            L.tp2_accepted += M;
            return 0;
        }

        s8_tier_2pass_draft_end();
        uint64_t pfc_h0 = 0, pfc_m0 = 0, pfc_w0 = 0, pfc_h1 = 0, pfc_m1 = 0, pfc_w1 = 0;
        s8_tier_2pass_pfc_stats(&pfc_h0, &pfc_m0, &pfc_w0);
        if (TWO_PASS_OVERLAP) s8_tier_2pass_prefetch_step(E->m, 28);
        if (eng_state_load(E, s2p, a) || (D && dsp_state_load(D, d2p, dctx0))) return -1;
        int nx2_p = 0, narq_p = 0;
        double prom_ms = 0.0;
        if (s8_tier_2pass_promote_batch(E->m, E->s, &nx2_p, &narq_p, &prom_ms) != K31_OK) return -1;
        s8_tier_2pass_pfc_stats(&pfc_h1, &pfc_m1, &pfc_w1);
        L.tp2_pfc_hits   += (long)(pfc_h1 - pfc_h0);
        L.tp2_pfc_misses += (long)(pfc_m1 - pfc_m0);
        L.tp2_pfc_waves  += (long)(pfc_w1 - pfc_w0);
        const double t_pr1 = sv_now();
        L.tp2_prom_s += (t_pr1 - t_dr1);
        L.tp2_x2_prom += nx2_p;
        L.tp2_arq_prom += narq_p;
        L.tp2_chunks++;
        L.tp2_drafted += M;
        L.tp2_accepted += M;

        double retry_s = 0.0;
        for (int retries = 0; ; retries++) {
            int32_t vp[K31_SV_TMAX];
            if (eng_forward(E, &L.ids[(size_t)a], M, fh_dst, vp)) return -1;
            int bad_r = -1;
            const int local_u = (retries == 0 && s8_tier_2pass_check_unavailable_hit(E->m, eng_xlive_log(E), M, &bad_r) > 0) ? 1 : 0;
            h_send[0].stop = local_u;
            h_send[0].n = 0;
            if (cudaMemcpyAsync(d_send, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess ||
                comm_allgather(comm, d_send, d_recv, 8, E->s) ||
                cudaMemcpyAsync(h_recv, d_recv, 8 * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                k31_sync(E->s) != cudaSuccess) return -1;
            int any_u = 0;
            for (int w = 0; w < world; w++) {
                const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * 8);
                if (rw->stop & 1) any_u = 1;
            }
            if (any_u && retries == 0) {
                L.tp2_retries++;
                if (eng_state_load(E, s2p, a) || (D && dsp_state_load(D, d2p, dctx0))) return -1;
                const double tr0 = sv_now();
                int rx2 = 0;
                if (s8_tier_2pass_stage_verify_misses(E->m, E->s, &rx2) != K31_OK) return -1;
                const double drt = sv_now() - tr0;
                retry_s += drt;
                L.tp2_prom_s += drt;
                L.tp2_x2_prom += rx2;
                continue;
            }
            break;
        }
        if (D && dsp_commit(D, M)) return -1;
        const double ver_dt = (sv_now() - t_pr1) - retry_s;
        if (ver_dt > 0.0) L.tp2_ver_s += ver_dt;
        return 0;
    };
    auto saves_at = [&](sv_lane& L, int at) -> int {
        int sp = 0;
        while (pool && L.sk < L.pw.nsave && L.pw.save_pos[L.sk] == at) {
            if (eng_state_save(E, sbuf[L.pw.save_buf[L.sk]], &sp)) return -1;
            if (D && dsp_state_save(D, dbuf[L.pw.save_buf[L.sk]])) return -1;
            if (rank == 0) pool_snap_saved(&PL, L.plan.slot, L.pw.save_buf[L.sk]);      // the planner may share / load it from now on
            L.sk++;
        }
        return 0;
    };
    auto x_admit = [&](int l) {      // the plan: save the live state, copy pages, the table, the state to resume from, the dense region
        sv_lane& L = lanes[(size_t)l];
        park_cur();
        int fail = 0, sp = 0;
        const sv_pw& w = L.pw;
        if (pool) {
            if (w.save_live >= 0) { fail = eng_state_save(E, sbuf[w.save_live], &sp); if (!fail && D) fail = dsp_state_save(D, dbuf[w.save_live]); }
            if (!fail && two_pass_sup && !(L.job.flags & 16)) {
                int any_tp2 = 0;
                for (int i = 0; i < NLANE; i++) if (i != l && lanes[(size_t)i].phase != SV_L_FREE && (lanes[(size_t)i].job.flags & 16)) any_tp2 = 1;
                if (!any_tp2) {
                    if (s8_tier_2pass_restore_all(E->m, E->s)) fail = 1;
                    else xl_tp2(L.job.job_id, l, 1);
                }
            }
            if (!fail) {
                // Revoke any decode-bound Free-KV X2 slabs (and dependent ARQ residuals) BEFORE copying or writing KV pages!
                std::vector<uint64_t> safe_fbm = L.free_bmap;
                auto mask_pg = [&](int pg) {
                    if (pg >= 0 && pg < E->pool_np && (size_t)(pg >> 6) < safe_fbm.size())
                        safe_fbm[(size_t)(pg >> 6)] &= ~(1ULL << (pg & 63));
                };
                for (int ti = 0; ti < w.ntbl && (size_t)ti < L.tbl.size(); ti++) mask_pg(L.tbl[(size_t)ti]);
                for (int c = 0; c < w.ncopy; c++) { mask_pg(w.copy_src[c]); mask_pg(w.copy_dst[c]); }
                for (int i = 0; i < NLANE; i++) {
                    if (i != l && lanes[(size_t)i].phase != SV_L_FREE) {
                        for (size_t ti = 0; ti < lanes[(size_t)i].tbl.size(); ti++) mask_pg(lanes[(size_t)i].tbl[ti]);
                    }
                }
                eng_pf_x2_kv_update(E, safe_fbm.empty() ? 0 : &safe_fbm[0], (int)safe_fbm.size(), w.load == POOL_LOAD_COLD ? 1 : 0, 1);
            }
            for (int c = 0; c < w.ncopy && !fail; c++) fail = eng_pool_copy_page(E, w.copy_src[c], w.copy_dst[c]);
            if (!fail) fail = eng_pool_set_table(E, L.tbl.empty() ? 0 : &L.tbl[0], w.ntbl);
            if (!fail) {
                if (w.load == POOL_LOAD_COLD) eng_reset(E);
                else if (w.load >= 0) { fail = eng_state_load(E, sbuf[w.load], w.start); if (!fail && D) fail = dsp_state_load(D, dbuf[w.load], w.start); }
                else if (E->pos != w.start) { fprintf(stderr, "[rank %d] serve: pool: live state at %d, plan %d\n", rank, E->pos, w.start); fail = 1; }
            }
            if (!fail && w.dense > 0) fail = eng_pool_dense(E, w.dense);
            L.from = w.load == POOL_LOAD_COLD ? 0 : w.start;
        } else {
            if (two_pass_sup && !(L.job.flags & 16)) {
                int any_tp2 = 0;
                for (int i = 0; i < NLANE; i++) if (i != l && lanes[(size_t)i].phase != SV_L_FREE && (lanes[(size_t)i].job.flags & 16)) any_tp2 = 1;
                if (!any_tp2) {
                    if (s8_tier_2pass_restore_all(E->m, E->s)) fail = 1;
                    else xl_tp2(L.job.job_id, l, 1);
                }
            }
            eng_pf_x2_kv_update(E, 0, 0, L.mode == SV_COLD ? 1 : 0);
            if (L.mode == SV_COLD) eng_reset(E);
            else if (L.mode == SV_SNAP) { fail = eng_state_load(E, snap, L.start); if (!fail && D) fail = dsp_state_load(D, dsnap, L.start); }
            else if (E->pos != L.start) fail = 1;
            L.from = L.mode == SV_COLD ? 0 : L.start;
        }
        L.from0 = L.from;      // the pool's resume row or the non-pool start
        L.sk = 0; L.parked = 0;
        cur = l; mden_owner = l;
        if (!fail) fail = saves_at(L, L.from);      // S3: the state the job starts from, before any row is read
        if (fail) die("admission", &L);
        L.phase = SV_L_PREFILL;
        L.gen = 0; L.reason = K31_SV_R_LENGTH; L.cancel = 0; L.steps = L.drafted = L.accepted = L.mbsteps = L.tree_steps = L.tree_rescues = L.tree_rescue_toks = 0; L.draft_s = 0; L.mbset = 0;
        L.tp2_chunks = L.tp2_drafted = L.tp2_accepted = L.tp2_x2_prom = L.tp2_arq_prom = L.tp2_retries = 0;
        L.tp2_tree_chunks = L.tp2_rescues = L.tp2_rescue_toks = L.tp2_skip_cands = L.tp2_skip_chunks = L.tp2_skip_toks = 0;
        L.tp2_pfc_hits = L.tp2_pfc_misses = L.tp2_pfc_waves = 0;
        L.tp2_p1_steps = L.tp2_p1_gen = L.tp2_p2_steps = 0;
        L.tp2_split_backoff = 0;
        L.tp2_draft_s = L.tp2_prom_s = L.tp2_ver_s = 0.0;
        if (two_pass_sup && !(L.job.flags & 16)) {
            int any_tp2 = 0;
            for (int i = 0; i < NLANE; i++) if (i != l && lanes[(size_t)i].phase != SV_L_FREE && (lanes[(size_t)i].job.flags & 16)) any_tp2 = 1;
            if (!any_tp2) {
                if (s8_tier_2pass_restore_all(E->m, E->s)) die("2pass arena restore", &L);
                xl_tp2(L.job.job_id, l, 1);
            }
        } else if (two_pass_sup && (L.job.flags & 16)) {
            if (s8_tier_2pass_enter_job(E->m, E->s)) die("2pass enter job", &L);
        }
        const int nvme_tiered = (E->m && E->m->s8 && E->m->s8->total_cold_experts > 0) ? 1 : 0;
        dsp_tree_gate_init(&L.tgate, dsp_get_qkind(D), L.job.temperature > 0.0f, L.ids.empty() ? 0 : &L.ids[0], (int)L.ids.size(), nvme_tiered);
        L.t0 = sv_now();
        // the job's matcher, on every rank at this item: compiled here or copied from
        // the rank's cache (host/gram.cpp). A rank that cannot start one goes on without: its rows carry the error word
        // and the gathered rows end the job at its first step (host/gramstep.h). Never a reason to stop the engine
        if (L.d_vis) { cudaFree(L.d_vis); L.d_vis = 0; }
        L.vis_spans.clear();
        if (!L.vis_imgs.empty()) {
            const double tv0 = sv_now();
            int tot_v = 0;
            for (size_t vi = 0; vi < L.vis_imgs.size(); vi++) {
                const k31_sv_vis_img& im = L.vis_imgs[vi];
                k31_vis_span sp; sp.tok_pos0 = im.tok_pos0; sp.n_toks = im.n_vis_toks; sp.emb_off = tot_v; sp.rsv = 0;
                L.vis_spans.push_back(sp);
                tot_v += im.n_vis_toks;
            }
            if (cudaMalloc((void**)&L.d_vis, (size_t)tot_v * K31_H * sizeof(BF16)) != cudaSuccess) die("vision d_vis alloc", &L);
            int lru_hits = 0;
            if (rank == vis_rank) {
                if (!V && !vis_ondemand) die("vision encoder missing on vis_rank", &L);
                k31_vision* V_od = 0;
                double t_od_load = 0.0;
                size_t p_off = 0;
                int v_off = 0;
                for (size_t vi = 0; vi < L.vis_imgs.size(); vi++) {
                    const k31_sv_vis_img& im = L.vis_imgs[vi];
                    const size_t p_cnt = (size_t)im.t * (size_t)im.h * (size_t)im.w;
                    const size_t v_elems = (size_t)im.n_vis_toks * K31_H;
                    int hit_idx = -1;
                    if (im.sha64 != 0) {
                        for (size_t ci = 0; ci < vis_lru.size(); ci++) {
                            if (vis_lru[ci].sha64 == im.sha64 && vis_lru[ci].n_toks == im.n_vis_toks) { hit_idx = (int)ci; break; }
                        }
                    }
                    BF16* d_dst = L.d_vis + (size_t)v_off * K31_H;
                    if (hit_idx >= 0) {
                        vis_lru[(size_t)hit_idx].tick = ++vis_lru_tick;
                        if (cudaMemcpyAsync(d_dst, vis_lru[(size_t)hit_idx].emb.data(), v_elems * 2, cudaMemcpyHostToDevice, E->s) != cudaSuccess)
                            die("vision lru copy", &L);
                        lru_hits++;
                    } else {
                        if (p_off + p_cnt > L.vis_patches.size() / K31_VIS_PATCH_DIM) die("vision patch buffer short", &L);
                        k31_vision* V_use = V;
                        if (!V_use) {
                            if (!V_od) {
                                const double tl0 = sv_now();
                                if (k31_sync(E->s) != cudaSuccess) die("vision pre-load sync", &L);
                                V_od = k31_vision_load(vis_path, E->cb);
                                if (!V_od) die("vision on-demand load", &L);
                                t_od_load = sv_now() - tl0;
                            }
                            V_use = V_od;
                        }
                        k31_vis_thw thw = {im.t, im.h, im.w};
                        const BF16* p_src = (const BF16*)(L.vis_patches.data() + p_off * K31_VIS_PATCH_DIM);
                        if (k31_vision_encode(V_use, p_src, 0, &thw, 1, d_dst, E->s)) die("k31_vision_encode", &L);
                        if (im.sha64 != 0 && v_elems * 2 <= (VIS_LRU_CAP / 2)) {
                            while (!vis_lru.empty() && (vis_lru.size() >= 16 || vis_lru_bytes + v_elems * 2 > VIS_LRU_CAP)) {
                                size_t old_i = 0;
                                for (size_t ci = 1; ci < vis_lru.size(); ci++) if (vis_lru[ci].tick < vis_lru[old_i].tick) old_i = ci;
                                vis_lru_bytes -= vis_lru[old_i].emb.size() * 2;
                                vis_lru.erase(vis_lru.begin() + (long)old_i);
                            }
                            sv_vis_lru_item ent;
                            ent.sha64 = im.sha64; ent.n_toks = im.n_vis_toks; ent.tick = ++vis_lru_tick;
                            ent.emb.resize(v_elems);
                            if (cudaMemcpyAsync(ent.emb.data(), d_dst, v_elems * 2, cudaMemcpyDeviceToHost, E->s) == cudaSuccess &&
                                k31_sync(E->s) == cudaSuccess) {
                                vis_lru_bytes += v_elems * 2;
                                vis_lru.push_back(std::move(ent));
                            }
                        }
                    }
                    p_off += p_cnt;
                    v_off += im.n_vis_toks;
                }
                if (V_od) {
                    if (k31_sync(E->s) != cudaSuccess) die("vision on-demand unload sync", &L);
                    k31_vision_free(V_od);
                    fprintf(stderr, "[rank %d] vision on-demand: loaded in %.1f ms, encoded %zu image(s) (%d lru hits), unloaded ~900 MiB VRAM\n",
                            rank, 1000.0 * t_od_load, L.vis_imgs.size(), lru_hits);
                }
                std::vector<uint16_t>().swap(L.vis_patches);
            } else {
                if (cudaMemsetAsync(L.d_vis, 0, (size_t)tot_v * K31_H * sizeof(BF16), E->s) != cudaSuccess) die("vision d_vis zero", &L);
            }
            if (comm_allreduce_bf16(comm, L.d_vis, (size_t)tot_v * K31_H, E->s) || k31_sync(E->s) != cudaSuccess)
                die("vision embedding broadcast", &L);
            if (rank == 0) {
                fprintf(stderr, "[serve] job %d lane %d: vision ready for %zu uncached image(s) (%d visual tokens) in %.2f ms (encoder rank %d)\n",
                        L.job.job_id, l, L.vis_imgs.size(), tot_v, 1000.0 * (sv_now() - tv0), vis_rank);
                fflush(stderr);
            }
            (void)lru_hits;
        }
        L.gm = 0; L.gdrafts = 0; L.grows = 0; L.gt[0] = L.gt[1] = L.gt[2] = L.gt[3] = 0;
        L.xst = (!(L.job.flags & 8) && (L.job.flags & K31_SV_F_NO_TOOLS)) ? sv_xtml_init(L.ids) : SV_XT_OFF;
        if (L.job.flags & 8) {
            k31_sv_gram gh; memset(&gh, 0, sizeof gh);
            const size_t gn = L.gblob.size() > sizeof gh ? L.gblob.size() - sizeof gh : 0;
            if (gn) memcpy(&gh, L.gblob.data(), sizeof gh);
            L.gdrafts = gh.flags & 1;      // job data: the same on every rank, whatever the compile says
            char ge[320]; snprintf(ge, sizeof ge, "its bytes are no grammar");
            gram_stats s0, s1; gram_stat(&s0);
            const double tg = sv_now();
            if (gn && gh.text_bytes == gn) L.gm = gram_start(L.gblob.data() + sizeof gh, gn, ge, sizeof ge);
            gram_stat(&s1);
            if (char* nl = strchr(ge, '\n')) *nl = 0;      // (the library's message has more lines: the first says what and where)
            if (!L.gm) fprintf(stderr, "[rank %d] serve: job %d lane %d: no grammar on this rank (%s): its rows carry the error word\n", rank, L.job.job_id, l, ge);
            if (rank == 0) fprintf(stderr, "[serve] job %d lane %d: grammar of %zu bytes, %s in %.2f ms, drafts %s\n", L.job.job_id, l, gn,
                                   !L.gm ? "not started" : s1.hits > s0.hits ? "from the cache" : "compiled", 1000 * (sv_now() - tg), L.gdrafts ? "allowed" : "off");
        }
        if (rank == 0) {
            L.fed.assign(L.ids.begin(), L.ids.begin() + L.from);
            L.eval_dump = 0;
            L.eval_asst.clear();
            if ((L.job.flags & 1) && L.from0 == 0 && L.n >= 2 && L.n <= 8192 && access("/log/eval_hid_enable", F_OK) == 0) {
                int want_cap = L.n <= 2048 ? 2048 : 8192;
                if (want_cap > eval_fh_cap) {
                    if (d_eval_fh) { cudaFree(d_eval_fh); d_eval_fh = 0; eval_fh_cap = 0; }
                    if (cudaMalloc((void**)&d_eval_fh, (size_t)want_cap * K31_H * 2) == cudaSuccess) eval_fh_cap = want_cap;
                }
                if (d_eval_fh && L.n - 1 <= eval_fh_cap) {
                    L.eval_dump = 1;
                    if (FILE* dfp = fopen("/log/eval_hid_decode", "r")) {
                        char dbuf_m[32] = "";
                        if (fgets(dbuf_m, sizeof dbuf_m, dfp) && strstr(dbuf_m, "noskip")) L.eval_dump = 3;
                        else L.eval_dump = 2;
                        fclose(dfp);
                        sv_build_xtml_asst_mask(L.ids, &L.eval_asst);
                    }
                }
            }
        }
        if (XL && front >= 0) sv_event(front, K31_SV_XSTART, L.from, L.n, 0, L.job.job_id, l);      // the panel: the prompt starts
    };
    auto x_prefill = [&](int l, int a, int b, int pre_mode = 0) {      // rows [a, b) of the prompt; b == n - 1 ends the prefill
        sv_lane& L = lanes[(size_t)l];
        activate(l);
        if (a != L.from || b < a || b > L.n - 1) die("prefill order", &L);
        if ((pre_mode & 16) && two_pass_sup) {
            if (s8_tier_2pass_restore_all(E->m, E->s)) die("2pass eval cold restore", &L);
            xl_tp2(L.job.job_id, l, 1);
        }
        const int dec_mode = pre_mode & 15;
        if (dec_mode > 0) {
            if (L.d_vis && !L.vis_spans.empty()) eng_bind_vision(E, L.d_vis, L.vis_spans.data(), (int)L.vis_spans.size());
            const int rc_ev = (b > a) ? seg_eval_dec(L, a, b, dec_mode) : 0;
            eng_bind_vision(E, 0, 0, 0);
            if (rc_ev) die("eval decode chunk", &L);
        } else {
            // the rows (a cold start with a one-token prompt still begins the drafter's context)
            if (XL) eng_xlive_prefill(E, 1);
            const double txl = sv_now();
            if ((b > a || (a == 0 && L.n - 1 == 0)) && seg(L, a, b, (pre_mode & 32) != 0)) die("prefill", &L);
            if (XL) { eng_xlive_prefill(E, 0); xl_chunk(L, l, a, b, sv_now() - txl); }
        }
        if (saves_at(L, b)) die("state save", &L);
        L.from = b;
        if (rank == 0) L.fed.insert(L.fed.end(), L.ids.begin() + a, L.ids.begin() + b);
        if (b < L.n - 1) return;
        if (rank == 0 && L.eval_dump && d_eval_fh && L.n > 1) {
            const size_t n_bytes = (size_t)(L.n - 1) * K31_H * 2;
            std::vector<uint8_t> hbuf(n_bytes);
            if (cudaMemcpyAsync(hbuf.data(), d_eval_fh, n_bytes, cudaMemcpyDeviceToHost, E->s) == cudaSuccess && k31_sync(E->s) == cudaSuccess) {
                mkdir("/log/eval_hid", 0755);
                char ptmp[256], pdst[256];
                snprintf(ptmp, sizeof ptmp, "/log/eval_hid/job_%d.bin.tmp", L.job.job_id);
                snprintf(pdst, sizeof pdst, "/log/eval_hid/job_%d.bin", L.job.job_id);
                FILE* fp = fopen(ptmp, "wb");
                if (fp) {
                    const size_t wr = fwrite(hbuf.data(), 1, n_bytes, fp);
                    fclose(fp);
                    if (wr == n_bytes) rename(ptmp, pdst);
                    else unlink(ptmp);
                }
            }
            L.eval_dump = 0;
        }
        if (!pool) {      // the state at "prompt - 1"
            int sp = 0;
            if (eng_state_save(E, snap, &sp) || (D && dsp_state_save(D, dsnap))) die("prefill state save", &L);
            if (rank == 0) { snap_ids.assign(L.ids.begin(), L.ids.begin() + (L.n - 1)); snap_pos = sp; snap_ok = 1; live_ok = 0; }
        }
        if (L.d_vis) { cudaFree(L.d_vis); L.d_vis = 0; }
        L.vis_spans.clear(); L.vis_imgs.clear(); std::vector<uint16_t>().swap(L.vis_patches);
        L.phase = SV_L_DECODE;
        L.y = L.ids[(size_t)L.n - 1];
        if (COPY_N > 0) {
            int common = 0;
            if (L.cp.to > 0 && !L.seq.empty()) {
                const int lim = (int)L.seq.size() < L.n ? (int)L.seq.size() : L.n;
                while (common < lim && L.seq[(size_t)common] == L.ids[(size_t)common]) common++;
            }
            L.seq.assign(L.ids.begin(), L.ids.begin() + L.n);
            // Reuse existing 128K/256K hash chains when multi-turn / tool continuation extends the same prefix!
            if (common > 0 && L.cp.to > 0 && L.cp.to - common <= 16) L.cp.rollback_to(common);
            else L.cp.reset();
            L.cp.skel_steps = L.cp.skel_kept = L.cp.skel_grafts = 0;
        }
        L.copy_steps = L.copy_kept = 0;
        if (rank == 0) sv_event(front, K31_SV_PREFILLED, L.start, L.n, sv_now() - L.t0, L.job.job_id, l);
        L.t1 = sv_now();
    };
    const int tp8_fast_dec = !(getenv("K31_TP8_FAST") && atoi(getenv("K31_TP8_FAST")) == 0);
    const int gpu_samp_on  = !(getenv("K31_GPU_SAMP") && atoi(getenv("K31_GPU_SAMP")) == 0);
    const int fuse_sync_on = !(getenv("K31_FUSE_SYNC") && atoi(getenv("K31_FUSE_SYNC")) == 0);
    const int skel_graft_on = (getenv("K31_SV_SKEL_GRAFT") && atoi(getenv("K31_SV_SKEL_GRAFT")) > 0) ? 1 : 0;
    const int SV_BURST     = getenv("K31_SV_BURST") ? atoi(getenv("K31_SV_BURST")) : 4;
    auto x_decode = [&](int l, int want_tree, int k_2pass = 24, int cancel_w = 0) {      // one step of a lane (DSpark: drafts, then the verify rows; or TP4 2-pass chunk)
        sv_lane& L = lanes[(size_t)l];
        activate(l);
        const k31_sv_job* j = &L.job;
        const int sampling = j->temperature > 0, ss = spec_samp(j);
        // "the job has a grammar" is job data, the same on every rank, and it alone
        // decides the step's shape: no drafts when the front said so, the logits on the host and full rows also when
        // greedy. What this rank's matcher says changes only what this rank writes into its own rows (host/gramstep.h:
        // the caller's plan); a lane without a grammar runs the statements it ran before
        const int gram = (j->flags & 8) != 0;
        if (E->pos + 1 > E->Cmax) { L.reason = K31_SV_R_CONTEXT; L.phase = SV_L_DONE; return; }

        if (two_pass_sup && !gram && (j->flags & 16)) {
            void* s2p = snap;
            void* d2p = dsnap;
            if (!pool) {
                if (!tp2_snap && (cudaMalloc(&tp2_snap, stb ? stb : 16) != cudaSuccess ||
                                  cudaMalloc(&tp2_dsnap, dsb ? dsb : 16) != cudaSuccess))
                    die("2pass snapshot alloc", &L);
                s2p = tp2_snap;
                d2p = tp2_dsnap;
            }
            const int ov_step = ((uint32_t)k_2pass >> 30) ? (((uint32_t)k_2pass >> 30) & 1u) : TWO_PASS_OVERLAP;
            const int br_cap = (k_2pass >> 16) & 0x3FFF;
            const int k_raw = k_2pass & 0xFFFF;
            const int pos_chunk0 = E->pos;
            const int dctx_chunk0 = D ? dsp_ctx_len(D) : 0;
            const int32_t y_chunk0 = L.y;
            int sp_dummy = 0;
            if (eng_state_save(E, s2p, &sp_dummy) || (D && dsp_state_save(D, d2p))) die("2pass state save", &L);
            s8_tier_2pass_set_overlap(ov_step);
            if (!ov_step) s8_tier_2pass_pfc_clear(E->m);
            uint64_t pfc_h0 = 0, pfc_m0 = 0, pfc_w0 = 0;
            s8_tier_2pass_pfc_stats(&pfc_h0, &pfc_m0, &pfc_w0);
            s8_tier_2pass_draft_begin(br_cap);

            int K_lim = (k_raw >= 4 && k_raw <= 128) ? k_raw : 16;
            const int rem_tok = j->max_tokens - L.gen;
            const int rem_ctx = E->Cmax - pos_chunk0;
            if (K_lim > rem_tok) K_lim = rem_tok;
            if (K_lim > rem_ctx) K_lim = rem_ctx;
            if (K_lim < 1) { L.reason = K31_SV_R_LENGTH; L.phase = SV_L_DONE; return; }

            // Phase 1: Silent fast 1-pass draft (up to K_lim tokens) recording exact routed expert picks + GPU Top-3 margins
            extern int dsp_draft_at(k31_dsp* D, int ctx_pos, int32_t anchor, int32_t* drafts, float* conf);
            auto tp2_dsp_prepare = [&]() {
                if (!D) return;
                if (sampling && j->temperature > 0.0f) dsp_set_target_gumbel(D, j->seed, 1.0f / j->temperature);
                else dsp_set_sample(D, 0, 0.0f);
            };
            auto reduce_global_top3 = [&](int r, size_t ex_b, int32_t chosen_t,
                                          int32_t* out_alt1, float* out_m1, int32_t* out_alt2, float* out_m2) {
                *out_alt1 = -1; *out_alt2 = -1;
                *out_m1 = 1e9f; *out_m2 = 1e9f;
                struct idv { int32_t id; float v; };
                idv pool_c[64];
                int np = 0;
                if (!sampling) {
                    for (int w = 0; w < world; w++) {
                        const tp2_top3_pkt* pk = (const tp2_top3_pkt*)((const char*)h_recv + (size_t)w * ex_b);
                        if (r < pk->nrows) {
                            for (int c = 0; c < 3 && np < 64; c++) pool_c[np++] = {pk->row[r].id[c], pk->row[r].v[c]};
                        }
                    }
                } else {
                    for (int w = 0; w < world; w++) {
                        const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * ex_b) + r;
                        for (int c = 0; c < 3 && c < rw->n && np < 64; c++) pool_c[np++] = {rw->id[c], rw->v[c]};
                    }
                }
                if (np < 2) return;
                std::sort(pool_c, pool_c + np, [](const idv& a, const idv& b) {
                    return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
                });
                float v_top = pool_c[0].v;
                for (int i = 0; i < np; i++) {
                    if (pool_c[i].id == chosen_t) { v_top = pool_c[i].v; break; }
                }
                for (int i = 0; i < np; i++) {
                    if (pool_c[i].id == chosen_t) continue;
                    if (*out_alt1 < 0) {
                        *out_alt1 = pool_c[i].id;
                        *out_m1 = v_top > pool_c[i].v ? (v_top - pool_c[i].v) : 0.0f;
                    } else if (*out_alt2 < 0 && pool_c[i].id != *out_alt1) {
                        *out_alt2 = pool_c[i].id;
                        *out_m2 = v_top > pool_c[i].v ? (v_top - pool_c[i].v) : 0.0f;
                        break;
                    }
                }
            };

            const double t_dr0 = sv_now();
            int32_t draft_toks[128];
            int32_t draft_alt1[128], draft_alt2[128];
            float   draft_m1[128],   draft_m2[128];
            int32_t draft_cont[128][4];
            int32_t draft_alt2_cont[128];
            int8_t  draft_ncont[128];
            int8_t  draft_93_ncont[128];
            int8_t  draft_93_alt2[128];
            memset(draft_ncont, 0, sizeof(draft_ncont));
            memset(draft_93_ncont, 0, sizeof(draft_93_ncont));
            memset(draft_93_alt2, 0, sizeof(draft_93_alt2));
            for (int i = 0; i < 128; i++) {
                draft_alt1[i] = draft_alt2[i] = draft_alt2_cont[i] = -1;
                draft_m1[i] = draft_m2[i] = 1e9f;
            }
            int n_draft = 0;
            int K_eff = K_lim;
            int n_early_unc = 0;
            int all_hi_conf = 1;
            int consec_hi_conf = 0;
            int draft_has_stop = 0;
            float sum_m1_run = 0.0f;
            float surv_p = 1.0f;
            int32_t dy = y_chunk0;
            uint8_t dxst = L.xst;
            int draft_cancel = 0;
            k31_dsp_tree_gate dgate = L.tgate;
            const int want_stree = (E->spec_on && !E->mla_expanded && TWO_PASS_MT > 0.0f) ? 1 : 0;
            const int want_top3  = (!sampling && (want_stree || TWO_PASS_SKIP_M > 0.0f || TWO_PASS_UNC > 0)) ? 1 : 0;
            const int warm_byp_ok = (L.start > 0) ? (L.tp2_chunks >= 1) : (L.tp2_chunks >= 1 && L.tp2_drafted >= 12);
            const int allow_early_split = (!sampling && TWO_PASS_SKIP_M > 0.0f && L.tp2_split_backoff == 0 && warm_byp_ok) ? 1 : 0;
            const int min_byp_n = TWO_PASS_DYNSEG ? 8 : 9;
            auto margin_to_q4 = [&](float m1) -> uint8_t {
                if (!TWO_PASS_UNC) return 4u;
                return (m1 < 0.85f) ? 5u : 4u;
            };
            auto m1_to_surv_p = [](float m1) -> float {
                if (m1 >= 2.20f) return 0.995f;
                if (m1 >= 1.30f) return 0.975f;
                if (m1 >= 0.80f) return 0.935f;
                if (m1 >= 0.45f) return 0.840f;
                if (m1 >= 0.20f) return 0.700f;
                return 0.560f;
            };

            const size_t seq_chunk0 = L.seq.size();
            int chunk_all_copied = (TWO_PASS_COPY && COPY_N > 0 && seq_chunk0 > 0) ? 1 : 0;
            long chunk_cp_steps = 0, chunk_cp_kept = 0;

            while (n_draft < K_eff) {
                const int d_left = K_eff - n_draft - 1;
                const int d_room = E->Cmax - E->pos - 1;
                if (d_room < 0) break;

                int32_t cp_dd[K31_SV_TMAX + 1];
                k31_spec_tree cp_tree;
                int cp_avail = 0, cp_nd = 0, cp_is_tree = 0, cp_glen = 0;
                if (TWO_PASS_COPY && COPY_N > 0 && d_left > 0 && d_room > 0 && !L.seq.empty()) {
                    int cp_base = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
                    if (cp_base > d_left) cp_base = d_left;
                    if (cp_base > d_room) cp_base = d_room;
                    const int strict_sp = (getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0) ? 1 : 0;
                    const int can_ext = (COPY_EXT > 0 && tmax >= K31_DSP_BLOCK + 1 && !strict_sp) ? 1 : 0;
                    if (can_ext && cp_base > 0) {
                        // Request up to d_left + 1 (max 16) tokens so we can ALSO verify whether Pass-1's bonus token matches the copy!
                        int cp_req = (d_left + 1 <= K31_SV_TMAX) ? (d_left + 1) : K31_SV_TMAX;
                        if (cp_req > d_room + 1) cp_req = d_room + 1;
                        int cp_tree_sp = (K31_SV_TMAX - 1 < d_left) ? (K31_SV_TMAX - 1) : d_left;
                        if (cp_tree_sp > d_room) cp_tree_sp = d_room;
                        const int can_cp_tr = (!sampling && !E->mla_expanded && cp_tree_sp >= 5) ? 1 : 0;
                        const int tr_lim = (cp_tree_sp + 1 <= K31_SV_TMAX) ? (cp_tree_sp + 1) : K31_SV_TMAX;
                        memset(&cp_tree, 0, sizeof(cp_tree));
                        for (int qi = 0; qi < K31_TREE_MAX; qi++) cp_tree.par_qslot[qi] = -1;
                        int tr_M = 0, tr_sp = 0;
                        const int allow_sk = (!sampling && !strict_sp && L.cp.is_resp_code_context(&L.seq[0], (int)L.seq.size())) ? 1 : 0;
                        cp_avail = L.cp.draft_plus(&L.seq[0], (int)L.seq.size(), cp_base, cp_req,
                                                   /*allow_short=*/1, can_cp_tr, tr_lim,
                                                   cp_dd, &cp_glen, &tr_M, &tr_sp,
                                                   cp_tree.tokens, cp_tree.parents, cp_tree.depth,
                                                   allow_sk, allow_sk && skel_graft_on);
                        if (cp_avail > 0) {
                            if (tr_M > tr_sp && tr_M <= K31_SV_TMAX) {
                                cp_tree.M = tr_M;
                                cp_tree.spine_len = tr_sp;
                                cp_nd = tr_sp - 1;
                                cp_is_tree = 1;
                            } else {
                                cp_nd = cp_avail;
                                if (cp_nd > d_left) cp_nd = d_left;
                                if (cp_nd > d_room) cp_nd = d_room;
                                if (cp_nd > K31_SV_TMAX - 1) cp_nd = K31_SV_TMAX - 1;
                            }
                        }
                    } else if (cp_base > 0) {
                        cp_avail = L.cp.draft(&L.seq[0], (int)L.seq.size(), cp_base, cp_dd);
                        cp_nd = cp_avail;
                        if (cp_nd > 0) cp_glen = COPY_N;
                    }
                }
                if (cp_nd <= 0) chunk_all_copied = 0;

                const int d_wt = D ? dsp_tree_gate_want(&dgate, TREE_MODE) : 0;
                const int d_tree = cp_is_tree || (cp_nd == 0 && D && d_wt && tmax > 1 && !E->mla_expanded);

                if (d_tree) {
                    int32_t dpath[K31_SV_TMAX], dp[K31_SV_TMAX], dc[K31_SV_TMAX];
                    uint8_t row_q4[K31_SV_TMAX];
                    const int base_ptmax = (!sampling && TWO_PASS_DUALBR && d_left >= 7) ? 14 : 12;
                    const int eff_tmax = (tmax == K31_DSP_BLOCK + 1 && !(getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0)) ? base_ptmax : tmax;
                    int tree_tmax = eff_tmax <= K31_SV_TMAX ? eff_tmax : K31_SV_TMAX;
                    if (d_left <= 0) tree_tmax = 1;
                    if (tree_tmax > d_room + 1) tree_tmax = d_room + 1;
                    k31_spec_tree tree;
                    if (cp_is_tree) {
                        tree = cp_tree;
                    } else {
                        tp2_dsp_prepare();
                        if (dsp_draft_tree(D, dy, tree_tmax, adapt, dsp_cost, 0, 0, &tree)) die("2pass tree draft", &L);
                        const int strict_sp2 = (getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0) ? 1 : 0;
                        if (skel_graft_on && !strict_sp2 && TWO_PASS_COPY && COPY_N > 0 && !sampling && tree.M < tree_tmax &&
                            !L.seq.empty() && L.cp.is_resp_code_context(&L.seq[0], (int)L.seq.size())) {
                            int glim = tree.M <= 8 ? (tree_tmax < 8 ? tree_tmax : 8) : tree_tmax;
                            if (glim > d_left + 1) glim = d_left + 1;
                            if (glim > d_room + 1) glim = d_room + 1;
                            int32_t sk_d[K31_SV_TMAX];
                            if (glim > tree.M) {
                                const int sk_k = L.cp.draft_skel_branch(&L.seq[0], (int)L.seq.size(), /*p_req=*/3, K31_SV_TMAX - 1, sk_d);
                                if (sk_k >= 3) {
                                    int cur = 0, r = 0;
                                    for (; r < sk_k; r++) {
                                        int hit = -1;
                                        for (int ci = cur + 1; ci < tree.M; ci++) {
                                            if (tree.parents[ci] == cur && tree.tokens[ci] == sk_d[r]) { hit = ci; break; }
                                        }
                                        if (hit >= 0) cur = hit; else break;
                                    }
                                    if (r < sk_k) {
                                        int added = 0;
                                        while (r < sk_k && tree.M < glim) {
                                            const int nid = tree.M++;
                                            tree.tokens[nid] = sk_d[r++];
                                            tree.parents[nid] = cur;
                                            tree.depth[nid] = tree.depth[cur] + 1;
                                            tree.par_qslot[nid] = -1;
                                            tree.qprob[nid] = 0.0f;
                                            cur = nid;
                                            added++;
                                        }
                                        if (added > 0) L.cp.skel_grafts++;
                                    }
                                }
                            }
                        }
                    }
                    const int T = tree.M, dpos0 = E->pos;
                    size_t xb = 8;
                    sv_stage_xmask(E, dxst, tree.tokens, tree.parents, T);
                    if (fuse_sync_on && ((sampling && gpu_samp_on) || (!sampling && want_top3))) {
                        double fw_tw0 = 0.0, fw_tw1 = 0.0;
                        if (eng_forward_async_begin(E, tree.tokens, tree.parents, T, 0, dp, &fw_tw0, &fw_tw1)) die("2pass tree step", &L);
                        const int pfc_rdy_flag = (ov_step && s8_tier_2pass_poll_pfc_ready(E->m) > 0) ? 4 : 0;
                        const int32_t local_stop = ((rank == 0 && L.cancel) ? 1 : 0) | pfc_rdy_flag;
                        if (sampling) {
                            sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                    local_stop, T, 0, 0, 0, 0, 0, (sv_step*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft samp gpu", &L);
                            xb = sizeof(sv_step) * T;
                        } else {
                            sv_k_fill_shard_top3<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank,
                                                                      local_stop, T, (tp2_top3_pkt*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft top3 gpu", &L);
                            xb = offsetof(tp2_top3_pkt, row) + sizeof(tp2_row_top3) * (size_t)T;
                        }
                        if (comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                            cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            eng_forward_async_finish(E, T, dp, fw_tw0, fw_tw1)) die("2pass draft exchange", &L);
                    } else {
                        if (eng_forward_tree(E, tree.tokens, tree.parents, T, 0, dp)) die("2pass tree step", &L);
                        const int pfc_rdy_flag = (ov_step && s8_tier_2pass_poll_pfc_ready(E->m) > 0) ? 4 : 0;
                        const int32_t local_stop = ((rank == 0 && L.cancel) ? 1 : 0) | pfc_rdy_flag;
                        h_send[0].stop = local_stop;
                        h_send[0].n = 0;
                        int d_send_ready = 0;
                        if (sampling && gpu_samp_on) {
                            sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                    local_stop, T, 0, 0, 0, 0, 0, (sv_step*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft samp gpu", &L);
                            xb = sizeof(sv_step) * T;
                            d_send_ready = 1;
                        } else if (sampling) {
                            if (cudaMemcpyAsync(h_logit, E->logits, (size_t)T * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                                k31_sync(E->s) != cudaSuccess) die("2pass draft logits", &L);
                            for (int r = 0; r < T; r++) {
                                const uint16_t* hl = h_logit + (size_t)r * VR;
                                for (int i = 0; i < VR; i++) { order[i] = i; uint32_t u = (uint32_t)hl[i] << 16; float f; memcpy(&f, &u, 4); lv[i] = f == f ? f : -INFINITY; }
                                sv_step* hs = h_send + r;
                                if (r) hs->stop = 0;
                                sv_fill(hs, lv, order, rank, j->temperature, 0, VR);
                                hs->mh = 0; hs->gerr = 0; hs->grsv = 0;
                            }
                            xb = sizeof(sv_step) * T;
                        } else if (want_top3) {
                            sv_k_fill_shard_top3<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank,
                                                                      local_stop, T, (tp2_top3_pkt*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft top3 gpu", &L);
                            xb = offsetof(tp2_top3_pkt, row) + sizeof(tp2_row_top3) * (size_t)T;
                            d_send_ready = 1;
                        }
                        if ((!d_send_ready && cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess) ||
                            comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                            cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            k31_sync(E->s) != cudaSuccess) die("2pass draft exchange", &L);
                    }
                    if ((((const sv_step*)h_recv)->stop & 1) != 0) { draft_cancel = 1; break; }
                    int all_pfc_rdy = ov_step ? 1 : 0;
                    for (int w = 0; w < world && all_pfc_rdy; w++) {
                        const int32_t st_w = *(const int32_t*)((const char*)h_recv + (size_t)w * xb);
                        if ((st_w & 4) == 0) all_pfc_rdy = 0;
                    }

                    int a = 1;
                    int32_t bonus = 0;
                    dpath[0] = 0;
                    sv_gumbel_rank gr_tree[K31_SV_TMAX];
                    uint8_t gr_tree_ok[K31_SV_TMAX] = {0};
                    if (!sampling) {
                        a = dsp_verify_tree_greedy(&tree, dp, dpath, &bonus);
                    } else {
                        int cnode = 0;
                        for (;;) {
                            const int64_t tpos = (int64_t)dpos0 + tree.depth[cnode] + 1;
                            int ch_node[K31_DSP_TOPK + 1], n_ch = 0;
                            int32_t ch_tok[K31_DSP_TOPK + 1];
                            for (int ci = cnode + 1; ci < T && n_ch <= K31_DSP_TOPK; ci++) {
                                if (tree.parents[ci] == cnode) { ch_node[n_ch] = ci; ch_tok[n_ch] = tree.tokens[ci]; n_ch++; }
                            }
                            sv_gather(cand, h_recv, xb, world, cnode, 0);
                            const sv_gumbel_rank gr = sv_choose_ranked(cand, j, tpos, sv_logz(h_recv, xb, world, cnode));
                            gr_tree[cnode] = gr;
                            gr_tree_ok[cnode] = 1;
                            const int32_t picked = gr.winner;
                            int win = -1;
                            for (int k = 0; k < n_ch; k++) if (ch_tok[k] == picked) { win = k; break; }
                            if (win >= 0) { cnode = ch_node[win]; dpath[a++] = cnode; continue; }
                            bonus = picked;
                            break;
                        }
                    }
                    auto eval_tree_node_tok = [&](int node_idx) -> int32_t {
                        if (!sampling) return dp[node_idx];
                        if (gr_tree_ok[node_idx]) return gr_tree[node_idx].winner;
                        const int64_t tpos_u = (int64_t)dpos0 + tree.depth[node_idx] + 1;
                        sv_gather(cand, h_recv, xb, world, node_idx, 0);
                        gr_tree[node_idx] = sv_choose_ranked(cand, j, tpos_u, sv_logz(h_recv, xb, world, node_idx));
                        gr_tree_ok[node_idx] = 1;
                        return gr_tree[node_idx].winner;
                    };
                    const int dm = a - 1;
                    for (int r = 0; r < dm; r++) dc[r] = tree.tokens[dpath[r + 1]];
                    dc[dm] = bonus;
                    int dkeep = 0, dstop = 0;
                    int32_t dual_xl_rows[K31_SV_TMAX];
                    int n_dual_xl = 0;
                    for (int r = 0; r <= dm && n_draft < K_eff; r++) {
                        const int32_t t = dc[r];
                        const int pnode = dpath[r];
                        int32_t alt1_c = -1, alt2_c = -1;
                        float m1_c = 1e9f, m2_c = 1e9f;
                        if (sampling && gr_tree_ok[pnode]) {
                            alt1_c = gr_tree[pnode].alt1;
                            alt2_c = gr_tree[pnode].alt2;
                            m1_c   = gr_tree[pnode].m1;
                            m2_c   = gr_tree[pnode].m2;
                        } else if (want_top3 || sampling) {
                            reduce_global_top3(pnode, xb, t, &alt1_c, &m1_c, &alt2_c, &m2_c);
                        }
                        if (allow_early_split && all_hi_conf &&
                            r >= 1 && n_draft >= min_byp_n && m1_c < TWO_PASS_SKIP_M &&
                            sum_m1_run >= (TWO_PASS_SKIP_A + 0.15f) * (float)n_draft) {
                            dstop = 1;
                            break;
                        }
                        draft_toks[n_draft] = t;
                        draft_alt1[n_draft] = alt1_c;
                        draft_m1[n_draft]   = m1_c;
                        draft_alt2[n_draft] = alt2_c;
                        draft_m2[n_draft]   = m2_c;
                        row_q4[dkeep]       = margin_to_q4(m1_c);
                        if (TWO_PASS_DUALBR && want_stree &&
                            alt1_c >= 0 && alt1_c < K31_VOCAB && alt1_c != t && m1_c < 1.35f) {
                            int u_alt = -1;
                            for (int ci = pnode + 1; ci < T; ci++) {
                                if (tree.parents[ci] == pnode && tree.tokens[ci] == alt1_c) { u_alt = ci; break; }
                            }
                            if (u_alt > pnode) {
                                int n93 = 0, cur_u = u_alt;
                                while (n93 < 4) {
                                    const int32_t nxt_t = eval_tree_node_tok(cur_u);
                                    if (nxt_t < 0 || nxt_t >= K31_VOCAB) break;
                                    draft_cont[n_draft][n93++] = nxt_t;
                                    if (m1_c < 1.05f && n_dual_xl < K31_SV_TMAX) dual_xl_rows[n_dual_xl++] = cur_u;
                                    int nxt_u = -1;
                                    for (int ci = cur_u + 1; ci < T; ci++) {
                                        if (tree.parents[ci] == cur_u && tree.tokens[ci] == nxt_t) { nxt_u = ci; break; }
                                    }
                                    if (nxt_u < 0) break;
                                    cur_u = nxt_u;
                                }
                                draft_ncont[n_draft]    = (int8_t)n93;
                                draft_93_ncont[n_draft] = (int8_t)n93;
                            }
                            if (alt2_c >= 0 && alt2_c < K31_VOCAB && alt2_c != t && alt2_c != alt1_c && m2_c < 0.70f) {
                                for (int ci = pnode + 1; ci < T; ci++) {
                                    if (tree.parents[ci] == pnode && tree.tokens[ci] == alt2_c) {
                                        const int32_t nxt2 = eval_tree_node_tok(ci);
                                        if (nxt2 >= 0 && nxt2 < K31_VOCAB) {
                                            draft_alt2_cont[n_draft] = nxt2;
                                            draft_93_alt2[n_draft]   = 1;
                                            if (n_dual_xl < K31_SV_TMAX) dual_xl_rows[n_dual_xl++] = ci;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                        if (m1_c < TWO_PASS_SKIP_M) { all_hi_conf = 0; consec_hi_conf = 0; }
                        else                        { consec_hi_conf++; }
                        sum_m1_run += (m1_c < 12.0f ? m1_c : 12.0f);
                        surv_p *= m1_to_surv_p(m1_c);
                        if (!sampling && want_stree && K_lim >= 14 && K_lim <= 16 && n_draft <= 9 &&
                            alt1_c >= 0 && alt1_c != t && m1_c < (TWO_PASS_DYNSEG ? 0.68f : TWO_PASS_MT)) {
                            n_early_unc++;
                            int rsv = n_early_unc >= 2 ? 4 : 3;
                            if (TWO_PASS_DYNSEG) {
                                if (m1_c < 0.35f) rsv = (n_early_unc >= 2) ? 5 : 4;
                                else              rsv = (n_early_unc >= 2) ? 4 : 3;
                            }
                            const int nk = K_lim - rsv > n_draft + 2 ? (K_lim - rsv) : (n_draft + 2);
                            if (nk < K_eff) K_eff = nk;
                        }
                        n_draft++;
                        dkeep++;
                        for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) { dstop = 1; draft_has_stop = 1; }
                        if (dstop || n_draft >= K_eff) { dstop = 1; break; }
                    }
                    if (!dstop && TWO_PASS_DYNSEG && K_lim >= 13) {
                        const int rem_after = K_eff - n_draft;
                        const bool cold_first = (L.start == 0 && L.tp2_chunks == 0);
                        if (sampling && !chunk_all_copied && n_draft >= (cold_first ? 11 : 9) &&
                            (rem_after <= 2 || (rem_after == 3 && surv_p < 0.72f))) {
                            dstop = 1;
                        } else if (!chunk_all_copied && !(warm_byp_ok && all_hi_conf) && n_draft >= 12 && rem_after == 1) {
                            dstop = 1;
                        } else if (want_stree && (!cold_first || n_draft >= 11 || !sampling)) {
                            const bool low_surv = (K_lim > 16)
                                ? (n_draft >= 16 && surv_p < 0.25f)
                                : (sampling
                                    ? ((n_draft >= 9 && surv_p < 0.44f) || (n_draft >= 8 && surv_p < 0.34f))
                                    : ((n_draft >= 8 && surv_p < 0.54f) || (n_draft >= 7 && surv_p < 0.46f)));
                            if (low_surv) {
                                dstop = 1;
                            } else if (!sampling && allow_early_split && !all_hi_conf && n_draft >= 8 && n_draft <= 11 && consec_hi_conf >= 5) {
                                dstop = 1;
                            }
                        }
                    }
                    L.tp2_p1_steps++;
                    L.tp2_p1_gen += dkeep;
                    dy = dc[dkeep - 1];
                    if (dxst) for (int r = 0; r < dkeep; r++) dxst = sv_xtml_next(dxst, dc[r]);
                    if (br_cap > 0) s8_tier_2pass_record_picks_w(eng_xlive_log(E), T, 1u);
                    if (n_dual_xl > 0) s8_tier_2pass_record_rows_w(eng_xlive_log(E), dual_xl_rows, n_dual_xl, 8u);
                    s8_tier_2pass_record_rows_unc(E->m, eng_xlive_log(E), dpath, row_q4, dkeep, eng_xlive_wlog(E));
                    xl_rows(L, l, 0, T, dkeep, dpos0, &tree, dpath, 2);
                    if (ov_step && !dstop) {
                        if (all_pfc_rdy) (void)s8_tier_2pass_install_ready_pfc(E->m, E->s, 0);
                        s8_tier_2pass_prefetch_step(E->m, 128);
                    }
                    if (eng_commit_tree(E, T, dpath, dkeep)) die("2pass draft tree commit", &L);
                    if (D && dsp_commit_tree(D, dpath, dkeep)) die("2pass drafter tree commit", &L);
                    if (cp_is_tree) {
                        chunk_cp_steps++;
                        chunk_cp_kept += (dkeep - 1 < dm ? dkeep - 1 : dm);
                        // Multi-occurrence tree has an unverified leaf bonus token when dkeep > dm
                        if (dkeep > dm) chunk_all_copied = 0;
                    } else {
                        chunk_all_copied = 0;
                    }
                    if (TWO_PASS_COPY && COPY_N > 0 && seq_chunk0 > 0) {
                        for (int r = 0; r < dkeep; r++) L.seq.push_back(dc[r]);
                    }
                    int branched = 0;
                    for (int r = 1; r < dkeep; r++) if (dpath[r] >= tree.spine_len) { branched = 1; break; }
                    if (!dstop) {
                        if (!cp_is_tree) dsp_tree_gate_update(&dgate, 1, dkeep, branched, -1, -1, dc, dkeep);
                    } else break;
                } else {
                    int32_t din[K31_SV_TMAX], dd[K31_SV_TMAX], dp[K31_SV_TMAX], dc[K31_SV_TMAX];
                    uint8_t row_q4[K31_SV_TMAX];
                    int dnd = 0, c0m = -1, c2m = -1;
                    const int use_lin_cp = (cp_nd > 0 && !cp_is_tree) ? 1 : 0;
                    if (use_lin_cp) {
                        dnd = cp_nd;
                        memcpy(dd, cp_dd, (size_t)dnd * 4);
                    } else if (D) {
                        int kmax = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
                        if (kmax > d_left) kmax = d_left;
                        if (kmax > d_room) kmax = d_room;
                        if (kmax > 0) {
                            float cf[K31_DSP_BLOCK];
                            dsp_set_sample(D, 0, 0.0f);
                            if (dsp_draft(D, dy, dd, cf)) die("2pass draft", &L);
                            c0m = cf[0] >= 0.0f && cf[0] <= 1.0f ? (int)(cf[0] * 1000.0f + 0.5f) : -1;
                            c2m = cf[2] >= 0.0f && cf[2] <= 1.0f ? (int)(cf[2] * 1000.0f + 0.5f) : -1;
                            dnd = dsp_choose_k(cf, kmax, adapt, dsp_cost);
                        }
                    }
                    const int T = 1 + dnd, dpos0 = E->pos;
                    din[0] = dy;
                    for (int i = 0; i < dnd; i++) din[1 + i] = dd[i];
                    size_t xb = 8;
                    sv_stage_xmask(E, dxst, din, 0, T);
                    if (fuse_sync_on && ((sampling && gpu_samp_on) || (!sampling && want_top3))) {
                        double fw_tw0 = 0.0, fw_tw1 = 0.0;
                        if (eng_forward_async_begin(E, din, 0, T, 0, dp, &fw_tw0, &fw_tw1)) die("2pass draft step", &L);
                        const int pfc_rdy_flag = (ov_step && s8_tier_2pass_poll_pfc_ready(E->m) > 0) ? 4 : 0;
                        const int32_t local_stop = ((rank == 0 && L.cancel) ? 1 : 0) | pfc_rdy_flag;
                        if (sampling) {
                            sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                    local_stop, T, 0, 0, 0, 0, 0, (sv_step*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft lin samp gpu", &L);
                            xb = sizeof(sv_step) * T;
                        } else {
                            sv_k_fill_shard_top3<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank,
                                                                      local_stop, T, (tp2_top3_pkt*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft top3 gpu", &L);
                            xb = offsetof(tp2_top3_pkt, row) + sizeof(tp2_row_top3) * (size_t)T;
                        }
                        if (comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                            cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            eng_forward_async_finish(E, T, dp, fw_tw0, fw_tw1)) die("2pass draft exchange", &L);
                    } else {
                        if (eng_forward(E, din, T, 0, dp)) die("2pass draft step", &L);
                        const int pfc_rdy_flag = (ov_step && s8_tier_2pass_poll_pfc_ready(E->m) > 0) ? 4 : 0;
                        const int32_t local_stop = ((rank == 0 && L.cancel) ? 1 : 0) | pfc_rdy_flag;
                        h_send[0].stop = local_stop;
                        h_send[0].n = 0;
                        int d_send_ready = 0;
                        if (sampling && gpu_samp_on) {
                            sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                    local_stop, T, 0, 0, 0, 0, 0, (sv_step*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft lin samp gpu", &L);
                            xb = sizeof(sv_step) * T;
                            d_send_ready = 1;
                        } else if (sampling) {
                            if (cudaMemcpyAsync(h_logit, E->logits, (size_t)T * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                                k31_sync(E->s) != cudaSuccess) die("2pass draft logits", &L);
                            for (int r = 0; r < T; r++) {
                                const uint16_t* hl = h_logit + (size_t)r * VR;
                                for (int i = 0; i < VR; i++) { order[i] = i; uint32_t u = (uint32_t)hl[i] << 16; float f; memcpy(&f, &u, 4); lv[i] = f == f ? f : -INFINITY; }
                                sv_step* hs = h_send + r;
                                if (r) hs->stop = 0;
                                sv_fill(hs, lv, order, rank, j->temperature, 0, VR);
                                hs->mh = 0; hs->gerr = 0; hs->grsv = 0;
                            }
                            xb = sizeof(sv_step) * T;
                        } else if (want_top3) {
                            sv_k_fill_shard_top3<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank,
                                                                      local_stop, T, (tp2_top3_pkt*)d_send);
                            if (cudaGetLastError() != cudaSuccess) die("2pass draft top3 gpu", &L);
                            xb = offsetof(tp2_top3_pkt, row) + sizeof(tp2_row_top3) * (size_t)T;
                            d_send_ready = 1;
                        }
                        if ((!d_send_ready && cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess) ||
                            comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                            cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            k31_sync(E->s) != cudaSuccess) die("2pass draft exchange", &L);
                    }
                    if ((((const sv_step*)h_recv)->stop & 1) != 0) { draft_cancel = 1; break; }
                    int all_pfc_rdy = ov_step ? 1 : 0;
                    for (int w = 0; w < world && all_pfc_rdy; w++) {
                        const int32_t st_w = *(const int32_t*)((const char*)h_recv + (size_t)w * xb);
                        if ((st_w & 4) == 0) all_pfc_rdy = 0;
                    }

                    int dm = 0;
                    sv_gumbel_rank gr_lin[K31_SV_TMAX];
                    uint8_t gr_lin_ok[K31_SV_TMAX] = {0};
                    for (int r = 0; r < T; r++) {
                        dc[r] = dp[r];
                        if (sampling) {
                            sv_gather(cand, h_recv, xb, world, r, 0);
                            gr_lin[r] = sv_choose_ranked(cand, j, (int64_t)dpos0 + r + 1, sv_logz(h_recv, xb, world, r));
                            gr_lin_ok[r] = 1;
                            dc[r] = gr_lin[r].winner;
                        }
                        if (r < dnd && dd[r] != dc[r]) { dm = r; break; }
                        dm = r;
                    }
                    int dkeep = 0, dstop = 0;
                    for (int r = 0; r <= dm && n_draft < K_eff; r++) {
                        const int32_t t = dc[r];
                        int32_t alt1_c = -1, alt2_c = -1;
                        float m1_c = 1e9f, m2_c = 1e9f;
                        if (sampling && gr_lin_ok[r]) {
                            alt1_c = gr_lin[r].alt1;
                            alt2_c = gr_lin[r].alt2;
                            m1_c   = gr_lin[r].m1;
                            m2_c   = gr_lin[r].m2;
                        } else if (want_top3 || sampling) {
                            reduce_global_top3(r, xb, t, &alt1_c, &m1_c, &alt2_c, &m2_c);
                        }
                        if (allow_early_split && all_hi_conf &&
                            !(use_lin_cp && cp_glen >= 6 && dm == dnd && m1_c >= 1.65f) &&
                            r >= 1 && n_draft >= min_byp_n && m1_c < TWO_PASS_SKIP_M &&
                            sum_m1_run >= (TWO_PASS_SKIP_A + 0.15f) * (float)n_draft) {
                            dstop = 1;
                            break;
                        }
                        draft_toks[n_draft] = t;
                        draft_alt1[n_draft] = alt1_c;
                        draft_m1[n_draft]   = m1_c;
                        draft_alt2[n_draft] = alt2_c;
                        draft_m2[n_draft]   = m2_c;
                        row_q4[dkeep]       = margin_to_q4(m1_c);
                        if (m1_c < TWO_PASS_SKIP_M) { all_hi_conf = 0; consec_hi_conf = 0; }
                        else                        { consec_hi_conf++; }
                        sum_m1_run += (m1_c < 12.0f ? m1_c : 12.0f);
                        surv_p *= m1_to_surv_p(m1_c);
                        if (!sampling && want_stree && K_lim >= 14 && K_lim <= 16 && n_draft <= 9 &&
                            alt1_c >= 0 && alt1_c != t && m1_c < (TWO_PASS_DYNSEG ? 0.68f : TWO_PASS_MT)) {
                            n_early_unc++;
                            int rsv = n_early_unc >= 2 ? 4 : 3;
                            if (TWO_PASS_DYNSEG) {
                                if (m1_c < 0.35f) rsv = (n_early_unc >= 2) ? 5 : 4;
                                else              rsv = (n_early_unc >= 2) ? 4 : 3;
                            }
                            const int nk = K_lim - rsv > n_draft + 2 ? (K_lim - rsv) : (n_draft + 2);
                            if (nk < K_eff) K_eff = nk;
                        }
                        n_draft++;
                        dkeep++;
                        for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) { dstop = 1; draft_has_stop = 1; }
                        if (dstop || n_draft >= K_eff) { dstop = 1; break; }
                    }
                    if (!dstop && TWO_PASS_DYNSEG && K_lim >= 13) {
                        const int rem_after = K_eff - n_draft;
                        const bool cold_first = (L.start == 0 && L.tp2_chunks == 0);
                        if (sampling && !chunk_all_copied && n_draft >= (cold_first ? 11 : 9) &&
                            (rem_after <= 2 || (rem_after == 3 && surv_p < 0.72f))) {
                            dstop = 1;
                        } else if (!chunk_all_copied && !(warm_byp_ok && all_hi_conf) && n_draft >= 12 && rem_after == 1) {
                            dstop = 1;
                        } else if (want_stree && (!cold_first || n_draft >= 11 || !sampling)) {
                            const bool low_surv = (K_lim > 16)
                                ? (n_draft >= 16 && surv_p < 0.25f)
                                : (sampling
                                    ? ((n_draft >= 9 && surv_p < 0.44f) || (n_draft >= 8 && surv_p < 0.34f))
                                    : ((n_draft >= 8 && surv_p < 0.54f) || (n_draft >= 7 && surv_p < 0.46f)));
                            if (low_surv) {
                                dstop = 1;
                            } else if (!sampling && allow_early_split && !all_hi_conf && n_draft >= 8 && n_draft <= 11 && consec_hi_conf >= 5) {
                                dstop = 1;
                            }
                        }
                    }
                    L.tp2_p1_steps++;
                    L.tp2_p1_gen += dkeep;
                    dy = dc[dkeep - 1];
                    if (dxst) for (int r = 0; r < dkeep; r++) dxst = sv_xtml_next(dxst, dc[r]);
                    if (br_cap > 0 && T > dkeep) s8_tier_2pass_record_picks_w(eng_xlive_log(E), T, 1u);
                    s8_tier_2pass_record_picks_unc(E->m, eng_xlive_log(E), row_q4, dkeep, eng_xlive_wlog(E));
                    xl_rows(L, l, 0, T, dkeep, dpos0, 0, 0, 2);
                    if (ov_step && !dstop) {
                        if (all_pfc_rdy) (void)s8_tier_2pass_install_ready_pfc(E->m, E->s, 0);
                        s8_tier_2pass_prefetch_step(E->m, 128);
                    }
                    if (dkeep < T && eng_rollback(E, T, dkeep)) die("2pass draft rollback", &L);
                    if (D && dsp_commit(D, dkeep)) die("2pass drafter commit", &L);
                    if (use_lin_cp) {
                        chunk_cp_steps++;
                        chunk_cp_kept += (dkeep - 1 < dm ? dkeep - 1 : dm);
                        const bool bonus_matches_cp = (dkeep <= dnd) || (cp_avail > dnd && dc[dnd] == cp_dd[dnd]);
                        const int min_g = (draft_m1[n_draft - 1] >= 2.20f) ? 4 : 6;
                        if (cp_glen < min_g || dm < dnd || !bonus_matches_cp) chunk_all_copied = 0;
                    } else {
                        chunk_all_copied = 0;
                    }
                    if (TWO_PASS_COPY && COPY_N > 0 && seq_chunk0 > 0) {
                        for (int r = 0; r < dkeep; r++) L.seq.push_back(dc[r]);
                    }
                    if (D && !use_lin_cp && !dstop) dsp_tree_gate_update(&dgate, 0, dkeep, 0, c0m, c2m, dc, dkeep);
                    if (dstop) break;
                }
            }
            if (seq_chunk0 > 0 && L.seq.size() > seq_chunk0) {
                L.seq.resize(seq_chunk0);
                L.cp.rollback_to((int)seq_chunk0);
            }

            // Confidence-Gated Zero-Cost Pass-2 Bypass (plus Unanimous Exact-Copy Bypass when 100% of chunk tokens
            // matched an exact >=6-gram conversation copy AND Pass-1's 93-layer model confirmed every token with wide margin!):
            int do_bypass_p2 = 0;
            const int copy_byp_ok = (chunk_all_copied && L.tp2_chunks >= 1) ? 1 : 0;
            if (!draft_cancel && !sampling && !draft_has_stop && TWO_PASS_SKIP_M > 0.0f &&
                n_draft >= min_byp_n && ((warm_byp_ok && all_hi_conf) || copy_byp_ok)) {
                float c_min_m1 = 1e9f, c_sum_m1 = 0.0f;
                for (int i = 0; i < n_draft; i++) {
                    if (draft_m1[i] < c_min_m1) c_min_m1 = draft_m1[i];
                    c_sum_m1 += (draft_m1[i] < 12.0f ? draft_m1[i] : 12.0f);
                }
                const bool std_m_ok  = (warm_byp_ok && all_hi_conf &&
                                        c_min_m1 >= TWO_PASS_SKIP_M && c_sum_m1 >= TWO_PASS_SKIP_A * (float)n_draft);
                const bool copy_m_ok = (copy_byp_ok &&
                                        c_min_m1 >= 1.65f && c_sum_m1 >= 3.10f * (float)n_draft);
                if (std_m_ok || copy_m_ok) {
                    L.tp2_skip_cands++;
                    const int local_byp = ((std_m_ok && s8_tier_2pass_can_bypass_chunk(E->m)) ||
                                           (copy_m_ok && s8_tier_2pass_can_bypass_copy_chunk(E->m))) ? 1 : 0;
                    h_send[0].stop = (rank == 0 && L.cancel) ? 2 : local_byp;
                    h_send[0].n = 0;
                    if (cudaMemcpyAsync(d_send, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess ||
                        comm_allgather(comm, d_send, d_recv, 8, E->s) ||
                        cudaMemcpyAsync(h_recv, d_recv, 8 * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                        k31_sync(E->s) != cudaSuccess) die("2pass bypass exchange", &L);
                    int all_ok = 1;
                    for (int w = 0; w < world; w++) {
                        const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * 8);
                        if (rw->stop & 2) { draft_cancel = 1; all_ok = 0; break; }
                        if ((rw->stop & 1) == 0) all_ok = 0;
                    }
                    if (all_ok && !draft_cancel) {
                        do_bypass_p2 = 1;
                        L.tp2_split_backoff = 0;
                    } else if (!draft_cancel && std_m_ok) {
                        L.tp2_split_backoff = 2;
                    }
                }
            }
            if (do_bypass_p2) {
                const double t_dr1 = sv_now();
                L.tp2_draft_s += (t_dr1 - t_dr0);
                s8_tier_2pass_commit_bypass_chunk(E->m);
                uint64_t pfc_h1 = 0, pfc_m1 = 0, pfc_w1 = 0;
                s8_tier_2pass_pfc_stats(&pfc_h1, &pfc_m1, &pfc_w1);
                L.tp2_pfc_waves += (long)(pfc_w1 - pfc_w0);
                int keep = 0, done = 0;
                for (int i = 0; i < n_draft; i++) {
                    const int32_t t = draft_toks[i];
                    L.gen++; keep++;
                    if (COPY_N > 0) L.seq.push_back(t);
                    if (rank == 0) sv_event(front, K31_SV_TOKEN, t, L.gen - 1, 0, j->job_id, l);
                    int is_stop = 0;
                    for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) is_stop = 1;
                    if (is_stop) { L.reason = K31_SV_R_STOP; done = 1; break; }
                    if (L.gen >= j->max_tokens) { L.reason = K31_SV_R_LENGTH; done = 1; break; }
                }
                L.y = draft_toks[keep - 1];
                if (L.xst) for (int i = 0; i < keep; i++) L.xst = sv_xtml_next(L.xst, draft_toks[i]);
                if (rank == 0) {
                    for (int i = 0; i < keep; i++) {
                        L.fed.push_back(i == 0 ? y_chunk0 : draft_toks[i - 1]);
                    }
                }
                L.tp2_chunks++;
                L.tp2_skip_chunks++;
                L.tp2_skip_toks += keep;
                L.tp2_drafted += keep;
                L.tp2_accepted += keep;
                L.copy_steps += chunk_cp_steps;
                L.copy_kept  += chunk_cp_kept < keep ? chunk_cp_kept : keep;
                L.steps++;
                L.drafted += keep;
                L.accepted += keep;
                L.tgate = dgate;
                if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;
                if (done) L.phase = SV_L_DONE;
                return;
            }

            // Launch micro tail async NVMe prefetch wave (~12-18 ms) to overlap with DSpark multi-branch draft + state restore + slot planning!
            if (!draft_cancel && ov_step && n_draft > 0) {
                s8_tier_2pass_prefetch_step(E->m, (TWO_PASS_DYNSEG && n_draft <= 11) ? 48 : 24);
            }

            // Before rolling DSpark back to dctx_chunk0, extend up to 3 top uncertain early 2nd-place (and #1 3rd-place)
            // branches by up to 4 continuation tokens using DSpark's live KV window at exact position dctx_chunk0 + idx + 1!
            if (!draft_cancel && want_stree && D && n_draft >= 3) {
                for (int b_off = 0; b_off < n_draft; b_off += K31_SV_TMAX) {
                    const int b_rem = n_draft - b_off <= K31_SV_TMAX ? (n_draft - b_off) : K31_SV_TMAX;
                    const int scan_lim = TWO_PASS_DYNSEG ? 11 : 10;
                    const int scan_hi = b_rem - 2 < scan_lim ? (b_rem - 2) : scan_lim;
                    const float mt_scan = TWO_PASS_DYNSEG
                        ? (b_rem < K31_SV_TMAX ? 1.35f : 0.85f)
                        : TWO_PASS_MT;
                    struct pre_br_cand { int k; float sc; };
                    pre_br_cand pbrc[16];
                    int npb = 0;
                    for (int k = 0; k <= scan_hi; k++) {
                        const int idx = b_off + k;
                        if (draft_alt1[idx] < 0 || draft_alt1[idx] >= K31_VOCAB || draft_alt1[idx] == draft_toks[idx]) continue;
                        if (draft_m1[idx] < mt_scan) {
                            float sc = (mt_scan + 0.10f - draft_m1[idx]) * (1.0f + 0.08f * (float)(12 - k));
                            if (TWO_PASS_DUALBR && draft_93_ncont[idx] > 0) sc += 0.22f;
                            pbrc[npb++] = {k, sc};
                        }
                    }
                    std::sort(pbrc, pbrc + npb, [](const pre_br_cand& a, const pre_br_cand& b) {
                        return (a.sc != b.sc) ? (a.sc > b.sc) : (a.k < b.k);
                    });
                    // Pre-compute single-verify branch budget so we never run dsp_draft_at for continuations that cannot fit vtree!
                    const int pre_slack = (TWO_PASS_DYNSEG && K31_SV_TMAX > b_rem) ? (K31_SV_TMAX - b_rem) : 0;
                    const int pre_one_ver = pre_slack + (b_rem >= 15 ? 2 : (b_rem == 14 ? 1 : 0));
                    const bool pre_severe = (npb > 0 && pbrc[0].k <= 5 && draft_m1[b_off + pbrc[0].k] < 0.30f);
                    const int pre_br_bgt = std::min(10, pre_severe ? std::max(4, pre_one_ver) : pre_one_ver);
                    const int max_ext = TWO_PASS_DYNSEG ? 3 : 1;
                    int est_used = 0;
                    for (int bi = 0; bi < npb && bi < max_ext && est_used + 1 < pre_br_bgt; bi++) {
                        const int idx = b_off + pbrc[bi].k;
                        const int ctx_sub = dctx_chunk0 + idx + 1;
                        if (ctx_sub < 1 || ctx_sub > dsp_ctx_len(D)) continue;
                        const int rem_cont_room = pre_br_bgt - (est_used + 1);
                        const int n93 = TWO_PASS_DUALBR ? (int)draft_93_ncont[idx] : 0;
                        if (n93 < 4 && n93 < rem_cont_room) {
                            int32_t c_d[K31_DSP_BLOCK];
                            float   c_cf[K31_DSP_BLOCK];
                            dsp_set_sample(D, 0, 0.0f);
                            if (dsp_draft_at(D, ctx_sub, draft_alt1[idx], c_d, c_cf) == 0) {
                                if (n93 > 0) {
                                    int prefix_match = 1;
                                    for (int j93 = 0; j93 < n93; j93++) {
                                        if (c_d[j93] != draft_cont[idx][j93]) { prefix_match = 0; break; }
                                    }
                                    if (prefix_match) {
                                        int nc_add = n93;
                                        float p_cum = 1.0f;
                                        for (int j93 = 0; j93 < n93; j93++) p_cum *= c_cf[j93];
                                        const float ths[4] = {0.20f, 0.16f, 0.12f, 0.10f};
                                        for (int j93 = n93; j93 < 4; j93++) {
                                            p_cum *= c_cf[j93];
                                            if (c_d[j93] >= 0 && c_d[j93] < K31_VOCAB && p_cum >= ths[j93]) {
                                                draft_cont[idx][nc_add++] = c_d[j93];
                                            } else break;
                                        }
                                        draft_ncont[idx] = (int8_t)nc_add;
                                    }
                                } else {
                                    int nc_add = 0;
                                    const float cf0_min = TWO_PASS_DYNSEG ? 0.20f : 0.22f;
                                    if (c_d[0] >= 0 && c_d[0] < K31_VOCAB && c_cf[0] >= cf0_min) {
                                        draft_cont[idx][nc_add++] = c_d[0];
                                        const float p2 = c_cf[0] * c_cf[1];
                                        if (c_d[1] >= 0 && c_d[1] < K31_VOCAB && p2 >= (TWO_PASS_DYNSEG ? 0.16f : 0.20f)) {
                                            draft_cont[idx][nc_add++] = c_d[1];
                                            if (TWO_PASS_DYNSEG) {
                                                const float p3 = p2 * c_cf[2];
                                                if (c_d[2] >= 0 && c_d[2] < K31_VOCAB && p3 >= 0.12f) {
                                                    draft_cont[idx][nc_add++] = c_d[2];
                                                    const float p4 = p3 * c_cf[3];
                                                    if (c_d[3] >= 0 && c_d[3] < K31_VOCAB && p4 >= 0.10f) {
                                                        draft_cont[idx][nc_add++] = c_d[3];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    draft_ncont[idx] = (int8_t)nc_add;
                                }
                            }
                        }
                        if (TWO_PASS_DYNSEG && bi == 0 && !draft_93_alt2[idx] && draft_m2[idx] < 0.65f &&
                            est_used + 1 + (int)draft_ncont[idx] < pre_br_bgt &&
                            draft_alt2[idx] >= 0 && draft_alt2[idx] < K31_VOCAB &&
                            draft_alt2[idx] != draft_toks[idx] && draft_alt2[idx] != draft_alt1[idx]) {
                            int32_t c_d2[K31_DSP_BLOCK];
                            float   c_cf2[K31_DSP_BLOCK];
                            dsp_set_sample(D, 0, 0.0f);
                            if (dsp_draft_at(D, ctx_sub, draft_alt2[idx], c_d2, c_cf2) == 0) {
                                if (c_d2[0] >= 0 && c_d2[0] < K31_VOCAB && c_cf2[0] >= 0.24f) {
                                    draft_alt2_cont[idx] = c_d2[0];
                                }
                            }
                        }
                        est_used += 1 + (int)draft_ncont[idx];
                    }
                }
            }
            if (D) dsp_set_sample(D, 0, 0.0f);
            const double t_dr1 = sv_now();
            L.tp2_draft_s += (t_dr1 - t_dr0);

            // Roll back engine & drafter cleanly to exact pre-chunk state (pos_chunk0, dctx_chunk0)
            s8_tier_2pass_draft_end();
            if (eng_state_load(E, s2p, pos_chunk0) || (D && dsp_state_load(D, d2p, dctx_chunk0)))
                die("2pass state restore", &L);
            if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;

            if (draft_cancel || n_draft <= 0) {
                int32_t dummy_p = 0;
                if (eng_forward(E, &y_chunk0, 1, 0, &dummy_p)) die("2pass cancel step", &L);
                if (D && dsp_commit(D, 1)) die("2pass cancel commit", &L);
                if (rank == 0) L.fed.push_back(y_chunk0);
                L.reason = K31_SV_R_CANCEL;
                L.phase = SV_L_DONE;
                return;
            }

            // Phase 2: Batch O_DIRECT promotion of all active routed experts into Zone-1 (2-bit) + Zone-2 (4-bit/3-bit)
            int nx2_p = 0, narq_p = 0;
            double prom_ms = 0.0;
            if (s8_tier_2pass_promote_batch(E->m, E->s, &nx2_p, &narq_p, &prom_ms) != K31_OK)
                die("2pass batch promote", &L);
            xl_tp2(L.job.job_id, l, 0);
            uint64_t pfc_h1 = 0, pfc_m1 = 0, pfc_w1 = 0;
            s8_tier_2pass_pfc_stats(&pfc_h1, &pfc_m1, &pfc_w1);
            L.tp2_pfc_hits   += (long)(pfc_h1 - pfc_h0);
            L.tp2_pfc_misses += (long)(pfc_m1 - pfc_m0);
            L.tp2_pfc_waves  += (long)(pfc_w1 - pfc_w0);
            const double t_pr1 = sv_now();
            L.tp2_prom_s += (t_pr1 - t_dr1);
            L.tp2_x2_prom += nx2_p;
            L.tp2_arq_prom += narq_p;
            L.tp2_chunks++;
            L.copy_steps += chunk_cp_steps;
            L.copy_kept  += chunk_cp_kept;
            if (L.tp2_split_backoff > 0) L.tp2_split_backoff--;

            // Phase 3: Adaptive Self-SpecTree T <= 16 CUDA-Graph Exact 3/4-bit Verification
            int v_off = 0, done = 0;
            double retry_prom_s = 0.0;
            while (v_off < n_draft) {
                const int rem_n = (n_draft - v_off <= K31_SV_TMAX) ? (n_draft - v_off) : K31_SV_TMAX;
                const int blk_pos = E->pos;
                const int blk_dctx = D ? dsp_ctx_len(D) : 0;
                const int max_room_t = E->Cmax - blk_pos < K31_SV_TMAX ? (E->Cmax - blk_pos) : K31_SV_TMAX;
                if (v_off > 0) {
                    int sp_b = 0;
                    if (eng_state_save(E, s2p, &sp_b) || (D && dsp_state_save(D, d2p))) die("2pass blk save", &L);
                }

                // Select up to 3 uncertain early positions in [0 .. min(rem_n-2, 11)] to graft deep 2nd/3rd-place branches
                struct tp2_br_cand { int k; float sc; };
                tp2_br_cand brc[16];
                int nbrc = 0;
                const float mt_hard = TWO_PASS_DYNSEG ? 0.85f : TWO_PASS_MT;
                const float mt_cand = (TWO_PASS_DYNSEG && rem_n < max_room_t) ? 1.35f : mt_hard;
                if (want_stree && rem_n >= 3 && max_room_t >= 4) {
                    const int scan_lim = TWO_PASS_DYNSEG ? 11 : 10;
                    const int scan_hi = rem_n - 2 < scan_lim ? (rem_n - 2) : scan_lim;
                    for (int k = 0; k <= scan_hi; k++) {
                        const int idx = v_off + k;
                        if (draft_alt1[idx] < 0 || draft_alt1[idx] >= K31_VOCAB || draft_alt1[idx] == draft_toks[idx]) continue;
                        if (draft_m1[idx] < mt_cand) {
                            float sc = (mt_cand + 0.10f - draft_m1[idx]) * (1.0f + 0.08f * (float)(12 - k));
                            if (TWO_PASS_DUALBR && draft_93_ncont[idx] > 0) sc += 0.22f;
                            brc[nbrc++] = {k, sc};
                        }
                    }
                    std::sort(brc, brc + nbrc, [](const tp2_br_cand& a, const tp2_br_cand& b) {
                        return (a.sc != b.sc) ? (a.sc > b.sc) : (a.k < b.k);
                    });
                }

                int reserve_br = 0;
                int sel_k[3] = {-1, -1, -1};
                int sel_nodes[3] = {0, 0, 0};
                int n_sel = 0;
                if (nbrc > 0) {
                    const int free_slack = (TWO_PASS_DYNSEG && max_room_t > rem_n) ? (max_room_t - rem_n) : 0;
                    // Single-verify priority: keep rem_n - S <= 2 (so n_draft - (v_off + S) < 3 avoids a ~80 ms 2nd verify forward)
                    // unless an early token (k <= 5) has a severe coin-flip tie (m1 < 0.30) where spine survival is already low.
                    const int one_ver_bgt = (max_room_t >= 15)
                        ? (free_slack + (rem_n >= 15 ? 2 : (rem_n == 14 ? 1 : 0)))
                        : (max_room_t > 4 ? (max_room_t - 4) / 3 : 0);
                    const bool severe_early = (brc[0].k <= 5 && draft_m1[v_off + brc[0].k] < 0.30f);
                    const int base_bgt = severe_early
                        ? ((TWO_PASS_DYNSEG && nbrc >= 2) ? 5 : 4)
                        : one_ver_bgt;
                    const int max_br_bgt = std::min(10, std::max(base_bgt, free_slack));
                    const int max_n_sel = TWO_PASS_DYNSEG ? 3 : 2;
                    const float m2_lim = TWO_PASS_DYNSEG ? 0.65f : 0.55f;
                    for (int bi = 0; bi < nbrc && n_sel < max_n_sel && reserve_br < max_br_bgt; bi++) {
                        const int k = brc[bi].k;
                        const int idx = v_off + k;
                        const int cap_here = (draft_m1[idx] < mt_hard) ? max_br_bgt : free_slack;
                        if (reserve_br >= cap_here) continue;
                        const int max_cont_d = (rem_n - 2 > k) ? (rem_n - 2 - k) : 0;
                        const int eff_ncont = std::min((int)draft_ncont[idx], max_cont_d);
                        int want_n = 1 + (TWO_PASS_DYNSEG ? eff_ncont : (n_sel == 0 ? eff_ncont : 0));
                        const bool has_alt2 = (draft_m2[idx] < m2_lim && draft_alt2[idx] >= 0 && draft_alt2[idx] < K31_VOCAB &&
                                               draft_alt2[idx] != draft_toks[idx] && draft_alt2[idx] != draft_alt1[idx]);
                        if ((TWO_PASS_DYNSEG ? (n_sel <= 1) : (n_sel == 0)) && has_alt2) {
                            want_n++;
                            if (TWO_PASS_DYNSEG && n_sel == 0 && draft_alt2_cont[idx] >= 0 && max_cont_d >= 1) want_n++;
                        }
                        if (reserve_br + want_n > cap_here) want_n = cap_here - reserve_br;
                        if (want_n <= 0) continue;
                        // Ensure spine_len = min(rem_n, max_room_t - (reserve_br + want_n)) strictly exceeds k + 1
                        const int cand_sp = rem_n < (max_room_t - (reserve_br + want_n)) ? rem_n : (max_room_t - (reserve_br + want_n));
                        if (k >= cand_sp - 1) continue;
                        sel_k[n_sel] = k;
                        sel_nodes[n_sel] = want_n;
                        reserve_br += want_n;
                        n_sel++;
                    }
                }

                const int S = rem_n < (max_room_t - reserve_br) ? rem_n : (max_room_t - reserve_br);
                k31_spec_tree vtree;
                memset(&vtree, 0, sizeof(vtree));
                vtree.spine_len = S;
                for (int r = 0; r < S; r++) {
                    vtree.tokens[r] = (v_off + r == 0) ? y_chunk0 : draft_toks[v_off + r - 1];
                    vtree.parents[r] = r - 1;
                    vtree.depth[r] = r;
                    vtree.par_qslot[r] = -1;
                }
                int cur_m = S;
                const float m2_lim = TWO_PASS_DYNSEG ? 0.65f : 0.55f;
                for (int si = 0; si < n_sel && cur_m < max_room_t; si++) {
                    const int k = sel_k[si];
                    if (k < 0 || k >= S - 1) continue;
                    const int idx = v_off + k;
                    int rem_add = sel_nodes[si];
                    const int u0 = cur_m++;
                    vtree.tokens[u0] = draft_alt1[idx];
                    vtree.parents[u0] = k;
                    vtree.depth[u0] = k + 1;
                    vtree.par_qslot[u0] = -1;
                    rem_add--;

                    const bool want_alt2 = ((TWO_PASS_DYNSEG ? (si <= 1) : (si == 0)) && draft_m2[idx] < m2_lim &&
                                            draft_alt2[idx] >= 0 && draft_alt2[idx] < K31_VOCAB &&
                                            draft_alt2[idx] != draft_toks[idx] && draft_alt2[idx] != draft_alt1[idx]);
                    int prev_u = u0;
                    for (int ci = 0; ci < (int)draft_ncont[idx] && rem_add > 0 && cur_m < max_room_t; ci++) {
                        if (vtree.depth[prev_u] + 1 >= S) break;
                        // Reserve 1 slot for 3rd-place sibling if close 3-way tie
                        if (want_alt2 && ci >= 1 && rem_add == 1) break;
                        const int un = cur_m++;
                        vtree.tokens[un] = draft_cont[idx][ci];
                        vtree.parents[un] = prev_u;
                        vtree.depth[un] = vtree.depth[prev_u] + 1;
                        vtree.par_qslot[un] = -1;
                        prev_u = un;
                        rem_add--;
                    }
                    if (rem_add > 0 && cur_m < max_room_t && want_alt2) {
                        const int u3 = cur_m++;
                        vtree.tokens[u3] = draft_alt2[idx];
                        vtree.parents[u3] = k;
                        vtree.depth[u3] = k + 1;
                        vtree.par_qslot[u3] = -1;
                        rem_add--;
                        if (TWO_PASS_DYNSEG && si == 0 && rem_add > 0 && cur_m < max_room_t &&
                            draft_alt2_cont[idx] >= 0 && draft_alt2_cont[idx] < K31_VOCAB &&
                            vtree.depth[u3] + 1 < S) {
                            const int u3c = cur_m++;
                            vtree.tokens[u3c] = draft_alt2_cont[idx];
                            vtree.parents[u3c] = u3;
                            vtree.depth[u3c] = vtree.depth[u3] + 1;
                            vtree.par_qslot[u3c] = -1;
                            rem_add--;
                        }
                    }
                }
                vtree.M = cur_m;
                const int T = vtree.M;
                const int is_vtree = (T > S) ? 1 : 0;
                if (is_vtree) L.tp2_tree_chunks++;
                L.tp2_drafted += S;

                int32_t vp[K31_SV_TMAX], vc[K31_SV_TMAX], vpath[K31_SV_TMAX];
                int retries = 0, any_cancel = 0;
                size_t xb = 8;
                for (;;) {
                    prof_take(-1);
                    sv_stage_xmask(E, L.xst, vtree.tokens, is_vtree ? vtree.parents : 0, T);
                    const int v_frc = is_vtree
                        ? eng_forward_tree(E, vtree.tokens, vtree.parents, T, 0, vp)
                        : eng_forward(E, vtree.tokens, T, 0, vp);
                    if (v_frc) die("2pass verify step", &L);
                    prof_take(T);

                    int chk_rows = T;
                    if (!sampling) {
                        int32_t tmp_path[K31_SV_TMAX], tmp_bon = 0;
                        const int va_tmp = dsp_verify_tree_greedy(&vtree, vp, tmp_path, &tmp_bon);
                        chk_rows = va_tmp >= 1 ? (tmp_path[va_tmp - 1] + 1) : T;
                    }
                    int bad_r = -1;
                    const int local_unavail = (retries == 0 && s8_tier_2pass_check_unavailable_hit(E->m, eng_xlive_log(E), chk_rows, &bad_r) > 0) ? 2 : 0;

                    const int32_t ver_stop = (rank == 0 ? (L.cancel ? 1 : 0) : 0) | local_unavail;
                    h_send[0].stop = ver_stop;
                    h_send[0].n = 0;
                    xb = 8;
                    int ver_d_ready = 0;
                    if (sampling && gpu_samp_on) {
                        sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                ver_stop, T, 0, 0, 0, 0, 0, (sv_step*)d_send);
                        if (cudaGetLastError() != cudaSuccess) die("2pass verify samp gpu", &L);
                        xb = sizeof(sv_step) * T;
                        ver_d_ready = 1;
                    } else if (sampling) {
                        if (cudaMemcpyAsync(h_logit, E->logits, (size_t)T * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            k31_sync(E->s) != cudaSuccess) die("2pass verify logits", &L);
                        for (int r = 0; r < T; r++) {
                            const uint16_t* hl = h_logit + (size_t)r * VR;
                            for (int i = 0; i < VR; i++) { order[i] = i; uint32_t u = (uint32_t)hl[i] << 16; float f; memcpy(&f, &u, 4); lv[i] = f == f ? f : -INFINITY; }
                            sv_step* hs = h_send + r;
                            if (r) hs->stop = 0;
                            sv_fill(hs, lv, order, rank, j->temperature, 0, VR);
                            hs->mh = 0; hs->gerr = 0; hs->grsv = 0;
                        }
                        xb = sizeof(sv_step) * T;
                    }
                    if ((!ver_d_ready && cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess) ||
                        comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                        cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                        k31_sync(E->s) != cudaSuccess) die("2pass verify exchange", &L);

                    any_cancel = (((const sv_step*)h_recv)->stop & 1) != 0;
                    int any_unavail = 0;
                    for (int w = 0; w < world; w++) {
                        const sv_step* rw = (const sv_step*)((const char*)h_recv + (size_t)w * xb);
                        if (rw->stop & 2) any_unavail = 1;
                    }
                    if (!any_cancel && any_unavail && retries == 0) {
                        retries++;
                        L.tp2_retries++;
                        if (eng_state_load(E, s2p, blk_pos) || (D && dsp_state_load(D, d2p, blk_dctx)))
                            die("2pass retry restore", &L);
                        const double tr0 = sv_now();
                        int rx2 = 0;
                        if (s8_tier_2pass_stage_verify_misses(E->m, E->s, &rx2) != K31_OK)
                            die("2pass retry stage", &L);
                        xl_tp2(L.job.job_id, l, 0);
                        const double drt = sv_now() - tr0;
                        retry_prom_s += drt;
                        L.tp2_prom_s += drt;
                        L.tp2_x2_prom += rx2;
                        continue;
                    }
                    break;
                }

                int keep = 0, m = 0, diverged = 0;
                vpath[0] = 0;
                if (any_cancel) {
                    L.reason = K31_SV_R_CANCEL;
                    keep = 1;
                    done = 1;
                } else {
                    int va = 1;
                    int32_t vbonus = 0;
                    if (!sampling) {
                        va = dsp_verify_tree_greedy(&vtree, vp, vpath, &vbonus);
                    } else {
                        int cnode = 0;
                        for (;;) {
                            const int64_t tpos = (int64_t)blk_pos + vtree.depth[cnode] + 1;
                            int ch_node[K31_SV_TMAX], n_ch = 0;
                            int32_t ch_tok[K31_SV_TMAX];
                            for (int ci = cnode + 1; ci < T; ci++) {
                                if (vtree.parents[ci] == cnode) { ch_node[n_ch] = ci; ch_tok[n_ch] = vtree.tokens[ci]; n_ch++; }
                            }
                            sv_gather(cand, h_recv, xb, world, cnode, 0);
                            const int32_t picked = sv_choose(cand, j, tpos, sv_logz(h_recv, xb, world, cnode));
                            int win = -1;
                            for (int k = 0; k < n_ch; k++) if (ch_tok[k] == picked) { win = k; break; }
                            if (win >= 0) { cnode = ch_node[win]; vpath[va++] = cnode; continue; }
                            vbonus = picked;
                            break;
                        }
                    }
                    m = va - 1;
                    for (int r = 0; r < m; r++) vc[r] = vtree.tokens[vpath[r + 1]];
                    vc[m] = vbonus;
                    for (int r = 0; r <= m; r++) {
                        const int32_t t = vc[r];
                        L.gen++; keep++;
                        if (COPY_N > 0) L.seq.push_back(t);
                        if (rank == 0) sv_event(front, K31_SV_TOKEN, t, L.gen - 1, 0, j->job_id, l);
                        int is_stop = 0;
                        for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) is_stop = 1;
                        if (is_stop) { L.reason = K31_SV_R_STOP; done = 1; break; }
                        if (L.gen >= j->max_tokens) { L.reason = K31_SV_R_LENGTH; done = 1; break; }
                    }
                    L.y = vc[keep - 1];
                    if (L.xst) for (int r = 0; r < keep; r++) L.xst = sv_xtml_next(L.xst, vc[r]);
                    int branched = 0, sp_m = 0;
                    for (int r = 1; r < keep; r++) {
                        if (vpath[r] >= S) { branched = 1; break; }
                        sp_m = r;
                    }
                    if (branched) {
                        L.tp2_rescues++;
                        L.tp2_rescue_toks += (keep - 1) - sp_m;
                    }
                    const bool full_spine_ok = (!branched && va == S && vbonus == draft_toks[v_off + S - 1]);
                    diverged = full_spine_ok ? 0 : 1;
                    const int acc_blk = full_spine_ok ? keep : (keep - 1 < m ? keep - 1 : m);
                    L.tp2_accepted += acc_blk;
                    L.accepted += acc_blk;
                }
                if (is_vtree) {
                    xl_rows(L, l, 0, T, keep, blk_pos, &vtree, vpath);
                    if (eng_commit_tree(E, T, vpath, keep)) die("2pass verify tree commit", &L);
                    if (D && dsp_commit_tree(D, vpath, keep)) die("2pass verify drafter tree commit", &L);
                } else {
                    xl_rows(L, l, 0, T, keep, blk_pos);
                    if (keep < T && eng_rollback(E, T, keep)) die("2pass verify rollback", &L);
                    if (D && dsp_commit(D, keep)) die("2pass verify drafter commit", &L);
                }
                if (rank == 0) for (int r = 0; r < keep; r++) L.fed.push_back(vtree.tokens[vpath[r]]);
                L.steps++;
                L.tp2_p2_steps++;
                L.drafted += T;
                if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;
                if (done || diverged || (n_draft - (v_off + S) < 3)) break;
                v_off += S;
            }
            const double ver_dt = (sv_now() - t_pr1) - retry_prom_s;
            if (ver_dt > 0.0) L.tp2_ver_s += ver_dt;
            L.tgate = dgate;
            if (done) L.phase = SV_L_DONE;
            return;
        }
        int32_t in[K31_SV_TMAX], d[K31_SV_TMAX], p[K31_SV_TMAX], c[K31_SV_TMAX];
        int nd = 0, copied = 0, cp_tree_on = 0;
        k31_spec_tree cp_tree;
        const double ts = sv_now();
        const int left = j->max_tokens - L.gen - 1, room = E->Cmax - E->pos - 1;
        if (D && (!gram || L.gdrafts) && COPY_N > 0) {
            int cp_base = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
            if (cp_base > left) cp_base = left;
            if (cp_base > room) cp_base = room;
            const int strict_sp = (getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0) ? 1 : 0;
            const int can_ext = (!gram && COPY_EXT > 0 && tmax >= K31_DSP_BLOCK + 1 && !strict_sp) ? 1 : 0;
            if (can_ext && cp_base > 0) {
                int cp_long = (K31_SV_TMAX - 1 < left) ? (K31_SV_TMAX - 1) : left;
                if (cp_long > room) cp_long = room;
                const int can_cp_tr = (!sampling && want_tree && !E->mla_expanded && cp_long >= 5) ? 1 : 0;
                const int tr_lim = (cp_long + 1 <= K31_SV_TMAX) ? (cp_long + 1) : K31_SV_TMAX;
                memset(&cp_tree, 0, sizeof(cp_tree));
                for (int qi = 0; qi < K31_TREE_MAX; qi++) cp_tree.par_qslot[qi] = -1;
                int cp_glen = 0, tr_M = 0, tr_sp = 0;
                const int allow_sk = (!sampling && !strict_sp && L.cp.is_resp_code_context(&L.seq[0], (int)L.seq.size())) ? 1 : 0;
                nd = L.cp.draft_plus(&L.seq[0], (int)L.seq.size(), cp_base, cp_long,
                                     /*allow_short=*/1, can_cp_tr, tr_lim,
                                     d, &cp_glen, &tr_M, &tr_sp,
                                     cp_tree.tokens, cp_tree.parents, cp_tree.depth,
                                     allow_sk, allow_sk && skel_graft_on);
                if (nd > 0) {
                    copied = 1;
                    if (tr_M > tr_sp && tr_M <= K31_SV_TMAX) {
                        cp_tree.M = tr_M;
                        cp_tree.spine_len = tr_sp;
                        cp_tree_on = 1;
                    }
                }
            } else if (cp_base > 0 && (nd = L.cp.draft(&L.seq[0], (int)L.seq.size(), cp_base, d)) > 0) {
                copied = 1;
            }
        }
        const int use_tree = cp_tree_on || (D && want_tree && !copied && !gram && tmax > 1 && !E->mla_expanded);
        if (use_tree) {
            int32_t path[K31_SV_TMAX];
            const int eff_tmax = (tmax == K31_DSP_BLOCK + 1 && !(getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0)) ? 12 : tmax;
            int tree_tmax = eff_tmax <= K31_SV_TMAX ? eff_tmax : K31_SV_TMAX;
            if (left <= 0) tree_tmax = 1;
            if (tree_tmax > room + 1) tree_tmax = room + 1;
            k31_spec_tree tree;
            if (cp_tree_on) {
                tree = cp_tree;
            } else {
                dsp_set_gpu_qlog(D, gpu_samp_on);
                dsp_set_sample(D, ss ? sv_salt(j->seed, SV_SALT_DRAFT) : 0, ss ? (float)(1.0 / j->temperature) : 0.0f);
                if (dsp_draft_tree(D, L.y, tree_tmax, adapt, dsp_cost, 0, 0, &tree)) die("tree draft", &L);
                const int strict_sp_g = (getenv("K31_SPEC_STRICT") && atoi(getenv("K31_SPEC_STRICT")) > 0) ? 1 : 0;
                if (skel_graft_on && !strict_sp_g && COPY_N > 0 && !gram && !sampling && tree.M < tree_tmax &&
                    !L.seq.empty() && L.cp.is_resp_code_context(&L.seq[0], (int)L.seq.size())) {
                    int glim = tree.M <= 8 ? (tree_tmax < 8 ? tree_tmax : 8) : tree_tmax;
                    if (glim > left + 1) glim = left + 1;
                    if (glim > room + 1) glim = room + 1;
                    if (glim > tree.M) {
                        int32_t sk_d[K31_SV_TMAX];
                        const int sk_k = L.cp.draft_skel_branch(&L.seq[0], (int)L.seq.size(), /*p_req=*/3, K31_SV_TMAX - 1, sk_d);
                        if (sk_k >= 3) {
                            int cur = 0, r = 0;
                            for (; r < sk_k; r++) {
                                int hit = -1;
                                for (int ci = cur + 1; ci < tree.M; ci++) {
                                    if (tree.parents[ci] == cur && tree.tokens[ci] == sk_d[r]) { hit = ci; break; }
                                }
                                if (hit >= 0) cur = hit; else break;
                            }
                            if (r < sk_k && (!ss || tree.par_qslot[cur] < 0)) {
                                int added = 0;
                                while (r < sk_k && tree.M < glim) {
                                    const int nid = tree.M++;
                                    tree.tokens[nid] = sk_d[r++];
                                    tree.parents[nid] = cur;
                                    tree.depth[nid] = tree.depth[cur] + 1;
                                    tree.par_qslot[nid] = -1;
                                    tree.qprob[nid] = 0.0f;
                                    cur = nid;
                                    added++;
                                }
                                if (added > 0) L.cp.skel_grafts++;
                            }
                        }
                    }
                }
            }
            const double tdr = sv_now();
            const int T = tree.M, pos0 = E->pos, nd_tree = T - 1;
            prof_take(-1);
            int stop_now = 0;
            size_t xb = 8;
            const int defer_ta_tree = (T > 1 && !s8_tier_2pass_is_active()) ? 1 : 0;
            if (defer_ta_tree) eng_set_defer_tier_account(E, 1);
            sv_stage_xmask(E, L.xst, tree.tokens, tree.parents, T);
            if (fuse_sync_on && sampling && gpu_samp_on) {
                double fw_tw0 = 0.0, fw_tw1 = 0.0;
                if (eng_forward_async_begin(E, tree.tokens, tree.parents, T, 0, p, &fw_tw0, &fw_tw1)) die("tree step", &L);
                const int32_t row0_stop = rank == 0 ? L.cancel : 0;
                uint64_t qp0 = 0, qp1 = 0;
                for (int r = 0; r < T && r < 16; r++) {
                    const uint64_t qb = (uint8_t)(int8_t)tree.par_qslot[r];
                    if (r < 8) qp0 |= qb << (r * 8);
                    else       qp1 |= qb << ((r - 8) * 8);
                }
                sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                        row0_stop, T, ss ? dsp_tree_qlog_dev(D, 0) : 0,
                                                        ss ? 2 : 0, 0, qp0, qp1, (sv_step*)d_send);
                if (cudaGetLastError() != cudaSuccess) die("tree samp gpu", &L);
                xb = sizeof(sv_step) * T;
                if (comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                    cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                    eng_forward_async_finish(E, T, p, fw_tw0, fw_tw1)) die("step exchange", &L);
                prof_take(T);
                const double tvf = sv_now();
                if (!cp_tree_on && dsp_record_step(D, T, 1000.0 * (tvf - tdr), tree_tmax > 1 ? 1000.0 * (tdr - ts) : 0.0)) die("cost sync", &L);
                stop_now = ((const sv_step*)h_recv)->stop != 0;
            } else {
                if (eng_forward_tree(E, tree.tokens, tree.parents, T, 0, p)) die("tree step", &L);
                prof_take(T);
                const double tvf = sv_now();
                if (!cp_tree_on && dsp_record_step(D, T, 1000.0 * (tvf - tdr), tree_tmax > 1 ? 1000.0 * (tdr - ts) : 0.0)) die("cost sync", &L);
                if (sampling || !tp8_fast_dec) {
                    const int32_t row0_stop = rank == 0 ? L.cancel : 0;
                    h_send[0].stop = row0_stop;
                    h_send[0].n = 0;
                    int tree_d_ready = 0;
                    if (sampling && gpu_samp_on) {
                        uint64_t qp0 = 0, qp1 = 0;
                        for (int r = 0; r < T && r < 16; r++) {
                            const uint64_t qb = (uint8_t)(int8_t)tree.par_qslot[r];
                            if (r < 8) qp0 |= qb << (r * 8);
                            else       qp1 |= qb << ((r - 8) * 8);
                        }
                        sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                                row0_stop, T, ss ? dsp_tree_qlog_dev(D, 0) : 0,
                                                                ss ? 2 : 0, 0, qp0, qp1, (sv_step*)d_send);
                        if (cudaGetLastError() != cudaSuccess) die("tree samp gpu", &L);
                        xb = sizeof(sv_step) * T;
                        tree_d_ready = 1;
                    } else if (sampling) {
                        if (cudaMemcpyAsync(h_logit, E->logits, (size_t)T * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                            k31_sync(E->s) != cudaSuccess) die("logits", &L);
                        for (int r = 0; r < T; r++) {
                            const uint16_t* hl = h_logit + (size_t)r * VR;
                            for (int i = 0; i < VR; i++) { order[i] = i; uint32_t u = (uint32_t)hl[i] << 16; float f; memcpy(&f, &u, 4); lv[i] = f == f ? f : -INFINITY; }
                            sv_step* hs = h_send + r;
                            if (r) hs->stop = 0;
                            const float* ql = (ss && tree.par_qslot[r] >= 0) ? dsp_tree_qlog(D, tree.par_qslot[r]) : 0;
                            sv_fill(hs, lv, order, rank, j->temperature, ql, VR);
                            hs->mh = 0; hs->gerr = 0; hs->grsv = 0;
                        }
                        xb = sizeof(sv_step) * T;
                    }
                    if ((!tree_d_ready && cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess) ||
                        comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                        cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                        k31_sync(E->s) != cudaSuccess) die("step exchange", &L);
                    stop_now = ((const sv_step*)h_recv)->stop != 0;
                } else {
                    stop_now = cancel_w != 0;
                }
            }
            int keep = 0, done = 0, m = 0;
            path[0] = 0;
            if (stop_now) {
                L.reason = K31_SV_R_CANCEL;
                keep = 1;
                done = 1;
            } else {
                int a = 1;
                int32_t bonus = 0;
                if (!sampling) {
                    a = dsp_verify_tree_greedy(&tree, p, path, &bonus);
                } else {
                    int cur = 0;
                    for (;;) {
                        const int64_t tpos = (int64_t)pos0 + tree.depth[cur] + 1;
                        int ch_node[K31_DSP_TOPK + 1], n_ch = 0;
                        int32_t ch_tok[K31_DSP_TOPK + 1];
                        float ch_qp[K31_DSP_TOPK + 1];
                        for (int ci = cur + 1; ci < T && n_ch <= K31_DSP_TOPK; ci++) {
                            if (tree.parents[ci] == cur) {
                                ch_node[n_ch] = ci;
                                ch_tok[n_ch] = tree.tokens[ci];
                                ch_qp[n_ch] = tree.qprob[ci];
                                n_ch++;
                            }
                        }
                        const int has_sv = ss && n_ch > 0 && tree.par_qslot[cur] >= 0;
                        sv_gather(cand, h_recv, xb, world, cur, has_sv);
                        if (has_sv) {
                            int32_t picked = -1;
                            const int win = sv_verify_tree_node(cand, j, tpos, sv_logz(h_recv, xb, world, cur),
                                                                sv_qlogz(h_recv, xb, world, cur), n_ch, ch_tok, ch_qp, &picked);
                            if (win >= 0) { cur = ch_node[win]; path[a++] = cur; continue; }
                            bonus = picked;
                            break;
                        } else {
                            const int32_t picked = sv_choose(cand, j, tpos, sv_logz(h_recv, xb, world, cur));
                            int win = -1;
                            for (int k = 0; k < n_ch; k++) if (ch_tok[k] == picked) { win = k; break; }
                            if (win >= 0) { cur = ch_node[win]; path[a++] = cur; continue; }
                            bonus = picked;
                            break;
                        }
                    }
                }
                m = a - 1;
                for (int r = 0; r < m; r++) c[r] = tree.tokens[path[r + 1]];
                c[m] = bonus;
                for (int r = 0; r <= m; r++) {
                    const int32_t t = c[r];
                    L.gen++; keep++;
                    if (COPY_N > 0) L.seq.push_back(t);
                    if (rank == 0) sv_event(front, K31_SV_TOKEN, t, L.gen - 1, 0, j->job_id, l);
                    int is_stop = 0;
                    for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) is_stop = 1;
                    if (is_stop) { L.reason = K31_SV_R_STOP; done = 1; break; }
                    if (L.gen >= j->max_tokens) { L.reason = K31_SV_R_LENGTH; done = 1; break; }
                }
                L.y = c[keep - 1];
                if (L.xst) for (int r = 0; r < keep; r++) L.xst = sv_xtml_next(L.xst, c[r]);
                int branched = 0, sp_m = 0;
                for (int r = 1; r < keep; r++) {
                    if (path[r] >= tree.spine_len) { branched = 1; break; }
                    sp_m = r;
                }
                if (branched) { L.tree_rescues++; L.tree_rescue_toks += (keep - 1) - sp_m; }
                if (!done && !cp_tree_on) dsp_tree_gate_update(&L.tgate, 1, keep, branched, -1, -1, c, keep);
            }
            xl_rows(L, l, 0, T, keep, pos0, &tree, path);
            if (defer_ta_tree && eng_finish_tier_account(E, T, keep, path)) die("tier account", &L);
            if (eng_commit_tree(E, T, path, keep)) die("tree commit", &L);
            if (D && dsp_commit_tree(D, path, keep)) die("drafter tree commit", &L);
            if (rank == 0) for (int r = 0; r < keep; r++) L.fed.push_back(tree.tokens[path[r]]);
            L.steps++; L.tree_steps++; L.drafted += nd_tree; L.accepted += keep - 1 < m ? keep - 1 : m; L.draft_s += tdr - ts;
            if (cp_tree_on) {
                const int ck = keep - 1 < m ? keep - 1 : m;
                L.copy_steps++; L.copy_kept += ck;
                if (L.cp.last_was_skel) L.cp.skel_kept += ck;
            }
            if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;
            if (dsp_log && rank == 0 && D) fprintf(stderr, "DTREE %d %d %d %d %d %.2f %.2f\n", l, pos0, T, m, keep, 1000 * (tdr - ts), 1000 * (sv_now() - tdr));
            if (done) L.phase = SV_L_DONE;
            return;
        }
        int c0_milli = -1, c2_milli = -1;
        if (D && !copied) {      // drafts: no more than the tokens still allowed (a step yields up to nd + 1) and the context room
            int kmax = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
            if (kmax > left) kmax = left;
            if (kmax > room) kmax = room;
            if (gram && !L.gdrafts) kmax = 0;      // no drafts under this grammar (the blob's flag): one row a step; the drafter's context still gets every kept row (dsp_commit below)
            if (kmax > 0) {
                float cf[K31_DSP_BLOCK];
                dsp_set_gpu_qlog(D, (!gram && gpu_samp_on) ? 1 : 0);
                dsp_set_sample(D, ss ? sv_salt(j->seed, SV_SALT_DRAFT) : 0, ss ? (float)(1.0 / j->temperature) : 0.0f);
                if (dsp_draft(D, L.y, d, cf)) die("draft", &L);
                c0_milli = cf[0] >= 0.0f && cf[0] <= 1.0f ? (int)(cf[0] * 1000.0f + 0.5f) : -1;
                c2_milli = cf[2] >= 0.0f && cf[2] <= 1.0f ? (int)(cf[2] * 1000.0f + 0.5f) : -1;
                nd = dsp_choose_k(cf, kmax, adapt, dsp_cost);      // rank-identical inputs only
            }
        }
        const double tdr = sv_now();
        const int T = 1 + nd, pos0 = E->pos;
        in[0] = L.y; for (int i = 0; i < nd; i++) in[1 + i] = d[i];
        gram_gs gg(L.gm);
        double tg = 0;
        if (gram) { tg = sv_now(); gs_masks(&gg, gram_dead(L.gm), j, d, nd, &L.gR); L.gt[0] += sv_now() - tg; }      // this rank's mask of every row the drafts can reach; the matcher is back where it was
        prof_take(-1);
        int stop_now = 0;
        size_t xb = 8;
        const int defer_ta_lin = (T > 1 && !s8_tier_2pass_is_active()) ? 1 : 0;
        if (defer_ta_lin) eng_set_defer_tier_account(E, 1);
        if (!gram) sv_stage_xmask(E, L.xst, in, 0, T);
        if (fuse_sync_on && sampling && !gram && gpu_samp_on) {
            double fw_tw0 = 0.0, fw_tw1 = 0.0;
            if (eng_forward_async_begin(E, in, 0, T, 0, p, &fw_tw0, &fw_tw1)) die("step", &L);
            const int32_t lin_stop = rank == 0 ? L.cancel : 0;
            const int qm = (ss && !copied && nd > 0) ? 1 : 0;
            sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                    lin_stop, T, qm ? dsp_qlog_dev(D) : 0,
                                                    qm, nd, 0, 0, (sv_step*)d_send);
            if (cudaGetLastError() != cudaSuccess) die("lin samp gpu", &L);
            xb = sizeof(sv_step) * T;
            if (comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                eng_forward_async_finish(E, T, p, fw_tw0, fw_tw1)) die("step exchange", &L);
            prof_take(T);
            if (D && !copied && !gram) {
                const double tvf = sv_now();
                if (dsp_record_step(D, T, 1000.0 * (tvf - tdr), T > 1 ? 1000.0 * (tdr - ts) : 0.0)) die("cost sync", &L);
            }
            stop_now = ((const sv_step*)h_recv)->stop != 0;
        } else {
            if (eng_forward(E, in, T, 0, p)) die("step", &L);
            prof_take(T);
            if (D && !copied && !gram) {
                const double tvf = sv_now();
                if (dsp_record_step(D, T, 1000.0 * (tvf - tdr), T > 1 ? 1000.0 * (tdr - ts) : 0.0)) die("cost sync", &L);
            }
            // the step exchange: rank 0's stop word (the lane's cancel), and the sampling candidates of every row
            if (sampling || gram || !tp8_fast_dec) {
                const int32_t lin_stop = rank == 0 ? L.cancel : 0;
                h_send[0].stop = lin_stop;
                h_send[0].n = 0;
                int lin_d_ready = 0;
                if (sampling && !gram && gpu_samp_on) {
                    const int qm = (ss && !copied && nd > 0) ? 1 : 0;
                    sv_k_fill_sampling<<<T, 256, 0, E->s>>>((const uint16_t*)E->logits, VR, rank, j->temperature,
                                                            lin_stop, T, qm ? dsp_qlog_dev(D) : 0,
                                                            qm, nd, 0, 0, (sv_step*)d_send);
                    if (cudaGetLastError() != cudaSuccess) die("lin samp gpu", &L);
                    xb = sizeof(sv_step) * T;
                    lin_d_ready = 1;
                } else if (sampling || gram) {      // (a greedy job with a grammar too: its token comes from the masked rows, not from p[])
                    if (cudaMemcpyAsync(h_logit, E->logits, (size_t)T * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                        k31_sync(E->s) != cudaSuccess) die("logits", &L);
                    if (gram) tg = sv_now();
                    for (int r = 0; r < T; r++) {      // row r < nd verifies draft r, drawn from the drafter's slot r
                        const uint16_t* hl = h_logit + (size_t)r * VR;
                        for (int i = 0; i < VR; i++) { order[i] = i; uint32_t u = (uint32_t)hl[i] << 16; float f; memcpy(&f, &u, 4); lv[i] = f == f ? f : -INFINITY; }
                        sv_step* hs = h_send + r;
                        if (r) hs->stop = 0;
                        const float* ql = ss && r < nd && !copied ? dsp_qlog(D) + (size_t)r * VR : 0;
                        if (gram) gs_fill(hs, lv, order, rank, j, &L.gR, r, ql, VR);      // the row's mask on the shard, then the candidates; mh, gerr
                        else { sv_fill(hs, lv, order, rank, j->temperature, ql, VR); hs->mh = 0; hs->gerr = 0; hs->grsv = 0; }      // (every full row carries the three words: the send buffer is reused)
                    }
                    if (gram) L.gt[1] += sv_now() - tg;
                    xb = sizeof(sv_step) * T;
                }
                if ((!lin_d_ready && cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess) ||
                    comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                    cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                    k31_sync(E->s) != cudaSuccess) die("step exchange", &L);
                stop_now = ((const sv_step*)h_recv)->stop != 0;
            } else {
                stop_now = cancel_w != 0;
            }
        }
        int keep = 0, done = 0, m = 0;
        // a lane with a grammar: the verdict and the tokens from the gathered rows, the same
        // on every rank (pos0: the position before the forward). A failed step takes the cancel form: one row kept, no
        // token, the matcher not advanced, the job ends with reason 5 or 6; nothing else of the engine is touched
        gs_out go; go.m = 0; go.fail = 0; go.frow = -1;
        if (gram && !stop_now) { tg = sv_now(); gs_accept(h_recv, xb, world, 0, T, j, (int64_t)pos0, d, nd, ss && !copied, &go); L.gt[2] += sv_now() - tg; }
        if (stop_now) { L.reason = K31_SV_R_CANCEL; keep = 1; done = 1; }
        else if (go.fail) { L.reason = go.fail; keep = 1; done = 1; gram_fail_line(L, l, go, pos0, T, 0, xb); }
        else {
            if (gram) { m = go.m; for (int r = 0; r <= m; r++) c[r] = go.c[r]; }
            else for (int r = 0; r < T; r++) {
                c[r] = p[r];
                if (sampling) {
                    const int sv = ss && r < nd && !copied;      // speculative sampling: this row verifies a drawn draft
                    sv_gather(cand, h_recv, xb, world, r, sv);
                    if (sv) {      // accepted: c[r] = d[r], on to the next row; rejected: c[r] = the residual draw, the step ends
                        const int acc = sv_verify(cand, j, (int64_t)pos0 + r + 1, sv_logz(h_recv, xb, world, r), sv_qlogz(h_recv, xb, world, r), d[r], &c[r]);
                        m = r;
                        if (!acc) break;
                        continue;
                    }
                    c[r] = sv_choose(cand, j, (int64_t)pos0 + r + 1, sv_logz(h_recv, xb, world, r));      // key = the chosen token's position
                }
                if (r < nd && d[r] != c[r]) { m = r; break; }
                m = r;      // all nd drafts accepted: m = nd, c[nd] is the step's extra token
            }
            // the step's tokens c[0 .. m]; a stop token or the length ends the job there (that token is not fed)
            for (int r = 0; r <= m; r++) {
                const int32_t t = c[r];
                L.gen++; keep++;
                if (COPY_N > 0) L.seq.push_back(t);
                if (rank == 0) sv_event(front, K31_SV_TOKEN, t, L.gen - 1, 0, j->job_id, l);
                int is_stop = 0;
                for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) is_stop = 1;
                if (is_stop) { L.reason = K31_SV_R_STOP; done = 1; break; }
                if (L.gen >= j->max_tokens) { L.reason = K31_SV_R_LENGTH; done = 1; break; }
            }
            L.y = c[keep - 1];
            if (!gram && L.xst) for (int r = 0; r < keep; r++) L.xst = sv_xtml_next(L.xst, c[r]);
            // the kept tokens into the matcher (never a stop id, nothing once the grammar is complete). Its answer differs
            // between the ranks: a line, nothing else
            if (gram) { tg = sv_now(); if (gs_advance(&gg, j, c, keep)) gram_refused_line(L, l, pos0, done); L.gt[3] += sv_now() - tg; }
        }
        if (gram) L.grows += T;
        xl_rows(L, l, 0, T, keep, pos0);
        if (defer_ta_lin && eng_finish_tier_account(E, T, keep, 0)) die("tier account", &L);
        // keep the rows in[0 .. keep - 1]: the engine and the drafter end exactly at the fed tokens
        if (keep < T && eng_rollback(E, T, keep)) die("rollback", &L);
        if (D && dsp_commit(D, keep)) die("drafter commit", &L);
        if (rank == 0) for (int r = 0; r < keep; r++) L.fed.push_back(in[r]);
        if (D && !copied && !gram && !done && keep > 0) dsp_tree_gate_update(&L.tgate, 0, keep, 0, c0_milli, c2_milli, c, keep);
        L.steps++; L.drafted += nd; L.accepted += keep - 1 < m ? keep - 1 : m; L.draft_s += tdr - ts;
        if (copied) {
            const int ck = keep - 1 < m ? keep - 1 : m;
            L.copy_steps++; L.copy_kept += ck;
            if (L.cp.last_was_skel) L.cp.skel_kept += ck;
        }
        if (E->pos < 2048 + K31_SV_TMAX) mden_owner = l;
        if (dsp_log && rank == 0 && D) fprintf(stderr, "DSTEP %d %d %d %d %d %.2f %.2f\n", l, pos0, T, m, keep, 1000 * (tdr - ts), 1000 * (sv_now() - tdr));
        if (done) L.phase = SV_L_DONE;
    };
    // one step of every lane in mask, their states in place (eng_forward_mb). Stage 3
    // (DSpark, K31_SV_MB_DRAFT=1): every lane drafts with its window bound in place, mb_choose gives each its draft
    // rows, one step verifies all blocks, then each lane accepts, rolls back and feeds its drafter on its own (the same
    // rules as x_decode). Stage 2 (no drafter or K31_SV_MB_DRAFT=0): one row a lane; the drafter is not fed: its
    // context jumps to the lane's position (the window keeps what it has; the output is not affected).
    auto x_decode_mb = [&](unsigned mask, unsigned cancel_mask = 0) {
        park_cur();      // every lane's state in its buffer
        int ls[K31_MB_MAX], pos[K31_MB_MAX], Tl[K31_MB_MAX], r0s[K31_MB_MAX], nd[K31_MB_MAX], kmx[K31_MB_MAX], c = 0;
        int32_t in[16], p[16], dr[K31_MB_MAX][K31_DSP_BLOCK];
        float cf[K31_MB_MAX][K31_DSP_BLOCK];
        int ssl[K31_MB_MAX]; const float* qrow[K31_MB_MAX];      // speculative sampling a lane; its drafter scores [B][V]
        int cpk[K31_MB_MAX];      // (K31_SV_COPY) a lane's copy drafts this step (0: it drafts with DSpark)
        int gram[K31_MB_MAX];     // the lane's job has a grammar: job data, as in x_decode
        unsigned run = 0;
        for (int l = 0; l < NLANE; l++) {
            if (!(mask >> l & 1)) continue;
            sv_lane& L = lanes[(size_t)l];
            if (L.phase != SV_L_DECODE || !L.parked) die("batched step (lane state)", &L);
            if (L.ppos + 1 > E->Cmax) { L.reason = K31_SV_R_CONTEXT; L.phase = SV_L_DONE; continue; }
            if (!L.mbset) { if (eng_mb_lane(E, l, L.sb, L.tbl.empty() ? 0 : &L.tbl[0], (int)L.tbl.size())) die("batched lane", &L); L.mbset = 1; }
            ls[c] = l; pos[c] = L.ppos; nd[c] = 0; kmx[c] = 0; ssl[c] = spec_samp(&L.job); qrow[c] = 0; cpk[c] = 0; gram[c] = (L.job.flags & 8) != 0; c++; run |= 1u << l;
        }
        if (!c) return;
        const double ts = sv_now();
        const int drafts = D && MBDRAFT;
        int nbd = 0;      // lanes that draft this step
        if (drafts) {      // each lane's drafts (rank-identical inputs), then the rows each gets
            int bi[K31_MB_MAX], bctx[K31_MB_MAX]; const void* bdev[K31_MB_MAX]; int32_t banc[K31_MB_MAX];
            for (int i = 0; i < c; i++) {
                sv_lane& L = lanes[(size_t)ls[i]];
                int kmax = tmax - 1 < K31_DSP_BLOCK ? tmax - 1 : K31_DSP_BLOCK;
                const int left = L.job.max_tokens - L.gen - 1, room = E->Cmax - L.ppos - 1;
                if (kmax > left) kmax = left;
                if (kmax > room) kmax = room;
                if (kmax > 16 - c) kmax = 16 - c;
                if (gram[i] && !L.gdrafts) kmax = 0;      // no drafts under this grammar (the blob's flag): the lane has one row, beside lanes that draft
                kmx[i] = kmax > 0 ? kmax : 0;
                if (L.pctx != L.ppos) {      // not expected (the window keeps what it has; the output is not affected)
                    if (rank == 0) fprintf(stderr, "[serve] lane %d: drafter context %d out of step with %d, continuing there\n", ls[i], L.pctx, L.ppos);
                    L.pctx = L.ppos;
                }
                if (kmx[i] > 0 && COPY_N > 0 && (cpk[i] = L.cp.draft(&L.seq[0], (int)L.seq.size(), kmx[i], dr[i])) > 0) {
                    // a copy: sure drafts for mb_choose (confidence 1), no more than it has, no draft run
                    kmx[i] = cpk[i];
                    for (int k = 0; k < K31_DSP_BLOCK; k++) cf[i][k] = k < cpk[i] ? 1.0f : 0.0f;
                    continue;
                }
                if (kmx[i] > 0) { bi[nbd] = i; bdev[nbd] = L.db; bctx[nbd] = L.pctx; banc[nbd] = L.y; nbd++; }
            }
            if (MBDRAFTB && nbd >= 2) {      // one forward for every drafting lane
                int32_t bd[K31_MB_MAX * K31_DSP_BLOCK]; float bc[K31_MB_MAX * K31_DSP_BLOCK];
                for (int b = 0; b < nbd; b++) {
                    const k31_sv_job* jb = &lanes[(size_t)ls[bi[b]]].job;
                    dsp_set_sample_mb(D, b, ssl[bi[b]] ? sv_salt(jb->seed, SV_SALT_DRAFT) : 0, ssl[bi[b]] ? (float)(1.0 / jb->temperature) : 0.0f);
                }
                if (dsp_draft_mb(D, nbd, bdev, bctx, banc, bd, bc)) die("batched draft", 0);
                for (int b = 0; b < nbd; b++) for (int k = 0; k < K31_DSP_BLOCK; k++) { dr[bi[b]][k] = bd[b * K31_DSP_BLOCK + k]; cf[bi[b]][k] = bc[b * K31_DSP_BLOCK + k]; }
                for (int b = 0; b < nbd; b++) if (ssl[bi[b]]) qrow[bi[b]] = dsp_mqlog(D) + (size_t)b * K31_DSP_BLOCK * VR;
            } else for (int b = 0; b < nbd; b++) {
                const int i = bi[b];
                sv_lane& L = lanes[(size_t)ls[i]];
                dsp_bind(D, L.db, L.pctx);
                dsp_set_sample(D, ssl[i] ? sv_salt(L.job.seed, SV_SALT_DRAFT) : 0, ssl[i] ? (float)(1.0 / L.job.temperature) : 0.0f);
                if (dsp_draft(D, L.y, dr[i], cf[i])) die("draft", &L);
                if (ssl[i]) {      // the next lane's draft overwrites the drafter's scores
                    float* q = &qlane[(size_t)i * K31_DSP_BLOCK * VR];
                    memcpy(q, dsp_qlog(D), (size_t)K31_DSP_BLOCK * VR * 4); qrow[i] = q;
                }
            }
            for (int b = 0; b < nbd; b++) {
                const int i = bi[b];
                const sv_lane& L = lanes[(size_t)ls[i]];
                for (int k = 0; k < K31_DSP_BLOCK; k++)      // a draft outside the vocabulary (never expected) or a NaN confidence: no drafts
                    if (dr[i][k] < 0 || dr[i][k] >= K31_VOCAB || !(cf[i][k] >= 0.0f && cf[i][k] <= 1.0f)) {
                        if (rank == 0) fprintf(stderr, "[serve] lane %d: draft %d = %d (confidence %g) at %d: no drafts this step\n", ls[i], k, dr[i][k], (double)cf[i][k], L.ppos);
                        kmx[i] = 0; break;
                    }
            }
            // rank-identical inputs only (as dsp_choose_k): the measured draft time differs between the ranks, and a
            // different row count on one rank breaks the step's collectives (t24 / t26: NaN in every row, the PEX
            // daemons killed by the inconsistent requests)
            const double dms_eff = dsp_cost > 0.0 ? dsp_cost : dsp_get_draft_ms(D);
            mb_choose(c, kmx, cf, adapt, MBDRAFTB && nbd >= 2 ? dms_eff + dsp_cost_mb * (nbd - 1) : dms_eff * (COPY_N > 0 ? nbd : c), nd);
        }
        int M = 0;
        for (int i = 0; i < c; i++) {
            r0s[i] = M; in[M++] = lanes[(size_t)ls[i]].y;
            for (int k = 0; k < nd[i]; k++) in[M++] = dr[i][k];
            Tl[i] = 1 + nd[i];
        }
        const double tdr = sv_now();
        // before the forward: this rank's masks of the rows of every lane with a grammar
        // (also when nothing drafts: nd 0), each into its lane's own gs_rows: all are made before any row is filled
        for (int i = 0; i < c; i++) if (gram[i]) {
            sv_lane& L = lanes[(size_t)ls[i]];
            gram_gs gg(L.gm);
            const double tg = sv_now();
            gs_masks(&gg, gram_dead(L.gm), &L.job, dr[i], nd[i], &L.gR);
            L.gt[0] += sv_now() - tg;
        }
        {
            uint8_t mb_xm[16] = {0};
            int any_xm = 0;
            for (int i = 0; i < c; i++) {
                const sv_lane& L = lanes[(size_t)ls[i]];
                if (!gram[i] && L.xst) {
                    uint8_t st = L.xst;
                    mb_xm[r0s[i]] = sv_xtml_mask(st);
                    any_xm = 1;
                    for (int k = 1; k < Tl[i]; k++) {
                        st = sv_xtml_next(st, in[r0s[i] + k]);
                        mb_xm[r0s[i] + k] = sv_xtml_mask(st);
                    }
                }
            }
            if (any_xm) eng_set_xmask(E, mb_xm, M);
        }
        prof_take(-1);
        if (eng_forward_mb(E, run, Tl, mden_owner, in, pos, p)) die("batched step", 0);
        prof_take(100 + c);
        int sampling = 0;
        for (int i = 0; i < c; i++) sampling |= lanes[(size_t)ls[i]].job.temperature > 0 || gram[i];      // (the logits to the host: a greedy lane with a grammar reads them too)
        if (sampling && (cudaMemcpyAsync(h_logit, E->logits, (size_t)M * VR * 2, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                         k31_sync(E->s) != cudaSuccess)) die("logits", 0);
        for (int i = 0; i < c; i++) {      // the exchange: each block's stop word (rank 0, in its first row) and the sampling candidates
            const sv_lane& L = lanes[(size_t)ls[i]];
            const double tgf = gram[i] ? sv_now() : 0;
            for (int k = 0; k < Tl[i]; k++) {
                const int r = r0s[i] + k;
                sv_step* hs = h_send + r;
                hs->stop = rank == 0 && k == 0 ? L.cancel : 0; hs->n = 0;
                hs->mh = 0; hs->gerr = 0; hs->grsv = 0;      // every full row carries the three words, a greedy plain lane's too: the send buffer is reused
                if (L.job.temperature > 0 || gram[i]) {      // row k < nd[i] verifies the lane's draft k (drawn: its slot k's scores)
                    const uint16_t* hl = h_logit + (size_t)r * VR;
                    for (int v = 0; v < VR; v++) { order[v] = v; uint32_t u = (uint32_t)hl[v] << 16; float f; memcpy(&f, &u, 4); lv[v] = f == f ? f : -INFINITY; }
                    const float* ql = ssl[i] && k < nd[i] && qrow[i] ? qrow[i] + (size_t)k * VR : 0;
                    if (gram[i]) gs_fill(hs, lv, order, rank, &L.job, &L.gR, k, ql, VR);      // the mask is the LANE's row k; the slot and the logits are the step's row r
                    else sv_fill(hs, lv, order, rank, L.job.temperature, ql, VR);
                }
            }
            if (gram[i]) lanes[(size_t)ls[i]].gt[1] += sv_now() - tgf;
        }
        const size_t xb = sizeof(sv_step) * (size_t)M;
        if (sampling || !tp8_fast_dec) {
            if (cudaMemcpyAsync(d_send, h_send, xb, cudaMemcpyHostToDevice, E->s) != cudaSuccess ||
                comm_allgather(comm, d_send, d_recv, xb, E->s) ||
                cudaMemcpyAsync(h_recv, d_recv, xb * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess ||
                k31_sync(E->s) != cudaSuccess) die("batched step exchange", 0);
        }
        for (int i = 0; i < c; i++) {
            const int l = ls[i], T = Tl[i], b0 = r0s[i];
            sv_lane& L = lanes[(size_t)l];
            const k31_sv_job* j = &L.job;
            const int stop_i = (sampling || !tp8_fast_dec) ? (((const sv_step*)h_recv + b0)->stop != 0) : (((cancel_mask >> l) & 1u) != 0);
            int keep = 0, done = 0, m = 0, cc[16];
            // as x_decode: the lane's rows b0 .. b0 + T - 1 of the exchange, pos[i] its
            // position before the step. A failed step ends this lane only: the other lanes of the step go on
            gs_out go; go.m = 0; go.fail = 0; go.frow = -1;
            double tg = 0;
            if (gram[i] && !stop_i) {
                tg = sv_now(); gs_accept(h_recv, xb, world, b0, T, j, (int64_t)pos[i], dr[i], nd[i], ssl[i] && qrow[i], &go); L.gt[2] += sv_now() - tg;
            }
            if (stop_i) { L.reason = K31_SV_R_CANCEL; keep = 1; done = 1; }
            else if (go.fail) { L.reason = go.fail; keep = 1; done = 1; gram_fail_line(L, l, go, pos[i], T, b0, xb); }
            else {
                if (gram[i]) { m = go.m; for (int r = 0; r <= m; r++) cc[r] = go.c[r]; }
                else for (int r = 0; r < T; r++) {      // as x_decode: the first draft that differs (or is rejected) ends the accepted run
                    cc[r] = p[b0 + r];
                    if (j->temperature > 0) {
                        const int sv = ssl[i] && r < nd[i] && qrow[i];
                        sv_gather(cand, h_recv, xb, world, b0 + r, sv);
                        if (sv) {
                            const int acc = sv_verify(cand, j, (int64_t)pos[i] + r + 1, sv_logz(h_recv, xb, world, b0 + r),
                                                      sv_qlogz(h_recv, xb, world, b0 + r), dr[i][r], &cc[r]);
                            m = r;
                            if (!acc) break;
                            continue;
                        }
                        cc[r] = sv_choose(cand, j, (int64_t)pos[i] + r + 1, sv_logz(h_recv, xb, world, b0 + r));      // key = the chosen token's position
                    }
                    if (r < nd[i] && dr[i][r] != cc[r]) { m = r; break; }
                    m = r;
                }
                for (int r = 0; r <= m; r++) {
                    const int32_t t = cc[r];
                    L.gen++; keep++;
                    if (COPY_N > 0) L.seq.push_back(t);
                    if (rank == 0) sv_event(front, K31_SV_TOKEN, t, L.gen - 1, 0, j->job_id, l);
                    int is_stop = 0;
                    for (int k = 0; k < j->n_stop && k < K31_SV_NSTOP; k++) if (t == j->stop_ids[k]) is_stop = 1;
                    if (is_stop) { L.reason = K31_SV_R_STOP; done = 1; break; }
                    if (L.gen >= j->max_tokens) { L.reason = K31_SV_R_LENGTH; done = 1; break; }
                }
                L.y = cc[keep - 1];
                if (!gram[i] && L.xst) for (int r = 0; r < keep; r++) L.xst = sv_xtml_next(L.xst, cc[r]);
                if (gram[i]) { gram_gs gg(L.gm); tg = sv_now(); if (gs_advance(&gg, j, cc, keep)) gram_refused_line(L, l, pos[i], done); L.gt[3] += sv_now() - tg; }
            }
            if (gram[i]) L.grows += T;
            xl_rows(L, l, b0, T, keep, pos[i]);
            // keep the rows in[b0 .. b0 + keep - 1]: the lane's state and its drafter end exactly at the fed tokens
            if (keep < T && eng_mb_rollback(E, l, keep)) die("batched rollback", &L);
            if (drafts) {
                dsp_bind(D, L.db, L.pctx);
                if (dsp_mb_commit(D, b0, keep)) die("batched drafter commit", &L);
                L.pctx = dsp_ctx_len(D);
            } else L.pctx = L.ppos + keep;      // stage 2: the drafter's context jumps
            L.ppos += keep;
            if (rank == 0) for (int r = 0; r < keep; r++) L.fed.push_back(in[b0 + r]);
            L.steps++; L.mbsteps++; L.drafted += nd[i]; L.accepted += keep - 1 < m ? keep - 1 : m; L.draft_s += (tdr - ts) / c;
            if (cpk[i] > 0) { L.copy_steps++; L.copy_kept += keep - 1 < m ? keep - 1 : m; }
            if (done) L.phase = SV_L_DONE;
        }
        if (drafts) dsp_bind(D, 0, 0);
        if (dsp_log && rank == 0) {
            fprintf(stderr, "MBSTEP %d lanes %d rows %.2f %.2f drafts %d%s", c, M, 1000 * (tdr - ts), 1000 * (sv_now() - tdr), nbd, MBDRAFTB && nbd >= 2 ? "b" : "");
            for (int i = 0; i < c; i++) fprintf(stderr, " %d:%d(%.2f)", ls[i], Tl[i], kmx[i] > 0 ? (double)cf[i][0] : -1.0);
            fprintf(stderr, "\n");
        }
    };
    auto x_end = [&](int l, int park) {      // the job's end: the pool check, its end state (parked or live), the commit
        sv_lane& L = lanes[(size_t)l];
        activate(l);       // (a lane cancelled in its prefill may not be the running one)
        int bad = 0;
        if (pool) {      // any refused write on any rank: every conversation is dropped
            h_send[0].stop = eng_pool_check(E) ? 1 : 0; h_send[0].n = 0;
            if (cudaMemcpyAsync(d_send, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess || comm_allgather(comm, d_send, d_recv, 8, E->s) ||
                cudaMemcpyAsync(h_recv, d_recv, 8 * (size_t)world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess || k31_sync(E->s) != cudaSuccess) die("pool check", &L);
            for (int w = 0; w < world; w++) bad |= ((const sv_step*)((const char*)h_recv + (size_t)w * 8))->stop;
            if (park >= 0) {      // other lanes run on: the end state becomes the slot's S2
                int sp = 0;
                if (eng_state_save(E, sbuf[park], &sp) || (D && dsp_state_save(D, dbuf[park]))) die("end state save", &L);
            }
        }
        if (rank == 0) {
            if (pool) {
                if (bad) {
                    fprintf(stderr, "[serve] pool: a write was refused: every conversation dropped, the running jobs stop\n"); poison = 1;
                    for (sv_lane& o : lanes) if (o.phase != SV_L_FREE) o.cancel = 1;
                }
                pool_commit(&PL, &L.plan, L.fed.empty() ? 0 : &L.fed[0], (int)L.fed.size(), !bad, park);
                const std::string js = pool_json(&PL);
                if (!sv_event(front, K31_SV_POOLINFO, (int)js.size(), 0, 0, L.job.job_id, l)) sv_send(front, js.data(), js.size());
                std::string why;
                if (pool_check(&PL, &why)) fprintf(stderr, "[serve] pool: invariant broken: %s\n", why.c_str());
            } else { live = L.fed; live_ok = 1; }
            sv_event(front, K31_SV_DONE, L.reason, L.gen, sv_now() - L.t1, L.job.job_id, l);
            prof_dump();
            char spec[256] = "", tpart[96] = "";
            if (L.tree_steps) snprintf(tpart, sizeof tpart, ", tree %ld/%ld", L.tree_steps, L.steps);
            if (L.tree_rescues) { const size_t n = strlen(tpart); snprintf(tpart + n, sizeof tpart - n, ", tree rescues %ld +%ld tok", L.tree_rescues, L.tree_rescue_toks); }
            if (D) snprintf(spec, sizeof spec, ", %ld steps (%.2f tokens a step, drafts %ld accepted %ld, draft %.1f ms a step%s)", L.steps,
                            L.steps ? (double)L.gen / L.steps : 0.0, L.drafted, L.accepted, L.steps ? 1000 * L.draft_s / L.steps : 0.0, tpart);
            if (L.mbsteps) { const size_t n = strlen(spec); snprintf(spec + n, sizeof spec - n, ", %ld batched steps", L.mbsteps); }
            if (COPY_N > 0) {
                const size_t n = strlen(spec);
                if (L.cp.skel_steps > 0 || L.cp.skel_grafts > 0)
                    snprintf(spec + n, sizeof spec - n, ", %ld copy steps kept %ld (skel %ld/%ld+%ld)",
                             L.copy_steps, L.copy_kept, L.cp.skel_steps, L.cp.skel_kept, L.cp.skel_grafts);
                else
                    snprintf(spec + n, sizeof spec - n, ", %ld copy steps kept %ld", L.copy_steps, L.copy_kept);
            }
            char pm[96] = "";
            if (pool) snprintf(pm, sizeof pm, ", pool %s slot %d%s", L.plan.action == POOL_CONTINUE ? "continue" : L.plan.action == POOL_SHARE ? "share" : "new", L.plan.slot,
                               park >= 0 ? " parked" : "");
            // a job with a grammar: what the grammar took of this rank's host time a step
            char gl[200] = "";
            if ((L.job.flags & 8) && L.steps) snprintf(gl, sizeof gl, ", grammar %.3f ms a step here (masks %.3f, fill %.3f, accept %.3f, advance %.3f; %.2f rows a step)",
                                                       1000 * (L.gt[0] + L.gt[1] + L.gt[2] + L.gt[3]) / L.steps, 1000 * L.gt[0] / L.steps, 1000 * L.gt[1] / L.steps,
                                                       1000 * L.gt[2] / L.steps, 1000 * L.gt[3] / L.steps, (double)L.grows / L.steps);
            char tp2s[448] = "";
            if (L.tp2_chunks > 0) {
                const double acc_pct = L.tp2_drafted > 0 ? (100.0 * (double)L.tp2_accepted / (double)L.tp2_drafted) : 0.0;
                const long pfc_tot = L.tp2_pfc_hits + L.tp2_pfc_misses;
                const double pfc_pct = pfc_tot > 0 ? (100.0 * (double)L.tp2_pfc_hits / (double)pfc_tot) : 0.0;
                snprintf(tp2s, sizeof tp2s, ", 2pass %ld chunks [p1 %ld/%ld p2 %ld] (draft %ld acc %ld [%.1f%%], skip %ld/%ld [cand %ld, +%ld tok], stree %ld/%ld [resc %ld +%ld tok], prom +%ld 2b +%ld 3/4b [pfc %ld/%ld %.0f%% w%ld], retries %ld | draft %.2fs prom %.2fs ver %.2fs)",
                         L.tp2_chunks, L.tp2_p1_steps, L.tp2_p1_gen, L.tp2_p2_steps, L.tp2_drafted, L.tp2_accepted, acc_pct,
                         L.tp2_skip_chunks, L.tp2_chunks, L.tp2_skip_cands, L.tp2_skip_toks,
                         L.tp2_tree_chunks, L.tp2_chunks, L.tp2_rescues, L.tp2_rescue_toks,
                         L.tp2_x2_prom, L.tp2_arq_prom, L.tp2_pfc_hits, pfc_tot, pfc_pct, L.tp2_pfc_waves, L.tp2_retries,
                         L.tp2_draft_s, L.tp2_prom_s, L.tp2_ver_s);
            }
            fprintf(stderr, "[serve] job %d lane %d: prompt %d (reused %d, %s%s), %d generated, prefill %.2f s, decode %.2f s (%.1f ms/token), %s%s%s%s\n", L.job.job_id, l, L.n, L.start,
                    L.mode == SV_COLD ? "cold" : L.mode == SV_SNAP ? "snapshot" : "live", pm, L.gen, L.t1 - L.t0, sv_now() - L.t1,
                    L.gen ? 1000 * (sv_now() - L.t1) / L.gen : 0.0, L.reason == K31_SV_R_STOP ? "stop" : L.reason == K31_SV_R_LENGTH ? "length" : L.reason == K31_SV_R_CANCEL ? "cancelled" :
                    L.reason == K31_SV_R_GRAM_RETRY ? "grammar: the ranks differ" : L.reason == K31_SV_R_GRAM_FAIL ? "grammar failure" : "context full", spec, gl, tp2s);
            fflush(stderr);
        }
        // the job's matcher and its bytes go here, on every rank: every way a job ends
        // passes this item (a stop id, the length, the context, a cancel in a step or in the prefill, a failed grammar
        // step, the front gone; a shutdown waits until no lane runs). After a failed step (reason 5 or 6, the same on
        // every rank) the rank also forgets the compiled text: the next job with it compiles afresh
        if (L.job.flags & 8) {
            gram_end(L.gm); L.gm = 0;
            if ((L.reason == K31_SV_R_GRAM_RETRY || L.reason == K31_SV_R_GRAM_FAIL) && L.gblob.size() > sizeof(k31_sv_gram))
                gram_forget(L.gblob.data() + sizeof(k31_sv_gram), L.gblob.size() - sizeof(k31_sv_gram));
            std::vector<char>().swap(L.gblob);
        }
        if (L.d_vis) { cudaFree(L.d_vis); L.d_vis = 0; }
        L.vis_spans.clear(); L.vis_imgs.clear(); std::vector<uint16_t>().swap(L.vis_patches);
        L.phase = SV_L_FREE; L.parked = 0;
        cur = -1;          // parked: the registers are of no slot; else they are the live slot's (the pool's live_slot)
        if (park >= 0 && mden_owner == l) mden_owner = -1;
    };

    // ---- rank 0: the front, the plans, the schedule
    struct sv_pend {
        k31_sv_job job;
        std::vector<int32_t> ids;
        std::vector<char> blob;
        std::vector<k31_sv_vis_img> vis_imgs;
        std::vector<uint16_t> vis_patches;
    };
    std::vector<sv_pend> pending;
    std::vector<sv_pend> bits_q;      // bit exchanges sent by the front, not begun yet
    auto send_w = [&](const sv_w& w, int l) {      // a work item to every rank (ADMIT: with the job, ids and table)
        for (int i = 1; i < world; i++) {
            int bad = sv_send(ctl[i], &w, sizeof w);
            if (!bad && w.type == SV_W_ADMIT) {
                const sv_lane& L = lanes[(size_t)l];
                sv_bc bc; memset(&bc, 0, sizeof bc); bc.job = L.job; bc.mode = L.mode; bc.start = L.start; bc.pw = L.pw;
                bc.gram_bytes = (int32_t)L.gblob.size();
                bc.n_vis_imgs = (int32_t)L.vis_imgs.size();
                bc.vis_patches = (int32_t)(L.vis_patches.size() / K31_VIS_PATCH_DIM);
                const int s0 = COPY_N > 0 ? 0 : L.start;
                bad = sv_send(ctl[i], &bc, sizeof bc) || sv_send(ctl[i], &L.ids[(size_t)s0], (size_t)(L.n - s0) * 4) ||
                      (pool && L.pw.ntbl > 0 && sv_send(ctl[i], &L.tbl[0], (size_t)L.pw.ntbl * 4)) ||
                      (pool && L.pw.nfree_words > 0 && sv_send(ctl[i], &L.free_bmap[0], (size_t)L.pw.nfree_words * 8)) ||
                      (bc.gram_bytes > 0 && sv_send(ctl[i], L.gblob.data(), (size_t)bc.gram_bytes)) ||
                      (bc.n_vis_imgs > 0 && sv_send(ctl[i], L.vis_imgs.data(), (size_t)bc.n_vis_imgs * sizeof(k31_sv_vis_img))) ||
                      (bc.vis_patches > 0 && i == vis_rank && sv_send(ctl[i], L.vis_patches.data(), L.vis_patches.size() * 2));
            }
            if (bad) { fprintf(stderr, "[serve] rank %d lost\n", i); _exit(70); }
        }
        if (w.type == SV_W_ADMIT && vis_rank != 0) {
            std::vector<uint16_t>().swap(lanes[(size_t)l].vis_patches);
        }
    };
    auto active = [&]() { int a = 0; for (const sv_lane& L : lanes) a += L.phase != SV_L_FREE; return a; };
    // one message from the front (blocking when wait); 0 ok, -1 the front went away
    auto take_msg = [&](int wait) -> int {
        if (front < 0) {
            if (!wait) return 0;
            front = accept(front_lfd, 0, 0); if (front < 0) return 0;
            sv_nodelay(front); fprintf(stderr, "[serve] front connected\n"); fflush(stderr);
        }
        if (!wait) {
            struct pollfd pf; pf.fd = front; pf.events = POLLIN; pf.revents = 0;
            if (poll(&pf, 1, 0) <= 0) return 0;
        }
        k31_sv_job j;
        if (sv_recv(front, &j, sizeof j) || j.magic != K31_SV_MAGIC) return -1;
        if (j.cmd == K31_SV_CANCEL) {
            for (sv_lane& L : lanes) if (L.phase != SV_L_FREE && L.job.job_id == j.job_id) L.cancel = 1;
            for (size_t i = 0; i < pending.size(); i++) if (pending[i].job.job_id == j.job_id) {
                sv_event(front, K31_SV_DONE, K31_SV_R_CANCEL, 0, 0, j.job_id, -1); pending.erase(pending.begin() + i); break;
            }
            return 0;
        }
        if (j.cmd == K31_SV_SHUTDOWN) { sv_pend sd; sd.job = j; pending.insert(pending.begin(), sd); return 0; }
        if (j.cmd == K31_SV_SCHED) {      // the schedule while running (serve.h): set the given values, answer them
            const int f = j.flags;
            if (((f & 1) && (j.max_tokens < 0 || j.max_tokens > 100)) || ((f & 2) && (j.n_ids < 0 || j.n_ids > E->Cmax)) ||
                ((f & 4) && j.top_k != 0 && j.top_k != 1) || ((f & 8) && (j.rsv < 0 || j.rsv > 3)) ||
                ((f & 16) && j.n_stop != 0 && j.n_stop != 1)) {
                sv_event(front, K31_SV_ERROR, 5, 0, 0, j.job_id, -1); return 0;
            }
            refresh_tp2_file();
            if (f & 1) SHARE = j.max_tokens;
            if (f & 2) SHORT = j.n_ids;
            if (f & 4) PREEMPT = j.top_k;
            if (f & 8) TREE_MODE = j.rsv;
            if (f & 16) {
                TWO_PASS = two_pass_sup ? j.n_stop : 0;
                if (two_pass_sup && access("/log/tp4_2pass", W_OK) == 0) {
                    if (FILE* fp = fopen("/log/tp4_2pass", "w")) {
                        fprintf(fp, "%d %d %d %d %d\n", TWO_PASS, TWO_PASS_K, TWO_PASS_BR, TWO_PASS_OVERLAP, TWO_PASS_K0);
                        fclose(fp);
                        struct stat st;
                        if (stat("/log/tp4_2pass", &st) == 0)
                            tp2_file_mt = (long)st.st_mtim.tv_sec * 1000000L + (long)(st.st_mtim.tv_nsec / 1000L);
                    }
                }
            }
            if (f & 31) { fprintf(stderr, "[serve] schedule: decode share %d %%, priority prompts <= %d rows, %s, spec_tree=%s, 2pass=%s\n", SHARE, SHORT,
                                  PREEMPT ? "they overtake a running prefill at its chunk's end" : "a running prefill finishes first",
                                  dsp_tree_mode_name(TREE_MODE), TWO_PASS ? "on" : "off"); fflush(stderr); }
            const double ms = cont_dec + cont_pre > 0 ? 100.0 * cont_dec / (cont_dec + cont_pre) : -1.0;
            const int dbit = (D && tmax > 1) ? (1 << 12) : 0;
            const int tp2_sbit = two_pass_sup ? (1 << 14) : 0;
            sv_event(front, K31_SV_SCHEDINFO, SHARE0, SHORT0, -1.0, j.job_id,
                     2 | PREEMPT0 | NLANE << 4 | ((TREE_MODE0 & 7) << 8) | (1 << 11) | dbit | (TWO_PASS0 ? (1 << 13) : 0) | tp2_sbit);
            sv_event(front, K31_SV_SCHEDINFO, SHARE, SHORT, ms, j.job_id,
                     PREEMPT | NLANE << 4 | ((TREE_MODE & 7) << 8) | (1 << 11) | dbit | (TWO_PASS ? (1 << 13) : 0) | tp2_sbit);
            return 0;
        }
        if (j.cmd == K31_SV_BITS) {      // the pairs follow; it starts at once, beside the jobs
            if (j.n_ids < K31_BITS_PAIR_INTS || j.n_ids % K31_BITS_PAIR_INTS || j.n_ids > K31_BITS_PAIR_INTS * (K31_LAYERS - 1) * K31_E) return -1;      // the framing is lost
            sv_pend pd; pd.job = j; pd.ids.resize((size_t)j.n_ids);
            if (sv_recv(front, &pd.ids[0], (size_t)j.n_ids * 4)) return -1;
            bits_q.push_back(pd);
            return 0;
        }
        if (j.cmd == K31_SV_SWAP) {      // the pairs follow; it waits in the queue until nothing runs (admit)
            if (j.n_ids < 4 || j.n_ids % 4 || j.n_ids > 4 * (K31_LAYERS - 1) * K31_E) return -1;      // the framing is lost
            sv_pend pd; pd.job = j; pd.ids.resize((size_t)j.n_ids);
            if (sv_recv(front, &pd.ids[0], (size_t)j.n_ids * 4)) return -1;
            pending.push_back(pd);
            return 0;
        }
        if (j.cmd == K31_SV_GRAM) {      // the vocabulary (serve.h): a query is answered at once
            if (!(j.flags & 1)) { gram_info(j.job_id); return 0; }
            if (j.rsv < (int32_t)sizeof(k31_vt_head) || j.rsv > K31_GRAM_TABLE_MAX) return -1;      // the framing is lost
            sv_pend pd; pd.job = j; pd.blob.resize((size_t)j.rsv);
            if (sv_recv(front, &pd.blob[0], pd.blob.size())) return -1;
            // the table every rank already uses: no work. Any other waits in the queue until nothing runs (admit)
            if (g_state == 2 && gram_fnv(pd.blob.data(), pd.blob.size()) == gram_table_hash()) { gram_info(j.job_id); return 0; }
            pending.push_back(pd);
            return 0;
        }
        if (j.cmd != K31_SV_GEN || j.n_ids < 1 || j.n_ids > E->Cmax) { sv_event(front, K31_SV_ERROR, 1, j.n_ids, 0, j.job_id, -1); return 0; }
        // a job with a grammar (serve.h: the reading rules, in their order). Flag and
        // byte count that do not go together, or a count no grammar has: where the next message begins is not known
        const int gram = (j.flags & 8) != 0;
        const int vis  = (j.flags & K31_SV_F_VISION) != 0;
        const int32_t max_rsv = vis ? K31_VIS_BLOB_MAX : (16 * 1024 * 1024);
        if (((gram || vis) ? j.rsv <= 0 : j.rsv != 0) || j.rsv > max_rsv) return -1;
        sv_pend pd; pd.job = j; pd.ids.resize((size_t)j.n_ids);
        if (sv_recv(front, &pd.ids[0], (size_t)j.n_ids * 4)) return -1;
        std::vector<char> raw_rsv;
        if (j.rsv > 0) {
            raw_rsv.resize((size_t)j.rsv);
            if (sv_recv(front, raw_rsv.data(), raw_rsv.size())) return -1;
        }
        size_t rsv_off = 0;
        if (gram) {      // all its bytes are read before any answer; then the first reason to refuse it, if any
            k31_sv_gram gh; memset(&gh, 0, sizeof gh);
            int why = 0, end = 0;
            for (int k = 0; k < j.n_stop && k < K31_SV_NSTOP; k++) end |= j.stop_ids[k] == K31_TOK_END;
            if (raw_rsv.size() <= sizeof(k31_sv_gram)) why = 1;
            else {
                memcpy(&gh, raw_rsv.data(), sizeof gh);
                const size_t gn = gh.text_bytes;
                if (gn < 1 || gn > K31_GRAM_TEXT_MAX || (!vis && sizeof(k31_sv_gram) + gn != raw_rsv.size()) ||
                    (vis && sizeof(k31_sv_gram) + gn >= raw_rsv.size())) why = (gn < 1 || gn > K31_GRAM_TEXT_MAX) ? 1 : 2;
                else if (gh.magic != K31_GR_MAGIC || gh.version != 1 || (gh.flags & ~1u) || memchr(raw_rsv.data() + sizeof gh, 0, gn)) why = 2;
                else if (g_state != 2) why = 3;
                else if (!end) why = 4;
                else {
                    pd.blob.assign(raw_rsv.begin(), raw_rsv.begin() + (long)(sizeof(k31_sv_gram) + gn));
                    rsv_off = sizeof(k31_sv_gram) + gn;
                }
            }
            if (why) { sv_event(front, K31_SV_ERROR, 6, why, 0, j.job_id, -1); return 0; }
            if (!(pd.job.temperature > GS_TMIN)) pd.job.temperature = 0;
        }
        if (vis) {
            const size_t rem = raw_rsv.size() - rsv_off;
            int vwhy = 0;
            k31_sv_vis_hdr vh; memset(&vh, 0, sizeof vh);
            if (rem < sizeof(k31_sv_vis_hdr)) vwhy = 1;
            else {
                memcpy(&vh, raw_rsv.data() + rsv_off, sizeof vh);
                if (vh.magic != K31_VIS_MAGIC || vh.version != 1 || vh.n_images < 1 || vh.n_images > K31_VIS_MAX_IMGS ||
                    vh.total_patches <= 0 || vh.total_vis_toks <= 0) vwhy = 2;
                else {
                    const size_t meta_b = sizeof(k31_sv_vis_hdr) + (size_t)vh.n_images * sizeof(k31_sv_vis_img);
                    const size_t patch_b = (size_t)vh.total_patches * K31_VIS_PATCH_DIM * sizeof(uint16_t);
                    if (rem != meta_b + patch_b) vwhy = 1;
                    else {
                        pd.vis_imgs.resize((size_t)vh.n_images);
                        memcpy(pd.vis_imgs.data(), raw_rsv.data() + rsv_off + sizeof(k31_sv_vis_hdr),
                               (size_t)vh.n_images * sizeof(k31_sv_vis_img));
                        int sum_p = 0, sum_v = 0, prev_end = 0;
                        for (uint16_t m = 0; m < vh.n_images; m++) {
                            const k31_sv_vis_img& im = pd.vis_imgs[m];
                            if (im.t < 1 || im.t > 4 || im.h < 2 || im.h > 512 || (im.h & 1) ||
                                im.w < 2 || im.w > 512 || (im.w & 1) ||
                                im.n_vis_toks != (im.h / 2) * (im.w / 2) ||
                                im.tok_pos0 < prev_end || im.tok_pos0 + im.n_vis_toks >= j.n_ids) {
                                vwhy = 2; break;
                            }
                            const int pm = (int)im.t * (int)im.h * (int)im.w;
                            if (pm <= 0 || pm > 65536) { vwhy = 2; break; }
                            sum_p += pm;
                            sum_v += im.n_vis_toks;
                            prev_end = im.tok_pos0 + im.n_vis_toks;
                        }
                        if (!vwhy && (sum_p != vh.total_patches || sum_v != vh.total_vis_toks)) vwhy = 2;
                        if (!vwhy && !vis_ready) vwhy = 3;
                        if (!vwhy) {
                            pd.vis_patches.resize((size_t)vh.total_patches * K31_VIS_PATCH_DIM);
                            memcpy(pd.vis_patches.data(), raw_rsv.data() + rsv_off + meta_b, patch_b);
                        }
                    }
                }
            }
            if (vwhy) { sv_event(front, K31_SV_ERROR, 7, vwhy, 0, j.job_id, -1); return 0; }
        }
        if (j.n_ids + 1 > E->Cmax) { sv_event(front, K31_SV_ERROR, 2, j.n_ids, 0, j.job_id, -1); return 0; }
        if (j.flags & 4) {      // a later part of a reply the front runs in parts (k31_think):
            size_t at = 0;      // ahead of the new jobs waiting (after a shutdown and the parts already waiting), as Expert Atlas requeues at the head
            while (at < pending.size() && (pending[at].job.cmd == K31_SV_SHUTDOWN || (pending[at].job.cmd == K31_SV_GEN && (pending[at].job.flags & 4)))) at++;
            pending.insert(pending.begin() + (long)at, pd);
        } else pending.push_back(pd);
        return 0;
    };
    auto front_gone = [&]() {      // every job stops (the lanes at their next step); a new front is accepted when idle
        if (front >= 0) close(front);
        front = -1;
        for (sv_lane& L : lanes) if (L.phase != SV_L_FREE) L.cancel = 1;
        pending.clear();
        fprintf(stderr, "[serve] front gone: every job cancelled\n"); fflush(stderr);
    };
    // admit pending jobs into free lanes (plans on rank 0, then the item to every rank, then here)
    auto admit = [&]() -> int {      // 1 = shutdown
        while (!pending.empty()) {
            if (pending[0].job.cmd == K31_SV_SHUTDOWN) { if (active()) return 0; return 1; }
            if (pending[0].job.cmd == K31_SV_SWAP) {      // the exchange of experts: alone, when no job runs
                if (active()) return 0;
                sv_pend pd = pending[0]; pending.erase(pending.begin());
                sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_SWAP; w.lane = -1; w.a = (int32_t)pd.ids.size(); w.b = pd.job.job_id;
                for (int i = 1; i < world; i++)
                    if (sv_send(ctl[i], &w, sizeof w) || sv_send(ctl[i], &pd.ids[0], pd.ids.size() * 4)) { fprintf(stderr, "[serve] rank %d lost\n", i); _exit(70); }
                x_swap(pd.ids, pd.job.job_id);
                continue;
            }
            // the vocabulary table: alone, when no job runs and no bit exchange runs or
            // waits (an exchange of experts ahead of it in the queue has run by now, one behind it waits for it); the
            // item to every rank, then here, and nothing else starts meanwhile: it returns when the ranks have answered
            if (pending[0].job.cmd == K31_SV_GRAM) {
                if (active() || bits_on || !bits_q.empty()) return 0;
                sv_pend pd = pending[0]; pending.erase(pending.begin());
                sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_GRAM; w.lane = -1; w.a = (int32_t)pd.blob.size(); w.b = pd.job.job_id;
                for (int i = 1; i < world; i++)
                    if (sv_send(ctl[i], &w, sizeof w) || sv_send(ctl[i], pd.blob.data(), pd.blob.size())) { fprintf(stderr, "[serve] rank %d lost\n", i); _exit(70); }
                x_gram(pd.blob, pd.job.job_id);
                continue;
            }
            // a bit exchange sent or running: no new job until it is done (the running
            // ones finish first, then it runs alone)
            if (bits_on || !bits_q.empty()) return 0;
            if (poison && active()) return 0;
            if (poison) poison = 0;
            int l = -1; for (int i = 0; i < NLANE && l < 0; i++) if (lanes[(size_t)i].phase == SV_L_FREE) l = i;
            if (l < 0) return 0;
            sv_pend pd = pending[0]; pending.erase(pending.begin());
            // a job with a grammar that waited behind a vocabulary table which then did
            // not load on every rank: refused as take_msg refuses it, before it takes a lane
            if ((pd.job.flags & 8) && g_state != 2) { sv_event(front, K31_SV_ERROR, 6, 3, 0, pd.job.job_id, -1); continue; }
            sv_lane& L = lanes[(size_t)l];
            L.job = pd.job; L.ids = pd.ids; L.gblob = pd.blob; L.n = pd.job.n_ids; L.order = ++admit_clock;
            refresh_tp2_file();
            if (two_pass_sup && !(L.job.flags & 8) && !(L.job.flags & 32) && ((L.job.flags & 16) || TWO_PASS))
                L.job.flags |= 16;
            else
                L.job.flags &= ~16;
            const size_t n = (size_t)L.n;
            memset(&L.pw, 0, sizeof L.pw); L.tbl.clear();
            if (pool) {      // the plan (a failed plan with nothing running: every conversation dropped, then cold)
                const int pre = (int)((uint32_t)L.job.flags >> 8);
                int r = pool_plan_job(&PL, &L.ids[0], (int)n, L.job.max_tokens, pre, L.job.flags & 1, &L.plan);
                if (r && !active()) { pool_commit(&PL, &L.plan, 0, 0, 0); r = pool_plan_job(&PL, &L.ids[0], (int)n, L.job.max_tokens, pre, 1, &L.plan); }
                if (r) {
                    if (active()) { pending.insert(pending.begin(), pd); return 0; }      // no room beside the running jobs: wait for them
                    sv_event(front, K31_SV_ERROR, 3, L.job.n_ids, 0, L.job.job_id, -1); continue;
                }
                const pool_plan& cp = L.plan;
                sv_pw& w = L.pw;
                w.action = cp.action; w.slot = cp.slot; w.start = cp.start; w.load = cp.load; w.save_live = cp.save_live; w.save_live_pos = cp.save_live_pos;
                w.ncopy = cp.ncopy; for (int c = 0; c < 2; c++) { w.copy_src[c] = cp.copy_src[c]; w.copy_dst[c] = cp.copy_dst[c]; }
                for (int c = 0; c < 4; c++) { w.save_pos[c] = cp.save_pos[c]; w.save_buf[c] = cp.save_buf[c]; }
                w.dense = cp.dense; w.nsave = cp.nsave; w.ntbl = (int32_t)cp.tbl.size();
                const int nfw = (PL.np + 63) / 64;
                L.free_bmap.assign((size_t)(nfw > 0 ? nfw : 0), 0ULL);
                for (int pg = 0; pg < PL.np; pg++) {
                    if (PL.ref[(size_t)pg] == 0) L.free_bmap[(size_t)(pg >> 6)] |= (1ULL << (pg & 63));
                }
                w.nfree_words = (int32_t)L.free_bmap.size();
                L.tbl = cp.tbl;
                L.start = cp.load == POOL_LOAD_COLD ? 0 : cp.start;
                L.mode = cp.load == POOL_LOAD_COLD ? SV_COLD : cp.load == POOL_LOAD_LIVE ? SV_LIVE : SV_SNAP;
            } else {
                // reuse: the live sequence (all of it must be a prefix and leave the last prompt token unfed), else the
                // snapshot at "last prompt - 1", else cold
                L.mode = SV_COLD; L.start = 0;
                if (!(L.job.flags & 1)) {
                    if (snap_ok && (size_t)snap_pos <= n - 1 && sv_common(snap_ids, &L.ids[0], n) >= (size_t)snap_pos) { L.mode = SV_SNAP; L.start = snap_pos; }
                    if (live_ok && live.size() <= n - 1 && live.size() > (size_t)L.start && sv_common(live, &L.ids[0], n) == live.size()) {
                        L.mode = SV_LIVE; L.start = (int32_t)live.size();
                    }
                }
            }
            sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_ADMIT; w.lane = l;
            L.vis_imgs.clear(); L.vis_patches.clear();
            if (L.job.flags & K31_SV_F_VISION) {
                size_t p_cur = 0;
                for (size_t vi = 0; vi < pd.vis_imgs.size(); vi++) {
                    const k31_sv_vis_img& im = pd.vis_imgs[vi];
                    const size_t pm = (size_t)im.t * (size_t)im.h * (size_t)im.w;
                    if (im.tok_pos0 + im.n_vis_toks > L.start) {
                        L.vis_imgs.push_back(im);
                        const size_t e0 = p_cur * K31_VIS_PATCH_DIM;
                        const size_t e1 = (p_cur + pm) * K31_VIS_PATCH_DIM;
                        L.vis_patches.insert(L.vis_patches.end(), pd.vis_patches.begin() + (long)e0, pd.vis_patches.begin() + (long)e1);
                    }
                    p_cur += pm;
                }
                if (L.vis_imgs.empty()) {
                    fprintf(stderr, "[serve] job %d lane %d: all %zu image(s) reused from prefix cache (0 ms MoonViT)\n",
                            L.job.job_id, l, pd.vis_imgs.size());
                    fflush(stderr);
                }
            }
            send_w(w, l);
            x_admit(l);
        }
        return 0;
    };
    auto exec_decode_w = [&](int l, int a_word, int tp2_w, int cancel_w) {
        const int wt0 = a_word & 0xF;
        const int tmode_w = (a_word >> 4) & 0xF;
        int burst_w = (a_word >> 8) & 0xFF;
        if (burst_w < 1) burst_w = 1;
        for (int bk = 0; bk < burst_w && lanes[(size_t)l].phase == SV_L_DECODE; bk++) {
            const int wt_k = (bk == 0) ? wt0 : (D ? dsp_tree_gate_want(&lanes[(size_t)l].tgate, tmode_w) : 0);
            x_decode(l, wt_k, tp2_w, cancel_w);
        }
    };
    auto run_w = [&](int type, int l, int a, int b, int c = 0) {      // a work item: to every rank, then here
        sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = (uint32_t)type; w.lane = l; w.a = a; w.b = b; w.c = c;
        send_w(w, l);
        if (type == SV_W_PREFILL) x_prefill(l, a, b, c);
        else if (type == SV_W_DECODE) exec_decode_w(l, a, b, c);
        else if (type == SV_W_DECODE_MB) x_decode_mb((unsigned)a, (unsigned)b);
        else if (type == SV_W_END) x_end(l, a);
    };
    auto finish = [&](int l) {      // END for a lane that is done: park its end state when other lanes run on
        int park = -1;
        if (pool && NLANE > 1) {
            int others = 0; for (int i = 0; i < NLANE; i++) others += i != l && lanes[(size_t)i].phase != SV_L_FREE;
            if (others) park = pool_park_reserve(&PL);      // (a job only waiting finds it live, as with one lane)
        }
        run_w(SV_W_END, l, park, 0);
    };
    auto decode_mb_turn = [&]() -> int {      // up to SLICE batched steps of every decoding lane; 0: fewer than BATCH decode
        int did = 0;
        for (int k = 0; k < SLICE; k++) {
            unsigned mask = 0, cmask = 0; int n = 0;
            for (int l = 0; l < NLANE; l++) if (lanes[(size_t)l].phase == SV_L_DECODE && !(lanes[(size_t)l].job.flags & 16)) {
                mask |= 1u << l;
                if (lanes[(size_t)l].cancel) cmask |= 1u << l;
                n++;
            }
            if (!BATCH || n < BATCH) break;
            run_w(SV_W_DECODE_MB, -1, (int)mask, (int)cmask);
            did = 1;
            for (int l = 0; l < NLANE; l++) if (lanes[(size_t)l].phase == SV_L_DONE) finish(l);
            if (take_msg(0) < 0) front_gone();
        }
        return did;
    };
    auto decode_turn = [&](int l) {      // up to SLICE steps of a lane (fewer when it ends)
        refresh_tp2_file();
        for (int k = 0; k < (NLANE > 1 ? SLICE : 1) && lanes[(size_t)l].phase == SV_L_DECODE; k++) {
            const sv_lane& Ld = lanes[(size_t)l];
            const int wt = D ? dsp_tree_gate_want(&Ld.tgate, TREE_MODE) : 0;
            int tp2_k_step = TWO_PASS_K;
            if (Ld.start == 0 && TWO_PASS_K0 >= 4 && tp2_k_step > TWO_PASS_K0) {
                if (Ld.tp2_chunks == 0) {
                    tp2_k_step = TWO_PASS_K0;
                } else if (Ld.tp2_chunks == 1) {
                    const int k_mid = (TWO_PASS_K0 + tp2_k_step) / 2;
                    if (k_mid < tp2_k_step) tp2_k_step = k_mid;
                }
            }
            const uint32_t ov_bits = TWO_PASS_OVERLAP ? (3u << 30) : (2u << 30);
            const int tp2_word = (int)((uint32_t)(tp2_k_step & 0xFFFF) | ((uint32_t)(TWO_PASS_BR & 0x3FFF) << 16) | ov_bits);
            const int is_tp2_job = (two_pass_sup && !(Ld.job.flags & 8) && (Ld.job.flags & 16)) ? 1 : 0;
            int burst = 1;
            if (!is_tp2_job && SV_BURST > 1 && active() == 1 && pending.empty() &&
                !bits_on && bits_q.empty() && !Ld.cancel && !(Ld.job.flags & 8) && (COPY_N > 0 || Ld.start == 0)) {
                burst = SV_BURST <= 16 ? SV_BURST : 16;
            }
            const int a_word = (wt & 0xF) | ((TREE_MODE & 0xF) << 4) | ((burst & 0xFF) << 8);
            run_w(SV_W_DECODE, l, a_word, tp2_word, Ld.cancel);
            if (lanes[(size_t)l].phase == SV_L_DONE) finish(l);
            if (take_msg(0) < 0) front_gone();
        }
    };

    if (rank == 0) {
        int rr = 0;
        double owed = 0;      // decode time owed to the decoding lanes by the long prefill chunks run before
        int turned = 0;       // the decoding lanes had their turn since the last long chunk
        for (;;) {
            // the front: block when nothing is to be done, else look without waiting
            const int idle = active() == 0 && pending.empty() && !bits_on && bits_q.empty();
            if (take_msg(idle) < 0) { front_gone(); continue; }
            // what else is there; a message that loses the framing drops the connection here too
            while (front >= 0) {
                if (take_msg(0) < 0) { front_gone(); break; }
                struct pollfd pf; pf.fd = front; pf.events = POLLIN; pf.revents = 0; if (poll(&pf, 1, 0) <= 0) break;
            }
            if (admit()) {      // shutdown
                sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_SHUTDOWN;
                send_w(w, -1);
                fprintf(stderr, "[serve] shutdown\n"); break;
            }
            for (int l = 0; l < NLANE; l++) {      // a cancelled prefill ends at its chunk boundary (no decode step)
                sv_lane& L = lanes[(size_t)l];
                if (L.phase == SV_L_PREFILL && L.cancel) { L.reason = K31_SV_R_CANCEL; L.phase = SV_L_DONE; }
                if (L.phase == SV_L_DONE) finish(l);
            }
            // bit exchanges: when no job runs
            // a plan (one at a time; to every rank, then here), then its batches one after another, each when
            // this rank has read it (the other ranks wait for their reads in x_bits_commit)
            while (!bits_q.empty() && (bits_on || !active())) {
                sv_pend pd = bits_q[0]; bits_q.erase(bits_q.begin());
                if (bits_on) { sv_event(front, K31_SV_XBITS, K31_BITS_E_BUSY, (int)(pd.ids.size() / K31_BITS_PAIR_INTS), 0, pd.job.job_id, 2); continue; }
                sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_BITS; w.lane = -1; w.a = (int32_t)pd.ids.size(); w.b = pd.job.job_id;
                for (int i = 1; i < world; i++)
                    if (sv_send(ctl[i], &w, sizeof w) || sv_send(ctl[i], &pd.ids[0], pd.ids.size() * 4)) { fprintf(stderr, "[serve] rank %d lost\n", i); _exit(70); }
                x_bits_start(pd.ids, pd.job.job_id);
            }
            if (bits_on && eng_bits_ready(bits_next, active() ? 0 : 20)) {
                sv_w w; memset(&w, 0, sizeof w); w.magic = K31_SV_MAGIC; w.type = SV_W_BITS_COMMIT; w.lane = -1; w.a = bits_next;
                send_w(w, -1);
                x_bits_commit(bits_next);
            }
            if (!active()) continue;
            // the prefill: a short one first (the fewest rows left), else first come first served; beside decoding
            // lanes in chunks, with decode rounds in between
            // without overtaking (PREEMPT 0) a prefill that has begun its chunks goes on first
            int pl_ = -1; uint64_t po = 0; int pshort = -1, pleft = 0, pbegun = -1;
            for (int l = 0; l < NLANE; l++) {
                const sv_lane& L = lanes[(size_t)l];
                if (L.phase != SV_L_PREFILL) continue;
                const int lf = L.n - 1 - L.from;
                if (lf <= SHORT && (pshort < 0 || lf < pleft)) { pshort = l; pleft = lf; }
                if (pl_ < 0 || L.order < po) { pl_ = l; po = L.order; }
                if (L.from > L.from0 && (pbegun < 0 || L.order < lanes[(size_t)pbegun].order)) pbegun = l;
            }
            if (!PREEMPT && pbegun >= 0) pl_ = pbegun;
            else if (pshort >= 0) pl_ = pshort;
            int ndec = 0; for (const sv_lane& L : lanes) ndec += L.phase == SV_L_DECODE;
            if (pl_ >= 0) {
                sv_lane& L = lanes[(size_t)pl_];
                const int left = L.n - 1 - L.from;
                const bool longp = NLANE > 1 && left > SHORT;
                // decoding lanes before a long chunk: one turn each at least, and the time the chunks before owe them
                // (K31_SV_DECODE_SHARE percent; a job that arrived during a chunk decodes before the next one)
                if (longp && ndec > 0 && !turned) {
                    const double t2 = sv_now();
                    for (;;) {
                        int any = decode_mb_turn();
                        if (!any) for (int l = 0; l < NLANE; l++) if (lanes[(size_t)l].phase == SV_L_DECODE) { any = 1; decode_turn(l); }
                        if (!any || front < 0 || sv_now() - t2 >= owed) break;
                    }
                    cont_add(1, sv_now() - t2);
                    owed = 0; turned = 1;
                    continue;      // admissions and the choice again (a lane may have ended, another arrived)
                }
                int b = L.n - 1;
                int pre_mode = 0;
                if (L.eval_dump >= 2 && L.from < (int)L.eval_asst.size()) {
                    const uint8_t is_a = L.eval_asst[(size_t)L.from];
                    int span_end = L.from + 1;
                    while (span_end < L.n - 1 && L.eval_asst[(size_t)span_end] == is_a) span_end++;
                    if (is_a) {
                        b = (L.from + 16 < span_end) ? (L.from + 16) : span_end;
                        if (L.from < 2048 && b > 2048) b = 2048;
                        pre_mode = (two_pass_sup && (L.job.flags & 16)) ? (L.eval_dump == 3 ? 3 : 2) : 1;
                    } else {
                        b = span_end;
                        if (NLANE > 1 && left > SHORT && L.from + CHUNK < b) b = L.from + CHUNK;
                    }
                    if (L.from == 0) pre_mode |= 16;
                } else {
                    // in chunks whenever several lanes exist (a job arriving meanwhile is admitted at the next chunk's
                    // boundary, a short one runs first); alone in one piece
                    if (NLANE > 1 && left > SHORT && L.from + CHUNK < b) b = L.from + CHUNK;
                    refresh_tp2_file();
                    if (TWO_PASS_OVERLAP) pre_mode |= 32;
                }
                if (pool) for (int k = L.sk; k < L.pw.nsave; k++) if (L.pw.save_pos[k] > L.from && L.pw.save_pos[k] < b) { b = L.pw.save_pos[k]; break; }
                const double t_ = sv_now();
                run_w(SV_W_PREFILL, pl_, L.from, b, pre_mode);
                const double dt = sv_now() - t_;
                if (longp && ndec > 0) cont_add(0, dt);
                if (longp && SHARE > 0) {      // the decoding lanes' share of the time (owed to the lanes decoding by then)
                    owed += SHARE >= 100 ? 1e30 : dt * SHARE / (100.0 - SHARE);
                    if (owed > 4 * dt && SHARE < 100) owed = 4 * dt;
                }
                turned = 0;
                continue;
            }
            // decode: batched when BATCH or more lanes decode, else round robin over the lanes, SLICE steps a turn
            if (decode_mb_turn()) continue;
            for (int k = 0; k < NLANE; k++) {
                const int l = (rr + k) % NLANE;
                if (lanes[(size_t)l].phase == SV_L_DECODE) { decode_turn(l); rr = (l + 1) % NLANE; break; }
            }
        }
    } else {
        for (;;) {
            sv_w w;
            if (sv_recv(ctl[0], &w, sizeof w) || w.magic != K31_SV_MAGIC) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
            if (w.type == SV_W_SHUTDOWN) break;
            if (w.type == SV_W_DECODE_MB) {      // a lane mask, no lane (lane -1)
                if (w.a <= 0 || ((unsigned)w.a >> NLANE)) { fprintf(stderr, "[rank %d] serve: bad lane mask 0x%x\n", rank, (unsigned)w.a); _exit(70); }
                x_decode_mb((unsigned)w.a, (unsigned)w.b);
                continue;
            }
            if (w.type == SV_W_BITS) {      // the pairs follow
                if (w.a < K31_BITS_PAIR_INTS || w.a % K31_BITS_PAIR_INTS || w.a > K31_BITS_PAIR_INTS * (K31_LAYERS - 1) * K31_E) { fprintf(stderr, "[rank %d] serve: bad bit exchange item (%d)\n", rank, w.a); _exit(70); }
                std::vector<int32_t> v((size_t)w.a);
                if (sv_recv(ctl[0], &v[0], v.size() * 4)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                x_bits_start(v, w.b);
                continue;
            }
            if (w.type == SV_W_BITS_COMMIT) { x_bits_commit(w.a); continue; }
            if (w.type == SV_W_GRAM) {      // the vocabulary table follows
                if (w.a < (int32_t)sizeof(k31_vt_head) || w.a > K31_GRAM_TABLE_MAX) { fprintf(stderr, "[rank %d] serve: bad vocabulary item (%d)\n", rank, w.a); _exit(70); }
                std::vector<char> tb((size_t)w.a);
                if (sv_recv(ctl[0], &tb[0], tb.size())) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                x_gram(tb, w.b);
                continue;
            }
            if (w.type == SV_W_SWAP) {      // the pairs follow
                if (w.a < 4 || w.a % 4 || w.a > 4 * (K31_LAYERS - 1) * K31_E) { fprintf(stderr, "[rank %d] serve: bad exchange item (%d)\n", rank, w.a); _exit(70); }
                std::vector<int32_t> v((size_t)w.a);
                if (sv_recv(ctl[0], &v[0], v.size() * 4)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                x_swap(v, w.b);
                continue;
            }
            if (w.lane < 0 || w.lane >= NLANE) { fprintf(stderr, "[rank %d] serve: bad lane %d\n", rank, w.lane); _exit(70); }
            sv_lane& L = lanes[(size_t)w.lane];
            if (w.type == SV_W_ADMIT) {
                sv_bc bc;
                if (sv_recv(ctl[0], &bc, sizeof bc)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                L.job = bc.job; L.mode = bc.mode; L.start = bc.start; L.pw = bc.pw; L.n = bc.job.n_ids;
                L.ids.assign((size_t)L.n, 0);
                const int s0 = COPY_N > 0 ? 0 : L.start;      // copy drafts: the whole prompt (rank 0's send_w)
                if (sv_recv(ctl[0], &L.ids[(size_t)s0], (size_t)(L.n - s0) * 4)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                L.tbl.assign((size_t)(pool && bc.pw.ntbl > 0 ? bc.pw.ntbl : 0), 0);
                if (!L.tbl.empty() && sv_recv(ctl[0], &L.tbl[0], L.tbl.size() * 4)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                L.free_bmap.assign((size_t)(pool && bc.pw.nfree_words > 0 ? bc.pw.nfree_words : 0), 0ULL);
                if (!L.free_bmap.empty() && sv_recv(ctl[0], &L.free_bmap[0], L.free_bmap.size() * 8)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                L.gblob.clear();
                if (bc.gram_bytes > 0) {
                    if (bc.gram_bytes <= (int32_t)sizeof(k31_sv_gram) || bc.gram_bytes > (int32_t)sizeof(k31_sv_gram) + K31_GRAM_TEXT_MAX) { fprintf(stderr, "[rank %d] serve: bad grammar bytes (%d)\n", rank, bc.gram_bytes); _exit(70); }
                    L.gblob.resize((size_t)bc.gram_bytes);
                    if (sv_recv(ctl[0], &L.gblob[0], L.gblob.size())) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                }
                L.vis_imgs.clear(); L.vis_patches.clear();
                if (bc.n_vis_imgs > 0) {
                    if (bc.n_vis_imgs > K31_VIS_MAX_IMGS || bc.vis_patches <= 0) { fprintf(stderr, "[rank %d] serve: bad vision admit (%d, %d)\n", rank, bc.n_vis_imgs, bc.vis_patches); _exit(70); }
                    L.vis_imgs.resize((size_t)bc.n_vis_imgs);
                    if (sv_recv(ctl[0], L.vis_imgs.data(), (size_t)bc.n_vis_imgs * sizeof(k31_sv_vis_img))) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                    if (rank == vis_rank) {
                        L.vis_patches.resize((size_t)bc.vis_patches * K31_VIS_PATCH_DIM);
                        if (sv_recv(ctl[0], L.vis_patches.data(), L.vis_patches.size() * 2)) { fprintf(stderr, "[rank %d] serve: rank 0 lost\n", rank); _exit(70); }
                    }
                }
                x_admit(w.lane);
            } else if (w.type == SV_W_PREFILL) x_prefill(w.lane, w.a, w.b, w.c);
            else if (w.type == SV_W_DECODE) exec_decode_w(w.lane, w.a, w.b, w.c);
            else if (w.type == SV_W_END) x_end(w.lane, w.a);
            else { fprintf(stderr, "[rank %d] serve: bad work item %u\n", rank, w.type); _exit(70); }
        }
        if (rank != 0) fprintf(stderr, "[rank %d] serve: shutdown\n", rank);
    }
    eng_bits_abort(E);      // a bit exchange still reading: its reader stops (the tables stay as they are)
    arq_model_free(E->m);
    for (int i = 0; i < world; i++) if (ctl[i] >= 0) close(ctl[i]);
    if (front >= 0) close(front);
    if (front_lfd >= 0) close(front_lfd);
    if (ctl_lfd >= 0) close(ctl_lfd);
    for (size_t i = 0; i < sbuf.size(); i++) { cudaFree(sbuf[i]); cudaFree(dbuf[i]); }
    for (sv_lane& L : lanes) { if (L.sb) cudaFree(L.sb); if (L.db) cudaFree(L.db); if (L.d_vis) cudaFree(L.d_vis); }
    if (d_eval_fh) cudaFree(d_eval_fh);
    if (tp2_snap) cudaFree(tp2_snap);
    if (tp2_dsnap) cudaFree(tp2_dsnap);
    cudaFree(snap); cudaFree(dsnap); cudaFree(d_send); cudaFree(d_recv); cudaFreeHost(h_send); cudaFreeHost(h_recv); cudaFreeHost(h_logit);
    return 0;
}
