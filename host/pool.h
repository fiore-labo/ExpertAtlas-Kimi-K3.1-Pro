// pool.h: the pool cache's planner (rank 0 of the endpoint), adapted from Expert Atlas's CACHE=pool for K3.1.
//
// The engine's latent and index-key caches are np physical pages behind a table (host/fwd.h eng_pool_*); a block =
// one page on every DCP member = bp positions (64 x dcp). A slot is one kept conversation: the tokens whose cache rows
// are valid (seq), its blocks (logical block -> physical page, pages counted by references), the length of its last
// prompt, an LRU tick, and up to three saved sequence states (KDA + DSpark, nsnap buffers shared by all slots):
//   S0 = the end of the common preamble (system + tools, a hint from the front; shared by slots with the same tokens),
//   S1 = its last prompt - 1, S2 = its committed end (saved when another slot takes the engine).
// K3.1's KDA layers carry a recurrent state, so a sequence can only resume where a state exists: the engine's live
// state (the slot it ran last, at its committed end) or one of the saved ones. Actions as Expert Atlas: CONTINUE the
// slot (the same conversation's next turn), SHARE its full blocks into a new slot (the partial block is copied: it
// cannot be recomputed without the state at the block start), or NEW. Eviction: the slot cap, then the least recently
// used slots from their tail blocks. Better C: plain structs and vectors, no exceptions.
//
// a saved state is a point. A session (slot) keeps its own points: the tail (its committed end: the live state or S2), the
// request start (S3: where its last job started reading, always saved now), the backup
// and S1 only with K31_POOL_EDIT=1.
// Shared points are found by comparing tokens: where a new prompt leaves the deepest matching session (the branch,
// at least 1,024 tokens and 2,048 past the resume position), the job saves a state that every session with those
// tokens references; the front's preamble (S0) is one of them. A saved point of a running session can be resumed
// from (SHARE only). When no buffer is free: idle sessions' extra points first, then shared points, then tails
// (least recently used first in each). Each plan is logged with its kind (continue / shallow / deep miss) and the
// cached rows it computed again (the miss depth) for /v1/pool and the panel.
#pragma once
#include <stdint.h>
#include <string>
#include <vector>

enum { POOL_NEW = 0, POOL_CONTINUE = 1, POOL_SHARE = 2 };
enum { POOL_LOAD_LIVE = -1, POOL_LOAD_COLD = -2 };

typedef struct {
    int action, slot, start;          // the slot the job runs in, the resume position (rows [0, start) are reused)
    int src_slot;                     // SHARE / CONTINUE: the slot the rows come from (= slot for CONTINUE), -1 NEW
    int load;                         // snapshot buffer to load at start, POOL_LOAD_LIVE (the engine as it is), POOL_LOAD_COLD
    int save_live, save_live_pos;     // first: save the engine's live state (the previous slot's end) into this buffer (-1 none)
    int ncopy; int copy_src[2], copy_dst[2];   // physical pages to copy (the shared partial block made private)
    int dense;                        // rebuild the dense region for [0, start) (> 0) before the prefill
    int nsave; int save_pos[4], save_buf[4];   // during the prefill: save the state at these positions into these buffers
                                      // (ascending: the request start, the preamble, the branch, S1)
    int write_hi;                     // rows the job may write: [start, write_hi)
    int prompt_n;                     // the job's prompt length
    int branch_buf;                   // (points) the shared point this job saves at the branch, -1 none: the sessions with
                                      // those tokens reference it at the commit once it is written
    std::vector<int> tbl;             // the table: logical block -> physical page, ceil(write_hi / bp) entries
} pool_plan;

typedef struct {
    long plans, continued, shared, created, cold, evicted_slots, evicted_blocks, reused_tokens, prompt_tokens;
    long miss_shallow, miss_deep, miss_tokens, branches;      // misses by kind, their cached rows computed again, shared points placed
    long evicted_points, park_fails;      // buffers taken from their points for a new one; ends with no buffer for the state while others ran
} pool_stats;

// the roles of a session's own points; shared points are in pool_slot.sh
enum { PT_PROMPT = 0, PT_TAIL = 1, PT_START = 2, PT_BACKUP = 3, PT_NEXT = 4, PT_NOWN = 5 };
// a plan's resume, for the log: from nothing, the tail, an own point (a shallow miss), a shared point (a deep miss)
enum { PK_NEW = 0, PK_CONTINUE = 1, PK_SHALLOW = 2, PK_DEEP = 3 };

typedef struct {
    long seq; int slot, src, kind, role;  // role: PT_* of the point resumed from, 5 = shared, 6 = live, -1 none
    int prompt, start, match, tail;       // the prompt, the resume position, the tokens it has in common with the source, the source's tail
    int miss;                             // cached rows computed again: min(match, tail) - start (0 for a continue)
} pool_logent;

struct pool_slot {
    int id; uint64_t tick; int busy;
    std::vector<int32_t> seq;         // tokens whose cache rows are valid
    std::vector<int> blocks;          // logical block -> physical page
    int prompt_end;                   // the length of its last prompt
    int own[PT_NOWN];                 // its own points: buffer index or -1 (S1 = PT_PROMPT, S2 = PT_TAIL, S3 = PT_START)
    std::vector<int> sh;              // the shared points on its tokens (S0, the branches), ascending positions
};

struct pool_snapbuf { int pos; int refs; uint64_t tick; int pin; std::vector<int32_t> toks; int saved; };   // toks: a shared point's tokens;
                                      // saved: 0 while a planned S0 is not written yet
                                      // (its job's prefill has not reached it); never shared with another slot nor loaded then
                                      // pin: reserved for a job's end state (pool_park_reserve), never taken

struct k31_pool {
    int np, bp, cmax, max_slots, nsnap, tail;
    int edit;                         // save S1 (prompt - 1: a regenerated prompt) and S3 (a job's start: an edited
                                      // last message) too; 0 (K31_POOL_EDIT default): S0 and the end state S2 only
    int points;                       // K31_POOL_POINTS (1 default): the points (pool.h top); 0: the rules before
    int bmin, bgap;                   // a shared point at a branch: at least bmin tokens, bgap past the resume position
    uint64_t clock; int next_id;
    int live_slot, live_pos;          // the slot whose state the engine holds (at live_pos = its committed end), -1 none
    std::vector<int> ref;             // per physical page
    std::vector<pool_slot> slots;
    std::vector<pool_snapbuf> snaps;  // per buffer (refs 0 = free)
    pool_stats st;
    std::vector<pool_logent> log;     // the last plans (a ring of 32, oldest first)
};

void pool_init(k31_pool* P, int np, int bp, int cmax, int max_slots, int nsnap);
// plan the job (prompt ids [n], max_tokens new tokens at most, pre = the preamble's tokens (0: none), cold = no reuse)
int pool_plan_job(k31_pool* P, const int32_t* ids, int n, int max_tokens, int pre, int cold, pool_plan* out);
// after the job: the slot's valid tokens are fed [nfed] (the prompt minus its last token + the fed outputs); the
// engine now holds that slot's state at nfed. ok = 0 (a refused write or a failure): every slot is dropped.
// park >= 0: the engine leaves this job's end state, saved into buffer park
// (pool_park_reserve) = its S2, and holds no live state; park < 0: the engine keeps it live (one job at a time)
void pool_commit(k31_pool* P, const pool_plan* pl, const int32_t* fed, int nfed, int ok, int park = -1);
// a buffer for a job's end state (pinned until pool_commit), -1 if none can be had
int pool_park_reserve(k31_pool* P);
void pool_snap_saved(k31_pool* P, int slot, int b);   // the engine wrote buffer b for the job in slot (serve saves_at):
                                      // shared / loaded from now on - only if that slot still holds b (fable: a pool_commit(ok = 0)
                                      // drops every slot while other jobs run on; their late saves must not mark a reused buffer)
// running jobs (slots planned, not yet committed): while any runs, the live state is not a resume point (lanes)
int pool_busy(const k31_pool* P);
std::string pool_json(const k31_pool* P);      // /v1/pool and /health: the slots, blocks, snapshots, counters
int pool_check(const k31_pool* P, std::string* why);   // invariants (tests): references = uses, no page twice in a slot
