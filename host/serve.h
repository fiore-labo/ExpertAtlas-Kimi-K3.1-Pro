// serve.h: `k31 ... serve` = the engine side of the OpenAI-compatible endpoint (front: tools/k31_openai.py).
//
// Every rank runs the same process, as in the other modes. Rank 0 takes jobs from ONE front connection on
// 127.0.0.1:--serve-port (default 8132) and hands each job to the other ranks over host TCP (rank 0 listens on
// --port + 41; idle ranks wait in recv, not in a GPU collective). All ranks then prefill and decode in lockstep and
// every rank picks the same token: greedy = the engine's distributed argmax; sampling = every rank's best
// K31_SV_CAND candidates of its vocabulary share, all-gathered, and the same keyed Gumbel draw on every rank (seed,
// position, token id). With them each step, rank 0's stop word (a cancel from the front) is all-gathered, so all ranks
// stop at the same step. Only rank 0 talks to the front.
//
// Prefix reuse: rank 0 keeps the tokens fed into the live sequence and a snapshot of the state at "prompt - 1" of the
// last job (eng_state_save: the KDA states; the MLA / index caches are position-indexed). A new prompt that extends the
// live sequence continues it; one that extends the last prompt (minus its last token) loads the snapshot; else cold.
//
// DSpark: a step feeds the last token and up to tmax - 1 drafts (T rows) and keeps the rows up to
// the first one whose token differs from the target's choice. Greedy: the choice = the argmax; sampling: the same keyed
// draw as without drafts (key = the chosen token's position), so the output is the same function of the logits.
// The drafter's context follows the live sequence and has its own "prompt - 1" snapshot (dsp_state_save).
//
// Pool cache: rank 0 plans every job over all kept conversations (CONTINUE /
// SHARE / NEW, eviction, the states to save) and sends the plan with the job; every rank executes it (save the live
// state, copy pages, set the table, load a state, rebuild the dense region, prefill in segments that end at the save
// points). After the job the refused-write flags are all-gathered and rank 0 commits (or drops every conversation).
//
// Lanes: up to that many
// jobs at once, time-sliced on the one engine. A lane holds a job's sequence state (the KDA states and its position,
// the drafter's window and context, the pool table); rank 0 schedules the work (a job's prefill in chunks of
// K31_SV_CHUNK rows with decode rounds of the other lanes between them, K31_SV_DECODE_SHARE percent of the time; a
// prompt of at most K31_SV_SHORT new rows in one go; decode K31_SV_SLICE steps a lane per turn) and sends every work
// item to the other ranks over the control sockets, so every rank runs the same items. A switch parks the running
// lane's state (copies) and loads the next one's (and the dense region when that lane is below 2048 rows): the
// arithmetic of a job is the same as alone (same kernels, same rows), so its tokens are too.
//
// Wire (little-endian, no padding): front -> rank 0: k31_sv_job then n_ids int32 (cmd 1, job_id chosen by the front),
// or a bare k31_sv_job with cmd 3 (cancel job job_id) / cmd 2 (shut down every rank). rank 0 -> front: k31_sv_ev
// events, each with its job's id.
#pragma once
#include <stdint.h>

#define K31_SV_MAGIC   0x3156534bu       // "KSV1"
#define K31_SV_CAND    256               // sampling candidates a rank
#define K31_SV_NSTOP   16

enum { K31_SV_GEN = 1, K31_SV_SHUTDOWN = 2, K31_SV_CANCEL = 3, K31_SV_SWAP = 4, K31_SV_SCHED = 5, K31_SV_BITS = 6, K31_SV_GRAM = 7 };
enum { K31_SV_PREFILLED = 1, K31_SV_TOKEN = 2, K31_SV_DONE = 3, K31_SV_ERROR = 4, K31_SV_POOLINFO = 5, K31_SV_XROWS = 6, K31_SV_XCHUNK = 7, K31_SV_XSWAP = 8,
       K31_SV_SCHEDINFO = 9, K31_SV_XSTART = 10, K31_SV_XBITS = 11, K31_SV_GRAMINFO = 12, K31_SV_XTP2 = 13 };
// XSTART (K31_XLIVE=1, rank 0, no bytes follow): a lane starts a job's prompt,
//   a = the first position computed (what comes from the cache), b = the prompt's tokens; the panel shows the cached part
//   and the prefill's arc from here, not from the first segment's end. A front that does not know it must not get it:
//   it comes only with K31_XLIVE, whose front is this tree's.
// K31_XLIVE=1 on rank 0 (host/fwd.h): the picks for the control panel; like POOLINFO, a = the bytes that
// follow the event. The front must know them (tools/k31_openai.py of the same tree): start both from this tree.
// XROWS (after every decode / verify step of a lane): b = rows R of the lane's block; then R x { int32 position,
//   int32 flags (bit 0: the row was kept = its input is part of the sequence; a rejected draft's row has 0;
//   bit 1: 2-pass Pass-1 draft preview row, lit live without double-counting decode totals) },
//   then R x u16 [92][16]: the 16 experts the row picked in layers 1 .. 92.
// XTP2 (at 2-pass Pass-2 entry after batch promotion, or on restore to 1-pass): a = bytes, b = count (-1 = clear all 2-pass
//   promotions; >0 = count x u32 {(idx_0_82431) | (tp2_bits << 24) | (eff_bits << 28)}).
// XCHUNK (after every prompt segment): b = rows computed (rows read from the cache are not computed, so not counted),
//   t = the segment's seconds; then int32 first position, int32 flags (bit 0: the prompt's last segment),
//   then u32 [92][896]: each expert's picks in the segment (every layer sums to 16 x rows).
// SWAP (front -> rank 0): a k31_sv_job with cmd 4 and n_ids = 4 x pairs, then the pairs as int32 {layer,
//   PEX node, a, b}: expert a (on that node) and expert b (on the TP ranks) change places (host/pex.h). It runs when no
//   job runs: the jobs sent before it finish first, the ones sent after it wait. Pairs of one layer and node should
//   come together (they go in one request). Its events are XSWAP with its job_id: a = pairs done, b = pairs,
//   t = seconds, lane = 0 running / 1 done / 2 refused, nothing changed (a = eng_swap_check's code) / 3 failed once
//   it had begun (a = the pairs done before). After a 3 every rank stops (the connection to the front closes): the PEX
//   node could not, or a rank's tables did not allow a batch; the ranks learn it together (host/pex.cu pex_eng_swap).
// SCHED (front -> rank 0, the control panel's GPU split and priority prompt while running): a bare
//   k31_sv_job with cmd 5; flags bit 0: set the decode share (max_tokens, 0..100 %: decode's share of the time while a
//   long prompt's chunks and decoding lanes overlap, K31_SV_DECODE_SHARE), bit 1: set the priority prompt (n_ids, 0..cmax
//   rows to compute past the cache: such a prompt goes first and in one piece, K31_SV_SHORT), bit 2: set overtaking
//   (top_k 0 / 1: a running prefill gives way to a priority prompt at its chunk's end, K31_SV_SHORT_PREEMPT), bit 3: set
//   SpecTree mode (rsv 0=off, 1=on, 2=config, 3=auto, K31_SPEC_TREE); no bit: a query. Rank 0 only (the scheduler); a new
//   value holds from the scheduler's next turn. Answer: two SCHEDINFO events with its job_id, the start values first
//   (lane bit 1 set) and then the values in use: a = decode share, b = priority prompt rows, t = the measured decode share
//   (%) over the last ~10 s that both had work (-1: never), lane = bit 0 overtaking, bit 1 start values, bits 4..7 the
//   lanes (K31_LANES), bits 8..10 SpecTree mode (0..3), bit 11 SpecTree field present, bit 12 DSpark active. A value out
//   of range: ERROR a = 5. An engine before this answers ERROR a = 1 (the front shows no schedule).
// BITS (front ->
//   rank 0): n_ids = 5 x pairs, then int32 {place (-1 the TP ranks, p a Pendant), Lu, u, Ld, d} a pair: u of layer Lu
//   (EXL3-3 now) becomes MXFP4 and d of layer Ld (MXFP4 now) EXL3-3, on that place (the placement does not change; the
//   layers may differ: the MXFP4 count of a place stays, host/bits.h). As SWAP it starts
//   when no job runs: the jobs sent before it finish first, the ones sent after it wait until it is done; every node reads
//   ahead and the batches (the layers in order) go into the tables one after another. Its events are XBITS with its
//   job_id: a = pairs done, b = pairs, t = seconds, lane = 0 running / 1 done / 2 refused, nothing changed (a = the
//   K31_BITS_* code; also when another exchange runs) / 3 failed once it had begun (a = the pairs done): every rank
//   stops (the connection to the front closes). Only to an engine that has it (the front's --bits-swap, k31ctl.sh).
// A job may carry a grammar: a Lark text that says which token
//   sequences the reply may be. Every rank runs its own matcher over the same tokens and masks its candidates with it
//   on the CPU; a hash of each row's mask travels in the step's all-gather.
//   GEN with a grammar: flags bit 3 set and rsv = the bytes that follow the ids: a k31_sv_gram (host/gram.h: magic
//   "KGR1", version 1, text_bytes, flags bit 0 = drafts may be used in this job) and the text (UTF-8, no NUL byte, at
//   most 512 KiB). Rank 0 reads it in this order: (1) the checks of cmd / n_ids as before (ERROR a = 1, nothing more
//   read); (2) bit 3 with rsv <= 0, no bit 3 with rsv != 0, or rsv > 16 MiB: the framing is lost, the connection is
//   dropped (as SWAP); (3) the ids, then all rsv bytes; (4) ERROR a = 6 with the job's id and b = why, the first of:
//   1 the size (rsv < 17 or > 16 + 512 KiB), 2 the header (magic, version, text_bytes != rsv - 16, a flags bit other
//   than bit 0, a NUL byte in the text), 3 the feature is not ready on this engine (GRAMINFO state != 2; also for a
//   job that waited behind a table that then did not load), 4 the stop ids lack <|end_of_msg|> (163586: the grammar's
//   own end; the matcher is never fed a stop id); the job is dropped; (5) ERROR a = 2 and the queue as before. A
//   grammar job's temperature at or below 1e-30 (host/gramstep.h GS_TMIN) becomes 0 on rank 0: such rows are greedy
//   rows. A lost framing (rule 2, and SWAP's, BITS's, GRAM's) drops the connection also when the message comes behind
//   others that rank 0 reads in the same turn.
//   A step that cannot go on under the grammar ends the job like a cancel (the step gives no token) with DONE reason
//   GRAM_RETRY (the ranks differ at a row: their masks, or a matcher that only some have lost; it may pass on a retry)
//   or GRAM_FAIL (no token is allowed, or no rank has a matcher: the request itself, it repeats). Nothing else stops:
//   the other lanes and the engine go on.
//   GRAM (front -> rank 0, the vocabulary: the library needs the tokens' bytes, the engine knows ids only): a
//   k31_sv_job with cmd 7. flags bit 0 clear: a query, nothing follows, answered at once. flags bit 0 set: rsv = the
//   bytes of the vocabulary table that follows (host/gram.h k31_vt_head; 32 .. 8 MiB, else the connection is
//   dropped). The table the engine already uses (state 2, the same hash) is answered at once; any other waits in the
//   queue like SWAP until no job runs and no exchange (SWAP, BITS) runs or waits, then every rank builds its tokenizer
//   and the ranks compare { ok, library version, table hash } in one all-gather. An engine before this change answers
//   ERROR a = 1 to the query, so a front sends a table only after a GRAMINFO.
//   GRAMINFO (the answer, with the command's job_id): a = 32 = the bytes that follow, a k31_sv_graminfo.
// POOLINFO (pool cache, before DONE): a = the bytes of the JSON text that follows the event (host/pool.h pool_json)
// DONE reasons
enum { K31_SV_R_STOP = 0, K31_SV_R_LENGTH = 1, K31_SV_R_CANCEL = 2, K31_SV_R_ERROR = 3, K31_SV_R_CONTEXT = 4, K31_SV_R_GRAM_RETRY = 5, K31_SV_R_GRAM_FAIL = 6 };

typedef struct {                 // 120 bytes
    uint32_t magic, cmd;
    int32_t n_ids, max_tokens;   // max_tokens: generated tokens at most (the stop token included)
    float temperature, top_p, min_p;   // temperature <= 0: greedy
    int32_t top_k;               // <= 0: off
    uint64_t seed;
    int32_t n_stop, flags;       // flags bit 0: cold (no prefix reuse); bit 1: the earlier DSpark rule (tests); bit 2: a later part of a
                                 // reply (queued ahead of the new jobs); bit 3: the job has a grammar; bit 7: tool-less XTML mask;
                                 // bits 8..31: the preamble's tokens (pool cache, S0)
    int32_t stop_ids[K31_SV_NSTOP];
    int32_t job_id, rsv;         // the front's id of the job (events and cancels carry it); rsv: the bytes
                                 // that follow the ids (GEN with flags bit 3: the grammar; GRAM with flags bit 0: the table), else 0
} k31_sv_job;

typedef struct {                 // 32 bytes
    uint32_t magic, type;
    int32_t a, b;                // PREFILLED: a = reused prompt tokens, b = prompt tokens; TOKEN: a = id, b = index;
                                 // DONE: a = reason, b = generated tokens; ERROR: a = code (6: a grammar refused, b = why)
    int32_t job_id, lane;        // the job the event belongs to, its lane (-1: none yet)
    double t;                    // PREFILLED: prefill seconds; DONE: decode seconds
} k31_sv_ev;

typedef struct {                 // 32 bytes: what follows a GRAMINFO event
    int32_t state;               // 0 no usable library on rank 0; 1 library, no table yet; 2 ready (every rank: the same table, the
                                 // same library version); 3 the last table did not load on every rank (jobs with a grammar are refused)
    int32_t version;             // rank 0's library: major << 16 | minor << 8 | patch (0: none)
    uint64_t table_hash;         // FNV-1a 64 of the table in use (state 2), else 0
    int32_t bad;                 // state 3: a bit mask, not a count: bit r set = rank r did not take the table, or its library or
                                 // table differs (ranks 0 .. 30); 0 in the other states
    int32_t world;               // ranks
    int32_t rsv[2];
} k31_sv_graminfo;

#define K31_SV_TMAX    16                // rows a step at most (SpecTree: up to 16 tree nodes; linear DSpark: up to 8)

// Vision (MoonViT + PatchMergerV2 BF16): GEN with flags bit 6 (K31_SV_F_VISION = 64) carries a KVS1 payload in
// rsv (behind k31_sv_gram when flags bit 3 is also set). ERROR a = 7 refuses a vision job: b = 1 bad size/framing,
// 2 bad KVS1 header or image spans, 3 vision weights not loaded on this engine.
#define K31_SV_F_VISION   (1 << 6)
#define K31_SV_F_NO_TOOLS (1 << 7)        // tool-less assistant reply: enforce XTML non-empty response and forbid <|open|> tags
#define K31_VIS_MAGIC   0x3153564bu       // "KVS1"
#define K31_VIS_BLOB_MAX (192 * 1024 * 1024)

typedef struct {                          // 16 bytes
    uint32_t magic;                       // K31_VIS_MAGIC ("KVS1")
    uint16_t version;                     // 1
    uint16_t n_images;                    // 1 .. 64
    int32_t  total_patches;               // sum(t * h * w)
    int32_t  total_vis_toks;              // sum((h / 2) * (w / 2))
} k31_sv_vis_hdr;

typedef struct {                          // 24 bytes / image
    uint64_t sha64;                       // first 64 bits of image SHA-256 (LRU key on vis_rank)
    int32_t  tok_pos0;                    // start index in job.ids[]
    int32_t  n_vis_toks;                  // (h / 2) * (w / 2)
    int16_t  t, h, w, rsv;                // grid_thw (t=1, even h,w in 2..512)
} k31_sv_vis_img;

struct k31_engine;
struct k31_comm;
struct k31_dsp;
struct k31_vision;
// D = 0: no drafts; else tmax (2..8) rows a step at most, adapt as dsp_choose_k; V = 0 except on vis_rank when Vision is eager;
// vis_path != NULL on vis_rank enables 0-VRAM-idle on-demand MoonViT load/unload per uncached image job.
int k31_serve(k31_engine* E, k31_comm* comm, int rank, int world, const char* master, int port, int sport, k31_dsp* D, int tmax,
              int adapt, k31_vision* V = 0, const char* vis_path = 0);
