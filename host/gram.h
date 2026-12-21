// gram.h: the grammar library of the serve mode, host only.
//
// A job of the front (tools/k31_openai.py) may carry a grammar: a Lark text that says which token sequences the reply
// may be (the answer's JSON for a response_format, the XTML frame, the tool calls with their names and arguments;
// tools/k31_gram.py writes it). The engine knows token ids only, so the library (llguidance 1.9.1, the same
// libllguidance.so as the GLM-5.3 engine, opened at run time) gets the vocabulary's bytes from the front once (the
// vocabulary table) and then tells, step by step, which tokens may come next: a mask, one bit a token. The mask is
// applied on the CPU where the serve sampler picks its candidates (host/gramstep.h); no kernel and no graph changes.
//
// Every TP rank runs its own matcher over the same tokens, so every rank gets the same mask; a hash of each row's
// mask travels in the step's all-gather and a difference fails that one request (host/gramstep.h, host/serve.cpp).
//
// One library, one tokenizer, one cache of compiled grammars a process. Not thread-safe: the serve loop is one thread.
// A compile runs on its own thread with a 64 MiB stack while the caller waits (deep schemas recurse in the library).
//
// The contract (table format, wire, rules):
#pragma once
#include <stdint.h>
#include <stddef.h>
#include "specsamp.h"      // sv_mix

#ifndef K31_VOCAB          // include/k31.h needs CUDA headers; host-only users (tests) get the two numbers here
#define K31_VOCAB    163840
#define K31_VOCAB_R  20480
#endif
static_assert(K31_VOCAB == 163840 && K31_VOCAB_R == 20480, "the vocabulary (include/k31.h)");

// u32 words of a mask buffer: (K31_VOCAB + 1 + 31) / 32. With the llguidance 1.9.1 C API and this table:
// the library writes K31_VOCAB / 8 = 20,480 bytes, 5,120 words; gram_mask fills all K31_GRAM_WORDS, word 5,120 with 0
#define K31_GRAM_WORDS      5121
#define K31_GRAM_TEXT_MAX   (512 * 1024)          // a grammar text's bytes at most
#define K31_GRAM_CACHE_BYTES   (256u * 1024)      // the cache of compiled grammars: the kept texts' bytes at most (256 KiB: IMPL.md 12.3 e) ...
#define K31_GRAM_CACHE_ENTRIES 64                 // ... and its entries at most (a kept matcher has a floor, see gram.cpp)
#define K31_GRAM_TABLE_MAX  (8 * 1024 * 1024)     // a vocabulary table's bytes at most
#define K31_GRAM_TABLE_DUPS 1024                  // a vocabulary table's ids that repeat an earlier id's bytes, at most (gram_table)
#define K31_GRAM_STACK      (64u * 1024 * 1024)   // the compile thread's stack (the front's checker process uses the same)
#define K31_GRAM_VERSION    ((1 << 16) | (9 << 8) | 1)      // the library version accepted: llguidance 1.9.1, nothing else
#define K31_VT_MAGIC        0x3154564bu           // "KVT1"
#define K31_GR_MAGIC        0x3152474bu           // "KGR1"
#define K31_TOK_END         163586                // <|end_of_msg|>: the library's end token (never [EOS] 163585)

typedef struct {                 // the vocabulary table's head, 32 bytes, little-endian; then uint32 lens[n_vocab], then the bytes
    uint32_t magic, version, n_vocab, tok_eos, n_bytes, rsv[3];
} k31_vt_head;
typedef struct {                 // a job's grammar, 16 bytes after the job's ids; then text_bytes of Lark text (UTF-8, no NUL)
    uint32_t magic, version, text_bytes, flags;      // flags bit 0: drafts (DSpark, copy) may be used in this job
} k31_sv_gram;
static_assert(sizeof(k31_vt_head) == 32 && sizeof(k31_sv_gram) == 16, "the wire (tools/k31_llg.py, tools/k31_gram.py)");

// Every function with err writes a NUL-terminated message there when it fails (err may be 0). No function throws.
//
// the library: dlopen (K31_LLG_PRELOAD first, RTLD_GLOBAL, tests), the symbols, the version (exactly 1.9.1). path 0 or
// "": env K31_LLG_LIB, else libllguidance.so beside the running binary. 0 ok; else the feature is off and err says
// why (a refused library's handle is closed again). Once a library is open, a further call answers 0 and opens nothing
int      gram_open(const char* path, char* err, size_t errlen);
int      gram_state(void);                        // 0 no library, 1 library, 2 the table is loaded
int      gram_version(void);                      // major << 16 | minor << 8 | patch of the library in use, 0 none
uint64_t gram_fnv(const void* p, size_t n);       // FNV-1a 64
// the vocabulary table (k31_vt_head ...): checks every field of the head, the size, the lens and the tokens before the
// library sees a byte, then builds the tokenizer. 0 ok. The same table again (compared byte for byte): 0 at once.
// The tokens: a table in which more than K31_GRAM_TABLE_DUPS ids have the bytes of an id before
// them is refused (ids of zero bytes are not counted). The library's tokenizer build is quadratic in the ids that share
// one token's bytes: 59,000 of them held this call for 20 s, a table of one token 163,840 times for 108 - 151 s;
// the model's table has none.
// The blob is copied: the caller may free it when the call returns (the copy lives as long as the tokenizer).
// Any other call replaces the table: when it fails, no table is in use afterwards (state 1, hash 0), also when the one
// before was good. While matchers are in use (gram_start without gram_end) a different table is refused, nothing changes
int      gram_table(const void* blob, size_t n, char* err, size_t errlen);
uint64_t gram_table_hash(void);                   // FNV-1a 64 of the table in use, 0 none
// this process's rank, for the test switches K31_GRAM_TEST_FLIP / K31_GRAM_TEST_FAILCOMPILE (env, a rank each; read at
// the first gram_open or gram_start). A switch that holds a rank is never silent: one "[gram] TEST
// SWITCH ..." line on stderr when it is read, and gram_stat's flip / failc for the caller's own log. A value that is
// no rank (0 .. 4095) switches nothing on and gets a line too
void     gram_test_rank(int rank);
// frees everything (the cache, the tokenizer, the table, the library's handle; its code stays mapped) and reads the
// test switches anew at the next call: tests. -1 and nothing done while matchers are in use
int      gram_close(void);

struct gram_m;                                    // a job's matcher
// compiles the text (or takes it from the cache) and gives a fresh matcher; 0 = failed (err says why). The text is
// copied. A text that failed is not remembered
gram_m*  gram_start(const char* text, size_t n, char* err, size_t errlen);
void     gram_end(gram_m* m);                     // m == 0 is fine
void     gram_forget(const char* text, size_t n); // drop this text from the cache (after a failed job)
// the allowed tokens at the current state: bit id % 32 of word id / 32, K31_GRAM_WORDS words. 0 ok, -1 error.
// When the grammar is complete: exactly the bit of K31_TOK_END, without a call into the library
int      gram_mask(gram_m* m, uint32_t* bits);
// how many of ids could be consumed from here (0 .. n), -1 error; the state stays. An id outside the vocabulary ends
// the count (the library is not asked about it). The library counts the end token when the ids before it complete the
// grammar, although gram_consume refuses it there: the caller cuts at its stop ids (host/gramstep.h)
int      gram_validate(gram_m* m, const int32_t* ids, int n);
int      gram_consume(gram_m* m, int32_t id);     // 0 ok; -1 refused or error: the matcher is dead from then on
int      gram_rollback(gram_m* m, int n);         // undo the last n consumed tokens; 0 ok; more than were consumed: -1, dead
int      gram_stopped(gram_m* m);                 // the grammar is complete: nothing but the end token may follow (0 for a dead matcher)
int      gram_dead(gram_m* m);                    // 1: every call but gram_end answers -1 / 0 from now on (m == 0: 1)
const char* gram_why(gram_m* m);                  // a dead matcher's reason, one line for the rank's log ("" when alive)

typedef struct {                 // counters for logs and tests
    uint64_t compiles, hits, evicted, failed;     // gram_start: texts compiled, taken from the cache, entries pushed out, texts refused
    size_t entries, bytes;                        // the cache now: kept texts, their bytes
    int live;                                     // matchers handed out and not ended
    int flip, failc;                              // the test switches as read: the rank K31_GRAM_TEST_FLIP / K31_GRAM_TEST_FAILCOMPILE names; -1 off (or not read yet)
    double compile_s, last_compile_s, table_s;    // seconds: all compiles, the last one, the last tokenizer build
} gram_stats;
void     gram_stat(gram_stats* s);

// A gram_m as host/gramstep.h's gs_matcher (IMPL.md section 7: "gram.cpp gives one over gram_m"). gramstep.h includes
// this header, so gs_matcher is not complete here: hence a template, made where gramstep.h has been included,
//     gram_gs g(m);   gs_masks(&g, gram_dead(m), &job, d, nd, &R);   ...   gs_advance(&g, &job, c, keep);
// It holds the pointer and nothing else (it does not end the matcher). m may be 0: every call then answers -1 / 0.
struct gs_matcher;
template <class B> struct gram_gs_of : B {
    gram_m* m;
    explicit gram_gs_of(gram_m* m_ = 0) : m(m_) {}
    int mask(uint32_t* bits) override { return gram_mask(m, bits); }
    int validate(const int32_t* ids, int n) override { return gram_validate(m, ids, n); }
    int consume(int32_t id) override { return gram_consume(m, id); }
    int rollback(int n) override { return gram_rollback(m, n); }
    int stopped() override { return gram_stopped(m); }
};
typedef gram_gs_of<gs_matcher> gram_gs;

// what the ranks compare: a hash of a row's whole mask (the K31_VOCAB bits; the buffer's last word is not part of it)
static inline uint64_t gram_mask_hash(const uint32_t* bits) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < K31_VOCAB / 64; i++) h = sv_mix(h ^ ((uint64_t)bits[2 * i] | (uint64_t)bits[2 * i + 1] << 32));
    return h;
}
