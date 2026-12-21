// gram.cpp: the grammar library of the serve mode, see gram.h. Host code of every rank:
// the one place that knows llguidance. It opens libllguidance.so at run time (dlopen; a missing or different library
// only switches the feature off), builds the library's tokenizer from the front's vocabulary table, compiles a job's
// Lark text into a matcher and answers the step's questions (mask, validate, consume, rollback).
//
// Better C, as serve.cpp: plain structs, malloc, no exceptions, no iostream; all state in this file (G). The Makefile
// compiles it as CUDA C++ (-x cu), tests/host/gram_test.cpp with plain g++; nothing here needs a CUDA header.
//
// What the library does (measured with the 1.9.1 wheel, tests/host/gram_test.cpp repeats it):
//   - a mask is K31_VOCAB / 8 = 20,480 bytes; the size passed to it must be exactly that
//   - at the end of a grammar the matcher is "stopped" (and accepting, no error); its mask is exactly the end token.
//     gram_mask gives that mask itself, so a complete grammar costs no call. The end token is refused there by
//     consume_token (validate_tokens answers 0 for it, but counts it when the ids before it complete the grammar).
//     Where a grammar may end or go on (accepting, not stopped) the mask holds the end token among others and
//     consume_token takes it. The engine never feeds a stop id (host/gramstep.h), so neither case is reached there
//   - a refused token, an id outside the vocabulary (also in validate_tokens) or a rollback past the start puts the
//     matcher into an error state for good: every later call fails. So ids are range-checked here before the library
//     sees them, and a matcher that failed once is dead: it is never handed to the library again, only freed
//   - "stopped" is also what the library says of a matcher in error: gram_stopped asks for the error first
//   - llg_new_tokenizer_v2 copies the token bytes (its source: token.to_vec); the C header says nothing about who
//     owns them. This file keeps its own copy of the table as long as the tokenizer lives: it costs 1.8 MB, does not
//     rest on the copy inside the library, and makes "the same table again" a byte compare
//   - a compile recurses with the schema's depth: it runs on a thread with a 64 MiB stack (K31_GRAM_STACK, the same as
//     the front's checker process), the caller joins it. Everything else runs on the caller's thread
//
// The cache: key = the text, compared byte for byte; value = a matcher
// that was never advanced; a job gets llg_clone_matcher of it (0.15 - 0.3 ms for 36 - 110 KB of text). The
// library has no call for a matcher's size, so the bound counts the kept texts' bytes (K31_GRAM_CACHE_BYTES, 256 KiB)
// and the entries (K31_GRAM_CACHE_ENTRIES, 64). What the full cache holds (resident
// memory, x86, beside the 76 MB of the library with its tokenizer and no grammar): 12 - 13 MB of tool grammars (7 of
// 36 KB or 2 of 110 KB: 48 - 64 bytes a text byte); 9 MB of small answer grammars (64 of 0.9 KB: a matcher has a
// floor of 0.14 MB, far above that rate, so bytes alone would let 300 of them in: hence the entry bound); and up to
// 62 MB of answer grammars made to be heavy (64 of 4 KB, each an object of 43 bounded arrays or of 53 integer
// ranges: 0.94 - 0.97 MB a matcher, 240 - 253 bytes a text byte). A matcher's size follows the grammar, not its text's
// bytes: the two bounds limit how many are kept, not their megabytes. A text above the byte bound (a grammar text may
// be 512 KiB) is not kept: every job compiles it and gets the compiled matcher itself. The entry unused for the
// longest time goes first; a hit makes an entry young again (the tool set a harness sends with every turn stays).
// What is pushed out may differ between ranks: the cache changes only how long gram_start takes, never a mask.
#include "gram.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>
#include <limits.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "gram.cpp: the vocabulary table is little-endian and is used in place"
#endif

// ---------------------------------------------------------------------------------------------- the library's C API
// The interface as far as it is called here, re-declared from llguidance 1.9.1's parser/llguidance.h (that header is not
// included: the engine builds without the library's sources). Field for field as LlgParserLimits, LlgConstraintInit,
// LlgTokenizerInitV2; the opaque handles under names of this file.
struct gl_tok;                   // LlgTokenizer
struct gl_mat;                   // LlgMatcher
typedef struct {
    size_t max_items_in_row; uint64_t initial_lexer_fuel, step_lexer_fuel; size_t step_max_items, max_lexer_states, max_grammar_size;
    bool precompute_large_lexemes, verbose_errors;
} gl_limits;
typedef struct {
    const gl_tok* tokenizer; uint32_t log_buffer_level, log_stderr_level; bool ff_tokens_ok, backtrack_ok; gl_limits limits;
} gl_cinit;
typedef size_t (*gl_tokenize_fn)(const void* user_data, const uint8_t* bytes, size_t bytes_len, uint32_t* output_tokens, size_t output_tokens_len);
typedef struct {
    size_t struct_size; uint32_t vocab_size, tok_eos; const uint32_t* token_lens; const uint8_t* token_bytes; const char* tokenizer_json;
    bool tokenize_assumes_string; gl_tokenize_fn tokenize_fn; bool use_approximate_greedy_tokenize_fn; const void* tokenize_user_data;
    const char* const* slices; const uint32_t* tok_eos_extra; uint32_t tok_eos_extra_count;
} gl_tinit;
static_assert(sizeof(void*) == 8 && sizeof(gl_limits) == 56 && sizeof(gl_cinit) == 80 && sizeof(gl_tinit) == 96, "the library's structs (LP64)");

typedef struct {                 // the llg_* functions in use, each resolved with dlsym and checked (gram_open)
    const char* (*get_version)(void);
    gl_tok*  (*new_tokenizer_v2)(const gl_tinit* init, char* err, size_t errlen);
    void     (*free_tokenizer)(gl_tok* t);
    void     (*constraint_init_set_defaults)(gl_cinit* init, const gl_tok* t);
    gl_mat*  (*new_matcher)(const gl_cinit* init, const char* type, const char* data);      // never 0; errors through matcher_is_error
    gl_mat*  (*clone_matcher)(const gl_mat* m);
    void     (*free_matcher)(gl_mat* m);
    const char* (*matcher_get_error)(gl_mat* m);
    bool     (*matcher_is_error)(const gl_mat* m);
    size_t   (*matcher_get_mask_byte_size)(const gl_mat* m);
    int32_t  (*matcher_compute_mask_into)(gl_mat* m, uint32_t* dest, size_t bytes);
    int32_t  (*matcher_consume_token)(gl_mat* m, uint32_t token);
    int32_t  (*matcher_validate_tokens)(gl_mat* m, const uint32_t* tokens, size_t n);
    int32_t  (*matcher_rollback)(gl_mat* m, size_t n);
    bool     (*matcher_is_stopped)(const gl_mat* m);
} gl_api;

// ---------------------------------------------------------------------------------------------- state
typedef struct { char* text; size_t n; gl_mat* m; size_t mask_bytes; uint64_t used; } gram_ent;      // a kept grammar: m is never advanced

struct gram_m {
    gl_mat* h;
    size_t mask_bytes;           // what the library writes for a mask
    int64_t depth;               // tokens consumed and not rolled back
    int dead;
    char why[200];
};

static struct {
    void* so;                    // the library; 0: the feature is off
    void* pre;                   // K31_LLG_PRELOAD's handle (kept for the process)
    gl_api L;
    int version;
    gl_tok* tok;                 // 0: no table
    gl_cinit init;               // what every matcher is made with (IMPL.md section 3)
    uint8_t* table; size_t table_n; uint64_t table_hash;      // this file's copy of the table in use
    gram_ent ent[K31_GRAM_CACHE_ENTRIES]; size_t n_ent, bytes; uint64_t tick;
    int env_read, flip, failc;   // the test switches: a rank, or -1
    gram_stats st;
} G;
static int g_rank = -1;          // gram_test_rank

static double g_now() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9; }
static int g_fail(char* err, size_t errlen, const char* fmt, ...) {      // writes the message, returns -1
    if (err && errlen) { va_list ap; va_start(ap, fmt); vsnprintf(err, errlen, fmt, ap); va_end(ap); }
    return -1;
}
static int g_env_rank(const char* name) {      // a rank from the environment, -1 when unset or not a rank (that one with a line)
    const char* s = getenv(name);
    if (!s || !s[0]) return -1;
    char* end = 0; const long v = strtol(s, &end, 10);
    if (end && *end == 0 && v >= 0 && v < 4096) return (int)v;
    fprintf(stderr, "[gram] %s=\"%.40s\" is not a rank (0 .. 4095): the switch stays off\n", name, s);
    return -1;
}
// The test switches, read once (again after gram_close). A switch that holds a rank says so on stderr, whichever rank
// reads it: left in a fleet's environment, K31_GRAM_TEST_FLIP ends every grammar job as a
// difference between the ranks, which looks in the logs like a rank whose library really answers differently
static void g_env() {
    if (G.env_read) return;
    G.env_read = 1;
    G.flip = g_env_rank("K31_GRAM_TEST_FLIP");
    G.failc = g_env_rank("K31_GRAM_TEST_FAILCOMPILE");
    if (G.flip >= 0)
        fprintf(stderr, "[gram] TEST SWITCH K31_GRAM_TEST_FLIP=%d: the masks of rank %d are wrong on purpose (token 0 flipped), "
                        "every grammar job ends as a difference between the ranks\n", G.flip, G.flip);
    if (G.failc >= 0)
        fprintf(stderr, "[gram] TEST SWITCH K31_GRAM_TEST_FAILCOMPILE=%d: no grammar starts on rank %d, on purpose\n", G.failc, G.failc);
}

uint64_t gram_fnv(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}
int      gram_state(void) { return !G.so ? 0 : G.tok ? 2 : 1; }
int      gram_version(void) { return G.so ? G.version : 0; }
uint64_t gram_table_hash(void) { return G.tok ? G.table_hash : 0; }
void     gram_test_rank(int rank) { g_rank = rank; }
void     gram_stat(gram_stats* s) {
    if (!s) return;
    *s = G.st; s->entries = G.n_ent; s->bytes = G.bytes;
    s->flip = G.env_read ? G.flip : -1; s->failc = G.env_read ? G.failc : -1;
}

// ---------------------------------------------------------------------------------------------- the library
// "llguidance@1.9.1 derivre@0.3.13" -> 1 << 16 | 9 << 8 | 1; 0 when the text has no such tag or more follows the patch
// number ("1.9.10", "1.9.1-rc1" are other versions)
static int g_parse_version(const char* v) {
    const char* p = v ? strstr(v, "llguidance@") : 0;
    if (!p) return 0;
    p += 11;
    long x[3];
    for (int i = 0; i < 3; i++) {
        if (*p < '0' || *p > '9') return 0;
        char* end = 0; x[i] = strtol(p, &end, 10);
        if (x[i] < 0 || x[i] > 255) return 0;
        p = end;
        if (i < 2) { if (*p != '.') return 0; p++; }
    }
    if (*p != 0 && *p != ' ') return 0;
    return (int)(x[0] << 16 | x[1] << 8 | x[2]);
}
static int g_sym(void* so, const char* name, void* slot, const char* path, char* err, size_t errlen) {
    void* p = dlsym(so, name);
    if (!p) return g_fail(err, errlen, "%s: the symbol %s is missing", path, name);
    memcpy(slot, &p, sizeof p);          // a function pointer from dlsym (POSIX: the same representation)
    return 0;
}
int gram_open(const char* path, char* err, size_t errlen) {
    if (err && errlen) err[0] = 0;
    if (G.so) return 0;                  // one library a process
    g_env();
    char def[PATH_MAX + 32];
    if (!path || !path[0]) path = getenv("K31_LLG_LIB");
    if (!path || !path[0]) {             // libllguidance.so in the directory of the running binary
        char exe[PATH_MAX];
        const ssize_t k = readlink("/proc/self/exe", exe, sizeof exe - 1);
        if (k <= 0) return g_fail(err, errlen, "/proc/self/exe cannot be read and K31_LLG_LIB is not set");
        exe[k] = 0;
        char* slash = strrchr(exe, '/');
        if (slash) *slash = 0; else strcpy(exe, ".");
        snprintf(def, sizeof def, "%s/libllguidance.so", exe);
        path = def;
    }
    const char* pre = getenv("K31_LLG_PRELOAD");      // tests: the Python wheel's library needs libpython's symbols
    if (pre && pre[0] && !G.pre) {
        G.pre = dlopen(pre, RTLD_NOW | RTLD_GLOBAL);
        if (!G.pre) { const char* e = dlerror(); return g_fail(err, errlen, "K31_LLG_PRELOAD %s: %s", pre, e ? e : "dlopen failed"); }
    }
    // RTLD_NODELETE: the library's code and statics stay mapped whatever is closed later. Unloading a Rust library is
    // nothing its authors promise (llg_get_version's text lives "for the lifetime of the process"), and a refused
    // library that stays mapped costs nothing
    void* so = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!so) { const char* e = dlerror(); return g_fail(err, errlen, "%s", e ? e : "dlopen failed"); }
    gl_api L; memset(&L, 0, sizeof L);
    if (g_sym(so, "llg_get_version", &L.get_version, path, err, errlen)) { dlclose(so); return -1; }
    const char* v = L.get_version();
    const int ver = g_parse_version(v);
    if (ver != K31_GRAM_VERSION) {       // the message first: v points into the library
        g_fail(err, errlen, "%s: version \"%.80s\", this engine takes llguidance 1.9.1 only", path, v ? v : "(none)");
        dlclose(so);
        return -1;
    }
    const struct { const char* name; void* slot; } syms[] = {
        {"llg_new_tokenizer_v2", &L.new_tokenizer_v2}, {"llg_free_tokenizer", &L.free_tokenizer},
        {"llg_constraint_init_set_defaults", &L.constraint_init_set_defaults}, {"llg_new_matcher", &L.new_matcher},
        {"llg_clone_matcher", &L.clone_matcher}, {"llg_free_matcher", &L.free_matcher},
        {"llg_matcher_get_error", &L.matcher_get_error}, {"llg_matcher_is_error", &L.matcher_is_error},
        {"llg_matcher_get_mask_byte_size", &L.matcher_get_mask_byte_size},
        {"llg_matcher_compute_mask_into", &L.matcher_compute_mask_into},
        {"llg_matcher_consume_token", &L.matcher_consume_token}, {"llg_matcher_validate_tokens", &L.matcher_validate_tokens},
        {"llg_matcher_rollback", &L.matcher_rollback}, {"llg_matcher_is_stopped", &L.matcher_is_stopped},
    };
    for (size_t i = 0; i < sizeof syms / sizeof syms[0]; i++)
        if (g_sym(so, syms[i].name, syms[i].slot, path, err, errlen)) { dlclose(so); return -1; }
    G.L = L; G.version = ver; G.so = so;
    return 0;
}

// ---------------------------------------------------------------------------------------------- the cache, the table
static void g_ent_drop(size_t i) {       // frees entry i; the last entry takes its place
    G.L.free_matcher(G.ent[i].m);
    free(G.ent[i].text);
    G.bytes -= G.ent[i].n;
    G.ent[i] = G.ent[--G.n_ent];
}
static long g_ent_find(const char* text, size_t n) {
    for (size_t i = 0; i < G.n_ent; i++) if (G.ent[i].n == n && memcmp(G.ent[i].text, text, n) == 0) return (long)i;
    return -1;
}
// keeps (text, m): the cache owns both from now. 0 kept; -1 the text alone is over the bound (nothing kept, nothing freed)
static int g_ent_put(char* text, size_t n, gl_mat* m, size_t mask_bytes) {
    if (n > K31_GRAM_CACHE_BYTES) return -1;
    while (G.n_ent > 0 && (G.bytes + n > K31_GRAM_CACHE_BYTES || G.n_ent >= K31_GRAM_CACHE_ENTRIES)) {
        size_t old = 0;
        for (size_t i = 1; i < G.n_ent; i++) if (G.ent[i].used < G.ent[old].used) old = i;
        g_ent_drop(old);
        G.st.evicted++;
    }
    gram_ent e; e.text = text; e.n = n; e.m = m; e.mask_bytes = mask_bytes; e.used = ++G.tick;
    G.ent[G.n_ent++] = e;
    G.bytes += n;
    return 0;
}
// How many ids of a table repeat the bytes of an id before them. Ids of zero
// bytes are not counted: a special id without a name is such an entry. lens: n_vocab unaligned uint32, bytes: the
// tokens behind them (both checked by the caller). The ids with bytes are sorted by (length, bytes, id), so equal
// tokens are neighbours with the lower id first: at most n log n compares over at most the table's bytes, whatever
// the table holds (no hash that a table could make collide). b: the lowest id that repeats an earlier one, a: the
// first id with those bytes (the pair the front's table_parts names too). -1: no memory
typedef struct { const uint8_t* p; uint32_t n, id; } g_tokref;
static int g_tokref_cmp(const void* a, const void* b) {
    const g_tokref* x = (const g_tokref*)a; const g_tokref* y = (const g_tokref*)b;
    if (x->n != y->n) return x->n < y->n ? -1 : 1;
    const int c = memcmp(x->p, y->p, x->n);
    return c ? c : x->id < y->id ? -1 : x->id > y->id;
}
static long g_table_dups(const uint8_t* lens, const uint8_t* bytes, uint32_t n_vocab, uint32_t* a, uint32_t* b) {
    g_tokref* v = (g_tokref*)malloc(sizeof(g_tokref) * n_vocab);
    if (!v) return -1;
    size_t k = 0; uint64_t off = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        uint32_t l; memcpy(&l, lens + 4ull * i, 4);
        if (l) { v[k].p = bytes + off; v[k].n = l; v[k].id = i; k++; }
        off += l;
    }
    qsort(v, k, sizeof v[0], g_tokref_cmp);
    long dups = 0;
    size_t first = 0;                    // where the run of equal tokens began
    for (size_t i = 1; i < k; i++) {
        if (v[i].n != v[i - 1].n || memcmp(v[i].p, v[i - 1].p, v[i].n) != 0) { first = i; continue; }
        if (dups++ == 0 || v[i].id < *b) { *a = v[first].id; *b = v[i].id; }
    }
    free(v);
    return dups;
}
static void g_table_drop() {             // the cache's matchers hold the tokenizer: they go first
    while (G.n_ent) g_ent_drop(G.n_ent - 1);
    if (G.tok) G.L.free_tokenizer(G.tok);
    free(G.table);
    G.tok = 0; G.table = 0; G.table_n = 0; G.table_hash = 0;
    memset(&G.init, 0, sizeof G.init);
}
int gram_table(const void* blob, size_t n, char* err, size_t errlen) {
    if (err && errlen) err[0] = 0;
    if (!G.so) return g_fail(err, errlen, "no library (gram_open)");
    if (!blob) return g_fail(err, errlen, "no table");
    if (G.tok && n == G.table_n && memcmp(blob, G.table, n) == 0) return 0;      // the same table again
    if (G.st.live > 0) return g_fail(err, errlen, "%d matchers are in use: the table cannot change under them", G.st.live);
    g_table_drop();                      // from here the table in use is this one or none
    k31_vt_head h;
    if (n < sizeof h) return g_fail(err, errlen, "table: %zu bytes, less than its head", n);
    if (n > K31_GRAM_TABLE_MAX) return g_fail(err, errlen, "table: %zu bytes, over %d", n, K31_GRAM_TABLE_MAX);
    memcpy(&h, blob, sizeof h);
    if (h.magic != K31_VT_MAGIC) return g_fail(err, errlen, "table: magic 0x%08x, not KVT1", h.magic);
    if (h.version != 1) return g_fail(err, errlen, "table: version %u, not 1", h.version);
    if (h.n_vocab != K31_VOCAB) return g_fail(err, errlen, "table: %u tokens, the engine has %d", h.n_vocab, K31_VOCAB);
    if (h.tok_eos != K31_TOK_END) return g_fail(err, errlen, "table: end token %u, not %d", h.tok_eos, K31_TOK_END);
    if (h.rsv[0] | h.rsv[1] | h.rsv[2]) return g_fail(err, errlen, "table: reserved words are not 0");
    const uint64_t want = sizeof h + 4ull * h.n_vocab + h.n_bytes;
    if (want != n) return g_fail(err, errlen, "table: %zu bytes, its head says %llu", n, (unsigned long long)want);
    const uint8_t* lp = (const uint8_t*)blob + sizeof h;
    uint64_t sum = 0;                    // 64 bits: the library adds the lens in 32
    for (uint32_t i = 0; i < h.n_vocab; i++) { uint32_t l; memcpy(&l, lp + 4ull * i, 4); sum += l; }
    if (sum != h.n_bytes) return g_fail(err, errlen, "table: the lens sum to %llu, n_bytes is %u", (unsigned long long)sum, h.n_bytes);
    // ids that repeat an earlier id's bytes: the library's tokenizer build is quadratic in the
    // ids that share one token's bytes. Measured, about 5 ns times the square of their number: 8,000 such
    // ids 0.5 s (the model's table, which has none: 0.25 s), 59,000 of them 20 s, one token 163,840 times 108 - 151 s,
    // and every rank sits in the table's work item that long. The count is over the whole table: the simplest rule
    // that bounds it, and one the front's table_parts can repeat (IMPL.md 11.2 l). Up to K31_GRAM_TABLE_DUPS are
    // taken (the build then takes as long as without them); counting costs 0.03 s
    uint32_t da = 0, db = 0;
    const long dups = g_table_dups(lp, lp + 4ull * h.n_vocab, h.n_vocab, &da, &db);
    if (dups < 0) return g_fail(err, errlen, "table: no memory to check its tokens");
    if (dups > K31_GRAM_TABLE_DUPS)
        return g_fail(err, errlen, "table: %ld ids repeat the bytes of an earlier id (ids %u and %u are the first such pair), %d at most", dups, da, db, K31_GRAM_TABLE_DUPS);
    uint8_t* t = (uint8_t*)malloc(n);
    if (!t) return g_fail(err, errlen, "table: no memory for %zu bytes", n);
    memcpy(t, blob, n);
    gl_tinit ti; memset(&ti, 0, sizeof ti);      // IMPL.md section 4: the same init as the front's
    ti.struct_size = sizeof ti; ti.vocab_size = h.n_vocab; ti.tok_eos = h.tok_eos;
    ti.token_lens = (const uint32_t*)(t + sizeof h);          // malloc's alignment + 32
    ti.token_bytes = t + sizeof h + 4ull * h.n_vocab;
    ti.tokenizer_json = 0; ti.tokenize_assumes_string = false; ti.tokenize_fn = 0; ti.use_approximate_greedy_tokenize_fn = true;
    char e[400]; e[0] = 0;
    const double t0 = g_now();
    gl_tok* tok = G.L.new_tokenizer_v2(&ti, e, sizeof e);
    if (!tok) { free(t); e[sizeof e - 1] = 0; return g_fail(err, errlen, "table: the library refused it: %s", e[0] ? e : "(no message)"); }
    G.st.table_s = g_now() - t0;
    G.tok = tok; G.table = t; G.table_n = n; G.table_hash = gram_fnv(t, n);
    memset(&G.init, 0, sizeof G.init);
    G.L.constraint_init_set_defaults(&G.init, tok);
    G.init.log_buffer_level = 0; G.init.log_stderr_level = 0;      // nothing else changed (IMPL.md section 3)
    return 0;
}
int gram_close(void) {
    if (G.st.live > 0) return -1;
    if (G.so) { g_table_drop(); dlclose(G.so); }      // the handle goes; the code stays mapped (RTLD_NODELETE)
    void* pre = G.pre;
    memset(&G, 0, sizeof G);
    G.pre = pre;                         // stays loaded: RTLD_GLOBAL, others may have bound to it
    return 0;
}

// ---------------------------------------------------------------------------------------------- a job's matcher
typedef struct { const char* text; gl_mat* m; } g_job;
static void* g_compile_thread(void* p) { g_job* j = (g_job*)p; j->m = G.L.new_matcher(&G.init, "lark", j->text); return 0; }
// text: NUL-terminated. The matcher as the library gives it (maybe in error), or 0 when the thread could not start
static gl_mat* g_compile(const char* text, char* err, size_t errlen) {
    g_job j; j.text = text; j.m = 0;
    pthread_attr_t a; pthread_t th;
    int rc = pthread_attr_init(&a);
    if (rc) { g_fail(err, errlen, "compile thread: %s", strerror(rc)); return 0; }
    rc = pthread_attr_setstacksize(&a, K31_GRAM_STACK);
    if (!rc) rc = pthread_create(&th, &a, g_compile_thread, &j);
    pthread_attr_destroy(&a);
    if (rc) { g_fail(err, errlen, "compile thread (%u MiB stack): %s", K31_GRAM_STACK >> 20, strerror(rc)); return 0; }
    pthread_join(th, 0);
    if (!j.m) g_fail(err, errlen, "the library gave no matcher");
    return j.m;
}
gram_m* gram_start(const char* text, size_t n, char* err, size_t errlen) {
    if (err && errlen) err[0] = 0;
    g_env();
    if (G.failc >= 0 && G.failc == g_rank) { g_fail(err, errlen, "K31_GRAM_TEST_FAILCOMPILE=%d (test switch)", G.failc); return 0; }
    if (!G.tok) { g_fail(err, errlen, "no vocabulary table (state %d)", gram_state()); return 0; }
    if (!text || n == 0 || n > K31_GRAM_TEXT_MAX) { G.st.failed++; g_fail(err, errlen, "grammar: %zu bytes (1 .. %d)", text ? n : (size_t)0, K31_GRAM_TEXT_MAX); return 0; }
    if (memchr(text, 0, n)) { G.st.failed++; g_fail(err, errlen, "grammar: a NUL byte in the text"); return 0; }
    gram_m* m = (gram_m*)calloc(1, sizeof *m);
    if (!m) { g_fail(err, errlen, "grammar: no memory"); return 0; }
    const long hit = g_ent_find(text, n);
    if (hit >= 0) {
        G.ent[hit].used = ++G.tick;
        G.st.hits++;
        m->h = G.L.clone_matcher(G.ent[hit].m); m->mask_bytes = G.ent[hit].mask_bytes;
    } else {
        char* z = (char*)malloc(n + 1);
        if (!z) { free(m); g_fail(err, errlen, "grammar: no memory"); return 0; }
        memcpy(z, text, n); z[n] = 0;
        const double t0 = g_now();
        gl_mat* p = g_compile(z, err, errlen);
        const double dt = g_now() - t0;
        if (p && G.L.matcher_is_error(p)) {
            const char* e = G.L.matcher_get_error(p);
            g_fail(err, errlen, "grammar: %s", e && e[0] ? e : "the library refused it without a message");
            G.L.free_matcher(p); p = 0;
        }
        const size_t mb = p ? G.L.matcher_get_mask_byte_size(p) : 0;
        if (p && (mb % 4 || mb * 8 < K31_VOCAB || mb > 4u * K31_GRAM_WORDS)) {
            g_fail(err, errlen, "grammar: the library's mask is %zu bytes, the engine's %d", mb, 4 * K31_GRAM_WORDS);
            G.L.free_matcher(p); p = 0;
        }
        if (!p) { G.st.failed++; free(z); free(m); return 0; }
        G.st.compiles++; G.st.compile_s += dt; G.st.last_compile_s = dt;
        m->mask_bytes = mb;
        if (g_ent_put(z, n, p, mb) == 0) m->h = G.L.clone_matcher(p);
        else { m->h = p; free(z); }      // not kept: the job gets the compiled matcher itself
    }
    if (!m->h) { free(m); g_fail(err, errlen, "grammar: the library gave no clone"); return 0; }
    G.st.live++;
    return m;
}
void gram_end(gram_m* m) {
    if (!m) return;
    G.L.free_matcher(m->h);
    free(m);
    G.st.live--;
}
void gram_forget(const char* text, size_t n) {
    if (!text || !G.tok) return;
    const long i = g_ent_find(text, n);
    if (i >= 0) g_ent_drop((size_t)i);
}

// the matcher failed: it is dead. why: this file's reason, or 0 = the library's message (its first line)
static int g_die(gram_m* m, const char* why) {
    if (!m->dead) {
        m->dead = 1;
        const char* e = why ? why : G.L.matcher_is_error(m->h) ? G.L.matcher_get_error(m->h) : 0;
        snprintf(m->why, sizeof m->why, "%s", e && e[0] ? e : "the library reported an error without a message");
        char* nl = strchr(m->why, '\n');
        if (nl) *nl = 0;
    }
    return -1;
}
// 1: the grammar is complete. The library also says "stopped" of a matcher in error: that one is dead, not complete
static int g_stopped(gram_m* m) {
    if (!G.L.matcher_is_stopped(m->h)) return 0;
    if (G.L.matcher_is_error(m->h)) { g_die(m, 0); return 0; }
    return 1;
}
int gram_mask(gram_m* m, uint32_t* bits) {
    if (!m || m->dead || !bits) return -1;
    const int stopped = g_stopped(m);
    if (m->dead) return -1;
    if (stopped) {                       // complete: exactly the end token (what the library answers there too)
        memset(bits, 0, 4 * K31_GRAM_WORDS);
        bits[K31_TOK_END >> 5] = 1u << (K31_TOK_END & 31);
    } else {
        for (size_t w = m->mask_bytes / 4; w < K31_GRAM_WORDS; w++) bits[w] = 0;
        if (G.L.matcher_compute_mask_into(m->h, bits, m->mask_bytes) != 0) return g_die(m, 0);
    }
    if (G.flip >= 0 && G.flip == g_rank) bits[0] ^= 1u;      // K31_GRAM_TEST_FLIP: this rank's masks differ in token 0
    return 0;
}
int gram_validate(gram_m* m, const int32_t* ids, int n) {
    if (!m || m->dead) return -1;
    if (!ids || n <= 0) return 0;
    int k = 0;                           // an id outside the vocabulary cannot be consumed; the library must not see it
    while (k < n && ids[k] >= 0 && ids[k] < K31_VOCAB) k++;
    if (k == 0) return 0;
    const int stopped = g_stopped(m);
    if (m->dead) return -1;
    if (stopped) return 0;               // complete: nothing more can be consumed (the library answers 0 as well)
    const int32_t r = G.L.matcher_validate_tokens(m->h, (const uint32_t*)ids, (size_t)k);
    if (r < 0) return g_die(m, 0);
    return r > k ? k : r;
}
int gram_consume(gram_m* m, int32_t id) {
    if (!m || m->dead) return -1;
    if (id < 0 || id >= K31_VOCAB) return g_die(m, "a token id outside the vocabulary");
    const int stopped = g_stopped(m);
    if (m->dead) return -1;
    if (stopped) return g_die(m, "a token after the grammar's end");
    if (G.L.matcher_consume_token(m->h, (uint32_t)id) != 0) return g_die(m, 0);
    m->depth++;
    return 0;
}
int gram_rollback(gram_m* m, int n) {
    if (!m || m->dead) return -1;
    if (n == 0) return 0;
    if (n < 0 || n > m->depth) return g_die(m, "a rollback of more tokens than were consumed");
    if (G.L.matcher_rollback(m->h, (size_t)n) != 0) return g_die(m, 0);
    m->depth -= n;
    return 0;
}
int gram_stopped(gram_m* m) { return m && !m->dead && g_stopped(m); }
int gram_dead(gram_m* m) { return !m || m->dead; }
const char* gram_why(gram_m* m) { return !m ? "no matcher" : m->dead ? m->why : ""; }
