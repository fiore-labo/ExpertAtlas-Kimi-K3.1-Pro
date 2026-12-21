// host/bits.h
// the 3 / 4 bit exchange while the engine runs. A pair = expert u of layer Lu
// (EXL3-3 now, MXFP4 after) and expert d of layer Ld (MXFP4 now, EXL3-3 after) on one place (the TP ranks, or one
// Pendant; Lu and Ld may differ: a re-selection keeps the MXFP4 count of a place, not of a layer, and every layer's
// MXFP4 slice and EXL3-3 tensors have the same sizes): u's
// MXFP4 slices are written over d's MXFP4 bytes and d's EXL3-3 tensors over u's EXL3-3 bytes, then the two entries of
// the layers' K31_MOE_FMT_MIX tables change (the kernels tell the forms apart by the entry: MXFP4 has suh = tr). No
// allocation on the device, the table addresses stay (captured graphs stay), the placement does not change.
// The new bytes come from the node's own weight files (read only, the page cache dropped after each tensor), read
// ahead by a thread into two pinned buffers; a batch goes into the tables between steps (rank 0 says when).
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <pthread.h>
#include "k31.h"

#define K31_BITS_TP_BATCH  32     // TP pairs a batch at most (TP rank: 32 x 3.77 MB a buffer)
#define K31_BITS_PEX_BATCH 4      // pairs of one Pendant a batch at most (pexd: 4 x 30.2 MB a buffer)
// why a plan was refused (nothing changed anywhere); the same codes on the TP ranks and pexd
enum { K31_BITS_OK = 0, K31_BITS_E_LIST = 1, K31_BITS_E_TABLE = 2, K31_BITS_E_FORM = 3, K31_BITS_E_FILE = 4, K31_BITS_E_PLACE = 5,
       K31_BITS_E_BUSY = 6, K31_BITS_E_LINK = 7, K31_BITS_E_MEM = 8 };
const char* bits_why(int code);

// a pair on the wire: int32 {place, Lu, u, Ld, d}; place -1 = the TP ranks, p >= 0 = Pendant p
#define K31_BITS_PAIR_INTS 5
// the batches of a pair list: sorted in place by (Lu, place, u, Ld, d); (*bat)[i] = the batch of pair i: consecutive
// pairs of one layer Lu, at most K31_BITS_TP_BATCH TP pairs and K31_BITS_PEX_BATCH of each Pendant (the batches go
// through the layers in order: the pairs done are a prefix of the sorted list, which the panel's sweep follows). Every
// rank cuts the same batches. Returns the number of batches.
int bits_batches(std::vector<int32_t>& v, std::vector<int32_t>* bat);

// ---- one node's transfer (a TP rank: 1 slice a pair; pexd: the 8 TP slices of its experts)
struct bx_src { int file; int64_t off, bytes; size_t so; };        // file index, absolute file offset, bytes, offset in the slice's staging
struct bx_slice { k31_moe_layer *tu, *td; bx_src s[12]; size_t at; };   // the tables of Lu and Ld; s: u's MXFP4 w1 w3 w2, then d's EXL3 (trellis suh svh) of w1 w3 w2
struct bx_item { int Lu, u, Ld, d, batch; std::vector<bx_slice> sl; };  // batch: local (0 .. nb-1)
struct bx_job {
    std::vector<std::string> files;
    std::unordered_map<std::string, int> fidx;                     // path -> index in files
    std::vector<bx_item> it;                                       // by batch
    std::vector<int> ext;                                          // local batch -> the engine's batch id
    std::vector<int> ib;                                           // first item of each local batch (nb + 1)
    std::vector<size_t> bbytes;                                    // staging bytes of each local batch
    std::map<const k31_moe_layer*, std::vector<k31_moe_expert> > tab;   // host copies of the touched tables
    int nb;
    uint8_t* stg[2]; size_t cap;
    pthread_t th; int th_on;
    pthread_mutex_t mu; pthread_cond_t cv;
    int rd_done, rd_err, committed, stop;
    double t_read;                                                 // seconds the reader spent
    long bytes_read;
};
int bx_file(bx_job* J, const std::string& path);                   // index of path in J->files
// the host copy of table t (read back once); 0 if it cannot be read
std::vector<k31_moe_expert>* bx_table(bx_job* J, k31_moe_layer* t);
// checks an item (forms of u and d in every slice's table, the table kind, the sizes of the sources); K31_BITS_*
int bx_check(bx_job* J, const bx_item& x);
// J->it filled (batch = local index, ascending), J->ext set: offsets, buffers; K31_BITS_E_MEM without memory
int bx_layout(bx_job* J);
int bx_go(bx_job* J);                                              // the reader starts
int bx_ready(bx_job* J, int k, int wait_ms);                       // 1: local batch k read (or the reader failed)
// local batch k into the tables (waits for its reads): copies on s, entries, sync. 0 ok, -1 failed (the caller stops)
int bx_commit(bx_job* J, int k, cudaStream_t s);
void bx_end(bx_job* J);                                            // reader stopped, buffers freed, J emptied

// ---- the TP ranks (host/serve.cpp calls these, every rank in step)
struct k31_engine; struct k31_comm;
// the plan: every rank checks its part (the home rank asks its Pendants), the answers are gathered; 0 = started on
// every rank, else the code of the first refusing rank (nothing changed anywhere). *nb = batches, *np = pairs.
int eng_bits_start(k31_engine* E, struct k31_comm* c, std::vector<int32_t> v, int* nb, int* np);
int eng_bits_active(void);
// rank 0: is batch k read on this rank (waits up to wait_ms)
int eng_bits_ready(int k, int wait_ms);
// batch k into the tables on this rank and its Pendants; *pairs = the pairs of the batch (all places). 0 ok, < 0 this
// rank failed: every rank must stop (the ranks' tables may differ now)
int eng_bits_commit(k31_engine* E, int k, int* pairs);
void eng_bits_abort(k31_engine* E);                                // shutdown: the reader stops (the tables stay as they are)
// the bits each expert has on this rank now (u8 [93][896], 1 = MXFP4, 0 = EXL3, 2 = not on this rank); for logs / checks
void eng_bits_forms(k31_engine* E, uint8_t* out);
