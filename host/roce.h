// roce.h: own RoCE collectives of the k31 engine for decode / verify sizes (M <= 16 rows), GB10 / TP8 only.
// Design, exact protocol and measurements: kernels/roce/README.md.
//
// One kernel launch per collective, stream-ordered, never synchronizes from the host, capturable into a CUDA graph:
// the kernel stages its input into pinned host memory, writes a doorbell descriptor there, a host proxy thread turns
// the descriptor into RDMA writes (payload + 4-byte sequence flag per peer, same RC QP), and the kernel spins on the
// peers' flags in pinned memory, then reduces / gathers. The sequence number lives in device memory, so graph replays
// just continue it.
//   all-reduce: sum in fixed rank order 0..W-1 (fp32 accumulation) -> bit-identical on every rank, deterministic;
//               one-shot (everyone sends everything) for small payloads, two-shot (scatter of chunks to their
//               owners, owner sums, broadcast of the sums) above K31_ROCE_ONESHOT_MAX bytes.
//   all-gather: rank-major ([W][bytes]) like ncclAllGather, or column-interleaved ([rows][W][row_bytes]).
//   merged forms (a MoE layer needs 4 collectives instead of 6): two partial-sum buffers in one all-reduce, two
//               segments in one all-gather, and the bf16 / residual epilogues written by the collective's output phase.
// Every rank must issue the same sequence of collectives (as with NCCL).
// Failures never hang: a peer that does not arrive within K31_ROCE_TIMEOUT_MS (default 30000) makes the kernel give
// up, the proxy prints which rank(s) were missing, and every later call returns K31_ROCE_ERR_DEAD without launching.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include "k31.h"                    // k31_pf_region

#define K31_ROCE_MAX_WORLD 16
#define K31_ROCE_SLOTS     2        // receive / send slots (sequence parity)
#define K31_ROCE_RING      128      // doorbell descriptors (16 bytes each: [0, 2048) of the region) (one-kernel collectives: the GPU is at most 2 ahead of the proxy;
                                    // asynchronous ones: at most one unread descriptor a slot, two sequence numbers each)
#define K31_ROCE_FLAG_LINE 64       // bytes of one slot's flag line: u32 flag[src] (W <= 16)
#define K31_ROCE_TRACE_N   4096     // trace entries (by sequence)
#define K31_ROCE_PF_MAX    8        // L2 prefetch hint regions a collective
#define K31_ROCE_FLAG_OFF  4096     // region layout: flag lines, then recv[W][SLOTS][slot], then send[SLOTS][slot]
#define K31_ROCE_RECV_OFF  8192

#define K31_ROCE_ERR_ARG   (-1)
#define K31_ROCE_ERR_CUDA  (-2)
#define K31_ROCE_ERR_DEAD  (-3)     // a collective timed out or an RDMA write failed earlier (k31_roce_status)
#define K31_ROCE_ERR_SIZE  (-4)     // payload larger than max_bytes_per_rank
#define K31_ROCE_ERR_INIT  (-5)

// doorbell kinds (descriptor word 1)
#define K31_ROCE_DB_BCAST   1u      // send[slot][0, nbytes) to every peer
#define K31_ROCE_DB_SCATTER 2u      // peer p gets send[slot][p*chunk, min(nbytes, (p+1)*chunk))

// error record codes (err word 0)
#define K31_ROCE_E_TIMEOUT 1u
#define K31_ROCE_E_ABORT   2u       // the proxy aborted the wait (RDMA failure)

struct k31_roce;   // opaque (host/roce.cpp)

#ifdef __cplusplus
extern "C" {
#endif

// Collective init of all `world` ranks (rank 0 listens on master_ip:port for the TCP bootstrap). max_bytes_per_rank
// bounds every payload: all-reduce n * elem_size (two buffers: their sum), all-gather bytes of a rank (rows *
// row_bytes; two segments: their sum). Env: K31_ROCE_DEV (rocep1s0f1), K31_ROCE_GID (auto: the RoCE v2 IPv4-mapped
// entry), K31_ROCE_TIMEOUT_MS (30000), K31_ROCE_CPU (proxy core; auto = highest-index fastest core, -1 = not pinned),
// K31_ROCE_ONESHOT_MAX (all-reduce bytes up to which the one-shot is used), K31_ROCE_BLOCKS (max blocks a kernel),
// K31_ROCE_INLINE_MAX (broadcast payload bytes the proxy sends as inline pieces), K31_ROCE_PDL; full list: README.
int  k31_roce_init(k31_roce** out, int rank, int world, const char* master_ip, int port, size_t max_bytes_per_rank);
void k31_roce_destroy(k31_roce* c);
// another link's proxy work run by proxy thread 0 of this communicator (one spinning core instead of two):
// fn(arg) is called in every idle turn of its loop (no doorbell of ours pending); > 0 = it posted (the loop stays hot,
// no nap), 0 = nothing to do, < 0 = it failed or is going away (dropped). Up to 4. Returns 0, -1 if full / bad.
int  k31_roce_add_poller(k31_roce* c, int (*fn)(void*), void* arg);

// In place, n elements, buf 16-byte aligned. Sum in rank order 0..W-1 in fp32 (bf16: rounded once at the end).
int  k31_roce_allreduce_f32(k31_roce* c, float* buf, size_t n, cudaStream_t s);
int  k31_roce_allreduce_bf16(k31_roce* c, void* buf, size_t n, cudaStream_t s);
// fp32 partial sums in, bf16 result out (out[i] = bf16_rn(rank-order fp32 sum), bit-equal to bf16 of the fp32 all-reduce):
// the two-shot's second phase carries bf16, half the bytes. buf is left unchanged.
// out 8-byte aligned, must not alias buf. For consumers that round the sum to bf16 anyway (k31_add_bf16_f32 etc.).
int  k31_roce_allreduce_f32_bf16(k31_roce* c, float* buf, void* out, size_t n, cudaStream_t s);
// Residual epilogue (the attention / dense-MLP all-reduce writes the prefix itself): fp32 partial sums in buf,
//   mode K31_ROCE_ADD: prefix[i] = bf16(prefix[i] + bf16(sum[i]))   (= all-reduce + k31_add_bf16_f32, bit for bit)
//   mode K31_ROCE_SET: prefix[i] = bf16(sum[i])                     (= k31_roce_allreduce_f32_bf16; block start)
// prefix bf16 [n], 8-byte aligned, not aliasing buf; buf is left unchanged.
#define K31_ROCE_SET 0
#define K31_ROCE_ADD 1
int  k31_roce_allreduce_f32_res(k31_roce* c, float* buf, void* prefix, size_t n, int mode, cudaStream_t s);
// Two fp32 buffers of partial sums reduced in ONE collective (the routed-expert [M][3584] and shared-expert [M][7168]
// outputs): a_out = bf16(sum a), b_out = bf16(sum b), bit-equal to two k31_roce_allreduce_f32_bf16 calls.
// (na + nb) * 4 <= max_bytes_per_rank; both payloads multiples of 16 bytes.
int  k31_roce_allreduce2_f32_bf16(k31_roce* c, float* a, size_t na, void* a_out, float* b, size_t nb, void* b_out,
                                  cudaStream_t s);
// The front all-gather of a MoE layer in ONE collective, two segments a row from every rank:
//   A (router logits): a_local [rows][a_row_bytes] -> a_out[row][r][a_row_bytes]   (as k31_roce_allgather_cols)
//   B (latent): rank r gives b_row_bytes[r] bytes a row (b_local [rows][b_row_bytes[rank]]) ->
//               b_out[row][sum_{q<r} b_row_bytes[q] ..] : rows of sum_r b_row_bytes[r] bytes, contiguous in rank order
// (b_row_bytes[world], the same table on every rank; all row sizes multiples of 16 bytes, pointers 16-byte aligned).
int  k31_roce_allgather_cols2(k31_roce* c, const void* a_local, void* a_out, size_t a_row_bytes, const void* b_local,
                              void* b_out, const uint32_t* b_row_bytes, size_t rows, cudaStream_t s);
// Column all-gather of bf16 rows with the MoE residual epilogue: up[row][r][row_bytes] gathered from local
// [rows][row_bytes], then prefix = bf16(prefix + bf16(up + sh)) element by element (sh, prefix: bf16
// [rows][world * row_bytes / 2]; = all-gather + hk_moe_residual with sh already rounded to bf16). up_out may be 0.
int  k31_roce_allgather_cols_res(k31_roce* c, const void* local, void* up_out, size_t rows, size_t row_bytes,
                                 const void* sh, void* prefix, cudaStream_t s);
// out[r * bytes_per_rank + i] = local of rank r (ncclAllGather layout). bytes_per_rank % 4 == 0, 4-byte aligned.
int  k31_roce_allgather(k31_roce* c, const void* local, void* out, size_t bytes_per_rank, cudaStream_t s);
// Column interleave: local [rows][row_bytes] -> out[row][r][row_bytes] (= ag + hk_gather_cols in one kernel).
int  k31_roce_allgather_cols(k31_roce* c, const void* local, void* out, size_t rows, size_t row_bytes, cudaStream_t s);
// All-to-all: block r of send (bytes_per_peer) goes to rank r, block r of out comes from rank r (own block copied).
// world * bytes_per_peer <= max_bytes_per_rank; bytes_per_peer % 16 == 0, 16-byte aligned, send != out.
int  k31_roce_alltoall(k31_roce* c, const void* send, void* out, size_t bytes_per_peer, cudaStream_t s);

// ------------------------------------------------------------------------------------ asynchronous collectives
// (prefill) A collective as separate kernels on ONE stream: post (optionally after a staging copy) rings the
// doorbell and returns; the proxy and the NIC move the bytes while other kernels run; take waits for the slot's
// operation (the peers' data here AND our own writes acknowledged by the peers) and gathers / reduces. On GB10 a
// kernel that becomes runnable on another stream waits for the running kernel (tests/host/evping2.cu), so a collective
// that needs its own kernel during the transfer cannot overlap compute well; this form needs none.
// A slot carries one operation at a time (post ... take, then the next post; the slot's send area must not be written
// before the take either). Every rank issues the same operations on the same slots in the same stream order. One
// proxy thread only (K31_ROCE_PROXIES=1, the default). A post takes TWO sequence numbers, so the one-kernel
// collectives (which pick their slot by the sequence parity) keep alternating whatever is posted between them.
#define K31_ROCE_ASLOTS      40     // slots (2 x slots + 2 <= K31_ROCE_RING: at most one unread descriptor a slot,
                                    // two sequence numbers each); the engine uses 5 a chunk, <= 8 chunks
#define K31_ROCE_DB_ABCAST   0x40u  // descriptor kind = this | slot: send[slot][0, nbytes) to every peer
#define K31_ROCE_DB_ASCATTER 0x80u  // descriptor kind = this | slot: peer p gets send[slot][p*chunk, (p+1)*chunk)
// Collective (every rank, the same tables): slot i gets a send area of send_bytes[i] and a receive area of
// recv_bytes[i] per source rank (two of them: by the parity of the operation), in a second pinned region registered
// with CUDA and the NIC. Once, after k31_roce_init.
int   k31_roce_async_init(k31_roce* c, int nslots, const size_t* send_bytes, const size_t* recv_bytes);
// Device pointer of the slot's send area (a producer kernel may write there itself; then post with src = 0).
void* k31_roce_async_send_ptr(k31_roce* c, int slot);
// Limit a slot's operations to the ranks [g0, g0 + gn) (this rank among them): a post sends its
// payload only to those peers (SCATTER: peer p's block at (p - g0) * chunk, so a send area of gn blocks), the other
// peers get the slot's flag only (every rank still posts every operation, the takes wait as before); take_gather returns
// the gn blocks of ranks g0 .. g0 + gn - 1 in rank order (out[(r - g0) * bytes ..]); take_reduce needs the world. Local
// setting, no communication; while no operation of the slot is in flight (before its first post or after a take).
// Default (and g0 = 0, gn = world): the world.
int   k31_roce_async_group(k31_roce* c, int slot, int g0, int gn);
// Copy bytes (multiple of 16, pointers 16-byte aligned) from src into the slot's send area at dst_off.
int   k31_roce_stage(k31_roce* c, int slot, size_t dst_off, const void* src, size_t bytes, cudaStream_t s);
// post (src != 0: stage [0, bytes) from src first). BCAST: every peer receives the bytes. SCATTER: peer p receives
// send[p*chunk, min(bytes, (p+1)*chunk)) at offset 0 of its receive area for this rank.
int   k31_roce_post_bcast(k31_roce* c, int slot, const void* src, size_t bytes, cudaStream_t s);
int   k31_roce_post_scatter(k31_roce* c, int slot, const void* src, size_t bytes, size_t chunk, cudaStream_t s);
// take, gather: out[r * bytes + i] = byte src_off + i of what rank r sent (r = this rank: mine[i]; mine = 0 leaves that
// block of out alone). bytes multiple of 16. Several takes may read one operation (the wait is passed at once).
int   k31_roce_take_gather(k31_roce* c, int slot, size_t src_off, const void* mine, void* out, size_t bytes, cudaStream_t s);
// take, reduce: n bf16 elements (n * 2 multiple of 16): sum over the ranks r = 0..W-1 in rank order with fp32
// accumulation of x_r[i] (x of this rank = mine[i], the others from their scatter), rounded to bf16 once;
// K31_ROCE_SET: out[i] = it, K31_ROCE_ADD: out[i] = bf16(out[i] + it).
int   k31_roce_take_reduce_bf16(k31_roce* c, int slot, const void* mine, void* out, size_t n, int mode, cudaStream_t s);

// L2 prefetch hints for what the caller launches right after its NEXT collective on c (consumed by that call, also
// inside a graph capture; n = 0 clears): while the collective kernel waits for its peers - the only time the GPU's DRAM
// path is idle - the threads that do not poll ask the L2 for the regions, front to back in list order, and stop the
// moment the peers' flags are in, so the collective is not delayed and only what the wait can stage is requested
// (measured: kernels/roce/README.md). regions: <= K31_ROCE_PF_MAX device ranges, in the order the next kernels read them;
// the total is also capped at K31_ROCE_PF_BYTES. Hints change no result. K31_ROCE_PF=0 turns every hint off.
int  k31_roce_prefetch(k31_roce* c, const k31_pf_region* regions, int n);
// 0 while healthy; else K31_ROCE_ERR_DEAD and a message naming the missing / failed rank(s) in msg.
int  k31_roce_status(k31_roce* c, char* msg, size_t len);
// Host barrier over the bootstrap TCP links (not stream-ordered; e.g. before the first timed collective).
int  k31_roce_barrier(k31_roce* c);
// Host all-gather of a few bytes over the bootstrap links (tests: per-rank timings). out = [world][bytes].
int  k31_roce_host_allgather(k31_roce* c, const void* local, void* out, size_t bytes);
// counters: 0 ops posted by the proxy, 1 RDMA work requests posted, 2 inline work requests, 3 last sequence posted,
//           4 two-hop ring4 relays posted
uint64_t k31_roce_stat(k31_roce* c, int which);
int      k31_roce_is_ring4(const k31_roce* c);
int      k31_roce_stripes(const k31_roce* c);
// Tuning (tests / sweeps; same value on every rank, between collectives): returns the previous value.
#define K31_ROCE_TUNE_ONESHOT_MAX 1   // all-reduce payload bytes up to which the one-shot runs
#define K31_ROCE_TUNE_BLOCKS      2   // max blocks a collective kernel
#define K31_ROCE_TUNE_PF_BYTES    3   // prefetch hints: byte cap a collective (0: hints off)
#define K31_ROCE_TUNE_PF_CHUNK    4   // bytes a prefetch instruction
#define K31_ROCE_TUNE_PF_THREADS  5   // threads of block 0 that issue prefetches during a wait
#define K31_ROCE_TUNE_PDL         6   // K31_ROCE_PDL value (0, 1, 3)
long k31_roce_tune(k31_roce* c, int what, long value);
// K31_ROCE_TRACE=1 only: latency breakdown of the sequences since the last call (stderr); label 0 only restarts it.
void k31_roce_trace_report(k31_roce* c, const char* label);

// ---------------------------------------------------------------------------------------------- internal (roce.cu)

// L2 prefetch hints of one collective: regions as chunks of `chunk` bytes, region r = chunks [first[r], first[r+1])
typedef struct {
    uint64_t p[K31_ROCE_PF_MAX];          // 16-byte aligned starts
    uint32_t bytes[K31_ROCE_PF_MAX];      // multiples of 16
    uint32_t first[K31_ROCE_PF_MAX + 1];
    uint32_t count, chunk, threads;       // count = 0: no hints
} k31_roce_pf;

// Everything the kernels need, passed by value. Pointers into the pinned region are device pointers.
typedef struct {
    uint32_t* ring;        // [K31_ROCE_RING][4] u32 {seq, kind, nbytes, chunk}
    uint32_t* flags;       // [SLOTS][FLAG_LINE / 4] u32, flag[slot][st * W + src] = last seq received from src on stripe st
    uint8_t*  recv;        // [W][SLOTS][slot_bytes]
    uint8_t*  send;        // [SLOTS][slot_bytes]
    uint32_t* err;         // [16] error record (GPU writes on timeout / abort)
    uint32_t* abort_word;  // proxy -> GPU: nonzero aborts every wait
    uint32_t* dstate;      // device memory: [0] epoch (last seq completed), [1] poison, [4..7] block counters
    uint64_t* trace;       // K31_ROCE_TRACE=1: pinned [K31_ROCE_TRACE_N][2] u64 {globaltimer at ring, at flags seen}
    uint64_t  slot_bytes;
    uint64_t  timeout_ns;
    int world, rank;
    int pdl;               // bit 0: launch with programmatic stream serialization (K31_ROCE_PDL, default 1);
                           // bit 1: release our dependents right after the first doorbell instead of after the last wait
    int stripes;           // RDMA stripes per peer (1 on single-HCA switch; 1 or 2 on multi-HCA / ring4; world * stripes <= 16)
    k31_roce_pf pf;        // hints of this launch (host/roce.cpp fills them from k31_roce_prefetch)
} k31_roce_dev;

// all-reduce segments (host side) and the kernel's argument block
typedef struct { void* in; void* out; size_t n; int omode; } k31_roce_seg;   // n elements; out / omode: bf16-out mode
typedef struct {
    uint8_t* in[2];        // 16-byte packs: P[0] of segment 0, then P[1] of segment 1 (one payload)
    uint8_t* out[2];       // bf16 [P][8 bytes] (bf16-out kernels)
    uint32_t P[2];
    uint32_t omode[2];     // K31_ROCE_SET / K31_ROCE_ADD
    uint32_t cp;           // two-shot chunk packs (0: one-shot)
} k31_roce_ar;
// two-segment all-gather (packs of 16 bytes)
typedef struct {
    const uint8_t* a_local; uint8_t* a_out;           // A: au packs a row and rank -> a_out[row][r][au]
    const uint8_t* b_local; uint8_t* b_out;           // B: rank r's packs a row = boff[r+1] - boff[r] -> b_out[row][boff[r]..]
    const uint8_t* sh; uint8_t* prefix;               // epilogue on B (prefix != 0): prefix = bf16(prefix + bf16(b + sh))
    uint32_t boff[K31_ROCE_MAX_WORLD + 1];
    uint32_t au, rows;
} k31_roce_ag2;
// one slot of the asynchronous operations (device pointers into the second pinned region)
typedef struct {
    uint8_t*  send;        // send area
    uint8_t*  recv;        // receive areas [2][W][recv_bytes] (half = parity of the operation)
    uint32_t* line;        // flag lines [2]: u32 [src] = last operation of that parity received from src; [this rank] = acknowledged
    uint32_t* aepoch;      // device memory: operations posted on this slot
    uint64_t  recv_bytes;
    uint32_t  g0, gn;      // the slot's group (k31_roce_async_group): ranks [g0, g0 + gn); default 0, world
} k31_roce_aslot;
int k31_roce_dev_astage(const uint8_t* src, uint8_t* dst, size_t bytes, cudaStream_t s);
int k31_roce_dev_apost(const k31_roce_dev* g, const k31_roce_aslot* a, uint32_t kind, uint32_t nbytes, uint32_t chunk,
                       cudaStream_t s);
int k31_roce_dev_atake_gather(const k31_roce_dev* g, const k31_roce_aslot* a, size_t src_off, const void* mine, void* out,
                              size_t bytes, cudaStream_t s);
int k31_roce_dev_atake_reduce(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine, void* out, size_t n,
                              int mode, cudaStream_t s);
// mode 0: fp32 in place, 1: bf16 in place, 2: fp32 in -> bf16 out (SET / ADD a segment)
int k31_roce_dev_allreduce(const k31_roce_dev* g, const k31_roce_seg* seg, int mode, int two_shot, int blocks,
                           cudaStream_t s);
int k31_roce_dev_allgather2(const k31_roce_dev* g, const k31_roce_ag2* a, int blocks, cudaStream_t s);
int k31_roce_dev_calib(uint64_t* p, int n, cudaStream_t s);
int k31_roce_dev_allgather(const k31_roce_dev* g, const void* local, void* out, size_t rows, size_t row_bytes,
                           int blocks, cudaStream_t s);
int k31_roce_dev_alltoall(const k31_roce_dev* g, const void* send, void* out, size_t bytes_per_peer,
                          int blocks, cudaStream_t s);

#ifdef __cplusplus
}
#endif
