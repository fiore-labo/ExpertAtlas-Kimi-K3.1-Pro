// pexlink.h: point-to-point RDMA link between one TP rank (client) and its PEX node (server) on a direct cable (or the
// switch), GB10 / RoCE v2 only. Design, exact protocol and measurements: kernels/pexlink/README.md.
//
// Per MoE layer the client sends a request (latent rows + routing), keeps computing its own experts, then waits for the
// response and adds it into its fp32 partial sums. One request outstanding at a time: request k+1 is sent only after
// response k was consumed, and the server answers each request exactly once, in order.
//
// Client calls are one kernel each, stream-ordered, never synchronize from the host and can be captured into a CUDA graph
// (the sequence number lives in device memory, so replays continue it): send_req stages the payload into the pinned send
// area and rings a doorbell; a host proxy thread turns the doorbell into RDMA writes of the payload (pieces), a header and
// a 4-byte sequence flag on the same RC QP (so the flag lands last) into the server's pinned receive area. recv_add spins
// on the response flag, then y += response. The server waits on the host (wait_req, a pinned flag) or on the GPU
// (wait_req_dev), computes, and answers with send_res (stream-ordered, the same doorbell path back).
// Failures never hang: a GPU wait gives up after K31_PEX_TIMEOUT_MS (default 30000) or at once when the proxy saw an RDMA
// error or the peer process went away (its bootstrap TCP link closed); the error is recorded and every later call returns
// K31_PEX_ERR_DEAD without launching (kernels already captured in a graph do nothing once the link is poisoned).
//
// Rails: dev may name two RDMA devices ("rocep1s0f0,roceP2p1s0f0": the two PCIe functions of one GB10 port, each limited
// to ~100 Gb/s by its x4 link); payloads of at least K31_PEX_STRIPE_MIN bytes are then split across both, each rail ending
// with its own flag. Small payloads always use rail 0 only.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>

#define K31_PEX_CLIENT    0
#define K31_PEX_SERVER    1
#define K31_PEX_MAX_RAILS 2
#define K31_PEX_MAX_BYTES ((size_t)128 << 20)   // largest request / response payload
#define K31_PEX_RING      64                    // doorbell descriptors (8 bytes each)
#define K31_PEX_TRACE_N   8192                  // trace entries (K31_PEX_TRACE=1), by sequence

#define K31_PEX_ERR_ARG     (-1)
#define K31_PEX_ERR_CUDA    (-2)
#define K31_PEX_ERR_DEAD    (-3)    // a wait timed out / was aborted, an RDMA write failed, or the peer left (status)
#define K31_PEX_ERR_SIZE    (-4)    // payload larger than req_max / res_max
#define K31_PEX_ERR_INIT    (-5)
#define K31_PEX_ERR_TIMEOUT (-6)    // wait_req: no request within timeout_ms (the link stays usable)
#define K31_PEX_ERR_ROLE    (-7)    // call of the other role

// error record codes (err word 0)
#define K31_PEX_E_TIMEOUT 1u        // a GPU wait timed out
#define K31_PEX_E_ABORT   2u        // the proxy aborted the wait (RDMA failure / peer gone / destroy)
#define K31_PEX_E_SIZE    3u        // the response is not n * 4 bytes
#define K31_PEX_E_PROTO   4u        // call order broken (send_req before the last response was consumed, ...)

struct k31_pexlink;   // opaque (host/pexlink.cpp)

#ifdef __cplusplus
extern "C" {
#endif

// role K31_PEX_CLIENT (TP rank) or K31_PEX_SERVER (PEX node). dev: ibverbs device name(s), "a" or "a,b" (two rails).
// The server listens on server_ip:port (TCP bootstrap), the client connects there. req_max / res_max: largest request /
// response payload in bytes (<= 128 MiB each; the same values on both sides). Env: K31_PEX_GID (auto: the RoCE v2
// IPv4-mapped entry; "5" or "5,3" per rail), K31_PEX_TIMEOUT_MS (30000), K31_PEX_CPU (proxy core; auto = the second
// highest-index fastest core, leaving the highest to k31_roce; -1 = not pinned), K31_PEX_PIECE (bytes an RDMA write,
// 1 MiB), K31_PEX_STRIPE_MIN (two rails: payload bytes from which both are used, 1 MiB), K31_PEX_STREAM_MIN (client:
// response bytes from which recv_add adds chunk by chunk while the response streams in, 4 MiB), K31_PEX_CHUNK (1 MiB),
// K31_PEX_PDL (1),
// K31_PEX_BLOCKS (max blocks a kernel, 48), K31_PEX_SPIN_US (wait_req: spin before backing off, 2000),
// K31_PEX_BOOT_MS (bootstrap wait, 300000; <= 0 forever), K31_PEX_TRACE (0), K31_PEX_VERBOSE (0).
int  k31_pexlink_init(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port, size_t req_max,
                      size_t res_max);
// the same without a proxy thread of its own: another proxy loop calls k31_pexlink_poll(l) in its idle
// turns (k31_roce_add_poller: the TP rank's RoCE proxy, so one spinning core instead of two). poll: 1 = posted a
// doorbell, 0 = nothing, -1 = the link failed or is being destroyed (drop it).
int  k31_pexlink_init_hosted(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port,
                             size_t req_max, size_t res_max);
int  k31_pexlink_poll(void* l);
// Stops the proxy, lets our last writes complete, exchanges a goodbye with the peer (bounded, 10 s) and tears down.
// Sets the abort word first and synchronizes the device, so no kernel of this link is left spinning.
void k31_pexlink_destroy(k31_pexlink* l);

// client: copy `bytes` (1 .. req_max; src 16-byte aligned) from device memory src into the pinned request area and
// ring; src == k31_pexlink_send_ptr(l) skips the copy (a producer kernel wrote the request there).
int  k31_pexlink_send_req(k31_pexlink* l, const void* src, size_t bytes, cudaStream_t s);
// client: wait on the GPU for the response to the last request, then y[i] += res[i] for n fp32 elements (y 16-byte
// aligned; n * 4 must equal the response size, n = 0: wait only). Timeout -> error record, later calls fail.
// Large responses (>= K31_PEX_STREAM_MIN bytes) are added chunk by chunk as their pieces land.
int  k31_pexlink_recv_add_f32(k31_pexlink* l, float* y, size_t n, cudaStream_t s);
// the same for a bf16 response (n bf16 elements = n * 2 bytes, added to the fp32 y)
int  k31_pexlink_recv_add_bf16(k31_pexlink* l, float* y, size_t n, cudaStream_t s);
// the bf16 response of nrows rows of D straight into rows rows[r] of y (fp32 [*][D]), += in fp32
int  k31_pexlink_recv_scatter_add_bf16(k31_pexlink* l, float* y, const int32_t* rows, size_t nrows, uint32_t D, cudaStream_t s);
// split client wait + mark-done for chunk-streamed direct BF16 scatter into RoCE AS_M send slots
int  k31_pexlink_recv_wait_only(k31_pexlink* l, size_t bytes, cudaStream_t s);
int  k31_pexlink_recv_mark_done(k31_pexlink* l, size_t bytes, cudaStream_t s);
// client, conditional forms for decode: d_cond = a device word written earlier on the stream; 0 = the
// request is not sent and the matching recv_add_f32_if (same word) neither waits nor adds; nonzero = as above. Both
// calls of a pair must use the same word (graph-capturable; the server never sees a skipped request).
int  k31_pexlink_send_req_if(k31_pexlink* l, const void* src, size_t bytes, const uint32_t* d_cond, cudaStream_t s);
int  k31_pexlink_recv_add_f32_if(k31_pexlink* l, float* y, size_t n, const uint32_t* d_cond, cudaStream_t s);

// server, host call: wait until the next request has arrived (spin K31_PEX_SPIN_US, then back off; timeout_ms < 0 =
// forever). *req = device-accessible pointer to the request bytes (pinned; GB10 unified memory), *bytes = its size.
// K31_PEX_ERR_TIMEOUT: nothing yet (call again); K31_PEX_ERR_DEAD: the client left or the link failed.
int  k31_pexlink_wait_req(k31_pexlink* l, const void** req, size_t* bytes, int timeout_ms);
// server, stream-ordered: after the stream's previous work copy bytes (0 .. res_max) from device src into the pinned
// response area and ring (src == k31_pexlink_send_ptr(l): no copy). Answers the request taken last.
int  k31_pexlink_send_res(k31_pexlink* l, const void* src, size_t bytes, cudaStream_t s);
// server, stream-ordered GPU wait for the next request (one small spin kernel), so a daemon can run a whole layer as a
// CUDA graph: wait_req_dev; kernels reading k31_pexlink_recv_ptr (size: *k31_pexlink_req_bytes_dev); send_res. Waits
// forever unless K31_PEX_DEV_WAIT_MS > 0; the abort word (client gone, destroy) always ends it. Do not mix with a
// concurrent host wait_req.
int  k31_pexlink_wait_req_dev(k31_pexlink* l, cudaStream_t s);

// device pointers: our outgoing payload area (client: request, server: response) and the incoming one (client: the
// response, server: the request). Readers of the incoming area outside recv_add: see the README (coherence).
void*           k31_pexlink_send_ptr(k31_pexlink* l);
const void*     k31_pexlink_recv_ptr(k31_pexlink* l);
const uint32_t* k31_pexlink_req_bytes_dev(k31_pexlink* l);   // server: size of the request taken last (u32, pinned)

// 0 while healthy; else K31_PEX_ERR_DEAD and a message in msg.
int  k31_pexlink_status(k31_pexlink* l, char* msg, size_t len);

// tests / sweeps (local, between messages): returns the previous value
#define K31_PEX_TUNE_PIECE      1   // bytes an RDMA write of a payload
#define K31_PEX_TUNE_STRIPE_MIN 2   // payload bytes from which two rails are used
#define K31_PEX_TUNE_BLOCKS     3   // max blocks a kernel
#define K31_PEX_TUNE_SPIN_US    4   // wait_req spin before backing off
#define K31_PEX_TUNE_RAILS      5   // rails used for large payloads (1 .. rails of the link)
#define K31_PEX_TUNE_STREAM_MIN 6   // client: response bytes from which recv_add streams (adds pieces as they land)
#define K31_PEX_TUNE_CHUNK      7   // client: bytes a streaming chunk
long k31_pexlink_tune(k31_pexlink* l, int what, long value);
// counters / timings for tests:
//  0 messages posted by the proxy, 1 RDMA work requests posted, 2 rails, 3 last sequence posted, 4 bytes posted,
//  5 wait_req: ns from seeing the flag to returning (last call), 6 wait_req: polls of the last call,
//  7 wait_req: ns spent in the last call, 8 wait_req: CLOCK_MONOTONIC ns when the flag was seen (last call),
//  9 proxy: CLOCK_MONOTONIC ns when it saw the last doorbell, 10 proxy: ns it took to post that message,
//  11 path MTU, 12 inline bytes a work request
uint64_t k31_pexlink_stat(k31_pexlink* l, int which);
// K31_PEX_TRACE=1: GPU globaltimer stamps of sequence seq (client): [0] send kernel start, [1] doorbell rung,
// [2] response flag seen, [3] recv_add done (0 when not traced / overwritten). Returns 0 if available.
int  k31_pexlink_trace(k31_pexlink* l, uint32_t seq, uint64_t out[4]);

// ---------------------------------------------------------------------------------------------- internal (pexlink.cu)
// Incoming flag line (64 bytes, written by the peer's NIC): [0] rail-0 flag (sequence, written last on rail 0),
// [1] rail-1 flag, [2] payload bytes and [3] header word (seq & 0xff) << 24 | rails << 22 | (rail-1 offset / 4096)
// (both written first on rail 0, bytes before the header word; every message writes them, so until the current one's
// land they hold the previous message's: the 8-bit tag tells them apart), [4] / [5] progress of rail 0 / 1: payload
// bytes of that rail's range that have landed, written by the server after every piece but a rail's last, for
// responses of at least K31_PEX_PROGRESS_MIN bytes only; the client clears them after consuming such a response.
#define K31_PEX_FL_FLAG0 0
#define K31_PEX_FL_FLAG1 1
#define K31_PEX_FL_BYTES 2
#define K31_PEX_FL_HDR   3
#define K31_PEX_FL_PROG0 4
#define K31_PEX_FL_PROG1 5
#define K31_PEX_PROGRESS_MIN ((uint64_t)1 << 20)   // protocol constant (both sides): messages with progress words

typedef struct {
    uint64_t* ring;        // pinned [K31_PEX_RING] u64 {seq | bytes << 32}
    uint32_t* flag;        // pinned incoming flag line
    uint32_t* consumed;    // pinned (server): requests taken (wait_req / wait_req_dev); [1] = size of the last one
    uint8_t*  recv;        // pinned incoming payload area
    uint8_t*  send;        // pinned outgoing payload area
    uint32_t* err;         // pinned error record [8]: code, seq, tag, waited ms, detail
    uint32_t* abort_word;  // proxy / destroy -> GPU: nonzero aborts every wait
    uint32_t* dstate;      // device: [0] last seq sent, [1] poison, [2] ring block counter, [3] tail block counter,
                           //         [4] last response consumed (client)
    uint64_t* trace;       // K31_PEX_TRACE=1: pinned [K31_PEX_TRACE_N][4]
    uint64_t  send_max, recv_max;
    uint64_t  timeout_ns;  // GPU waits of recv_add
    uint64_t  dev_wait_ns; // wait_req_dev (0: no timeout, abort only)
    uint64_t  stream_min;  // recv_add: responses of at least this many bytes are added chunk by chunk as they land
    uint64_t  chunk;       // bytes a streaming chunk (multiple of 4096)
    int       pdl;
} k31_pex_dev;

int k31_pex_dev_send(const k31_pex_dev* g, const void* src, size_t bytes, int server, int blocks, cudaStream_t s, const uint32_t* cond);
int k31_pex_dev_recv_add(const k31_pex_dev* g, float* y, size_t n, int blocks, cudaStream_t s, const uint32_t* cond);
int k31_pex_dev_recv_add_e(const k31_pex_dev* g, float* y, size_t n, uint32_t esz, int blocks, cudaStream_t s, const uint32_t* cond);
int k31_pex_dev_recv_add_map(const k31_pex_dev* g, float* y, size_t n, uint32_t esz, const int32_t* rmap, uint32_t D, int blocks,
                             cudaStream_t s, const uint32_t* cond);
int k31_pex_dev_recv_wait(const k31_pex_dev* g, size_t bytes, cudaStream_t s);
int k31_pex_dev_recv_done(const k31_pex_dev* g, size_t bytes, cudaStream_t s);
int k31_pex_dev_wait_req(const k31_pex_dev* g, cudaStream_t s);

#ifdef __cplusplus
}
#endif
