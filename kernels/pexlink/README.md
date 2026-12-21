# kernels/pexlink — PEX link: TP rank <-> PEX node over RDMA (point to point)

Transport for PEX (Pendant EXperts): a PEX node hangs off one TP rank on a direct QSFP cable and computes cold MoE
experts for it. Per MoE layer the TP rank (client) sends a request (latent rows + routing), keeps computing its own
experts, then waits for the response and adds it into its fp32 partial sums before the TP all-reduce. Our own code,
modelled on `host/roce.cpp` / `kernels/roce/roce.cu` (verbs setup, bootstrap, proxy and wait patterns copied and adapted;
roce itself is unchanged). Host `host/pexlink.{h,cpp}` (better C), device `kernels/pexlink/pexlink.cu`, test
`tests/pexlink/test_pexlink.cu`, runner `tools/pexlink2.sh`. Written 2026-11-16 (UTC 11-15 23:20-), measured over the
switch (node-10 server, node-11 client, `roceP2p1s0f1`, 10.0.89.x) before the direct cables existed.

## Result (over the switch, 100G-CR2 port, one rail)

| | |
|---|---|
| round trip, 16 B / 16 B | **17.4 us** p50 (p99 18.7) |
| round trip, decode M = 1 (7,296 B request, 14,336 B response) | **22.0 us** server on the GPU (graph), 23.0 host wait + send only, 24.3 host wait + compute kernel |
| round trip, M = 8 / 16 | 37.9 / 53.0 us (GPU server); host server + compute kernel 40.4 / 55.6 |
| one-way bandwidth, 58 MB request / 114 MB response | **12.25 GB/s** both directions (= the link's 98 Gb/s line rate), any piece size >= 256 KiB |
| prefill round trip, 58 MB + 114 MB, server computes, streaming add | **15.4 ms** (both producers write the pinned areas) / 16.8 ms (staged both ways); 17.0 / 18.3 without streaming |
| server: flag seen -> wait_req returns | 0.03 us (poll period 0.5 ns); flag -> response doorbell 6.5 us (host launch of send_res), 3.7 us when the server runs on the GPU (wait_req_dev graph, incl. a compute kernel) |
| failure | server killed: error after 1.6-1.9 ms (bootstrap socket closed); server paused: error after exactly K31_PEX_TIMEOUT_MS; client killed: server's wait_req returns K31_PEX_ERR_DEAD; never a hang |
| correctness | 10,000 mixed round trips 16 B .. 128 MiB (87 GB + 80 GB) bit-exact, server checks every request word; 1,000 graph replays + stream calls, sequence continues; dual rail (two PCIe functions) bit-exact |

## API (host/pexlink.h)

```c
int  k31_pexlink_init(k31_pexlink** out, int role /*K31_PEX_CLIENT|K31_PEX_SERVER*/, const char* dev /*"a" or "a,b"*/,
                      const char* server_ip, int port, size_t req_max, size_t res_max);   // <= 128 MiB each
void k31_pexlink_destroy(k31_pexlink*);
int  k31_pexlink_send_req(k31_pexlink*, const void* src, size_t bytes, cudaStream_t);      // client, one kernel
int  k31_pexlink_recv_add_f32(k31_pexlink*, float* y, size_t n, cudaStream_t);              // client, one kernel
int  k31_pexlink_wait_req(k31_pexlink*, const void** req, size_t* bytes, int timeout_ms);   // server, host
int  k31_pexlink_send_res(k31_pexlink*, const void* src, size_t bytes, cudaStream_t);       // server, one kernel
int  k31_pexlink_wait_req_dev(k31_pexlink*, cudaStream_t);                                   // server, GPU wait kernel
void*           k31_pexlink_send_ptr(k31_pexlink*);       // our pinned outgoing area: src == it skips the copy
const void*     k31_pexlink_recv_ptr(k31_pexlink*);       // the pinned incoming area (server: the request)
const uint32_t* k31_pexlink_req_bytes_dev(k31_pexlink*);  // server: size of the request taken last (for graphs)
int  k31_pexlink_status(k31_pexlink*, char* msg, size_t len);
long k31_pexlink_tune(k31_pexlink*, int what, long value);  uint64_t k31_pexlink_stat(k31_pexlink*, int which);
int  k31_pexlink_trace(k31_pexlink*, uint32_t seq, uint64_t out[4]);   // K31_PEX_TRACE=1
```

Rules: one request outstanding (send_req, then exactly one recv_add for it, then the next send_req; the server answers
each request exactly once, in order: wait_req / wait_req_dev, then send_res). The kernels check the order and poison
the link on a violation (K31_PEX_E_PROTO) instead of corrupting a buffer. Client calls and send_res are stream-ordered,
never synchronize from the host and can be captured (sequence numbers in device memory, graph replays continue them).
src 16-byte aligned (any byte count), y 16-byte aligned (any n; n * 4 must equal the response size, n = 0 = wait only).
Return codes: 0, K31_PEX_ERR_ARG, _CUDA, _DEAD (link failed earlier: nothing launched; message from status), _SIZE
(> req_max / res_max), _INIT, _TIMEOUT (wait_req only: nothing yet, link still usable), _ROLE.

Environment: `K31_PEX_GID` (auto: the RoCE v2 IPv4-mapped entry of each device; "5" or "5,3"), `K31_PEX_TIMEOUT_MS`
(30000: GPU waits of recv_add), `K31_PEX_DEV_WAIT_MS` (0 = wait_req_dev waits until the abort word), `K31_PEX_CPU`
(proxy core; auto = the second highest-index fastest core = X925 core 18, leaving 19 to k31_roce; each further link of
the process one core down; -1 unpinned), `K31_PEX_PIECE` (1 MiB, >= 256 KiB), `K31_PEX_STRIPE_MIN` (two rails: 1 MiB),
`K31_PEX_STREAM_MIN` (4 MiB) and `K31_PEX_CHUNK` (1 MiB) of the streaming recv_add, `K31_PEX_SPIN_US` (2000: wait_req
spins, then sched_yield until 10x, then 20 us naps), `K31_PEX_BLOCKS` (48), `K31_PEX_PDL` (1), `K31_PEX_INLINE` (256),
`K31_PEX_IDLE_MS` (1000: the proxy naps after this much idle time), `K31_PEX_BOOT_MS` (300000; <= 0 forever),
`K31_PEX_TRACE` (0).

## Design

```
 client GPU                       client pinned region           client proxy         wire        server pinned region          server
 send_req kernel: stage src  ---> send area (req)                                                  recv area (req)
   last block: ring[seq%64] = {seq | bytes<<32}  --- polls --->  post on rail 0 (1):  ----RC---->  [bytes][hdr] (early header)
                                                                  bytes, hdr, pieces,             payload pieces
                                                                  flag0 = seq (signaled) ------>  flag line: flag0 = seq
                                                                                                    host wait_req polls flag0
                                                                                                    (or wait_req_dev kernel)
 recv_add kernel <--- flag line: hdr, progress0/1, flag0/1 <--------------------------------  server proxy <- ring <- send_res kernel
   y += res (streamed by chunk for >= 4 MiB)                     recv area (res)  <--RC-------  pieces + progress words + flag
```

- **Regions**: each side has one pinned region (anonymous 2 MiB-aligned THP memory, `cudaHostRegister`ed mapped and
  registered with every rail's PD): control page (doorbell ring 64 x 8 B, error record, abort word, incoming flag line,
  server's consumed counter), incoming payload area (64 KiB-aligned), outgoing payload area. 258 MiB at 128 + 128 MiB.
  On GB10 the device pointer equals the host pointer (printed at init).
- **Doorbell**: one u64 {seq | bytes << 32} at ring[seq % 64], written by the last block of the send kernel with
  `st.release.sys` after its (multi-block: `fence.acq_rel.sys` + counter) staging; the proxy spins on ring[next] and
  takes it when the low half equals next (single-copy atomic, no second word needed). The GPU is at most one ahead.
- **Message on the wire** (one RC QP a rail; RC keeps every write of a QP in order, so a flag / progress word is never
  visible before the bytes it covers): rail 0: payload size word, header word `(seq & 0xff) << 24 | rails << 22 |
  rail-1 offset / 4096` (both first), its payload pieces (`K31_PEX_PIECE`), flag0 = seq (signaled, inline); rail 1 (split
  payloads only): its pieces, flag1 = seq. Responses of >= 1 MiB (`K31_PEX_PROGRESS_MIN`, protocol constant) also carry
  a progress word after every piece but a rail's last: payload bytes of that rail's range that have landed.
- **Incoming flag line** (64 B): [0] flag0, [1] flag1, [2] bytes, [3] header, [4] / [5] progress of rail 0 / 1.
  A message has arrived when flag0 == seq and (header says one rail, or flag1 == seq). Every message rewrites [2..3],
  so until the current header lands the word holds the previous message's: the 8-bit tag tells them apart. Progress
  words are cleared by the client after consuming a response that had them, so they always start at 0.
- **Sequences**: client device state = {last request sent, poison, block counters, last response consumed}; send_req
  takes last + 1 only when last == consumed, recv_add waits for flag == last and marks it consumed (last block). Server:
  the consumed counter lives in pinned memory and is shared by the host wait_req and the GPU wait_req_dev; send_res takes
  seq = consumed only when it is one past the last answer. 0 is never a sequence (wrap skips it).
- **Buffer reuse without credits**: request k + 1 can only be rung after response k was consumed (stream order +
  the check above); response k exists only after the server saw all of request k and its compute (stream order before
  send_res) finished. So when a side writes an area again, the NIC is done reading it and the peer is done with its copy:
  single areas suffice, no CQ wait on the latency path.
- **recv_add**: thread 0 of every block polls (relaxed sys loads, then one acquire fence, then the data with sys loads,
  the pattern of roce). Small responses: wait for the whole message, then a grid-stride add (one block up to 48 KiB, then
  ~1.5 packs a thread, <= 48 blocks; PDL launch). Responses >= `K31_PEX_STREAM_MIN`: chunks of `K31_PEX_CHUNK` in arrival
  order (rail 0, rail 1, rail 0, ...), block b takes chunks b, b + B, ...; a chunk is added once its rail's progress
  covers it (or the rail's flag is in), so the add runs while the response streams in.
- **wait_req** (host): spin on flag0 with acquire loads (`K31_PEX_SPIN_US`), then sched_yield, then 20 us naps; checks
  the link state every 256 polls and every back-off step; publishes the consumed counter (release). wait_req_dev: one
  32-thread block does the same on the GPU and writes the consumed counter and the size (so kernels in a server graph
  can read it).
- **Rails**: dev "a,b" opens both devices (one PD / MR / CQ / QP each, the same region); payloads >= `K31_PEX_STRIPE_MIN`
  are split in two halves (4 KiB-aligned), small ones go on rail 0 only, so decode latency does not depend on rail 1.
  One proxy thread posts both rails (rail 1 first).
- **Proxy**: one thread a link, pinned (auto core 18). Spins on the ring; every 1024 idle spins it drains the CQs (one
  signaled WR a message and rail; SQ depth 2128, a message fills at most half), every 5 ms it polls the bootstrap
  socket, after 1 s idle it naps 50 us between checks.
- **Failures**: GPU waits check %globaltimer (timeout), the abort word and the poison every 64 polls; the first failure
  writes {code, seq, call, waited ms, detail} and poisons the device state, every later kernel returns at once and every
  host call returns K31_PEX_ERR_DEAD with a message from k31_pexlink_status. The proxy turns an error CQE (e.g. retry
  exceeded: the peer is gone, ~0.5 s with timeout 14 / retry 7) or a closed bootstrap socket (the peer process exited /
  was killed / called destroy: detected within ~5 ms) into the abort word, so a waiting GPU stops immediately; a peer that
  is alive but silent (paused, hung) is caught by the timeout. destroy sets the abort word, synchronizes the device,
  stops the proxy, lets the last writes complete (<= 0.5 s), exchanges a goodbye byte (<= 10 s), then tears down.

## Measured (2026-11-16 00:40 JST, node-10 server / node-11 client, roceP2p1s0f1 over the switch, both nodes idle)

Raw log prefixes:
`full2*` (final protocol, the numbers below), `full1*` (first protocol: no streaming, header after the payload),
`dual2*` (two rails, final protocol), `fail2-*` (failure tests, final), `final*` (confirmation run of the delivered
binaries after `make all`: all PASS, same numbers), `build-all-10.log` (whole tree), `smoke*`, `dual1*`, `fail-*`
(earlier versions).
Latency = GPU globaltimer from the start of the send_req kernel to the end of recv_add (client trace), one round trip
at a time, 2,000 a cell after 50 warm-ups, every response checked. Server modes: N = host wait_req + send_res of a
prepared response (no compute), H0 = host wait_req + compute kernel writing the pinned response + send_res without copy,
H1 = compute into device memory + staged send_res, D = the server GPU runs a captured graph (wait_req_dev; compute;
send_res), the host only queues graphs.

| us, p50 (p99) | M = 1 | M = 8 | M = 16 |
|---|---|---|---|
| request / response bytes | 7,296 / 14,336 | 58,368 / 114,688 | 116,736 / 229,376 |
| D (GPU server) | **22.0** (23.0) | **37.9** (45.9) | **53.0** (54.9) |
| N (host, no kernel) | 23.0 (24.2) | 38.9 (40.6) | 53.6 (55.3) |
| H0 (host + kernel) | 24.3 (25.3) | 40.4 (41.5) | 55.6 (56.7) |
| H1 (host + kernel + staged) | 25.1 (26.0) | 42.0 (43.0) | 57.4 (58.5) |
| client parts: send kernel / net + server / recv_add | 1.0 / 19.9 / 1.2 | 2.2 / 33.8 / 2.0 | 2.2 / 48.4 / 2.4 |
| server parts (D): flag seen -> response rung | 3.7 | 4.0 | 4.4 |
| server parts (host): flag seen -> response doorbell at the proxy | 6.5 (N) / 7.7 (H0) | 6.5 / 8.1 | 6.5 / 8.6 |

16 B / 16 B: 17.4 us (send kernel 0.9, net + server 15.7, recv_add 0.8); with the server's host thread backed off
(spin 0: one check a 20 us nap) M = 1 H0 takes 63.1 us (+39 us), so K31_PEX_SPIN_US must cover the gap between requests
(decode: ~0.6 ms a layer; the default 2 ms does). Where a 17.4 us round trip goes: two one-way trips of ~4.5 us each
(GPU -> proxy doorbell ~0.5, post 0.14, RDMA write ~2.4 + wire, NIC -> poller), the server's host launch of send_res
~6.5 us (3 us less with the GPU server), the client's two kernels ~1.7 us. The proxy cannot be removed: GPU stores to
the NIC's doorbell page do not reach it on GB10 (kernels/roce/README.md, `tests/roce/probe_doorbell.cu`).
wait_req itself: flag seen -> return 0.03 us; its poll loop runs at ~0.5 ns a poll, so arrival -> seen is the cache line
transfer of the NIC's write. Outliers: max 33-108 us in 2,000 (OS on the hosts; pin the server's host thread in a
daemon); the D cell at M = 8 had p99 45.9 once.

Bandwidth (medians of 9; wire = flag-to-flag time beyond a 16 B round trip):

| | piece 256 KiB | 1 MiB | 4 MiB | 16 MiB | 128 MiB (one write) |
|---|---|---|---|---|---|
| 58 MB request, wire ms / GB/s | 4.729 / 12.24 | 4.728 / 12.25 | 4.728 / 12.25 | 4.728 / 12.25 | 4.727 / 12.25 |
| 114 MB response, wire ms / GB/s | 9.297 / 12.24 | 9.289 / 12.25 | 9.291 / 12.25 | 9.287 / 12.25 | 10.689 / 10.64 |
| 114 MB response, add after the last byte (streaming) | 0.017 ms | 0.017 | 0.026 | 0.183 | 0.184 |

- The link (100G-CR2 to the switch) runs at line rate with any piece size; one 128 MiB write is slower (10.6 GB/s).
  Staging copy in send_req: 0.573 ms for 58 MB (~200 GB/s of DRAM traffic); zero-copy (producer writes
  `k31_pexlink_send_ptr`): 0.001 ms.
- Streaming recv_add (114 MB, piece 1 MiB): off 10.880 ms round trip (add after arrival 1.572 ms), chunk 256 KiB 9.316
  (0.010), 1 MiB 9.323 (0.017), 4 MiB 9.387 (0.080).
- Prefill-sized round trip (58 MB request, server computes the 114 MB response with a kernel, y += res):

| | streaming off | streaming on |
|---|---|---|
| H1: request staged, server computes into device memory, send_res stages | 18.276 ms | **16.795** |
| H0 + zero-copy request: both producers write the pinned areas | 16.953 | **15.398** |

  Floor = 4.73 + 9.29 = 14.0 ms of wire; the rest is the server's compute kernel (~1.3 ms for 114 MB) and staging.
- Two rails over the switch (`rocep1s0f1,roceP2p1s0f1`: the two PCIe functions of the same 100G-CR2 port): bit-exact,
  same 12.25 GB/s (the port is the limit, as M0 found). On a direct 200G cable each function should carry ~100 Gb/s.

Failure tests (`PEX_FAIL=kill|pause|killcli tools/pexlink2.sh --phases fail`, round trips of 64 KiB / 64 KiB, ~50 us
each, ~135,000 before the strike): docker kill of the server -> the client's recv_add aborts 1.6 / 1.9 ms later (two
runs; "the server (10.0.89.20) closed the link"), later send_req / recv_add return K31_PEX_ERR_DEAD; docker pause of
the server (process frozen, its NIC still acks) -> "recv_add seq 134297 timed out after 5000 ms" with
K31_PEX_TIMEOUT_MS=5000 (exactly 5000.0 ms after the round trip started); docker kill of the client -> the server's
wait_req returns K31_PEX_ERR_DEAD ("the client (10.0.89.21) closed the link").

## Direct links (to do when the cables are in)

- Devices: the unused port is port 0 = `rocep1s0f0` (netdev `enp1s0f0np0`) and `roceP2p1s0f0` (`enP2p1s0f0np0`), two PCIe
  Gen5 x4 functions. Pass them as dev ("rocep1s0f0" or "rocep1s0f0,roceP2p1s0f0"), never hard-coded.
- Addresses: every function used needs an IPv4 address (that creates its RoCE v2 IPv4 GID, found automatically); one /30
  a function and pair (two /30s a pair with two rails). server_ip = the server's address on rail 0's /30 (TCP bootstrap
  over the same cable), or any address the client can reach.
- **MTU**: `enp1s0f0np0` is at 1500 today -> RoCE active MTU 1024. Set the netdevs to 9000 (as the switch port) so the
  path MTU is 4096 (printed at init as "mtu").
- Link speed: check `ethtool enp1s0f0np0` after cabling. At 200G use both functions as two rails for prefill (~24 GB/s
  expected; decode stays on rail 0); at 100G one rail is enough.
- No switch: no PFC / ECN needed. Ports: any free TCP port a pair (the test uses 29900).
- Re-measure with `PEX_SRV=<pex> PEX_CLI=<tp> PEX_DEV=... PEX_IP=... tools/pexlink2.sh`.

## Integration notes

- Client per MoE layer: `send_req(request)` -> own experts -> `recv_add_f32(y_partial, M * 3584)` -> TP all-reduce. Let the
  producer kernels write the request straight into `k31_pexlink_send_ptr` (saves the staging copy: 0.57 ms at 58 MB,
  ~1 us at decode sizes).
- Server: the fastest form is a CUDA graph per layer shape: `wait_req_dev; expert kernels reading k31_pexlink_recv_ptr
  (size *k31_pexlink_req_bytes_dev); send_res(k31_pexlink_send_ptr, ...)` with the compute writing the pinned response
  directly (-3 us against the host wait, -1.5 us against staging). The host form works too (wait_req, launch, send_res).
- The server's kernels read the request with ordinary loads (the test's check kernel does: 10,000+ requests in the same
  pinned addresses, all words correct), so GB10 keeps them coherent with the NIC's writes; recv_add uses sys loads.
- Proxy cores: k31_roce takes 19, the link 18 (a second link in the process 17). Pin the server's host thread elsewhere.

## Open issues

- One request outstanding by design. Overlapping two layers or splitting a prefill chunk into several in-flight
  requests needs a second slot (two areas by sequence parity, as roce's asynchronous operations).
- The server waits for the whole request (58 MB: 4.7 ms on the wire) before computing; requests could carry progress
  words too (a "wait for bytes >= x" call on the server) to start on the first rows.
- Request staging is not pipelined with the wire (0.57 ms at 58 MB); zero-copy producers avoid it.
- Not yet called by the engine (no change to host/comm.cpp / fwd.cpp in this tree).
- Not measured on the direct cables (device names, MTU, link speed and dual-rail bandwidth above are expectations).

## Run

```
tools/pexlink2.sh [--nobuild] [--iters 10000 --graph 1000 --lat 2000 --bw 9 --phases mix,graph,lat,bw]
PEX_FAIL=kill tools/pexlink2.sh --nobuild --phases fail          # also pause (K31_PEX_TIMEOUT_MS=5000), killcli
PEX_DEV=rocep1s0f1,roceP2p1s0f1 tools/pexlink2.sh ...            # two rails
```
Env of the runner: PEX_SRV (10), PEX_CLI (11), PEX_DEV (roceP2p1s0f1), PEX_IP (10.0.89.20), PEX_PORT (29900),
PEX_LOGS; K31_PEX_* go to both sides. Builds on both nodes with tools/kdock.sh (`make build/tests/pexlink/test_pexlink`).
