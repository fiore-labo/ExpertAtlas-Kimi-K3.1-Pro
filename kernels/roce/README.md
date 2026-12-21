# kernels/roce — k31's own RoCE collectives (M7)

Decode / verify collectives (M <= 16 rows) of the TP8 engine over the RoCE link of node-4..11, replacing NCCL for
those sizes. Our own code: TensorFold (b12x-derived) and NCCL were read as references and TensorFold was *run* for the
comparison below (`tests/roce/bench_tf.cu`, their unmodified sources from a copy outside the tree); nothing of theirs
is in k31. Host code `host/roce.{h,cpp}` (better C: structs + free functions, pthreads, no classes / templates /
lambdas / exceptions), device code `kernels/roce/roce.cu` (CUDA C, sm_121a), tests `tests/roce/`, launcher
`tools/roce8.sh`.

## Result (2026-11-13, 8 ranks)

| M = 1, us an op (graph) | ours | NCCL Simple | NCCL default | TensorFold |
|---|---|---|---|---|
| all-reduce fp32 [1,7168] (28 KB) | **23.1** (f32->bf16 out / residual: **21.5-21.7**) | 137 | 111 | 32.2 (two-shot) |
| all-reduce fp32 [1,3584] (14 KB) | **19.3** | 127 | 102 | 25.3 (one-shot) |
| all-gather fp32 [1,112] router, column layout | **8.7** | 72 | 50 | 14.5 (no reorder) |
| all-gather bf16 [1,448] latent, column layout | **9.3** | 73 | 54 | 14.8 (no reorder) |
| all-gather bf16 [1,896] latent-up, column layout | **9.9** | 75 | 57 | 15.2 (no reorder) |
| all-gather 4 B argmax | **8.1** | 72 | 42 | 13.8 (16 B min) |

**Stage 2b (merged collectives, same day):** a MoE layer needs 4 collectives instead of 6 and 3 epilogue kernels
fewer, every result bit-equal to today's sequence:

| collectives of one MoE layer, us (graph) | M = 1 | M = 2 | M = 4 | M = 8 | M = 16 |
|---|---|---|---|---|---|
| merged: AR attention + residual, front AG (router + latent), AR routed + shared, AG latent-up + residual | **66.8** | **83.2** | **114.9** | **167.2** | **260.8** |
| today (stage 1 calls as integrated): 6 collectives + add / cast / residual kernels | 93.4 | 116.8 | 152.3 | 226.8 | 347.1 |

Per decode token at M = 1, back-to-back in a graph: 92 MoE layers + layer 0 + embed + argmax = **~6.2 ms** merged
against ~8.7 ms for today's calls (and ~55 ms for NCCL Simple). The engine measured ~14 ms of collective time a token
with the stage 1 calls (rank skew and launch gaps on top of the back-to-back cost), so expect roughly a third less
there too; that figure is an estimate until the main session integrates the calls.

**Stage 2c (L2 prefetch hints, same day):** a collective that is told which weights the next kernels read
(`k31_roce_prefetch`) requests them from its idle threads during its wait; the kernels that follow are 10-17 us
faster at M = 1 and 10-25 us at M = 4..16, measured on the engine's sequences with real EXL3-5 slices (section "L2
prefetch hints during the waits"). Not yet called by the engine.

Target check: every all-gather is at or under ~10 us at M = 1 (8.1-9.9 us; merged front all-gather 10.1, latent-up +
residual 10.9); the all-reduces are **not** (19-23 us; two buffers in one: 25.4). The floor for a bandwidth-optimal
all-reduce of 28 KB over this 100G-CR2 link is two dependent exchanges of 7/8 x 28 KB each: 2 x (2.4 us one-way RDMA
latency, M0 perftest + 2.0 us wire at 12.25 GB/s) = 8.8 us before any GPU <-> CPU hop or kernel boundary; the measured
breakdown (below) accounts for the rest. One-shot (7 x 28 KB out a node = 16.4 us wire) is slower above ~10 KB.

## API (host/roce.h)

```c
int  k31_roce_init(k31_roce** out, int rank, int world, const char* master_ip, int port, size_t max_bytes_per_rank);
void k31_roce_destroy(k31_roce* c);                       // bounded barrier (10 s), then teardown; stream drained first
int  k31_roce_allreduce_f32(k31_roce*, float* buf, size_t n, cudaStream_t);        // in place, rank order 0..W-1
int  k31_roce_allreduce_bf16(k31_roce*, void* buf, size_t n, cudaStream_t);        // fp32 sum, one rounding
int  k31_roce_allreduce_f32_bf16(k31_roce*, float* buf, void* out_bf16, size_t n, cudaStream_t);  // out = bf16(sum)
int  k31_roce_allgather(k31_roce*, const void* local, void* out, size_t bytes_per_rank, cudaStream_t); // [W][bytes]
int  k31_roce_allgather_cols(k31_roce*, const void* local, void* out, size_t rows, size_t row_bytes, cudaStream_t);
                                                          // out[row][W][row_bytes] = ag + hk_gather_cols in one kernel
// stage 2b: merged collectives and epilogues (a MoE layer: 4 collectives instead of 6, 3 kernels fewer)
int  k31_roce_allreduce_f32_res(k31_roce*, float* buf, void* prefix, size_t n, int mode, cudaStream_t);
                                                          // K31_ROCE_ADD: prefix = bf16(prefix + bf16(sum)); K31_ROCE_SET: bf16(sum)
int  k31_roce_allreduce2_f32_bf16(k31_roce*, float* a, size_t na, void* a_out, float* b, size_t nb, void* b_out, cudaStream_t);
                                                          // two partial-sum buffers, ONE collective, bf16 outputs
int  k31_roce_allgather_cols2(k31_roce*, const void* a_local, void* a_out, size_t a_row_bytes, const void* b_local, void* b_out,
                              const uint32_t* b_row_bytes /*[W]*/, size_t rows, cudaStream_t);
                                                          // A -> a_out[row][W][a_row_bytes]; B (per-rank widths) -> b_out[row][rank order]
int  k31_roce_allgather_cols_res(k31_roce*, const void* local, void* up_out /*or 0*/, size_t rows, size_t row_bytes,
                                 const void* sh, void* prefix, cudaStream_t);
                                                          // column all-gather + prefix = bf16(prefix + bf16(up + sh))
// stage 2c: L2 prefetch hints for what runs right after the NEXT collective on c (consumed by it; section below)
int  k31_roce_prefetch(k31_roce*, const k31_pf_region* regions, int n);   // n <= 8 device ranges, in read order
int  k31_roce_status(k31_roce*, char* msg, size_t len);   // 0, or K31_ROCE_ERR_DEAD + "... waiting for rank(s) 7"
int  k31_roce_barrier(k31_roce*);                         // host barrier over the bootstrap links
int  k31_roce_host_allgather(k31_roce*, const void*, void*, size_t);   // tests
long k31_roce_tune(k31_roce*, int what, long value);      // one-shot threshold / max blocks (sweeps)
```

Return codes: 0, K31_ROCE_ERR_ARG (alignment / size rules), K31_ROCE_ERR_SIZE (> max_bytes_per_rank: use NCCL),
K31_ROCE_ERR_DEAD (an earlier collective failed: nothing is launched), K31_ROCE_ERR_CUDA. Rules: all-reduce payload
(n x elem size) a multiple of 16 bytes and 16-byte aligned (f32_bf16: out 8-byte aligned, must not alias buf; buf is
left unchanged); all-gather row_bytes a multiple of 4 (16-byte rows and pointers take the vector path); every rank
issues the same sequence of collectives on one stream at a time (a single sequence counter, like one NCCL comm).
Stage 2b calls: all row sizes multiples of 16 bytes, every pointer 16-byte aligned (prefix of `_res`: 8), outputs
never alias inputs, inputs are left unchanged, the `b_row_bytes` table identical on every rank, and max_bytes_per_rank
must cover the whole payload of a rank (allreduce2: (na + nb) x 4; cols2: rows x (a_row_bytes + its b_row_bytes)).
Stream-ordered, never synchronizes from the host, capturable into a CUDA graph (verified: graph replays of every op).

Environment: `K31_ROCE_DEV` (rocep1s0f1), `K31_ROCE_GID` (auto: the RoCE v2 IPv4-mapped GID; 3 on node-4..7, 5 on
node-8..11), `K31_ROCE_TIMEOUT_MS` (30000), `K31_ROCE_CPU` (proxy core; default the highest-index fastest core =
X925 core 19, each further communicator of the process one core down; -1 unpinned), `K31_ROCE_PDL` (1: launch with programmatic stream serialization), `K31_ROCE_ONESHOT_MAX`
(8192 bytes), `K31_ROCE_BLOCKS` (16), `K31_ROCE_INLINE` (inline bytes asked of the QP: 1024, stepped down to what the
device grants = 800), `K31_ROCE_INLINE_MAX` (2400: broadcast payloads up to this many bytes go as inline
pieces), `K31_ROCE_PF` (1; 0 = ignore every prefetch hint), `K31_ROCE_PF_BYTES` (8 MiB: hint bytes a collective),
`K31_ROCE_PF_CHUNK` (4096 bytes a prefetch instruction), `K31_ROCE_PF_THREADS` (32), `K31_ROCE_IDLE_MS` (1000: the
proxy naps after this much idle time), `K31_ROCE_PROXIES` (1), `K31_ROCE_TRACE` (0; 1 = latency breakdown, test only),
`K31_ROCE_VERBOSE`. `K31_ROCE_PDL=3` also releases the collective's PDL dependents right after its first doorbell
(measured below; off by default).

## Design

```
 GPU kernel (one per collective)            pinned host region (one MR)                 proxy thread (CPU)
 ---------------------------------          ------------------------------              -------------------------
 load input, read epoch (seq = e+1)          ring[16] doorbell descriptors  <-- polls -- spin on ring[next]
 stage into send[seq&1]          ---------> send[2][slot]                                post per peer (rank+1,..):
 last block: release-store descriptor -----> ring[seq % 16] = {seq|nbytes, seq|kind|chunk}   RDMA WRITE payload
 warp 0 polls flag[seq&1][peer] <--- NIC --- flag[2][W] (one 64 B line a slot)               RDMA WRITE 4 B seq (inline)
 reduce / copy from recv[peer][seq&1] <-NIC- recv[W][2][slot]                            CQ: 1 signaled WR in 32
 last block: epoch = seq (device memory)     err record, abort word                      errors -> abort word
```

- **One RC QP a peer** on rocep1s0f1 (port 1, MTU 4096, timeout 14 / retry 7: a dead peer fails a write in ~0.5 s).
  Region = 8 KiB control + recv[W][2][slot] + send[2][slot], slot = max_bytes_per_rank rounded to 4 KiB (8 MiB region for
  458,752 B), anonymous 2 MiB-aligned THP memory registered with both CUDA (cudaHostRegisterMapped) and the NIC.
- **Doorbell descriptor** = two u64 words, each with seq in its low half (single-copy atomic): a = seq | nbytes << 32,
  b = seq | (kind << 24 | chunk / 16) << 32, kind 1 = BCAST (send[slot][0, nbytes) to every peer), 2 = SCATTER (peer p
  gets [p x chunk, min(nbytes, (p+1) x chunk))). The GPU's `st.release.sys` of a orders the staged data before it; the
  proxy takes a descriptor once both words show `next`, so no second fence is needed. The proxy consumes descriptors
  strictly in order from a ring of 16 (the GPU can be at most 2 ahead), so no doorbell can be missed.
- **Per peer and op**: payload RDMA write (inline when <= 800 B, the device limit) chained with a 4-byte inline RDMA
  write of seq to the peer's flag[seq&1][me]; RC ordering on one QP makes the flag visible after the payload. Peers
  are posted in the order rank+1, rank+2, ... (no all-to-rank-0 first burst).
- **Wait**: lanes 0..W-1 of warp 0 poll their peer's u32 in the slot's 64-byte flag line with `ld.relaxed.sys`
  (`__all_sync` until every peer shows seq), then one `fence.acq_rel.sys`; data is read with `ld.relaxed.sys` (never a
  stale L1 line). Every 64 polls lane 0 checks the wall clock (%globaltimer) against K31_ROCE_TIMEOUT_MS and the
  proxy's abort word.
- **Slots and safety**: op seq uses slot seq & 1 for send and recv. A rank rings seq + 1 only after it finished
  reading every seq slot (two-shot: phase 2 is rung after the phase-1 reduce), and every op exchanges a message
  between every pair of ranks, so when a rank completes seq + 1 every peer has received its seq message: the NIC is
  done with send[seq&1] and the peers are done with their recv[me][seq&1] before seq + 2 reuses them. Two slots
  suffice; no credits, no host round trip.
- **Sequence in device memory** (epoch = last completed seq; the last block to finish publishes it, so every block
  of the next kernel reads the same value): CUDA graph replays continue the sequence; nothing on the host changes
  per op. Block counters for "last block rings / publishes" are reset by the last block (any grid size per op).
- **Algorithms**: one-shot all-reduce (everyone sends all, everyone sums all) up to K31_ROCE_ONESHOT_MAX = 8 KiB;
  above, two-shot in **one kernel**: chunk k (16-byte packs, ceil(P/W) a rank) goes to rank k (SCATTER, seq), rank k
  sums it in rank order and broadcasts the sum (BCAST, seq + 1), then everyone copies the other chunks in. Every element
  is summed exactly once, by its owner, in rank order 0..W-1 with `__fadd_rn`: bit-identical on all ranks and run to
  run. The f32->bf16 variant rounds the owner's fp32 sum once and broadcasts bf16 (half the phase-2 bytes; M = 16
  [16,7168]: 85 us instead of 104). All-gather: BCAST of the local bytes, then rank-major or column-interleaved copy.
- **Merged collectives (stage 2b)**: the all-reduce kernel takes one payload made of up to two buffers (pack i of the
  payload = pack i of buffer 0, then buffer 1), so chunking, scatter and broadcast are unchanged and two reductions cost
  two exchanges instead of four. With bf16 output each buffer has an epilogue mode applied where the sum is written
  (the owner's chunk in the reduce step, the other chunks in the copy-in step): SET `out = bf16(sum)` or ADD
  `out = bf16(out + bf16(sum))`, the residual add. The two-segment all-gather sends [A rows][B rows] as one payload
  (B's width may differ per rank: a table of pack offsets in the kernel arguments), writes A column-interleaved and B
  contiguous in rank order, and can apply the MoE residual `prefix = bf16(prefix + bf16(b + sh))` in its copy-out.
- **Kernel prologue and loops**: `griddepcontrol.wait` first (PDL launch removes the ~2.4 us stream-launch gap), each
  thread loads its first input pack before it reads the epoch (two DRAM latencies in parallel). Every copy loop
  (stage, copy-in, copy-out with epilogue) loads 4 packs before it stores any, so their DRAM / L2 latencies overlap.
  512 threads; one block while a thread has at most 6 packs (no inter-block counters and fences on the doorbell path:
  -1.2 to -1.9 us at 14-28 KB), else about 1.5 packs a thread up to 16 blocks (all co-resident: 48 SMs).
- **Inline pieces**: the device grants 800 inline bytes a work request. A broadcast payload up to
  K31_ROCE_INLINE_MAX bytes (the same bytes to all 7 peers: the proxy reads the pinned slot once) is posted as several
  inline RDMA writes + the flag, so the NIC fetches no payload: -0.9 to -1.3 us an exchange up to ~1.8 KB
  (front all-gather 11.3 -> 10.0 us, latent-up + residual 11.7 -> 10.3, all-reduce + residual 22.3 -> 21.4), neutral at
  2.7 KB and above. Inlining the scatter payloads (7 different chunks: 25 KB of cold reads by the proxy) gains nothing.
- **Failure handling**: a wait that times out (or is aborted) records {code, seq, missing-rank mask, op/phase, waited
  ms, rank} in the pinned error record and poisons the device state, so the kernel returns and every later kernel
  returns at once; the proxy prints e.g. `k31_roce rank 0: all-reduce two-shot phase 1 seq 5 timed out after 2000 ms on
  rank 0 waiting for rank(s) 7`; every later host call returns K31_ROCE_ERR_DEAD without launching. An RDMA error CQE
  (dead peer) names the peer (found by QP number), sets the abort word for the GPU and fails the communicator the same
  way. Bootstrap waits (TCP, rank 0 hub) print the missing ranks every 30 s and give up after 300 s.

## Measured (us an op, max over the 8 ranks; stream = 2000 back-to-back launches, graph = 100 ops captured, replayed)

`test_roce` + `bench_tf` across 8 GB10 ranks (all 8 nodes clear before, during and after the run;
every cell is the median of 3 passes over the
whole table, 1000 launches a pass. The run of 22:50 (`logs/ab_F_simple`, 2000 launches, two short single-node test
containers of other sessions on node-5 / node-6 during it) agrees within ~1 us. NCCL default: the stage 1 run at
21:23 JST on an idle fleet (unchanged since). TF (TensorFold): the better of its one-shot / two-shot and of its two
runs (21:13 and 23:01 JST, both on a clear fleet), cell by cell. The two TF runs agree within 0.5 us in most cells and
within 2.5 us at M = 16, with one outlier in the first run (AR [2,3584] in a graph: 39.9, second run 32.6).

| op | M | bytes | ours | ours-g | NCCL Simple | -g | NCCL default | -g | TF | TF-g |
|---|---|---|---|---|---|---|---|---|---|---|
| AR f32 [M,7168] | 1 | 28672 | 24.6 | 23.1 | 130.4 | 137.5 | 102.1 | 111.3 | 36.6 | 32.2 |
|  | 2 | 57344 | 31.6 | 31.4 | 141.8 | 144.4 | 113.3 | 124.8 | 43.4 | 39.1 |
|  | 4 | 114688 | 41.3 | 41.4 | 155.1 | 163.6 | 114.1 | 121.5 | 60.1 | 56.2 |
|  | 16 | 458752 | 103.8 | 104.1 | 188.3 | 196.2 | 171.3 | 185.4 | 125.3 | 123.2 |
| AR f32->bf16 [M,7168] | 1 | 28672 | 21.7 | 21.5 | 128.6 | 137.1 | 99.5 | 111.3 |  |  |
|  | 2 | 57344 | 27.9 | 27.9 | 135.2 | 143.6 | 112.7 | 124.4 |  |  |
|  | 4 | 114688 | 36.1 | 36.2 | 154.7 | 161.9 | 111.1 | 121.5 |  |  |
|  | 16 | 458752 | 85.8 | 85.4 | 187.7 | 196.3 | 177.0 | 178.6 |  |  |
| AR f32 [M,3584] | 1 | 14336 | 19.3 | 19.3 | 119.3 | 127.2 | 91.7 | 101.9 | 27.4 | 25.3 |
|  | 2 | 28672 | 23.0 | 23.2 | 128.8 | 136.6 | 99.5 | 110.5 | 36.6 | 32.6 |
|  | 4 | 57344 | 31.2 | 31.2 | 135.2 | 143.0 | 121.6 | 124.4 | 43.4 | 39.0 |
|  | 16 | 229376 | 67.4 | 67.0 | 166.3 | 173.8 | 132.5 | 144.4 | 88.7 | 85.0 |
| AR f32->bf16 [M,3584] | 1 | 14336 | 18.9 | 18.7 | 119.0 | 129.3 | 91.8 | 99.6 |  |  |
|  | 2 | 28672 | 21.6 | 21.8 | 128.7 | 136.8 | 100.2 | 113.5 |  |  |
|  | 4 | 57344 | 27.9 | 27.8 | 135.4 | 143.0 | 113.0 | 122.2 |  |  |
|  | 16 | 229376 | 54.2 | 54.1 | 165.7 | 173.8 | 132.0 | 141.7 |  |  |
| AR bf16 [M,7168] (embed) | 1 | 14336 | 19.2 | 19.4 | 118.6 | 128.2 | 91.8 | 100.2 |  |  |
|  | 2 | 28672 | 23.2 | 23.1 | 128.2 | 135.8 | 99.4 | 108.2 |  |  |
|  | 4 | 57344 | 31.3 | 32.7 | 135.2 | 143.0 | 112.9 | 122.5 |  |  |
|  | 16 | 229376 | 67.7 | 67.1 | 168.1 | 172.3 | 136.3 | 141.8 |  |  |
| AG f32 [M,112] router, cols | 1 | 448 | 8.9 | 8.7 | 64.3 | 72.5 | 40.6 | 49.7 | 16.8 | 14.5 |
|  | 2 | 896 | 9.3 | 9.3 | 65.5 | 73.5 | 45.4 | 53.9 | 17.2 | 14.6 |
|  | 4 | 1792 | 10.0 | 10.3 | 67.3 | 75.2 | 49.1 | 57.9 | 17.7 | 15.2 |
|  | 16 | 7168 | 16.2 | 16.4 | 74.0 | 81.7 | 61.1 | 70.6 | 22.3 | 20.4 |
| AG bf16 [M,448] latent, cols | 1 | 896 | 9.3 | 9.3 | 65.5 | 72.6 | 45.3 | 54.2 | 17.0 | 14.8 |
|  | 2 | 1792 | 10.0 | 10.0 | 67.2 | 75.7 | 49.1 | 57.8 | 17.8 | 15.2 |
|  | 4 | 3584 | 11.9 | 11.9 | 70.9 | 80.2 | 53.8 | 62.1 | 19.3 | 17.1 |
|  | 16 | 14336 | 21.6 | 21.6 | 84.2 | 93.7 | 60.2 | 69.6 | 31.6 | 29.7 |
| AG bf16 [M,896] latent-up, cols | 1 | 1792 | 10.1 | 9.9 | 67.4 | 75.4 | 49.1 | 56.8 | 17.6 | 15.2 |
|  | 2 | 3584 | 11.9 | 11.9 | 70.9 | 78.9 | 53.6 | 62.1 | 19.3 | 17.1 |
|  | 4 | 7168 | 16.2 | 16.1 | 80.8 | 86.1 | 61.2 | 70.1 | 22.4 | 20.4 |
|  | 16 | 28672 | 34.4 | 34.1 | 90.9 | 98.9 | 71.6 | 80.2 | 46.2 | 44.0 |
| AG argmax 4 B | 1 | 4 | 8.3 | 8.1 | 63.2 | 71.9 | 35.6 | 42.3 | 16.5 | 13.8 |
|  | 2 | 8 | 8.4 | 8.2 | 62.5 | 70.2 | 35.6 | 42.6 |  |  |
|  | 4 | 16 | 8.4 | 8.3 | 61.9 | 70.0 | 35.7 | 42.1 |  |  |
|  | 16 | 64 | 8.5 | 8.5 | 63.5 | 71.1 | 37.5 | 45.1 |  |  |

NCCL: 2.30.7, NCCL_ALGO=Ring, 4 channels, one HCA (the engine's settings; Tree is never used). The column all-gather
rows of NCCL / TF are their plain all-gather without the reorder kernel the engine adds (hk_gather_cols), so they
flatter NCCL / TF. Rank-major AG [M,896] (ours) = the column numbers +-0.4 us. Against stage 1 (same calls, no engine
change): AR [1,7168] 24.7 -> 23.1, AR [1,3584] 21.2 -> 19.3, AG latent 9.8 -> 9.3, latent-up 10.6 -> 9.9 us (one block
for small payloads, loads-first copy loops, 800-byte inline + inline pieces).

**Merged collectives vs today's separate ones** (stage 2b; "today" = the stage 1 calls the engine makes now plus the
epilogue kernel that follows them, stand-ins with the same arithmetic and grids as k31_add_bf16_f32 / hk_f32_to_bf16 /
hk_moe_residual; "MoE layer" = the four / six collectives of one layer back to back):

| us an op (stream / graph) | M = 1 | M = 2 | M = 4 | M = 8 | M = 16 |
|---|---|---|---|---|---|
| front AG router+latent, merged (even) | **10.1 / 10.1** | **11.7 / 11.7** | **15.4 / 15.4** | **21.9 / 21.9** | **29.1 / 29.1** |
| front AG router+latent, merged (512/384) | **10.1 / 10.3** | **11.7 / 11.8** | **15.4 / 15.5** | **22.1 / 22.0** | **29.4 / 29.3** |
| &nbsp;&nbsp;today: 2 column AGs | 17.7 / 17.3 | 18.9 / 18.6 | 21.7 / 21.6 | 27.6 / 27.7 | 37.2 / 38.0 |
| AR routed+shared -> bf16, merged | **25.4 / 25.4** | **31.9 / 32.0** | **45.8 / 45.8** | **70.1 / 70.7** | **112.8 / 112.6** |
| &nbsp;&nbsp;today: AR + cast kernel + AR | 44.9 / 42.5 | 56.9 / 55.6 | 75.0 / 73.3 | 111.0 / 108.8 | 173.0 / 170.7 |
| AR attention + residual, merged | **21.7 / 21.7** | **28.0 / 28.0** | **36.2 / 36.0** | **54.2 / 54.4** | **85.0 / 85.4** |
| &nbsp;&nbsp;today: AR + add kernel | 26.6 / 24.5 | 34.7 / 32.7 | 45.0 / 43.0 | 70.5 / 68.9 | 107.0 / 105.5 |
| AG latent-up + MoE residual, merged | **10.7 / 10.9** | **13.2 / 13.0** | **18.6 / 18.6** | **22.7 / 22.5** | **34.9 / 34.6** |
| &nbsp;&nbsp;today: AG + residual kernel | 13.9 / 11.5 | 15.5 / 13.4 | 19.8 / 17.8 | 25.4 / 23.5 | 38.2 / 37.1 |
| MoE layer: 4 merged collectives | **66.5 / 66.8** | **83.7 / 83.2** | **117.5 / 114.9** | **167.6 / 167.2** | **260.7 / 260.8** |
| &nbsp;&nbsp;today: 6 collectives + 3 kernels | 101.0 / 93.4 | 124.2 / 116.8 | 159.8 / 152.3 | 233.6 / 226.8 | 354.2 / 347.1 |

The merged calls win in every cell but one: the latent-up all-gather with the residual at M = 4 in a graph (18.6 vs
17.8 us). That op gains the least (0.4-2.5 us in a graph, 1-3 us stream-launched: it only saves the residual kernel);
the front all-gather saves 6-9 us, the attention all-reduce 3-20 us, the two-buffer all-reduce 17-58 us. The
512/384 split costs nothing over the even split.

**Stress** (same run): 285,000 stream-launched calls (15,000 steps of a 19-op mix: the stage 1 ops plus every merged op at
M = 1 and at verify sizes 2..16; every input regenerated on the GPU every step, every output checked bit-exact on the
GPU), then 285,000 calls as 1,875 replays of a 152-op graph (seed in device memory): 0 mismatches. Runs next to
another job on the GPUs (k31-run): all correct, but ~5 ms an op (GPU time-slicing between processes; and see the
proxy-core note under Limitations).

**Sweep** one-shot vs two-shot (run of 22:50; fp32, stream-launched, max blocks 1 / 16; us): 256 B 8.7 / 15.8; 4 KiB 12.1 / 16.9;
8 KiB 16.0 / 17.5; 14 KiB 21.7 / 19.1; 28 KiB 37.0 / 23.0; 448 KiB 361-299 / 126-103. Crossover ~10 KiB (threshold
8 KiB). One block is best up to ~28 KiB (two-shot 28 KiB: 23.0 with the policy's single block; before, with 4 blocks:
24.2), 16 blocks at 448 KiB (103 vs 126 with one).

**Where the time goes** (K31_ROCE_TRACE=1, in a graph, p50, rank 0; all-reduce [1,7168] with the residual epilogue):
phase 1 doorbell -> all 7 scatter flags seen by the GPU 9.5 us, reduce + stage + phase-2 doorbell 1.4 us, phase 2
doorbell -> flags 8.2 us (traced before the inline pieces, which took the op from 22.3 to 21.4 us), copy-in with the epilogue + kernel boundary + next kernel's load,
stage and doorbell 2.8 us: 17.7 of the 21.9 us are the two exchanges, 4.2 us is everything on the GPU. An exchange
with a 4-byte inline payload takes 5.6 us (proxy posting to 7 peers 0.7-0.9 us, our post -> last peer's flag 3.4 us =
one-way RDMA ~2.4 us + peer skew / post order, the two GPU <-> CPU hops 1.3 us together); a payload the NIC has to
fetch adds 1.1-1.6 us on top of its wire time (1.3 KB all-gather: 7.9 us), which is what the 800-byte inline limit
and the inline pieces remove for broadcasts up to ~1.8 KB. At M = 16 an exchange of 7 x 57 KB takes 44-46 us for 33 us
of wire time.

Things measured that did **not** help: 2 or 4 proxy threads (<= 0.3 us; knob kept), splitting payload and flag posts
so each is BlueFlame-eligible (0; removed), MLX5_POST_SEND_PREFER_BF=1 (0), inline pieces for payloads of 2.7 KB and
more (0) or for the scatter phase (0: 25 KB of cold reads by the proxy), more than 16 blocks.

## vs TensorFold (measured on the same fleet, same day, same methodology)

TensorFold's RoCE collectives (`zig/kernels/cuda/glm53/roce.cu` + `zig/native/roce_proxy.c`, b12x-derived) run
unmodified by `tests/roce/bench_tf.cu` with their launch policy (512 threads, power-of-two grids of <= 8 blocks with a
counter class each), their proxy pinned to the same X925 core as ours, one stripe (one HCA). Ours (stage 2b numbers, in a
graph) is **1.25-1.7x faster for the all-gathers** (M = 1: router 8.7 vs 14.5 us, latent 9.3 vs 14.8, latent-up 9.9 vs
15.2) even though ours also does the column reorder, **1.25-1.4x for the all-reduces at M = 1..4** (M = 1: 23.1 vs
32.2 and 19.3 vs 25.3 us) and **1.2-1.3x at M = 16** (104 vs 123 us; 1.44x with bf16 out: 85). (The stage 1 text
said up to 1.65x for the all-reduces: that upper end came from the outlier TF cell named above.) The merged collectives
have no counterpart there (their engine issues the separate ones). What we learned from them (kept): pinned host
region + CPU proxy, per-peer payload + seq flag on one RC QP, seq parity slots, device-memory epoch published by the
last block (graph replays), rank-order summation, a poison state. What we do differently:

- **Two-shot in one kernel** (theirs: a reduce-scatter kernel + an all-gather kernel and a `mid` buffer); our own
  chunk is never staged; optional bf16 phase 2.
- **Doorbell**: two seq-tagged u64 words, one release store, a 16-entry ring consumed in order (theirs: nbytes and
  seq words with two `fence.sc.sys` in the last block, a single seq word plus per-slot byte counts and missed-doorbell
  catch-up).
- **Proxy**: 1 signaled WR in 32 and CQ drains while idle (theirs: every flag WR signaled, CQ drained after every op);
  rotated peer order rank+1.. (theirs: 0..W-1 on every rank).
- **Wait**: relaxed sys polls of one 64-byte line holding all peers' flags of a slot + one fence (theirs: an
  `ld.acquire.sys` per poll of 128-byte-strided flags); wall-clock timeout + host abort word (theirs: a poll count).
- **Prologue**: PDL launch and input load overlapped with the epoch read (theirs: neither).
- **Errors**: missing-rank mask + seq + op/phase + waited ms, printed by the proxy, fail-fast host API, bounded
  destroy barrier (theirs: one missing peer + HCA in the ctrl block, checked by the engine).
- **Shapes**: 4-byte all-gather units (argmax), f32->bf16 all-reduce (theirs: multiples of 16 bytes).
- **Merged collectives and epilogues** (stage 2b): two buffers in one all-reduce, two segments (one with per-rank
  widths) in one all-gather, bf16 / residual / MoE-residual written by the collective's output phase (theirs: one
  buffer a collective, epilogues are separate kernels).
- **Small payloads**: 800-byte inline writes and inline pieces for broadcasts, loads-first copy loops, one block
  below ~49 KB of work (theirs: 16 inline bytes = the flag only, one pack at a time, power-of-two grids from 1024 packs).

Theirs has what ours does not need here: striping over several HCAs (no gain on the 100G-CR2 wiring, M0), a ring-of-4
relay mode, an L2 prefetch of the next kernels' weights during the wait (an engine-level idea worth adopting later),
and idle park.

## L2 prefetch hints during the waits (stage 2c)

**Result: the gain is real.** A weight-streaming kernel that follows a collective is 10-17 us faster at M = 1 (10-25 us
at M = 4..16) when the collective is told which weights come next; four such places a MoE layer add up to
**42-53 us a layer at M = 1** in the pair measurements below (92 layers: ~4-5 ms a token if it carries over one to one;
that last step is an estimate, the engine has not been run with hints).

**Mechanism.** `k31_roce_prefetch(c, regions, n)` attaches up to 8 device ranges to the next collective on `c` (also
inside a graph capture: the hints become part of that kernel node's arguments). During each wait of that kernel, 32
threads of block 0 outside the polling warp issue `cp.async.bulk.prefetch.L2` (TMA engine, fire and forget) over the
ranges, 4096 bytes an instruction, front to back in list order (thread j takes chunks j, j + 32, ...; the position is
kept across the two waits of a two-shot), and stop the moment the polling warp has seen every flag. The polling warp
itself is untouched; nothing is prefetched outside a wait; hints change no result (stress: every second op carried
hints, 0 mismatches). The total a collective requests is capped at K31_ROCE_PF_BYTES (8 MiB).

**Measured** (`tests/roce/bench_pf.cu`, `K31_ROCE_BIN=bench_pf tools/roce8.sh`; 8 ranks, each with its own real
EXL3-5 slices of 12 layers (467 MB) and the engine's kernels; every pair in a CUDA graph, the weight sets rotating so
each weight byte is L2-cold when its set comes back; max over ranks, median of 3 passes; all 8 nodes clear, 23:54 JST;
a second run at 23:56 in brackets: clear at its start, one test container of another session on node-5 by its end). Between the collective and the weight-streaming kernels the engine runs a small kernel
(k31_attn_res_norm / k31_rmsnorm / k31_router_topk); a k31_rmsnorm stands in for it. us a pair:

| pair (collective -> norm -> kernels) | M | collective alone | kernels alone, cold / from L2 | pair | pair + hints (2 / 4 / 8 MiB cap) | gain |
|---|---|---|---|---|---|---|
| E1 AR attention + residual -> router logits (1.6 MB bf16) + latent-down (EXL3-5) | 1 | 21.8 | 27.4 / 19.3 | 59.2 | 50.1 / 47.7 / 46.9 | **12.3** [12.3] |
| | 4 | 38.8 | 32.0 / 23.9 | 81.4 | 67.3 / 64.7 / 64.9 | **16.8** [17.4] |
| | 16 | 89.7 | 48.3 / 39.7 | 143.3 | 132.2 / 129.1 / 130.2 | **14.2** [13.2] |
| E2 front AG -> shared gate/up + SiTU (2 x 3.4 MB) | 1 | 10.6 | 35.2 / 20.3 | 60.4 | 48.9 / 46.9 / 47.9 | **13.5** [12.0] |
| | 4 | 16.5 | 36.5 / 23.6 | 66.8 | 55.7 / 54.7 / 54.1 | **12.8** [16.4] |
| | 16 | 30.9 | 46.1 / 34.5 | 88.6 | 75.2 / 74.5 / 72.8 | **15.8** [18.3] |
| E3 AR routed + shared -> latent-up (2.0 MB) | 1 | 26.1 | 14.8 / 11.6 | 52.6 | 43.6 / 41.7 / 41.1 | **11.5** [11.4] |
| | 4 | 49.0 | 15.2 / 13.1 | 75.3 | 62.7 / 62.0 / 61.8 | **13.5** [13.7] |
| | 16 | 116.4 | 23.7 / 20.3 | 147.7 | 135.6 / 135.8 / 135.7 | **12.1** [11.5] |
| E4 AG latent-up + residual -> KDA q/k/v/g of the next layer (4 x 6.9 MB) | 1 | 11.1 | 128.6 / 99.1 | 157.9 | 147.1 / 148.3 / 146.4 | **11.5** [16.8] |
| | 4 | 19.0 | 136.6 / 110.1 | 173.0 | 158.1 / 155.3 / 155.8 | **17.7** [20.8] |
| | 16 | 36.2 | 172.2 / 149.1 | 226.5 | 214.9 / 207.8 / 203.6 | **23.0** [24.3] |

- A third run, from the delivered tree at 00:01 JST (all 8 nodes clear before, during and after; `logs-stage2c/pfreal5`):
  gains at M = 1 / 4 / 16: E1 13.0 / 16.0 / 13.6, E2 13.0 / 16.7 / 17.6, E3 9.8 / 10.1 / 12.3, E4 13.6 / 15.9 / 24.8 us.
- E2 with 16 MiB of other weights streamed between the collective and the shared gate/up (the routed experts, if the
  shared experts stay behind them): the hints still gain 6.7 [12.8] us at M = 1, 16.5 [15.2] at M = 4, 19.0 [18.0] at
  M = 16 (pair 135 -> 129 us at M = 1; third run: 10.4 / 12.4 / 19.0).
- The same attention all-reduce followed **directly** by router + latent-down + shared gate/up (no kernel between):
  96.9 -> 79.1 us with hints (17.8 [21.9] us), 84.6 with early PDL release instead (12.3 [16.5]); both together are no
  better than hints alone. Early release only works when the very next kernel is a PDL kernel (the EXL3 ones); with the
  norm kernel between it changes nothing (attention all-reduce -> norm -> router + latent-down + gate/up at M = 1:
  85.2 vs 85.0 us, run of 23:50), so it stays off.
- Most of the gain comes with the first 2 MiB of hints; 4-8 MiB add 1-4 us (more at M = 16, where the wait is longer).
- Issuing parameters (8 / 32 / 128 threads, 4 / 16 / 64 KiB an instruction): the differences are inside the run-to-run
  noise of single cells (+-5 us); 32 x 4096 B is the default because the synthetic test below showed the smallest side
  effect on a following collective for it.

**Where the gain comes from.** Two measured facts. (1) A pair without hints costs ~10 us more than its two halves
measured alone (E3: 52.6 vs 26.1 + 14.8 + the norm): in a chain of EXL3 kernels each one starts streaming its weights
while its predecessor finishes (their PDL), and a kernel that follows a collective loses that overlap; with hints the
pair is back at the sum (41.1). (2) The requests issued during a wait keep being served after it, in parallel with
the consumer's own streaming (the 7 us wait of an all-gather still buys 11-17 us for the 27.5 MB of KDA slices). So the
gain is not bounded by the wait time; the wait is where issuing costs nothing.

**Synthetic cross-check** (`test_roce --pf 1`: the consumer is a kernel that only streams 4 MiB of a cold buffer:
18.9 us cold, 3.8 us from the L2): pair gain 5.5 us for the all-gathers and 4-8 us for the all-reduces at M = 1, 8-18 us
at M = 4 and 9-14 us at M = 16 (16 KiB instructions, one co-tenant container during the run). Hints that nothing
consumes cost time: 4 MiB requested by a collective whose successor is another collective made that successor up to
8 us slower with 16-64 KiB instructions, ~1 us with the default 32 threads x 4096 B. Hint only what the next
weight-streaming kernels read.

**Call sites** (proposed for host/fwd.cpp; `tb(w) = (size_t)(w->k / 16) * (w->n / 16) * 16 * w->K * 2` = trellis bytes):

```c
// 1. attention_kda / attention_mla (MoE layers), right before k31_roce_allreduce_f32_res:           measured E1
k31_pf_region pf[4] = {{l->router_wb, (size_t)112 * K31_H * 2}, {l->nq[NQ_LD].trellis, tb(&l->nq[NQ_LD])}};
k31_roce_prefetch(roce, pf, 2);
// 2. mlp_moe, right before k31_roce_allgather_cols2 (router + latent):                              measured E2
pf[0] = {l->nq[NQ_SG].trellis, tb(&l->nq[NQ_SG])}; pf[1] = {l->nq[NQ_SU].trellis, tb(&l->nq[NQ_SU])};
k31_roce_prefetch(roce, pf, 2);       // best with the shared gate/up + SiTU moved in front of the routed experts
// 3. mlp_moe, right before k31_roce_allreduce2_f32_bf16:                                            measured E3
pf[0] = {l->nq[NQ_LU].trellis, tb(&l->nq[NQ_LU])};
k31_roce_prefetch(roce, pf, 1);
// 4. mlp_moe, right before k31_roce_allgather_cols_res, when layer L + 1 is a KDA layer:            measured E4
const k31_layer* nx = &E->m->L[L + 1];
for (int i = 0; i < 4; i++) pf[i] = {nx->nq[NQ_Q + i].trellis, (size_t)2 << 20};   // heads of q, k, v, g
k31_roce_prefetch(roce, pf, 4);
```

Not measured, same pattern: an MLA next layer in 4 (its q_a / kv_a bf16 rows, or k31_mla_decode_prefetch's ranges), the
KDA state through k31_kda_prefetch_regions, layer 0's dense MLP after its attention all-reduce, the head after the last
layer. Rules: call k31_roce_prefetch immediately before the collective it belongs to (it applies to the next call
only); list the ranges in the order the kernels read them; pass the weights of this rank; inside a graph the pointers
are baked into the node, so a graph per layer position is fine and a re-capture is needed only if weights move.

## GPU-initiated RDMA on GB10 (tried, not possible)

`tests/roce/probe_doorbell.cu` (`make roce-probe`, one node, RoCE loopback QP): WQEs written by the GPU into the
CUDA-registered mlx5 send queue + doorbell record work when the CPU rings the UAR doorbell, but every GPU store to the
UAR page (registered with `cudaHostRegisterIoMemory`, which succeeds: st.mmio.u64, st.mmio.u32 x2, volatile, release,
write-through) is silently dropped — no data, no CQE, and the same WQE completes when the CPU rings it afterwards. So an
IBGDA-style proxy-less path is not available on GB10; the CPU proxy stays (measured cost of the proxy: GPU -> CPU
doorbell ~0.6 us + posting 0.9 us a phase).

## Integration (main session)

`host/comm.{h,cpp}` switch (stage 1 proposal; applied by the main session, see below):

```c
// comm.h
#include "roce.h"
struct k31_comm { int rank, world; ncclComm_t nccl; k31_roce* roce; size_t roce_max; };
void comm_destroy(k31_comm* c);   // k31_roce_destroy (after the stream is drained) + ncclCommDestroy

// comm.cpp, end of comm_init (after ncclCommInitRank):
    c->roce = 0; c->roce_max = (size_t)16 * 7168 * 4;               // decode / verify sizes
    const char* e = getenv("K31_ROCE");
    if ((!e || atoi(e) != 0) && k31_roce_init(&c->roce, rank, world, master_ip, port + 50, c->roce_max)) {
        fprintf(stderr, "comm: k31_roce_init failed\n"); return -1;
    }
// the three wrappers: RoCE when it fits, NCCL otherwise (prefill)
int comm_allreduce_f32(k31_comm* c, float* buf, size_t n, cudaStream_t s) {
    if (c->roce && n * 4 <= c->roce_max) return k31_roce_allreduce_f32(c->roce, buf, n, s);
    return ncclAllReduce(buf, buf, n, ncclFloat32, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
}
// comm_allreduce_bf16: n * 2 <= roce_max -> k31_roce_allreduce_bf16; comm_allgather: bytes_per_rank <= roce_max
// (and a multiple of 4) -> k31_roce_allgather
```

Integrated by the main session (2026-11-13): the switch above, `comm_allgather_cols` for the router / latent / latent-up
gathers, `comm_barrier` after the model load.

### Stage 2b call sites (proposed; fwd.cpp / comm.* are the main session's)

`host/comm.cpp`: `c->roce_max = (size_t)16 * (7168 + 3584) * 4;` (the two-buffer all-reduce stages both partial-sum
buffers of 16 rows: 688,128 B; region 12 MiB instead of 8). The four new calls are RoCE-only, so guard them with
`comm_roce_fits` exactly like `comm_allgather_cols` and keep today's code as the fallback (prefill, K31_ROCE=0):

```c
// comm.h (thin wrappers, or call k31_roce_* on c->roce directly)
int comm_allreduce_f32_res(k31_comm* c, float* buf, void* prefix, size_t n, int mode, cudaStream_t s);
int comm_allreduce2_f32_bf16(k31_comm* c, float* a, size_t na, void* a_out, float* b, size_t nb, void* b_out, cudaStream_t s);
int comm_allgather_cols2(k31_comm* c, const void* a_local, void* a_out, size_t a_row_bytes, const void* b_local, void* b_out,
                         const uint32_t* b_row_bytes, size_t rows, cudaStream_t s);
int comm_allgather_cols_res(k31_comm* c, const void* local, void* up_out, size_t rows, size_t row_bytes, const void* sh,
                            void* prefix, cudaStream_t s);
```

**attention_kda / attention_mla** (pass `prefix_valid` in; the caller then skips its add / cast):

```c
    PM(P_AR_ATT);
    if (comm_roce_fits(E->c, (size_t)M * K31_H * 4)) {
        // the collective's output phase writes the prefix: bf16(prefix + bf16(sum)), or bf16(sum) at a block start
        CK(k31_roce_allreduce_f32_res(E->c->roce, E->part_h, E->prefix, (size_t)M * K31_H,
                                      prefix_valid ? K31_ROCE_ADD : K31_ROCE_SET, E->s));
        return 1;                              // prefix already updated
    }
    CK(comm_allreduce_f32(E->c, E->part_h, (size_t)M * K31_H, E->s));
    return 0;                                  // caller: k31_add_bf16_f32 / k31_cast_f32_bf16 as today
```

**mlp_dense** (layer 0): `k31_roce_allreduce_f32_res(roce, E->part_h, E->prefix, M * K31_H, K31_ROCE_ADD, s)` replaces
`comm_allreduce_f32` + `k31_add_bf16_f32`.

**mlp_moe** (4 collectives instead of 6; the shared experts move before the reduction — they only read `xn`):

```c
    // 1. router logits and latent-down slice, then ONE front all-gather
    k31_router_logits(E->xn, ..., E->rl_local);                       // fp32 [M][112]
    gemm / lin(E->xn, ..., l->lat_down, wlat, E->lat_r);              // bf16 [M][wlat], wlat = this rank's slice
    static const uint32_t wb_even[8]  = {896, 896, 896, 896, 896, 896, 896, 896};       // bytes a row: 448 values
    static const uint32_t wb_split[8] = {1024, 1024, 1024, 1024, 768, 768, 768, 768};   // EXL3 slices: 512 / 384 values
    CK(k31_roce_allgather_cols2(roce, E->rl_local, E->rl, 112 * 4, E->lat_r, E->lat, wb, (size_t)M, E->s));
    k31_router_topk(E->rl, ...);                                      // E->rl [M][896] fp32, E->lat [M][3584] bf16
    ... routed experts -> E->y32                                      // fp32 partial sums [M][3584]
    // 2. shared experts BEFORE the reduction, then ONE all-reduce of both partial-sum buffers, bf16 out
    lin(sh_gate), lin(sh_up), k31_situ, lin(sh_down) -> E->part_h     // fp32 partial sums [M][7168]
    CK(k31_roce_allreduce2_f32_bf16(roce, E->y32, (size_t)M * K31_D, E->ybf, E->part_h, (size_t)M * K31_H, E->sh_bf, E->s));
    //    replaces comm_allreduce_f32(y32) + hk_f32_to_bf16(y32, ybf) + comm_allreduce_f32(part_h); E->sh_bf: new bf16 [M][7168]
    // 3. latent up on the reduced latent
    k31_rmsnorm(E->ybf, l->lat_norm, ..., E->yn);  lin(E->yn, ..., l->lat_up, 896, E->up_r);
    // 4. latent-up all-gather with the MoE residual: prefix = bf16(prefix + bf16(up + sh_bf))
    CK(k31_roce_allgather_cols_res(roce, E->up_r, 0, (size_t)M, 896 * 2, E->sh_bf, E->prefix, E->s));
    //    replaces ag_cols(up_r -> up) + hk_moe_residual(prefix, up, part_h); pass E->up instead of 0 to keep `up`
```

Every replacement is bit-equal to today's sequence (tests: "merged ... vs separate 0" at M = 1, 2, 4, 8, 16): the
all-reduce sums are the same rank-order fp32 sums, rounded to bf16 once exactly where `hk_f32_to_bf16` /
`k31_add_bf16_f32` / `hk_moe_residual` round today (`hk_moe_residual` rounds the fp32 shared sum to bf16 before it adds,
so the bf16 `sh_bf` gives the same bits). Constraints: `prefix`, `sh_bf`, `ybf`, `rl`, `lat` 16-byte aligned (cudaMalloc
is), outputs must not alias inputs, every rank passes the same `wb` table, and `buf` / `y32` / `part_h` are left unchanged
(no longer the reduced sum: nothing may read them as such afterwards — today `hk_moe_residual` reads `part_h`).

Build: nothing to do — `host/roce.cpp` and `kernels/roce/roce.cu` are picked up by the Makefile wildcards and
`tests/roce/module.mk` adds `-libverbs` to LDFLAGS (verified: `make build/k31 build/libk31.so` clean, k31 links
libibverbs). run8.sh's containers already have what verbs needs (--privileged, --network host, memlock unlimited).

## Tests

```
tools/roce8.sh [--nobuild] [--iters 2000] [--stress 15000] [--fault 1] [--sweep 0] [--nccl 1] [--check 1] [--cases MASK]
NCCL_PROTO=default tools/roce8.sh ...        # NCCL's own protocol choice (default: Simple)
K31_ROCE_BIN=bench_tf tools/roce8.sh         # TensorFold comparison (copy of their 2 files in ~/expertatlas/kimi31/roce-tfref)
K31_ROCE_BIN=bench_pf tools/roce8.sh         # L2 prefetch hints on the real pairs (this rank's /w/tp8 EXL3-5 slices; ~0.5 GB)
tools/roce8.sh --pf 1 --tables 0 ...         # the synthetic hint check (4 MiB streaming consumer)
```

Container `k31-roce` on node-4..11, bootstrap port 29800 (NCCL 29801, fault tests 29802 / 29803), tree in
`~/expertatlas/kimi31/engine-roce` (never the one k31-run runs from), < 1 GB GPU memory a rank. One PASS/FAIL line a check, then
`SUMMARY n PASS m FAIL`. Last run: **88 PASS 0 FAIL**:
- 46 stage 1 correctness checks (every engine shape at M = 1, 2, 4, 16: AR fp32 / f32->bf16 / bf16 bit-exact vs the
  CPU rank-order sum of the 8 ranks' known inputs over 3 seeds, AG exact in both layouts; one-shot 16 B..4 KiB, an
  uneven two-shot (2052 floats), a 12-byte 4-byte-unit gather);
- 33 merged checks: the six stage 2b ops (front all-gather even and 512/384, two-buffer all-reduce, residual ADD and
  SET, latent-up all-gather + MoE residual) at M = 1, 2, 4, 8, 16, each against the CPU reference **and** against
  today's separate collectives + epilogue kernels run on the same inputs (0 mismatches both ways), plus the one-shot
  path of the two-buffer and residual modes;
- 5 "merged in a captured graph" checks (M = 1, 2, 4, 8, 16: all six ops in one graph, inputs generated and results
  checked on the GPU, 20 replays);
- stress stream 285k calls and stress graph 285k calls (0 mismatches; since stage 2c every second op carries prefetch
  hints, and the suite also passes with K31_ROCE_PDL=3);
- 2 fault checks (rank 7 skips a two-shot all-reduce / a two-segment all-gather: the others report "... waiting for
  rank(s) 7" after the 2 s timeout, the stream returns, later calls of every kind fail fast).

Options: `--iters N` (0: no tables), `--reps 3` (passes over each table, medians printed), `--cases MASK` (stage 1
table rows; 0: none), `--merged 0|1`, `--check 0|1`, `--stress N`, `--fault 0|1`, `--sweep 0|1`, `--nccl 0|1`. The NCCL
side is the test's own NCCL communicator (the unique id travels over the RoCE bootstrap links); the test links only
the RoCE objects, not host/comm.cpp.

## Limitations

- All-reduce at M = 1 is 19-23 us (two buffers in one: 25), not <= 10 (bandwidth + latency floor of the 100G link:
  17.7 of the 21.9 us of a traced two-shot are its two exchanges, above). What is left to take: ~1.5 us an exchange if
  the GPU wrote inline work requests straight into the send queue (the probe's test B works: GPU-built requests, CPU
  doorbell) and ~1 us of proxy posting; not done.
- `max_bytes_per_rank` must cover the two-buffer all-reduce: 16 x (7168 + 3584) x 4 = 688,128 B (12 MiB region).
- One spinning proxy core while collectives flow (it naps after K31_ROCE_IDLE_MS idle; the first op after a nap pays
  up to ~50-100 us). GPU-initiated posting is not possible on GB10 (above). Every communicator of a process gets its
  own core (19, 18, ...), but two *processes* on a node both default to core 19: two spinning proxies on one core cost
  ~500 us an op (measured), so give the second process another `K31_ROCE_CPU` (e.g. a test next to the engine).
- One communicator = one sequence: collectives must not be issued from two streams concurrently.
- A timeout or RDMA failure poisons the communicator for good (restart the processes); destroy needs the stream drained.
- Co-tenancy: another process on the same GPU (time-slicing) or NIC adds tens of us of jitter to every collective.
- Blocks of one kernel must be co-resident (<= 16 x 512 threads on 48 SMs: always the case).
- Bigger messages (prefill) stay on NCCL (> max_bytes_per_rank returns K31_ROCE_ERR_SIZE).

## Asynchronous operations (prefill, 2026-11-14)

Why: on GB10 a kernel that becomes runnable on another stream starts only when a running kernel ends
(`tests/host/evping2.cu`: the wait equals the running kernel's duration, up to a few ms), so a collective that needs
a kernel of its own during the transfer (NCCL, or the one-kernel collectives above on a collective stream) cannot hide
under compute. Here a collective is two or three kernels on ONE stream and the transfer itself needs none:

```
k31_roce_async_init(c, nslots, send_bytes[], recv_bytes[])     second pinned region (CUDA mapped + NIC), collective
k31_roce_stage(c, slot, dst_off, src, bytes, s)                copy into the slot's send area (optional)
k31_roce_post_bcast / _post_scatter(c, slot, src, bytes[, chunk], s)   [stage,] ring the doorbell; returns at once
   ... other kernels of the stream: the proxy and the NIC move the bytes ...
k31_roce_take_gather(c, slot, src_off, mine, out, bytes, s)    wait for the slot's operation; out[r] = rank r's bytes
k31_roce_take_reduce_bf16(c, slot, mine, out, n, mode, s)      wait; out = bf16(rank-order fp32 sum of the bf16 chunks) [+ out]
```

- **Slot** (<= 16): a send area, two receive halves `[2][W][recv_bytes]` and two flag lines, used by the parity of the
  slot's operation number (device memory, incremented by the post kernel; the proxy counts the same way). One operation
  a slot at a time: post, take(s), next post; every rank the same operations on the same slots in the same stream order.
- **post kernel** (one block): `begin`, count the operation, `fence.acq_rel.sys`, `ring` (descriptor kind =
  `K31_ROCE_DB_ABCAST | slot` or `K31_ROCE_DB_ASCATTER | slot`, the ring and the epoch of the one-kernel collectives),
  `tail`. The staging copy is a separate kernel whose blocks end with a system-scope fence.
- **proxy** (one thread): per peer the payload write into the peer's receive half for this rank + a signaled 4-byte
  flag write (the operation number) into the peer's flag line; when every peer has acknowledged, it stores the number
  into its own lane of its own flag line (the send area is free again). It drains the CQ while operations are in flight.
- **take kernels**: wait until all lanes of the parity's flag line (the peers' and the own one) show the slot's
  operation number, fence, then read the receive half with `ld.relaxed.sys`; own data comes from `mine`.
- **Two halves**: with one, a fast peer's next payload landed while a slow rank still read the previous one (first
  test run: 8 wrong words on one rank, then a deadlock on the flags, which are compared for equality). With the parity
  a peer's operation k + 2 can only be posted after it took k + 1, i.e. after this rank posted k + 1, i.e. after this
  rank's take of k finished (stream order): the argument of the two slots of the one-kernel collectives.
- **Producers may write the send area themselves** (post with src = 0): plain stores of an earlier kernel, then the
  post kernel's fence + release store. Tested (below) and used by the engine for the partial sums (cuBLAS outputs) and
  the own rows' normed input; the engine's result is bit-identical to the staged form.
- The reduction sums the ranks' bf16 chunks in fp32 in rank order and rounds once (NCCL's ring reduce-scatter in bf16
  rounds at every hop): deterministic, the same on every rank, not the bits of the NCCL path.

Test `tests/roce/test_async.cu` (`K31_ROCE_BIN=test_async tools/roce8.sh`, 8 ranks, every result checked bit-exact on
the GPU): gather 16 B .. 7.1 MB, scatter + reduce SET / ADD up to 56.9 MB, four slots in flight with the takes in
another order and compute between, producer-written send areas (1,440 operations): **15 PASS / 0 FAIL**.

Timings at the sizes of a 3968-row prefill chunk (rank 0):

| | post + take back to back | stage | take alone (data already here) |
|---|---|---|---|
| gather, 7.1 MB a rank (49.8 MB sent) | 4.68 ms = 10.6 GB/s | 0.01 ms (L2-resident) | 0.52 ms |
| scatter + reduce, 56.9 MB (49.8 MB sent) | 4.94 ms = 10.1 GB/s | 0.54 ms (104 GB/s) | 0.33 ms |
| a 12.0 ms kernel between the scatter's post and its take | 12.84 ms in all | | |

So a 57 MB reduce-scatter costs the stream 0.3-0.9 ms and its 4.4 ms of wire time hide under whatever runs between
post and take. Engine use: `host/fwd.cpp` `prefill_wave_async` (K31_ASYNC=1), 4 slots a chunk.

