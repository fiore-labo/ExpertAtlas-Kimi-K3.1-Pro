// comm.h: NCCL communicator of the 8 TP ranks.
#pragma once
#include <stddef.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include "roce.h"

// NCCL for every size + our RoCE collectives (host/roce.h) for decode / verify sizes (<= roce_max bytes per payload).
// env K31_ROCE=0: NCCL only.
struct k31_comm {
    int rank, world, ring4, base_port;
    ncclComm_t nccl;
    k31_roce* roce;
    size_t roce_max;
    size_t roce_a2a_max;
    void* relay_buf;
    size_t relay_cap;
    uint32_t peer_ip[K31_ROCE_MAX_WORLD];
    int p2p_sock[K31_ROCE_MAX_WORLD];
};

int comm_init(k31_comm* c, int rank, int world, const char* master_ip, int port);
int comm_allreduce_f32(k31_comm* c, float* buf, size_t n, cudaStream_t s);
int comm_allreduce_bf16(k31_comm* c, void* buf, size_t n, cudaStream_t s);
// fp32 partial sums in buf [n] -> out [n] bf16 = bf16_rn(sum over ranks), the same bits on every rank; buf is not the
// result. RoCE (rank-order sum, bf16 second phase) when the payload fits; else NCCL reduce-scatter in fp32 + all-gather
// of the ranks' bf16 slices: 25 % fewer bytes on the wire than an fp32 all-reduce (prefill is wire-bound on 100G).
// n must be a multiple of world; scratch32: n / world floats, scratch16: n / world bf16 (device); out must not alias buf.
int comm_allreduce_f32_bf16(k31_comm* c, float* buf, size_t n, void* out, float* scratch32, void* scratch16, cudaStream_t s);
int comm_allgather(k31_comm* c, const void* send, void* recv, size_t bytes_per_rank, cudaStream_t s);
// reduce-scatter of fp32 partial sums (n a multiple of world): rank i gets block i (n / world elements) of the sum
// a second NCCL communicator over the same ranks (every rank calls it at the same point); no RoCE on the copy
int comm_dup(k31_comm* c, k31_comm* out);
int comm_reduce_scatter_f32(k31_comm* c, float* buf, size_t n, float* out, cudaStream_t s);
// the same for bf16 partial sums (NCCL adds in bf16: one rounding per hop of the ring)
int comm_reduce_scatter_bf16(k31_comm* c, void* buf, size_t n, void* out, cudaStream_t s);
// RoCE path usable for a payload of this many bytes (per rank)?
static inline int comm_roce_fits(const k31_comm* c, size_t bytes) { return c->roce && bytes <= c->roce_max && (bytes & 3) == 0; }
// Physical RoCE slot capacity check for Decode (M<=16) Dual-Half DCP All-to-All fusion without shifting Prefill NCCL/zstream cutoffs.
static inline int comm_roce_a2a_fits(const k31_comm* c, size_t bytes) { return c->roce && bytes <= c->roce_a2a_max && (bytes & 3) == 0; }
// all-gather + column interleave: local [rows][row_bytes] -> out[row][rank][row_bytes]; RoCE only (caller checks fits)
int comm_allgather_cols(k31_comm* c, const void* local, void* out, size_t rows, size_t row_bytes, cudaStream_t s);
int comm_barrier(k31_comm* c, cudaStream_t s);   // all ranks (before the first timed step after uneven work)
// DCP: a sub-communicator of the ranks with the same color (every rank calls it at the same point; rank in
// the group = key order); NCCL only (no RoCE on it)
int comm_split(k31_comm* c, int color, int key, k31_comm* out);
// all-to-all: block i of send (bytes_per_peer) goes to group rank i, block i of recv comes from group rank i (the own
// block is copied); NCCL grouped send / recv (or two-step split-opposite neighbor relay when c->ring4)
int comm_alltoall(k31_comm* c, const void* send, void* recv, size_t bytes_per_peer, cudaStream_t s);
int comm_alltoall_v(k31_comm* c, int nbuf, const void* const* sends, void* const* recvs, const size_t* bytes_per_peer, cudaStream_t s);
// host-to-host P2P stream over cached management-LAN TCP socket (used for opposite-rank Slice-8 shard sync on ring4)
int comm_p2p_host(k31_comm* c, int src_rank, int dst_rank, const void* send_host, void* recv_host, size_t nbytes);
void comm_destroy(k31_comm* c);                   // after the stream is drained
