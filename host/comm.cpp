// comm.cpp: NCCL bootstrap (rank 0 hands the ncclUniqueId to the others over TCP) and thin collective wrappers.
#include "comm.h"
#include "hk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

static int send_all(int fd, const void* p, size_t n) {
    const char* c = (const char*)p;
    while (n) { ssize_t w = send(fd, c, n, MSG_NOSIGNAL); if (w <= 0) return -1; c += w; n -= (size_t)w; }
    return 0;
}
static int recv_all(int fd, void* p, size_t n) {
    char* c = (char*)p;
    while (n) { ssize_t r = recv(fd, c, n, 0); if (r <= 0) return -1; c += r; n -= (size_t)r; }
    return 0;
}

static int env_want_ring4(int world) {
    if (world != 4) return 0;
    const char* sim = getenv("K31_ROCE_RING_SIM");
    if (sim && atoi(sim) > 0) return 1;
    const char* s = getenv("K31_ROCE_TOPO");
    if (!s || !*s) s = getenv("K31_TOPOLOGY");
    return (s && (strcmp(s, "ring4") == 0 || strcmp(s, "ring") == 0)) ? 1 : 0;
}

static int ensure_relay_buf(k31_comm* c, size_t need_bytes) {
    if (need_bytes <= c->relay_cap && c->relay_buf) return 0;
    size_t cap = c->relay_cap ? c->relay_cap : (16u << 20);
    while (cap < need_bytes) cap *= 2;
    void* nb = 0;
    if (cudaMalloc(&nb, cap) != cudaSuccess) return -1;
    if (c->relay_buf) cudaFree(c->relay_buf);
    c->relay_buf = nb;
    c->relay_cap = cap;
    return 0;
}

int comm_init(k31_comm* c, int rank, int world, const char* master_ip, int port) {
    memset(c, 0, sizeof *c);
    c->rank = rank; c->world = world; c->base_port = port;
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) c->p2p_sock[i] = -1;
    struct boot_hello { uint32_t rank; uint32_t ipv4; };
    struct boot_reply { ncclUniqueId id; uint32_t peer_ip[K31_ROCE_MAX_WORLD]; } rep;
    memset(&rep, 0, sizeof rep);
    if (rank == 0) {
        if (ncclGetUniqueId(&rep.id) != ncclSuccess) return -1;
        struct in_addr ma;
        if (master_ip && inet_pton(AF_INET, master_ip, &ma) == 1) rep.peer_ip[0] = ma.s_addr;
        int s = socket(AF_INET, SOCK_STREAM, 0);
        int one = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        struct sockaddr_in a; memset(&a, 0, sizeof a);
        a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_ANY);
        if (bind(s, (struct sockaddr*)&a, sizeof a) || listen(s, world)) { perror("comm bind/listen"); close(s); return -1; }
        int fds[K31_ROCE_MAX_WORLD];
        for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) fds[i] = -1;
        for (int i = 1; i < world; i++) {
            struct sockaddr_in pa; socklen_t pal = sizeof pa;
            memset(&pa, 0, sizeof pa);
            int fd = accept(s, (struct sockaddr*)&pa, &pal);
            boot_hello hl = {0, 0};
            if (fd < 0 || recv_all(fd, &hl, sizeof hl) || hl.rank == 0 || hl.rank >= (uint32_t)world || fds[hl.rank] >= 0) {
                perror("comm accept/recv");
                if (fd >= 0) close(fd);
                for (int q = 1; q < world; q++) if (fds[q] >= 0) close(fds[q]);
                close(s);
                return -1;
            }
            if (rep.peer_ip[0] == 0 || ntohl(rep.peer_ip[0]) == INADDR_LOOPBACK) {
                struct sockaddr_in la; socklen_t lal = sizeof la;
                if (getsockname(fd, (struct sockaddr*)&la, &lal) == 0) rep.peer_ip[0] = la.sin_addr.s_addr;
            }
            rep.peer_ip[hl.rank] = hl.ipv4 ? hl.ipv4 : pa.sin_addr.s_addr;
            fds[hl.rank] = fd;
        }
        for (int q = 1; q < world; q++) {
            int rc = send_all(fds[q], &rep, sizeof rep);
            close(fds[q]);
            if (rc) { perror("comm send"); close(s); return -1; }
        }
        close(s);
    } else {
        struct sockaddr_in a; memset(&a, 0, sizeof a);
        a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, master_ip, &a.sin_addr);
        int fd = -1;
        for (int tries = 0; tries < 600; tries++) {            // up to 5 min for rank 0 to come up
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (connect(fd, (struct sockaddr*)&a, sizeof a) == 0) break;
            close(fd); fd = -1; usleep(500000);
        }
        if (fd < 0) { fprintf(stderr, "comm: cannot connect to %s:%d\n", master_ip, port); return -1; }
        struct sockaddr_in la; socklen_t lal = sizeof la;
        memset(&la, 0, sizeof la);
        getsockname(fd, (struct sockaddr*)&la, &lal);
        boot_hello hl = {(uint32_t)rank, la.sin_addr.s_addr};
        if (send_all(fd, &hl, sizeof hl) || recv_all(fd, &rep, sizeof rep)) {
            fprintf(stderr, "comm: cannot get the NCCL id from %s:%d\n", master_ip, port);
            close(fd);
            return -1;
        }
        close(fd);
    }
    memcpy(c->peer_ip, rep.peer_ip, sizeof c->peer_ip);
    if (ncclCommInitRank(&c->nccl, world, rep.id, rank) != ncclSuccess) { fprintf(stderr, "comm: ncclCommInitRank failed\n"); return -1; }
    c->roce = 0; c->roce_max = (size_t)16 * (7168 + 3584) * 4;      // decode / verify: 16 rows of fp32 [H] + [D] in one collective
    if (world == 4 && c->roce_max < 819200) c->roce_max = 819200;   // DCP=4 M<=16 latent partial all-to-all (4 * 197376 = 789504 B)
    // experiment switch: larger payloads on our RoCE path too (e.g. 2097152: the prefill chunks' all-gathers of 1-1.8 MB)
    if (getenv("K31_ROCE_MAX") && atoll(getenv("K31_ROCE_MAX")) > 0) c->roce_max = (size_t)atoll(getenv("K31_ROCE_MAX"));
    c->roce_a2a_max = c->roce_max;
    // Dual-Half TP4 DCP=4 M=9..16 latent partial all-to-all needs 2 * 4 * 197376 = 1579008 B (<= 1605632 B) while keeping
    // c->roce_max at 819200 B so Prefill M>=128 zstream/NCCL thresholds stay 100% unchanged.
    if (world == 4 && c->roce_a2a_max < 1605632 && !(getenv("K31_ROCE_A2A_MAX") && atoll(getenv("K31_ROCE_A2A_MAX")) == 0)) {
        c->roce_a2a_max = getenv("K31_ROCE_A2A_MAX") ? (size_t)atoll(getenv("K31_ROCE_A2A_MAX")) : (size_t)1605632;
        if (c->roce_a2a_max < c->roce_max) c->roce_a2a_max = c->roce_max;
    }
    const char* e = getenv("K31_ROCE");
    if (!e || atoi(e) != 0) {
        if (k31_roce_init(&c->roce, rank, world, master_ip, port + 50, c->roce_a2a_max)) { fprintf(stderr, "comm: k31_roce_init failed\n"); return -1; }
        c->ring4 = k31_roce_is_ring4(c->roce);
        fprintf(stderr, "[rank %d] RoCE collectives ready (topo=%s, stripes=%d, payloads <= %zu B, a2a <= %zu B; NCCL above)\n",
                rank, c->ring4 ? "ring4" : "full", k31_roce_stripes(c->roce), c->roce_max, c->roce_a2a_max);
    } else {
        c->ring4 = env_want_ring4(world);
    }
    if (c->ring4 && ensure_relay_buf(c, 16u << 20)) {
        fprintf(stderr, "comm: ring4 relay_buf alloc failed\n");
        return -1;
    }
    if (c->ring4 && world == 4) {
        if (comm_p2p_host(c, 0, 2, 0, 0, 0) != 0 || comm_p2p_host(c, 1, 3, 0, 0, 0) != 0) {
            fprintf(stderr, "comm: ring4 opposite-rank p2p socket init failed\n");
            return -1;
        }
    }
    return 0;
}
int comm_allgather_cols(k31_comm* c, const void* local, void* out, size_t rows, size_t row_bytes, cudaStream_t s) {
    return k31_roce_allgather_cols(c->roce, local, out, rows, row_bytes, s);
}
int comm_barrier(k31_comm* c, cudaStream_t s) {
    if (c->roce) return k31_roce_barrier(c->roce);
    float* d = 0; if (cudaMalloc((void**)&d, 4) != cudaSuccess) return -1;
    int r = ncclAllReduce(d, d, 1, ncclFloat32, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
    cudaStreamSynchronize(s); cudaFree(d);
    return r;
}
void comm_destroy(k31_comm* c) {
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) {
        if (c->p2p_sock[i] >= 0) { close(c->p2p_sock[i]); c->p2p_sock[i] = -1; }
    }
    if (c->relay_buf) { cudaFree(c->relay_buf); c->relay_buf = 0; c->relay_cap = 0; }
    if (c->roce) { k31_roce_destroy(c->roce); c->roce = 0; }
    if (c->nccl) { ncclCommDestroy(c->nccl); c->nccl = 0; }
}

int comm_allreduce_f32(k31_comm* c, float* buf, size_t n, cudaStream_t s) {
    if (comm_roce_fits(c, n * 4)) return k31_roce_allreduce_f32(c->roce, buf, n, s);
    return ncclAllReduce(buf, buf, n, ncclFloat32, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
}
// K31_FAKE_COLL=1 (timing experiments only, results are garbage): the NCCL-sized collectives do not touch the network.
// A reduction becomes bf16(own partial), a gather copies the own block into every slot. Shows what the prefill costs
// with the collectives' wire time removed (same streams, events and buffers).
static int fake_coll() { static int f = -1; if (f < 0) { const char* e = getenv("K31_FAKE_COLL"); f = e && atoi(e) > 0; } return f; }

int comm_allreduce_f32_bf16(k31_comm* c, float* buf, size_t n, void* out, float* scratch32, void* scratch16, cudaStream_t s) {
    if (comm_roce_fits(c, n * 4)) return k31_roce_allreduce_f32_bf16(c->roce, buf, out, n, s);
    if (fake_coll()) return hk_f32_to_bf16(buf, (__nv_bfloat16*)out, (int64_t)n, s);
    if (n % (size_t)c->world) return -1;
    size_t rc = n / (size_t)c->world;          // rank i receives block i of the reduced vector
    if (ncclReduceScatter(buf, scratch32, rc, ncclFloat32, ncclSum, c->nccl, s) != ncclSuccess) return -1;
    if (hk_f32_to_bf16(scratch32, (__nv_bfloat16*)scratch16, (int64_t)rc, s)) return -1;
    return ncclAllGather(scratch16, out, rc, ncclBfloat16, c->nccl, s) == ncclSuccess ? 0 : -1;
}
int comm_allreduce_bf16(k31_comm* c, void* buf, size_t n, cudaStream_t s) {
    if (comm_roce_fits(c, n * 2)) return k31_roce_allreduce_bf16(c->roce, buf, n, s);
    return ncclAllReduce(buf, buf, n, ncclBfloat16, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
}
int comm_dup(k31_comm* c, k31_comm* out) {
    *out = *c;
    out->roce = 0; out->roce_max = 0; out->relay_buf = 0; out->relay_cap = 0;
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) out->p2p_sock[i] = -1;
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    if (ncclCommSplit(c->nccl, 0, c->rank, &out->nccl, &cfg) != ncclSuccess) { fprintf(stderr, "comm: ncclCommSplit failed\n"); return -1; }
    if (out->ring4 && ensure_relay_buf(out, 16u << 20)) return -1;
    return 0;
}
int comm_split(k31_comm* c, int color, int key, k31_comm* out) {
    *out = *c;
    out->roce = 0; out->roce_max = 0; out->relay_buf = 0; out->relay_cap = 0;
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) out->p2p_sock[i] = -1;
    ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
    if (ncclCommSplit(c->nccl, color, key, &out->nccl, &cfg) != ncclSuccess) { fprintf(stderr, "comm: ncclCommSplit (color %d) failed\n", color); return -1; }
    int r = 0, n = 0;
    if (ncclCommUserRank(out->nccl, &r) != ncclSuccess || ncclCommCount(out->nccl, &n) != ncclSuccess) return -1;
    out->rank = r; out->world = n;
    if (out->world != 4) out->ring4 = 0;
    if (out->ring4 && ensure_relay_buf(out, 16u << 20)) return -1;
    return 0;
}
int comm_alltoall_v(k31_comm* c, int nbuf, const void* const* sends, void* const* recvs, const size_t* bytes_per_peer, cudaStream_t s) {
    if (nbuf <= 0) return 0;
    size_t total_bpp = 0;
    for (int k = 0; k < nbuf; k++) total_bpp += bytes_per_peer[k];
    if (total_bpp == 0) return 0;
    if (fake_coll()) {
        for (int k = 0; k < nbuf; k++) {
            const size_t bpp = bytes_per_peer[k];
            if (!bpp) continue;
            if (cudaMemcpyAsync((char*)recvs[k] + (size_t)c->rank * bpp, (const char*)sends[k] + (size_t)c->rank * bpp,
                                bpp, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
        }
        return 0;
    }
    if (c->ring4 && c->world == 4) {
        // Fused multi-buffer two-step split-opposite ring4 all-to-all:
        // Never touches opposite rank `p ^ 2`; batches all `nbuf` buffers into 1 Hop-1 NCCL group + 1 Hop-2 NCCL group.
        if (ensure_relay_buf(c, total_bpp)) return -1;
        const int p = c->rank, l = p ^ 1, r = p ^ 3, o = p ^ 2;
        for (int k = 0; k < nbuf; k++) {
            const size_t bpp = bytes_per_peer[k];
            if (!bpp) continue;
            if (cudaMemcpyAsync((char*)recvs[k] + (size_t)p * bpp, (const char*)sends[k] + (size_t)p * bpp,
                                bpp, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
        }
        if (ncclGroupStart() != ncclSuccess) return -1;
        size_t roff = 0;
        for (int k = 0; k < nbuf; k++) {
            const size_t bpp = bytes_per_peer[k];
            if (!bpp) continue;
            const size_t h = bpp / 2, t = bpp - h;
            const char* sp = (const char*)sends[k];
            char* rp = (char*)recvs[k];
            char* a = (char*)c->relay_buf + roff;
            char* b = a + h;
            roff += bpp;
            if (ncclSend(sp + (size_t)l * bpp, bpp, ncclUint8, l, c->nccl, s) != ncclSuccess)   { ncclGroupEnd(); return -1; }
            if (h && ncclSend(sp + (size_t)o * bpp, h, ncclUint8, l, c->nccl, s) != ncclSuccess) { ncclGroupEnd(); return -1; }
            if (ncclRecv(rp + (size_t)l * bpp, bpp, ncclUint8, l, c->nccl, s) != ncclSuccess)   { ncclGroupEnd(); return -1; }
            if (h && ncclRecv(a, h, ncclUint8, l, c->nccl, s) != ncclSuccess)                   { ncclGroupEnd(); return -1; }

            if (ncclSend(sp + (size_t)r * bpp, bpp, ncclUint8, r, c->nccl, s) != ncclSuccess)       { ncclGroupEnd(); return -1; }
            if (t && ncclSend(sp + (size_t)o * bpp + h, t, ncclUint8, r, c->nccl, s) != ncclSuccess) { ncclGroupEnd(); return -1; }
            if (ncclRecv(rp + (size_t)r * bpp, bpp, ncclUint8, r, c->nccl, s) != ncclSuccess)       { ncclGroupEnd(); return -1; }
            if (t && ncclRecv(b, t, ncclUint8, r, c->nccl, s) != ncclSuccess)                       { ncclGroupEnd(); return -1; }
        }
        if (ncclGroupEnd() != ncclSuccess) return -1;

        if (ncclGroupStart() != ncclSuccess) return -1;
        roff = 0;
        for (int k = 0; k < nbuf; k++) {
            const size_t bpp = bytes_per_peer[k];
            if (!bpp) continue;
            const size_t h = bpp / 2, t = bpp - h;
            char* rp = (char*)recvs[k];
            char* a = (char*)c->relay_buf + roff;
            char* b = a + h;
            roff += bpp;
            if (h) {
                if (ncclSend(a, h, ncclUint8, r, c->nccl, s) != ncclSuccess)                    { ncclGroupEnd(); return -1; }
                if (ncclRecv(rp + (size_t)o * bpp, h, ncclUint8, r, c->nccl, s) != ncclSuccess) { ncclGroupEnd(); return -1; }
            }
            if (t) {
                if (ncclSend(b, t, ncclUint8, l, c->nccl, s) != ncclSuccess)                        { ncclGroupEnd(); return -1; }
                if (ncclRecv(rp + (size_t)o * bpp + h, t, ncclUint8, l, c->nccl, s) != ncclSuccess) { ncclGroupEnd(); return -1; }
            }
        }
        return ncclGroupEnd() == ncclSuccess ? 0 : -1;
    }
    if (ncclGroupStart() != ncclSuccess) return -1;
    for (int k = 0; k < nbuf; k++) {
        const size_t bpp = bytes_per_peer[k];
        if (!bpp) continue;
        for (int i = 0; i < c->world; i++) {
            if (ncclSend((const char*)sends[k] + (size_t)i * bpp, bpp, ncclUint8, i, c->nccl, s) != ncclSuccess) { ncclGroupEnd(); return -1; }
            if (ncclRecv((char*)recvs[k] + (size_t)i * bpp, bpp, ncclUint8, i, c->nccl, s) != ncclSuccess)       { ncclGroupEnd(); return -1; }
        }
    }
    return ncclGroupEnd() == ncclSuccess ? 0 : -1;
}

int comm_alltoall(k31_comm* c, const void* send, void* recv, size_t bytes_per_peer, cudaStream_t s) {
    return comm_alltoall_v(c, 1, &send, &recv, &bytes_per_peer, s);
}

int comm_p2p_host(k31_comm* c, int src_rank, int dst_rank, const void* send_host, void* recv_host, size_t nbytes) {
    if (src_rank == dst_rank) {
        if (c->rank == src_rank && send_host != recv_host && nbytes) memcpy(recv_host, send_host, nbytes);
        return 0;
    }
    if (c->rank != src_rank && c->rank != dst_rank) return 0;
    const int peer = (c->rank == src_rank) ? dst_rank : src_rank;
    if (c->p2p_sock[peer] < 0) {
        const int lo = c->rank < peer ? c->rank : peer;
        const int hi = c->rank < peer ? peer : c->rank;
        const int pport = c->base_port + 70 + lo * K31_ROCE_MAX_WORLD + hi;
        int one = 1, fd = -1;
        if (c->rank == lo) {
            int ls = socket(AF_INET, SOCK_STREAM, 0);
            setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
            struct sockaddr_in a; memset(&a, 0, sizeof a);
            a.sin_family = AF_INET; a.sin_port = htons((uint16_t)pport); a.sin_addr.s_addr = htonl(INADDR_ANY);
            if (bind(ls, (struct sockaddr*)&a, sizeof a) || listen(ls, 4)) { perror("comm_p2p bind/listen"); close(ls); return -1; }
            fd = accept(ls, 0, 0);
            close(ls);
            if (fd < 0) { perror("comm_p2p accept"); return -1; }
        } else {
            if (c->peer_ip[lo] == 0) { fprintf(stderr, "comm_p2p: peer_ip[%d] unknown\n", lo); return -1; }
            struct sockaddr_in a; memset(&a, 0, sizeof a);
            a.sin_family = AF_INET; a.sin_port = htons((uint16_t)pport); a.sin_addr.s_addr = c->peer_ip[lo];
            for (int tries = 0; tries < 6000; tries++) {
                fd = socket(AF_INET, SOCK_STREAM, 0);
                if (connect(fd, (struct sockaddr*)&a, sizeof a) == 0) break;
                close(fd); fd = -1; usleep(100000);
            }
            if (fd < 0) { fprintf(stderr, "comm_p2p: rank %d cannot connect to rank %d port %d\n", c->rank, lo, pport); return -1; }
        }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
        c->p2p_sock[peer] = fd;
    }
    if (nbytes == 0) return 0;
    return (c->rank == src_rank) ? send_all(c->p2p_sock[peer], send_host, nbytes)
                                 : recv_all(c->p2p_sock[peer], recv_host, nbytes);
}
int comm_reduce_scatter_f32(k31_comm* c, float* buf, size_t n, float* out, cudaStream_t s) {
    if (n % (size_t)c->world) return -1;
    size_t rc = n / (size_t)c->world;
    if (fake_coll()) return cudaMemcpyAsync(out, buf + (size_t)c->rank * rc, rc * 4, cudaMemcpyDeviceToDevice, s) == cudaSuccess ? 0 : -1;
    return ncclReduceScatter(buf, out, rc, ncclFloat32, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
}
int comm_reduce_scatter_bf16(k31_comm* c, void* buf, size_t n, void* out, cudaStream_t s) {
    if (n % (size_t)c->world) return -1;
    size_t rc = n / (size_t)c->world;
    if (fake_coll()) return cudaMemcpyAsync(out, (char*)buf + (size_t)c->rank * rc * 2, rc * 2, cudaMemcpyDeviceToDevice, s) == cudaSuccess ? 0 : -1;
    return ncclReduceScatter(buf, out, rc, ncclBfloat16, ncclSum, c->nccl, s) == ncclSuccess ? 0 : -1;
}
int comm_allgather(k31_comm* c, const void* send, void* recv, size_t bytes_per_rank, cudaStream_t s) {
    if (comm_roce_fits(c, bytes_per_rank)) return k31_roce_allgather(c->roce, send, recv, bytes_per_rank, s);
    if (fake_coll()) {
        for (int i = 0; i < c->world; i++)
            if (cudaMemcpyAsync((char*)recv + (size_t)i * bytes_per_rank, send, bytes_per_rank, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
        return 0;
    }
    return ncclAllGather(send, recv, bytes_per_rank, ncclUint8, c->nccl, s) == ncclSuccess ? 0 : -1;
}
