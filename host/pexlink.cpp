// pexlink.cpp: host side of the PEX link (host/pexlink.h): TCP bootstrap (the server listens, one client connects),
// verbs setup (one RC QP a rail), the proxy thread that turns the GPU's doorbells into RDMA writes, the server's host
// wait, peer-loss detection over the bootstrap socket, error reporting. Modelled on host/roce.cpp (ours), not shared
// with it: roce's behaviour stays untouched.
// Better C: plain structs + free functions, no classes with methods / templates / lambdas / exceptions.
#include "pexlink.h"
#include "cores.h"
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <infiniband/verbs.h>
#include <vector>

#define PX_PORT_NUM    1
#define PX_MAGIC       0x5045584cu    // "PEXL"
#define PX_RING_OFF    0              // K31_PEX_RING x 8 bytes
#define PX_ERR_OFF     1024           // error record [8] u32 (GPU-written)
#define PX_ABORT_OFF   1536           // abort word (host-written)
#define PX_FLAG_OFF    2048           // incoming flag line (64 B, peer NIC-written)
#define PX_CONS_OFF    2560           // server: consumed counter + size of the last request
#define PX_RECV_OFF    65536          // incoming payload area, then the outgoing one
#define PX_PIECE_MIN   ((size_t)256 << 10)
#define PX_MAX_WRS     (int)(2 * (K31_PEX_MAX_BYTES / PX_PIECE_MIN) + 8)   // work requests of one message on one rail
#define PX_BYE_MS      10000

static_assert(K31_PEX_RING * 8 <= PX_ERR_OFF, "doorbell ring overlaps the error record");

struct px_rail {
    char name[64];
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_mr* mr;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    int gid_index, port_mtu, lid, max_inline, sq_depth;
    union ibv_gid gid;
    uint64_t peer_addr;
    uint32_t peer_rkey;
    uint64_t posted, done;            // work requests posted / known completed (wr_id of a signaled WR = posted after it)
    std::vector<struct ibv_send_wr>* wr;
    std::vector<struct ibv_sge>* sge;
    std::vector<uint32_t>* prog;      // inline sources of the progress words of one message
};

struct px_blob {                      // what a side tells the other
    uint32_t magic, role, nrails, pad;
    uint64_t req_max, res_max, addr;
    struct { uint32_t qpn, rkey, mtu, lid; uint8_t gid[16]; } r[K31_PEX_MAX_RAILS];
};

struct k31_pexlink {
    int role, nrails, use_rails;
    int sock;                         // bootstrap link (kept: peer loss = it closes)
    char peer[96];
    px_rail rail[K31_PEX_MAX_RAILS];
    // pinned region (host pointers; the GPU uses the same memory through cudaHostGetDevicePointer)
    uint8_t* region;
    uint8_t* dregion;
    size_t region_bytes, send_off, send_max, recv_max, req_max, res_max;
    uint32_t* dstate;                 // device memory
    uint64_t* trace;                  // pinned (K31_PEX_TRACE=1)
    k31_pex_dev dev;
    // tuning
    size_t piece, stripe_min;
    int max_blocks, cpu, cpu_used, verbose;
    uint64_t spin_ns, idle_ns;
    uint64_t yield_mul, nap_ns, slack_ns;  // wait_req: K31_PEX_YIELD (x spin, 10), K31_PEX_NAP_US (20), K31_PEX_SLACK_NS (0 = as is)
    uint64_t park_ns, park_nap_ns;      // K31_PARK_MS / K31_PARK_NAP_US (as k31_roce): longer naps after park_ns idle
    // proxy
    pthread_t thread;
    int started;
    int hosted;                       // no own thread: k31_pexlink_poll runs from another proxy (k31_roce)
    uint32_t px_next, px_spins;       // the proxy loop's state (own thread or hosted)
    uint64_t px_idle_since, px_last_sock;
    volatile int running;
    volatile int failed;
    uint64_t st_msgs, st_wrs, st_bytes, st_db_ns, st_post_ns;
    volatile uint32_t st_last;
    // server host wait
    uint64_t w_seen_ns, w_ret_ns, w_polls, w_total_ns, w_seen_at;
    int reported;
    char err[512];
};

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static long env_long(const char* name, long dflt) {
    const char* v = getenv(name);
    return v && *v ? strtol(v, 0, 0) : dflt;
}
static uint32_t nxt(uint32_t s) { return s + 1u == 0u ? 1u : s + 1u; }

static volatile uint32_t* px_err(k31_pexlink* l) { return (volatile uint32_t*)(l->region + PX_ERR_OFF); }
static volatile uint32_t* px_flag(k31_pexlink* l) { return (volatile uint32_t*)(l->region + PX_FLAG_OFF); }
static volatile uint32_t* px_cons(k31_pexlink* l) { return (volatile uint32_t*)(l->region + PX_CONS_OFF); }
static void set_abort(k31_pexlink* l) { __atomic_store_n((uint32_t*)(l->region + PX_ABORT_OFF), 1u, __ATOMIC_RELEASE); }

static int dead(k31_pexlink* l) {
    return __atomic_load_n(&l->failed, __ATOMIC_ACQUIRE) || __atomic_load_n((uint32_t*)(l->region + PX_ERR_OFF), __ATOMIC_ACQUIRE);
}

// the proxy (or a host call) found the link broken: message in l->err, abort every GPU wait, fail later calls
static void link_fail(k31_pexlink* l) {
    set_abort(l);
    if (!__atomic_exchange_n(&l->failed, 1, __ATOMIC_ACQ_REL))
        fprintf(stderr, "k31_pexlink %s: %s\n", l->role ? "server" : "client", l->err);
}

// ------------------------------------------------------------------------------------------------ TCP bootstrap
static int io_all(int fd, void* p, size_t n, int sending, int timeout_ms) {
    char* q = (char*)p;
    while (n) {
        struct pollfd pf; pf.fd = fd; pf.events = sending ? POLLOUT : POLLIN; pf.revents = 0;
        int r = poll(&pf, 1, timeout_ms);
        if (r <= 0) return -1;
        ssize_t k = sending ? send(fd, q, n, MSG_NOSIGNAL) : recv(fd, q, n, 0);
        if (k <= 0) return -1;
        q += k; n -= (size_t)k;
    }
    return 0;
}

// server: listen on ip:port and accept one client; client: connect (retrying). boot_ms <= 0: wait forever.
static int boot_connect(k31_pexlink* l, const char* ip, int port, long boot_ms) {
    int one = 1;
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) { fprintf(stderr, "k31_pexlink: bad server ip %s\n", ip); return -1; }
    const uint64_t t0 = now_ns(), limit = boot_ms > 0 ? (uint64_t)boot_ms * 1000000ull : ~0ull;
    if (l->role == K31_PEX_SERVER) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (bind(s, (struct sockaddr*)&a, sizeof a) || listen(s, 4)) {
            fprintf(stderr, "k31_pexlink server: bind/listen on %s:%d: %s\n", ip, port, strerror(errno));
            close(s); return -1;
        }
        uint64_t last_note = t0;
        while (l->sock < 0) {
            struct pollfd pf; pf.fd = s; pf.events = POLLIN; pf.revents = 0;
            if (poll(&pf, 1, 1000) == 1) {
                struct sockaddr_in from; socklen_t fl = sizeof from;
                int fd = accept(s, (struct sockaddr*)&from, &fl);
                uint32_t m = 0;
                if (fd < 0) continue;
                setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                if (io_all(fd, &m, 4, 0, 10000) || m != PX_MAGIC) { close(fd); continue; }
                l->sock = fd;
                inet_ntop(AF_INET, &from.sin_addr, l->peer, sizeof l->peer);
            }
            const uint64_t t = now_ns();
            if (t - last_note > 60000000000ull) {
                fprintf(stderr, "k31_pexlink server: still waiting for the client on %s:%d\n", ip, port);
                last_note = t;
            }
            if (t - t0 > limit) { fprintf(stderr, "k31_pexlink server: no client within %ld ms on %s:%d\n", boot_ms, ip, port); close(s); return -1; }
        }
        close(s);
    } else {
        int fd = -1;
        while (fd < 0) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (connect(fd, (struct sockaddr*)&a, sizeof a) == 0) break;
            close(fd); fd = -1;
            if (now_ns() - t0 > limit) { fprintf(stderr, "k31_pexlink client: cannot reach the server at %s:%d\n", ip, port); return -1; }
            usleep(200000);
        }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        uint32_t m = PX_MAGIC;
        if (io_all(fd, &m, 4, 1, 10000)) { close(fd); return -1; }
        l->sock = fd;
        snprintf(l->peer, sizeof l->peer, "%s", ip);
    }
    return 0;
}

// both sides send then receive `bytes` (small: fits the socket buffers)
static int boot_exchange(k31_pexlink* l, const void* mine, void* theirs, size_t bytes, int timeout_ms) {
    if (io_all(l->sock, (void*)mine, bytes, 1, timeout_ms) || io_all(l->sock, theirs, bytes, 0, timeout_ms)) {
        fprintf(stderr, "k31_pexlink %s: no answer from the peer (%s) over the bootstrap link\n", l->role ? "server" : "client", l->peer);
        return -1;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ verbs setup
// the RoCE v2 IPv4-mapped GID entry (as roce.cpp's pick_gid); want >= 0: that index
static int pick_gid(px_rail* r, int tbl_len, long want) {
    if (want >= 0) return (int)want;
    static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    for (int i = 0; i < tbl_len && i < 256; i++) {
        union ibv_gid g;
        if (ibv_query_gid(r->ctx, PX_PORT_NUM, i, &g)) break;
        if (memcmp(g.raw, v4, 12) != 0) continue;
        char path[256], type[32] = {0};
        snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", r->name, PX_PORT_NUM, i);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        int got = fgets(type, sizeof type, f) != 0;
        fclose(f);
        if (got && strncmp(type, "RoCE v2", 7) == 0) return i;
    }
    return -1;
}

static int open_rail(k31_pexlink* l, px_rail* r, long gid_want) {
    int num = 0;
    struct ibv_device** list = ibv_get_device_list(&num);
    if (!list) { snprintf(l->err, sizeof l->err, "ibv_get_device_list: %s", strerror(errno)); return -1; }
    for (int i = 0; i < num; i++)
        if (strcmp(ibv_get_device_name(list[i]), r->name) == 0) { r->ctx = ibv_open_device(list[i]); break; }
    ibv_free_device_list(list);
    if (!r->ctx) { snprintf(l->err, sizeof l->err, "RDMA device %s not found / not openable", r->name); return -1; }
    struct ibv_port_attr pa;
    if (ibv_query_port(r->ctx, PX_PORT_NUM, &pa) || pa.state != IBV_PORT_ACTIVE) {
        snprintf(l->err, sizeof l->err, "RDMA device %s port %d not active (link down?)", r->name, PX_PORT_NUM); return -1;
    }
    r->port_mtu = (int)pa.active_mtu;
    r->lid = pa.lid;
    r->gid_index = pick_gid(r, pa.gid_tbl_len, gid_want);
    if (r->gid_index < 0 || ibv_query_gid(r->ctx, PX_PORT_NUM, r->gid_index, &r->gid)) {
        snprintf(l->err, sizeof l->err, "RDMA device %s: no RoCE v2 IPv4 GID (no IPv4 address on its netdev? set K31_PEX_GID)", r->name); return -1;
    }
    struct ibv_device_attr da;
    if (ibv_query_device(r->ctx, &da)) { snprintf(l->err, sizeof l->err, "ibv_query_device(%s) failed", r->name); return -1; }
    r->pd = ibv_alloc_pd(r->ctx);
    if (!r->pd) { snprintf(l->err, sizeof l->err, "ibv_alloc_pd(%s): %s", r->name, strerror(errno)); return -1; }
    r->mr = ibv_reg_mr(r->pd, l->region, l->region_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!r->mr) { snprintf(l->err, sizeof l->err, "ibv_reg_mr(%s, %zu bytes): %s", r->name, l->region_bytes, strerror(errno)); return -1; }
    r->sq_depth = 2 * PX_MAX_WRS + 64;
    if (r->sq_depth > da.max_qp_wr) r->sq_depth = da.max_qp_wr;
    r->cq = ibv_create_cq(r->ctx, 1024, 0, 0, 0);
    if (!r->cq) { snprintf(l->err, sizeof l->err, "ibv_create_cq(%s): %s", r->name, strerror(errno)); return -1; }
    const int inl0 = (int)env_long("K31_PEX_INLINE", 256);
    int inl = inl0;
    struct ibv_qp_init_attr at;
    for (;;) {
        memset(&at, 0, sizeof at);
        at.send_cq = r->cq; at.recv_cq = r->cq; at.qp_type = IBV_QPT_RC; at.sq_sig_all = 0;
        at.cap.max_send_wr = (uint32_t)r->sq_depth; at.cap.max_recv_wr = 1;
        at.cap.max_send_sge = 1; at.cap.max_recv_sge = 1; at.cap.max_inline_data = (uint32_t)inl;
        r->qp = ibv_create_qp(r->pd, &at);
        if (r->qp) break;
        // the provider refused: step the inline size down (16 = header + flag), then the queue depth
        if (inl > 16) { inl = inl > 48 ? inl - 32 : 16; continue; }
        if (r->sq_depth > 256) { r->sq_depth /= 2; inl = inl0; continue; }
        break;
    }
    if (!r->qp) { snprintf(l->err, sizeof l->err, "ibv_create_qp(%s): %s", r->name, strerror(errno)); return -1; }
    r->max_inline = (int)at.cap.max_inline_data < inl ? (int)at.cap.max_inline_data : inl;
    if (r->max_inline < 8) { snprintf(l->err, sizeof l->err, "%s grants only %d inline bytes", r->name, r->max_inline); return -1; }
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = PX_PORT_NUM; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    int rc = ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc) { snprintf(l->err, sizeof l->err, "ibv_modify_qp(%s, INIT): %s", r->name, strerror(rc)); return -1; }
    r->wr = new std::vector<struct ibv_send_wr>((size_t)PX_MAX_WRS);
    r->sge = new std::vector<struct ibv_sge>((size_t)PX_MAX_WRS);
    r->prog = new std::vector<uint32_t>((size_t)PX_MAX_WRS);
    return 0;
}

static int connect_rail(k31_pexlink* l, px_rail* r, const px_blob* b, int i) {
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = (enum ibv_mtu)((int)b->r[i].mtu < r->port_mtu ? (int)b->r[i].mtu : r->port_mtu);
    a.dest_qp_num = b->r[i].qpn;
    a.rq_psn = 0;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    a.ah_attr.dlid = (uint16_t)b->r[i].lid;
    a.ah_attr.port_num = PX_PORT_NUM;
    memcpy(a.ah_attr.grh.dgid.raw, b->r[i].gid, 16);
    a.ah_attr.grh.sgid_index = (uint8_t)r->gid_index;
    a.ah_attr.grh.hop_limit = 64;
    int rc = ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc) { snprintf(l->err, sizeof l->err, "ibv_modify_qp(%s, RTR): %s (peer GID unreachable from this device?)", r->name, strerror(rc)); return -1; }
    r->port_mtu = (int)a.path_mtu;
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;            // 4.096 us * 2^14 = 67 ms a try, 7 tries: a dead peer fails a write within ~0.5 s
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.sq_psn = 0;
    a.max_rd_atomic = 1;
    rc = ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                  IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc) { snprintf(l->err, sizeof l->err, "ibv_modify_qp(%s, RTS): %s", r->name, strerror(rc)); return -1; }
    return 0;
}

// ------------------------------------------------------------------------------------------------ proxy
static int drain_cq(k31_pexlink* l, px_rail* r) {
    struct ibv_wc wc[16];
    int n = ibv_poll_cq(r->cq, 16, wc);
    if (n < 0) { snprintf(l->err, sizeof l->err, "ibv_poll_cq(%s) failed", r->name); return -1; }
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            snprintf(l->err, sizeof l->err, "RDMA write on %s to the %s (%s) failed: %s (vendor 0x%x) near seq %u", r->name,
                     l->role ? "client" : "server", l->peer, ibv_wc_status_str(wc[i].status), wc[i].vendor_err, l->st_last);
            return -1;
        }
        if (wc[i].wr_id > r->done) r->done = wc[i].wr_id;
    }
    return 0;
}

// The peer process went away (exit, kill, destroy): its end of the bootstrap link closes, or its goodbye byte arrives
// (nothing else is ever sent there after the bootstrap).
static int peer_gone(k31_pexlink* l) {
    struct pollfd pf; pf.fd = l->sock; pf.events = POLLIN | POLLRDHUP; pf.revents = 0;
    return poll(&pf, 1, 0) > 0 && (pf.revents & (POLLIN | POLLRDHUP | POLLHUP | POLLERR)) != 0;
}

// One message on its rails (payload of at least stripe_min bytes over two: rail 0 takes [0, half), rail 1 the rest).
// Rail 0: payload bytes, header word {seq tag, rails, half}, then its pieces; rail 1: its pieces; when we are the server
// and the payload has at least K31_PEX_PROGRESS_MIN bytes, each piece but a rail's last is followed by that rail's
// progress word (the client streams large responses); each rail ends with its flag (signaled). One RC QP a rail keeps
// every write of a rail in order, so a flag / progress word is never seen before the bytes it covers.
static void add_wr(px_rail* r, int k, const void* src, uint32_t len, uint64_t remote, int inl, int sig) {
    struct ibv_send_wr* w = &(*r->wr)[(size_t)k];
    struct ibv_sge* g = &(*r->sge)[(size_t)k];
    memset(w, 0, sizeof *w);
    g->addr = (uint64_t)(uintptr_t)src; g->length = len; g->lkey = r->mr->lkey;
    w->sg_list = g; w->num_sge = 1; w->opcode = IBV_WR_RDMA_WRITE;
    w->send_flags = (inl ? IBV_SEND_INLINE : 0) | (sig ? IBV_SEND_SIGNALED : 0);
    w->wr.rdma.remote_addr = remote;
    w->wr.rdma.rkey = r->peer_rkey;
    w->next = sig ? 0 : w + 1;
}

static int post_msg(k31_pexlink* l, uint32_t seq, uint32_t bytes) {
    if (bytes > l->send_max) {
        snprintf(l->err, sizeof l->err, "bad doorbell seq %u: %u bytes > %zu", seq, bytes, l->send_max);
        return -1;
    }
    const int nr = l->use_rails > 1 && bytes >= l->stripe_min ? 2 : 1;
    uint64_t half = nr == 2 ? (((uint64_t)bytes / 2 + 4095) & ~(uint64_t)4095) : bytes;
    if (half > bytes) half = bytes;
    const int progress = l->role == K31_PEX_SERVER && bytes >= K31_PEX_PROGRESS_MIN;
    const uint8_t* send = l->region + l->send_off;
    uint32_t hdr[2] = {bytes, ((seq & 0xffu) << 24) | ((uint32_t)nr << 22) | (uint32_t)(nr == 2 ? half >> 12 : 0)}, flagv = seq;
    for (int ri = nr - 1; ri >= 0; ri--) {                 // rail 1 first: its share starts while rail 0 is posted
        px_rail* r = &l->rail[ri];
        const uint64_t lo = ri == 0 ? 0 : half, hi = ri == 0 ? half : bytes;
        const int wpp = progress ? 2 : 1;                  // work requests a piece
        uint64_t piece = l->piece;
        const uint64_t maxp = (uint64_t)((r->sq_depth / 2 - 8) / wpp);   // a message fills at most half the send queue
        if (hi > lo && (hi - lo + piece - 1) / piece > maxp) piece = (((hi - lo + maxp - 1) / maxp) + 4095) & ~(uint64_t)4095;
        const int pieces = hi > lo ? (int)((hi - lo + piece - 1) / piece) : 0;
        const int nw = (ri == 0 ? 2 : 0) + pieces + (progress && pieces > 1 ? pieces - 1 : 0) + 1;
        if (r->posted - r->done + (uint64_t)nw > (uint64_t)r->sq_depth) {
            const uint64_t t0 = now_ns();
            while (r->posted - r->done + (uint64_t)nw > (uint64_t)r->sq_depth) {
                if (drain_cq(l, r)) return -1;
                if (!l->running) { snprintf(l->err, sizeof l->err, "proxy stopped with writes on %s in flight", r->name); return -1; }
                if (now_ns() - t0 > l->dev.timeout_ns) {
                    snprintf(l->err, sizeof l->err, "the %s (%s) acknowledges no RDMA writes on %s (seq %u)", l->role ? "client" : "server", l->peer, r->name, seq);
                    return -1;
                }
            }
        }
        const uint64_t fl = r->peer_addr + PX_FLAG_OFF;
        uint32_t* pv = r->prog->data();
        int k = 0;
        if (ri == 0) {
            add_wr(r, k++, &hdr[0], 4, fl + 4 * K31_PEX_FL_BYTES, 1, 0);
            add_wr(r, k++, &hdr[1], 4, fl + 4 * K31_PEX_FL_HDR, 1, 0);
        }
        for (int p = 0; p < pieces; p++) {
            const uint64_t o = lo + (uint64_t)p * piece, len = hi - o < piece ? hi - o : piece;
            add_wr(r, k++, send + o, (uint32_t)len, r->peer_addr + PX_RECV_OFF + o, (int)len <= r->max_inline, 0);
            if (progress && p + 1 < pieces) {
                pv[p] = (uint32_t)(o + len - lo);
                add_wr(r, k++, &pv[p], 4, fl + 4 * (ri == 0 ? K31_PEX_FL_PROG0 : K31_PEX_FL_PROG1), 1, 0);
            }
        }
        add_wr(r, k++, &flagv, 4, fl + 4 * (ri == 0 ? K31_PEX_FL_FLAG0 : K31_PEX_FL_FLAG1), 1, 1);
        r->posted += (uint64_t)k;
        (*r->wr)[(size_t)k - 1].wr_id = r->posted;
        struct ibv_send_wr* bad = 0;
        int rc = ibv_post_send(r->qp, r->wr->data(), &bad);
        if (rc) { snprintf(l->err, sizeof l->err, "ibv_post_send(%s, %d WRs): %s", r->name, k, strerror(rc)); return -1; }
        l->st_wrs += (uint64_t)k;
    }
    l->st_msgs++;
    l->st_bytes += bytes;
    l->st_last = seq;
    return 0;
}

// One core for the proxy: K31_PEX_CPU = N, or (auto, -2) the highest-index fastest core after skipping one (GB10: the
// X925 cores 19, 18, ..: k31_roce's proxy takes 19), each further link of the process one core further down; -1 = not
// pinned. Two spinning proxies on one core cost each other whole scheduler slices (roce README).
static int px_instances;
static void pin_proxy(k31_pexlink* l, int instance) {
    int cpu = l->cpu >= 0 ? l->cpu - instance : -1;
    const int chosen = k31_cores_proxy(1, instance);      // host/cores.h (-2: K31_PEX_CPU / the old rule)
    if (chosen != -2) cpu = chosen;
    else if (l->cpu == -2) {
        cpu_set_t allowed;
        long best = -1;
        long freq[CPU_SETSIZE];
        if (sched_getaffinity(0, sizeof allowed, &allowed)) return;
        for (int i = 0; i < CPU_SETSIZE; i++) {
            freq[i] = -1;
            if (!CPU_ISSET(i, &allowed)) continue;
            char path[128]; long f = 0;
            snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
            FILE* fp = fopen(path, "r");
            if (fp) { if (fscanf(fp, "%ld", &f) != 1) f = 0; fclose(fp); }
            freq[i] = f;
            if (f > best) best = f;
        }
        int skip = 1 + instance;
        for (int i = CPU_SETSIZE - 1; i >= 0 && cpu < 0; i--)
            if (freq[i] == best && skip-- == 0) cpu = i;
    }
    l->cpu_used = -1;
    if (cpu < 0) return;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    if (rc == 0) { l->cpu_used = cpu; return; }
    // no longer silent (as k31_roce's pin_proxy)
    fprintf(stderr, "k31_pexlink %s: proxy: pinning to cpu %d failed (%s)%s\n", l->role ? "server" : "client", cpu, strerror(rc),
            k31_cores_strict() ? ", stopping (K31_ENGINE_CORES / K31_PROXY_CORES / K31_PIN_STRICT)" : ", it runs unpinned");
    if (k31_cores_strict()) _exit(71);
}

// One turn of the proxy loop: post the next doorbell if it rang (1), else the periodic work (CQs, peer check every
// 5 ms, error report) every 1024 idle turns (0); -1 = the link failed. naps: the own thread naps when idle (hosted: the
// host's loop decides).
static int px_turn(k31_pexlink* l, int naps) {
    uint64_t* ring = (uint64_t*)(l->region + PX_RING_OFF);
    const uint64_t a = __atomic_load_n(ring + (l->px_next % K31_PEX_RING), __ATOMIC_ACQUIRE);
    if ((uint32_t)a != l->px_next) {
        if ((++l->px_spins & 1023u) == 0) {
            for (int r = 0; r < l->nrails; r++)
                if (drain_cq(l, &l->rail[r])) { link_fail(l); return -1; }
            const uint64_t t = now_ns();
            if (t - l->px_last_sock > 5000000ull) {
                l->px_last_sock = t;
                if (peer_gone(l)) {
                    snprintf(l->err, sizeof l->err, "the %s (%s) closed the link (exited, killed or destroyed it)", l->role ? "client" : "server", l->peer);
                    link_fail(l); return -1;
                }
                if (!l->reported && px_err(l)[0]) {
                    char m[512];
                    k31_pexlink_status(l, m, sizeof m);
                    fprintf(stderr, "k31_pexlink %s: %s\n", l->role ? "server" : "client", m);
                    l->reported = 1;
                }
            }
            if (naps && t - l->px_idle_since > l->idle_ns) {
                const uint64_t ns = l->park_ns && t - l->px_idle_since > l->park_ns ? l->park_nap_ns : 50000ull;
                struct timespec nap = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
                nanosleep(&nap, 0);
            }
        }
        return 0;
    }
    const uint64_t t0 = now_ns();
    if (post_msg(l, l->px_next, (uint32_t)(a >> 32))) { link_fail(l); return -1; }
    l->st_db_ns = t0;
    l->px_idle_since = now_ns();
    l->st_post_ns = l->px_idle_since - t0;
    l->px_next = nxt(l->px_next);
    l->px_spins = 0;
    return 1;
}

static void* proxy_main(void* arg) {
    k31_pexlink* l = (k31_pexlink*)arg;
    pin_proxy(l, __atomic_fetch_add(&px_instances, 1, __ATOMIC_RELAXED));
    __atomic_store_n(&l->started, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&l->running, __ATOMIC_RELAXED))
        if (px_turn(l, 1) < 0) return 0;
    return 0;
}

// hosted proxy (k31_pexlink_init_hosted): the host's proxy calls this in its idle turns
int k31_pexlink_poll(void* arg) {
    k31_pexlink* l = (k31_pexlink*)arg;
    if (!l || !__atomic_load_n(&l->running, __ATOMIC_ACQUIRE) || l->failed) return -1;
    return px_turn(l, 0);
}

// ------------------------------------------------------------------------------------------------ API
static void release(k31_pexlink* l) {
    __atomic_store_n(&l->running, 0, __ATOMIC_RELEASE);
    if (l->started && !l->hosted) pthread_join(l->thread, 0);
    l->started = 0;
    for (int i = 0; i < K31_PEX_MAX_RAILS; i++) {
        px_rail* r = &l->rail[i];
        if (r->qp) ibv_destroy_qp(r->qp);
        if (r->cq) ibv_destroy_cq(r->cq);
        if (r->mr) ibv_dereg_mr(r->mr);
        if (r->pd) ibv_dealloc_pd(r->pd);
        if (r->ctx) ibv_close_device(r->ctx);
        delete r->wr; delete r->sge; delete r->prog;
    }
    if (l->region) { cudaHostUnregister(l->region); munmap(l->region, l->region_bytes); }
    if (l->trace) cudaFreeHost(l->trace);
    if (l->dstate) cudaFree(l->dstate);
    if (l->sock >= 0) close(l->sock);
    free(l);
}

static int pexlink_init(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port, size_t req_max,
                        size_t res_max, int hosted);
int k31_pexlink_init(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port, size_t req_max,
                     size_t res_max) {
    return pexlink_init(out, role, dev, server_ip, port, req_max, res_max, 0);
}
int k31_pexlink_init_hosted(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port, size_t req_max,
                            size_t res_max) {
    return pexlink_init(out, role, dev, server_ip, port, req_max, res_max, 1);
}
static int pexlink_init(k31_pexlink** out, int role, const char* dev, const char* server_ip, int port, size_t req_max,
                        size_t res_max, int hosted) {
    if (!out) return K31_PEX_ERR_ARG;
    *out = 0;
    if ((role != K31_PEX_CLIENT && role != K31_PEX_SERVER) || !dev || !*dev || !server_ip || port <= 0 || port > 65535 ||
        req_max == 0 || res_max == 0 || req_max > K31_PEX_MAX_BYTES || res_max > K31_PEX_MAX_BYTES)
        return K31_PEX_ERR_ARG;
    k31_pexlink* l = (k31_pexlink*)calloc(1, sizeof(k31_pexlink));
    if (!l) return K31_PEX_ERR_INIT;
    l->sock = -1;
    l->role = role;
    const char* who = role ? "server" : "client";
    // rails: "a" or "a,b"
    {
        const char* p = dev;
        while (*p && l->nrails < K31_PEX_MAX_RAILS) {
            const char* e = strchr(p, ',');
            size_t n = e ? (size_t)(e - p) : strlen(p);
            if (n == 0 || n >= sizeof l->rail[0].name) { free(l); return K31_PEX_ERR_ARG; }
            memcpy(l->rail[l->nrails].name, p, n);
            l->rail[l->nrails].name[n] = 0;
            l->nrails++;
            p = e ? e + 1 : p + n;
            if (e && !*p) { free(l); return K31_PEX_ERR_ARG; }
        }
        if (*p) { free(l); return K31_PEX_ERR_ARG; }
    }
    l->use_rails = l->nrails;
    l->req_max = req_max; l->res_max = res_max;
    l->send_max = role == K31_PEX_CLIENT ? req_max : res_max;
    l->recv_max = role == K31_PEX_CLIENT ? res_max : req_max;
    l->piece = ((size_t)env_long("K31_PEX_PIECE", 1 << 20) + 4095) & ~(size_t)4095;
    if (l->piece < PX_PIECE_MIN) l->piece = PX_PIECE_MIN;
    // Default 256 KB: keeps small Decode packets (M <= 16, <= 231 KB) single-doorbell on the shared RoCE
    // proxy thread while striping all multi-row Prefill transfers (>= 256 KB) across both ConnectX-7 200GbE rails.
    l->stripe_min = (size_t)env_long("K31_PEX_STRIPE_MIN", 262144);
    if (l->stripe_min < 32768) l->stripe_min = 32768;
    l->max_blocks = (int)env_long("K31_PEX_BLOCKS", 48);
    if (l->max_blocks < 1) l->max_blocks = 1;
    if (l->max_blocks > 96) l->max_blocks = 96;
    l->cpu = (int)env_long("K31_PEX_CPU", -2);
    l->spin_ns = (uint64_t)env_long("K31_PEX_SPIN_US", 2000) * 1000ull;
    l->idle_ns = (uint64_t)env_long("K31_PEX_IDLE_MS", 1000) * 1000000ull;
    l->park_ns = (uint64_t)env_long("K31_PARK_MS", 0) * 1000000ull;
    l->yield_mul = (uint64_t)env_long("K31_PEX_YIELD", 10);
    l->nap_ns = (uint64_t)env_long("K31_PEX_NAP_US", 20) * 1000ull;
    l->slack_ns = (uint64_t)env_long("K31_PEX_SLACK_NS", 0);
    l->park_nap_ns = (uint64_t)env_long("K31_PARK_NAP_US", 1000) * 1000ull;
    if (l->park_nap_ns < 20000ull) l->park_nap_ns = 20000ull;
    l->verbose = (int)env_long("K31_PEX_VERBOSE", 0);
    long tmo = env_long("K31_PEX_TIMEOUT_MS", 30000);
    if (tmo < 1) tmo = 1;
    long dwait = env_long("K31_PEX_DEV_WAIT_MS", 0);
    long boot_ms = env_long("K31_PEX_BOOT_MS", 300000);

    // pinned region: control page(s), incoming payload, outgoing payload; anonymous 2 MiB-aligned THP memory registered
    // with CUDA and with every rail's NIC
    const size_t rin = (l->recv_max + 65535) & ~(size_t)65535, rout = (l->send_max + 65535) & ~(size_t)65535;
    l->send_off = PX_RECV_OFF + rin;
    l->region_bytes = (l->send_off + rout + ((size_t)2 << 20) - 1) & ~(((size_t)2 << 20) - 1);
    void* p = mmap(0, l->region_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "k31_pexlink %s: mmap %zu: %s\n", who, l->region_bytes, strerror(errno)); l->region = 0; release(l); return K31_PEX_ERR_INIT; }
    madvise(p, l->region_bytes, MADV_HUGEPAGE);
    memset(p, 0, l->region_bytes);
    l->region = (uint8_t*)p;
    if (cudaHostRegister(p, l->region_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        fprintf(stderr, "k31_pexlink %s: cudaHostRegister(%zu bytes) failed\n", who, l->region_bytes);
        munmap(p, l->region_bytes); l->region = 0; release(l); return K31_PEX_ERR_CUDA;
    }
    if (cudaHostGetDevicePointer((void**)&l->dregion, p, 0) != cudaSuccess || cudaMalloc((void**)&l->dstate, 64) != cudaSuccess ||
        cudaMemset(l->dstate, 0, 64) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "k31_pexlink %s: CUDA setup failed\n", who);
        release(l); return K31_PEX_ERR_CUDA;
    }
    k31_pex_dev* d = &l->dev;
    d->ring = (uint64_t*)(l->dregion + PX_RING_OFF);
    d->err = (uint32_t*)(l->dregion + PX_ERR_OFF);
    d->abort_word = (uint32_t*)(l->dregion + PX_ABORT_OFF);
    d->flag = (uint32_t*)(l->dregion + PX_FLAG_OFF);
    d->consumed = (uint32_t*)(l->dregion + PX_CONS_OFF);
    d->recv = l->dregion + PX_RECV_OFF;
    d->send = l->dregion + l->send_off;
    d->dstate = l->dstate;
    d->send_max = l->send_max; d->recv_max = l->recv_max;
    d->timeout_ns = (uint64_t)tmo * 1000000ull;
    d->dev_wait_ns = dwait > 0 ? (uint64_t)dwait * 1000000ull : 0;
    d->pdl = (int)env_long("K31_PEX_PDL", 1);
    d->stream_min = (uint64_t)env_long("K31_PEX_STREAM_MIN", 4 << 20);
    d->chunk = ((uint64_t)env_long("K31_PEX_CHUNK", 1 << 20) + 4095) & ~(uint64_t)4095;
    if (d->chunk < 65536) d->chunk = 65536;
    if (env_long("K31_PEX_TRACE", 0)) {
        if (cudaHostAlloc((void**)&l->trace, (size_t)K31_PEX_TRACE_N * 32, cudaHostAllocMapped) != cudaSuccess) { release(l); return K31_PEX_ERR_CUDA; }
        memset(l->trace, 0, (size_t)K31_PEX_TRACE_N * 32);
        uint64_t* dt = 0;
        cudaHostGetDevicePointer((void**)&dt, l->trace, 0);
        d->trace = dt;
    }

    // rails
    {
        long gw[K31_PEX_MAX_RAILS] = {-1, -1};
        const char* gs = getenv("K31_PEX_GID");
        if (gs && *gs) {
            char* e = 0;
            gw[0] = strtol(gs, &e, 0);
            if (e && *e == ',') gw[1] = strtol(e + 1, 0, 0);
        }
        for (int i = 0; i < l->nrails; i++)
            if (open_rail(l, &l->rail[i], gw[i])) { fprintf(stderr, "k31_pexlink %s: %s\n", who, l->err); release(l); return K31_PEX_ERR_INIT; }
    }
    if (boot_connect(l, server_ip, port, boot_ms)) { release(l); return K31_PEX_ERR_INIT; }
    px_blob mine, peer;
    memset(&mine, 0, sizeof mine);
    mine.magic = PX_MAGIC; mine.role = (uint32_t)role; mine.nrails = (uint32_t)l->nrails;
    mine.req_max = req_max; mine.res_max = res_max;
    mine.addr = (uint64_t)(uintptr_t)l->region;
    for (int i = 0; i < l->nrails; i++) {
        mine.r[i].qpn = l->rail[i].qp->qp_num; mine.r[i].rkey = l->rail[i].mr->rkey;
        mine.r[i].mtu = (uint32_t)l->rail[i].port_mtu; mine.r[i].lid = (uint32_t)l->rail[i].lid;
        memcpy(mine.r[i].gid, l->rail[i].gid.raw, 16);
    }
    if (boot_exchange(l, &mine, &peer, sizeof mine, 30000)) { release(l); return K31_PEX_ERR_INIT; }
    if (peer.magic != PX_MAGIC || peer.role != (uint32_t)(1 - role) || peer.nrails != (uint32_t)l->nrails ||
        peer.req_max != req_max || peer.res_max != res_max) {
        fprintf(stderr, "k31_pexlink %s: the peer (%s) disagrees: role %u, rails %u / %d, req_max %llu / %zu, res_max %llu / %zu\n",
                who, l->peer, peer.role, peer.nrails, l->nrails, (unsigned long long)peer.req_max, req_max,
                (unsigned long long)peer.res_max, res_max);
        release(l); return K31_PEX_ERR_INIT;
    }
    for (int i = 0; i < l->nrails; i++) {
        l->rail[i].peer_addr = peer.addr;
        l->rail[i].peer_rkey = peer.r[i].rkey;
        if (connect_rail(l, &l->rail[i], &peer, i)) { fprintf(stderr, "k31_pexlink %s: %s\n", who, l->err); release(l); return K31_PEX_ERR_INIT; }
    }
    uint8_t one = 1, theirs = 0;                // both QPs in RTS before anyone posts
    if (boot_exchange(l, &one, &theirs, 1, 30000)) { release(l); return K31_PEX_ERR_INIT; }
    l->px_next = 1; l->px_spins = 0; l->px_idle_since = l->px_last_sock = now_ns();
    l->hosted = hosted;
    l->running = 1;
    if (hosted) { l->cpu_used = -3; __atomic_store_n(&l->started, 1, __ATOMIC_RELEASE); }      // -3: the host's proxy core
    else if (pthread_create(&l->thread, 0, proxy_main, l)) { l->running = 0; release(l); return K31_PEX_ERR_INIT; }
    for (int i = 0; i < 20000 && !__atomic_load_n(&l->started, __ATOMIC_ACQUIRE); i++) usleep(100);
    l->started = 1;
    if (boot_exchange(l, &one, &theirs, 1, 30000)) { release(l); return K31_PEX_ERR_INIT; }
    fprintf(stderr, "k31_pexlink %s: up, peer %s, %d rail(s) %s%s%s gid %d%s, mtu %d, inline %d B, piece %zu B, region %.1f MiB "
                "(req %zu / res %zu B max), proxy cpu %d, timeout %ld ms, host == device pointers: %s\n",
                who, l->peer, l->nrails, l->rail[0].name, l->nrails > 1 ? "," : "", l->nrails > 1 ? l->rail[1].name : "",
                l->rail[0].gid_index, l->nrails > 1 ? (l->rail[1].gid_index == l->rail[0].gid_index ? "" : "/..") : "",
                128 << l->rail[0].port_mtu, l->rail[0].max_inline, l->piece, l->region_bytes / 1048576.0, req_max, res_max,
                l->cpu_used, tmo, l->dregion == l->region ? "yes" : "no");
    *out = l;
    return 0;
}

void k31_pexlink_destroy(k31_pexlink* l) {
    if (!l) return;
    set_abort(l);                               // no kernel of ours may keep spinning on this memory
    cudaDeviceSynchronize();
    __atomic_store_n(&l->running, 0, __ATOMIC_RELEASE);
    if (l->hosted) usleep(20000);               // the host's proxy sees running = 0 (poll returns -1) and drops the link
    else if (l->started) pthread_join(l->thread, 0);
    l->started = 0;
    // let our last writes be acknowledged before the goodbye (the peer tears its QP down after it)
    const uint64_t t0 = now_ns();
    for (int i = 0; i < l->nrails; i++) {
        px_rail* r = &l->rail[i];
        while (r->done < r->posted && now_ns() - t0 < 500000000ull && !l->failed)
            if (drain_cq(l, r)) break;
    }
    if (l->sock >= 0) {
        uint8_t bye = 'B', got = 0;
        if (io_all(l->sock, &bye, 1, 1, 1000) == 0) io_all(l->sock, &got, 1, 0, PX_BYE_MS);
    }
    release(l);
}

static int status_msg(k31_pexlink* l, char* msg, size_t len) {
    volatile uint32_t* e = px_err(l);
    const uint32_t code = e[0], seq = e[1], tag = e[2], ms = e[3], det = e[4];
    if (!code) { snprintf(msg, len, "%s", l->err); return 0; }
    const char* what = tag == 0x51 ? "send_res" : tag == 0x52 ? "send_req" : tag == 0x61 ? "recv_add" : tag == 0x62 ? "recv_add" :
                       tag == 0x63 ? "recv_add" : tag == 0x71 || tag == 0x72 ? "wait_req_dev" : "kernel";
    if (code == K31_PEX_E_TIMEOUT)
        snprintf(msg, len, "%s seq %u timed out after %u ms waiting for the %s (%s)%s", what, seq, ms, l->role ? "client" : "server", l->peer,
                 det ? " (rail 0 complete, rail 1 missing)" : "");
    else if (code == K31_PEX_E_ABORT)
        snprintf(msg, len, "%s seq %u aborted after %u ms: %s", what, seq, ms, l->failed ? l->err : "link destroyed");
    else if (code == K31_PEX_E_SIZE)
        snprintf(msg, len, "%s seq %u: the message has %u bytes, %s", what, seq, det, tag == 0x62 ? "not n * 4" : "more than the receive area");
    else if (tag == 0x51)
        snprintf(msg, len, "send_res: no unanswered request (taken %u, answered %u)", seq, det);
    else if (tag == 0x52)
        snprintf(msg, len, "send_req seq %u before the response to the previous request was consumed (consumed %u)", seq, det);
    else
        snprintf(msg, len, "recv_add without a new request (last request %u, consumed %u)", seq, det);
    return 0;
}

int k31_pexlink_status(k31_pexlink* l, char* msg, size_t len) {
    if (!l) return K31_PEX_ERR_ARG;
    if (!dead(l)) { if (msg && len) msg[0] = 0; return 0; }
    if (msg && len) status_msg(l, msg, len);
    return K31_PEX_ERR_DEAD;
}

int k31_pexlink_send_req(k31_pexlink* l, const void* src, size_t bytes, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (bytes == 0 || !src) return K31_PEX_ERR_ARG;
    if (bytes > l->send_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_send(&l->dev, src, bytes, 0, l->max_blocks, s, 0);
}

int k31_pexlink_recv_add_f32(k31_pexlink* l, float* y, size_t n, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (n * 4 > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_add(&l->dev, y, n, l->max_blocks, s, 0);
}

int k31_pexlink_recv_add_bf16(k31_pexlink* l, float* y, size_t n, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (n * 2 > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_add_e(&l->dev, y, n, 2, l->max_blocks, s, 0);
}

int k31_pexlink_recv_scatter_add_bf16(k31_pexlink* l, float* y, const int32_t* rows, size_t nrows, uint32_t D, cudaStream_t s) {
    if (!l || !rows) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (nrows * D * 2 > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_add_map(&l->dev, y, nrows * D, 2, rows, D, l->max_blocks, s, 0);
}

extern "C" int k31_pex_dev_send_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t hdr_bytes, size_t row_bytes, cudaStream_t s);
extern "C" int k31_pex_dev_recv_wait_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s);
extern "C" int k31_pex_dev_recv_done_dyn(const k31_pex_dev* g, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s);

extern "C" int k31_pexlink_send_req_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t hdr_bytes, size_t row_bytes, cudaStream_t s) {
    if (!l || !cnt_d) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    return k31_pex_dev_send_dyn(&l->dev, cnt_d, hdr_bytes, row_bytes, s);
}

extern "C" int k31_pexlink_recv_wait_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s) {
    if (!l || !cnt_d) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    return k31_pex_dev_recv_wait_dyn(&l->dev, cnt_d, row_bytes, extra_bytes, s);
}

extern "C" int k31_pexlink_recv_done_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s) {
    if (!l || !cnt_d) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    return k31_pex_dev_recv_done_dyn(&l->dev, cnt_d, row_bytes, extra_bytes, s);
}

int k31_pexlink_recv_wait_only(k31_pexlink* l, size_t bytes, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (bytes > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_wait(&l->dev, bytes, s);
}

int k31_pexlink_recv_mark_done(k31_pexlink* l, size_t bytes, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (bytes > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_done(&l->dev, bytes, s);
}

int k31_pexlink_send_req_if(k31_pexlink* l, const void* src, size_t bytes, const uint32_t* d_cond, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (bytes == 0 || !src || !d_cond) return K31_PEX_ERR_ARG;
    if (bytes > l->send_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_send(&l->dev, src, bytes, 0, l->max_blocks, s, d_cond);
}

int k31_pexlink_recv_add_f32_if(k31_pexlink* l, float* y, size_t n, const uint32_t* d_cond, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_CLIENT) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (!d_cond) return K31_PEX_ERR_ARG;
    if (n * 4 > l->recv_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_recv_add(&l->dev, y, n, l->max_blocks, s, d_cond);
}

int k31_pexlink_send_res(k31_pexlink* l, const void* src, size_t bytes, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_SERVER) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    if (bytes > l->send_max) return K31_PEX_ERR_SIZE;
    return k31_pex_dev_send(&l->dev, bytes ? src : 0, bytes, 1, l->max_blocks, s, 0);
}

int k31_pexlink_wait_req_dev(k31_pexlink* l, cudaStream_t s) {
    if (!l) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_SERVER) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    return k31_pex_dev_wait_req(&l->dev, s);
}

// Spin on the pinned flag (one cache line the NIC writes) for spin_ns, then back off: sched_yield for 10 x spin_ns,
// then 20 us naps. Dead link / client gone: checked every 256 polls while spinning and at every back-off step.
int k31_pexlink_wait_req(k31_pexlink* l, const void** req, size_t* bytes, int timeout_ms) {
    if (!l || !req || !bytes) return K31_PEX_ERR_ARG;
    if (l->role != K31_PEX_SERVER) return K31_PEX_ERR_ROLE;
    if (dead(l)) return K31_PEX_ERR_DEAD;
    volatile uint32_t* f = px_flag(l);
    volatile uint32_t* cons = px_cons(l);
    const uint32_t want = nxt(__atomic_load_n((uint32_t*)cons, __ATOMIC_ACQUIRE));
    const uint64_t t0 = now_ns(), limit = timeout_ms >= 0 ? (uint64_t)timeout_ms * 1000000ull : ~0ull;
    static thread_local int slack_set;
    if (l->slack_ns && !slack_set) { prctl(PR_SET_TIMERSLACK, (unsigned long)l->slack_ns, 0, 0, 0); slack_set = 1; }   // naps of nap_ns, not +50 us
    uint64_t polls = 0, seen = 0;
    uint32_t rails = 0;
    for (;;) {
        polls++;
        if (!seen && __atomic_load_n((uint32_t*)&f[K31_PEX_FL_FLAG0], __ATOMIC_ACQUIRE) == want) {
            seen = now_ns();
            rails = (__atomic_load_n((uint32_t*)&f[K31_PEX_FL_HDR], __ATOMIC_ACQUIRE) >> 22) & 3u;
        }
        if (seen && (rails < 2 || __atomic_load_n((uint32_t*)&f[K31_PEX_FL_FLAG1], __ATOMIC_ACQUIRE) == want)) break;
        if ((polls & 255u) == 0) {
            const uint64_t t = now_ns();
            if (dead(l)) return K31_PEX_ERR_DEAD;
            if (t - t0 > limit) return K31_PEX_ERR_TIMEOUT;
            if (t - t0 > l->spin_ns) {
                if (t - t0 < l->yield_mul * l->spin_ns) sched_yield();
                else {
                    const uint64_t ns = l->park_ns && t - t0 > l->park_ns ? l->park_nap_ns : l->nap_ns;     // K31_PARK_MS, K31_PEX_NAP_US
                    struct timespec nap = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
                    nanosleep(&nap, 0);
                }
                polls |= 255u;                  // check again after the next poll
            }
        }
    }
    const uint32_t b = __atomic_load_n((uint32_t*)&f[K31_PEX_FL_BYTES], __ATOMIC_ACQUIRE);
    if ((size_t)b > l->recv_max) {
        snprintf(l->err, sizeof l->err, "request seq %u has %u bytes > req_max %zu", want, b, l->recv_max);
        link_fail(l);
        return K31_PEX_ERR_DEAD;
    }
    __atomic_store_n((uint32_t*)&cons[1], b, __ATOMIC_RELAXED);
    __atomic_store_n((uint32_t*)&cons[0], want, __ATOMIC_RELEASE);
    *req = l->dev.recv;
    *bytes = b;
    const uint64_t t = now_ns();
    l->w_seen_at = seen; l->w_seen_ns = t - seen; l->w_polls = polls; l->w_total_ns = t - t0;
    return 0;
}

void* k31_pexlink_send_ptr(k31_pexlink* l) { return l ? (void*)l->dev.send : 0; }
const void* k31_pexlink_recv_ptr(k31_pexlink* l) { return l ? (const void*)l->dev.recv : 0; }
const uint32_t* k31_pexlink_req_bytes_dev(k31_pexlink* l) { return l ? l->dev.consumed + 1 : 0; }

long k31_pexlink_tune(k31_pexlink* l, int what, long value) {
    long old = -1;
    if (!l) return old;
    if (what == K31_PEX_TUNE_PIECE) { old = (long)l->piece; if (value >= (long)PX_PIECE_MIN) l->piece = ((size_t)value + 4095) & ~(size_t)4095; }
    if (what == K31_PEX_TUNE_STRIPE_MIN) { old = (long)l->stripe_min; if (value >= 32768) l->stripe_min = (size_t)value; }
    if (what == K31_PEX_TUNE_BLOCKS) { old = l->max_blocks; if (value >= 1 && value <= 96) l->max_blocks = (int)value; }
    if (what == K31_PEX_TUNE_SPIN_US) { old = (long)(l->spin_ns / 1000); if (value >= 0) l->spin_ns = (uint64_t)value * 1000ull; }
    if (what == K31_PEX_TUNE_RAILS) { old = l->use_rails; if (value >= 1 && value <= l->nrails) l->use_rails = (int)value; }
    if (what == K31_PEX_TUNE_STREAM_MIN) { old = (long)l->dev.stream_min; if (value >= 0) l->dev.stream_min = (uint64_t)value; }
    if (what == K31_PEX_TUNE_CHUNK) { old = (long)l->dev.chunk; if (value >= 65536) l->dev.chunk = ((uint64_t)value + 4095) & ~(uint64_t)4095; }
    return old;
}

uint64_t k31_pexlink_stat(k31_pexlink* l, int which) {
    if (!l) return 0;
    switch (which) {
    case 0: return l->st_msgs;
    case 1: return l->st_wrs;
    case 2: return (uint64_t)l->nrails;
    case 3: return l->st_last;
    case 4: return l->st_bytes;
    case 5: return l->w_seen_ns;
    case 6: return l->w_polls;
    case 7: return l->w_total_ns;
    case 8: return l->w_seen_at;
    case 9: return l->st_db_ns;
    case 10: return l->st_post_ns;
    case 11: return (uint64_t)(128 << l->rail[0].port_mtu);
    case 12: return (uint64_t)l->rail[0].max_inline;
    default: return 0;
    }
}

int k31_pexlink_trace(k31_pexlink* l, uint32_t seq, uint64_t out[4]) {
    if (!l || !l->trace) return K31_PEX_ERR_ARG;
    const volatile uint64_t* t = l->trace + (size_t)(seq % K31_PEX_TRACE_N) * 4;
    for (int i = 0; i < 4; i++) out[i] = t[i];
    return 0;
}
