// roce.cpp: host side of the k31 RoCE collectives (host/roce.h): TCP bootstrap, verbs setup (one RC QP a peer on one
// RDMA device), the proxy thread that turns the GPU's doorbell descriptors into RDMA writes, error reporting.
// Better C: plain structs + free functions, no classes with methods / templates / lambdas / exceptions.
#include "roce.h"
#include "k31_roce12.cuh"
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
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <infiniband/verbs.h>
#include <vector>

#define RC_PORT_NUM      1
#define RC_MAX_HCAS      4          // up to 4 RDMA devices (2 ConnectX-7 ports x 2 PCIe halves)
#define RC_SQ_DEPTH      512        // work requests a QP
#define RC_SIG_WRS       16         // work requests a QP between signaled flag writes
#define RC_SIG_MAX       8          // signaled writes in flight a QP (<= 9 * (16 + 10) WRs < 512)
#define RC_MAX_PIECES    8          // inline pieces of one small broadcast payload
#define RC_RING_OFF      0
#define RC_ERR_OFF       2048       // after the descriptor ring (K31_ROCE_RING x 16 bytes)
#define RC_ABORT_OFF     3072
#define RC_RELAY_HDR_OFF 3200       // ring4 relay headers [SLOTS][2] x 32 B ([3200, 3328) < RC_FLAG_OFF)
#define RC_FLAG_OFF      K31_ROCE_FLAG_OFF
#define RC_RECV_OFF      K31_ROCE_RECV_OFF
#define RC_BOOT_MS       300000     // bootstrap waits (connect / accept / exchange)
#define RC_MAX_PROXY     8          // proxy threads (K31_ROCE_PROXIES), each owns peers k = 1+t, 1+t+T, ...
#define RC_ASIG_MAX      48         // asynchronous operations: signaled flag writes in flight a QP
#define RC_AWR           0x8000000000000000ull   // wr_id bit of an asynchronous operation's writes (low bits: slot)
#define RC_ACTRL         8192       // async region: flag lines [K31_ROCE_ASLOTS][2][64 B] (5 KiB), then the slots' areas

#if defined(__aarch64__)
#define RC_FROM_DEV_BARRIER() __asm__ volatile("dmb osh" ::: "memory")
#else
#define RC_FROM_DEV_BARRIER() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#endif

static_assert(K31_ROCE_RING * 16 <= RC_ERR_OFF, "descriptor ring overlaps the error record");
static_assert(RC_RELAY_HDR_OFF + K31_ROCE_SLOTS * 2 * 32 <= RC_FLAG_OFF, "relay headers overlap flag lines");
static_assert(K31_ROCE_ASLOTS * 2 * K31_ROCE_FLAG_LINE <= RC_ACTRL, "async flag lines overlap the slots");
static_assert(2 * K31_ROCE_ASLOTS + 2 <= K31_ROCE_RING, "too many async slots for the descriptor ring");

struct rc_relay_hdr {
    uint32_t len;
    uint32_t dst_off;
    uint32_t from_rel;
    volatile uint32_t seq;
    uint32_t pad[4];
};
static_assert(sizeof(rc_relay_hdr) == 32, "rc_relay_hdr size must be 32 bytes");

struct rc_ablob { uint64_t addr; uint32_t rkey, bytes; };      // async region of a rank
struct rc_blob {                  // what a rank tells the others (supports 1..4 HCAs + IPv4 subnet matching)
    uint32_t rank, n_hca;
    uint64_t addr;
    uint32_t rkey[RC_MAX_HCAS];
    uint32_t mtu[RC_MAX_HCAS];
    uint16_t lid[RC_MAX_HCAS];
    uint8_t  prefix[RC_MAX_HCAS];
    int8_t   gid_v2[RC_MAX_HCAS];
    uint32_t ipv4[RC_MAX_HCAS];   // network byte order
    uint8_t  gid[RC_MAX_HCAS][16];
    uint32_t qpn[RC_MAX_HCAS][K31_ROCE_MAX_WORLD];
};

struct rc_hca {
    char name[32];
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_mr* mr;
    struct ibv_cq* cq[RC_MAX_PROXY];
    struct ibv_qp* qp[K31_ROCE_MAX_WORLD];
    int gid_index, max_inline, port_mtu, lid;
    union ibv_gid gid;
    uint32_t ipv4;      // network byte order (0 if non-IPv4)
    uint8_t  prefix;    // CIDR prefix len from netdev (0 if unknown)
    int8_t   gid_v2;    // 1 = RoCE v2, 0 = other, -1 = unreadable
    uint32_t sig_count[K31_ROCE_MAX_WORLD];
    uint32_t sig_out[K31_ROCE_MAX_WORLD];
};

struct k31_roce;
struct rc_targ { k31_roce* c; int t; };

struct k31_roce {
    int rank, world;
    int sock[K31_ROCE_MAX_WORLD];         // rank 0: one link a peer; others: sock[0] = link to rank 0
    // verbs (1..RC_MAX_HCAS devices)
    int n_hca, n_stripe;
    int ring4, ring_sim;                  // ring4 = 4-node switchless ring with two-hop neighbor relays
    rc_hca hca[RC_MAX_HCAS];
    int8_t stripe_hca[K31_ROCE_MAX_WORLD][RC_MAX_HCAS];  // local HCA index for (peer, stripe), -1 for opposite rank
    int max_inline;
    uint64_t peer_addr[K31_ROCE_MAX_WORLD];
    uint32_t peer_rkey[RC_MAX_HCAS][K31_ROCE_MAX_WORLD]; // [stripe][peer]
    int relay_src[2], relay_dst[2];
    uint32_t relay_done_seq[K31_ROCE_SLOTS][2];
    uint64_t st_relays;
    // pinned region (host pointers; the GPU uses the same addresses through cudaHostGetDevicePointer)
    uint8_t* region;
    size_t region_bytes, slot_bytes, send_off, relay_off;
    size_t max_bytes, oneshot_max;
    int max_blocks, inline_max, cpu;
    int instance;                         // index among this process's communicators (auto-pinning: one core each)
    // L2 prefetch hints (k31_roce_prefetch): the next collective launch takes pf_next
    k31_roce_pf pf_next;
    int pf_pending;
    uint32_t pf_bytes, pf_chunk, pf_threads;
    uint32_t* dstate;                     // device memory
    k31_roce_dev dev;
    // proxy
    int nproxy, nstarted;
    pthread_t thread[RC_MAX_PROXY];
    rc_targ targ[RC_MAX_PROXY];
    int cpus[RC_MAX_PROXY];
    volatile int running;
    volatile int failed;                  // the proxy saw an RDMA failure (message in err)
    // asynchronous operations (k31_roce_async_init): second pinned region, one proxy thread
    uint8_t* aregion;                     // host pointer; adev = the same memory for the GPU
    uint8_t* adev;
    size_t aregion_bytes;
    struct ibv_mr* amr;
    uint64_t peer_aaddr[K31_ROCE_MAX_WORLD];
    uint32_t peer_arkey[K31_ROCE_MAX_WORLD];
    int anslots;
    size_t a_send_off[K31_ROCE_ASLOTS], a_recv_off[K31_ROCE_ASLOTS], a_send_bytes[K31_ROCE_ASLOTS], a_recv_bytes[K31_ROCE_ASLOTS];
    uint32_t a_seq[K31_ROCE_ASLOTS];      // proxy: operations posted on the slot (= the GPU's aepoch)
    int a_pend[K31_ROCE_ASLOTS];          // proxy: peers that have not acknowledged the slot's operation
    int a_g0[K31_ROCE_ASLOTS], a_gn[K31_ROCE_ASLOTS];      // the slot's group (k31_roce_async_group): payload to [g0, g0 + gn) only
    int a_inflight;                       // proxy: operations with unacknowledged writes
    uint32_t* aepoch;                     // device memory [K31_ROCE_ASLOTS]
    uint64_t st_aops, st_abytes;
    uint64_t idle_ns;
    int (*poll_fn[4])(void*);           // hosted pollers (k31_roce_add_poller), run by proxy 0
    void* poll_arg[4];
    int npoll;
    int poll_eager;                     // K31_PEX_SHARE_EAGER=1: also after every post of ours (not only in idle turns)
    uint64_t park_ns, park_nap_ns;        // K31_PARK_MS / K31_PARK_NAP_US: longer naps after park_ns idle (0 = off)
    uint64_t st_ops, st_wrs[RC_MAX_PROXY], st_inline[RC_MAX_PROXY];
    volatile uint32_t st_last;
    int reported;
    // K31_ROCE_TRACE=1: CLOCK_REALTIME ns per sequence {doorbell seen, posted, all peers' flags seen by the CPU}
    int tracing;
    uint64_t* gtrace;                     // pinned, GPU-written (dev.trace)
    uint64_t* ctrace;                     // [K31_ROCE_TRACE_N][3]
    uint32_t trace_from;
    int64_t clk_off;                      // CLOCK_REALTIME - globaltimer (ns), from calibrate()
    char err[512];
};

static uint64_t real_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static long env_long(const char* name, long dflt) {
    const char* v = getenv(name);
    return v && *v ? strtol(v, 0, 0) : dflt;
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

static int boot_connect(k31_roce* c, const char* master_ip, int port) {
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) c->sock[i] = -1;
    int one = 1;
    if (c->rank == 0) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        struct sockaddr_in a; memset(&a, 0, sizeof a);
        a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_ANY);
        if (bind(s, (struct sockaddr*)&a, sizeof a) || listen(s, 64)) {
            fprintf(stderr, "k31_roce rank 0: bind/listen on port %d: %s\n", port, strerror(errno));
            close(s); return -1;
        }
        uint64_t t0 = now_ns(), last_note = t0;
        int have = 1;
        while (have < c->world) {
            struct pollfd pf; pf.fd = s; pf.events = POLLIN; pf.revents = 0;
            if (poll(&pf, 1, 1000) == 1) {
                int fd = accept(s, 0, 0);
                uint32_t r = 0;
                if (fd < 0) continue;
                setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
                if (io_all(fd, &r, 4, 0, 10000) || r == 0 || r >= (uint32_t)c->world || c->sock[r] >= 0) { close(fd); continue; }
                c->sock[r] = fd; have++;
            }
            uint64_t t = now_ns();
            if (t - last_note > 30000000000ull) {
                char miss[128] = ""; size_t o = 0;
                for (int r = 1; r < c->world; r++)
                    if (c->sock[r] < 0) o += (size_t)snprintf(miss + o, sizeof miss - o, " %d", r);
                fprintf(stderr, "k31_roce rank 0: still waiting for rank(s)%s on port %d\n", miss, port);
                last_note = t;
            }
            if (t - t0 > (uint64_t)RC_BOOT_MS * 1000000ull) {
                fprintf(stderr, "k31_roce rank 0: bootstrap timed out (port %d)\n", port);
                close(s); return -1;
            }
        }
        close(s);
    } else {
        struct sockaddr_in a; memset(&a, 0, sizeof a);
        a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, master_ip, &a.sin_addr) != 1) { fprintf(stderr, "k31_roce: bad master ip %s\n", master_ip); return -1; }
        int fd = -1;
        for (int tries = 0; tries < RC_BOOT_MS / 500; tries++) {
            fd = socket(AF_INET, SOCK_STREAM, 0);
            if (connect(fd, (struct sockaddr*)&a, sizeof a) == 0) break;
            close(fd); fd = -1; usleep(500000);
        }
        if (fd < 0) { fprintf(stderr, "k31_roce rank %d: cannot reach rank 0 at %s:%d\n", c->rank, master_ip, port); return -1; }
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        uint32_t r = (uint32_t)c->rank;
        if (io_all(fd, &r, 4, 1, 10000)) { close(fd); return -1; }
        c->sock[0] = fd;
    }
    return 0;
}

// all-gather of `bytes` bytes a rank through rank 0; out [world][bytes]
static int boot_allgather(k31_roce* c, const void* mine, void* out, size_t bytes, int timeout_ms) {
    uint8_t* o = (uint8_t*)out;
    if (c->rank == 0) {
        memcpy(o, mine, bytes);
        for (int r = 1; r < c->world; r++)
            if (io_all(c->sock[r], o + (size_t)r * bytes, bytes, 0, timeout_ms)) {
                fprintf(stderr, "k31_roce rank 0: no answer from rank %d over the bootstrap link\n", r);
                return -1;
            }
        for (int r = 1; r < c->world; r++)
            if (io_all(c->sock[r], o, bytes * (size_t)c->world, 1, timeout_ms)) return -1;
    } else {
        if (io_all(c->sock[0], (void*)mine, bytes, 1, timeout_ms) || io_all(c->sock[0], o, bytes * (size_t)c->world, 0, timeout_ms)) {
            fprintf(stderr, "k31_roce rank %d: no answer from rank 0 over the bootstrap link\n", c->rank);
            return -1;
        }
    }
    return 0;
}

int k31_roce_host_allgather(k31_roce* c, const void* local, void* out, size_t bytes) {
    return boot_allgather(c, local, out, bytes, RC_BOOT_MS) ? K31_ROCE_ERR_INIT : 0;
}

int k31_roce_barrier(k31_roce* c) {
    uint8_t one = 1, all[K31_ROCE_MAX_WORLD];
    return boot_allgather(c, &one, all, 1, RC_BOOT_MS) ? K31_ROCE_ERR_INIT : 0;
}

// ------------------------------------------------------------------------------------------------ verbs setup
static const uint8_t rc_v4_mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};

// 1 = RoCE v2, 0 = other, -1 = unreadable
static int gid_type_v2(const char* dev, int index) {
    char path[256], type[32] = {0};
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", dev, RC_PORT_NUM, index);
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    int got = fgets(type, sizeof type, f) != 0;
    fclose(f);
    if (!got) return -1;
    type[strcspn(type, "\n")] = 0;
    return strcmp(type, "RoCE v2") == 0;
}

static uint8_t gid_prefix(const char* dev, int index, uint32_t ipv4) {
    char path[256], ndev[64] = {0};
    snprintf(path, sizeof path, "/sys/class/infiniband/%s/ports/%d/gid_attrs/ndevs/%d", dev, RC_PORT_NUM, index);
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    int got = fgets(ndev, sizeof ndev, f) != 0;
    fclose(f);
    if (!got) return 0;
    ndev[strcspn(ndev, "\n")] = 0;
    struct ifaddrs* list = 0;
    if (getifaddrs(&list) != 0) return 0;
    uint8_t prefix = 0;
    for (struct ifaddrs* i = list; i != 0; i = i->ifa_next) {
        if (!i->ifa_addr || !i->ifa_netmask || i->ifa_addr->sa_family != AF_INET) continue;
        if (strcmp(i->ifa_name, ndev) != 0) continue;
        if (((struct sockaddr_in*)i->ifa_addr)->sin_addr.s_addr != ipv4) continue;
        prefix = (uint8_t)__builtin_popcount(((struct sockaddr_in*)i->ifa_netmask)->sin_addr.s_addr);
        break;
    }
    freeifaddrs(list);
    return prefix;
}

static int same_subnet(uint32_t a, uint8_t pa, uint32_t b, uint8_t pb) {
    if (pa == 0 || pb == 0) return 1;
    if (pa != pb) return 0;
    const uint32_t m = pa >= 32 ? 0xffffffffu : ~(0xffffffffu >> pa);
    return (ntohl(a) & m) == (ntohl(b) & m);
}

static int pick_gid(struct ibv_context* ctx, const char* dev, int tbl_len, int allow_env_gid) {
    if (allow_env_gid) {
        long want = env_long("K31_ROCE_GID", -1);
        if (want >= 0) return (int)want;
    }
    int best_any = -1, best_pref = -1;
    const int n_gid = (tbl_len > 0 && tbl_len < 256) ? tbl_len : 16;
    for (int i = 0; i < n_gid; i++) {
        union ibv_gid g;
        if (ibv_query_gid(ctx, RC_PORT_NUM, i, &g)) break;
        if (memcmp(g.raw, rc_v4_mapped, 12) != 0) continue;
        if (gid_type_v2(dev, i) != 1) continue;
        uint32_t ip4 = 0;
        memcpy(&ip4, g.raw + 12, 4);
        best_any = i;
        if (ip4 != 0 && gid_prefix(dev, i, ip4) > 0) best_pref = i;
    }
    return best_pref >= 0 ? best_pref : best_any;
}

// the proxy thread that posts to peer p
static int owner(const k31_roce* c, int p) { return ((p - c->rank + c->world) % c->world - 1) % c->nproxy; }

// topo_want: 0 = full, 1 = ring4, 2 = auto
static int parse_topo_want(int world, int* out_sim) {
    *out_sim = (int)env_long("K31_ROCE_RING_SIM", 0) > 0 ? 1 : 0;
    const char* s = getenv("K31_ROCE_TOPO");
    if (!s || !*s) s = getenv("K31_TOPOLOGY");
    if (!s || !*s) return (*out_sim && world == 4) ? 1 : 0;
    if (strcmp(s, "ring4") == 0 || strcmp(s, "ring") == 0) return 1;
    if (strcmp(s, "auto") == 0) return world == 4 ? 2 : 0;
    return 0;
}

static int parse_dev_list(const char* spec, char names[RC_MAX_HCAS][32]) {
    int n = 0;
    const char* p = spec;
    while (p && *p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        const char* q = p;
        while (*q && *q != ',' && *q != ' ' && *q != '\t') q++;
        const size_t len = (size_t)(q - p);
        if (len == 0 || len >= 32 || n >= RC_MAX_HCAS) return -1;
        memcpy(names[n], p, len);
        names[n][len] = 0;
        n++;
        p = q;
    }
    return n;
}

static int open_one_hca(k31_roce* c, int h, const char* name, int allow_env_gid, int* inout_inl) {
    rc_hca* hc = &c->hca[h];
    snprintf(hc->name, sizeof hc->name, "%.*s", (int)(sizeof hc->name - 1), name);
    int num = 0;
    struct ibv_device** list = ibv_get_device_list(&num);
    if (!list) { snprintf(c->err, sizeof c->err, "ibv_get_device_list: %s", strerror(errno)); return -1; }
    for (int i = 0; i < num; i++)
        if (strcmp(ibv_get_device_name(list[i]), name) == 0) { hc->ctx = ibv_open_device(list[i]); break; }
    ibv_free_device_list(list);
    if (!hc->ctx) { snprintf(c->err, sizeof c->err, "RDMA device %s not found / not openable", name); return -1; }
    struct ibv_port_attr pa;
    if (ibv_query_port(hc->ctx, RC_PORT_NUM, &pa) || pa.state != IBV_PORT_ACTIVE) {
        snprintf(c->err, sizeof c->err, "RDMA device %s port %d not active", name, RC_PORT_NUM); return -1;
    }
    hc->port_mtu = (int)pa.active_mtu;
    hc->lid = pa.lid;
    hc->gid_index = pick_gid(hc->ctx, name, pa.gid_tbl_len, allow_env_gid);
    if (hc->gid_index < 0 || ibv_query_gid(hc->ctx, RC_PORT_NUM, hc->gid_index, &hc->gid)) {
        snprintf(c->err, sizeof c->err, "RDMA device %s: no RoCE v2 IPv4 GID", name); return -1;
    }
    if (memcmp(hc->gid.raw, rc_v4_mapped, 12) == 0) {
        memcpy(&hc->ipv4, hc->gid.raw + 12, 4);
        hc->prefix = gid_prefix(name, hc->gid_index, hc->ipv4);
    }
    hc->gid_v2 = (int8_t)gid_type_v2(name, hc->gid_index);
    hc->pd = ibv_alloc_pd(hc->ctx);
    if (!hc->pd) { snprintf(c->err, sizeof c->err, "ibv_alloc_pd(%s): %s", name, strerror(errno)); return -1; }
    hc->mr = ibv_reg_mr(hc->pd, c->region, c->region_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!hc->mr) { snprintf(c->err, sizeof c->err, "ibv_reg_mr(%s, %zu bytes): %s", name, c->region_bytes, strerror(errno)); return -1; }
    for (int t = 0; t < c->nproxy; t++) {
        hc->cq[t] = ibv_create_cq(hc->ctx, 2048, 0, 0, 0);
        if (!hc->cq[t]) { snprintf(c->err, sizeof c->err, "ibv_create_cq(%s): %s", name, strerror(errno)); return -1; }
    }
    int inl = *inout_inl;
    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) continue;
        struct ibv_qp_init_attr at;
        for (;;) {
            memset(&at, 0, sizeof at);
            ibv_cq* cq = hc->cq[owner(c, p)];
            at.send_cq = cq; at.recv_cq = cq; at.qp_type = IBV_QPT_RC; at.sq_sig_all = 0;
            at.cap.max_send_wr = RC_SQ_DEPTH; at.cap.max_recv_wr = 1;
            at.cap.max_send_sge = 1; at.cap.max_recv_sge = 1; at.cap.max_inline_data = (uint32_t)inl;
            hc->qp[p] = ibv_create_qp(hc->pd, &at);
            if (hc->qp[p] || inl == 0) break;
            inl = inl > 32 ? inl - 32 : 0;
        }
        if (!hc->qp[p]) { snprintf(c->err, sizeof c->err, "ibv_create_qp(%s): %s", name, strerror(errno)); return -1; }
        hc->max_inline = (int)at.cap.max_inline_data < inl ? (int)at.cap.max_inline_data : inl;
        if (h == 0 || hc->max_inline < c->max_inline) c->max_inline = hc->max_inline;
        struct ibv_qp_attr a; memset(&a, 0, sizeof a);
        a.qp_state = IBV_QPS_INIT; a.pkey_index = 0; a.port_num = RC_PORT_NUM; a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        int rc = ibv_modify_qp(hc->qp[p], &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (rc) { snprintf(c->err, sizeof c->err, "ibv_modify_qp(%s, INIT): %s", name, strerror(rc)); return -1; }
    }
    *inout_inl = inl;
    return 0;
}

static int open_verbs(k31_roce* c, int topo_want) {
    const char* spec = getenv("K31_ROCE_DEV");
    char names[RC_MAX_HCAS][32];
    int n_hca = 0;
    if (spec && *spec) {
        n_hca = parse_dev_list(spec, names);
        if (n_hca < 1) { snprintf(c->err, sizeof c->err, "invalid K31_ROCE_DEV '%s' (1..%d devices)", spec, RC_MAX_HCAS); return -1; }
    } else if (topo_want == 1) {
        n_hca = parse_dev_list("rocep1s0f0,roceP2p1s0f0,rocep1s0f1,roceP2p1s0f1", names);
    } else if (topo_want == 2) {
        // auto on 4 nodes: open all active CX7 RDMA halves with an IPv4 RoCE v2 GID
        static const char* const cand[4] = {"rocep1s0f0", "roceP2p1s0f0", "rocep1s0f1", "roceP2p1s0f1"};
        int num = 0;
        struct ibv_device** list = ibv_get_device_list(&num);
        if (list) {
            for (int ci = 0; ci < 4; ci++) {
                for (int i = 0; i < num; i++) {
                    if (strcmp(ibv_get_device_name(list[i]), cand[ci]) != 0) continue;
                    struct ibv_context* tctx = ibv_open_device(list[i]);
                    if (!tctx) break;
                    struct ibv_port_attr pa;
                    int ok = (ibv_query_port(tctx, RC_PORT_NUM, &pa) == 0 && pa.state == IBV_PORT_ACTIVE &&
                              pick_gid(tctx, cand[ci], pa.gid_tbl_len, 0) >= 0);
                    ibv_close_device(tctx);
                    if (ok) { snprintf(names[n_hca], 32, "%s", cand[ci]); n_hca++; }
                    break;
                }
            }
            ibv_free_device_list(list);
        }
        if (n_hca == 0) { snprintf(names[0], 32, "%s", "rocep1s0f1"); n_hca = 1; }
    } else {
        snprintf(names[0], 32, "%s", "rocep1s0f1");
        n_hca = 1;
    }
    if (n_hca > 1) c->nproxy = 1;
    int inl = (int)env_long("K31_ROCE_INLINE", 1024);
    c->max_inline = inl;
    c->n_hca = n_hca;
    for (int h = 0; h < n_hca; h++) {
        if (open_one_hca(c, h, names[h], n_hca == 1 && topo_want == 0, &inl)) return -1;
    }
    return 0;
}

static int connect_qp(k31_roce* c, int h, int p, const rc_blob* b, int hr) {
    rc_hca* hc = &c->hca[h];
    struct ibv_qp_attr a; memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = (enum ibv_mtu)((int)b->mtu[hr] < hc->port_mtu ? (int)b->mtu[hr] : hc->port_mtu);
    a.dest_qp_num = b->qpn[hr][c->rank];
    a.rq_psn = 0;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 12;
    a.ah_attr.is_global = 1;
    a.ah_attr.dlid = b->lid[hr];
    a.ah_attr.port_num = RC_PORT_NUM;
    memcpy(a.ah_attr.grh.dgid.raw, b->gid[hr], 16);
    a.ah_attr.grh.sgid_index = (uint8_t)hc->gid_index;
    a.ah_attr.grh.hop_limit = 64;
    int rc = ibv_modify_qp(hc->qp[p], &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc) { snprintf(c->err, sizeof c->err, "ibv_modify_qp(%s, RTR) to rank %d: %s", hc->name, p, strerror(rc)); return -1; }
    memset(&a, 0, sizeof a);
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;            // 4.096 us * 2^14 = 67 ms a try, 7 tries: a dead peer fails a write within ~0.5 s
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.sq_psn = 0;
    a.max_rd_atomic = 1;
    rc = ibv_modify_qp(hc->qp[p], &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                      IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc) { snprintf(c->err, sizeof c->err, "ibv_modify_qp(%s, RTS) to rank %d: %s", hc->name, p, strerror(rc)); return -1; }
    return 0;
}

static int match_and_connect(k31_roce* c, const rc_blob* all, int topo_want) {
    for (int p = 0; p < K31_ROCE_MAX_WORLD; p++)
        for (int s = 0; s < RC_MAX_HCAS; s++) c->stripe_hca[p][s] = -1;

    auto pair_count = [&](int r0, int r1, int8_t* out_a, int8_t* out_b) -> int {
        const rc_blob* lo = r0 < r1 ? &all[r0] : &all[r1];
        const rc_blob* hi = r0 < r1 ? &all[r1] : &all[r0];
        int used[RC_MAX_HCAS] = {0};
        int n = 0;
        for (int a = 0; a < (int)lo->n_hca && a < RC_MAX_HCAS; a++) {
            for (int b = 0; b < (int)hi->n_hca && b < RC_MAX_HCAS; b++) {
                if (used[b] || !same_subnet(lo->ipv4[a], lo->prefix[a], hi->ipv4[b], hi->prefix[b])) continue;
                used[b] = 1;
                if (out_a) out_a[n] = (int8_t)(r0 < r1 ? a : b);
                if (out_b) out_b[n] = (int8_t)(r0 < r1 ? b : a);
                n++;
                break;
            }
        }
        return n;
    };

    int use_ring4 = (topo_want == 1) ? 1 : 0;
    if (topo_want == 2 && c->world == 4) {
        // Auto-judge across all 4 ranks' exchanged HCA subnet tables:
        // If opposite pairs (0,2) and (1,3) share 0 subnets while all 4 ring edges share equal (1 or 2) subnets -> ring4!
        int all_known = 1;
        for (int r = 0; r < 4; r++)
            for (int h = 0; h < (int)all[r].n_hca && h < RC_MAX_HCAS; h++)
                if (all[r].gid_v2[h] != 1 || all[r].ipv4[h] == 0 || all[r].prefix[h] == 0) all_known = 0;
        if (all_known) {
            const int opp02 = pair_count(0, 2, 0, 0), opp13 = pair_count(1, 3, 0, 0);
            const int e01 = pair_count(0, 1, 0, 0), e12 = pair_count(1, 2, 0, 0);
            const int e23 = pair_count(2, 3, 0, 0), e30 = pair_count(3, 0, 0, 0);
            if (opp02 == 0 && opp13 == 0 && (e01 == 1 || e01 == 2) && e12 == e01 && e23 == e01 && e30 == e01) {
                use_ring4 = 1;
            }
        }
    }

    if (use_ring4) {
        if (c->world != 4) {
            snprintf(c->err, sizeof c->err, "ring4 requires world == 4 (got %d)", c->world);
            return -1;
        }
        c->ring4 = 1;
        c->nproxy = 1;
        c->relay_src[0] = c->rank ^ 1;
        c->relay_dst[0] = c->rank ^ 3;
        c->relay_src[1] = c->rank ^ 3;
        c->relay_dst[1] = c->rank ^ 1;
        for (int h = 0; h < c->n_hca; h++) {
            if (c->hca[h].gid_v2 != 1) {
                snprintf(c->err, sizeof c->err, "ring4: HCA %s GID %d is not RoCE v2", c->hca[h].name, c->hca[h].gid_index);
                return -1;
            }
        }
        for (int r = 0; r < c->world; r++) {
            for (int h = 0; h < (int)all[r].n_hca && h < RC_MAX_HCAS; h++) {
                if (all[r].ipv4[h] == 0 || all[r].prefix[h] == 0) {
                    snprintf(c->err, sizeof c->err, "ring4: rank %d HCA %d has no IPv4 address or subnet prefix", r, h);
                    return -1;
                }
            }
        }
    }

    int8_t remote_hca[K31_ROCE_MAX_WORLD][RC_MAX_HCAS];
    memset(remote_hca, -1, sizeof remote_hca);
    c->n_stripe = -1;

    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) continue;
        if (all[p].n_hca < 1 || all[p].n_hca > RC_MAX_HCAS) {
            snprintf(c->err, sizeof c->err, "rank %d advertised %u HCAs", p, all[p].n_hca);
            return -1;
        }
        int n = pair_count(c->rank, p, c->stripe_hca[p], remote_hca[p]);
        if (c->ring4 && p == (c->rank ^ 2)) {
            if (n != 0 && !c->ring_sim) {
                snprintf(c->err, sizeof c->err,
                         "ring4: opposite rank %d shares %d subnet(s) with rank %d (not cabled as a ring in rank order)",
                         p, n, c->rank);
                return -1;
            }
            for (int s = 0; s < RC_MAX_HCAS; s++) { c->stripe_hca[p][s] = -1; remote_hca[p][s] = -1; }
            continue;
        }
        if (n == 0) {
            snprintf(c->err, sizeof c->err, "no HCA reaches rank %d (no shared IPv4 subnet%s)", p,
                     c->ring4 ? "; ranks must be in ring order" : "");
            return -1;
        }
        if (c->ring4 && n > 2) n = 2;
        if (c->ring4 && c->n_hca == 4 && !c->ring_sim && n != 2) {
            snprintf(c->err, sizeof c->err, "ring4: rank %d reached over %d HCA pair(s), expected 2 PCIe halves", p, n);
            return -1;
        }
        if (c->world * n > (int)(K31_ROCE_FLAG_LINE / 4)) {
            n = (int)(K31_ROCE_FLAG_LINE / 4) / c->world;
        }
        if (c->n_stripe >= 0 && n != c->n_stripe) {
            snprintf(c->err, sizeof c->err, "peers reached over unequal HCA stripe counts (%d vs %d, rank %d)",
                     c->n_stripe, n, p);
            return -1;
        }
        c->n_stripe = n;
    }
    if (c->n_stripe < 1) c->n_stripe = 1;
    c->dev.stripes = c->n_stripe;

    for (int p = 0; p < c->world; p++) {
        if (p == c->rank) continue;
        c->peer_addr[p] = all[p].addr;
        if (c->ring4 && p == (c->rank ^ 2)) continue; // opposite rank has no direct QP; reached via two-hop neighbor relays
        for (int s = 0; s < c->n_stripe; s++) {
            const int h = c->stripe_hca[p][s], hr = remote_hca[p][s];
            c->peer_rkey[s][p] = all[p].rkey[hr];
            if (connect_qp(c, h, p, &all[p], hr)) return -1;
        }
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ proxy
static volatile uint32_t* rc_err(k31_roce* c) { return (volatile uint32_t*)(c->region + RC_ERR_OFF); }

static void set_abort(k31_roce* c) {
    __atomic_store_n((uint32_t*)(c->region + RC_ABORT_OFF), 1u, __ATOMIC_RELEASE);
}

static void proxy_fail(k31_roce* c) {
    set_abort(c);
    __atomic_store_n(&c->failed, 1, __ATOMIC_RELEASE);
    fprintf(stderr, "k31_roce rank %d: %s\n", c->rank, c->err);
}

static int drain_cq_hca(k31_roce* c, int h, int t) {
    rc_hca* hc = &c->hca[h];
    if (!hc->cq[t]) return 0;
    struct ibv_wc wc[32];
    int n = ibv_poll_cq(hc->cq[t], 32, wc);
    if (n < 0) { snprintf(c->err, sizeof c->err, "ibv_poll_cq(%s) failed", hc->name); return -1; }
    for (int i = 0; i < n; i++) {
        int p = -1;
        for (int q = 0; q < c->world; q++) if (hc->qp[q] && hc->qp[q]->qp_num == wc[i].qp_num) p = q;
        if (wc[i].status != IBV_WC_SUCCESS) {
            snprintf(c->err, sizeof c->err, "RDMA write on %s to rank %d failed: %s (vendor 0x%x) near seq %u",
                     hc->name, p, ibv_wc_status_str(wc[i].status), wc[i].vendor_err, c->st_last);
            return -1;
        }
        if (p >= 0 && p < c->world && hc->sig_out[p]) hc->sig_out[p]--;
        if (wc[i].wr_id & RC_AWR) {      // the peer has the slot's operation (payload + flag): all peers -> our own lane
            const int slot = (int)(wc[i].wr_id & 63u);
            if (slot < c->anslots && c->a_pend[slot] > 0 && --c->a_pend[slot] == 0) {
                volatile uint32_t* line = (volatile uint32_t*)(c->aregion + ((size_t)slot * 2 + (c->a_seq[slot] & 1u)) * K31_ROCE_FLAG_LINE);
                __atomic_store_n((uint32_t*)&line[c->rank], c->a_seq[slot], __ATOMIC_RELEASE);
                c->a_inflight--;
            }
        }
    }
    return 0;
}

static int drain_cq(k31_roce* c, int t) {
    for (int h = 0; h < c->n_hca; h++) {
        if (drain_cq_hca(c, h, t)) return -1;
    }
    return 0;
}

static void split_stripe(uint32_t total_len, int n_stripe, int st, uint32_t* out_off, uint32_t* out_len) {
    if (n_stripe <= 1) { *out_off = 0; *out_len = total_len; return; }
    // Align stripe boundaries to 16 bytes whenever total_len > 16 so ld_sys_v4 / cachelines stay aligned,
    // while still supporting 4-byte-aligned ag4 control payloads (e.g. 8 B, 4 + 24*M B).
    if (total_len <= 16u) {
        *out_off = st == 0 ? 0u : total_len;
        *out_len = st == 0 ? total_len : 0u;
        return;
    }
    const uint32_t total_16 = total_len / 16u;
    const uint32_t tail_b   = total_len - total_16 * 16u;
    uint32_t p_off = 0;
    for (int i = 0; i < st; i++) p_off += total_16 / (uint32_t)n_stripe + ((uint32_t)i < (total_16 % (uint32_t)n_stripe) ? 1u : 0u);
    uint32_t p_cnt = total_16 / (uint32_t)n_stripe + ((uint32_t)st < (total_16 % (uint32_t)n_stripe) ? 1u : 0u);
    *out_off = p_off * 16u;
    *out_len = p_cnt * 16u + (st == n_stripe - 1 ? tail_b : 0u);
}

static int wait_qp_room(k31_roce* c, int h, int t, int p, uint32_t limit, uint32_t seq, const char* ctx_tag) {
    rc_hca* hc = &c->hca[h];
    if (hc->sig_out[p] < limit) return 0;
    const uint64_t t0 = now_ns();
    while (hc->sig_out[p] >= limit) {
        if (drain_cq_hca(c, h, t)) return -1;
        if (!c->running) { snprintf(c->err, sizeof c->err, "proxy stopped with writes to rank %d in flight", p); return -1; }
        if (now_ns() - t0 > c->dev.timeout_ns) {
            snprintf(c->err, sizeof c->err, "rank %d acknowledges no RDMA writes on %s (%s seq %u)", p, hc->name, ctx_tag, seq);
            return -1;
        }
    }
    return 0;
}

// one asynchronous descriptor: payload (unless empty) + signaled 4-byte flag to every peer, from / to the async regions
static int post_async(k31_roce* c, int t, uint32_t seq, uint32_t kind, uint32_t nbytes, uint32_t chunk) {
    if (c->ring4 || c->n_stripe > 1) {
        snprintf(c->err, sizeof c->err, "async RoCE slots not supported on multi-stripe/ring4 communicator");
        return -1;
    }
    rc_hca* hc = &c->hca[0];
    const int slot = (int)(kind & 63u);
    const int scatter = (kind & K31_ROCE_DB_ASCATTER) != 0;
    const int sp12 = (kind & (K31_ROCE_DB_ABCAST | K31_ROCE_DB_ASCATTER)) == (K31_ROCE_DB_ABCAST | K31_ROCE_DB_ASCATTER);
    if (!c->aregion || slot >= c->anslots || nbytes > c->a_send_bytes[slot] || (size_t)(scatter ? chunk : nbytes) > c->a_recv_bytes[slot] ||
        (scatter && chunk == 0) || c->a_pend[slot] != 0) {
        snprintf(c->err, sizeof c->err, "bad async doorbell seq %u: kind 0x%x, %u bytes, chunk %u (slot %d of %d, pending %d)", seq, kind, nbytes,
                 chunk, slot, c->anslots, slot < K31_ROCE_ASLOTS ? c->a_pend[slot] : -1);
        return -1;
    }
    const uint32_t op = ++c->a_seq[slot];
    c->a_pend[slot] = c->world - 1;
    c->a_inflight++;
    uint8_t* send = c->aregion + c->a_send_off[slot];
    uint32_t flagv = op;
    const int g0 = __atomic_load_n(&c->a_g0[slot], __ATOMIC_ACQUIRE), gn = __atomic_load_n(&c->a_gn[slot], __ATOMIC_ACQUIRE);
    for (int k = 1; k < c->world; k++) {
        const int p = (c->rank + k) % c->world;
        const int ing = p >= g0 && p < g0 + gn;      // outside the slot's group: the flag only
        uint32_t off = 0, len = ing ? nbytes : 0u;
        if (scatter && ing) {
            off = (uint32_t)(p - g0) * chunk;
            len = off >= nbytes ? 0u : (nbytes - off < chunk ? nbytes - off : chunk);
            if (sp12 && len >= ROCE12_HDR_B) {
                RC_FROM_DEV_BARRIER();
                const uint32_t wb = *(const volatile uint32_t*)(send + off);
                if (wb >= ROCE12_HDR_B && wb <= len) len = wb;
            }
        }
        if (wait_qp_room(c, 0, t, p, RC_ASIG_MAX, seq, "async")) return -1;
        const uint64_t rbase = c->peer_aaddr[p];
        struct ibv_sge ds, fs;
        struct ibv_send_wr dw, fw, *bad = 0;
        memset(&fw, 0, sizeof fw);
        fs.addr = (uint64_t)(uintptr_t)&flagv; fs.length = 4; fs.lkey = c->amr->lkey;
        fw.wr_id = RC_AWR | (uint64_t)slot; fw.sg_list = &fs; fw.num_sge = 1; fw.opcode = IBV_WR_RDMA_WRITE;
        fw.send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        fw.wr.rdma.remote_addr = rbase + ((uint64_t)slot * 2 + (op & 1u)) * K31_ROCE_FLAG_LINE + (uint64_t)c->rank * 4;
        fw.wr.rdma.rkey = c->peer_arkey[p];
        hc->sig_count[p] = 0;
        hc->sig_out[p]++;
        if (len) {
            memset(&dw, 0, sizeof dw);
            ds.addr = (uint64_t)(uintptr_t)(send + off); ds.length = len; ds.lkey = c->amr->lkey;
            dw.wr_id = RC_AWR | (uint64_t)slot; dw.sg_list = &ds; dw.num_sge = 1; dw.opcode = IBV_WR_RDMA_WRITE;
            dw.send_flags = (int)len <= c->max_inline ? IBV_SEND_INLINE : 0;
            dw.wr.rdma.remote_addr = rbase + c->a_recv_off[slot] + ((uint64_t)(op & 1u) * c->world + c->rank) * c->a_recv_bytes[slot];
            dw.wr.rdma.rkey = c->peer_arkey[p];
            dw.next = &fw;
        }
        c->st_wrs[t] += len ? 2 : 1;
        c->st_abytes += len;
        int rc = ibv_post_send(hc->qp[p], len ? &dw : &fw, &bad);
        if (rc) { snprintf(c->err, sizeof c->err, "ibv_post_send to rank %d (async): %s", p, strerror(rc)); return -1; }
    }
    c->st_ops++; c->st_aops++; c->st_last = seq;
    return 0;
}

// Forward any newly-arrived relay stripe j (0: from rank^1 -> rank^3; 1: from rank^3 -> rank^1) on a 4-node ring.
// Returns < 0 on RDMA error, 0 if idle, > 0 if at least one relay was forwarded in this turn.
static int progress_relays(k31_roce* c) {
    if (!c->ring4) return 0;
    int posted = 0;
    const int nrel = c->n_stripe > 1 ? 2 : 1;
    for (uint32_t slot = 0; slot < K31_ROCE_SLOTS; slot++) {
        for (int j = 0; j < nrel; j++) {
            rc_relay_hdr* hdr = (rc_relay_hdr*)(c->region + RC_RELAY_HDR_OFF + ((size_t)slot * 2 + (size_t)j) * sizeof(rc_relay_hdr));
            const uint32_t rseq = __atomic_load_n(&hdr->seq, __ATOMIC_ACQUIRE);
            if (rseq == 0 || rseq == c->relay_done_seq[slot][j]) continue;

            const int src = c->relay_src[j];
            const int dst = c->relay_dst[j];
            const int st  = c->n_stripe > 1 ? j : 0;
            const int h   = c->stripe_hca[dst][st];
            rc_hca* hc    = &c->hca[h];
            if (hc->sig_out[dst] >= RC_SIG_MAX) {
                if (drain_cq_hca(c, h, 0)) return -1;
                if (hc->sig_out[dst] >= RC_SIG_MAX) continue;
            }

            RC_FROM_DEV_BARRIER();
            const uint32_t len      = hdr->len;
            const uint32_t dst_off  = hdr->dst_off;
            const uint32_t from_rel = hdr->from_rel;
            if ((uint64_t)dst_off + len > c->slot_bytes) {
                snprintf(c->err, sizeof c->err, "ring4 relay overflow: src %d seq %u off %u len %u > slot %zu",
                         src, rseq, dst_off, len, c->slot_bytes);
                return -1;
            }
            uint8_t* lsrc = from_rel
                ? (c->region + c->relay_off + ((size_t)j * K31_ROCE_SLOTS + slot) * c->slot_bytes + dst_off)
                : (c->region + RC_RECV_OFF  + ((size_t)src * K31_ROCE_SLOTS + slot) * c->slot_bytes + dst_off);

            const uint64_t rbase = c->peer_addr[dst];
            const uint32_t rkey  = c->peer_rkey[st][dst];
            uint32_t flagv = rseq;
            struct ibv_sge ds, fs;
            struct ibv_send_wr dw, fw, *bad = 0;
            memset(&fw, 0, sizeof fw);
            fs.addr = (uint64_t)(uintptr_t)&flagv; fs.length = 4; fs.lkey = hc->mr->lkey;
            fw.wr_id = (uint64_t)dst; fw.sg_list = &fs; fw.num_sge = 1; fw.opcode = IBV_WR_RDMA_WRITE;
            fw.send_flags = IBV_SEND_INLINE;
            fw.wr.rdma.remote_addr = rbase + RC_FLAG_OFF + (uint64_t)slot * K31_ROCE_FLAG_LINE + (uint64_t)(st * c->world + src) * 4;
            fw.wr.rdma.rkey = rkey;

            const uint32_t nwrs = (len ? 1u : 0u) + 1u;
            hc->sig_count[dst] += nwrs;
            if (hc->sig_count[dst] >= RC_SIG_WRS) {
                hc->sig_count[dst] = 0;
                fw.send_flags |= IBV_SEND_SIGNALED;
                hc->sig_out[dst]++;
            }
            if (len) {
                memset(&dw, 0, sizeof dw);
                ds.addr = (uint64_t)(uintptr_t)lsrc; ds.length = len; ds.lkey = hc->mr->lkey;
                dw.wr_id = (uint64_t)dst; dw.sg_list = &ds; dw.num_sge = 1; dw.opcode = IBV_WR_RDMA_WRITE;
                dw.send_flags = (int)len <= c->max_inline ? IBV_SEND_INLINE : 0;
                dw.wr.rdma.remote_addr = rbase + RC_RECV_OFF + ((uint64_t)src * K31_ROCE_SLOTS + slot) * c->slot_bytes + dst_off;
                dw.wr.rdma.rkey = rkey;
                dw.next = &fw;
                if (dw.send_flags) c->st_inline[0]++;
            }
            c->st_wrs[0] += nwrs;
            int rc = ibv_post_send(hc->qp[dst], len ? &dw : &fw, &bad);
            if (rc) { snprintf(c->err, sizeof c->err, "ibv_post_send (ring4 relay to rank %d): %s", dst, strerror(rc)); return -1; }
            c->relay_done_seq[slot][j] = rseq;
            c->st_relays++;
            posted++;
        }
    }
    return posted;
}

// one descriptor: payload (unless empty) + 4-byte flag to every peer (or direct neighbors + relay triggers on ring4)
static int post_op(k31_roce* c, int t, uint32_t seq, uint32_t kind, uint32_t nbytes, uint32_t chunk) {
    const uint32_t slot = seq & 1u;
    if (nbytes > c->slot_bytes || (kind != K31_ROCE_DB_BCAST && kind != K31_ROCE_DB_SCATTER)) {
        snprintf(c->err, sizeof c->err, "bad doorbell seq %u: kind %u, %u bytes (slot %zu)", seq, kind, nbytes, c->slot_bytes);
        return -1;
    }
    uint8_t* send = c->region + c->send_off + (size_t)slot * c->slot_bytes;
    uint32_t flagv = seq;
    for (int k = 1 + t; k < c->world; k += c->nproxy) {
        const int p = (c->rank + k) % c->world;
        if (c->ring4 && p == (c->rank ^ 2)) continue; // opposite rank receives via two-hop neighbor relays

        uint32_t p_off = 0, p_len = nbytes;
        if (kind == K31_ROCE_DB_SCATTER) {
            p_off = (uint32_t)p * chunk;
            p_len = p_off >= nbytes ? 0u : (nbytes - p_off < chunk ? nbytes - p_off : chunk);
        }
        const uint64_t rbase = c->peer_addr[p];

        for (int st = 0; st < c->n_stripe; st++) {
            uint32_t st_off = 0, st_len = 0;
            split_stripe(p_len, c->n_stripe, st, &st_off, &st_len);
            const int h = c->stripe_hca[p][st];
            rc_hca* hc = &c->hca[h];
            if (wait_qp_room(c, h, t, p, RC_SIG_MAX, seq, "sync")) return -1;

            const uint32_t rkey = c->peer_rkey[st][p];
            uint32_t piece = st_len, pieces = st_len ? 1u : 0u;
            if (st_len > (uint32_t)c->max_inline && kind == K31_ROCE_DB_BCAST &&
                st_len <= (uint32_t)c->inline_max && c->max_inline >= 64) {
                piece = (uint32_t)c->max_inline & ~15u;
                pieces = (st_len + piece - 1) / piece;
                if (pieces > RC_MAX_PIECES) { piece = st_len; pieces = 1; }
            }

            // On ring4 BCAST, piggyback a 12B+4B inline relay trigger on (p == rank^1, st == 0) and (p == rank^3, st == 1)
            // so the neighbor relays stripe `st` directly from its own recv[rank][slot]+st_off to opposite `rank^2`!
            const int piggy_relay = (c->ring4 && kind == K31_ROCE_DB_BCAST &&
                                     ((st == 0 && p == (c->rank ^ 1)) || (st == 1 && p == (c->rank ^ 3)))) ? 1 : 0;
            const int rj = st; // j=0 on rank^1, j=1 on rank^3
            uint32_t rmeta[3] = {st_len, st_off, 0u};

            struct ibv_sge ds[RC_MAX_PIECES], fs, rms, rss;
            struct ibv_send_wr dw[RC_MAX_PIECES], fw, rmw, rsw, *bad = 0;
            memset(&fw, 0, sizeof fw);
            fs.addr = (uint64_t)(uintptr_t)&flagv; fs.length = 4; fs.lkey = hc->mr->lkey;
            fw.wr_id = (uint64_t)p; fw.sg_list = &fs; fw.num_sge = 1; fw.opcode = IBV_WR_RDMA_WRITE;
            fw.send_flags = IBV_SEND_INLINE;
            fw.wr.rdma.remote_addr = rbase + RC_FLAG_OFF + (uint64_t)slot * K31_ROCE_FLAG_LINE + (uint64_t)(st * c->world + c->rank) * 4;
            fw.wr.rdma.rkey = rkey;

            struct ibv_send_wr* tail_wr = &fw;
            uint32_t nwrs = pieces + 1u;
            if (piggy_relay) {
                const uint64_t rhdr_addr = rbase + RC_RELAY_HDR_OFF + ((uint64_t)slot * 2 + (uint64_t)rj) * sizeof(rc_relay_hdr);
                memset(&rmw, 0, sizeof rmw);
                rms.addr = (uint64_t)(uintptr_t)rmeta; rms.length = 12; rms.lkey = hc->mr->lkey;
                rmw.wr_id = (uint64_t)p; rmw.sg_list = &rms; rmw.num_sge = 1; rmw.opcode = IBV_WR_RDMA_WRITE;
                rmw.send_flags = IBV_SEND_INLINE;
                rmw.wr.rdma.remote_addr = rhdr_addr;
                rmw.wr.rdma.rkey = rkey;

                memset(&rsw, 0, sizeof rsw);
                rss.addr = (uint64_t)(uintptr_t)&flagv; rss.length = 4; rss.lkey = hc->mr->lkey;
                rsw.wr_id = (uint64_t)p; rsw.sg_list = &rss; rsw.num_sge = 1; rsw.opcode = IBV_WR_RDMA_WRITE;
                rsw.send_flags = IBV_SEND_INLINE;
                rsw.wr.rdma.remote_addr = rhdr_addr + 12;
                rsw.wr.rdma.rkey = rkey;

                fw.next = &rmw;
                rmw.next = &rsw;
                tail_wr = &rsw;
                nwrs += 2u;
                c->st_inline[t] += 2;
            }

            hc->sig_count[p] += nwrs;
            if (hc->sig_count[p] >= RC_SIG_WRS) {
                hc->sig_count[p] = 0;
                tail_wr->send_flags |= IBV_SEND_SIGNALED;
                hc->sig_out[p]++;
            }

            const uint64_t rdata = rbase + RC_RECV_OFF + ((uint64_t)c->rank * K31_ROCE_SLOTS + slot) * c->slot_bytes + st_off;
            for (uint32_t j = 0; j < pieces; j++) {
                const uint32_t o = j * piece, l = st_len - o < piece ? st_len - o : piece;
                memset(&dw[j], 0, sizeof dw[j]);
                ds[j].addr = (uint64_t)(uintptr_t)(send + p_off + st_off + o); ds[j].length = l; ds[j].lkey = hc->mr->lkey;
                dw[j].wr_id = (uint64_t)p; dw[j].sg_list = &ds[j]; dw[j].num_sge = 1; dw[j].opcode = IBV_WR_RDMA_WRITE;
                dw[j].send_flags = (int)l <= c->max_inline ? IBV_SEND_INLINE : 0;
                dw[j].wr.rdma.remote_addr = rdata + o;
                dw[j].wr.rdma.rkey = rkey;
                dw[j].next = j + 1 < pieces ? &dw[j + 1] : &fw;
                if (dw[j].send_flags) c->st_inline[t]++;
            }
            c->st_wrs[t] += nwrs;
            int rc = ibv_post_send(hc->qp[p], pieces ? &dw[0] : &fw, &bad);
            if (rc) { snprintf(c->err, sizeof c->err, "ibv_post_send to rank %d on %s: %s", p, hc->name, strerror(rc)); return -1; }
        }
    }

    // On ring4 SCATTER (two-shot all-reduce phase 1), stage opposite rank^2's chunk into neighbor relay_buf[j][slot]
    // (j=0 via rank^1 on stripe 0; j=1 via rank^3 on stripe 1) so both neighbors forward it into (rank^2)'s recv[rank][slot].
    if (c->ring4 && kind == K31_ROCE_DB_SCATTER) {
        const int opp = c->rank ^ 2;
        const uint32_t opp_off = (uint32_t)opp * chunk;
        const uint32_t opp_len = opp_off >= nbytes ? 0u : (nbytes - opp_off < chunk ? nbytes - opp_off : chunk);
        const int nrel = c->n_stripe > 1 ? 2 : 1;
        for (int j = 0; j < nrel; j++) {
            uint32_t st_off = 0, st_len = 0;
            split_stripe(opp_len, nrel, j, &st_off, &st_len);
            const int via = j == 0 ? (c->rank ^ 1) : (c->rank ^ 3);
            const int st  = c->n_stripe > 1 ? j : 0;
            const int h   = c->stripe_hca[via][st];
            rc_hca* hc    = &c->hca[h];
            if (wait_qp_room(c, h, t, via, RC_SIG_MAX, seq, "scatter-relay")) return -1;

            const uint64_t rbase = c->peer_addr[via];
            const uint32_t rkey  = c->peer_rkey[st][via];
            const uint64_t rhdr_addr = rbase + RC_RELAY_HDR_OFF + ((uint64_t)slot * 2 + (uint64_t)j) * sizeof(rc_relay_hdr);
            uint32_t rmeta[3] = {st_len, st_off, 1u};

            struct ibv_sge ds, rms, rss;
            struct ibv_send_wr dw, rmw, rsw, *bad = 0;
            memset(&rmw, 0, sizeof rmw);
            rms.addr = (uint64_t)(uintptr_t)rmeta; rms.length = 12; rms.lkey = hc->mr->lkey;
            rmw.wr_id = (uint64_t)via; rmw.sg_list = &rms; rmw.num_sge = 1; rmw.opcode = IBV_WR_RDMA_WRITE;
            rmw.send_flags = IBV_SEND_INLINE;
            rmw.wr.rdma.remote_addr = rhdr_addr;
            rmw.wr.rdma.rkey = rkey;

            memset(&rsw, 0, sizeof rsw);
            rss.addr = (uint64_t)(uintptr_t)&flagv; rss.length = 4; rss.lkey = hc->mr->lkey;
            rsw.wr_id = (uint64_t)via; rsw.sg_list = &rss; rsw.num_sge = 1; rsw.opcode = IBV_WR_RDMA_WRITE;
            rsw.send_flags = IBV_SEND_INLINE;
            rsw.wr.rdma.remote_addr = rhdr_addr + 12;
            rsw.wr.rdma.rkey = rkey;
            rmw.next = &rsw;

            const uint32_t nwrs = (st_len ? 1u : 0u) + 2u;
            hc->sig_count[via] += nwrs;
            if (hc->sig_count[via] >= RC_SIG_WRS) {
                hc->sig_count[via] = 0;
                rsw.send_flags |= IBV_SEND_SIGNALED;
                hc->sig_out[via]++;
            }
            if (st_len) {
                memset(&dw, 0, sizeof dw);
                ds.addr = (uint64_t)(uintptr_t)(send + opp_off + st_off); ds.length = st_len; ds.lkey = hc->mr->lkey;
                dw.wr_id = (uint64_t)via; dw.sg_list = &ds; dw.num_sge = 1; dw.opcode = IBV_WR_RDMA_WRITE;
                dw.send_flags = (int)st_len <= c->max_inline ? IBV_SEND_INLINE : 0;
                dw.wr.rdma.remote_addr = rbase + c->relay_off + ((uint64_t)j * K31_ROCE_SLOTS + slot) * c->slot_bytes + st_off;
                dw.wr.rdma.rkey = rkey;
                dw.next = &rmw;
                if (dw.send_flags) c->st_inline[t]++;
            }
            c->st_inline[t] += 2;
            c->st_wrs[t] += nwrs;
            int rc = ibv_post_send(hc->qp[via], st_len ? &dw : &rmw, &bad);
            if (rc) { snprintf(c->err, sizeof c->err, "ibv_post_send (scatter relay to rank %d): %s", via, strerror(rc)); return -1; }
        }
    }

    if (t == 0) { c->st_ops++; c->st_last = seq; }
    return 0;
}

// One core a proxy thread and a communicator of this process (two spinning proxies on one core cost each other whole
// scheduler slices: ~500 us an op, measured), counted down from K31_ROCE_CPU = N, or (auto, -2) from the highest index
// among the cores with the highest max clock (GB10: X925 19, 18, ...); -1 -> not pinned
static void pin_proxy(k31_roce* c, int t) {
    int cpu = c->cpu >= 0 ? c->cpu - t - c->instance * c->nproxy : -1;
    const int chosen = k31_cores_proxy(0, t + c->instance * c->nproxy);     // host/cores.h (-2: K31_ROCE_CPU / the old rule)
    if (chosen != -2) cpu = chosen;
    else if (c->cpu == -2) {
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
        int skip = t + c->instance * c->nproxy;
        for (int i = CPU_SETSIZE - 1; i >= 0 && cpu < 0; i--)
            if (freq[i] == best && skip-- == 0) cpu = i;
    }
    c->cpus[t] = -1;
    if (cpu < 0) return;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    const int rc = pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    if (rc == 0) { c->cpus[t] = cpu; return; }
    // no longer silent: a core outside the container's cpuset leaves the proxy spinning wherever the
    // scheduler puts it (next to the main thread: ~500 us an op); strict settings (host/cores.h) stop the process
    fprintf(stderr, "k31_roce rank %d: proxy %d: pinning to cpu %d failed (%s)%s\n", c->rank, t, cpu, strerror(rc),
            k31_cores_strict() ? ", stopping (K31_ENGINE_CORES / K31_PROXY_CORES / K31_PIN_STRICT)" : ", it runs unpinned");
    if (k31_cores_strict()) _exit(71);
}

// one turn of the hosted pollers (k31_roce_add_poller); 1 if one of them posted. Failed ones (< 0) are dropped.
static int run_pollers(k31_roce* c) {
    const int np = __atomic_load_n(&c->npoll, __ATOMIC_ACQUIRE);
    int worked = 0;
    for (int i = 0; i < np; i++) {
        int (*fn)(void*) = __atomic_load_n(&c->poll_fn[i], __ATOMIC_ACQUIRE);
        if (!fn) continue;
        const int r = fn(c->poll_arg[i]);
        if (r > 0) worked = 1;
        else if (r < 0) __atomic_store_n(&c->poll_fn[i], (int (*)(void*))0, __ATOMIC_RELEASE);
    }
    return worked;
}

static void* proxy_main(void* arg) {
    k31_roce* c = ((rc_targ*)arg)->c;
    const int t = ((rc_targ*)arg)->t;
    pin_proxy(c, t);
    __atomic_add_fetch(&c->nstarted, 1, __ATOMIC_RELEASE);
    uint64_t* ring = (uint64_t*)(c->region + RC_RING_OFF);
    uint32_t next = 1;
    uint32_t spins = 0;
    uint64_t idle_since = now_ns();
    while (__atomic_load_n(&c->running, __ATOMIC_RELAXED)) {
        if (c->ring4 && t == 0) {
            const int rw = progress_relays(c);
            if (rw < 0) { proxy_fail(c); break; }
            if (rw > 0) { spins = 0; idle_since = now_ns(); }
        }
        uint64_t* e = ring + (size_t)(next % K31_ROCE_RING) * 2;
        uint64_t a = __atomic_load_n(e, __ATOMIC_ACQUIRE);
        if ((uint32_t)a != next) {
            if (c->a_inflight > 0 && drain_cq(c, t)) { proxy_fail(c); break; }      // acknowledgements -> the slots' own lanes
            if (t == 0 && run_pollers(c)) { spins = 0; idle_since = now_ns(); continue; }   // hosted pollers (another link's proxy work)
            if ((++spins & 4095u) == 0) {
                if (drain_cq(c, t)) { proxy_fail(c); break; }
                if (t == 0 && rc_err(c)[0] && !c->reported) {
                    char m[512];
                    k31_roce_status(c, m, sizeof m);
                    fprintf(stderr, "k31_roce rank %d: %s\n", c->rank, m);
                    c->reported = 1;
                }
                const uint64_t idle = now_ns() - idle_since;
                if (idle > c->idle_ns) {
                    const uint64_t ns = c->park_ns && idle > c->park_ns ? c->park_nap_ns : 50000ull;
                    struct timespec nap = {(time_t)(ns / 1000000000ull), (long)(ns % 1000000000ull)};
                    nanosleep(&nap, 0);
                }
            }
            continue;
        }
        uint64_t b = __atomic_load_n(e + 1, __ATOMIC_ACQUIRE);
        while ((uint32_t)b != next) b = __atomic_load_n(e + 1, __ATOMIC_ACQUIRE);
        const uint32_t nbytes = (uint32_t)(a >> 32), kind = (uint32_t)(b >> 56);
        const uint32_t chunk = (uint32_t)((b >> 32) & 0xffffffu) << 4;
        uint64_t* tr = c->tracing && t == 0 ? c->ctrace + (size_t)(next % K31_ROCE_TRACE_N) * 3 : 0;
        if (tr) tr[0] = real_ns();
        if ((kind & (K31_ROCE_DB_ABCAST | K31_ROCE_DB_ASCATTER)) ? post_async(c, t, next, kind, nbytes, chunk) : post_op(c, t, next, kind, nbytes, chunk)) {
            proxy_fail(c); break;
        }
        const int async_kind = (kind & (K31_ROCE_DB_ABCAST | K31_ROCE_DB_ASCATTER)) != 0;
        if (tr && async_kind) tr[1] = tr[2] = real_ns();      // no flag wait here: the slot's flags live in the other region
        if (tr && !async_kind) {
            tr[1] = real_ns();
            const volatile uint32_t* fl = (const volatile uint32_t*)(c->region + RC_FLAG_OFF + (next & 1u) * K31_ROCE_FLAG_LINE);
            const uint64_t t0 = now_ns();
            const int nfl = c->world * (c->n_stripe > 1 ? c->n_stripe : 1);
            for (int q = 0; q < nfl && now_ns() - t0 < 1000000000ull; ) {
                if (c->ring4 && t == 0 && progress_relays(c) < 0) break;
                q = ((q % c->world) == c->rank || fl[q] == next) ? q + 1 : q;
            }
            tr[2] = real_ns();
        }
        next += async_kind ? 2u : 1u;      // an asynchronous post takes two sequence numbers (roce.h)
        spins = 0;
        idle_since = now_ns();
        if (t == 0 && c->poll_eager) run_pollers(c);      // a busy stream of our posts does not hold the hosted link back
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ API
static void calibrate(k31_roce* c);

int k31_roce_add_poller(k31_roce* c, int (*fn)(void*), void* arg) {
    if (!c || !fn) return -1;
    const int i = c->npoll;
    if (i >= 4) return -1;
    c->poll_arg[i] = arg;
    __atomic_store_n(&c->poll_fn[i], fn, __ATOMIC_RELEASE);
    __atomic_store_n(&c->npoll, i + 1, __ATOMIC_RELEASE);
    return 0;
}

static void release(k31_roce* c) {
    __atomic_store_n(&c->running, 0, __ATOMIC_RELEASE);
    for (int t = 0; t < RC_MAX_PROXY; t++) if (c->targ[t].c) { pthread_join(c->thread[t], 0); c->targ[t].c = 0; }
    if (c->n_hca > 0) {
        // let the last posted writes complete before the QPs go
        uint64_t t0 = now_ns();
        int busy = 1;
        while (busy && now_ns() - t0 < 200000000ull) {
            busy = 0;
            for (int h = 0; h < c->n_hca; h++)
                for (int p = 0; p < c->world; p++) busy |= c->hca[h].sig_out[p] != 0;
            for (int t = 0; t < c->nproxy && busy; t++) if (drain_cq(c, t)) { busy = 0; break; }
        }
    }
    if (c->amr) ibv_dereg_mr(c->amr);
    for (int h = 0; h < RC_MAX_HCAS; h++) {
        rc_hca* hc = &c->hca[h];
        for (int p = 0; p < K31_ROCE_MAX_WORLD; p++) if (hc->qp[p]) ibv_destroy_qp(hc->qp[p]);
        for (int t = 0; t < RC_MAX_PROXY; t++) if (hc->cq[t]) ibv_destroy_cq(hc->cq[t]);
        if (hc->mr) ibv_dereg_mr(hc->mr);
        if (hc->pd) ibv_dealloc_pd(hc->pd);
        if (hc->ctx) ibv_close_device(hc->ctx);
    }
    if (c->region) { cudaHostUnregister(c->region); munmap(c->region, c->region_bytes); }
    if (c->aregion) { cudaHostUnregister(c->aregion); munmap(c->aregion, c->aregion_bytes); }
    if (c->aepoch) cudaFree(c->aepoch);
    if (c->gtrace) cudaFreeHost(c->gtrace);
    free(c->ctrace);
    if (c->dstate) cudaFree(c->dstate);
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) if (c->sock[i] >= 0) close(c->sock[i]);
    free(c);
}

static int rc_instances;                  // communicators created by this process (auto-pinning offset)

int k31_roce_is_ring4(const k31_roce* c) { return c ? c->ring4 : 0; }
int k31_roce_stripes(const k31_roce* c)  { return c ? c->n_stripe : 0; }

int k31_roce_init(k31_roce** out, int rank, int world, const char* master_ip, int port, size_t max_bytes_per_rank) {
    *out = 0;
    if (world < 2 || world > K31_ROCE_MAX_WORLD || rank < 0 || rank >= world || max_bytes_per_rank == 0 ||
        max_bytes_per_rank > ((size_t)1 << 28))
        return K31_ROCE_ERR_ARG;
    k31_roce* c = (k31_roce*)calloc(1, sizeof(k31_roce));
    if (!c) return K31_ROCE_ERR_INIT;
    for (int i = 0; i < K31_ROCE_MAX_WORLD; i++) c->sock[i] = -1;
    c->rank = rank; c->world = world;
    c->n_stripe = 1;
    int ring_sim = 0;
    const int topo_want = parse_topo_want(world, &ring_sim);
    c->ring_sim = ring_sim;
    if (topo_want == 1 && world != 4) {
        fprintf(stderr, "k31_roce rank %d: ring4 requires world == 4 (got %d)\n", rank, world);
        release(c);
        return K31_ROCE_ERR_ARG;
    }
    c->instance = __atomic_fetch_add(&rc_instances, 1, __ATOMIC_RELAXED);
    c->max_bytes = max_bytes_per_rank;
    c->slot_bytes = (max_bytes_per_rank + 4095) & ~(size_t)4095;
    c->send_off = RC_RECV_OFF + (size_t)world * K31_ROCE_SLOTS * c->slot_bytes;
    c->relay_off = c->send_off + K31_ROCE_SLOTS * c->slot_bytes;
    const size_t relay_extra = (topo_want != 0 && world == 4) ? ((size_t)2 * K31_ROCE_SLOTS * c->slot_bytes) : 0;
    c->region_bytes = (c->relay_off + relay_extra + ((size_t)2 << 20) - 1) & ~(((size_t)2 << 20) - 1);
    const long def_oneshot = (topo_want != 0 && world == 4) ? 65536L : 8192L;
    c->oneshot_max = (size_t)env_long("K31_ROCE_ONESHOT_MAX", def_oneshot);
    c->max_blocks = (int)env_long("K31_ROCE_BLOCKS", 16);
    if (c->max_blocks < 1) c->max_blocks = 1;
    if (c->max_blocks > 32) c->max_blocks = 32;
    c->pf_bytes = env_long("K31_ROCE_PF", 1) ? (uint32_t)env_long("K31_ROCE_PF_BYTES", 8 << 20) : 0u;
    c->pf_chunk = (uint32_t)env_long("K31_ROCE_PF_CHUNK", 4096) & ~4095u;
    if (c->pf_chunk < 4096) c->pf_chunk = 4096;
    c->pf_threads = (uint32_t)env_long("K31_ROCE_PF_THREADS", 32);
    if (c->pf_threads < 1) c->pf_threads = 1;
    if (c->pf_threads > 480) c->pf_threads = 480;
    c->inline_max = (int)env_long("K31_ROCE_INLINE_MAX", 2400);   // measured: -0.9..-1.3 us up to ~1.8 KB, neutral above
    c->cpu = (int)env_long("K31_ROCE_CPU", -2);
    c->nproxy = (int)env_long("K31_ROCE_PROXIES", 1);
    if (c->nproxy < 1) c->nproxy = 1;
    if (c->nproxy > RC_MAX_PROXY) c->nproxy = RC_MAX_PROXY;
    if (c->nproxy > world - 1) c->nproxy = world - 1;
    c->idle_ns = (uint64_t)env_long("K31_ROCE_IDLE_MS", 1000) * 1000000ull;
    c->poll_eager = (int)env_long("K31_PEX_SHARE_EAGER", 0);
    c->park_ns = (uint64_t)env_long("K31_PARK_MS", 0) * 1000000ull;
    c->park_nap_ns = (uint64_t)env_long("K31_PARK_NAP_US", 1000) * 1000ull;
    if (c->park_nap_ns < 50000ull) c->park_nap_ns = 50000ull;
    long tmo = env_long("K31_ROCE_TIMEOUT_MS", 30000);
    if (tmo < 1) tmo = 1;

    // pinned region: anonymous memory (2 MiB aligned, THP), registered with CUDA and with the NIC
    void* p = mmap(0, c->region_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "k31_roce rank %d: mmap %zu: %s\n", rank, c->region_bytes, strerror(errno)); release(c); return K31_ROCE_ERR_INIT; }
    madvise(p, c->region_bytes, MADV_HUGEPAGE);
    memset(p, 0, c->region_bytes);
    c->region = (uint8_t*)p;
    if (cudaHostRegister(p, c->region_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        fprintf(stderr, "k31_roce rank %d: cudaHostRegister failed\n", rank);
        munmap(p, c->region_bytes); c->region = 0; release(c); return K31_ROCE_ERR_CUDA;
    }
    uint8_t* d = 0;
    if (cudaHostGetDevicePointer((void**)&d, p, 0) != cudaSuccess || cudaMalloc((void**)&c->dstate, 64) != cudaSuccess ||
        cudaMemset(c->dstate, 0, 64) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        fprintf(stderr, "k31_roce rank %d: CUDA setup failed\n", rank);
        release(c); return K31_ROCE_ERR_CUDA;
    }
    c->dev.ring = (uint32_t*)(d + RC_RING_OFF);
    c->dev.err = (uint32_t*)(d + RC_ERR_OFF);
    c->dev.abort_word = (uint32_t*)(d + RC_ABORT_OFF);
    c->dev.flags = (uint32_t*)(d + RC_FLAG_OFF);
    c->dev.recv = d + RC_RECV_OFF;
    c->dev.send = d + c->send_off;
    c->dev.dstate = c->dstate;
    c->dev.slot_bytes = c->slot_bytes;
    c->dev.timeout_ns = (uint64_t)tmo * 1000000ull;
    c->dev.world = world; c->dev.rank = rank;
    c->dev.pdl = (int)env_long("K31_ROCE_PDL", 1);
    c->dev.stripes = 1;
    c->tracing = (int)env_long("K31_ROCE_TRACE", 0);
    if (c->tracing) {
        c->ctrace = (uint64_t*)calloc((size_t)K31_ROCE_TRACE_N * 3, 8);
        if (cudaHostAlloc((void**)&c->gtrace, (size_t)K31_ROCE_TRACE_N * 16, cudaHostAllocMapped) != cudaSuccess || !c->ctrace) {
            release(c); return K31_ROCE_ERR_CUDA;
        }
        memset(c->gtrace, 0, (size_t)K31_ROCE_TRACE_N * 16);
        c->dev.trace = c->gtrace;
        c->trace_from = 1;
        calibrate(c);
    }

    if (topo_want != 0) c->nproxy = 1;
    if (open_verbs(c, topo_want)) { fprintf(stderr, "k31_roce rank %d: %s\n", rank, c->err); release(c); return K31_ROCE_ERR_INIT; }
    if (boot_connect(c, master_ip, port)) { release(c); return K31_ROCE_ERR_INIT; }
    rc_blob mine, all[K31_ROCE_MAX_WORLD];
    memset(&mine, 0, sizeof mine);
    mine.rank  = (uint32_t)rank;
    mine.n_hca = (uint32_t)c->n_hca;
    mine.addr  = (uint64_t)(uintptr_t)c->region;
    for (int h = 0; h < c->n_hca; h++) {
        mine.rkey[h]   = c->hca[h].mr->rkey;
        mine.mtu[h]    = (uint32_t)c->hca[h].port_mtu;
        mine.lid[h]    = (uint16_t)c->hca[h].lid;
        mine.prefix[h] = c->hca[h].prefix;
        mine.gid_v2[h] = c->hca[h].gid_v2;
        mine.ipv4[h]   = c->hca[h].ipv4;
        memcpy(mine.gid[h], c->hca[h].gid.raw, 16);
        for (int q = 0; q < world; q++) mine.qpn[h][q] = q == rank ? 0u : c->hca[h].qp[q]->qp_num;
    }
    if (boot_allgather(c, &mine, all, sizeof mine, RC_BOOT_MS)) { release(c); return K31_ROCE_ERR_INIT; }
    int local_ok = 1;
    for (int q = 0; q < world; q++) {
        if (all[q].rank != (uint32_t)q) {
            snprintf(c->err, sizeof c->err, "bootstrap blob %d says rank %u", q, all[q].rank);
            local_ok = 0;
            break;
        }
    }
    if (local_ok && match_and_connect(c, all, topo_want) != 0) local_ok = 0;
    if (!local_ok) fprintf(stderr, "k31_roce rank %d: %s\n", rank, c->err);
    uint8_t ok_b = local_ok ? 1u : 0u, all_ok[K31_ROCE_MAX_WORLD] = {0};
    if (boot_allgather(c, &ok_b, all_ok, 1, RC_BOOT_MS)) { release(c); return K31_ROCE_ERR_INIT; }
    for (int q = 0; q < world; q++) {
        if (!all_ok[q]) { release(c); return K31_ROCE_ERR_INIT; }
    }
    // every rank's QPs are in RTS before anyone posts
    if (k31_roce_barrier(c)) { release(c); return K31_ROCE_ERR_INIT; }
    c->running = 1;
    for (int t = 0; t < c->nproxy; t++) {
        c->targ[t].t = t;
        c->targ[t].c = c;                  // set before the thread reads it
        if (pthread_create(&c->thread[t], 0, proxy_main, &c->targ[t])) { c->targ[t].c = 0; release(c); return K31_ROCE_ERR_INIT; }
    }
    for (int i = 0; i < 20000 && __atomic_load_n(&c->nstarted, __ATOMIC_ACQUIRE) < c->nproxy; i++) usleep(100);
    if (k31_roce_barrier(c)) { release(c); return K31_ROCE_ERR_INIT; }
    if (rank == 0 || env_long("K31_ROCE_VERBOSE", 0)) {
        char hlist[160] = ""; size_t ho = 0;
        for (int h = 0; h < c->n_hca; h++)
            ho += (size_t)snprintf(hlist + ho, sizeof hlist - ho, "%s%s(gid=%d)", h ? "," : "", c->hca[h].name, c->hca[h].gid_index);
        fprintf(stderr, "k31_roce rank %d: up, world %d, topo %s%s (%d HCA(s): %s, %d stripe(s)/peer), mtu %d, inline %d B (broadcasts <= %d B in pieces), "
                "slot %zu B, region %.1f MiB, %d proxy thread(s) on cpu %d%s, one-shot <= %zu B, blocks <= %d, pdl %d, timeout %ld ms\n",
                rank, world, c->ring4 ? "ring4" : "full", c->ring_sim ? "-sim" : "", c->n_hca, hlist, c->n_stripe,
                128 << c->hca[0].port_mtu, c->max_inline, c->inline_max, c->slot_bytes, c->region_bytes / 1048576.0,
                c->nproxy, c->cpus[0], c->nproxy > 1 ? ".." : "", c->oneshot_max, c->max_blocks, c->dev.pdl, tmo);
    }
    *out = c;
    return 0;
}

void k31_roce_destroy(k31_roce* c) {
    if (!c) return;
    // a short barrier so no rank tears down its QPs while a peer still writes to it (a dead peer: give up after 10 s)
    uint8_t one = 1, all[K31_ROCE_MAX_WORLD];
    boot_allgather(c, &one, all, 1, 10000);
    release(c);
}

static int dead(k31_roce* c) {
    return __atomic_load_n(&c->failed, __ATOMIC_ACQUIRE) || __atomic_load_n((uint32_t*)(c->region + RC_ERR_OFF), __ATOMIC_ACQUIRE);
}

int k31_roce_status(k31_roce* c, char* msg, size_t len) {
    if (!dead(c)) { if (msg && len) msg[0] = 0; return 0; }
    if (msg && len) {
        volatile uint32_t* e = rc_err(c);
        if (e[0]) {
            const uint32_t tag = e[3], miss = e[2];
            char ranks[96] = ""; size_t o = 0;
            for (int r = 0; r < c->world; r++)
                if (miss & (1u << r)) o += (size_t)snprintf(ranks + o, sizeof ranks - o, "%s%d", o ? " " : "", r);
            const char* what = tag == 0x11 ? "all-reduce one-shot" : tag == 0x21 ? "all-reduce two-shot phase 1" :
                               tag == 0x22 ? "all-reduce two-shot phase 2" : tag == 0x31 ? "all-gather" :
                               tag == 0x32 ? "all-gather (2 segments)" : tag == 0x33 ? "all-to-all" :
                               tag == 0x41 ? "asynchronous gather (take)" :
                               tag == 0x42 ? "asynchronous reduce (take)" : "collective";
            if (e[0] == K31_ROCE_E_TIMEOUT)
                snprintf(msg, len, "%s seq %u timed out after %u ms on rank %u waiting for rank(s) %s", what, e[1], e[4], e[5], ranks);
            else
                snprintf(msg, len, "%s seq %u aborted on rank %u (proxy failure: %s); not yet arrived: rank(s) %s", what, e[1], e[5],
                         c->failed ? c->err : "?", ranks);
        } else {
            snprintf(msg, len, "%s", c->err);
        }
    }
    return K31_ROCE_ERR_DEAD;
}

int k31_roce_prefetch(k31_roce* c, const k31_pf_region* regions, int n) {
    if (n < 0 || n > K31_ROCE_PF_MAX || (n > 0 && !regions)) return K31_ROCE_ERR_ARG;
    k31_roce_pf* pf = &c->pf_next;
    memset(pf, 0, sizeof *pf);
    c->pf_pending = 0;
    uint64_t budget = c->pf_bytes;
    pf->chunk = c->pf_chunk; pf->threads = c->pf_threads;
    for (int i = 0; i < n && budget >= 16; i++) {
        const uint64_t a = (uint64_t)(uintptr_t)regions[i].ptr & ~(uint64_t)15;
        uint64_t b = (((uint64_t)(uintptr_t)regions[i].ptr + regions[i].bytes + 15) & ~(uint64_t)15) - a;
        if (!regions[i].ptr || regions[i].bytes == 0) continue;
        if (b > budget) b = budget & ~(uint64_t)15;
        if (b > 0xfffffff0u) b = 0xfffffff0u;
        const uint32_t r = pf->count;
        pf->p[r] = a; pf->bytes[r] = (uint32_t)b;
        pf->first[r + 1] = pf->first[r] + (uint32_t)((b + pf->chunk - 1) / pf->chunk);
        pf->count = r + 1;
        budget -= b;
    }
    for (uint32_t r = pf->count; r < K31_ROCE_PF_MAX; r++) pf->first[r + 1] = pf->first[pf->count];
    c->pf_pending = pf->count != 0;
    return 0;
}

// the device block of one launch: c->dev plus the pending hints (consumed)
static k31_roce_dev launch_dev(k31_roce* c) {
    k31_roce_dev d = c->dev;
    if (c->pf_pending) { d.pf = c->pf_next; c->pf_pending = 0; }
    return d;
}

static int ar_launch(k31_roce* c, void* in0, void* out0, size_t n0, int om0, void* in1, void* out1, size_t n1, int om1,
                     int mode, cudaStream_t s) {
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    const size_t bytes = (n0 + n1) * (mode == 1 ? 2 : 4);
    if (bytes > c->max_bytes) return K31_ROCE_ERR_SIZE;
    k31_roce_seg seg[2] = {{in0, out0, n0, om0}, {in1, out1, n1, om1}};
    const k31_roce_dev d = launch_dev(c);
    return k31_roce_dev_allreduce(&d, seg, mode, bytes > c->oneshot_max, c->max_blocks, s);
}

int k31_roce_allreduce_f32(k31_roce* c, float* buf, size_t n, cudaStream_t s) {
    return ar_launch(c, buf, 0, n, 0, 0, 0, 0, 0, 0, s);
}

int k31_roce_allreduce_bf16(k31_roce* c, void* buf, size_t n, cudaStream_t s) {
    return ar_launch(c, buf, 0, n, 0, 0, 0, 0, 0, 1, s);
}

int k31_roce_allreduce_f32_bf16(k31_roce* c, float* buf, void* out, size_t n, cudaStream_t s) {
    return ar_launch(c, buf, out, n, K31_ROCE_SET, 0, 0, 0, 0, 2, s);
}

int k31_roce_allreduce_f32_res(k31_roce* c, float* buf, void* prefix, size_t n, int mode, cudaStream_t s) {
    if (mode != K31_ROCE_SET && mode != K31_ROCE_ADD) return K31_ROCE_ERR_ARG;
    return ar_launch(c, buf, prefix, n, mode, 0, 0, 0, 0, 2, s);
}

int k31_roce_allreduce2_f32_bf16(k31_roce* c, float* a, size_t na, void* a_out, float* b, size_t nb, void* b_out,
                                 cudaStream_t s) {
    if (!na || !nb) return K31_ROCE_ERR_ARG;
    return ar_launch(c, a, a_out, na, K31_ROCE_SET, b, b_out, nb, K31_ROCE_SET, 2, s);
}

static int ag2_launch(k31_roce* c, const void* a_local, void* a_out, size_t a_row_bytes, const void* b_local, void* b_out,
                      const uint32_t* b_row_bytes, uint32_t b_uniform, size_t rows, const void* sh, void* prefix,
                      cudaStream_t s) {
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    k31_roce_ag2 a;
    memset(&a, 0, sizeof a);
    uintptr_t al = (uintptr_t)a_local | (uintptr_t)a_out | (uintptr_t)b_local | (uintptr_t)b_out | (uintptr_t)sh | (uintptr_t)prefix;
    if ((al & 15) != 0 || a_row_bytes % 16 != 0 || rows == 0 || rows > 65535) return K31_ROCE_ERR_ARG;
    if (a_row_bytes && (!a_local || !a_out)) return K31_ROCE_ERR_ARG;
    for (int r = 0; r < c->world; r++) {
        const uint32_t w = b_row_bytes ? b_row_bytes[r] : b_uniform;
        if (w % 16 != 0) return K31_ROCE_ERR_ARG;
        a.boff[r + 1] = a.boff[r] + w / 16;
        if (rows * (a_row_bytes + w) > c->max_bytes) return K31_ROCE_ERR_SIZE;
    }
    if (a.boff[c->world] && (!b_local || (!b_out && !prefix) || (prefix && !sh))) return K31_ROCE_ERR_ARG;
    a.a_local = (const uint8_t*)a_local; a.a_out = (uint8_t*)a_out;
    a.b_local = (const uint8_t*)b_local; a.b_out = (uint8_t*)b_out;
    a.sh = (const uint8_t*)sh; a.prefix = (uint8_t*)prefix;
    a.au = (uint32_t)(a_row_bytes / 16); a.rows = (uint32_t)rows;
    const k31_roce_dev d = launch_dev(c);
    return k31_roce_dev_allgather2(&d, &a, c->max_blocks, s);
}

int k31_roce_allgather_cols2(k31_roce* c, const void* a_local, void* a_out, size_t a_row_bytes, const void* b_local,
                             void* b_out, const uint32_t* b_row_bytes, size_t rows, cudaStream_t s) {
    if (!b_row_bytes || !b_out) return K31_ROCE_ERR_ARG;
    return ag2_launch(c, a_local, a_out, a_row_bytes, b_local, b_out, b_row_bytes, 0, rows, 0, 0, s);
}

int k31_roce_allgather_cols_res(k31_roce* c, const void* local, void* up_out, size_t rows, size_t row_bytes,
                                const void* sh, void* prefix, cudaStream_t s) {
    if (!sh || !prefix || row_bytes == 0 || row_bytes > 0xffffffffu) return K31_ROCE_ERR_ARG;
    return ag2_launch(c, 0, 0, 0, local, up_out, 0, (uint32_t)row_bytes, rows, sh, prefix, s);
}

int k31_roce_allgather(k31_roce* c, const void* local, void* out, size_t bytes_per_rank, cudaStream_t s) {
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (bytes_per_rank > c->max_bytes) return K31_ROCE_ERR_SIZE;
    const k31_roce_dev d = launch_dev(c);
    return k31_roce_dev_allgather(&d, local, out, 1, bytes_per_rank, c->max_blocks, s);
}

int k31_roce_allgather_cols(k31_roce* c, const void* local, void* out, size_t rows, size_t row_bytes, cudaStream_t s) {
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (rows * row_bytes > c->max_bytes) return K31_ROCE_ERR_SIZE;
    const k31_roce_dev d = launch_dev(c);
    return k31_roce_dev_allgather(&d, local, out, rows, row_bytes, c->max_blocks, s);
}

int k31_roce_alltoall(k31_roce* c, const void* send, void* out, size_t bytes_per_peer, cudaStream_t s) {
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if ((size_t)c->world * bytes_per_peer > c->max_bytes) return K31_ROCE_ERR_SIZE;
    const k31_roce_dev d = launch_dev(c);
    return k31_roce_dev_alltoall(&d, send, out, bytes_per_peer, c->max_blocks, s);
}

// GPU <-> CPU ping-pongs; offset from the round trip with the smallest duration (both legs assumed equal)
static void calibrate(k31_roce* c) {
    const int n = 200;
    uint64_t* p = 0;
    cudaStream_t s;
    if (cudaHostAlloc((void**)&p, (size_t)(4 + 2 * n + 2) * 8, cudaHostAllocMapped) != cudaSuccess) return;
    memset(p, 0, (size_t)(4 + 2 * n + 2) * 8);
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    std::vector<uint64_t> c1(n + 1), c2(n + 1);
    if (k31_roce_dev_calib(p, n, s) == 0) {
        for (int i = 1; i <= n; i++) {
            const uint64_t t0 = now_ns();
            while (__atomic_load_n(p, __ATOMIC_ACQUIRE) != (uint64_t)i && now_ns() - t0 < 2000000000ull) {}
            c1[i] = real_ns();
            c2[i] = real_ns();
            __atomic_store_n(p + 1, (uint64_t)i, __ATOMIC_RELEASE);
        }
        cudaStreamSynchronize(s);
        uint64_t best = ~0ull;
        for (int i = 1; i <= n; i++) {
            const uint64_t g1 = p[2 + 2 * i], g2 = p[3 + 2 * i];
            if (g2 - g1 < best) { best = g2 - g1; c->clk_off = ((int64_t)(c1[i] - g1) + (int64_t)(c2[i] - g2)) / 2; }
        }
        fprintf(stderr, "TRACE rank %d clock calibration: GPU->CPU->GPU round trip min %llu ns\n", c->rank, (unsigned long long)best);
    }
    cudaStreamDestroy(s);
    cudaFreeHost(p);
}

static int cmp_i64(const void* a, const void* b) {
    const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
    return x < y ? -1 : x > y;
}

// medians (p10 / p90) over the sequences traced since the last report (at most the last K31_ROCE_TRACE_N)
void k31_roce_trace_report(k31_roce* c, const char* label) {
    if (!c->tracing) return;
    const uint32_t last = c->st_last;
    if (!label) { c->trace_from = last + 1; return; }
    uint32_t from = c->trace_from;
    if (last - from >= K31_ROCE_TRACE_N) from = last - K31_ROCE_TRACE_N + 1;
    const char* name[10] = {"gpu ring -> cpu sees", "cpu post", "cpu post -> cpu sees peers' flags", "gpu ring -> gpu sees flags",
                            "cpu sees flags -> gpu sees flags", "gpu ring -> next gpu ring",
                            "odd seq: gpu ring -> gpu sees flags", "odd seq: gpu flags -> next gpu ring",
                            "even seq: gpu ring -> gpu sees flags", "even seq: gpu flags -> next gpu ring"};
    int64_t* v = (int64_t*)malloc(sizeof(int64_t) * 10 * K31_ROCE_TRACE_N);
    int n = 0, np[2] = {0, 0};
    for (uint32_t q = from; q + 1 <= last && n < K31_ROCE_TRACE_N; q++) {
        const uint64_t* g = c->gtrace + (size_t)(q % K31_ROCE_TRACE_N) * 2;
        const uint64_t* g2 = c->gtrace + (size_t)((q + 1) % K31_ROCE_TRACE_N) * 2;
        const uint64_t* t = c->ctrace + (size_t)(q % K31_ROCE_TRACE_N) * 3;
        if (!g[0] || !g[1] || !t[0]) continue;
        v[0 * K31_ROCE_TRACE_N + n] = (int64_t)(t[0] - g[0]) - c->clk_off;
        v[1 * K31_ROCE_TRACE_N + n] = (int64_t)(t[1] - t[0]);
        v[2 * K31_ROCE_TRACE_N + n] = (int64_t)(t[2] - t[1]);
        v[3 * K31_ROCE_TRACE_N + n] = (int64_t)(g[1] - g[0]);
        v[4 * K31_ROCE_TRACE_N + n] = (int64_t)(g[1] - t[2]) + c->clk_off;
        v[5 * K31_ROCE_TRACE_N + n] = (int64_t)(g2[0] - g[0]);
        n++;
        if (g2[0]) {
            const int par = (q & 1u) ? 0 : 1;
            v[(6 + 2 * par) * K31_ROCE_TRACE_N + np[par]] = (int64_t)(g[1] - g[0]);
            v[(7 + 2 * par) * K31_ROCE_TRACE_N + np[par]] = (int64_t)(g2[0] - g[1]);
            np[par]++;
        }
    }
    fprintf(stderr, "TRACE rank %d %s: %d seqs (%u..%u), ns p10 / p50 / p90\n", c->rank, label, n, from, last);
    for (int k = 0; k < 10; k++) {
        const int m = k < 6 ? n : np[(k - 6) / 2];
        if (m <= 0) continue;
        qsort(v + k * K31_ROCE_TRACE_N, (size_t)m, sizeof(int64_t), cmp_i64);
        const int64_t* x = v + k * K31_ROCE_TRACE_N;
        fprintf(stderr, "TRACE   %-36s %9lld %9lld %9lld\n", name[k], (long long)x[m / 10], (long long)x[m / 2], (long long)x[m * 9 / 10]);
    }
    free(v);
    c->trace_from = last + 1;
}

long k31_roce_tune(k31_roce* c, int what, long value) {
    long old = -1;
    if (what == K31_ROCE_TUNE_ONESHOT_MAX) { old = (long)c->oneshot_max; if (value >= 0) c->oneshot_max = (size_t)value; }
    if (what == K31_ROCE_TUNE_BLOCKS) { old = c->max_blocks; if (value >= 1 && value <= 32) c->max_blocks = (int)value; }
    if (what == K31_ROCE_TUNE_PF_BYTES) { old = c->pf_bytes; if (value >= 0) c->pf_bytes = (uint32_t)value; }
    if (what == K31_ROCE_TUNE_PF_CHUNK) { old = c->pf_chunk; if (value >= 4096) c->pf_chunk = (uint32_t)value & ~4095u; }
    if (what == K31_ROCE_TUNE_PDL) { old = c->dev.pdl; if (value >= 0 && value <= 3) c->dev.pdl = (int)value; }
    if (what == K31_ROCE_TUNE_PF_THREADS) { old = c->pf_threads; if (value >= 1 && value <= 480) c->pf_threads = (uint32_t)value; }
    return old;
}

uint64_t k31_roce_stat(k31_roce* c, int which) {
    switch (which) {
    case 0: return c->st_ops;
    case 1: { uint64_t v = 0; for (int t = 0; t < c->nproxy; t++) v += c->st_wrs[t]; return v; }
    case 2: { uint64_t v = 0; for (int t = 0; t < c->nproxy; t++) v += c->st_inline[t]; return v; }
    case 3: return c->st_last;
    case 4: return c->st_relays;
    default: return 0;
    }
}


// ------------------------------------------------------------------------------------------------ asynchronous operations
int k31_roce_async_init(k31_roce* c, int nslots, const size_t* send_bytes, const size_t* recv_bytes) {
    if (!c || c->aregion || c->ring4 || c->n_stripe > 1 || nslots < 1 || nslots > K31_ROCE_ASLOTS || c->nproxy != 1) return K31_ROCE_ERR_ARG;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    size_t off = RC_ACTRL;
    for (int i = 0; i < nslots; i++) {
        if (send_bytes[i] == 0 || recv_bytes[i] == 0 || send_bytes[i] > ((size_t)1 << 31) || recv_bytes[i] > ((size_t)1 << 28)) return K31_ROCE_ERR_ARG;
        c->a_send_bytes[i] = (send_bytes[i] + (size_t)c->world * ROCE12_SLICE_PAD + 4095) & ~(size_t)4095;
        c->a_recv_bytes[i] = (recv_bytes[i] + ROCE12_SLICE_PAD + 4095) & ~(size_t)4095;
        c->a_send_off[i] = off; off += c->a_send_bytes[i];
        c->a_recv_off[i] = off; off += (size_t)2 * c->world * c->a_recv_bytes[i];
    }
    const size_t bytes = (off + ((size_t)2 << 20) - 1) & ~(((size_t)2 << 20) - 1);
    void* p = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { fprintf(stderr, "k31_roce rank %d: async mmap %zu: %s\n", c->rank, bytes, strerror(errno)); return K31_ROCE_ERR_INIT; }
    madvise(p, bytes, MADV_HUGEPAGE);
    memset(p, 0, bytes);
    uint8_t* d = 0;
    if (cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
        fprintf(stderr, "k31_roce rank %d: async cudaHostRegister(%zu bytes) failed\n", c->rank, bytes);
        munmap(p, bytes); return K31_ROCE_ERR_CUDA;
    }
    struct ibv_mr* mr = 0;
    uint32_t* ep = 0;
    if (cudaHostGetDevicePointer((void**)&d, p, 0) != cudaSuccess || cudaMalloc((void**)&ep, K31_ROCE_ASLOTS * 4) != cudaSuccess ||
        cudaMemset(ep, 0, K31_ROCE_ASLOTS * 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
        !(mr = ibv_reg_mr(c->hca[0].pd, p, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE))) {
        fprintf(stderr, "k31_roce rank %d: async region setup failed (%zu bytes): %s\n", c->rank, bytes, strerror(errno));
        if (ep) cudaFree(ep);
        cudaHostUnregister(p); munmap(p, bytes); return K31_ROCE_ERR_INIT;
    }
    rc_ablob mine, all[K31_ROCE_MAX_WORLD];
    memset(&mine, 0, sizeof mine);
    mine.addr = (uint64_t)(uintptr_t)p; mine.rkey = mr->rkey; mine.bytes = (uint32_t)(bytes >> 12);
    if (boot_allgather(c, &mine, all, sizeof mine, RC_BOOT_MS)) { ibv_dereg_mr(mr); cudaFree(ep); cudaHostUnregister(p); munmap(p, bytes); return K31_ROCE_ERR_INIT; }
    for (int q = 0; q < c->world; q++) {
        if (all[q].bytes != mine.bytes) {
            fprintf(stderr, "k31_roce rank %d: rank %d has another async slot table\n", c->rank, q);
            ibv_dereg_mr(mr); cudaFree(ep); cudaHostUnregister(p); munmap(p, bytes); return K31_ROCE_ERR_ARG;
        }
        c->peer_aaddr[q] = all[q].addr; c->peer_arkey[q] = all[q].rkey;
    }
    memset(c->a_seq, 0, sizeof c->a_seq); memset(c->a_pend, 0, sizeof c->a_pend);
    for (int i = 0; i < K31_ROCE_ASLOTS; i++) { c->a_g0[i] = 0; c->a_gn[i] = c->world; }
    c->adev = d; c->aregion_bytes = bytes; c->amr = mr; c->aepoch = ep; c->anslots = nslots;
    __atomic_store_n(&c->aregion, (uint8_t*)p, __ATOMIC_RELEASE);      // the proxy may see async descriptors from here on
    if (k31_roce_barrier(c)) return K31_ROCE_ERR_INIT;
    if (c->rank == 0 || env_long("K31_ROCE_VERBOSE", 0))
        fprintf(stderr, "k31_roce rank %d: async operations ready, %d slots, region %.1f MiB\n", c->rank, nslots, bytes / 1048576.0);
    return 0;
}

static int aslot_of(k31_roce* c, int slot, k31_roce_aslot* a) {
    if (!c->aregion || slot < 0 || slot >= c->anslots) return K31_ROCE_ERR_ARG;
    a->send = c->adev + c->a_send_off[slot];
    a->recv = c->adev + c->a_recv_off[slot];
    a->line = (uint32_t*)(c->adev + (size_t)slot * 2 * K31_ROCE_FLAG_LINE);
    a->aepoch = c->aepoch + slot;
    a->recv_bytes = c->a_recv_bytes[slot];
    a->g0 = (uint32_t)c->a_g0[slot]; a->gn = (uint32_t)c->a_gn[slot];
    return 0;
}

int k31_roce_async_group(k31_roce* c, int slot, int g0, int gn) {
    if (!c || !c->aregion || slot < 0 || slot >= c->anslots || g0 < 0 || gn < 1 || g0 + gn > c->world || c->rank < g0 || c->rank >= g0 + gn)
        return K31_ROCE_ERR_ARG;
    __atomic_store_n(&c->a_g0[slot], g0, __ATOMIC_RELEASE);
    __atomic_store_n(&c->a_gn[slot], gn, __ATOMIC_RELEASE);
    return 0;
}

void* k31_roce_async_send_ptr(k31_roce* c, int slot) {
    k31_roce_aslot a;
    return aslot_of(c, slot, &a) ? 0 : (void*)a.send;
}

int k31_roce_stage(k31_roce* c, int slot, size_t dst_off, const void* src, size_t bytes, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || dst_off % 16 != 0 || dst_off + bytes > c->a_send_bytes[slot]) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_astage((const uint8_t*)src, a.send + dst_off, bytes, s);
}

static int apost(k31_roce* c, int slot, uint32_t kind, const void* src, size_t bytes, size_t chunk, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || bytes == 0 || bytes > c->a_send_bytes[slot] || bytes > 0xffffffffull) return K31_ROCE_ERR_ARG;
    if (kind == K31_ROCE_DB_ASCATTER) {
        if (chunk == 0 || chunk % 16 != 0 || chunk > c->a_recv_bytes[slot] || chunk >= ((size_t)1 << 28)) return K31_ROCE_ERR_ARG;
    } else if (bytes > c->a_recv_bytes[slot]) return K31_ROCE_ERR_ARG;
    if (src && src != (const void*)a.send) {
        int rc = k31_roce_dev_astage((const uint8_t*)src, a.send, bytes, s);
        if (rc) return rc;
    }
    return k31_roce_dev_apost(&c->dev, &a, kind | (uint32_t)slot, (uint32_t)bytes, (uint32_t)chunk, s);
}
int k31_roce_post_bcast(k31_roce* c, int slot, const void* src, size_t bytes, cudaStream_t s) {
    return apost(c, slot, K31_ROCE_DB_ABCAST, src, bytes, 0, s);
}
int k31_roce_post_scatter(k31_roce* c, int slot, const void* src, size_t bytes, size_t chunk, cudaStream_t s) {
    return apost(c, slot, K31_ROCE_DB_ASCATTER, src, bytes, chunk, s);
}

int k31_roce_take_gather(k31_roce* c, int slot, size_t src_off, const void* mine, void* out, size_t bytes, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a)) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_atake_gather(&c->dev, &a, src_off, mine, out, bytes, s);
}

int k31_roce_take_reduce_bf16(k31_roce* c, int slot, const void* mine, void* out, size_t n, int mode, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || (mode != K31_ROCE_SET && mode != K31_ROCE_ADD) || a.g0 != 0 || (int)a.gn != c->world) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_atake_reduce(&c->dev, &a, mine, out, n, mode, s);
}

int k31_roce_post_bcast_p12(k31_roce* c, int slot, const void* src_bf16, size_t raw_bytes, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || !src_bf16 || raw_bytes == 0 || raw_bytes + ROCE12_SLICE_PAD > c->a_send_bytes[slot]) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_post_p12(&c->dev, &a, slot, 0, src_bf16, 0, 0, raw_bytes, s);
}

int k31_roce_post_scatter_p12(k31_roce* c, int slot, const void* src_bf16, size_t raw_bytes, size_t raw_chunk, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || !src_bf16 || raw_chunk == 0 || raw_bytes != (size_t)c->world * raw_chunk) return K31_ROCE_ERR_ARG;
    if ((size_t)c->world * (raw_chunk + ROCE12_SLICE_PAD) > c->a_send_bytes[slot]) return K31_ROCE_ERR_SIZE;
    return k31_roce_dev_post_p12(&c->dev, &a, slot, 1, src_bf16, 0, 0, raw_chunk, s);
}

int k31_roce_post_scatter_p12_f32(k31_roce* c, int slot, const float* src_f32, __nv_bfloat16* own_bf16,
                                  size_t total_elems, size_t chunk_elems, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    const size_t raw_chunk = chunk_elems * 2;
    if (aslot_of(c, slot, &a) || !src_f32 || !own_bf16 || chunk_elems == 0 || total_elems != (size_t)c->world * chunk_elems)
        return K31_ROCE_ERR_ARG;
    if ((size_t)c->world * (raw_chunk + ROCE12_SLICE_PAD) > c->a_send_bytes[slot]) return K31_ROCE_ERR_SIZE;
    return k31_roce_dev_post_p12(&c->dev, &a, slot, 1, src_f32, own_bf16, 1, raw_chunk, s);
}

int k31_roce_take_gather_p12(k31_roce* c, int slot, const void* mine_bf16, void* out_bf16, size_t raw_chunk, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a)) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_take_gather_p12(&c->dev, &a, mine_bf16, out_bf16, raw_chunk, s);
}

int k31_roce_take_reduce_bf16_p12(k31_roce* c, int slot, const void* mine_bf16, void* out_bf16, size_t chunk_elems, int mode, cudaStream_t s) {
    k31_roce_aslot a;
    if (dead(c)) return K31_ROCE_ERR_DEAD;
    if (aslot_of(c, slot, &a) || (mode != K31_ROCE_SET && mode != K31_ROCE_ADD) || a.g0 != 0 || (int)a.gn != c->world) return K31_ROCE_ERR_ARG;
    return k31_roce_dev_take_reduce_p12(&c->dev, &a, mine_bf16, out_bf16, chunk_elems, mode, s);
}
