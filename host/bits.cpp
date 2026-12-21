// host/bits.cpp: the 3 / 4 bit exchange while running (host/bits.h). The transfer (bx_*) is
// shared by the TP ranks and pexd (host/pex.cu pex_node_bits); eng_bits_* is the TP ranks' side.
#include "bits.h"
#include "fwd.h"
#include "model.h"
#include "pex.h"
#include "comm.h"
#include "st.h"
#include "cores.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

static double bx_now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

const char* bits_why(int c) {
    switch (c) {
        case K31_BITS_OK: return "ok";
        case K31_BITS_E_LIST: return "bad pair list (values, an expert twice in a layer)";
        case K31_BITS_E_TABLE: return "the layer's table on that place holds one form only (or two tables, K31_XMIX_TWO)";
        case K31_BITS_E_FORM: return "u is not EXL3 or d is not MXFP4 there now";
        case K31_BITS_E_FILE: return "a tensor is missing in the weight files or has another size";
        case K31_BITS_E_PLACE: return "u or d is not on the pair's place";
        case K31_BITS_E_BUSY: return "an exchange is running";
        case K31_BITS_E_LINK: return "no link to that Pendant (or the Pendant serves more than one link)";
        case K31_BITS_E_MEM: return "no memory for the read buffers";
    }
    return "?";
}

int bits_batches(std::vector<int32_t>& v, std::vector<int32_t>* bat) {
    const size_t P = K31_BITS_PAIR_INTS, n = v.size() / P;
    static const int key[5] = {1, 0, 2, 3, 4};      // (Lu, place, u, Ld, d): the layers in order (the panel's sweep follows them)
    std::vector<size_t> o(n); for (size_t i = 0; i < n; i++) o[i] = i;
    std::sort(o.begin(), o.end(), [&](size_t a, size_t b) {
        for (int k = 0; k < 5; k++) if (v[P * a + key[k]] != v[P * b + key[k]]) return v[P * a + key[k]] < v[P * b + key[k]];
        return false;
    });
    std::vector<int32_t> w(v.size());
    for (size_t i = 0; i < n; i++) for (size_t k = 0; k < P; k++) w[P * i + k] = v[P * o[i] + k];
    v.swap(w);
    bat->assign(n, 0);
    int nb = 0, curL = -1, ntp = 0; int npx[K31_PEX_MAX]; memset(npx, 0, sizeof npx);
    for (size_t i = 0; i < n; i++) {      // a batch: one layer Lu, at most K31_BITS_TP_BATCH TP pairs and K31_BITS_PEX_BATCH of each Pendant
        const int pl = v[P * i], L = v[P * i + 1];
        const int full = pl < 0 ? ntp >= K31_BITS_TP_BATCH : (pl < K31_PEX_MAX && npx[pl] >= K31_BITS_PEX_BATCH);
        if (L != curL || full) { nb++; curL = L; ntp = 0; memset(npx, 0, sizeof npx); }
        if (pl < 0) ntp++; else if (pl < K31_PEX_MAX) npx[pl]++;
        (*bat)[i] = nb - 1;
    }
    return nb;
}

// ------------------------------------------------------------------------------------------------ the transfer
int bx_file(bx_job* J, const std::string& path) {
    auto it = J->fidx.find(path);
    if (it != J->fidx.end()) return it->second;
    J->files.push_back(path);
    return J->fidx[path] = (int)J->files.size() - 1;
}
std::vector<k31_moe_expert>* bx_table(bx_job* J, k31_moe_layer* t) {
    auto it = J->tab.find(t);
    if (it != J->tab.end()) return &it->second;
    if (!t->experts || t->n_experts != K31_E) return 0;
    std::vector<k31_moe_expert> h((size_t)K31_E);
    if (cudaMemcpy(h.data(), t->experts, h.size() * sizeof h[0], cudaMemcpyDeviceToHost) != cudaSuccess) return 0;
    return &(J->tab[t] = h);
}
static int bx_is_mx(const k31_moe_expert& x) { for (int j = 0; j < 3; j++) if (!x.tr[j] || (const void*)x.suh[j] != (const void*)x.tr[j]) return 0; return 1; }
static int bx_is_x3(const k31_moe_expert& x) {
    for (int j = 0; j < 3; j++) if (!x.tr[j] || !x.suh[j] || !x.svh[j] || (const void*)x.suh[j] == (const void*)x.tr[j]) return 0;
    return 1;
}
// the bytes each source must have (table order j = w1, w3, w2: k x n = d x i, d x i, i x d)
static int64_t bx_want(const k31_moe_layer* t, int s) {
    if (s < 3) return K31_MX4_SLICE_BYTES;
    const int j = (s - 3) / 3, part = (s - 3) % 3;
    const int64_t k = j < 2 ? t->d : t->i, n = j < 2 ? t->i : t->d;
    return part == 0 ? k * n * t->K / 8 : part == 1 ? 2 * k : 2 * n;
}
static int bx_mix_ok(const k31_moe_layer* t) {
    return t && t->fmt == K31_MOE_FMT_MIX && t->d == K31_D && t->i == K31_I_R && t->K >= 2 && t->K <= 4;
}
int bx_check(bx_job* J, const bx_item& x) {
    for (const bx_slice& s : x.sl) {
        // both tables mixed and of one K: d's EXL3 tensors go into u's EXL3 bytes (Lu's sizes), u's MXFP4 into d's
        if (!bx_mix_ok(s.tu) || !bx_mix_ok(s.td) || s.tu->K != s.td->K) return K31_BITS_E_TABLE;
        std::vector<k31_moe_expert>* tu = bx_table(J, s.tu);
        std::vector<k31_moe_expert>* td = bx_table(J, s.td);
        if (!tu || !td) return K31_BITS_E_TABLE;
        if (!bx_is_x3((*tu)[(size_t)x.u]) || !bx_is_mx((*td)[(size_t)x.d])) return K31_BITS_E_FORM;
        for (int q = 0; q < 12; q++) if (s.s[q].file < 0 || s.s[q].bytes != bx_want(s.tu, q)) return K31_BITS_E_FILE;
    }
    return K31_BITS_OK;
}
int bx_layout(bx_job* J) {
    J->nb = (int)J->ext.size();
    J->ib.assign((size_t)J->nb + 1, 0); J->bbytes.assign((size_t)J->nb, 0);
    size_t i = 0;
    for (int k = 0; k < J->nb; k++) {
        J->ib[(size_t)k] = (int)i;
        size_t at = 0;
        for (; i < J->it.size() && J->it[i].batch == k; i++)
            for (bx_slice& s : J->it[i].sl) {
                s.at = at; size_t so = 0;
                for (int q = 0; q < 12; q++) { s.s[q].so = so; so += ((size_t)s.s[q].bytes + 255) & ~(size_t)255; }
                at += so;
            }
        J->bbytes[(size_t)k] = at;
    }
    J->ib[(size_t)J->nb] = (int)i;
    if (i != J->it.size()) return K31_BITS_E_LIST;      // items out of batch order
    J->cap = 0; for (size_t b : J->bbytes) if (b > J->cap) J->cap = b;
    J->stg[0] = J->stg[1] = 0;
    if (J->cap) for (int b = 0; b < 2; b++)
        if (cudaMallocHost((void**)&J->stg[b], J->cap) != cudaSuccess) { J->stg[b] = 0; return K31_BITS_E_MEM; }
    return K31_BITS_OK;
}
static void* bx_reader(void* a) {
    bx_job* J = (bx_job*)a;
    for (int k = 0; k < J->nb; k++) {
        pthread_mutex_lock(&J->mu);
        while (!J->stop && J->committed < k - 1) pthread_cond_wait(&J->cv, &J->mu);
        const int stop = J->stop;
        pthread_mutex_unlock(&J->mu);
        if (stop) break;
        const double t0 = bx_now();
        uint8_t* base = J->stg[k & 1];
        std::unordered_map<int, int> fd;      // the batch's files (one layer: a few)
        int bad = 0;
        for (int i = J->ib[(size_t)k]; i < J->ib[(size_t)k + 1] && !bad; i++)
            for (const bx_slice& s : J->it[(size_t)i].sl) for (int q = 0; q < 12 && !bad; q++) {
                const bx_src& r = s.s[q];
                auto f = fd.find(r.file);
                if (f == fd.end()) {
                    const int h = open(J->files[(size_t)r.file].c_str(), O_RDONLY | O_CLOEXEC);
                    if (h < 0) { fprintf(stderr, "bits: cannot open %s: %s\n", J->files[(size_t)r.file].c_str(), strerror(errno)); bad = 1; break; }
                    f = fd.emplace(r.file, h).first;
                }
                uint8_t* dst = base + s.at + r.so;
                int64_t got = 0;
                while (got < r.bytes) {
                    const ssize_t g = pread(f->second, dst + got, (size_t)(r.bytes - got), r.off + got);
                    if (g <= 0) { fprintf(stderr, "bits: read %s at %lld failed: %s\n", J->files[(size_t)r.file].c_str(), (long long)(r.off + got), g < 0 ? strerror(errno) : "end of file"); bad = 1; break; }
                    got += g;
                }
                posix_fadvise(f->second, r.off, r.bytes, POSIX_FADV_DONTNEED);      // UMA: the page cache takes GPU memory
                J->bytes_read += got;
            }
        for (auto& f : fd) close(f.second);
        pthread_mutex_lock(&J->mu);
        J->t_read += bx_now() - t0;
        if (bad) J->rd_err = k + 1; else J->rd_done = k + 1;
        pthread_cond_broadcast(&J->cv);
        pthread_mutex_unlock(&J->mu);
        if (bad) break;
    }
    return 0;
}
int bx_go(bx_job* J) {
    pthread_mutex_init(&J->mu, 0); pthread_cond_init(&J->cv, 0);
    J->rd_done = J->rd_err = J->committed = J->stop = 0; J->t_read = 0; J->bytes_read = 0;
    if (pthread_create(&J->th, 0, bx_reader, J)) return K31_BITS_E_MEM;
    J->th_on = 1;
    return K31_BITS_OK;
}
int bx_ready(bx_job* J, int k, int wait_ms) {
    if (!J->th_on) return 1;
    struct timespec until; clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += (long)wait_ms * 1000000L; until.tv_sec += until.tv_nsec / 1000000000L; until.tv_nsec %= 1000000000L;
    pthread_mutex_lock(&J->mu);
    while (J->rd_done <= k && !J->rd_err && wait_ms > 0)
        if (pthread_cond_timedwait(&J->cv, &J->mu, &until)) break;
    const int r = J->rd_done > k || J->rd_err;
    pthread_mutex_unlock(&J->mu);
    return r;
}
int bx_commit(bx_job* J, int k, cudaStream_t s) {
    if (k < 0 || k >= J->nb || !J->th_on) return -1;
    pthread_mutex_lock(&J->mu);
    while (J->rd_done <= k && !J->rd_err) pthread_cond_wait(&J->cv, &J->mu);
    const int err = J->rd_done <= k;
    pthread_mutex_unlock(&J->mu);
    if (err) { fprintf(stderr, "bits: batch %d was not read\n", k); return -1; }
    const uint8_t* base = J->stg[k & 1];
    for (int i = J->ib[(size_t)k]; i < J->ib[(size_t)k + 1]; i++) {
        const bx_item& x = J->it[(size_t)i];
        for (const bx_slice& sl : x.sl) {
            std::vector<k31_moe_expert>& tu = J->tab[sl.tu];
            std::vector<k31_moe_expert>& td = J->tab[sl.td];
            const k31_moe_expert eu = tu[(size_t)x.u], ed = td[(size_t)x.d];
            if (!bx_is_x3(eu) || !bx_is_mx(ed)) { fprintf(stderr, "bits: L%d u %d / L%d d %d changed form since the plan\n", x.Lu, x.u, x.Ld, x.d); return -1; }
            const uint8_t* b = base + sl.at;
            k31_moe_expert nu, nd; memset(&nu, 0, sizeof nu); memset(&nd, 0, sizeof nd);
            for (int j = 0; j < 3; j++) {
                if (cudaMemcpyAsync((void*)ed.tr[j], b + sl.s[j].so, (size_t)sl.s[j].bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
                const bx_src* x3 = &sl.s[3 + 3 * j];
                if (cudaMemcpyAsync((void*)eu.tr[j], b + x3[0].so, (size_t)x3[0].bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                    cudaMemcpyAsync((void*)eu.suh[j], b + x3[1].so, (size_t)x3[1].bytes, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                    cudaMemcpyAsync((void*)eu.svh[j], b + x3[2].so, (size_t)x3[2].bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
                nu.tr[j] = ed.tr[j]; nu.suh[j] = (const __half*)ed.tr[j]; nu.svh[j] = (const __half*)ed.tr[j];      // MXFP4: suh = svh = tr
                nd.tr[j] = eu.tr[j]; nd.suh[j] = eu.suh[j]; nd.svh[j] = eu.svh[j];
            }
            tu[(size_t)x.u] = nu; td[(size_t)x.d] = nd;
            if (cudaMemcpyAsync((k31_moe_expert*)sl.tu->experts + x.u, &tu[(size_t)x.u], sizeof nu, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync((k31_moe_expert*)sl.td->experts + x.d, &td[(size_t)x.d], sizeof nd, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
        }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) { fprintf(stderr, "bits: batch %d: %s\n", k, cudaGetErrorString(cudaGetLastError())); return -1; }
    pthread_mutex_lock(&J->mu);
    J->committed = k + 1;
    pthread_cond_broadcast(&J->cv);
    pthread_mutex_unlock(&J->mu);
    return 0;
}
void bx_end(bx_job* J) {
    if (J->th_on) {
        pthread_mutex_lock(&J->mu); J->stop = 1; pthread_cond_broadcast(&J->cv); pthread_mutex_unlock(&J->mu);
        pthread_join(J->th, 0); J->th_on = 0;
        pthread_mutex_destroy(&J->mu); pthread_cond_destroy(&J->cv);
    }
    for (int b = 0; b < 2; b++) if (J->stg[b]) { cudaFreeHost(J->stg[b]); J->stg[b] = 0; }
    J->files.clear(); J->fidx.clear(); J->it.clear(); J->ext.clear(); J->ib.clear(); J->bbytes.clear(); J->tab.clear();
    J->nb = 0; J->cap = 0;
}

// ------------------------------------------------------------------------------------------------ the TP ranks
static const char* PFX = "language_model.";
static bx_job G;                      // this rank's exchange (one at a time)
static int G_on;                      // between eng_bits_start and the last commit
static std::vector<int32_t> G_v, G_bat;      // the plan (sorted) and each pair's batch
static int G_nb;
static int32_t *G_dsend, *G_drecv;    // the agreement (allgather of 8 bytes a rank)

// keys -> file (relative to the index's directory) of an index file, for the wanted keys only (the indexes are 15-60
// MB of JSON with up to 584K keys: scanned, not parsed into a tree)
static int scan_index(const std::string& path, const std::unordered_set<std::string>& want, std::unordered_map<std::string, std::string>* out) {
    std::string txt;
    if (read_text(path.c_str(), &txt)) { fprintf(stderr, "bits: cannot read %s\n", path.c_str()); return -1; }
    size_t p = txt.find("\"weight_map\"");
    if (p == std::string::npos) return -1;
    p = txt.find('{', p);
    if (p == std::string::npos) return -1;
    p++;
    // "key": "value", ... }: each step looks only from where the last one ended
    for (;;) {
        while (p < txt.size() && (txt[p] == ' ' || txt[p] == ',' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == '\t')) p++;
        if (p >= txt.size() || txt[p] == '}') break;
        if (txt[p] != '"') return -1;
        const size_t k0 = p;
        const size_t k1 = txt.find('"', k0 + 1);
        if (k1 == std::string::npos) return -1;
        const size_t v0 = txt.find('"', k1 + 1);
        if (v0 == std::string::npos) return -1;
        const size_t v1 = txt.find('"', v0 + 1);
        if (v1 == std::string::npos) return -1;
        const std::string key = txt.substr(k0 + 1, k1 - k0 - 1);
        if (want.count(key)) (*out)[key] = txt.substr(v0 + 1, v1 - v0 - 1);
        p = v1 + 1;
    }
    return 0;
}
static std::string ekey(int L, int e, const char* w, const char* part) {
    char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, L, e, w, part);
    return kb;
}
// the TP pairs' items (one slice each: this rank's tables of Lu and Ld) and their sources
#define PI K31_BITS_PAIR_INTS
static int tp_items(k31_engine* E, const std::vector<int32_t>& v, const std::vector<int32_t>& bat) {
    k31_model* m = E->m;
    const char* wj[3] = {"w1", "w3", "w2"};            // table order
    const char* part[3] = {"trellis", "suh", "svh"};
    std::unordered_set<std::string> wmx, wx3;
    const size_t n = v.size() / PI;
    for (size_t i = 0; i < n; i++) {
        const int32_t* x = &v[PI * i];
        if (x[0] >= 0) continue;
        for (int j = 0; j < 3; j++) {
            wmx.insert(ekey(x[1], x[2], wj[j], "mx4"));
            for (int q = 0; q < 3; q++) wx3.insert(ekey(x[3], x[4], wj[j], part[q]));
        }
    }
    if (wmx.empty()) return K31_BITS_OK;
    if (m->root.empty() || m->x3_index.empty() || m->mx_index.empty()) return K31_BITS_E_FILE;
    std::unordered_map<std::string, std::string> fmx, fx3;
    if (scan_index(m->root + "/" + m->mx_index, wmx, &fmx) || scan_index(m->root + "/" + m->x3_index, wx3, &fx3)) return K31_BITS_E_FILE;
    if (fmx.size() != wmx.size() || fx3.size() != wx3.size()) {
        fprintf(stderr, "[rank %d] bits: %zu of %zu MXFP4 and %zu of %zu EXL3 tensors in the indexes\n", m->rank, fmx.size(), wmx.size(), fx3.size(), wx3.size());
        return K31_BITS_E_FILE;
    }
    std::map<std::string, st_file> hdr;                // the files' headers
    auto src = [&](const std::string& key, const std::string& rel, const char* dtype, bx_src* out) -> int {
        const std::string path = m->root + "/" + rel;
        auto h = hdr.find(path);
        if (h == hdr.end()) {
            st_file f;
            if (st_open(path.c_str(), &f)) { fprintf(stderr, "[rank %d] bits: cannot open %s\n", m->rank, path.c_str()); return -1; }
            h = hdr.emplace(path, f).first;
        }
        auto t = h->second.tensors.find(key);
        if (t == h->second.tensors.end() || t->second.dtype != dtype) { fprintf(stderr, "[rank %d] bits: %s not in %s (or not %s)\n", m->rank, key.c_str(), path.c_str(), dtype); return -1; }
        out->file = bx_file(&G, path); out->off = h->second.data_base + t->second.begin; out->bytes = t->second.end - t->second.begin;
        return 0;
    };
    for (size_t i = 0; i < n; i++) {
        const int32_t* p = &v[PI * i];
        if (p[0] >= 0) continue;
        const int Lu = p[1], u = p[2], Ld = p[3], d = p[4];
        if (m->L[Lu].mixed || m->L[Ld].mixed) return K31_BITS_E_TABLE;      // two tables (K31_XMIX_TWO): not this way
        bx_item x; x.Lu = Lu; x.u = u; x.Ld = Ld; x.d = d; x.batch = bat[i];
        bx_slice z; memset(&z, 0, sizeof z); z.tu = &m->L[Lu].moe_dev; z.td = &m->L[Ld].moe_dev;
        for (int j = 0; j < 3; j++) {
            const std::string k = ekey(Lu, u, wj[j], "mx4");
            if (src(k, fmx[k], "U8", &z.s[j])) return K31_BITS_E_FILE;
            for (int q = 0; q < 3; q++) {
                const std::string k3 = ekey(Ld, d, wj[j], part[q]);
                if (src(k3, fx3[k3], q ? "F16" : "I16", &z.s[3 + 3 * j + q])) return K31_BITS_E_FILE;
            }
        }
        x.sl.push_back(z);
        const int c = bx_check(&G, x);
        if (c) { fprintf(stderr, "[rank %d] bits: L%d u %d / L%d d %d: %s\n", m->rank, Lu, u, Ld, d, bits_why(c)); return c; }
        G.it.push_back(x);
    }
    // the reader goes batch by batch: the items in batch order (the sort by place keeps TP first, in Lu order)
    std::stable_sort(G.it.begin(), G.it.end(), [](const bx_item& a, const bx_item& b) { return a.batch < b.batch; });
    return K31_BITS_OK;
}
int eng_bits_active(void) { return G_on; }
int eng_bits_start(k31_engine* E, k31_comm* c, std::vector<int32_t> v, int* nb, int* np) {
    k31_model* m = E->m;
    const int rank = m->rank, world = m->world;
    const int n = (int)(v.size() / PI);
    *nb = 0; *np = n;
    if (G_on) return K31_BITS_E_BUSY;      // every rank is in the same state (rank 0 does not send a second plan)
    int code = K31_BITS_OK;
    int planned[K31_PEX_MAX]; memset(planned, 0, sizeof planned);
    const int npx = E->pex ? pex_eng_nodes(E->pex) : 0;
    std::vector<int32_t> bat;
    if (v.size() % PI || n < 1 || n > (K31_LAYERS - 1) * K31_E / 2) code = K31_BITS_E_LIST;
    if (!code) {
        std::vector<uint8_t> seen((size_t)K31_LAYERS * K31_E, 0);
        for (int i = 0; i < n && !code; i++) {
            const int32_t* p = &v[(size_t)PI * i];
            const int pl = p[0], Lu = p[1], u = p[2], Ld = p[3], d = p[4];
            if (pl < -1 || pl >= npx || Lu < 1 || Lu >= K31_LAYERS || Ld < 1 || Ld >= K31_LAYERS || u < 0 || u >= K31_E || d < 0 || d >= K31_E ||
                (Lu == Ld && u == d)) { code = K31_BITS_E_LIST; break; }
            if (seen[(size_t)Lu * K31_E + u]++ || seen[(size_t)Ld * K31_E + d]++) { code = K31_BITS_E_LIST; break; }
            const int ou = E->pex ? pex_eng_owner(E->pex, Lu, u) : -1, od = E->pex ? pex_eng_owner(E->pex, Ld, d) : -1;
            if (ou != pl || od != pl) code = K31_BITS_E_PLACE;
        }
    }
    if (!code) {
        G_nb = bits_batches(v, &bat);
        for (int k = 0; k < G_nb; k++) G.ext.push_back(k);      // every batch on every rank (a batch without TP pairs reads nothing)
        code = tp_items(E, v, bat);
    }
    // the Pendants this rank is the home of: the plan of their pairs (they check and start reading)
    for (int p = 0; p < npx && !code; p++) {
        std::vector<int32_t> body;
        for (int i = 0; i < n; i++) {
            const int32_t* q = &v[(size_t)PI * i];
            if (q[0] != p) continue;
            body.push_back(bat[(size_t)i]); for (int k = 1; k < PI; k++) body.push_back(q[k]);      // {batch, Lu, u, Ld, d}
        }
        if (body.empty()) continue;
        int32_t ans[4] = {0, 0, 0, 0};
        const int r = pex_eng_bits_req(E->pex, p, K31_PEX_BITS_PLAN, 0, body.data(), (int)body.size(), ans, E->s);
        if (r == 1) continue;                            // another rank is its home
        if (r < 0) { code = K31_BITS_E_LINK; break; }
        if (ans[1]) { code = ans[1]; fprintf(stderr, "[rank %d] bits: Pendant %d refused: %s\n", rank, p, bits_why(ans[1])); break; }
        planned[p] = 1;
    }
    if (!code) code = bx_layout(&G);
    // every rank's answer to every rank
    int32_t h_send[2] = {code, rank};
    std::vector<int32_t> h_recv((size_t)2 * world, 0);
    if (world == 1 || !c) { h_recv[0] = code; h_recv[1] = rank; }      // one rank (tests/bits): nothing to gather
    else {
        if (!G_dsend && (cudaMalloc((void**)&G_dsend, 8) != cudaSuccess || cudaMalloc((void**)&G_drecv, (size_t)8 * world) != cudaSuccess)) return -1;
        if (cudaMemcpyAsync(G_dsend, h_send, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess || comm_allgather(c, G_dsend, G_drecv, 8, E->s) ||
            cudaMemcpyAsync(h_recv.data(), G_drecv, (size_t)8 * world, cudaMemcpyDeviceToHost, E->s) != cudaSuccess || k31_sync(E->s) != cudaSuccess) return -1;
    }
    int all = 0, who = -1;
    for (int r = 0; r < world && !all; r++) if (h_recv[(size_t)2 * r]) { all = h_recv[(size_t)2 * r]; who = r; }
    if (all) {
        if (rank == 0) fprintf(stderr, "[serve] bit exchange of %d pairs refused by rank %d: %s\n", n, who, bits_why(all));
        for (int p = 0; p < npx; p++) if (planned[p]) { int32_t ans[4]; pex_eng_bits_req(E->pex, p, K31_PEX_BITS_ABORT, 0, 0, 0, ans, E->s); }
        bx_end(&G);
        return all;
    }
    if (bx_go(&G)) { fprintf(stderr, "[rank %d] bits: no reader thread\n", rank); return -1; }
    G_v = v; G_bat = bat; G_on = 1; *nb = G_nb;
    size_t ntp = 0; for (int i = 0; i < n; i++) ntp += v[(size_t)PI * i] < 0;
    double mb = 0; for (size_t k = 0; k < G.bbytes.size(); k++) mb += (double)G.bbytes[k] / 1e6;
    fprintf(stderr, "[rank %d] bits: %d pairs (%zu on TP, %.1f MB to read here), %d batches, buffers 2 x %.1f MB\n", rank, n, ntp, mb, G_nb, G.cap / 1e6);
    return 0;
}
int eng_bits_ready(int k, int wait_ms) { return !G_on || bx_ready(&G, k, wait_ms); }
int eng_bits_commit(k31_engine* E, int k, int* pairs) {
    *pairs = 0;
    if (!G_on || k < 0 || k >= G_nb) return -1;
    if (bx_commit(&G, k, E->s)) return -1;
    const int npx = E->pex ? pex_eng_nodes(E->pex) : 0;
    const size_t n = G_v.size() / PI;
    for (int p = 0; p < npx; p++) {
        int has = 0;
        for (size_t i = 0; i < n && !has; i++) has = G_bat[i] == k && G_v[PI * i] == p;
        if (!has) continue;
        int32_t ans[4] = {0, 0, 0, 0};
        const int r = pex_eng_bits_req(E->pex, p, K31_PEX_BITS_COMMIT, k, 0, 0, ans, E->s);
        if (r == 1) continue;
        if (r < 0 || ans[1]) { fprintf(stderr, "[rank %d] bits: Pendant %d could not take batch %d (%d / %d)\n", E->m->rank, p, k, r, ans[1]); return -1; }
    }
    for (size_t i = 0; i < n; i++) *pairs += G_bat[i] == k;
    if (k == G_nb - 1) {
        fprintf(stderr, "[rank %d] bits: done, %.2f GB read in %.1f s of reads\n", E->m->rank, G.bytes_read / 1e9, G.t_read);
        bx_end(&G); G_on = 0; G_v.clear(); G_bat.clear(); G_nb = 0;
    }
    return 0;
}
void eng_bits_abort(k31_engine* E) {
    (void)E;
    if (!G_on) return;
    bx_end(&G); G_on = 0; G_v.clear(); G_bat.clear(); G_nb = 0;
}
void eng_bits_forms(k31_engine* E, uint8_t* out) {
    k31_model* m = E->m;
    memset(out, 2, (size_t)K31_LAYERS * K31_E);
    std::vector<k31_moe_expert> h((size_t)K31_E);
    for (int L = 1; L < K31_LAYERS; L++) {
        const k31_moe_layer* t = &m->L[L].moe_dev;
        if (!t->experts || t->n_experts != K31_E || cudaMemcpy(h.data(), t->experts, h.size() * sizeof h[0], cudaMemcpyDeviceToHost) != cudaSuccess) continue;
        for (int e = 0; e < K31_E; e++) {
            const k31_moe_expert& x = h[(size_t)e];
            if (!x.tr[0]) continue;
            out[(size_t)L * K31_E + e] = t->fmt == K31_MOE_FMT_MX4 || (t->fmt == K31_MOE_FMT_MIX && bx_is_mx(x)) ? 1 : 0;
        }
    }
}
