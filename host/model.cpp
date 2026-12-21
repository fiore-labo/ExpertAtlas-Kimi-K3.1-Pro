// model.cpp: load one rank's TP8 slices into device memory and build the per-layer views.
#include "pex.h"
#include <unistd.h>
#include <fcntl.h>
#include "model.h"
#include "arq.h"
#include "tp4_cache.h"
#include "s8_tier.h"
#include "hk.h"
#include <sys/stat.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <map>
#include <unordered_set>
#include <algorithm>

static const char* PFX = "language_model.";

static double now_s() { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

static const k31_tref* tget(k31_model* m, const std::string& key) {
    std::unordered_map<std::string, k31_tref>::const_iterator it = m->t.find(key);
    if (it == m->t.end()) { fprintf(stderr, "model: missing tensor %s\n", key.c_str()); return 0; }
    return &it->second;
}

// expect a tensor with the given dtype and shape (shape entries < 0 are not checked)
static void* need(k31_model* m, const std::string& key, const char* dtype, int64_t d0, int64_t d1, int* err) {
    const k31_tref* r = tget(m, key);
    if (!r) { (*err)++; return 0; }
    if (dtype && r->dtype != dtype) { fprintf(stderr, "model: %s dtype %s, want %s\n", key.c_str(), r->dtype.c_str(), dtype); (*err)++; }
    if (d0 >= 0 && (r->shape.size() < 1 || r->shape[0] != d0)) { fprintf(stderr, "model: %s dim0 %lld, want %lld\n", key.c_str(), r->shape.size() ? (long long)r->shape[0] : -1LL, (long long)d0); (*err)++; }
    if (d1 >= 0 && (r->shape.size() < 2 || r->shape[1] != d1)) { fprintf(stderr, "model: %s dim1 %lld, want %lld\n", key.c_str(), r->shape.size() > 1 ? (long long)r->shape[1] : -1LL, (long long)d1); (*err)++; }
    return r->p;
}

// a BF16 weight that an EXL3 overlay may replace: 0 (no error) when it was skipped at load
static const BF16* wopt(k31_model* m, const std::string& key, int64_t d0, int64_t d1, int* err) {
    if (m->skipped.count(key)) return 0;
    return (const BF16*)need(m, key, "BF16", d0, d1, err);
}

// fp32 device copy of a small tensor (BF16 / F32 / F16)
static float* to_f32(k31_model* m, const std::string& key, int64_t n, int* err) {
    const k31_tref* r = tget(m, key);
    if (!r) { (*err)++; return 0; }
    float* d = 0;
    if (cudaMalloc((void**)&d, n * 4) != cudaSuccess) { (*err)++; return 0; }
    m->bufs.push_back(d);
    if (r->dtype == "F32") cudaMemcpy(d, r->p, n * 4, cudaMemcpyDeviceToDevice);
    else if (r->dtype == "BF16") hk_bf16_to_f32((const BF16*)r->p, d, n, 0);
    else { fprintf(stderr, "model: %s dtype %s not convertible\n", key.c_str(), r->dtype.c_str()); (*err)++; }
    return d;
}

// weff = fp32(norm.weight) * fp32(proj.weight)  (as _apply_attn_res)
// bf16 round-to-nearest-even of a finite fp32 value (bits)
static uint16_t bf16_rn_bits(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
// [2 J][H] bf16: rows j = bf16(weff_j), rows J + j = bf16(weff_j - hi); the weff vectors are read back from the device
static int build_weff_hl(k31_model* m) {
    const int J = K31_AR_J;
    std::vector<uint16_t> hl((size_t)2 * J * K31_H);
    std::vector<float> w(K31_H);
    for (int j = 0; j < J; j++) {
        const float* d = j == J - 1 ? m->weff_out : (j & 1 ? m->L[j >> 1].weff_mlp : m->L[j >> 1].weff_attn);
        if (!d || cudaMemcpy(&w[0], d, K31_H * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        for (int i = 0; i < K31_H; i++) {
            uint16_t hi = bf16_rn_bits(w[i]); uint32_t uh = (uint32_t)hi << 16; float fh; memcpy(&fh, &uh, 4);
            hl[(size_t)j * K31_H + i] = hi; hl[(size_t)(J + j) * K31_H + i] = bf16_rn_bits(w[i] - fh);
        }
    }
    void* dev = 0;
    if (cudaMalloc(&dev, hl.size() * 2) != cudaSuccess) return -1;
    m->bufs.push_back(dev);
    if (cudaMemcpy(dev, &hl[0], hl.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    m->weff_hl = (const BF16*)dev;
    return 0;
}

static float* weff(k31_model* m, const std::string& norm, const std::string& proj, int* err) {
    const k31_tref* a = tget(m, norm); const k31_tref* b = tget(m, proj);
    if (!a || !b || a->dtype != "BF16" || b->dtype != "BF16") { (*err)++; return 0; }
    std::vector<uint16_t> ha(K31_H), hb(K31_H);
    cudaMemcpy(&ha[0], a->p, K31_H * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hb[0], b->p, K31_H * 2, cudaMemcpyDeviceToHost);
    std::vector<float> w(K31_H);
    for (int i = 0; i < K31_H; i++) {
        uint32_t ua = (uint32_t)ha[i] << 16, ub = (uint32_t)hb[i] << 16;
        float fa, fb; memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4);
        w[i] = fa * fb;
    }
    float* d = 0;
    if (cudaMalloc((void**)&d, K31_H * 4) != cudaSuccess) { (*err)++; return 0; }
    m->bufs.push_back(d);
    cudaMemcpy(d, &w[0], K31_H * 4, cudaMemcpyHostToDevice);
    return d;
}

// load every file of one index (root/<name>) into device memory and register its tensors in m->t
// parse an index file: tensor key -> file (relative to root)
static int read_index(const char* root, const char* name, jnode* idx, const jnode** wmap) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", root, name);
    std::string txt;
    if (read_text(path, &txt)) { fprintf(stderr, "model: cannot read %s\n", path); return -1; }
    if (json_parse(txt.data(), txt.size(), idx)) { fprintf(stderr, "model: bad json %s\n", path); return -1; }
    *wmap = json_get(idx, "weight_map");
    return *wmap ? 0 : -1;
}

struct k31_run { int64_t fbeg, fend, doff; };   // a contiguous byte range of a file's data section and its device offset

// Load the tensors of one index (root/<name>) into device memory and register them in m->t. Keys in `skip` are not
// loaded (BF16 weights replaced by an EXL3 overlay): a file with skipped tensors is loaded as its needed byte runs,
// each placed at a device offset with the same value mod 256 as its file offset (tensor alignment is preserved).
static int load_index(k31_model* m, const char* root, const char* name, const std::unordered_set<std::string>* skip, double t0, const char* key_sfx = "") {
    char path[1024];
    jnode idx; const jnode* wmap = 0;
    if (read_index(root, name, &idx, &wmap)) return -1;
    std::map<std::string, std::vector<std::string> > by_file;
    size_t nskip = 0;
    for (size_t i = 0; i < wmap->obj.size(); i++) {
        if (skip && skip->count(wmap->obj[i].first)) { nskip++; continue; }
        by_file[wmap->obj[i].second.str].push_back(wmap->obj[i].first);
    }
    size_t pinned_bytes = (size_t)256 << 20;
    void* pinned = 0;
    if (cudaMallocHost(&pinned, pinned_bytes) != cudaSuccess) return -1;
    int nf = 0;
    for (std::map<std::string, std::vector<std::string> >::iterator it = by_file.begin(); it != by_file.end(); ++it) {
        snprintf(path, sizeof path, "%s/%s", root, it->first.c_str());
        st_file f;
        if (st_open(path, &f)) { cudaFreeHost(pinned); return -1; }
        // needed byte ranges, merged into runs
        std::vector<std::pair<int64_t, int64_t> > rg;
        for (size_t j = 0; j < it->second.size(); j++) {
            std::unordered_map<std::string, st_tensor>::const_iterator ti = f.tensors.find(it->second[j]);
            if (ti == f.tensors.end()) { fprintf(stderr, "model: %s not in %s\n", it->second[j].c_str(), path); cudaFreeHost(pinned); return -1; }
            rg.push_back(std::make_pair(ti->second.begin, ti->second.end));
        }
        std::sort(rg.begin(), rg.end());
        std::vector<k31_run> runs;
        int64_t total = 0;
        for (size_t j = 0; j < rg.size(); j++) {
            if (!runs.empty() && rg[j].first <= runs.back().fend) { if (rg[j].second > runs.back().fend) runs.back().fend = rg[j].second; continue; }
            k31_run r; r.fbeg = rg[j].first; r.fend = rg[j].second;
            r.doff = ((total + 255) & ~(int64_t)255) + (r.fbeg & 255);
            runs.push_back(r);
            total = r.doff + (r.fend - r.fbeg);
            continue;
        }
        // (a run that grew by merging: recompute the offsets after it)
        total = 0;
        for (size_t j = 0; j < runs.size(); j++) { runs[j].doff = ((total + 255) & ~(int64_t)255) + (runs[j].fbeg & 255); total = runs[j].doff + (runs[j].fend - runs[j].fbeg); }
        void* dev = 0;
        if (cudaMalloc(&dev, (size_t)total + 256) != cudaSuccess) { fprintf(stderr, "model: cudaMalloc %lld failed\n", (long long)total); cudaFreeHost(pinned); return -1; }
        m->bufs.push_back(dev);
        for (size_t j = 0; j < runs.size(); j++)
            if (st_load_range(&f, runs[j].fbeg, runs[j].fend, (char*)dev + runs[j].doff, pinned, pinned_bytes)) { fprintf(stderr, "model: load %s failed\n", path); cudaFreeHost(pinned); return -1; }
        {
            int dfd = open(path, O_RDONLY | O_CLOEXEC);
            if (dfd >= 0) { posix_fadvise(dfd, 0, 0, POSIX_FADV_DONTNEED); close(dfd); }
        }
        m->bytes += (size_t)total;
        for (size_t j = 0; j < it->second.size(); j++) {
            const std::string& key = it->second[j];
            const st_tensor& tt = f.tensors[key];
            size_t ri = 0; while (ri + 1 < runs.size() && runs[ri + 1].fbeg <= tt.begin) ri++;
            k31_tref r; r.p = (char*)dev + runs[ri].doff + (tt.begin - runs[ri].fbeg); r.dtype = tt.dtype; r.shape = tt.shape;
            m->t[(key_sfx && *key_sfx) ? (key + key_sfx) : key] = r;
        }
        if (++nf % 200 == 0) fprintf(stderr, "[rank %d] %s: loaded %d/%zu files, %.1f GB, %.0f s\n", m->rank, name, nf, by_file.size(), m->bytes / 1e9, now_s() - t0);
    }
    cudaFreeHost(pinned);
    fprintf(stderr, "[rank %d] %s: %d files (%zu tensors skipped), total %zu tensors, %.1f GB in %.0f s\n", m->rank, name, nf, nskip, m->t.size(), m->bytes / 1e9, now_s() - t0);
    return 0;
}

// K31_NE_P12: the tensors `sel` of index `name` (BF16 [n][k], k a multiple of 256) do
// not go to the device as they are. Each is read into host memory (pread; its pages are dropped from the page cache
// again), packed into the lossless 12-bit form (k31_p12_pack_blob, include/k31_p12.h; K31_P12_THREADS threads, default
// 8; every matrix is unpacked again and compared with the file's bytes unless K31_P12_VERIFY=0) and uploaded, several
// matrices a device allocation (up to about 512 MB). m->p12t[name] holds the device pointers.
static int p12_load(k31_model* m, const char* root, const char* name, const std::unordered_set<std::string>& sel, double t0) {
    jnode idx; const jnode* wmap = 0;
    if (read_index(root, name, &idx, &wmap)) return -1;
    std::map<std::string, std::vector<std::string> > by_file;
    for (size_t i = 0; i < wmap->obj.size(); i++)
        if (sel.count(wmap->obj[i].first)) by_file[wmap->obj[i].second.str].push_back(wmap->obj[i].first);
    const char* te = getenv("K31_P12_THREADS"); const char* ve = getenv("K31_P12_VERIFY");
    const int threads = te && atoi(te) > 0 ? atoi(te) : 8, verify = !(ve && !strcmp(ve, "0"));
    struct item { std::string key; std::vector<uint8_t> blob; size_t off[4]; uint32_t ne; int n, k; };
    std::vector<item> pend;
    size_t pend_bytes = 0, nt = 0, bf = 0, pk = 0, nexc = 0;
    auto flush = [&]() -> int {      // the pending matrices into one device allocation
        if (pend.empty()) return 0;
        void* dev = 0;
        if (cudaMalloc(&dev, pend_bytes + 256) != cudaSuccess) { fprintf(stderr, "model: cudaMalloc %zu (P12) failed\n", pend_bytes); return -1; }
        m->bufs.push_back(dev);
        size_t at = 0;
        for (size_t j = 0; j < pend.size(); j++) {
            item& x = pend[j];
            if (cudaMemcpy((char*)dev + at, x.blob.data(), x.blob.size(), cudaMemcpyHostToDevice) != cudaSuccess) { fprintf(stderr, "model: P12 upload failed\n"); return -1; }
            const uint8_t* b = (const uint8_t*)dev + at;
            k31_p12_mat pm;
            pm.data = b + x.off[0]; pm.base = b + x.off[1]; pm.exc_ptr = (const uint32_t*)(b + x.off[2]);
            pm.exc = x.ne ? (const uint32_t*)(b + x.off[3]) : 0;
            pm.n = x.n; pm.k = x.k; pm.n_exc = x.ne;
            m->p12t[x.key] = pm;
            at += x.blob.size();
        }
        m->bytes += pend_bytes; pk += pend_bytes;
        pend.clear(); pend_bytes = 0;
        return 0;
    };
    std::vector<uint16_t> w;
    char path[1024];
    for (std::map<std::string, std::vector<std::string> >::iterator it = by_file.begin(); it != by_file.end(); ++it) {
        snprintf(path, sizeof path, "%s/%s", root, it->first.c_str());
        st_file f;
        if (st_open(path, &f)) return -1;
        const int fd = open(path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "model: cannot open %s\n", path); return -1; }
        for (size_t j = 0; j < it->second.size(); j++) {
            const std::string& key = it->second[j];
            std::unordered_map<std::string, st_tensor>::const_iterator ti = f.tensors.find(key);
            if (ti == f.tensors.end()) { fprintf(stderr, "model: %s not in %s\n", key.c_str(), path); close(fd); return -1; }
            const st_tensor& tt = ti->second;
            if (tt.dtype != "BF16" || tt.shape.size() != 2 || tt.shape[0] < 1 || tt.shape[0] > (1 << 24) || tt.shape[1] < K31_P12_CHUNK ||
                tt.shape[1] % K31_P12_CHUNK || tt.shape[1] > 65536 || tt.end - tt.begin != tt.shape[0] * tt.shape[1] * 2) {
                fprintf(stderr, "model: %s (%s, %zu dims) cannot be held as P12\n", key.c_str(), tt.dtype.c_str(), tt.shape.size()); close(fd); return -1;
            }
            pend.push_back(item());
            item& x = pend.back();
            x.key = key; x.n = (int)tt.shape[0]; x.k = (int)tt.shape[1]; x.ne = 0;
            const size_t nb = (size_t)x.n * x.k * 2;
            w.resize(nb / 2);
            size_t got = 0;
            while (got < nb) {
                const ssize_t r = pread(fd, (char*)w.data() + got, nb - got, (off_t)(f.data_base + tt.begin + (int64_t)got));
                if (r <= 0) { fprintf(stderr, "model: read of %s failed\n", path); close(fd); return -1; }
                got += (size_t)r;
            }
            posix_fadvise(fd, (off_t)(f.data_base + tt.begin), (off_t)nb, POSIX_FADV_DONTNEED);
            const int rc = k31_p12_pack_blob(w.data(), x.n, x.k, threads, verify, &x.blob, x.off, &x.ne);
            if (rc) { fprintf(stderr, "model: P12 pack of %s failed (%d%s)\n", key.c_str(), rc, rc == -2 ? ": pack -> unpack does not give the file's bytes" : ""); close(fd); return -1; }
            pend_bytes += x.blob.size(); nt++; bf += nb; nexc += x.ne;
            if (nt % 100 == 0) fprintf(stderr, "[rank %d] %s: packed %zu matrices as P12 (%.1f GB of BF16), %.0f s\n", m->rank, name, nt, bf / 1e9, now_s() - t0);
            if (pend_bytes >= ((size_t)512 << 20) && flush()) { close(fd); return -1; }
        }
        close(fd);
        if (flush()) return -1;
    }
    fprintf(stderr, "[rank %d] %s: %zu BF16 matrices held as P12 (%.2f GB -> %.2f GB, %.1f exceptions a million weights, %d threads, %s), total %.1f GB, %.0f s\n",
            m->rank, name, nt, bf / 1e9, pk / 1e9, bf ? 2e6 * nexc / bf : 0.0, threads, verify ? "round trip checked" : "not checked", m->bytes / 1e9, now_s() - t0);
    return 0;
}

// BF16 weights that an EXL3 overlay index replaces: "<matrix>.weight" for every "<matrix>.trellis" of the index
static int overlay_skip(const char* root, const char* name, std::unordered_set<std::string>* skip) {
    jnode idx; const jnode* wmap = 0;
    if (read_index(root, name, &idx, &wmap)) return -1;
    for (size_t i = 0; i < wmap->obj.size(); i++) {
        const std::string& k = wmap->obj[i].first;
        if (k.size() < 8 || k.compare(k.size() - 8, 8, ".trellis")) continue;
        std::string mat = k.substr(0, k.size() - 8);
        skip->insert(mat + ".weight");
    }
    return 0;
}

// an EXL3 matrix "<key>.trellis/.suh/.svh" of the expected [k -> n] shape and bit width (0 if absent)
static int exl3_slot_sfx(k31_model* m, const std::string& key, const std::string& sfx, int k, int n, int K, k31_exl3_mat* x, int* err);
static int exl3_slot(k31_model* m, const std::string& key, int k, int n, int K, k31_exl3_mat* x, int* err) {
    return exl3_slot_sfx(m, key, "", k, n, K, x, err);
}
// sfx: appended to the tensor names (".trellis" + sfx, ...), e.g. "@tp3" for another rank's slice
static int exl3_slot_sfx(k31_model* m, const std::string& key, const std::string& sfx, int k, int n, int K, k31_exl3_mat* x, int* err) {
    memset(x, 0, sizeof *x);
    std::unordered_map<std::string, k31_tref>::const_iterator it = m->t.find(key + ".trellis" + sfx);
    if (it == m->t.end()) return 0;
    const k31_tref* tr = &it->second;
    if (tr->dtype != "I16" || tr->shape.size() != 3 || tr->shape[0] * 16 != k || tr->shape[1] * 16 != n || tr->shape[2] != 16 * K) {
        fprintf(stderr, "model: %s trellis shape/dtype unexpected (want [%d,%d,%d])\n", key.c_str(), k / 16, n / 16, 16 * K); (*err)++; return 0;
    }
    x->trellis = (const int16_t*)tr->p;
    x->suh = (const __half*)need(m, key + ".suh" + sfx, "F16", k, -1, err);
    x->svh = (const __half*)need(m, key + ".svh" + sfx, "F16", n, -1, err);
    x->k = k; x->n = n; x->K = K; x->mcg = 1;
    return 1;
}

// K31_X3_LAYERS / K31_X4_LAYERS / K31_XMX_LAYERS: the layers, "A" or "A-B", comma-separated ("1-36,43-92": a group
// of layers in another form, as the KL measurement of single experts needs); unset = every layer. 0: parsed, -1: not a list
static int layer_set(const char* s, std::vector<char>& on) {
    on.assign(K31_LAYERS, s && *s ? 0 : 1);
    if (!s || !*s) return 0;
    for (const char* p = s; *p; ) {
        char* q; long a = strtol(p, &q, 10), b = a;
        if (q == p) return -1;
        if (*q == '-') { const char* r = q + 1; b = strtol(r, &q, 10); if (q == r) return -1; }
        if (a < 0 || b < a || b >= K31_LAYERS) return -1;
        for (long L = a; L <= b; L++) on[(size_t)L] = 1;
        if (*q == ',') q++; else if (*q) return -1;
        p = q;
    }
    return 0;
}
// TP4 (--world 4) helpers: identify replicated (non-TP-sharded) tensors so half 1 (r1 = 2*rank + 1) does not duplicate them.
static bool is_tp4_replicated(const std::string& k) {
    static const char* const pats[] = {
        "input_layernorm.", "post_attention_layernorm.",
        "self_attention_res_", "mlp_res_", "output_attn_res_",
        "model.norm.weight",
        ".f_a_proj.", ".A_log", ".o_norm.",
        ".q_a_proj.", ".q_a_layernorm.", ".kv_a_proj_with_mqa.", ".kv_a_layernorm.",
        ".indexer.", "e_score_correction_bias", "routed_expert_norm."
    };
    for (size_t i = 0; i < sizeof(pats) / sizeof(pats[0]); i++)
        if (k.find(pats[i]) != std::string::npos) return true;
    return false;
}

static const BF16* wopt_set(k31_model* m, const std::string& key, const std::string& sfx,
                            const std::unordered_set<std::string>& skipped, int64_t d0, int64_t d1, int* err) {
    if (skipped.count(key)) return 0;
    return (const BF16*)need(m, key + sfx, "BF16", d0, d1, err);
}

// Load one native TP4 (i=768) MoE layer from tp4_dir:
//   L{L:02d}_r{rank}.gtcq (required, 4K-aligned 1.500 bpw ARQ-GTCQ32-ALU7 records)
//   L{L:02d}_r{rank}.cf8  (optional, preferred 0.0% EXL3 multi-rate ARQCF801 permanent hot records in VRAM)
//   L{L:02d}_r{rank}.exl3 (optional, legacy permanent hot EXL3-K records in VRAM if .cf8 absent)
//   L{L:02d}_meta.json or L{L:02d}_summary.json (optional hot expert global ID mapping / prewarm list)
static int tp4_load_native_layer(k31_model* m, int L, const char* tp4_dir, int rank,
                                 int dyn_cap, int stage_cap, int max_M, int hot_K, int modmap) {
    char gtcq_p[1024], cf8_p[1024], exl3_p[1024], meta_p[1024];
    snprintf(gtcq_p, sizeof gtcq_p, "%s/L%02d_r%d.gtcq", tp4_dir, L, rank);
    snprintf(cf8_p,  sizeof cf8_p,  "%s/L%02d_r%d.cf8",  tp4_dir, L, rank);
    snprintf(exl3_p, sizeof exl3_p, "%s/L%02d_r%d.exl3", tp4_dir, L, rank);

    struct stat st_g;
    if (stat(gtcq_p, &st_g) != 0 || st_g.st_size <= 0) {
        fprintf(stderr, "[rank %d] tp4: cannot stat %s\n", rank, gtcq_p);
        return -1;
    }
    const int i_tp4 = 768;
    const tp4_gtcq_layout lay = tp4_make_gtcq_layout(K31_D, i_tp4);
    if ((size_t)st_g.st_size % lay.record_bytes != 0) {
        fprintf(stderr, "[rank %d] tp4: %s size %lld not a multiple of %zu\n",
                rank, gtcq_p, (long long)st_g.st_size, lay.record_bytes);
        return -1;
    }
    const int gtcq_n = (int)((size_t)st_g.st_size / lay.record_bytes);
    if (gtcq_n <= 0) {
        fprintf(stderr, "[rank %d] tp4: %s has 0 records\n", rank, gtcq_p);
        return -1;
    }

    // Parse optional metadata JSON (L{L:02d}_meta.json or L{L:02d}_summary.json)
    std::vector<int32_t> hot_ids;
    std::vector<int32_t> prewarm_ids;
    std::vector<int64_t> file_off(K31_E, -1);
    int parsed_meta = 0;
    const char* meta_names[2] = {"L%02d_meta.json", "L%02d_summary.json"};
    for (int mi = 0; mi < 2 && !parsed_meta; mi++) {
        char fn[64]; snprintf(fn, sizeof fn, meta_names[mi], L);
        snprintf(meta_p, sizeof meta_p, "%s/%s", tp4_dir, fn);
        if (access(meta_p, R_OK) != 0) continue;
        std::string txt; jnode root_j;
        if (read_text(meta_p, &txt) == 0 && json_parse(txt.data(), txt.size(), &root_j) == 0) {
            parsed_meta = 1;
            if (const jnode* hk = json_get(&root_j, "exl3_K")) {
                if (hk->type == J_NUM && (int)hk->num >= 2 && (int)hk->num <= 4) hot_K = (int)hk->num;
            }
            if (const jnode* he = json_get(&root_j, "hot_experts")) {
                if (he->type == J_ARR) {
                    for (size_t k = 0; k < he->arr.size(); k++) {
                        int e = (int)he->arr[k].num;
                        if (e >= 0 && e < K31_E) hot_ids.push_back(e);
                    }
                }
            }
            if (const jnode* ce = json_get(&root_j, "cold_experts")) {
                if (ce->type == J_ARR) {
                    for (size_t k = 0; k < ce->arr.size() && (int)k < gtcq_n; k++) {
                        int e = (int)ce->arr[k].num;
                        if (e >= 0 && e < K31_E) file_off[e] = (int64_t)k * (int64_t)lay.record_bytes;
                    }
                }
            } else if (hot_ids.empty()) {
                if (const jnode* exs = json_get(&root_j, "experts")) {
                    const jnode* nh = json_get(&root_j, "n_hot");
                    const int n_hot_j = (nh && nh->type == J_NUM) ? (int)nh->num : 0;
                    if (exs->type == J_ARR) {
                        for (size_t k = 0; k < exs->arr.size(); k++) {
                            const jnode* ej = json_get(&exs->arr[k], "expert");
                            const jnode* lj = json_get(&exs->arr[k], "local_idx");
                            if (!ej || ej->type != J_NUM) continue;
                            const int e = (int)ej->num;
                            const int loc = (lj && lj->type == J_NUM) ? (int)lj->num : (int)k;
                            if (e < 0 || e >= K31_E) continue;
                            if (loc >= 0 && loc < n_hot_j) hot_ids.push_back(e);
                            if (loc >= 0 && loc < gtcq_n) file_off[e] = (int64_t)loc * (int64_t)lay.record_bytes;
                        }
                    }
                }
            }
            if (const jnode* pw = json_get(&root_j, "prewarm_experts")) {
                if (pw->type == J_ARR) {
                    for (size_t k = 0; k < pw->arr.size(); k++) {
                        int e = (int)pw->arr[k].num;
                        if (e >= 0 && e < K31_E) prewarm_ids.push_back(e);
                    }
                }
            }
        }
    }

    // Load optional permanent hot records into VRAM: prefer 0.0% EXL3 ARQCF801 (.cf8), else legacy .exl3
    const size_t d_b = (size_t)K31_D * 2, i_b = (size_t)i_tp4 * 2;
    std::vector<k31_exl3_mat> hot_mats((size_t)K31_E * 3);
    memset(hot_mats.data(), 0, hot_mats.size() * sizeof(k31_exl3_mat));
    int n_hot_loaded = 0;
    struct stat st_cf8, st_e;
    if (stat(cf8_p, &st_cf8) == 0 && st_cf8.st_size >= 40) {
        FILE* cf = fopen(cf8_p, "rb");
        if (!cf) {
            fprintf(stderr, "[rank %d] tp4: failed opening %s\n", rank, cf8_p);
            return -1;
        }
        struct __attribute__((packed)) cf8_hdr_t {
            char magic[8]; uint32_t layer, rk, n_exp, fi, c1, rsv; float cf_a, cf_b;
        } hdr;
        struct __attribute__((packed)) cf8_dir_t {
            uint32_t eid, k2, L_w, nbytes; uint64_t offset;
        };
        if (fread(&hdr, 1, sizeof hdr, cf) != sizeof hdr || memcmp(hdr.magic, "ARQCF801", 8) != 0 ||
            (int)hdr.layer != L || (int)hdr.rk != rank || hdr.c1 != K31_CF8_C1 || hdr.n_exp > (uint32_t)K31_E) {
            fclose(cf);
            fprintf(stderr, "[rank %d] tp4: invalid ARQCF801 header in %s\n", rank, cf8_p);
            return -1;
        }
        std::vector<cf8_dir_t> dirs(hdr.n_exp);
        if (hdr.n_exp > 0 && fread(dirs.data(), sizeof(cf8_dir_t), hdr.n_exp, cf) != hdr.n_exp) {
            fclose(cf);
            fprintf(stderr, "[rank %d] tp4: truncated ARQCF801 directory in %s\n", rank, cf8_p);
            return -1;
        }
        const size_t data_start = ((sizeof hdr + (size_t)hdr.n_exp * sizeof(cf8_dir_t) + 4095) & ~(size_t)4095);
        if (hdr.n_exp > 0 && (size_t)st_cf8.st_size > data_start) {
            const size_t cf_bytes = (size_t)st_cf8.st_size - data_start;
            std::vector<uint8_t> h_cf(cf_bytes);
            if (fseeko(cf, (off_t)data_start, SEEK_SET) != 0 || fread(h_cf.data(), 1, cf_bytes, cf) != cf_bytes) {
                fclose(cf);
                fprintf(stderr, "[rank %d] tp4: failed reading payload of %s\n", rank, cf8_p);
                return -1;
            }
            fclose(cf);
            void* d_blob = 0;
            if (cudaMalloc(&d_blob, cf_bytes) != cudaSuccess ||
                cudaMemcpy(d_blob, h_cf.data(), cf_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d_blob) cudaFree(d_blob);
                fprintf(stderr, "[rank %d] tp4: cudaMalloc/Memcpy %zu B for %s failed\n", rank, cf_bytes, cf8_p);
                return -1;
            }
            m->bufs.push_back(d_blob);
            m->bytes += cf_bytes;
            const size_t n_tiles_mat = (size_t)(K31_D / 16) * (size_t)(i_tp4 / 16);
            const size_t in_b = hdr.fi ? (n_tiles_mat / 4) * 2 : 0; // 5,376 B (exact multiple of 16B)
            for (uint32_t k = 0; k < hdr.n_exp; k++) {
                const uint32_t e = dirs[k].eid, k2 = dirs[k].k2;
                if (e >= (uint32_t)K31_E || k2 < 4u || k2 > 8u || dirs[k].offset < data_start ||
                    dirs[k].offset - data_start + dirs[k].nbytes > cf_bytes) {
                    fprintf(stderr, "[rank %d] tp4: bad ARQCF801 entry %u in %s\n", rank, k, cf8_p);
                    return -1;
                }
                const size_t pk_b = n_tiles_mat * (size_t)(16u * k2);
                const size_t stride_m = pk_b + in_b;
                const uint8_t* p = (const uint8_t*)d_blob + (dirs[k].offset - data_start);
                const uint8_t* tr0 = p;
                const uint8_t* tr1 = p + stride_m;      // w3
                const uint8_t* tr2 = p + 2 * stride_m;  // w2
                const uint8_t* s = p + 3 * stride_m;
                const __half* su0 = (const __half*)s; s += d_b;
                const __half* sv0 = (const __half*)s; s += i_b;
                const __half* su1 = (const __half*)s; s += d_b;
                const __half* sv1 = (const __half*)s; s += i_b;
                const __half* su2 = (const __half*)s; s += i_b;
                const __half* sv2 = (const __half*)s;
                const int K_cf = K31_CF8_K((int)k2);
                hot_mats[e * 3 + 0] = {(const int16_t*)tr0, su0, sv0, K31_D, i_tp4, K_cf, (int)hdr.fi};
                hot_mats[e * 3 + 1] = {(const int16_t*)tr2, su2, sv2, i_tp4, K31_D, K_cf, (int)hdr.fi};
                hot_mats[e * 3 + 2] = {(const int16_t*)tr1, su1, sv1, K31_D, i_tp4, K_cf, (int)hdr.fi};
                n_hot_loaded++;
            }
        } else {
            fclose(cf);
        }
    } else if (stat(exl3_p, &st_e) == 0 && st_e.st_size > 0) {
        const size_t tr_b = (size_t)(K31_D / 16) * (size_t)(i_tp4 / 16) * (size_t)(16 * hot_K) * 2;
        const size_t exl3_rec_b = ((3 * tr_b + 3 * (d_b + i_b)) + 4095) & ~(size_t)4095;
        if ((size_t)st_e.st_size % exl3_rec_b != 0) {
            fprintf(stderr, "[rank %d] tp4: %s size %lld not a multiple of %zu (K=%d)\n",
                    rank, exl3_p, (long long)st_e.st_size, exl3_rec_b, hot_K);
            return -1;
        }
        const int n_file_hot = (int)((size_t)st_e.st_size / exl3_rec_b);
        if (hot_ids.empty()) {
            for (int k = 0; k < n_file_hot && k < K31_E; k++) hot_ids.push_back(k);
        }
        const int n_use = (int)hot_ids.size() < n_file_hot ? (int)hot_ids.size() : n_file_hot;
        if (n_use > 0) {
            const size_t ex_bytes = (size_t)n_use * exl3_rec_b;
            std::vector<uint8_t> h_ex(ex_bytes);
            FILE* ef = fopen(exl3_p, "rb");
            if (!ef || fread(h_ex.data(), 1, ex_bytes, ef) != ex_bytes) {
                if (ef) fclose(ef);
                fprintf(stderr, "[rank %d] tp4: failed reading %s\n", rank, exl3_p);
                return -1;
            }
            fclose(ef);
            void* d_blob = 0;
            if (cudaMalloc(&d_blob, ex_bytes) != cudaSuccess ||
                cudaMemcpy(d_blob, h_ex.data(), ex_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d_blob) cudaFree(d_blob);
                fprintf(stderr, "[rank %d] tp4: cudaMalloc/Memcpy %zu B for %s failed\n", rank, ex_bytes, exl3_p);
                return -1;
            }
            m->bufs.push_back(d_blob);
            m->bytes += ex_bytes;
            for (int k = 0; k < n_use; k++) {
                const int e = hot_ids[k];
                const uint8_t* p = (const uint8_t*)d_blob + (size_t)k * exl3_rec_b;
                const uint8_t* tr0 = p;
                const uint8_t* tr1 = p + tr_b;      // w3
                const uint8_t* tr2 = p + 2 * tr_b;  // w2
                const uint8_t* s = p + 3 * tr_b;
                const __half* su0 = (const __half*)s; s += d_b;
                const __half* sv0 = (const __half*)s; s += i_b;
                const __half* su1 = (const __half*)s; s += d_b;
                const __half* sv1 = (const __half*)s; s += i_b;
                const __half* su2 = (const __half*)s; s += i_b;
                const __half* sv2 = (const __half*)s;
                // k31_exl3_mat order: w1(0), w2(1), w3(2)
                hot_mats[e * 3 + 0] = {(const int16_t*)tr0, su0, sv0, K31_D, i_tp4, hot_K, 1};
                hot_mats[e * 3 + 1] = {(const int16_t*)tr2, su2, sv2, i_tp4, K31_D, hot_K, 1};
                hot_mats[e * 3 + 2] = {(const int16_t*)tr1, su1, sv1, K31_D, i_tp4, hot_K, 1};
            }
            n_hot_loaded = n_use;
        }
    }

    // Fill and validate file_off for all cold experts (supports both full-896 .gtcq and hot+cold=896 packed .gtcq)
    int missing_cold = 0;
    for (int e = 0; e < K31_E; e++) {
        if (hot_mats[e * 3].trellis != nullptr) { file_off[e] = -1; continue; }
        if (file_off[e] < 0) {
            if (gtcq_n >= K31_E) {
                file_off[e] = (int64_t)e * (int64_t)lay.record_bytes;
            } else if (modmap) {
                file_off[e] = (int64_t)(e % gtcq_n) * (int64_t)lay.record_bytes;
            } else {
                missing_cold++;
            }
        }
    }
    if (missing_cold > 0) {
        fprintf(stderr, "[rank %d] tp4: L%02d has %d uncovered experts (hot=%d, gtcq_rec=%d; set K31_TP4_MODMAP=1 for spot-check subset)\n",
                rank, L, missing_cold, n_hot_loaded, gtcq_n);
        return -1;
    }

    tp4_layer_cache* C = new tp4_layer_cache();
    int rc = tp4_layer_cache_init(C, n_hot_loaded > 0 ? hot_mats.data() : nullptr,
                                  K31_E, K31_D, i_tp4, hot_K, dyn_cap, stage_cap, max_M,
                                  gtcq_p, file_off.data(),
                                  prewarm_ids.empty() ? nullptr : prewarm_ids.data(), (int)prewarm_ids.size());
    if (rc != K31_OK) {
        delete C;
        fprintf(stderr, "[rank %d] tp4: L%02d tp4_layer_cache_init failed (rc=%d)\n", rank, L, rc);
        return -1;
    }
    m->L[L].tp4_cache = C;
    m->tp4_n_layers++;
    if (L == 1 || L == K31_LAYERS - 1) {
        fprintf(stderr, "[rank %d] tp4: L%02d native cache ready (hot_exl3_K%d=%d, gtcq_rec=%d, dyn_cap=%d, stage_cap=%d, O_DIRECT=%d, hyst=%d)\n",
                rank, L, hot_K, n_hot_loaded, gtcq_n, C->dyn_cap, C->stage_cap, C->o_direct, C->policy.hysteresis_on);
    }
    return 0;
}

void tp4_model_print_stats(const k31_model* m) {
    if (!m) return;
    s8_tier_model_print_stats(m);
    if (m->tp4_n_layers <= 0) return;
    const tp4_layer_cache* arr[K31_LAYERS];
    for (int L = 0; L < K31_LAYERS; L++) arr[L] = m->L[L].tp4_cache;
    tp4_print_summary(arr, K31_LAYERS, m->rank);
}

void tp4_model_free(k31_model* m) {
    if (!m) return;
    s8_tier_model_free(m);
    for (int L = 0; L < K31_LAYERS; L++) {
        if (m->L[L].tp4_cache) {
            tp4_layer_cache_free(m->L[L].tp4_cache);
            delete m->L[L].tp4_cache;
            m->L[L].tp4_cache = 0;
        }
        if (m->L[L].h1) {
            if (m->L[L].h1->moe_dev.experts) k31_moe_layer_free(&m->L[L].h1->moe_dev);
            if (m->L[L].h1->experts) free(m->L[L].h1->experts);
            delete m->L[L].h1;
            m->L[L].h1 = 0;
        }
    }
    if (m->tp4_io) {
        tp4_io_pool_free(m->tp4_io);
        delete m->tp4_io;
        m->tp4_io = 0;
    }
    m->tp4_n_layers = 0;
}

int model_load(k31_model* m, const char* root, int rank, int world, int long_ctx) {
    if (world != 8 && world != 4) {
        fprintf(stderr, "model: unsupported --world %d (want 8 or 4)\n", world);
        return -1;
    }
    if (rank < 0 || rank >= world) {
        fprintf(stderr, "model: rank %d out of [0, %d)\n", rank, world);
        return -1;
    }
    const int is_tp4 = (world == 4);
    const int r0 = is_tp4 ? 2 * rank : rank;
    const int r1 = is_tp4 ? 2 * rank + 1 : -1;
    double t0 = now_s();
    m->rank = rank; m->world = world; m->bytes = 0; m->n_mixed = 0; m->n_mix1 = 0;
    m->vocab_r = K31_VOCAB / world;
    m->embed_h1 = 0; m->head_h1 = 0; memset(&m->head_q_h1, 0, sizeof m->head_q_h1);
    m->tp4_io = 0; m->tp4_n_layers = 0; m->s8 = 0;
    const char* s8_cache = getenv("K31_S8_CACHE");
    if (s8_cache && !*s8_cache) s8_cache = 0;
    char name[256], ne_name[256], hd_name[256];
    char name_h1[256], ne_name_h1[256], hd_name_h1[256];
    // defaults: non-experts EXL3-5, head EXL3-6; K31_NE=k4|bf16, K31_HEAD=bf16 select the others
    const char* ne = getenv("K31_NE");
    const char* hd = getenv("K31_HEAD");
    m->ne_bits = !ne || !strcmp(ne, "k5") ? 5 : (!strcmp(ne, "k4") ? 4 : 0);
    m->head_bits = !hd || !strcmp(hd, "k6") ? 6 : 0;
    // latent-down rows per rank: the BF16 slices split evenly (448/TP8, 896/TP4); EXL3 slices use 128-aligned cuts
    if (is_tp4) {
        for (int r = 0, o = 0; r < 4; r++) {
            m->lat_w_h0[r] = m->ne_bits ? ((2 * r) < 4 ? 512 : 384) : 448;
            m->lat_w_h1[r] = m->ne_bits ? ((2 * r + 1) < 4 ? 512 : 384) : 448;
            m->lat_w[r] = m->lat_w_h0[r] + m->lat_w_h1[r];
            m->lat_off[r] = o; o += m->lat_w[r];
        }
        for (int r = 4; r < 8; r++) { m->lat_w[r] = m->lat_off[r] = m->lat_w_h0[r] = m->lat_w_h1[r] = 0; }
    } else {
        for (int r = 0, o = 0; r < 8; r++) {
            m->lat_w[r] = m->ne_bits ? (r < 4 ? 512 : 384) : 448;
            m->lat_w_h0[r] = m->lat_w[r]; m->lat_w_h1[r] = 0;
            m->lat_off[r] = o; o += m->lat_w[r];
        }
    }
    snprintf(ne_name, sizeof ne_name, "index.tp%d.exl3-K%d.json", r0, m->ne_bits);
    snprintf(hd_name, sizeof hd_name, "index.tp%d.head-K6.json", r0);
    if (is_tp4) {
        snprintf(ne_name_h1, sizeof ne_name_h1, "index.tp%d.exl3-K%d.json", r1, m->ne_bits);
        snprintf(hd_name_h1, sizeof hd_name_h1, "index.tp%d.head-K6.json", r1);
    }
    // Check which MoE layers have native TP4 .gtcq files in K31_TP4_DIR (skip TP8 expert tensors for those layers!)
    const char* tp4_dir = is_tp4 ? getenv("K31_TP4_DIR") : 0;
    if (tp4_dir && !*tp4_dir) tp4_dir = 0;
    std::vector<char> tp4_native(K31_LAYERS, 0);
    int tp4_native_cnt = 0;
    if (is_tp4 && tp4_dir) {
        for (int L = 1; L < K31_LAYERS; L++) {
            char gp[1024]; snprintf(gp, sizeof gp, "%s/L%02d_r%d.gtcq", tp4_dir, L, rank);
            if (access(gp, R_OK) == 0) { tp4_native[L] = 1; tp4_native_cnt++; }
        }
        fprintf(stderr, "[rank %d] model: TP4 mode (halves tp%d + tp%d), K31_TP4_DIR=%s (%d/92 native GTCQ32 layers)\n",
                rank, r0, r1, tp4_dir, tp4_native_cnt);
    } else if (is_tp4) {
        fprintf(stderr, "[rank %d] model: TP4 dual-half mode (halves tp%d + tp%d, fallback dual-half EXL3 experts)\n",
                rank, r0, r1);
    }
    // overlays are TP8 slices made by ref/ours/tp8_reslice_ne_exl3.py; the BF16 weights they replace are not loaded
    std::unordered_set<std::string> skip, skip_h1;
    if (m->ne_bits && overlay_skip(root, ne_name, &skip)) return -1;
    if (m->head_bits && overlay_skip(root, hd_name, &skip)) return -1;
    if (s8_cache) {
        const char* wn[3] = {"w1", "w2", "w3"}; const char* tn[4] = {"trellis", "suh", "svh", "mcg"};
        for (int L = 1; L < K31_LAYERS; L++)
            for (int e = 0; e < K31_E; e++)
                for (int w = 0; w < 3; w++)
                    for (int t = 0; t < 4; t++) {
                        char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, L, e, wn[w], tn[t]);
                        skip.insert(kb);
                        if (is_tp4) skip_h1.insert(kb);
                    }
    }
    if (is_tp4) {
        if (m->ne_bits && overlay_skip(root, ne_name_h1, &skip_h1)) return -1;
        if (m->head_bits && overlay_skip(root, hd_name_h1, &skip_h1)) return -1;
        if (tp4_native_cnt > 0) {
            const char* wn[3] = {"w1", "w2", "w3"}; const char* tn[4] = {"trellis", "suh", "svh", "mcg"};
            for (int L = 1; L < K31_LAYERS; L++) if (tp4_native[L]) {
                for (int e = 0; e < K31_E; e++) for (int w = 0; w < 3; w++) for (int t = 0; t < 4; t++) {
                    char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, L, e, wn[w], tn[t]);
                    skip.insert(kb); skip_h1.insert(kb);
                }
            }
        }
    }
    char dsa_name[256];
    snprintf(dsa_name, sizeof dsa_name, "index.tp%d.dsa.json", r0);
    m->long_ctx = long_ctx;
    if (long_ctx) {      // the full indexer tensors replace the rank's 4-head slices of the base index
        jnode idx; const jnode* wmap = 0;
        if (read_index(root, dsa_name, &idx, &wmap)) return -1;
        for (size_t i = 0; i < wmap->obj.size(); i++) skip.insert(wmap->obj[i].first);
    }
    // 3-bit experts: K31_X3=1 loads the overlay
    // index.tp<rank>.x3.json (the TP8 slices of EXL3-3 experts, ~/expertatlas/kimi31/tp8/experts3/L??/rank?.safetensors) instead of
    // the base's 2-bit experts of its layers; K31_X3_LAYERS=A-B limits it to those layers (default: every overlay layer)
    char x3_name[256], x3_name_h1[256];
    snprintf(x3_name, sizeof x3_name, "index.tp%d.x3.json", r0);
    if (is_tp4) snprintf(x3_name_h1, sizeof x3_name_h1, "index.tp%d.x3.json", r1);
    std::unordered_set<std::string> x3keys, x3keys_h1;
    {
        const char* x3 = s8_cache ? 0 : getenv("K31_X3");
        if (x3 && atoi(x3) > 0 && (!is_tp4 || tp4_native_cnt < K31_LAYERS - 1)) {
            std::vector<char> lon;
            if (layer_set(getenv("K31_X3_LAYERS"), lon)) { fprintf(stderr, "model: K31_X3_LAYERS: layers A or A-B, comma-separated\n"); return -1; }
            jnode idx; const jnode* wmap = 0;
            if (read_index(root, x3_name, &idx, &wmap)) return -1;
            int lmin = 1 << 30, lmax = -1;
            for (size_t i = 0; i < wmap->obj.size(); i++) {
                const std::string& k = wmap->obj[i].first;
                size_t p = k.find(".layers.");
                int L = p == std::string::npos ? -1 : atoi(k.c_str() + p + 8);
                if (L < 0 || L >= K31_LAYERS || !lon[(size_t)L] || tp4_native[(size_t)L]) continue;
                x3keys.insert(k); skip.insert(k);
                lmin = L < lmin ? L : lmin; lmax = L > lmax ? L : lmax;
            }
            if (is_tp4) {
                jnode idx1; const jnode* wmap1 = 0;
                if (read_index(root, x3_name_h1, &idx1, &wmap1)) return -1;
                for (size_t i = 0; i < wmap1->obj.size(); i++) {
                    const std::string& k = wmap1->obj[i].first;
                    size_t p = k.find(".layers.");
                    int L = p == std::string::npos ? -1 : atoi(k.c_str() + p + 8);
                    if (L < 0 || L >= K31_LAYERS || !lon[(size_t)L] || tp4_native[(size_t)L]) continue;
                    x3keys_h1.insert(k); skip_h1.insert(k);
                }
            }
            fprintf(stderr, "[rank %d] model: 3-bit experts of layers %d-%d (%zu tensors) from %s\n", rank, lmin, lmax, x3keys.size(), x3_name);
        }
    }
    // 4-bit experts: K31_X4=1 loads the overlay
    // index.tp<rank>.x4.json (TP8 slices of EXL3-4 experts, ~/expertatlas/kimi31/tp8/experts4, tools q4slice.py / x4_index.py) for its
    // layers (K31_X4_LAYERS=A-B limits them); those layers take neither the base's nor the 3-bit overlay's experts. Its
    // expert set is the TP side of the PEX map it was cut for (run with the same K31_PEX map).
    // K31_X4_INDEX=TAG reads index.tp<rank>.<TAG>.json instead (e.g. x48: map8's all-4-bit
    // overlay, tools q48slice.py / x48_index.py), so endpoint A's index.tp<rank>.x4.json stays as it is
    const char* x4tag = getenv("K31_X4_INDEX");
    char x4_name[256]; snprintf(x4_name, sizeof x4_name, "index.tp%d.%s.json", rank, x4tag && *x4tag ? x4tag : "x4");
    std::unordered_set<std::string> x4keys;
    {
        const char* x4 = s8_cache ? 0 : getenv("K31_X4");
        if (x4 && atoi(x4) > 0) {
            std::vector<char> lon;
            if (layer_set(getenv("K31_X4_LAYERS"), lon)) { fprintf(stderr, "model: K31_X4_LAYERS: layers A or A-B, comma-separated\n"); return -1; }
            jnode idx; const jnode* wmap = 0;
            if (read_index(root, x4_name, &idx, &wmap)) return -1;
            int lmin = 1 << 30, lmax = -1;
            std::unordered_set<int> x4l;
            for (size_t i = 0; i < wmap->obj.size(); i++) {
                const std::string& k = wmap->obj[i].first;
                size_t p = k.find(".layers.");
                int L = p == std::string::npos ? -1 : atoi(k.c_str() + p + 8);
                if (L < 0 || L >= K31_LAYERS || !lon[(size_t)L]) continue;
                x4keys.insert(k); skip.insert(k); x4l.insert(L);
                lmin = L < lmin ? L : lmin; lmax = L > lmax ? L : lmax;
            }
            size_t dropped = 0;      // the 3-bit overlay leaves the 4-bit layers (its keys stay in skip: not from the base either)
            for (auto it = x3keys.begin(); it != x3keys.end();) {
                size_t p = it->find(".layers.");
                if (p != std::string::npos && x4l.count(atoi(it->c_str() + p + 8))) { it = x3keys.erase(it); dropped++; } else ++it;
            }
            fprintf(stderr, "[rank %d] model: 4-bit experts of layers %d-%d (%zu tensors) from %s (%zu 3-bit tensors of those layers left out)\n",
                    rank, lmin, lmax, x4keys.size(), x4_name, dropped);
        }
    }
    // MXFP4 experts: K31_XMX=1 loads the overlay index.tp<rank>.mx4.json
    // (K31_XMX_INDEX=TAG: index.tp<rank>.<TAG>.json): the checkpoint's own MXFP4 experts as MX4T TP8 slices
    // (~/expertatlas/kimi31/tp8/expertsmx, tools/mx4_pack.py; tensors experts.E.w1|w2|w3.mx4) for its layers (K31_XMX_LAYERS=A-B
    // limits them). Those layers take no EXL3 experts at all: neither the base's nor an overlay's (K31_X3 / K31_X4) are
    // loaded for them. The overlay holds the TP side of the PEX map it was cut for (run with the same K31_PEX map).
    const char* mxtag = getenv("K31_XMX_INDEX");
    char mx_name[256]; snprintf(mx_name, sizeof mx_name, "index.tp%d.%s.json", rank, mxtag && *mxtag ? mxtag : "mx4");
    m->root = root; m->x3_index = x3_name; m->mx_index = mx_name;      // host/bits.cpp reads them again
    std::unordered_set<std::string> mxkeys;
    std::unordered_set<int> mxl;
    {
        const char* mx = s8_cache ? 0 : getenv("K31_XMX");
        if (mx && atoi(mx) > 0) {
            std::vector<char> lon;
            if (layer_set(getenv("K31_XMX_LAYERS"), lon)) { fprintf(stderr, "model: K31_XMX_LAYERS: layers A or A-B, comma-separated\n"); return -1; }
            jnode idx; const jnode* wmap = 0;
            if (read_index(root, mx_name, &idx, &wmap)) return -1;
            int lmin = 1 << 30, lmax = -1;
            for (size_t i = 0; i < wmap->obj.size(); i++) {
                const std::string& k = wmap->obj[i].first;
                size_t p = k.find(".layers.");
                int L = p == std::string::npos ? -1 : atoi(k.c_str() + p + 8);
                if (L < 0 || L >= K31_LAYERS || !lon[(size_t)L]) continue;
                mxkeys.insert(k); mxl.insert(L);
                lmin = L < lmin ? L : lmin; lmax = L > lmax ? L : lmax;
            }
            // the EXL3 experts of those layers: not from the base index, not from the 3-bit / 4-bit overlays
            const char* wn[3] = {"w1", "w2", "w3"}; const char* tn[4] = {"trellis", "suh", "svh", "mcg"};
            for (std::unordered_set<int>::const_iterator li = mxl.begin(); li != mxl.end(); ++li)
                for (int e = 0; e < K31_E; e++) for (int w = 0; w < 3; w++) for (int t = 0; t < 4; t++) {
                    char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, *li, e, wn[w], tn[t]);
                    skip.insert(kb);
                }
            size_t dropped = 0;
            std::unordered_set<std::string>* ov[2] = {&x3keys, &x4keys};
            for (int o = 0; o < 2; o++)
                for (auto it = ov[o]->begin(); it != ov[o]->end();) {
                    size_t p = it->find(".layers.");
                    if (p != std::string::npos && mxl.count(atoi(it->c_str() + p + 8))) { it = ov[o]->erase(it); dropped++; } else ++it;
                }
            fprintf(stderr, "[rank %d] model: MXFP4 experts of layers %d-%d (%zu layers, %zu tensors) from %s (%zu EXL3 overlay tensors of those layers left out)\n",
                    rank, lmin, lmax, mxl.size(), mxkeys.size(), mx_name, dropped);
        }
    }
    // K31_XMIX=<file> (tests): u8
    // [93][896], 1 = the expert in MXFP4 (the overlay index.tp<rank>.mx4.json, K31_XMX_INDEX picks another), 0 = EXL3 (the
    // K31_X3 overlay, which must cover every layer). Only the chosen form's tensors of an expert are loaded. A layer all 1
    // is an MXFP4 layer (as with K31_XMX); a layer with both forms gets two tables (k31_layer mixed / moe_mx, below).
    // Not with K31_XMX or K31_X4. The PEX nodes read the same file (host/pex.cu).
    static uint8_t xmix[K31_LAYERS][K31_E]; int xmix_on = 0;
    std::unordered_set<int> mixl;
    {
        const char* xm = s8_cache ? 0 : getenv("K31_XMIX");
        if (xm && *xm) {
            const char* x3l = getenv("K31_X3_LAYERS");
            if (x3keys.empty() || (x3l && *x3l) || !mxkeys.empty() || !x4keys.empty()) {
                fprintf(stderr, "model: K31_XMIX needs K31_X3=1 on every layer (no K31_X3_LAYERS) and neither K31_XMX nor K31_X4\n"); return -1;
            }
            FILE* f = fopen(xm, "rb");
            const bool ok = f && fread(xmix, 1, sizeof xmix, f) == sizeof xmix && fgetc(f) == EOF;
            if (f) fclose(f);
            if (!ok) { fprintf(stderr, "model: K31_XMIX: %s is not %zu bytes\n", xm, sizeof xmix); return -1; }
            size_t nmx = 0;
            for (int L = 0; L < K31_LAYERS; L++) {
                int c = 0;
                for (int e = 0; e < K31_E; e++) {
                    if (xmix[L][e] > 1 || (L == 0 && xmix[L][e])) { fprintf(stderr, "model: K31_XMIX: L%d e%d = %d (0 / 1, layer 0 all 0)\n", L, e, xmix[L][e]); return -1; }
                    c += xmix[L][e];
                }
                nmx += (size_t)c;
                if (c == K31_E) mxl.insert(L); else if (c) mixl.insert(L);
            }
            xmix_on = 1;
            jnode idx; const jnode* wmap = 0;
            if (read_index(root, mx_name, &idx, &wmap)) return -1;
            for (size_t i = 0; i < wmap->obj.size(); i++) {
                const std::string& k = wmap->obj[i].first;
                size_t pl = k.find(".layers."), pe = k.find(".experts.");
                const int L = pl == std::string::npos ? -1 : atoi(k.c_str() + pl + 8), e = pe == std::string::npos ? -1 : atoi(k.c_str() + pe + 9);
                if (L > 0 && L < K31_LAYERS && e >= 0 && e < K31_E && xmix[L][e]) mxkeys.insert(k);
            }
            // the MXFP4 experts' EXL3 tensors: not from the base index, not from the 3-bit overlay
            const char* wn[3] = {"w1", "w2", "w3"}; const char* tn[4] = {"trellis", "suh", "svh", "mcg"};
            size_t dropped = 0;
            for (int L = 1; L < K31_LAYERS; L++) for (int e = 0; e < K31_E; e++) {
                if (!xmix[L][e]) continue;
                for (int w = 0; w < 3; w++) for (int t = 0; t < 4; t++) {
                    char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, L, e, wn[w], tn[t]);
                    skip.insert(kb); dropped += x3keys.erase(kb);
                }
            }
            fprintf(stderr, "[rank %d] model: K31_XMIX %s: %zu experts in MXFP4 (%zu whole layers, %zu layers in both forms), %zu MXFP4 tensors from %s, %zu EXL3 tensors left out\n",
                    rank, xm, nmx, mxl.size(), mixl.size(), mxkeys.size(), mx_name, dropped);
        }
    }
    // PEX stage 2: K31_PEX=<map> with K31_PEX_DROP=1 leaves the PEX nodes' experts out of this rank (their
    // tensors are not loaded; the layer table gets them as absent, k31_moe_layer.skip): the PEX nodes compute them in
    // every step (decode and prefill)
    static k31_pex_map pdrop; int pdrop_on = 0; size_t pdrop_n = 0;
    std::unordered_set<std::string> pdrop_keys;          // also left out of the 3-bit overlay (K31_X3)
    {
        const char* pm = getenv("K31_PEX"); const char* pd = getenv("K31_PEX_DROP");
        if (pm && *pm && pd && atoi(pd) > 0) {
            if (pex_map_load(pm, &pdrop)) return -1;
            pdrop_on = 1;
            const char* wn[3] = {"w1", "w2", "w3"}; const char* tn[4] = {"trellis", "suh", "svh", "mcg"};
            for (int L = 1; L < K31_LAYERS; L++) for (int e = 0; e < K31_E; e++) {
                if (pdrop.owner[L][e] < 0) continue;
                pdrop_n++;
                for (int w = 0; w < 3; w++) for (int t = 0; t < 4; t++) {
                    char kb[200]; snprintf(kb, sizeof kb, "%smodel.layers.%d.block_sparse_moe.experts.%d.%s.%s", PFX, L, e, wn[w], tn[t]);
                    skip.insert(kb); pdrop_keys.insert(kb);
                }
            }
            fprintf(stderr, "[rank %d] model: %zu PEX experts not loaded (K31_PEX_DROP=1, map %s)\n", rank, pdrop_n, pm);
        }
    }
    snprintf(name, sizeof name, "index.tp%d.even.json", r0);
    if (is_tp4) snprintf(name_h1, sizeof name_h1, "index.tp%d.even.json", r1);
    // K31_NE_P12=1 with BF16 non-experts (K31_NE=bf16): the large non-expert matrices
    // that a decode step streams (KDA q / k / v / g / o, MLA q_b / g / o, shared gate / up / down, latent down / up,
    // layer 0's MLP gate / up) are held in the lossless 12-bit form: the same values, 25 % fewer bytes to read a step and
    // on the device. Not: matrices whose input width is no multiple of 256 (layer 0's MLP down), the head (the drafter
    // reads it too), the small matrices of the own BF16 linears. They are skipped in the base index and packed below.
    std::unordered_set<std::string> p12sel;
    {
        const char* pe = getenv("K31_NE_P12");
        const int want = !is_tp4 && pe && atoi(pe) > 0;
        m->ne_p12 = want && m->ne_bits == 0;
        m->p12_max_bytes = 0;
        if (want && m->ne_bits) fprintf(stderr, "[rank %d] model: K31_NE_P12 ignored (the non-experts are EXL3-%d)\n", rank, m->ne_bits);
        const char* be = getenv("K31_BF16_P12");
        m->bf16_p12 = !is_tp4 && be && atoi(be) > 0 ? (atoi(be) > 1 ? 2 : 1) : 0;
        memset(&m->head_p12, 0, sizeof m->head_p12);
        if (m->bf16_p12) {
            for (int L = 0; L < K31_LAYERS; L++) {
                if (!k31_is_mla(L)) continue;
                char kb[256];
                snprintf(kb, sizeof kb, "%smodel.layers.%d.self_attn.q_a_proj.weight", PFX, L); p12sel.insert(kb); skip.insert(kb);
                snprintf(kb, sizeof kb, "%smodel.layers.%d.self_attn.kv_a_proj_with_mqa.weight", PFX, L); p12sel.insert(kb); skip.insert(kb);
            }
            if (m->bf16_p12 > 1 && !m->head_bits) { const std::string hk = std::string(PFX) + "lm_head.weight"; p12sel.insert(hk); skip.insert(hk); }
        }
        m->p12_on = m->ne_p12 || m->bf16_p12;
        if (m->ne_p12) {
            static const char* const sfx[13] = {
                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.g_proj.weight", "self_attn.o_proj.weight",
                "self_attn.q_b_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                "block_sparse_moe.routed_expert_down_proj.weight", "block_sparse_moe.routed_expert_up_proj.weight",
                "block_sparse_moe.shared_experts.gate_proj.weight", "block_sparse_moe.shared_experts.up_proj.weight",
                "block_sparse_moe.shared_experts.down_proj.weight"};
            // K31_P12_SKIP=sd,o,...: kinds
            // left as plain BF16 (the GEMM of before) although K31_NE_P12 is on, to see which kind costs the gain.
            // Names in sfx order: q k v g o qb dg du ld lu sg su sd; lu (latent up) cannot be left out (its slices of
            // all ranks are held in one form). Default: none. Test only.
            static const char* const kind[13] = {"q", "k", "v", "g", "o", "qb", "dg", "du", "ld", "lu", "sg", "su", "sd"};
            int leave[13]; memset(leave, 0, sizeof leave);
            if (const char* sk = getenv("K31_P12_SKIP")) {
                std::string left;
                for (const char* q = sk; *q;) {
                    const char* e = q; while (*e && *e != ',') e++;
                    const std::string tok(q, (size_t)(e - q));
                    int hit = -1;
                    for (int i = 0; i < 13; i++) if (tok == kind[i]) hit = i;
                    if (hit < 0 || hit == 9) {
                        if (!tok.empty()) { fprintf(stderr, "[rank %d] model: K31_P12_SKIP: '%s' is not one of q k v g o qb dg du ld sg su sd\n", rank, tok.c_str()); return -1; }
                    } else if (!leave[hit]) { leave[hit] = 1; left += (left.empty() ? "" : ",") + tok; }
                    q = *e ? e + 1 : e;
                }
                if (!left.empty() && rank == 0) fprintf(stderr, "[rank 0] model: K31_P12_SKIP: %s stay plain BF16 (not packed as P12)\n", left.c_str());
            }
            for (int L = 0; L < K31_LAYERS; L++) for (int i = 0; i < 13; i++) {
                if (leave[i]) continue;
                char kb[256]; snprintf(kb, sizeof kb, "%smodel.layers.%d.%s", PFX, L, sfx[i]);
                p12sel.insert(kb); skip.insert(kb);
            }
        }
    }
    if (load_index(m, root, name, &skip, t0)) return -1;
    if (!p12sel.empty() && p12_load(m, root, name, p12sel, t0)) return -1;
    if (!x3keys.empty()) {      // only the selected layers' keys of the overlay: the others are skipped
        jnode idx; const jnode* wmap = 0;
        if (read_index(root, x3_name, &idx, &wmap)) return -1;
        std::unordered_set<std::string> other;
        for (size_t i = 0; i < wmap->obj.size(); i++)
            if (!x3keys.count(wmap->obj[i].first) || pdrop_keys.count(wmap->obj[i].first)) other.insert(wmap->obj[i].first);
        if (load_index(m, root, x3_name, &other, t0)) return -1;
    }
    if (!x4keys.empty()) {      // the 4-bit overlay's keys of its layers (the PEX experts are not loaded here)
        jnode idx; const jnode* wmap = 0;
        if (read_index(root, x4_name, &idx, &wmap)) return -1;
        std::unordered_set<std::string> other;
        for (size_t i = 0; i < wmap->obj.size(); i++)
            if (!x4keys.count(wmap->obj[i].first) || pdrop_keys.count(wmap->obj[i].first)) other.insert(wmap->obj[i].first);
        if (load_index(m, root, x4_name, &other, t0)) return -1;
    }
    if (!mxkeys.empty()) {      // the MXFP4 overlay's keys of its layers (the PEX experts are not loaded here)
        jnode idx; const jnode* wmap = 0;
        if (read_index(root, mx_name, &idx, &wmap)) return -1;
        std::unordered_set<std::string> other;
        for (size_t i = 0; i < wmap->obj.size(); i++) {
            const std::string& k = wmap->obj[i].first;
            if (!mxkeys.count(k)) { other.insert(k); continue; }
            if (!pdrop_on) continue;
            size_t pl = k.find(".layers."), pe = k.find(".experts.");
            const int L = pl == std::string::npos ? -1 : atoi(k.c_str() + pl + 8), e = pe == std::string::npos ? -1 : atoi(k.c_str() + pe + 9);
            if (L >= 0 && L < K31_LAYERS && e >= 0 && e < K31_E && pdrop.owner[L][e] >= 0) other.insert(k);
        }
        if (load_index(m, root, mx_name, &other, t0)) return -1;
    }
    std::unordered_set<std::string> dsa_p12;
    if (long_ctx) {
        const int rem_p12 = getenv("K31_REM_P12") ? atoi(getenv("K31_REM_P12")) : 1;
        if (rem_p12 > 0) {
            for (int L = 0; L < K31_LAYERS; L++) {
                if (!k31_is_mla(L)) continue;
                char kb[256];
                snprintf(kb, sizeof kb, "%smodel.layers.%d.self_attn.indexer.wq_b.weight", PFX, L);
                dsa_p12.insert(kb);
            }
        }
        if (load_index(m, root, dsa_name, dsa_p12.empty() ? 0 : &dsa_p12, t0)) return -1;
        if (!dsa_p12.empty() && p12_load(m, root, dsa_name, dsa_p12, t0)) return -1;
    }
    if (m->ne_bits && load_index(m, root, ne_name, 0, t0)) return -1;
    if (m->head_bits && load_index(m, root, hd_name, 0, t0)) return -1;
    if (is_tp4) {
        // Load TP8 half 1 (r1 = 2*rank + 1) sharded tensors under "@h1" suffix; skip all replicated tensors.
        {
            jnode idx1; const jnode* wmap1 = 0;
            if (read_index(root, name_h1, &idx1, &wmap1)) return -1;
            for (size_t i = 0; i < wmap1->obj.size(); i++) {
                const std::string& k = wmap1->obj[i].first;
                if (is_tp4_replicated(k)) skip_h1.insert(k);
            }
        }
        if (load_index(m, root, name_h1, &skip_h1, t0, "@h1")) return -1;
        if (!x3keys_h1.empty()) {
            jnode idx1; const jnode* wmap1 = 0;
            if (read_index(root, x3_name_h1, &idx1, &wmap1)) return -1;
            std::unordered_set<std::string> other1;
            for (size_t i = 0; i < wmap1->obj.size(); i++)
                if (!x3keys_h1.count(wmap1->obj[i].first)) other1.insert(wmap1->obj[i].first);
            if (load_index(m, root, x3_name_h1, &other1, t0, "@h1")) return -1;
        }
        if (m->ne_bits && load_index(m, root, ne_name_h1, 0, t0, "@h1")) return -1;
        if (m->head_bits && load_index(m, root, hd_name_h1, 0, t0, "@h1")) return -1;
    }
    m->latup_all = 0;
    if (!is_tp4) {   // optional: the latent-up slices of all ranks (sequence-parallel prefill, K31_SP_T1=0 leaves them out)
        const char* t1 = getenv("K31_SP_T1");
        char lp[1024]; snprintf(lp, sizeof lp, "%s/index.latup.json", root);
        if (m->ne_bits == 5 && !(t1 && !strcmp(t1, "0")) && access(lp, R_OK) == 0) {
            if (load_index(m, root, "index.latup.json", 0, t0)) return -1;
            m->latup_all = 1;
        }
        // the same for BF16
        // non-experts (K31_NE=bf16): index.latup.bf16.json (tools/latup_bf16.py) maps "<key>.weight@tp<t>" to the BF16
        // latent-up slice [896, 3584] of rank t, the same 8 files on every node. This rank's own slice stays the one of
        // the base index (decode reads what it read before); the other 7 are loaded here (0.59 GB each, 4.14 GB).
        snprintf(lp, sizeof lp, "%s/index.latup.bf16.json", root);
        if (m->ne_bits == 0 && !(t1 && !strcmp(t1, "0")) && access(lp, R_OK) == 0) {
            jnode idx; const jnode* wmap = 0;
            if (read_index(root, "index.latup.bf16.json", &idx, &wmap)) return -1;
            char own[16]; snprintf(own, sizeof own, "@tp%d", rank);
            const size_t ol = strlen(own);
            std::unordered_set<std::string> mine;      // the own slices: not loaded a second time
            for (size_t i = 0; i < wmap->obj.size(); i++) {
                const std::string& k = wmap->obj[i].first;
                if (k.size() > ol && !k.compare(k.size() - ol, ol, own)) mine.insert(k);
            }
            if (m->ne_p12) {      // (K31_NE_P12) the other ranks' slices in the 12-bit form too
                std::unordered_set<std::string> oth;
                for (size_t i = 0; i < wmap->obj.size(); i++) if (!mine.count(wmap->obj[i].first)) oth.insert(wmap->obj[i].first);
                if (p12_load(m, root, "index.latup.bf16.json", oth, t0)) return -1;
            } else if (load_index(m, root, "index.latup.bf16.json", &mine, t0)) return -1;
            m->latup_all = 2;
        }
    }
    m->skipped = skip;

    int err = 0;
    std::string P = PFX;
    m->embed = (const BF16*)need(m, P + "model.embed_tokens.weight", "BF16", K31_VOCAB_R, K31_H, &err);
    m->head = wopt(m, P + "lm_head.weight", K31_VOCAB_R, K31_H, &err);
    if (m->head_bits && !exl3_slot(m, P + "lm_head", K31_H, K31_VOCAB_R, 6, &m->head_q, &err)) { fprintf(stderr, "model: K6 head missing\n"); err++; }
    if (is_tp4) {
        m->embed_h1 = (const BF16*)need(m, P + "model.embed_tokens.weight@h1", "BF16", K31_VOCAB_R, K31_H, &err);
        m->head_h1 = wopt_set(m, P + "lm_head.weight", "@h1", skip_h1, K31_VOCAB_R, K31_H, &err);
        if (m->head_bits && !exl3_slot_sfx(m, P + "lm_head", "@h1", K31_H, K31_VOCAB_R, 6, &m->head_q_h1, &err)) {
            fprintf(stderr, "model: K6 head @h1 missing\n"); err++;
        }
    }
    m->final_norm = (const BF16*)need(m, P + "model.norm.weight", "BF16", K31_H, -1, &err);
    m->weff_out = weff(m, P + "model.output_attn_res_norm.weight", P + "model.output_attn_res_proj.weight", &err);
    // Shared O_DIRECT I/O pool + config for native TP4 GTCQ32 layers (if any)
    int tp4_dyn_cap = 96, tp4_stage_cap = 16, tp4_max_M = 64, tp4_hot_K = 3, tp4_modmap = 0;
    if (is_tp4 && tp4_native_cnt > 0) {
        int tp4_threads = 4;
        if (const char* e = getenv("K31_TP4_THREADS")) { int v = atoi(e); if (v > 0) tp4_threads = v; }
        if (const char* e = getenv("K31_TP4_DYN_CAP")) { int v = atoi(e); if (v >= 0) tp4_dyn_cap = v; }
        if (const char* e = getenv("K31_TP4_STAGE_CAP")) { int v = atoi(e); if (v >= 16) tp4_stage_cap = v; }
        if (const char* e = getenv("K31_TP4_MAX_M")) { int v = atoi(e); if (v > 0) tp4_max_M = v; }
        if (const char* e = getenv("K31_TP4_HOT_K")) { int v = atoi(e); if (v >= 2 && v <= 4) tp4_hot_K = v; }
        if (const char* e = getenv("K31_TP4_MODMAP")) { tp4_modmap = atoi(e) > 0 ? 1 : 0; }
        m->tp4_io = new tp4_io_pool();
        if (tp4_io_pool_init(m->tp4_io, tp4_threads) != K31_OK) {
            fprintf(stderr, "[rank %d] model: tp4_io_pool_init(%d) failed\n", rank, tp4_threads);
            delete m->tp4_io; m->tp4_io = 0;
            return -1;
        }
    }
    for (int L = 0; L < K31_LAYERS; L++) {
        k31_layer* l = &m->L[L];
        memset(l, 0, sizeof *l);
        if (is_tp4) {
            l->h1 = new k31_layer_h1();
            memset(l->h1, 0, sizeof *l->h1);
        }
        char b[128]; snprintf(b, sizeof b, "%smodel.layers.%d.", PFX, L);
        std::string a = b;
        l->mla = k31_is_mla(L); l->moe = L > 0;
        l->in_norm = (const BF16*)need(m, a + "input_layernorm.weight", "BF16", K31_H, -1, &err);
        l->post_norm = (const BF16*)need(m, a + "post_attention_layernorm.weight", "BF16", K31_H, -1, &err);
        l->weff_attn = weff(m, a + "self_attention_res_norm.weight", a + "self_attention_res_proj.weight", &err);
        l->weff_mlp = weff(m, a + "mlp_res_norm.weight", a + "mlp_res_proj.weight", &err);
        std::string s = a + "self_attn.";
        if (!l->mla) {
            l->q = wopt(m, s + "q_proj.weight", K31_A_R, K31_H, &err);
            l->k = wopt(m, s + "k_proj.weight", K31_A_R, K31_H, &err);
            l->v = wopt(m, s + "v_proj.weight", K31_A_R, K31_H, &err);
            l->g = wopt(m, s + "g_proj.weight", K31_A_R, K31_H, &err);
            l->fa = (const BF16*)need(m, s + "f_a_proj.weight", "BF16", K31_HD, K31_H, &err);
            l->fb = (const BF16*)need(m, s + "f_b_proj.weight", "BF16", K31_A_R, K31_HD, &err);
            l->b = (const BF16*)need(m, s + "b_proj.weight", "BF16", K31_HEADS_R, K31_H, &err);
            l->o = wopt(m, s + "o_proj.weight", K31_H, K31_A_R, &err);
            if (m->ne_bits) {
                exl3_slot(m, s + "q_proj", K31_H, K31_A_R, m->ne_bits, &l->nq[NQ_Q], &err); exl3_slot(m, s + "k_proj", K31_H, K31_A_R, m->ne_bits, &l->nq[NQ_K], &err);
                exl3_slot(m, s + "v_proj", K31_H, K31_A_R, m->ne_bits, &l->nq[NQ_V], &err); exl3_slot(m, s + "g_proj", K31_H, K31_A_R, m->ne_bits, &l->nq[NQ_G], &err);
                exl3_slot(m, s + "o_proj", K31_A_R, K31_H, m->ne_bits, &l->nq[NQ_O], &err);
            }
            l->kda.conv_q = to_f32(m, s + "q_conv1d.weight", (int64_t)K31_A_R * 4, &err);
            l->kda.conv_k = to_f32(m, s + "k_conv1d.weight", (int64_t)K31_A_R * 4, &err);
            l->kda.conv_v = to_f32(m, s + "v_conv1d.weight", (int64_t)K31_A_R * 4, &err);
            // A_log [128] holds the 96 heads' values padded with
            // zeros (A_log[96:128] == 0.0 in all 69 KDA layers of the checkpoint), read per HEAD as SGLang does
            // (kimi_k3.py _a_log_weight_loader: narrow to num_heads, TP shard) -- not per channel shared by all heads, as
            // this engine and the HF-derived reference did. This rank's heads are 12r..12r+11 (as dt_bias): the kernels
            // index A_log by the local head.
            {
                const float* al = to_f32(m, s + "A_log", K31_HD, &err);
                l->kda.A_log = al ? al + (size_t)r0 * (K31_A_R / K31_HD) : al;
                if (is_tp4) l->h1->kda.A_log = al ? al + (size_t)r1 * (K31_A_R / K31_HD) : al;
            }
            l->kda.dt_bias = to_f32(m, s + "dt_bias", K31_A_R, &err);
            l->kda.o_norm_w = to_f32(m, s + "o_norm.weight", K31_HD, &err);
            if (is_tp4) {
                k31_layer_h1* h = l->h1;
                h->q = wopt_set(m, s + "q_proj.weight", "@h1", skip_h1, K31_A_R, K31_H, &err);
                h->k = wopt_set(m, s + "k_proj.weight", "@h1", skip_h1, K31_A_R, K31_H, &err);
                h->v = wopt_set(m, s + "v_proj.weight", "@h1", skip_h1, K31_A_R, K31_H, &err);
                h->g = wopt_set(m, s + "g_proj.weight", "@h1", skip_h1, K31_A_R, K31_H, &err);
                h->fb = (const BF16*)need(m, s + "f_b_proj.weight@h1", "BF16", K31_A_R, K31_HD, &err);
                h->b = (const BF16*)need(m, s + "b_proj.weight@h1", "BF16", K31_HEADS_R, K31_H, &err);
                h->o = wopt_set(m, s + "o_proj.weight", "@h1", skip_h1, K31_H, K31_A_R, &err);
                if (m->ne_bits) {
                    exl3_slot_sfx(m, s + "q_proj", "@h1", K31_H, K31_A_R, m->ne_bits, &h->nq[NQ_Q], &err);
                    exl3_slot_sfx(m, s + "k_proj", "@h1", K31_H, K31_A_R, m->ne_bits, &h->nq[NQ_K], &err);
                    exl3_slot_sfx(m, s + "v_proj", "@h1", K31_H, K31_A_R, m->ne_bits, &h->nq[NQ_V], &err);
                    exl3_slot_sfx(m, s + "g_proj", "@h1", K31_H, K31_A_R, m->ne_bits, &h->nq[NQ_G], &err);
                    exl3_slot_sfx(m, s + "o_proj", "@h1", K31_A_R, K31_H, m->ne_bits, &h->nq[NQ_O], &err);
                }
                h->kda.conv_q = to_f32(m, s + "q_conv1d.weight@h1", (int64_t)K31_A_R * 4, &err);
                h->kda.conv_k = to_f32(m, s + "k_conv1d.weight@h1", (int64_t)K31_A_R * 4, &err);
                h->kda.conv_v = to_f32(m, s + "v_conv1d.weight@h1", (int64_t)K31_A_R * 4, &err);
                h->kda.dt_bias = to_f32(m, s + "dt_bias@h1", K31_A_R, &err);
                h->kda.o_norm_w = l->kda.o_norm_w;
            }
        } else {
            l->qa = wopt(m, s + "q_a_proj.weight", K31_QLORA, K31_H, &err);      // (0 when held as P12: K31_BF16_P12)
            l->qa_norm = (const BF16*)need(m, s + "q_a_layernorm.weight", "BF16", K31_QLORA, -1, &err);
            l->qb = wopt(m, s + "q_b_proj.weight", K31_HEADS_R * K31_QHD, K31_QLORA, &err);
            l->kva = wopt(m, s + "kv_a_proj_with_mqa.weight", K31_KVLORA + K31_TAIL, K31_H, &err);
            l->kva_norm = (const BF16*)need(m, s + "kv_a_layernorm.weight", "BF16", K31_KVLORA, -1, &err);
            l->kvb = (const BF16*)need(m, s + "kv_b_proj.weight", "BF16", K31_HEADS_R * 256, K31_KVLORA, &err);
            if (long_ctx) {
                l->ix_wk = (const BF16*)need(m, s + "indexer.wk.weight", "BF16", 128, K31_H, &err);
                l->ix_wp = (const BF16*)need(m, s + "indexer.weights_proj.weight", "BF16", 32, K31_H, &err);
                const std::string wq_key = s + "indexer.wq_b.weight";
                if (dsa_p12.count(wq_key)) {
                    std::unordered_map<std::string, k31_p12_mat>::const_iterator it = m->p12t.find(wq_key);
                    if (it == m->p12t.end() || it->second.n != 4096 || it->second.k != K31_QLORA) {
                        fprintf(stderr, "model: L%d %s P12 missing or unexpected shape\n", L, wq_key.c_str()); err++;
                    } else {
                        l->ix_wq_p12 = it->second;
                        const size_t by = (size_t)4096 * K31_QLORA * 2;
                        if (by > m->p12_max_bytes) m->p12_max_bytes = by;
                    }
                    l->ix_wq = 0;
                } else {
                    l->ix_wq = (const BF16*)need(m, wq_key, "BF16", 4096, K31_QLORA, &err);
                }
                l->ix_kn_w = to_f32(m, s + "indexer.k_norm.weight", 128, &err);
                l->ix_kn_b = to_f32(m, s + "indexer.k_norm.bias", 128, &err);
                l->dsa.wk = l->ix_wk; l->dsa.kn_w = l->ix_kn_w; l->dsa.kn_b = l->ix_kn_b; l->dsa.wg = l->ix_wp; l->dsa.wq = l->ix_wq;
                if (((uintptr_t)l->ix_wk | (uintptr_t)l->ix_wp | (uintptr_t)l->ix_wq) & 15) { fprintf(stderr, "model: L%d indexer weights not 16-byte aligned\n", L); err++; }
            }
            l->mg = wopt(m, s + "g_proj.weight", K31_A_R, K31_H, &err);
            l->mo = wopt(m, s + "o_proj.weight", K31_H, K31_A_R, &err);
            if (m->ne_bits) {
                exl3_slot(m, s + "q_b_proj", K31_QLORA, K31_HEADS_R * K31_QHD, m->ne_bits, &l->nq[NQ_QB], &err);
                exl3_slot(m, s + "g_proj", K31_H, K31_A_R, m->ne_bits, &l->nq[NQ_MG], &err); exl3_slot(m, s + "o_proj", K31_A_R, K31_H, m->ne_bits, &l->nq[NQ_MO], &err);
            }
            if (is_tp4) {
                k31_layer_h1* h = l->h1;
                h->qb = wopt_set(m, s + "q_b_proj.weight", "@h1", skip_h1, K31_HEADS_R * K31_QHD, K31_QLORA, &err);
                h->kvb = (const BF16*)need(m, s + "kv_b_proj.weight@h1", "BF16", K31_HEADS_R * 256, K31_KVLORA, &err);
                h->mg = wopt_set(m, s + "g_proj.weight", "@h1", skip_h1, K31_A_R, K31_H, &err);
                h->mo = wopt_set(m, s + "o_proj.weight", "@h1", skip_h1, K31_H, K31_A_R, &err);
                if (m->ne_bits) {
                    exl3_slot_sfx(m, s + "q_b_proj", "@h1", K31_QLORA, K31_HEADS_R * K31_QHD, m->ne_bits, &h->nq[NQ_QB], &err);
                    exl3_slot_sfx(m, s + "g_proj", "@h1", K31_H, K31_A_R, m->ne_bits, &h->nq[NQ_MG], &err);
                    exl3_slot_sfx(m, s + "o_proj", "@h1", K31_A_R, K31_H, m->ne_bits, &h->nq[NQ_MO], &err);
                }
            }
        }
        if (!l->moe) {
            l->mlp_gate = wopt(m, a + "mlp.gate_proj.weight", 4224, K31_H, &err);
            l->mlp_up = wopt(m, a + "mlp.up_proj.weight", 4224, K31_H, &err);
            l->mlp_down = wopt(m, a + "mlp.down_proj.weight", K31_H, 4224, &err);
            if (m->ne_bits) {
                exl3_slot(m, a + "mlp.gate_proj", K31_H, 4224, m->ne_bits, &l->nq[NQ_DG], &err); exl3_slot(m, a + "mlp.up_proj", K31_H, 4224, m->ne_bits, &l->nq[NQ_DU], &err);
                exl3_slot(m, a + "mlp.down_proj", 4224, K31_H, m->ne_bits, &l->nq[NQ_DD], &err);
            }
            if (is_tp4) {
                k31_layer_h1* h = l->h1;
                h->mlp_gate = wopt_set(m, a + "mlp.gate_proj.weight", "@h1", skip_h1, 4224, K31_H, &err);
                h->mlp_up = wopt_set(m, a + "mlp.up_proj.weight", "@h1", skip_h1, 4224, K31_H, &err);
                h->mlp_down = wopt_set(m, a + "mlp.down_proj.weight", "@h1", skip_h1, K31_H, 4224, &err);
                if (m->ne_bits) {
                    exl3_slot_sfx(m, a + "mlp.gate_proj", "@h1", K31_H, 4224, m->ne_bits, &h->nq[NQ_DG], &err);
                    exl3_slot_sfx(m, a + "mlp.up_proj", "@h1", K31_H, 4224, m->ne_bits, &h->nq[NQ_DU], &err);
                    exl3_slot_sfx(m, a + "mlp.down_proj", "@h1", 4224, K31_H, m->ne_bits, &h->nq[NQ_DD], &err);
                }
            }
            continue;
        }
        std::string mo = a + "block_sparse_moe.";
        l->router_wb = (const BF16*)need(m, mo + "gate.weight", "BF16", 112, K31_H, &err);
        l->router_bias = to_f32(m, mo + "gate.e_score_correction_bias", K31_E, &err);
        l->lat_down = wopt(m, mo + "routed_expert_down_proj.weight", 448, K31_H, &err);
        l->lat_up = wopt(m, mo + "routed_expert_up_proj.weight", 896, K31_D, &err);
        l->lat_norm = (const BF16*)need(m, mo + "routed_expert_norm.weight", "BF16", K31_D, -1, &err);
        l->sh_gate = wopt(m, mo + "shared_experts.gate_proj.weight", 768, K31_H, &err);
        l->sh_up = wopt(m, mo + "shared_experts.up_proj.weight", 768, K31_H, &err);
        l->sh_down = wopt(m, mo + "shared_experts.down_proj.weight", K31_H, 768, &err);
        if (m->ne_bits) {
            exl3_slot(m, mo + "shared_experts.gate_proj", K31_H, 768, m->ne_bits, &l->nq[NQ_SG], &err); exl3_slot(m, mo + "shared_experts.up_proj", K31_H, 768, m->ne_bits, &l->nq[NQ_SU], &err);
            exl3_slot(m, mo + "shared_experts.down_proj", 768, K31_H, m->ne_bits, &l->nq[NQ_SD], &err);
            exl3_slot(m, mo + "routed_expert_up_proj", K31_D, 896, m->ne_bits, &l->nq[NQ_LU], &err);
            if (m->latup_all) for (int t = 0; t < 8; t++) {
                char sfx[16]; snprintf(sfx, sizeof sfx, "@tp%d", t);
                if (!exl3_slot_sfx(m, mo + "routed_expert_up_proj", sfx, K31_D, 896, m->ne_bits, &l->lu_all[t], &err)) {
                    fprintf(stderr, "[rank %d] model: layer %d latent-up slice of rank %d missing in index.latup.json\n", rank, L, t); err++;
                }
            }
            exl3_slot(m, mo + "routed_expert_down_proj", K31_H, m->lat_w_h0[rank], m->ne_bits, &l->nq[NQ_LD], &err);
        }
        if (is_tp4) {
            k31_layer_h1* h = l->h1;
            h->router_wb = (const BF16*)need(m, mo + "gate.weight@h1", "BF16", 112, K31_H, &err);
            h->lat_down = wopt_set(m, mo + "routed_expert_down_proj.weight", "@h1", skip_h1, 448, K31_H, &err);
            h->lat_up = wopt_set(m, mo + "routed_expert_up_proj.weight", "@h1", skip_h1, 896, K31_D, &err);
            h->sh_gate = wopt_set(m, mo + "shared_experts.gate_proj.weight", "@h1", skip_h1, 768, K31_H, &err);
            h->sh_up = wopt_set(m, mo + "shared_experts.up_proj.weight", "@h1", skip_h1, 768, K31_H, &err);
            h->sh_down = wopt_set(m, mo + "shared_experts.down_proj.weight", "@h1", skip_h1, K31_H, 768, &err);
            if (m->ne_bits) {
                exl3_slot_sfx(m, mo + "shared_experts.gate_proj", "@h1", K31_H, 768, m->ne_bits, &h->nq[NQ_SG], &err);
                exl3_slot_sfx(m, mo + "shared_experts.up_proj", "@h1", K31_H, 768, m->ne_bits, &h->nq[NQ_SU], &err);
                exl3_slot_sfx(m, mo + "shared_experts.down_proj", "@h1", 768, K31_H, m->ne_bits, &h->nq[NQ_SD], &err);
                exl3_slot_sfx(m, mo + "routed_expert_up_proj", "@h1", K31_D, 896, m->ne_bits, &h->nq[NQ_LU], &err);
                exl3_slot_sfx(m, mo + "routed_expert_down_proj", "@h1", K31_H, m->lat_w_h1[rank], m->ne_bits, &h->nq[NQ_LD], &err);
            }
        }
        if (is_tp4 && tp4_native[L]) {
            if (tp4_load_native_layer(m, L, tp4_dir, rank, tp4_dyn_cap, tp4_stage_cap, tp4_max_M, tp4_hot_K, tp4_modmap)) err++;
            continue;
        }
        if (m->latup_all == 2) for (int t = 0; t < 8; t++) {      // BF16 latent-up slices of all ranks (rank order = output columns 896 t ..)
            if (m->ne_p12) { l->lu_bf[t] = 0; continue; }      // held as P12: l->lu_p12[t], set after this loop
            if (t == rank) { l->lu_bf[t] = l->lat_up; continue; }
            char sfx[16]; snprintf(sfx, sizeof sfx, "@tp%d", t);
            l->lu_bf[t] = (const BF16*)need(m, mo + "routed_expert_up_proj.weight" + sfx, "BF16", 896, K31_D, &err);
            if (!l->lu_bf[t]) fprintf(stderr, "[rank %d] model: layer %d BF16 latent-up slice of rank %d missing in index.latup.bf16.json\n", rank, L, t);
        }
        if (s8_cache) continue;
        l->experts = (k31_exl3_mat*)calloc((size_t)K31_E * 3, sizeof(k31_exl3_mat));
        const char* wn[3] = { "w1", "w2", "w3" };
        const int mx_layer = mxl.count(L) > 0;         // MXFP4 experts (K31_XMX): l->experts stays empty (no EXL3 matrices)
        // K31_XMIX: a layer with both forms. This rank's experts of each form (the PEX ones are not here):
        // both -> one table of both forms, K31_MOE_FMT_MIX (one call: k31_moe_layer_init_mix; K31_XMIX_TWO=1: the first
        // version, moe_dev EXL3 + moe_mx MXFP4 and two calls, l->mixed); MXFP4 only -> moe_dev MXFP4; EXL3 only -> EXL3
        const int mix_layer = mixl.count(L) > 0;
        int n_mx = 0, n_x3 = 0;
        l->mixed = 0; l->mix_d = 0; memset(&l->moe_mx, 0, sizeof l->moe_mx);
        if (mix_layer) for (int e = 0; e < K31_E; e++) if (!(pdrop_on && pdrop.owner[L][e] >= 0)) { if (xmix[L][e]) n_mx++; else n_x3++; }
        if (mix_layer && !n_mx && !n_x3) { fprintf(stderr, "model: L%d (K31_XMIX): no expert on this rank\n", L); err++; }
        static int xmix_two = -1; if (xmix_two < 0) xmix_two = getenv("K31_XMIX_TWO") && atoi(getenv("K31_XMIX_TWO")) > 0;
        const int mix_one = mix_layer && n_mx && n_x3 && !xmix_two;          // one table of both forms
        std::vector<const uint8_t*> blobs((size_t)K31_E * 3, (const uint8_t*)0);
        if (mx_layer || (mix_layer && n_mx)) {
            for (int e = 0; e < K31_E; e++) {
                if (pdrop_on && pdrop.owner[L][e] >= 0) continue;      // PEX expert: absent here
                if (mix_layer && !xmix[L][e]) continue;                 // (K31_XMIX) an EXL3 expert: in the other table
                for (int w = 0; w < 3; w++) {
                    char eb[160]; snprintf(eb, sizeof eb, "%sexperts.%d.%s.mx4", mo.c_str(), e, wn[w]);
                    const k31_tref* tr = tget(m, eb);
                    if (!tr) { err++; continue; }
                    if (tr->dtype != "U8" || tr->shape.size() != 1 || tr->shape[0] != (int64_t)K31_MX4_SLICE_BYTES || ((uintptr_t)tr->p & 15)) {
                        fprintf(stderr, "model: %s: want U8 [%d], 16-byte aligned\n", eb, K31_MX4_SLICE_BYTES); err++; continue;
                    }
                    blobs[(size_t)e * 3 + w] = (const uint8_t*)tr->p;
                }
            }
            k31_moe_layer* mt = mix_layer && n_x3 ? &l->moe_mx : &l->moe_dev;
            if (!err && !mix_one && k31_moe_layer_init_mx4(mt, &blobs[0], K31_E, K31_D, K31_I_R)) { fprintf(stderr, "model: L%d moe_layer_init_mx4 failed\n", L); err++; }
        }
        for (int e = 0; e < K31_E && !mx_layer && !(mix_layer && !n_x3); e++) {
            for (int w = 0; w < 3; w++) {
                char eb[160]; snprintf(eb, sizeof eb, "%sexperts.%d.%s.", mo.c_str(), e, wn[w]);
                std::string ep = eb;
                if (pdrop_on && pdrop.owner[L][e] >= 0) continue;      // PEX expert: absent here (zero entry)
                if (mix_layer && xmix[L][e]) continue;                  // (K31_XMIX) an MXFP4 expert: absent from the EXL3 table
                const k31_tref* tr = tget(m, ep + "trellis");
                if (!tr || tr->shape.size() != 3) { err++; continue; }
                k31_exl3_mat* x = &l->experts[e * 3 + w];
                x->trellis = (const int16_t*)tr->p;
                x->suh = (const __half*)need(m, ep + "suh", "F16", tr->shape[0] * 16, -1, &err);
                x->svh = (const __half*)need(m, ep + "svh", "F16", tr->shape[1] * 16, -1, &err);
                x->k = (int)tr->shape[0] * 16; x->n = (int)tr->shape[1] * 16; x->K = (int)tr->shape[2] / 16; x->mcg = 1;
                int want_k = w == 1 ? K31_I_R : K31_D, want_n = w == 1 ? K31_D : K31_I_R;
                // K 2 (the checkpoint), 3 (K31_X3) or 4 (K31_X4); one K a layer (k31_moe_layer_init checks)
                if (x->k != want_k || x->n != want_n || x->K < 2 || x->K > 4) { fprintf(stderr, "model: L%d e%d %s shape %dx%d K%d\n", L, e, wn[w], x->k, x->n, x->K); err++; }
            }
        }
        if (mix_one) {
            if (!err && k31_moe_layer_init_mix(&l->moe_dev, l->experts, &blobs[0], K31_E, K31_D, K31_I_R)) { fprintf(stderr, "model: L%d moe_layer_init_mix failed\n", L); err++; }
            if (!err) m->n_mix1++;
        } else if (!mx_layer && !(mix_layer && !n_x3) && !err && k31_moe_layer_init(&l->moe_dev, l->experts, K31_E)) { fprintf(stderr, "model: L%d moe_layer_init failed\n", L); err++; }
        if (mix_layer && n_mx && n_x3 && !mix_one && !err) {      // (K31_XMIX_TWO) both tables on this rank: the form of every expert to the device
            if (cudaMalloc((void**)&l->mix_d, K31_E) != cudaSuccess || cudaMemcpy(l->mix_d, xmix[L], K31_E, cudaMemcpyHostToDevice) != cudaSuccess) {
                fprintf(stderr, "model: L%d K31_XMIX table failed\n", L); err++;
            } else { l->mixed = 1; m->n_mixed++; }
        }
        // fp16 pair plane for the prefill (decode / verify ignore it): default on  (KL-checked), K31_MOE_PLANE16=0 = fp32
        { const char* p16 = getenv("K31_MOE_PLANE16"); l->moe_dev.plane16 = !(p16 && !strcmp(p16, "0")); }
        // int8 pair plane: default
        // K31_MOE_PLANE8=0 = the fp16 plane (K31_MOE_PLANE16=0: fp32)
        { const char* p8 = getenv("K31_MOE_PLANE8"); if (l->moe_dev.plane16 && !(p8 && !strcmp(p8, "0"))) l->moe_dev.plane16 = 2; }
        if (l->mixed) l->moe_mx.plane16 = l->moe_dev.plane16;
        if (is_tp4) {
            // Fallback dual-half TP8 EXL3 experts for half 1 (when layer L has no native TP4 .gtcq cache)
            k31_layer_h1* h = l->h1;
            h->experts = (k31_exl3_mat*)calloc((size_t)K31_E * 3, sizeof(k31_exl3_mat));
            for (int e = 0; e < K31_E; e++) {
                for (int w = 0; w < 3; w++) {
                    char eb[160]; snprintf(eb, sizeof eb, "%sexperts.%d.%s.", mo.c_str(), e, wn[w]);
                    std::string ep = eb;
                    const k31_tref* tr = tget(m, ep + "trellis@h1");
                    if (!tr || tr->shape.size() != 3) { err++; continue; }
                    k31_exl3_mat* x = &h->experts[e * 3 + w];
                    x->trellis = (const int16_t*)tr->p;
                    x->suh = (const __half*)need(m, ep + "suh@h1", "F16", tr->shape[0] * 16, -1, &err);
                    x->svh = (const __half*)need(m, ep + "svh@h1", "F16", tr->shape[1] * 16, -1, &err);
                    x->k = (int)tr->shape[0] * 16; x->n = (int)tr->shape[1] * 16; x->K = (int)tr->shape[2] / 16; x->mcg = 1;
                    int want_k = w == 1 ? K31_I_R : K31_D, want_n = w == 1 ? K31_D : K31_I_R;
                    if (x->k != want_k || x->n != want_n || x->K < 2 || x->K > 4) { fprintf(stderr, "model: L%d e%d %s @h1 shape %dx%d K%d\n", L, e, wn[w], x->k, x->n, x->K); err++; }
                }
            }
            if (!err && k31_moe_layer_init(&h->moe_dev, h->experts, K31_E)) { fprintf(stderr, "model: L%d h1 moe_layer_init failed\n", L); err++; }
            h->moe_dev.plane16 = l->moe_dev.plane16;
        }
    }
    if (m->ne_bits) {
        int nq = 0; for (int L = 0; L < K31_LAYERS; L++) for (int i = 0; i < NQ_N; i++) nq += m->L[L].nq[i].trellis != 0;
        fprintf(stderr, "[rank %d] model: %d non-expert matrices in EXL3-%d (latent down %d rows on this rank)%s\n", rank, nq, m->ne_bits, m->lat_w[rank], m->head_bits ? ", head EXL3-6" : "");
        if (nq != 69 * 5 + 24 * 3 + 92 * 5 + 3) { fprintf(stderr, "model: expected %d EXL3 non-expert matrices\n", 69 * 5 + 24 * 3 + 92 * 5 + 3); err++; }
    }
    if (m->latup_all == 2)
        fprintf(stderr, "[rank %d] model: BF16 latent-up slices of all 8 ranks (index.latup.bf16.json): sequence-parallel prefill with BF16 non-experts\n", rank);
    int n_aux = 0, n_ml = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        k31_layer* l = &m->L[L];
        if (l->mla) { l->mla_lin_ok = !(((uintptr_t)l->qa | (uintptr_t)l->kva | (uintptr_t)l->qa_norm) & 15); n_ml += l->mla_lin_ok; }
        else {
            l->aux_ok = !(((uintptr_t)l->fa | (uintptr_t)l->b | (uintptr_t)l->fb) & 15); n_aux += l->aux_ok;
            if (is_tp4) l->h1->aux_ok = !(((uintptr_t)l->fa | (uintptr_t)l->h1->b | (uintptr_t)l->h1->fb) & 15);
        }
    }
    fprintf(stderr, "[rank %d] model: own BF16 linears usable on %d / 69 KDA and %d / 24 MLA layers (16-byte aligned weights)\n", rank, n_aux, n_ml);
    if (xmix_on) fprintf(stderr, "[rank %d] model: K31_XMIX: %d layers with both forms on this rank in one table (K31_MOE_FMT_MIX), %d as two tables (K31_XMIX_TWO)\n", rank, m->n_mix1, m->n_mixed);
    if (m->p12_on) {      // (K31_NE_P12, K31_BF16_P12) the packed matrices into their slots; their BF16 pointers are 0 (skipped at load)
        size_t np = 0;
        for (int L = 0; L < K31_LAYERS; L++) {
            k31_layer* l = &m->L[L];
            char lb[128]; snprintf(lb, sizeof lb, "%smodel.layers.%d.", PFX, L);
            const std::string a = lb, s = a + "self_attn.", mo = a + "block_sparse_moe.";
            struct { int slot; std::string key; int n, k; } S[15] = {
                {l->mla ? NQ_QA : -1, s + "q_a_proj.weight", K31_QLORA, K31_H}, {l->mla ? NQ_KVA : -1, s + "kv_a_proj_with_mqa.weight", K31_KVLORA + K31_TAIL, K31_H},
                {l->mla ? -1 : NQ_Q, s + "q_proj.weight", K31_A_R, K31_H}, {l->mla ? -1 : NQ_K, s + "k_proj.weight", K31_A_R, K31_H},
                {l->mla ? -1 : NQ_V, s + "v_proj.weight", K31_A_R, K31_H}, {l->mla ? NQ_MG : NQ_G, s + "g_proj.weight", K31_A_R, K31_H},
                {l->mla ? NQ_MO : NQ_O, s + "o_proj.weight", K31_H, K31_A_R}, {l->mla ? NQ_QB : -1, s + "q_b_proj.weight", K31_HEADS_R * K31_QHD, K31_QLORA},
                {l->moe ? -1 : NQ_DG, a + "mlp.gate_proj.weight", 4224, K31_H}, {l->moe ? -1 : NQ_DU, a + "mlp.up_proj.weight", 4224, K31_H},
                {l->moe ? NQ_LD : -1, mo + "routed_expert_down_proj.weight", 448, K31_H}, {l->moe ? NQ_LU : -1, mo + "routed_expert_up_proj.weight", 896, K31_D},
                {l->moe ? NQ_SG : -1, mo + "shared_experts.gate_proj.weight", 768, K31_H}, {l->moe ? NQ_SU : -1, mo + "shared_experts.up_proj.weight", 768, K31_H},
                {l->moe ? NQ_SD : -1, mo + "shared_experts.down_proj.weight", K31_H, 768}};
            for (int i = 0; i < 15; i++) {
                if (S[i].slot < 0) continue;
                std::unordered_map<std::string, k31_p12_mat>::const_iterator it = m->p12t.find(S[i].key);
                if (it == m->p12t.end()) continue;      // (a slot left without weights is reported below)
                if (it->second.n != S[i].n || it->second.k != S[i].k) {
                    fprintf(stderr, "model: %s is [%d,%d], want [%d,%d]\n", S[i].key.c_str(), it->second.n, it->second.k, S[i].n, S[i].k); err++; continue;
                }
                l->p12[S[i].slot] = it->second; np++;
                const size_t by = (size_t)S[i].n * S[i].k * 2;
                if (by > m->p12_max_bytes) m->p12_max_bytes = by;
            }
            if (m->ne_p12 && l->moe && m->latup_all == 2) for (int t = 0; t < 8; t++) {      // the latent-up slices of all ranks
                if (t == rank) { l->lu_p12[t] = l->p12[NQ_LU]; continue; }
                char sfx[16]; snprintf(sfx, sizeof sfx, "@tp%d", t);
                std::unordered_map<std::string, k31_p12_mat>::const_iterator it = m->p12t.find(mo + "routed_expert_up_proj.weight" + sfx);
                if (it == m->p12t.end() || it->second.n != 896 || it->second.k != K31_D) {
                    fprintf(stderr, "[rank %d] model: layer %d P12 latent-up slice of rank %d missing (index.latup.bf16.json)\n", rank, L, t); err++; continue;
                }
                l->lu_p12[t] = it->second; np++;
            }
            if (m->ne_p12 && l->moe && m->latup_all == 2 && !l->lu_p12[rank].data) { fprintf(stderr, "[rank %d] model: layer %d own latent up not held as P12\n", rank, L); err++; }
        }
        {   // the head
            std::unordered_map<std::string, k31_p12_mat>::const_iterator it = m->p12t.find(P + "lm_head.weight");
            if (it != m->p12t.end()) {
                if (it->second.n != K31_VOCAB_R || it->second.k != K31_H) { fprintf(stderr, "model: lm_head packed as [%d,%d]\n", it->second.n, it->second.k); err++; }
                else { m->head_p12 = it->second; np++; }
            }
        }
        for (int L = 0; L < K31_LAYERS; L++) {      // an MLA layer has both of q_a / kv_a in one form (the fused BF16 launch takes both)
            const k31_layer* l = &m->L[L];
            if (l->mla && ((l->p12[NQ_QA].data != 0) != (l->p12[NQ_KVA].data != 0) || (!l->p12[NQ_QA].data && (!l->qa || !l->kva)))) {
                fprintf(stderr, "model: L%d q_a / kv_a: neither BF16 nor both P12\n", L); err++;
            }
        }
        fprintf(stderr, "[rank %d] model: %zu matrices in the lossless 12-bit form (K31_NE_P12 %d, K31_BF16_P12 %d): decode reads them with k31_p12_linear\n",
                rank, np, m->ne_p12, m->bf16_p12);
    }
    for (int L = 0; L < K31_LAYERS; L++) {
        k31_layer* l = &m->L[L];
        const BF16* w[NQ_N]; memset(w, 0, sizeof w);
        int used[NQ_N]; memset(used, 0, sizeof used);
        if (l->mla) { w[NQ_QB] = l->qb; w[NQ_MG] = l->mg; w[NQ_MO] = l->mo; used[NQ_QB] = used[NQ_MG] = used[NQ_MO] = 1; }
        else { w[NQ_Q] = l->q; w[NQ_K] = l->k; w[NQ_V] = l->v; w[NQ_G] = l->g; w[NQ_O] = l->o; for (int i = NQ_Q; i <= NQ_O; i++) used[i] = 1; }
        if (l->moe) { w[NQ_SG] = l->sh_gate; w[NQ_SU] = l->sh_up; w[NQ_SD] = l->sh_down; w[NQ_LU] = l->lat_up; w[NQ_LD] = l->lat_down; for (int i = NQ_SG; i <= NQ_LU; i++) used[i] = 1; used[NQ_LD] = 1; }
        else { w[NQ_DG] = l->mlp_gate; w[NQ_DU] = l->mlp_up; w[NQ_DD] = l->mlp_down; for (int i = NQ_DG; i <= NQ_DD; i++) used[i] = 1; }
        for (int i = 0; i < NQ_N; i++)
            if (used[i] && !w[i] && !l->nq[i].trellis && !l->p12[i].data) { fprintf(stderr, "model: L%d matrix slot %d has neither BF16 nor EXL3 weights\n", L, i); err++; }
    }
    if (!m->head && !m->head_q.trellis && !m->head_p12.data) { fprintf(stderr, "model: no head weights\n"); err++; }
    if (!err && s8_cache) {
        if (s8_tier_model_load(m, s8_cache) != K31_OK) err++;
    }
    cudaDeviceSynchronize();
    if (err) { fprintf(stderr, "[rank %d] model: %d errors\n", rank, err); return -1; }
    if (build_weff_hl(m)) { fprintf(stderr, "[rank %d] model: attn_res weight matrix failed\n", rank); return -1; }
    if (arq_model_init(m, rank)) { fprintf(stderr, "[rank %d] model: ARQ init failed\n", rank); return -1; }
    fprintf(stderr, "[rank %d] model ready in %.0f s\n", rank, now_s() - t0);
    return 0;
}
