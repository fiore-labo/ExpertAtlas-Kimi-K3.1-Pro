// pex.cu: PEX (pendant expert nodes): map and slice loading, the split / pack / add kernels, the PEX node's
// compute, and the engine side (split the routing, send the requests, add the PEX outputs). See host/pex.h.
#include "pex.h"
#include "st.h"
#include "cores.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>
#include <sys/resource.h>
#include <mutex>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#define K31_PEXLINK 1          // host/pexlink.h is part of the tree
#include "pexlink.h"
#include "roce.h"
#include "comm.h"
#include "bits.h"              // the 3 / 4 bit exchange (pex_eng_bits_req, pex_node_bits)
#include "livemix.h"           // real-time async EXL3-3 <-> MXFP4 live swapper

#define PEX_CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "pex: %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

// ------------------------------------------------------------------------------------------------------------ map
int pex_map_load(const char* path, k31_pex_map* m) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "pex: cannot open map %s\n", path); return -1; }
    char mg[8]; int ok = fread(mg, 1, 8, f) == 8 && !memcmp(mg, "PEXMAP1", 8);
    memset(m, 0, sizeof *m);
    ok = ok && fread(&m->n_pex, 4, 1, f) == 1 && m->n_pex >= 1 && m->n_pex <= K31_PEX_MAX;
    ok = ok && fread(m->home, 4, (size_t)m->n_pex, f) == (size_t)m->n_pex;
    ok = ok && fread(m->owner, 1, sizeof m->owner, f) == sizeof m->owner;
    fclose(f);
    for (int p = 0; ok && p < m->n_pex; p++) ok = m->home[p] >= 0 && m->home[p] < K31_TP;
    for (int L = 0; ok && L < K31_LAYERS; L++) for (int e = 0; e < K31_E; e++) if (m->owner[L][e] >= m->n_pex || m->owner[L][e] < -1) ok = 0;
    if (!ok) fprintf(stderr, "pex: bad map %s\n", path);
    return ok ? 0 : -1;
}

// ------------------------------------------------------------------------------------------------------- slices
static void pex_arq_cache_free(k31_pex_arq_cache* C);
void pex_tables_free(k31_pex_tables* T) {
    if (T->livemix) { livemix_pex_free(T); T->livemix = 0; }
    if (T->arq_cache) { pex_arq_cache_free(T->arq_cache); T->arq_cache = 0; }
    for (int L = 0; L < K31_LAYERS; L++) {
        for (int s = 0; s < 8; s++) {
            if (T->t[L][s].experts) cudaFree((void*)T->t[L][s].experts);
            if (T->buf[L][s]) cudaFree(T->buf[L][s]);
        }
        if (T->w[L].experts) cudaFree((void*)T->w[L].experts);
        if (T->wbuf[L]) cudaFree(T->wbuf[L]);
        for (int s = 0; s < 8; s++) {      // (K31_XMIX) the MXFP4 tables of mixed layers
            if (T->t2[L][s].experts) cudaFree((void*)T->t2[L][s].experts);
            if (T->buf2[L][s]) cudaFree(T->buf2[L][s]);
            if (T->buf3[L][s]) cudaFree(T->buf3[L][s]);      // a placement's
            if (T->buf4[L][s]) cudaFree(T->buf4[L][s]);
            if (T->arq_gu_d1[L][s])  cudaFree(T->arq_gu_d1[L][s]);
            if (T->arq_gu_d1s[L][s]) cudaFree(T->arq_gu_d1s[L][s]);
            if (T->arq_dn_d1[L][s])  cudaFree(T->arq_dn_d1[L][s]);
            if (T->arq_dn_d1s[L][s]) cudaFree(T->arq_dn_d1s[L][s]);
            for (int j = 0; j < 3; j++) if (T->arq_rtab[L][s][j]) cudaFree(T->arq_rtab[L][s][j]);
        }
        if (T->mx_d[L]) cudaFree(T->mx_d[L]);
    }
    memset(T, 0, sizeof *T);
}

// whole experts from the 8 TP slices. Slice r of an expert: w1 / w3 = output columns [384 r, 384 r + 384) (trellis
// [224][24][16K], svh [384], suh [3584] the same in every slice), w2 = input rows [384 r, ..) (trellis [24][224][16K],
// suh [384], svh [3584] the same). Whole: w1 / w3 trellis [224][192][16K] (column blocks side by side), svh [3072];
// w2 trellis [192][224][16K] (row blocks one after the other), suh [3072].
int pex_tables_whole(k31_pex_tables* T, const k31_pex_map* map, int p) {
    if (T->n_mixed || T->n_mix1) { fprintf(stderr, "pex: whole experts are not built with K31_XMIX (mixed layers): use the slices (K31_PEX_WHOLE=0)\n"); return -1; }
    if (T->n_arq) { fprintf(stderr, "pex: whole experts are not built with ARQ residuals: use the slices (K31_PEX_WHOLE=0)\n"); return -1; }
    for (int L = 1; L < K31_LAYERS; L++) if (T->have[L] && T->t[L][0].fmt == K31_MOE_FMT_MX4) {
        fprintf(stderr, "pex: whole experts are not built for MXFP4 layers (L%d): use the slices (K31_PEX_WHOLE=0)\n", L); return -1;
    }
    std::vector<k31_moe_expert> h(K31_E), sl(K31_E);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!T->have[L]) continue;
        const int K = T->t[L][0].K, kt = K31_D / 16, it_r = K31_I_R / 16, it = K31_I / 16;
        const size_t tile = (size_t)16 * K * 2;                       // bytes of one 16 x 16 tile's trellis
        const size_t tr13 = (size_t)kt * it * tile, tr2 = tr13;       // whole trellis bytes (w1 / w3, w2)
        const size_t per = 2 * tr13 + tr2 + 2 * (K31_D * 2) + 2 * (K31_I * 2) + K31_D * 2 + K31_I * 2 + 64;
        int ne = 0; for (int e = 0; e < K31_E; e++) ne += map->owner[L][e] == p;
        uint8_t* b = 0;
        PEX_CU(cudaMalloc((void**)&b, per * ne));
        T->wbuf[L] = b; T->bytes += per * ne;
        std::vector<std::vector<k31_moe_expert> > S(8, std::vector<k31_moe_expert>(K31_E));
        for (int r = 0; r < 8; r++) PEX_CU(cudaMemcpy(S[r].data(), T->t[L][r].experts, K31_E * sizeof(k31_moe_expert), cudaMemcpyDeviceToHost));
        memset(h.data(), 0, h.size() * sizeof h[0]);
        size_t o = 0;
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p) continue;
            uint8_t* x = b + o; o += per;
            for (int j = 0; j < 2; j++) {        // w1, w3: trellis column blocks, svh concatenated, suh of slice 0
                uint8_t* tr = x; x += tr13;
                for (int r = 0; r < 8; r++)
                    PEX_CU(cudaMemcpy2D(tr + (size_t)r * it_r * tile, (size_t)it * tile, S[r][e].tr[j], (size_t)it_r * tile, (size_t)it_r * tile, kt, cudaMemcpyDeviceToDevice));
                uint8_t* sv = x; x += K31_I * 2;
                for (int r = 0; r < 8; r++) PEX_CU(cudaMemcpy(sv + (size_t)r * K31_I_R * 2, S[r][e].svh[j], K31_I_R * 2, cudaMemcpyDeviceToDevice));
                uint8_t* su = x; x += K31_D * 2;
                PEX_CU(cudaMemcpy(su, S[0][e].suh[j], K31_D * 2, cudaMemcpyDeviceToDevice));
                h[e].tr[j] = (const int16_t*)tr; h[e].svh[j] = (const __half*)sv; h[e].suh[j] = (const __half*)su;
            }
            {                                     // w2: trellis row blocks, suh concatenated, svh of slice 0
                uint8_t* tr = x; x += tr2;
                for (int r = 0; r < 8; r++) PEX_CU(cudaMemcpy(tr + (size_t)r * it_r * kt * tile, S[r][e].tr[2], (size_t)it_r * kt * tile, cudaMemcpyDeviceToDevice));
                uint8_t* su = x; x += K31_I * 2;
                for (int r = 0; r < 8; r++) PEX_CU(cudaMemcpy(su + (size_t)r * K31_I_R * 2, S[r][e].suh[2], K31_I_R * 2, cudaMemcpyDeviceToDevice));
                uint8_t* sv = x; x += K31_D * 2;
                PEX_CU(cudaMemcpy(sv, S[0][e].svh[2], K31_D * 2, cudaMemcpyDeviceToDevice));
                h[e].tr[2] = (const int16_t*)tr; h[e].suh[2] = (const __half*)su; h[e].svh[2] = (const __half*)sv;
            }
            // the shared vectors must agree across the slices (one expert a layer is checked on the host)
            if (o == per) {
                std::vector<uint16_t> a(K31_D), c(K31_D);
                for (int r = 1; r < 8; r++) {
                    PEX_CU(cudaMemcpy(a.data(), S[0][e].suh[0], K31_D * 2, cudaMemcpyDeviceToHost));
                    PEX_CU(cudaMemcpy(c.data(), S[r][e].suh[0], K31_D * 2, cudaMemcpyDeviceToHost));
                    if (memcmp(a.data(), c.data(), K31_D * 2)) { fprintf(stderr, "pex: L%d e%d w1 suh differs in slice %d\n", L, e, r); return -1; }
                    PEX_CU(cudaMemcpy(a.data(), S[0][e].svh[2], K31_D * 2, cudaMemcpyDeviceToHost));
                    PEX_CU(cudaMemcpy(c.data(), S[r][e].svh[2], K31_D * 2, cudaMemcpyDeviceToHost));
                    if (memcmp(a.data(), c.data(), K31_D * 2)) { fprintf(stderr, "pex: L%d e%d w2 svh differs in slice %d\n", L, e, r); return -1; }
                }
            }
        }
        k31_moe_expert* dtab = 0;
        PEX_CU(cudaMalloc((void**)&dtab, h.size() * sizeof h[0]));
        PEX_CU(cudaMemcpy(dtab, h.data(), h.size() * sizeof h[0], cudaMemcpyHostToDevice));
        k31_moe_layer* w = &T->w[L];
        memset(w, 0, sizeof *w);
        w->experts = dtab; w->n_experts = K31_E; w->d = K31_D; w->i = K31_I; w->K = K; w->skip = 1;
    }
    T->whole = 1;
    return 0;
}

// DIR/p<p>/L??.<k><i>.safetensors, else the same under K31_PEX_DIR2
// (a mixed start, K31_XMIX: the EXL3-3 part's pex/ at DIR, the MXFP4 part's at DIR2, no farm of links); DIR's path when
// neither has the file (the messages name it)
static const char* pex_dir2() { const char* d = getenv("K31_PEX_DIR2"); return d && *d ? d : 0; }
static void pex_fpath(char* path, size_t n, const char* dir, int p, int L, char k, int i) {
    snprintf(path, n, "%s/p%d/L%02d.%c%d.safetensors", dir, p, L, k, i);
    const char* d2 = pex_dir2();      // read each time (tests change it between loads)
    if (!d2 || !access(path, R_OK)) return;
    char alt[512]; snprintf(alt, sizeof alt, "%s/p%d/L%02d.%c%d.safetensors", d2, p, L, k, i);
    if (!access(alt, R_OK)) snprintf(path, n, "%s", alt);
}
// a placement: K31_PEX_DIR3/p<p>/L??.s<t> (the EXL3 slice t of the experts this
// node gets from the TP against the parts' map) and L??.q<t> (their MXFP4 slice t, "...mx4@tp<t>"), beside the parts' files.
// With it every owned layer is read key by key from both (pex_layer_load_mixed); 0 = there
static const char* pex_dir3() { const char* d = getenv("K31_PEX_DIR3"); return d && *d ? d : 0; }
static int pex_fpath3(char* path, size_t n, int p, int L, char k, int i) {
    const char* d3 = pex_dir3();
    if (!d3) return -1;
    snprintf(path, n, "%s/p%d/L%02d.%c%d.safetensors", d3, p, L, k, i);
    return access(path, R_OK) ? -1 : 0;
}

// a layer of an MXFP4 pack (tools/mx4_pack.py): DIR/p<p>/L??.q<Q>.safetensors, one file a source Q = 0..7
// (the EP8 pieces the experts were cut from; a source without experts of this node has no file), tensors
// "...experts.E.w1|w2|w3.mx4@tp<s>" = TP rank s's MX4T slice of expert E. Every owned expert must be there once.
static int pex_layer_load_mx4(k31_pex_tables* T, const char* dir, int p, const k31_pex_map* map, int L, void* pin, size_t PIN) {
    const char* wn[3] = {"w1", "w2", "w3"};          // host/model.cpp's order (k31_moe_layer_init_mx4)
    std::vector<std::vector<const uint8_t*> > blobs(8, std::vector<const uint8_t*>((size_t)K31_E * 3, (const uint8_t*)0));
    int nfile = 0;
    for (int q = 0; q < 8; q++) {
        char path[512]; pex_fpath(path, sizeof path, dir, p, L, 'q', q);
        if (access(path, R_OK)) continue;
        st_file f;
        if (st_open(path, &f)) { fprintf(stderr, "pex: cannot open %s\n", path); return -1; }
        if (cudaMalloc(&T->buf[L][q], (size_t)f.data_bytes) != cudaSuccess ||
            st_load_data(&f, T->buf[L][q], pin, PIN)) { fprintf(stderr, "pex: cannot load %s\n", path); return -1; }
        T->bytes += (size_t)f.data_bytes; nfile++;
        const uint8_t* b = (const uint8_t*)T->buf[L][q];
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p) continue;
            for (int j = 0; j < 3; j++) for (int s = 0; s < 8; s++) {
                char kb[200]; snprintf(kb, sizeof kb, "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s.mx4@tp%d", L, e, wn[j], s);
                auto t = f.tensors.find(kb);
                if (t == f.tensors.end()) continue;
                if (t->second.dtype != "U8" || t->second.end - t->second.begin != (int64_t)K31_MX4_SLICE_BYTES || (t->second.begin & 15) || blobs[s][(size_t)e * 3 + j]) {
                    fprintf(stderr, "pex: %s: %s unexpected (dtype, size, alignment or a second copy)\n", path, kb); return -1;
                }
                blobs[s][(size_t)e * 3 + j] = b + t->second.begin;
            }
        }
    }
    if (!nfile) { fprintf(stderr, "pex: %s/p%d: layer %d has neither L%02d.s0.safetensors (EXL3) nor L%02d.q<Q>.safetensors (MXFP4)\n", dir, p, L, L, L); return -1; }
    for (int s = 0; s < 8; s++) {
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p) continue;
            for (int j = 0; j < 3; j++) if (!blobs[s][(size_t)e * 3 + j]) { fprintf(stderr, "pex: %s/p%d: L%d expert %d %s slice %d missing\n", dir, p, L, e, wn[j], s); return -1; }
        }
        k31_moe_layer* t = &T->t[L][s];
        if (k31_moe_layer_init_mx4(t, &blobs[s][0], K31_E, K31_D, K31_I_R)) { fprintf(stderr, "pex: L%d slice %d: MXFP4 table failed\n", L, s); return -1; }
        t->skip = 1;                                   // non-owned experts are absent: their slots come as -1
        { const char* p16 = getenv("K31_MOE_PLANE16"); t->plane16 = !(p16 && !strcmp(p16, "0"));
          const char* p8 = getenv("K31_MOE_PLANE8"); if (t->plane16 && !(p8 && !strcmp(p8, "0"))) t->plane16 = 2; }
    }
    return 0;
}

// only the tensors `keys` of a file into one device buffer *buf (byte runs merged; each run at its
// offset mod 256, so a tensor keeps the file's alignment); (*ptr)[key] = its device address; *bytes += the buffer size
static int pex_load_keys(const st_file& f, const std::vector<std::string>& keys, void** buf, std::unordered_map<std::string, const uint8_t*>* ptr,
                         void* pin, size_t PIN, size_t* bytes) {
    struct run { int64_t fb, fe, doff; };
    std::vector<std::pair<int64_t, int64_t> > rg;
    for (size_t i = 0; i < keys.size(); i++) {
        auto t = f.tensors.find(keys[i]);
        if (t == f.tensors.end()) { fprintf(stderr, "pex: %s: %s missing\n", f.path.c_str(), keys[i].c_str()); return -1; }
        rg.push_back(std::make_pair(t->second.begin, t->second.end));
    }
    std::sort(rg.begin(), rg.end());
    std::vector<run> runs;
    for (size_t i = 0; i < rg.size(); i++) {
        if (!runs.empty() && rg[i].first <= runs.back().fe) { if (rg[i].second > runs.back().fe) runs.back().fe = rg[i].second; continue; }
        run r = {rg[i].first, rg[i].second, 0}; runs.push_back(r);
    }
    int64_t total = 0;
    for (size_t i = 0; i < runs.size(); i++) { runs[i].doff = ((total + 255) & ~(int64_t)255) + (runs[i].fb & 255); total = runs[i].doff + (runs[i].fe - runs[i].fb); }
    if (cudaMalloc(buf, (size_t)total + 256) != cudaSuccess) { fprintf(stderr, "pex: %s: cudaMalloc %lld failed\n", f.path.c_str(), (long long)total); return -1; }
    for (size_t i = 0; i < runs.size(); i++)
        if (st_load_range(&f, runs[i].fb, runs[i].fe, (char*)*buf + runs[i].doff, pin, PIN)) { fprintf(stderr, "pex: cannot load %s\n", f.path.c_str()); return -1; }
    *bytes += (size_t)total;
    for (size_t i = 0; i < keys.size(); i++) {
        const int64_t b = f.tensors.find(keys[i])->second.begin;
        size_t ri = 0; while (ri + 1 < runs.size() && runs[ri + 1].fb <= b) ri++;
        (*ptr)[keys[i]] = (const uint8_t*)*buf + runs[ri].doff + (b - runs[ri].fb);
    }
    return 0;
}
static void pex_planes(k31_moe_layer* t) {      // prefill pair plane as on the TP ranks (host/model.cpp)
    const char* p16 = getenv("K31_MOE_PLANE16"); t->plane16 = !(p16 && !strcmp(p16, "0"));
    const char* p8 = getenv("K31_MOE_PLANE8"); if (t->plane16 && !(p8 && !strcmp(p8, "0"))) t->plane16 = 2;
}
// a layer whose owned experts come in both forms (mix [896], 1 = MXFP4): T->t[L] = the EXL3 ones
// from the slice files L??.s<s> (only their tensors), T->t2[L] = the MXFP4 ones from the source files L??.q<Q> (only
// theirs); each table has the other form's experts absent (skip = 1); T->mx_d[L] = mix on the device
static int pex_layer_load_mixed(k31_pex_tables* T, const char* dir, int p, const k31_pex_map* map, int L, const uint8_t* mix, void* pin, size_t PIN) {
    const char* wx[3] = {"w1", "w3", "w2"};          // k31_moe_expert order
    char pre[160]; snprintf(pre, sizeof pre, "language_model.model.layers.%d.block_sparse_moe.experts.", L);
    // default: one table of both forms a slice (K31_MOE_FMT_MIX, one call); K31_XMIX_TWO=1: two tables
    static int two = -1; if (two < 0) two = getenv("K31_XMIX_TWO") && atoi(getenv("K31_XMIX_TWO")) > 0;
    std::vector<std::vector<k31_moe_expert> > hs(8, std::vector<k31_moe_expert>(K31_E));
    int Ks = 0;
    for (int s = 0; s < 8; s++) {
        std::vector<k31_moe_expert>& h = hs[s];
        char path[512]; pex_fpath(path, sizeof path, dir, p, L, 's', s);
        char path3[512]; const int has3 = !pex_fpath3(path3, sizeof path3, p, L, 's', s);      // a placement's
        const int has0 = !has3 || !access(path, R_OK);
        st_file f, f3;
        if (has0 && st_open(path, &f)) { fprintf(stderr, "pex: cannot open %s\n", path); return -1; }
        if (has3 && st_open(path3, &f3)) { fprintf(stderr, "pex: cannot open %s\n", path3); return -1; }
        std::vector<std::string> keys, keys3;
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p || mix[e]) continue;
            for (int j = 0; j < 3; j++) for (const char* part : {"trellis", "suh", "svh"}) {
                const std::string k = std::string(pre) + std::to_string(e) + "." + wx[j] + "." + part;
                if (has3 && !(has0 && f.tensors.count(k)) && f3.tensors.count(k)) keys3.push_back(k); else keys.push_back(k);
            }
        }
        std::unordered_map<std::string, const uint8_t*> ptr;
        if ((!keys.empty() || !has3) && pex_load_keys(f, keys, &T->buf[L][s], &ptr, pin, PIN, &T->bytes)) return -1;
        if (!keys3.empty() && pex_load_keys(f3, keys3, &T->buf3[L][s], &ptr, pin, PIN, &T->bytes)) return -1;
        memset(h.data(), 0, h.size() * sizeof h[0]);
        int K = 0;
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p || mix[e]) continue;
            for (int j = 0; j < 3; j++) {
                const std::string k = std::string(pre) + std::to_string(e) + "." + wx[j] + ".";
                auto it0 = has0 ? f.tensors.find(k + "trellis") : f.tensors.end();
                const st_tensor& t = has0 && it0 != f.tensors.end() ? it0->second : f3.tensors.find(k + "trellis")->second;
                const int kk = t.shape.size() == 3 ? (int)t.shape[0] * 16 : 0, nn = t.shape.size() == 3 ? (int)t.shape[1] * 16 : 0;
                const int KK = t.shape.size() == 3 ? (int)t.shape[2] / 16 : 0;
                const int want_k = j < 2 ? K31_D : K31_I_R, want_n = j < 2 ? K31_I_R : K31_D;
                if (kk != want_k || nn != want_n || (K && KK != K) || KK < 2 || KK > 4) { fprintf(stderr, "pex: %s: expert %d %s shape %dx%d K%d\n", path, e, wx[j], kk, nn, KK); return -1; }
                K = KK;
                h[e].tr[j] = (const int16_t*)ptr[k + "trellis"]; h[e].suh[j] = (const __half*)ptr[k + "suh"]; h[e].svh[j] = (const __half*)ptr[k + "svh"];
                if (((uintptr_t)h[e].tr[j] | (uintptr_t)h[e].suh[j] | (uintptr_t)h[e].svh[j]) & 3) { fprintf(stderr, "pex: %s: misaligned\n", path); return -1; }
            }
        }
        Ks = K;
        if (two) {
            k31_moe_expert* dtab = 0;
            PEX_CU(cudaMalloc((void**)&dtab, h.size() * sizeof h[0]));
            PEX_CU(cudaMemcpy(dtab, h.data(), h.size() * sizeof h[0], cudaMemcpyHostToDevice));
            k31_moe_layer* t = &T->t[L][s];
            memset(t, 0, sizeof *t);
            t->experts = dtab; t->n_experts = K31_E; t->d = K31_D; t->i = K31_I_R; t->K = K; t->skip = 1;
            pex_planes(t);
        }
    }
    const char* wn[3] = {"w1", "w2", "w3"};          // host/model.cpp's order (k31_moe_layer_init_mx4)
    std::vector<std::vector<const uint8_t*> > blobs(8, std::vector<const uint8_t*>((size_t)K31_E * 3, (const uint8_t*)0));
    for (int qq = 0; qq < 16; qq++) {      // 8..15: a placement's L??.q<t> (K31_PEX_DIR3)
        const int q = qq & 7;
        char path[512];
        if (qq < 8) { pex_fpath(path, sizeof path, dir, p, L, 'q', q); if (access(path, R_OK)) continue; }
        else if (pex_fpath3(path, sizeof path, p, L, 'q', q)) continue;
        st_file f;
        if (st_open(path, &f)) { fprintf(stderr, "pex: cannot open %s\n", path); return -1; }
        std::vector<std::string> keys;
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p || !mix[e]) continue;
            for (int j = 0; j < 3; j++) for (int sl = 0; sl < 8; sl++) {
                char kb[200]; snprintf(kb, sizeof kb, "%s%d.%s.mx4@tp%d", pre, e, wn[j], sl);
                if (f.tensors.count(kb)) keys.push_back(kb);
            }
        }
        if (keys.empty()) continue;
        std::unordered_map<std::string, const uint8_t*> ptr;
        if (pex_load_keys(f, keys, qq < 8 ? &T->buf2[L][q] : &T->buf4[L][q], &ptr, pin, PIN, &T->bytes)) return -1;
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p || !mix[e]) continue;
            for (int j = 0; j < 3; j++) for (int sl = 0; sl < 8; sl++) {
                char kb[200]; snprintf(kb, sizeof kb, "%s%d.%s.mx4@tp%d", pre, e, wn[j], sl);
                auto t = f.tensors.find(kb);
                if (t == f.tensors.end()) continue;
                if (t->second.dtype != "U8" || t->second.end - t->second.begin != (int64_t)K31_MX4_SLICE_BYTES || ((uintptr_t)ptr[kb] & 15) || blobs[sl][(size_t)e * 3 + j]) {
                    fprintf(stderr, "pex: %s: %s unexpected (dtype, size, alignment or a second copy)\n", path, kb); return -1;
                }
                blobs[sl][(size_t)e * 3 + j] = ptr[kb];
            }
        }
    }
    int nmx_layer = 0;
    for (int e = 0; e < K31_E; e++) if (map->owner[L][e] == p && mix[e]) nmx_layer++;
    for (int sl = 0; sl < 8; sl++) {
        for (int e = 0; e < K31_E; e++) {
            if (map->owner[L][e] != p || !mix[e]) continue;
            for (int j = 0; j < 3; j++) if (!blobs[sl][(size_t)e * 3 + j]) { fprintf(stderr, "pex: %s/p%d: L%d expert %d %s slice %d missing (MXFP4)\n", dir, p, L, e, wn[j], sl); return -1; }
        }
        if (!two || nmx_layer == 0) {      // one table: pure EXL3 when nmx_layer==0, else MIX (w1, w3, w2; suh = svh = the slice)
            std::vector<k31_moe_expert>& h = hs[sl];
            for (int e = 0; e < K31_E; e++) {
                if (map->owner[L][e] != p || !mix[e]) continue;
                const uint8_t* q[3] = {blobs[sl][(size_t)e * 3 + 0], blobs[sl][(size_t)e * 3 + 2], blobs[sl][(size_t)e * 3 + 1]};
                for (int j = 0; j < 3; j++) { h[e].tr[j] = (const int16_t*)q[j]; h[e].suh[j] = (const __half*)q[j]; h[e].svh[j] = (const __half*)q[j]; }
            }
            k31_moe_expert* dtab = 0;
            PEX_CU(cudaMalloc((void**)&dtab, h.size() * sizeof h[0]));
            PEX_CU(cudaMemcpy(dtab, h.data(), h.size() * sizeof h[0], cudaMemcpyHostToDevice));
            k31_moe_layer* t = &T->t[L][sl];
            memset(t, 0, sizeof *t);
            if (!Ks) Ks = 3;      // a layer whose owned experts are all MXFP4 (a placement's): no EXL3 entry reads K
            t->experts = dtab; t->n_experts = K31_E; t->d = K31_D; t->i = K31_I_R; t->K = Ks; t->skip = 1;
            t->fmt = nmx_layer ? K31_MOE_FMT_MIX : K31_MOE_FMT_EXL3;
            pex_planes(t);
            continue;
        }
        k31_moe_layer* t = &T->t2[L][sl];
        if (k31_moe_layer_init_mx4(t, &blobs[sl][0], K31_E, K31_D, K31_I_R)) { fprintf(stderr, "pex: L%d slice %d: MXFP4 table failed\n", L, sl); return -1; }
        t->skip = 1;
        pex_planes(t);
    }
    if (nmx_layer == 0) return 0;
    if (!two) { T->n_mix1++; return 0; }
    PEX_CU(cudaMalloc((void**)&T->mx_d[L], K31_E));
    PEX_CU(cudaMemcpy(T->mx_d[L], mix, K31_E, cudaMemcpyHostToDevice));
    T->mixed[L] = 1; T->n_mixed++;
    return 0;
}

// Attach per-slice ARQ R1 (and optional Direct R2) residuals from
// DIR/p<p>/L{L:02d}.d1.s{s}.safetensors (and optional .r2.s{s}.safetensors) onto T->t[L][0..7].
// Works transparently for both K=2 (2/3/4b) and K=3 (3/4/5b) base EXL3 tables; skips layers without ARQ files.
static int pex_tables_attach_arq(k31_pex_tables* T, const char* arq_dir, int p, const k31_pex_map* map, void* pin, size_t PIN) {
    if (!arq_dir || !*arq_dir) return 0;
    const int nbr_gu = K31_I_R / 128;              // 3
    const int nbr_dn = K31_D / 128;                // 28
    const char* cstr = getenv("K31_ARQ_CODEC");
    const int is_ptcq = (cstr && (!strcmp(cstr, "pair_tcq") || !strcmp(cstr, "ptcq")));
    const int tile_u32 = is_ptcq ? 10 : 8;
    const int sw_gu  = (K31_D / 16) * 8 * tile_u32;   // 14336 u32 (1b) or 17920 u32 (1.25b pair_tcq)
    const int sw_dn  = (K31_I_R / 16) * 8 * tile_u32; //  1536 u32 (1b) or  1920 u32 (1.25b pair_tcq)
    const int ss_gu  = ((K31_D / 128) + 7) & ~7;   // 32 halfs  (64 B, gn=128)
    const int ss_dn  = ((K31_I_R / 128) + 7) & ~7; // 8 halfs   (16 B, gn=128)
    const char* wn[3] = {"w1", "w3", "w2"};
    int attached_layers = 0, attached_experts = 0;
    size_t arq_bytes = 0;

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!T->have[L]) continue;
        if (T->t[L][0].fmt != K31_MOE_FMT_EXL3 || (T->t[L][0].K != 2 && T->t[L][0].K != 3)) continue;
        char p0[512], pr0[512];
        snprintf(p0, sizeof p0, "%s/p%d/L%02d.d1.s0.safetensors", arq_dir, p, L);
        snprintf(pr0, sizeof pr0, "%s/p%d/L%02d.r2.s0.safetensors", arq_dir, p, L);
        const int has_d1 = (access(p0, R_OK) == 0);
        const int has_r2 = (access(pr0, R_OK) == 0);
        if (!has_d1 && !has_r2) continue;

        const int rc_use = is_ptcq ? K31_ARQ_RC_PAIR_TCQ : (has_r2 ? K31_ARQ_RC_TRELLIS_R2 : K31_ARQ_RC_TRELLIS);
        int layer_exp_cnt = 0;
        for (int s = 0; s < 8; s++) {
            char pd1[512], pr2[512];
            snprintf(pd1, sizeof pd1, "%s/p%d/L%02d.d1.s%d.safetensors", arq_dir, p, L, s);
            snprintf(pr2, sizeof pr2, "%s/p%d/L%02d.r2.s%d.safetensors", arq_dir, p, L, s);
            st_file fd1, fr2;
            const int ok_d1 = has_d1 && (access(pd1, R_OK) == 0);
            const int ok_r2 = has_r2 && (access(pr2, R_OK) == 0);
            if (ok_d1 && st_open(pd1, &fd1)) { fprintf(stderr, "pex-arq: cannot open %s\n", pd1); return -1; }
            if (ok_r2 && st_open(pr2, &fr2)) { fprintf(stderr, "pex-arq: cannot open %s\n", pr2); return -1; }

            std::vector<int> e_list, e_k2, e_has_gu, e_has_dn;
            char pre[160]; snprintf(pre, sizeof pre, "language_model.model.layers.%d.block_sparse_moe.experts.", L);
            for (int e = 0; e < K31_E; e++) {
                if (map->owner[L][e] != p) continue;
                const std::string k1 = std::string(pre) + std::to_string(e) + ".w1.";
                const std::string k3 = std::string(pre) + std::to_string(e) + ".w3.";
                const std::string k2 = std::string(pre) + std::to_string(e) + ".w2.";
                const int r2_gu = ok_r2 && fr2.tensors.count(k1 + "r2") && fr2.tensors.count(k1 + "r2s") &&
                                  fr2.tensors.count(k3 + "r2") && fr2.tensors.count(k3 + "r2s");
                const int r2_dn = ok_r2 && fr2.tensors.count(k2 + "r2") && fr2.tensors.count(k2 + "r2s");
                if (r2_gu || r2_dn) {
                    e_list.push_back(e); e_k2.push_back(1); e_has_gu.push_back(r2_gu); e_has_dn.push_back(r2_dn);
                    continue;
                }
                const int d1_gu = ok_d1 && fd1.tensors.count(k1 + "d1") && fd1.tensors.count(k1 + "d1s") &&
                                  fd1.tensors.count(k3 + "d1") && fd1.tensors.count(k3 + "d1s");
                const int d1_dn = ok_d1 && fd1.tensors.count(k2 + "d1") && fd1.tensors.count(k2 + "d1s");
                if (d1_gu || d1_dn) {
                    e_list.push_back(e); e_k2.push_back(0); e_has_gu.push_back(d1_gu); e_has_dn.push_back(d1_dn);
                }
            }
            if (e_list.empty()) continue;
            if (s == 0) layer_exp_cnt = (int)e_list.size();

            int cap_gu = 0, cap_dn = 0;
            for (size_t i = 0; i < e_list.size(); i++) {
                const int mult = e_k2[i] ? 2 : 1;
                if (e_has_gu[i]) cap_gu += mult * 2 * nbr_gu;
                if (e_has_dn[i]) cap_dn += mult * nbr_dn;
            }
            if (cap_gu < 1) cap_gu = 1;
            if (cap_dn < 1) cap_dn = 1;
            const size_t gu_d1_bytes  = (size_t)cap_gu * (size_t)sw_gu * 4;
            const size_t gu_d1s_bytes = (size_t)cap_gu * (size_t)ss_gu * 2;
            const size_t dn_d1_bytes  = (size_t)cap_dn * (size_t)sw_dn * 4;
            const size_t dn_d1s_bytes = (size_t)cap_dn * (size_t)ss_dn * 2;
            PEX_CU(cudaMalloc((void**)&T->arq_gu_d1[L][s],  gu_d1_bytes));
            PEX_CU(cudaMalloc((void**)&T->arq_gu_d1s[L][s], gu_d1s_bytes));
            PEX_CU(cudaMalloc((void**)&T->arq_dn_d1[L][s],  dn_d1_bytes));
            PEX_CU(cudaMalloc((void**)&T->arq_dn_d1s[L][s], dn_d1s_bytes));
            PEX_CU(cudaMemset(T->arq_gu_d1s[L][s], 0, gu_d1s_bytes));
            PEX_CU(cudaMemset(T->arq_dn_d1s[L][s], 0, dn_d1s_bytes));
            arq_bytes += gu_d1_bytes + gu_d1s_bytes + dn_d1_bytes + dn_d1s_bytes;

            std::vector<int32_t> rt_h[3];
            rt_h[0].assign((size_t)K31_E * nbr_gu, -1);
            rt_h[1].assign((size_t)K31_E * nbr_gu, -1);
            rt_h[2].assign((size_t)K31_E * nbr_dn, -1);

            int cur_gu = 0, cur_dn = 0;
            for (size_t ei = 0; ei < e_list.size(); ei++) {
                const int e = e_list[ei], is_k2 = e_k2[ei];
                const int mult = is_k2 ? 2 : 1;
                const st_file& sf = is_k2 ? fr2 : fd1;
                const char* tk_dat = is_k2 ? "r2" : "d1";
                const char* tk_sc  = is_k2 ? "r2s" : "d1s";
                for (int j = 0; j < 3; j++) {
                    if (j < 2 && !e_has_gu[ei]) continue;
                    if (j == 2 && !e_has_dn[ei]) continue;
                    const std::string base = std::string(pre) + std::to_string(e) + "." + wn[j] + ".";
                    auto it_d = sf.tensors.find(base + tk_dat);
                    auto it_s = sf.tensors.find(base + tk_sc);
                    if (it_d == sf.tensors.end() || it_s == sf.tensors.end()) {
                        fprintf(stderr, "pex-arq: %s: missing %s%s/%s\n", sf.path.c_str(), base.c_str(), tk_dat, tk_sc);
                        return -1;
                    }
                    const int nb = (j < 2) ? nbr_gu : nbr_dn;
                    const int sw = (j < 2) ? sw_gu : sw_dn;
                    const int ss = (j < 2) ? ss_gu : ss_dn;
                    const int kg = (j < 2) ? (K31_D / 128) : (K31_I_R / 128);
                    const size_t blk_db = (size_t)mult * (size_t)sw * 4;
                    const size_t blk_sb = (size_t)kg * 2;
                    if ((size_t)(it_d->second.end - it_d->second.begin) != (size_t)nb * blk_db ||
                        (size_t)(it_s->second.end - it_s->second.begin) != (size_t)nb * blk_sb) {
                        fprintf(stderr, "pex-arq: %s: size mismatch for %s\n", sf.path.c_str(), base.c_str());
                        return -1;
                    }
                    uint32_t* dst_d = (j < 2) ? T->arq_gu_d1[L][s]  : T->arq_dn_d1[L][s];
                    __half*   dst_s = (j < 2) ? T->arq_gu_d1s[L][s] : T->arq_dn_d1s[L][s];
                    int& cur = (j < 2) ? cur_gu : cur_dn;
                    if (st_load_range(&sf, it_d->second.begin, it_d->second.end,
                                      (char*)(dst_d + (size_t)cur * sw), pin, PIN)) {
                        fprintf(stderr, "pex-arq: read failed %s\n", sf.path.c_str()); return -1;
                    }
                    for (int c = 0; c < nb; c++) {
                        const int slot = cur + c * mult;
                        const int64_t sb = it_s->second.begin + (int64_t)c * (int64_t)blk_sb;
                        if (st_load_range(&sf, sb, sb + (int64_t)blk_sb,
                                          (char*)(dst_s + (size_t)slot * ss), pin, PIN)) {
                            fprintf(stderr, "pex-arq: scale read failed %s\n", sf.path.c_str()); return -1;
                        }
                        rt_h[j][(size_t)e * nb + c] = is_k2 ? (slot | K31_ARQ_SLOT_K2_FLAG) : slot;
                    }
                    cur += nb * mult;
                }
            }

            for (int j = 0; j < 3; j++) {
                const size_t rtb = rt_h[j].size() * sizeof(int32_t);
                PEX_CU(cudaMalloc((void**)&T->arq_rtab[L][s][j], rtb));
                PEX_CU(cudaMemcpy(T->arq_rtab[L][s][j], rt_h[j].data(), rtb, cudaMemcpyHostToDevice));
                arq_bytes += rtb;
            }
            k31_arq_layer desc;
            memset(&desc, 0, sizeof desc);
            desc.rc = rc_use; desc.gn = 128; desc.nbr_gu = nbr_gu; desc.nbr_dn = nbr_dn;
            for (int j = 0; j < 3; j++) desc.rtab[j] = T->arq_rtab[L][s][j];
            desc.gu_pool = {T->arq_gu_d1[L][s], T->arq_gu_d1s[L][s], sw_gu, ss_gu, cap_gu};
            desc.dn_pool = {T->arq_dn_d1[L][s], T->arq_dn_d1s[L][s], sw_dn, ss_dn, cap_dn};
            if (k31_moe_layer_set_arq(&T->t[L][s], &desc) != K31_OK) {
                fprintf(stderr, "pex-arq: k31_moe_layer_set_arq failed p%d L%d s%d\n", p, L, s);
                return -1;
            }
        }
        if (layer_exp_cnt > 0) { attached_layers++; attached_experts += layer_exp_cnt; }
    }
    T->n_arq = attached_layers;
    T->bytes += arq_bytes;
    if (attached_layers > 0) {
        fprintf(stderr, "pex p%d: ARQ attached (%d layers, %d experts, %.1f MB VRAM from %s)\n",
                p, attached_layers, attached_experts, (double)arq_bytes / (1024.0 * 1024.0), arq_dir);
    }
    return 0;
}

// -------------------------------------------------------------------------------
// Dynamic NVMe residual cache on PEX Pendant nodes (K31_PEX_ARQ_MODE=cache).
// Allocates one shared global VRAM pool per slice s=0..7 across all active layers, attaches per-layer rtab[L][s][0..2]
// initialized to -1 (3-bit base), optionally pins hot experts at startup (K31_PEX_ARQ_PIN_MASK / K31_PEX_ARQ_PIN_PCT),
// and promotes/evicts whole 8-slice experts from NVMe at step boundaries with zero CUDA Graph recapture.
struct pex_arq_loc {
    uint8_t avail;              // 0 = none, 1 = R1 (d1), 2 = R2 (r2)
    int file_id[8];             // index into C->files for slice s=0..7
    int64_t d_off[8][3];        // absolute file offset for w1, w3, w2 data
    int64_t s_off[8][3];        // absolute file offset for w1, w3, w2 scales
};
struct pex_arq_slot {
    int layer;
    int expert;
    uint8_t used;
    uint8_t pinned;
    float priority;
    uint64_t last_step;
    uint64_t promoted_step;
    uint64_t last_dec_hit_step;
    uint32_t post_dec_hits;
    uint32_t post_row_hits;
    uint32_t post_pf_hits;
};
struct pex_arq_cand {
    int layer;
    int expert;
    float score;
};
struct pex_arq_quarantine {
    int slot_id;
    uint64_t release_step;
};
struct pex_arq_async_job {
    int layer;
    int expert;
    int slot_id;
    int is_k2;
    uint64_t read_b;
    int ok;
};
struct k31_pex_arq_cache {
    int pex;
    int cuda_dev;
    int async_mode;             // 1 = non-blocking background NVMe/DMA + 1-step quarantine (default), 0 = sync
    int rc;                     // K31_ARQ_RC_TRELLIS, K31_ARQ_RC_TRELLIS_R2, or K31_ARQ_RC_PAIR_TCQ
    int mult;                   // 1 for R1/PAIR_TCQ pool, 2 if R2 files present
    int cap_exp;                // physical whole 8-slice expert slots in global pool
    int resident_cap_exp;       // max simultaneously active + in-flight experts (reserves quarantine spare)
    int n_active_exp;           // current active + in-flight experts
    int sw_gu, sw_dn, ss_gu, ss_dn;
    int nbr_gu, nbr_dn;
    int last_layer;             // highest active layer L (triggers step-end promotion)
    int promote_per_step;
    int admit_min_hits;
    int min_age;
    float evict_ratio;
    float admit_score;
    int n_avail_experts;
    int n_pinned;
    int softpin_on;
    int n_init_soft;
    uint8_t active_layer[K31_LAYERS];

    // Shared global VRAM pool per slice s=0..7 (freed by pex_arq_cache_free)
    uint32_t* pool_gu_d1[8];
    __half*   pool_gu_d1s[8];
    uint32_t* pool_dn_d1[8];
    __half*   pool_dn_d1s[8];
    size_t pool_bytes;

    // Reusable pinned host staging buffer (n_stage experts) + pinned rtab patch ring
    void* h_stage;
    size_t h_stage_bytes;
    size_t exp_stage_bytes;
    int32_t* h_rtab_patch;      // [256 * 8 * 34] pinned ring for non-blocking rtab patches
    uint32_t patch_ring_pos;
    cudaStream_t copy_s;

    // NVMe index + persistent open FDs
    std::vector<std::string> files;
    std::vector<int> fds;
    std::vector<pex_arq_loc> loc;           // [K31_LAYERS * K31_E]

    // Resident slot table, 1-step quarantine & host tracking
    std::vector<pex_arq_slot> slots;        // [cap_exp]
    std::vector<int> free_slots;
    std::vector<int> dyn_slots;             // unpinned slot IDs only
    std::vector<pex_arq_quarantine> quarantine;
    std::vector<int> exp_slot;              // [K31_LAYERS * K31_E], -1 cold, -2 in-flight, >=0 slot
    std::vector<float> exp_score;           // [K31_LAYERS * K31_E]
    std::vector<uint32_t> exp_hits;         // [K31_LAYERS * K31_E]
    std::vector<uint8_t> in_pending;        // [K31_LAYERS * K31_E]
    std::vector<pex_arq_cand> pending_cold;
    std::vector<float> w_hit;               // [K31_LAYERS * K31_E] when softpin_on
    std::vector<uint8_t> slot_from_init;    // [cap_exp] 1 = initial soft-pinned resident

    // Async background worker state
    pthread_t bg_th;
    int bg_started;
    int bg_stop;
    pthread_mutex_t bg_mu;
    pthread_cond_t bg_cv;
    int bg_busy;
    int bg_done;
    cudaEvent_t bg_ev;
    std::vector<pex_arq_async_job> bg_jobs;

    uint64_t step_num;
    uint64_t dec_steps;
    uint64_t stat_hits;
    uint64_t stat_misses;
    uint64_t stat_dec_pin_hits;
    uint64_t stat_dec_dyn_hits;
    uint64_t stat_dec_misses;
    uint64_t stat_pf_hits;
    uint64_t stat_pf_misses;
    uint64_t stat_promotes;
    uint64_t stat_evictions;
    uint64_t stat_init_evicted;
    uint64_t stat_nvme_bytes;
    uint64_t stat_ev_0h;
    uint64_t stat_ev_1h;
    uint64_t stat_ev_2_4h;
    uint64_t stat_ev_5ph;
    uint64_t stat_ev_sum_dh;
    uint64_t stat_ev_sum_rh;
    uint64_t stat_ev_sum_ph;
    uint64_t stat_ev_sum_life;
    double   stat_ev_in_sc_sum;
    double   stat_ev_vic_sc_sum;
    int      log_every;
    std::mutex mu;
};

static int pex_pread_all(int fd, void* dst, size_t n, int64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + (int64_t)done));
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    const off_t p0 = (off_t)off & ~(off_t)65535;
    const off_t p1 = ((off_t)off + (off_t)n + 65535) & ~(off_t)65535;
    posix_fadvise(fd, p0, p1 - p0, POSIX_FADV_DONTNEED);
    return 0;
}

static void pex_arq_cache_free(k31_pex_arq_cache* C) {
    if (!C) return;
    if (C->bg_started) {
        pthread_mutex_lock(&C->bg_mu);
        C->bg_stop = 1;
        pthread_cond_broadcast(&C->bg_cv);
        pthread_mutex_unlock(&C->bg_mu);
        pthread_join(C->bg_th, 0);
        C->bg_started = 0;
    }
    for (size_t i = 0; i < C->fds.size(); i++) {
        if (C->fds[i] >= 0) close(C->fds[i]);
    }
    C->fds.clear();
    if (C->bg_ev) cudaEventDestroy(C->bg_ev);
    if (C->copy_s) cudaStreamDestroy(C->copy_s);
    for (int s = 0; s < 8; s++) {
        if (C->pool_gu_d1[s])  cudaFree(C->pool_gu_d1[s]);
        if (C->pool_gu_d1s[s]) cudaFree(C->pool_gu_d1s[s]);
        if (C->pool_dn_d1[s])  cudaFree(C->pool_dn_d1[s]);
        if (C->pool_dn_d1s[s]) cudaFree(C->pool_dn_d1s[s]);
    }
    if (C->h_rtab_patch) cudaFreeHost(C->h_rtab_patch);
    if (C->h_stage) cudaFreeHost(C->h_stage);
    pthread_mutex_destroy(&C->bg_mu);
    pthread_cond_destroy(&C->bg_cv);
    delete C;
}

static int pex_arq_patch_rtab_expert(k31_pex_tables* T, k31_pex_arq_cache* C, int L, int e,
                                     int slot_id, int is_k2, cudaStream_t s) {
    const int nb_gu = C->nbr_gu, nb_dn = C->nbr_dn;
    const int flag = (slot_id >= 0 && is_k2) ? K31_ARQ_SLOT_K2_FLAG : 0;
    const int mult = (slot_id >= 0 && is_k2) ? 2 : 1;

    int32_t* ring_base = C->h_rtab_patch + (size_t)(C->patch_ring_pos & 255u) * (8u * 34u);
    C->patch_ring_pos++;

    for (int sl = 0; sl < 8; sl++) {
        int32_t* p = ring_base + (size_t)sl * 34u;
        int32_t* g0 = p;
        int32_t* g1 = p + nb_gu;
        int32_t* dn = p + 2 * nb_gu;
        for (int c = 0; c < nb_gu; c++) {
            if (slot_id < 0) {
                g0[c] = -1;
                g1[c] = -1;
            } else {
                const int b0 = slot_id * C->mult * 2 * nb_gu;
                const int b1 = b0 + C->mult * nb_gu;
                g0[c] = (b0 + c * mult) | flag;
                g1[c] = (b1 + c * mult) | flag;
            }
        }
        for (int c = 0; c < nb_dn; c++) {
            if (slot_id < 0) dn[c] = -1;
            else dn[c] = (slot_id * C->mult * nb_dn + c * mult) | flag;
        }
        if (cudaMemcpyAsync(T->arq_rtab[L][sl][0] + (size_t)e * nb_gu, g0,
                            (size_t)nb_gu * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(T->arq_rtab[L][sl][1] + (size_t)e * nb_gu, g1,
                            (size_t)nb_gu * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(T->arq_rtab[L][sl][2] + (size_t)e * nb_dn, dn,
                            (size_t)nb_dn * sizeof(int32_t), cudaMemcpyHostToDevice, s) != cudaSuccess)
            return -1;
    }
    return 0;
}

static int pex_arq_upload_expert_data(k31_pex_arq_cache* C, int L, int e,
                                      int slot_id, int stage_idx, cudaStream_t stream, uint64_t* out_read_b) {
    const pex_arq_loc& loc = C->loc[(size_t)L * K31_E + (size_t)e];
    if (!loc.avail) return -1;
    const int is_k2 = (loc.avail == 2);
    const int mult = is_k2 ? 2 : 1;
    const int nb_gu = C->nbr_gu, nb_dn = C->nbr_dn;
    const int kg_gu = K31_D / 128, kg_dn = K31_I_R / 128;
    const size_t gu_dat_b = (size_t)nb_gu * (size_t)mult * (size_t)C->sw_gu * 4;
    const size_t dn_dat_b = (size_t)nb_dn * (size_t)mult * (size_t)C->sw_dn * 4;
    const size_t gu_sc_b  = (size_t)nb_gu * (size_t)C->mult * (size_t)C->ss_gu * 2;
    const size_t dn_sc_b  = (size_t)nb_dn * (size_t)C->mult * (size_t)C->ss_dn * 2;
    const size_t slice_b  = 2 * gu_dat_b + dn_dat_b + 2 * gu_sc_b + dn_sc_b;
    const size_t stg_off  = (size_t)stage_idx * C->exp_stage_bytes;
    if (stg_off + 8 * slice_b > C->h_stage_bytes) return -1;
    uint8_t* hbase = (uint8_t*)C->h_stage + stg_off;
    uint64_t read_b = 0;

    uint8_t sc_gu1[512], sc_gu3[512], sc_dn2[512];
    const size_t raw_s_gu = (size_t)nb_gu * (size_t)kg_gu * 2;
    const size_t raw_s_dn = (size_t)nb_dn * (size_t)kg_dn * 2;
    if (raw_s_gu > sizeof sc_gu1 || raw_s_dn > sizeof sc_dn2) return -1;

    for (int sl = 0; sl < 8; sl++) {
        const int fid = loc.file_id[sl];
        if (fid < 0 || (size_t)fid >= C->files.size()) return -1;
        int must_close = 0;
        int fd = ((size_t)fid < C->fds.size() && C->fds[(size_t)fid] >= 0)
               ? C->fds[(size_t)fid]
               : (must_close = 1, open(C->files[(size_t)fid].c_str(), O_RDONLY | O_CLOEXEC));
        if (fd < 0) return -1;

        uint8_t* hs = hbase + (size_t)sl * slice_b;
        uint8_t* h_w1 = hs;
        uint8_t* h_w3 = h_w1 + gu_dat_b;
        uint8_t* h_w2 = h_w3 + gu_dat_b;
        __half*  h_s1 = (__half*)(h_w2 + dn_dat_b);
        __half*  h_s3 = (__half*)((uint8_t*)h_s1 + gu_sc_b);
        __half*  h_s2 = (__half*)((uint8_t*)h_s3 + gu_sc_b);
        memset(h_s1, 0, 2 * gu_sc_b + dn_sc_b);

        int ok = 0;
        ok |= pex_pread_all(fd, h_w1, gu_dat_b, loc.d_off[sl][0]);
        ok |= pex_pread_all(fd, h_w3, gu_dat_b, loc.d_off[sl][1]);
        ok |= pex_pread_all(fd, h_w2, dn_dat_b, loc.d_off[sl][2]);
        ok |= pex_pread_all(fd, sc_gu1, raw_s_gu, loc.s_off[sl][0]);
        ok |= pex_pread_all(fd, sc_gu3, raw_s_gu, loc.s_off[sl][1]);
        ok |= pex_pread_all(fd, sc_dn2, raw_s_dn, loc.s_off[sl][2]);
        if (must_close) close(fd);
        if (ok) return -1;

        for (int c = 0; c < nb_gu; c++) {
            memcpy(h_s1 + (size_t)(c * mult) * C->ss_gu, sc_gu1 + (size_t)c * kg_gu * 2, (size_t)kg_gu * 2);
            memcpy(h_s3 + (size_t)(c * mult) * C->ss_gu, sc_gu3 + (size_t)c * kg_gu * 2, (size_t)kg_gu * 2);
        }
        for (int c = 0; c < nb_dn; c++) {
            memcpy(h_s2 + (size_t)(c * mult) * C->ss_dn, sc_dn2 + (size_t)c * kg_dn * 2, (size_t)kg_dn * 2);
        }
        read_b += 2 * gu_dat_b + dn_dat_b + 2 * raw_s_gu + raw_s_dn;

        const size_t base_gu0 = (size_t)slot_id * C->mult * 2 * nb_gu;
        const size_t base_gu1 = base_gu0 + (size_t)C->mult * nb_gu;
        const size_t base_dn  = (size_t)slot_id * C->mult * nb_dn;
        if (cudaMemcpyAsync(C->pool_gu_d1[sl]  + base_gu0 * C->sw_gu, h_w1, gu_dat_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(C->pool_gu_d1[sl]  + base_gu1 * C->sw_gu, h_w3, gu_dat_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(C->pool_dn_d1[sl]  + base_dn  * C->sw_dn, h_w2, dn_dat_b, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(C->pool_gu_d1s[sl] + base_gu0 * C->ss_gu, h_s1, gu_sc_b,  cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(C->pool_gu_d1s[sl] + base_gu1 * C->ss_gu, h_s3, gu_sc_b,  cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(C->pool_dn_d1s[sl] + base_dn  * C->ss_dn, h_s2, dn_sc_b,  cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return -1;
    }
    if (out_read_b) *out_read_b = read_b;
    return 0;
}

static void* pex_arq_bg_worker(void* arg) {
    k31_pex_arq_cache* C = (k31_pex_arq_cache*)arg;
    cudaSetDevice(C->cuda_dev);
    pthread_mutex_lock(&C->bg_mu);
    while (!C->bg_stop) {
        while (!C->bg_stop && (!C->bg_busy || C->bg_done)) {
            pthread_cond_wait(&C->bg_cv, &C->bg_mu);
        }
        if (C->bg_stop) break;
        const size_t n = C->bg_jobs.size();
        pthread_mutex_unlock(&C->bg_mu);

        for (size_t i = 0; i < n; i++) {
            pex_arq_async_job& jb = C->bg_jobs[i];
            jb.read_b = 0;
            int rc = pex_arq_upload_expert_data(C, jb.layer, jb.expert, jb.slot_id, (int)i, C->copy_s, &jb.read_b);
            jb.ok = (rc == 0) ? 1 : 0;
        }
        cudaEventRecord(C->bg_ev, C->copy_s);

        pthread_mutex_lock(&C->bg_mu);
        C->bg_done = 1;
    }
    pthread_mutex_unlock(&C->bg_mu);
    return 0;
}

static int pex_load_softpin_file(const char* path, std::vector<float>* out_whit,
                                 std::vector<float>* out_rank, std::vector<float>* out_seed) {
    if (!path || !*path) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    struct {
        char magic[8];
        uint32_t nl;
        uint32_t ne;
    } hdr;
    const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
    out_whit->resize(nm);
    out_rank->resize(nm);
    out_seed->resize(nm);
    const bool ok = fread(&hdr, 1, sizeof hdr, f) == sizeof hdr &&
                    memcmp(hdr.magic, "ARQSP001", 8) == 0 &&
                    hdr.nl == (uint32_t)K31_LAYERS &&
                    hdr.ne == (uint32_t)K31_E &&
                    fread(out_whit->data(), sizeof(float), nm, f) == nm &&
                    fread(out_rank->data(), sizeof(float), nm, f) == nm &&
                    fread(out_seed->data(), sizeof(float), nm, f) == nm &&
                    fgetc(f) == EOF;
    fclose(f);
    return ok ? 0 : -1;
}

static int pex_arq_pick_victim(const k31_pex_arq_cache* C) {
    int best = -1;
    for (size_t i = 0; i < C->dyn_slots.size(); i++) {
        const int sl_idx = C->dyn_slots[i];
        const pex_arq_slot& sl = C->slots[(size_t)sl_idx];
        if (!sl.used || sl.pinned) continue;
        if (C->min_age > 0 && C->dec_steps >= sl.promoted_step &&
            (C->dec_steps - sl.promoted_step) < (uint64_t)C->min_age) continue;
        if (best < 0 || sl.priority < C->slots[(size_t)best].priority ||
            (sl.priority == C->slots[(size_t)best].priority && sl.last_step < C->slots[(size_t)best].last_step)) {
            best = sl_idx;
        }
    }
    return best;
}

static int pex_arq_cand_better(const pex_arq_cand& a, const pex_arq_cand& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

static void pex_arq_print_stats_locked(const k31_pex_arq_cache* C) {
    const uint64_t dtot = C->stat_dec_pin_hits + C->stat_dec_dyn_hits + C->stat_dec_misses;
    const double d_hr  = dtot ? (100.0 * (double)(C->stat_dec_pin_hits + C->stat_dec_dyn_hits) / (double)dtot) : 0.0;
    const double d_pin = dtot ? (100.0 * (double)C->stat_dec_pin_hits / (double)dtot) : 0.0;
    const double d_dyn = dtot ? (100.0 * (double)C->stat_dec_dyn_hits / (double)dtot) : 0.0;
    const uint64_t ev = C->stat_evictions;
    const uint64_t dyn_ev = C->stat_ev_0h + C->stat_ev_1h + C->stat_ev_2_4h + C->stat_ev_5ph;
    const double dead_pct = dyn_ev ? (100.0 * (double)C->stat_ev_0h / (double)dyn_ev) : 0.0;
    const double ev_dh = dyn_ev ? ((double)C->stat_ev_sum_dh / (double)dyn_ev) : 0.0;
    const double ev_rh = dyn_ev ? ((double)C->stat_ev_sum_rh / (double)dyn_ev) : 0.0;
    const double ev_ph = dyn_ev ? ((double)C->stat_ev_sum_ph / (double)dyn_ev) : 0.0;
    const double ev_lf = dyn_ev ? ((double)C->stat_ev_sum_life / (double)dyn_ev) : 0.0;
    const double in_sc = dyn_ev ? (C->stat_ev_in_sc_sum / (double)dyn_ev) : 0.0;
    const double vc_sc = dyn_ev ? (C->stat_ev_vic_sc_sum / (double)dyn_ev) : 0.0;
    uint64_t res_n = 0, res_0h = 0, res_1p = 0, res_dh_sum = 0;
    for (size_t i = 0; i < C->dyn_slots.size(); i++) {
        const int sl_i = C->dyn_slots[i];
        const pex_arq_slot& sl = C->slots[(size_t)sl_i];
        if (!sl.used || sl.pinned) continue;
        if (C->softpin_on && (size_t)sl_i < C->slot_from_init.size() && C->slot_from_init[(size_t)sl_i]) continue;
        res_n++;
        if (sl.post_dec_hits == 0) res_0h++;
        else res_1p++;
        res_dh_sum += sl.post_dec_hits;
    }
    const double res_dh = res_n ? ((double)res_dh_sum / (double)res_n) : 0.0;
    const double turn_pct = (C->n_init_soft > 0) ? (100.0 * (double)C->stat_init_evicted / (double)C->n_init_soft) : 0.0;
    fprintf(stderr,
            "pex p%d: PEX_ARQ_TELEM dec_steps=%llu tot_steps=%llu dec_hit=%.2f%% (pin=%.2f%% dyn=%.2f%% | pin=%llu dyn=%llu miss=%llu) "
            "pf_hit=%llu/%llu prom=%llu ev=%llu init_ev=%llu/%d(%.1f%%) [0_dec_h=%llu(%.1f%%) 1h=%llu 2-4h=%llu 5+h=%llu | avg_dh=%.2f avg_rh=%.2f avg_pfh=%.2f life=%.1f in_sc=%.2f vic_sc=%.2f] "
            "res_dyn=%llu [0h=%llu 1+h=%llu avg_dh=%.2f] nvme=%.1fMB\n",
            C->pex, (unsigned long long)C->dec_steps, (unsigned long long)C->step_num,
            d_hr, d_pin, d_dyn,
            (unsigned long long)C->stat_dec_pin_hits, (unsigned long long)C->stat_dec_dyn_hits, (unsigned long long)C->stat_dec_misses,
            (unsigned long long)C->stat_pf_hits, (unsigned long long)(C->stat_pf_hits + C->stat_pf_misses),
            (unsigned long long)C->stat_promotes, (unsigned long long)ev,
            (unsigned long long)C->stat_init_evicted, C->n_init_soft, turn_pct,
            (unsigned long long)C->stat_ev_0h, dead_pct, (unsigned long long)C->stat_ev_1h,
            (unsigned long long)C->stat_ev_2_4h, (unsigned long long)C->stat_ev_5ph,
            ev_dh, ev_rh, ev_ph, ev_lf, in_sc, vc_sc,
            (unsigned long long)res_n, (unsigned long long)res_0h, (unsigned long long)res_1p, res_dh,
            (double)C->stat_nvme_bytes / (1024.0 * 1024.0));
}

static int pex_arq_step_end_locked(k31_pex_arq_cache* C, k31_pex_tables* T, cudaStream_t stream, int is_dec = 1) {
    C->step_num++;
    if (is_dec) C->dec_steps++;

    // 1. Reclaim quarantined slots whose >= 1-step isolation period has elapsed
    if (!C->quarantine.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < C->quarantine.size(); i++) {
            if (C->quarantine[i].release_step <= C->step_num) {
                C->free_slots.push_back(C->quarantine[i].slot_id);
            } else {
                C->quarantine[w++] = C->quarantine[i];
            }
        }
        C->quarantine.resize(w);
    }

    // 2. Non-blocking harvest of completed background DMA uploads
    if (C->async_mode && C->bg_busy) {
        int worker_done = 0;
        if (pthread_mutex_trylock(&C->bg_mu) == 0) {
            worker_done = C->bg_done;
            pthread_mutex_unlock(&C->bg_mu);
        }
        if (worker_done && cudaEventQuery(C->bg_ev) == cudaSuccess) {
            for (size_t i = 0; i < C->bg_jobs.size(); i++) {
                const pex_arq_async_job& jb = C->bg_jobs[i];
                const size_t k = (size_t)jb.layer * K31_E + (size_t)jb.expert;
                if (jb.ok) {
                    if (pex_arq_patch_rtab_expert(T, C, jb.layer, jb.expert, jb.slot_id, jb.is_k2, stream))
                        return -1;
                    C->exp_slot[k] = jb.slot_id;
                    if (C->softpin_on && (size_t)jb.slot_id < C->slot_from_init.size()) C->slot_from_init[(size_t)jb.slot_id] = 0;
                    C->slots[(size_t)jb.slot_id] = {jb.layer, jb.expert, 1, 0, C->exp_score[k], C->step_num, C->dec_steps, 0, 0, 0, 0};
                    C->stat_promotes++;
                    C->stat_nvme_bytes += jb.read_b;
                } else {
                    C->exp_slot[k] = -1;
                    C->free_slots.push_back(jb.slot_id);
                    C->n_active_exp--;
                }
            }
            C->bg_jobs.clear();
            pthread_mutex_lock(&C->bg_mu);
            C->bg_busy = 0;
            C->bg_done = 0;
            pthread_mutex_unlock(&C->bg_mu);
        }
    }

    // 3. Proposal A: Decay ALL experts (resident AND cold on NVMe) identically by 0.98f per decode step, matching TP8
    for (size_t i = 0; i < C->exp_score.size(); i++) C->exp_score[i] *= 0.98f;
    for (size_t i = 0; i < C->dyn_slots.size(); i++) {
        const int sl_idx = C->dyn_slots[i];
        if (!C->slots[(size_t)sl_idx].used) continue;
        const size_t k = (size_t)C->slots[(size_t)sl_idx].layer * K31_E + (size_t)C->slots[(size_t)sl_idx].expert;
        C->slots[(size_t)sl_idx].priority = C->exp_score[k];
    }

    if (C->pending_cold.empty() || (C->async_mode && C->bg_busy)) return 0;

    size_t wc = 0;
    for (size_t i = 0; i < C->pending_cold.size(); i++) {
        const size_t k = (size_t)C->pending_cold[i].layer * K31_E + (size_t)C->pending_cold[i].expert;
        if (C->exp_slot[k] != -1) { C->in_pending[k] = 0; continue; }
        C->pending_cold[i].score = C->exp_score[k];
        C->pending_cold[wc++] = C->pending_cold[i];
    }
    C->pending_cold.resize(wc);
    if (C->pending_cold.empty()) return 0;
    std::sort(C->pending_cold.begin(), C->pending_cold.end(), pex_arq_cand_better);

    int scheduled = 0;
    int did_gpu = 0;
    for (size_t ci = 0; ci < C->pending_cold.size() && scheduled < C->promote_per_step; ci++) {
        const int L = C->pending_cold[ci].layer, e = C->pending_cold[ci].expert;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (C->exp_slot[k] != -1) continue;

        if (C->n_active_exp >= C->resident_cap_exp) {
            // Proposal B: Hysteresis margin + recent decayed score floor + min_age grace period
            if (C->exp_score[k] < C->admit_score) break; // sorted descending by score
            if ((int)C->exp_hits[k] < C->admit_min_hits) continue;
            const int vi = pex_arq_pick_victim(C);
            if (vi < 0) break; // all dynamic slots pinned, in-flight, or within min_age grace period
            if (C->exp_score[k] < C->evict_ratio * C->slots[(size_t)vi].priority) break; // sorted descending by score
            if (C->async_mode && C->free_slots.empty()) break; // wait 1 step for quarantine release

            const pex_arq_slot& vsl = C->slots[(size_t)vi];
            const int vL = vsl.layer, ve = vsl.expert;
            const size_t vk = (size_t)vL * K31_E + (size_t)ve;
            if (C->softpin_on && (size_t)vi < C->slot_from_init.size() && C->slot_from_init[(size_t)vi]) {
                C->slot_from_init[(size_t)vi] = 0;
                C->stat_init_evicted++;
            } else {
                const uint32_t dh = vsl.post_dec_hits;
                if (dh == 0) C->stat_ev_0h++;
                else if (dh == 1) C->stat_ev_1h++;
                else if (dh <= 4) C->stat_ev_2_4h++;
                else C->stat_ev_5ph++;
                C->stat_ev_sum_dh += dh;
                C->stat_ev_sum_rh += vsl.post_row_hits;
                C->stat_ev_sum_ph += vsl.post_pf_hits;
                C->stat_ev_sum_life += (C->dec_steps >= vsl.promoted_step) ? (C->dec_steps - vsl.promoted_step) : 0;
                C->stat_ev_in_sc_sum += (double)C->exp_score[k];
                C->stat_ev_vic_sc_sum += (double)vsl.priority;
            }

            if (pex_arq_patch_rtab_expert(T, C, vL, ve, -1, 0, stream)) return -1;
            C->exp_slot[vk] = -1;
            C->exp_hits[vk] = 0;
            C->slots[(size_t)vi].used = 0;
            C->n_active_exp--;
            C->stat_evictions++;
            if (C->async_mode) {
                C->quarantine.push_back({vi, C->step_num + 1});
            } else {
                C->free_slots.push_back(vi);
            }
            did_gpu = 1;
        }

        if (C->free_slots.empty()) break;
        const int slot_id = C->free_slots.back();
        C->free_slots.pop_back();
        C->n_active_exp++;
        const int is_k2 = (C->loc[k].avail == 2) ? 1 : 0;

        if (C->async_mode) {
            C->exp_slot[k] = -2; // in-flight
            C->bg_jobs.push_back({L, e, slot_id, is_k2, 0, 0});
            scheduled++;
        } else {
            uint64_t rb = 0;
            if (pex_arq_upload_expert_data(C, L, e, slot_id, scheduled, stream, &rb) ||
                pex_arq_patch_rtab_expert(T, C, L, e, slot_id, is_k2, stream)) {
                C->free_slots.push_back(slot_id);
                C->n_active_exp--;
                return -1;
            }
            C->exp_slot[k] = slot_id;
            if (C->softpin_on && (size_t)slot_id < C->slot_from_init.size()) C->slot_from_init[(size_t)slot_id] = 0;
            C->slots[(size_t)slot_id] = {L, e, 1, 0, C->exp_score[k], C->step_num, C->dec_steps, 0, 0, 0, 0};
            C->stat_promotes++;
            C->stat_nvme_bytes += rb;
            scheduled++;
            did_gpu = 1;
        }
    }

    for (size_t i = 0; i < C->pending_cold.size(); i++) {
        const size_t k = (size_t)C->pending_cold[i].layer * K31_E + (size_t)C->pending_cold[i].expert;
        C->in_pending[k] = 0;
    }
    C->pending_cold.clear();

    if (C->async_mode) {
        if (!C->bg_jobs.empty()) {
            pthread_mutex_lock(&C->bg_mu);
            C->bg_busy = 1;
            C->bg_done = 0;
            pthread_cond_signal(&C->bg_cv);
            pthread_mutex_unlock(&C->bg_mu);
        }
    } else if (did_gpu) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
    }
    if (is_dec && C->log_every > 0 && (C->dec_steps % (uint64_t)C->log_every) == 0) {
        pex_arq_print_stats_locked(C);
    }
    return 0;
}

static int pex_tables_attach_arq_cache(k31_pex_tables* T, const char* arq_dir, int p, const k31_pex_map* map) {
    if (!arq_dir || !*arq_dir) return 0;
    const int nbr_gu = K31_I_R / 128;              // 3
    const int nbr_dn = K31_D / 128;                // 28
    const char* cstr = getenv("K31_ARQ_CODEC");
    const int is_ptcq = (cstr && (!strcmp(cstr, "pair_tcq") || !strcmp(cstr, "ptcq")));
    const int tile_u32 = is_ptcq ? 10 : 8;
    const int sw_gu  = (K31_D / 16) * 8 * tile_u32;   // 14336 or 17920 u32
    const int sw_dn  = (K31_I_R / 16) * 8 * tile_u32; //  1536 or  1920 u32
    const int ss_gu  = ((K31_D / 128) + 7) & ~7;   // 32 halfs
    const int ss_dn  = ((K31_I_R / 128) + 7) & ~7; // 8 halfs
    const char* wn[3] = {"w1", "w3", "w2"};

    k31_pex_arq_cache* C = new k31_pex_arq_cache();
    C->pex = p;
    C->cuda_dev = 0;
    cudaGetDevice(&C->cuda_dev);
    const char* e_async = getenv("K31_PEX_ARQ_ASYNC");
    if (!e_async || !*e_async) e_async = getenv("K31_ARQ_ASYNC");
    C->async_mode = (e_async && *e_async) ? (atoi(e_async) != 0) : 1;
    C->rc = K31_ARQ_RC_TRELLIS;
    C->mult = 1;
    C->cap_exp = 0;
    C->resident_cap_exp = 0;
    C->n_active_exp = 0;
    C->sw_gu = sw_gu; C->sw_dn = sw_dn; C->ss_gu = ss_gu; C->ss_dn = ss_dn;
    C->nbr_gu = nbr_gu; C->nbr_dn = nbr_dn;
    C->last_layer = 0;
    const char* e_prom = getenv("K31_PEX_ARQ_PROMOTE_PER_STEP");
    if (!e_prom || !*e_prom) e_prom = getenv("K31_ARQ_PROMOTE_PER_STEP");
    C->promote_per_step = (e_prom && atoi(e_prom) > 0) ? atoi(e_prom) : 2;
    const char* e_admit = getenv("K31_PEX_ARQ_ADMIT_HITS");
    if (!e_admit || !*e_admit) e_admit = getenv("K31_ARQ_ADMIT_HITS");
    C->admit_min_hits = (e_admit && atoi(e_admit) > 0) ? atoi(e_admit) : 2;
    C->n_avail_experts = 0; C->n_pinned = 0; C->softpin_on = 0; C->n_init_soft = 0;
    memset(C->active_layer, 0, sizeof C->active_layer);
    for (int s = 0; s < 8; s++) { C->pool_gu_d1[s] = 0; C->pool_gu_d1s[s] = 0; C->pool_dn_d1[s] = 0; C->pool_dn_d1s[s] = 0; }
    C->pool_bytes = 0; C->h_stage = 0; C->h_stage_bytes = 0; C->exp_stage_bytes = 0;
    C->h_rtab_patch = 0; C->patch_ring_pos = 0; C->copy_s = 0;
    C->bg_started = 0; C->bg_stop = 0; C->bg_busy = 0; C->bg_done = 0; C->bg_ev = 0;
    pthread_mutex_init(&C->bg_mu, 0);
    pthread_cond_init(&C->bg_cv, 0);
    C->step_num = 0; C->dec_steps = 0;
    C->stat_hits = 0; C->stat_misses = 0;
    C->stat_dec_pin_hits = 0; C->stat_dec_dyn_hits = 0; C->stat_dec_misses = 0;
    C->stat_pf_hits = 0; C->stat_pf_misses = 0;
    C->stat_promotes = 0; C->stat_evictions = 0; C->stat_init_evicted = 0; C->stat_nvme_bytes = 0;
    C->stat_ev_0h = C->stat_ev_1h = C->stat_ev_2_4h = C->stat_ev_5ph = 0;
    C->stat_ev_sum_dh = C->stat_ev_sum_rh = C->stat_ev_sum_ph = C->stat_ev_sum_life = 0;
    C->stat_ev_in_sc_sum = C->stat_ev_vic_sc_sum = 0.0;
    C->log_every = getenv("K31_ARQ_LOG_EVERY") ? atoi(getenv("K31_ARQ_LOG_EVERY")) : 100;

    pex_arq_loc empty_loc;
    memset(&empty_loc, 0, sizeof empty_loc);
    for (int s = 0; s < 8; s++) empty_loc.file_id[s] = -1;
    C->loc.assign((size_t)K31_LAYERS * K31_E, empty_loc);

    int has_any_r2 = 0, attached_layers = 0;
    const char* arq_dir2 = getenv("K31_PEX_ARQ_DIR2");
    const char* arq_dirs[2] = {arq_dir, (arq_dir2 && *arq_dir2 && strcmp(arq_dir2, arq_dir) != 0) ? arq_dir2 : 0};
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!T->have[L]) continue;
        if (T->t[L][0].fmt != K31_MOE_FMT_EXL3 || (T->t[L][0].K != 2 && T->t[L][0].K != 3)) continue;
        int l_cnt = 0;
        for (int di = 0; di < 2; di++) {
            const char* cur_dir = arq_dirs[di];
            if (!cur_dir) continue;
            char p0[512], pr0[512];
            snprintf(p0, sizeof p0, "%s/p%d/L%02d.d1.s0.safetensors", cur_dir, p, L);
            snprintf(pr0, sizeof pr0, "%s/p%d/L%02d.r2.s0.safetensors", cur_dir, p, L);
            const int has_d1 = (access(p0, R_OK) == 0);
            const int has_r2 = (access(pr0, R_OK) == 0);
            if (!has_d1 && !has_r2) continue;
            if (has_r2) has_any_r2 = 1;

            st_file fd1[8], fr2[8];
            int fid_d1[8], fid_r2[8];
            for (int s = 0; s < 8; s++) {
                fid_d1[s] = fid_r2[s] = -1;
                if (has_d1) {
                    char pd1[512]; snprintf(pd1, sizeof pd1, "%s/p%d/L%02d.d1.s%d.safetensors", cur_dir, p, L, s);
                    if (st_open(pd1, &fd1[s])) { fprintf(stderr, "pex-arq-cache: cannot open %s\n", pd1); pex_arq_cache_free(C); return -1; }
                    fid_d1[s] = (int)C->files.size();
                    C->files.push_back(pd1);
                }
                if (has_r2) {
                    char pr2[512]; snprintf(pr2, sizeof pr2, "%s/p%d/L%02d.r2.s%d.safetensors", cur_dir, p, L, s);
                    if (st_open(pr2, &fr2[s])) { fprintf(stderr, "pex-arq-cache: cannot open %s\n", pr2); pex_arq_cache_free(C); return -1; }
                    fid_r2[s] = (int)C->files.size();
                    C->files.push_back(pr2);
                }
            }
            char pre[160]; snprintf(pre, sizeof pre, "language_model.model.layers.%d.block_sparse_moe.experts.", L);
            for (int e = 0; e < K31_E; e++) {
                if (map->owner[L][e] != p) continue;
                pex_arq_loc& loc = C->loc[(size_t)L * K31_E + (size_t)e];
                if (loc.avail) continue;
                const std::string k0 = std::string(pre) + std::to_string(e) + ".w1.";
                int kind = 0;
                if (has_r2 && fr2[0].tensors.count(k0 + "r2") && fr2[0].tensors.count(k0 + "r2s")) kind = 2;
                else if (has_d1 && fd1[0].tensors.count(k0 + "d1") && fd1[0].tensors.count(k0 + "d1s")) kind = 1;
                if (!kind) continue;

                loc.avail = (uint8_t)kind;
                const char* td = (kind == 2) ? "r2" : "d1";
                const char* ts = (kind == 2) ? "r2s" : "d1s";
                for (int s = 0; s < 8; s++) {
                    const st_file& sf = (kind == 2) ? fr2[s] : fd1[s];
                    loc.file_id[s] = (kind == 2) ? fid_r2[s] : fid_d1[s];
                    for (int j = 0; j < 3; j++) {
                        const std::string kb = std::string(pre) + std::to_string(e) + "." + wn[j] + ".";
                        auto itd = sf.tensors.find(kb + td);
                        auto its = sf.tensors.find(kb + ts);
                        if (itd == sf.tensors.end() || its == sf.tensors.end()) {
                            fprintf(stderr, "pex-arq-cache: %s missing %s%s/%s\n", sf.path.c_str(), kb.c_str(), td, ts);
                            pex_arq_cache_free(C); return -1;
                        }
                        loc.d_off[s][j] = sf.data_base + itd->second.begin;
                        loc.s_off[s][j] = sf.data_base + its->second.begin;
                    }
                }
                l_cnt++;
                C->n_avail_experts++;
            }
        }
        if (l_cnt > 0) {
            C->active_layer[L] = 1;
            C->last_layer = L;
            attached_layers++;
        }
    }

    if (attached_layers == 0) { pex_arq_cache_free(C); return 0; }
    C->rc = is_ptcq ? K31_ARQ_RC_PAIR_TCQ : (has_any_r2 ? K31_ARQ_RC_TRELLIS_R2 : K31_ARQ_RC_TRELLIS);
    C->mult = (!is_ptcq && has_any_r2) ? 2 : 1;

    // Determine capacity in whole 8-slice experts from K31_PEX_ARQ_BUDGET_MB (or K31_PEX_ARQ_CAP_EXPERTS)
    const size_t bytes_per_exp = (size_t)8 * (size_t)C->mult * (
        (size_t)(2 * nbr_gu) * ((size_t)sw_gu * 4 + (size_t)ss_gu * 2) +
        (size_t)nbr_dn * ((size_t)sw_dn * 4 + (size_t)ss_dn * 2));
    int req_cap = 0;
    const char* e_cap = getenv("K31_PEX_ARQ_CAP_EXPERTS");
    const int explicit_cap = (e_cap && atoi(e_cap) > 0) ? 1 : 0;
    if (explicit_cap) {
        req_cap = atoi(e_cap);
    } else {
        const char* e_mb = getenv("K31_PEX_ARQ_BUDGET_MB");
        if (!e_mb || !*e_mb) e_mb = getenv("K31_ARQ_BUDGET_MB");
        const double mb = (e_mb && atof(e_mb) > 0.0) ? atof(e_mb) : 24000.0;
        req_cap = (int)((mb * 1024.0 * 1024.0) / (double)bytes_per_exp);
    }
    if (req_cap < 1) req_cap = 1;
    if (req_cap > C->n_avail_experts) req_cap = C->n_avail_experts;

    const int q_spare = C->async_mode ? (2 * C->promote_per_step) : 0;
    int cap_exp = req_cap;
    if (explicit_cap || req_cap < 32) {
        C->resident_cap_exp = req_cap;
        cap_exp = req_cap + q_spare;
    } else {
        cap_exp = req_cap;
        C->resident_cap_exp = (req_cap > q_spare + 1) ? (req_cap - q_spare) : 1;
    }
    C->cap_exp = cap_exp;
    {
        const char* e_age = getenv("K31_PEX_ARQ_MIN_AGE");
        if (!e_age || !*e_age) e_age = getenv("K31_ARQ_MIN_AGE");
        C->min_age = (e_age && *e_age) ? (atoi(e_age) > 0 ? atoi(e_age) : 0) : ((C->resident_cap_exp >= 32) ? 8 : 0);

        const char* e_rat = getenv("K31_PEX_ARQ_EVICT_RATIO");
        if (!e_rat || !*e_rat) e_rat = getenv("K31_ARQ_EVICT_RATIO");
        C->evict_ratio = (e_rat && *e_rat) ? (float)atof(e_rat) : ((C->resident_cap_exp >= 32) ? 1.35f : 1.0f);

        const char* e_asc = getenv("K31_PEX_ARQ_ADMIT_SCORE");
        if (!e_asc || !*e_asc) e_asc = getenv("K31_ARQ_ADMIT_SCORE");
        C->admit_score = (e_asc && *e_asc) ? (float)atof(e_asc) : ((C->resident_cap_exp >= 32) ? 1.90f : 0.0f);
    }

    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 16384) {
        rlim_t target = (rl.rlim_max < 65536) ? rl.rlim_max : (rlim_t)65536;
        if (target > rl.rlim_cur) { rl.rlim_cur = target; setrlimit(RLIMIT_NOFILE, &rl); }
    }
    C->fds.assign(C->files.size(), -1);
    for (size_t fi = 0; fi < C->files.size(); fi++) {
        C->fds[fi] = open(C->files[fi].c_str(), O_RDONLY | O_CLOEXEC);
        if (C->fds[fi] < 0) { pex_arq_cache_free(C); return -1; }
    }

    const int cap_gu = cap_exp * C->mult * 2 * nbr_gu;
    const int cap_dn = cap_exp * C->mult * nbr_dn;
    size_t arq_bytes = 0;
    for (int s = 0; s < 8; s++) {
        const size_t b_gd = (size_t)cap_gu * sw_gu * 4;
        const size_t b_gs = (size_t)cap_gu * ss_gu * 2;
        const size_t b_dd = (size_t)cap_dn * sw_dn * 4;
        const size_t b_ds = (size_t)cap_dn * ss_dn * 2;
        if (cudaMalloc((void**)&C->pool_gu_d1[s],  b_gd) != cudaSuccess ||
            cudaMalloc((void**)&C->pool_gu_d1s[s], b_gs) != cudaSuccess ||
            cudaMalloc((void**)&C->pool_dn_d1[s],  b_dd) != cudaSuccess ||
            cudaMalloc((void**)&C->pool_dn_d1s[s], b_ds) != cudaSuccess) {
            pex_arq_cache_free(C); return -1;
        }
        cudaMemset(C->pool_gu_d1s[s], 0, b_gs);
        cudaMemset(C->pool_dn_d1s[s], 0, b_ds);
        arq_bytes += b_gd + b_gs + b_dd + b_ds;
    }
    C->exp_stage_bytes = (bytes_per_exp + 4095u) & ~(size_t)4095u;
    const int n_stage = (C->promote_per_step > 1) ? C->promote_per_step : 1;
    C->h_stage_bytes = (size_t)n_stage * C->exp_stage_bytes;
    if (cudaMallocHost(&C->h_stage, C->h_stage_bytes) != cudaSuccess ||
        cudaMallocHost((void**)&C->h_rtab_patch, 256u * 8u * 34u * sizeof(int32_t)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&C->copy_s, cudaStreamNonBlocking) != cudaSuccess) {
        pex_arq_cache_free(C); return -1;
    }

    // Allocate per-layer rtabs initialized to -1 and attach shared global pool to T->t[L][s]
    std::vector<int32_t> neg_gu((size_t)K31_E * nbr_gu, -1);
    std::vector<int32_t> neg_dn((size_t)K31_E * nbr_dn, -1);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!C->active_layer[L]) continue;
        for (int s = 0; s < 8; s++) {
            for (int j = 0; j < 3; j++) {
                const size_t rtb = (size_t)K31_E * (j < 2 ? nbr_gu : nbr_dn) * sizeof(int32_t);
                if (cudaMalloc((void**)&T->arq_rtab[L][s][j], rtb) != cudaSuccess ||
                    cudaMemcpy(T->arq_rtab[L][s][j], j < 2 ? neg_gu.data() : neg_dn.data(), rtb, cudaMemcpyHostToDevice) != cudaSuccess) {
                    pex_arq_cache_free(C); return -1;
                }
                arq_bytes += rtb;
            }
            k31_arq_layer desc;
            memset(&desc, 0, sizeof desc);
            desc.rc = C->rc; desc.gn = 128; desc.nbr_gu = nbr_gu; desc.nbr_dn = nbr_dn;
            for (int j = 0; j < 3; j++) desc.rtab[j] = T->arq_rtab[L][s][j];
            desc.gu_pool = {C->pool_gu_d1[s], C->pool_gu_d1s[s], sw_gu, ss_gu, cap_gu};
            desc.dn_pool = {C->pool_dn_d1[s], C->pool_dn_d1s[s], sw_dn, ss_dn, cap_dn};
            if (k31_moe_layer_set_arq(&T->t[L][s], &desc) != K31_OK) {
                pex_arq_cache_free(C); return -1;
            }
        }
    }

    C->pool_bytes = arq_bytes;
    C->slots.assign((size_t)cap_exp, {0, 0, 0, 0, 0.0f, 0, 0, 0, 0, 0, 0});
    C->free_slots.reserve((size_t)cap_exp);
    for (int i = cap_exp - 1; i >= 0; i--) C->free_slots.push_back(i);
    C->exp_slot.assign((size_t)K31_LAYERS * K31_E, -1);
    C->exp_score.assign((size_t)K31_LAYERS * K31_E, 0.0f);
    C->exp_hits.assign((size_t)K31_LAYERS * K31_E, 0u);
    C->in_pending.assign((size_t)K31_LAYERS * K31_E, 0u);

    // Startup preload: either Soft-Pin (K31_PEX_ARQ_SOFTPIN_FILE / K31_ARQ_SOFTPIN_FILE, 100% resident capacity
    // with decaying seed scores + multiplicative KL w_hit) or legacy Hard-Pin (K31_PEX_ARQ_PIN_MASK / K31_PEX_ARQ_PIN_PCT).
    const char* sp_path = getenv("K31_PEX_ARQ_SOFTPIN_FILE");
    if (!sp_path || !*sp_path) sp_path = getenv("K31_ARQ_SOFTPIN_FILE");
    if (sp_path && *sp_path) {
        std::vector<float> rank_sc, seed_sc;
        if (pex_load_softpin_file(sp_path, &C->w_hit, &rank_sc, &seed_sc) != 0) {
            fprintf(stderr, "pex-arq-cache: bad K31_(PEX_)ARQ_SOFTPIN_FILE %s\n", sp_path);
            pex_arq_cache_free(C); return -1;
        }
        C->softpin_on = 1;
        C->slot_from_init.assign((size_t)cap_exp, 0);
        std::vector<pex_arq_cand> cands;
        cands.reserve((size_t)C->n_avail_experts);
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!C->active_layer[L]) continue;
            for (int e = 0; e < K31_E; e++) {
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!C->loc[k].avail) continue;
                cands.push_back({L, e, rank_sc[k]});
            }
        }
        std::sort(cands.begin(), cands.end(), pex_arq_cand_better);

        const int n_preload = ((int)cands.size() < C->resident_cap_exp) ? (int)cands.size() : C->resident_cap_exp;
        const char* hp_s = getenv("K31_PEX_ARQ_SOFTPIN_HARD_PCT");
        if (!hp_s || !*hp_s) hp_s = getenv("K31_ARQ_SOFTPIN_HARD_PCT");
        int hard_pct = (hp_s && *hp_s) ? atoi(hp_s) : 0;
        if (hard_pct < 0) hard_pct = 0;
        if (hard_pct > 100) hard_pct = 100;
        const int hard_n = (n_preload * hard_pct) / 100;

        for (int i = 0; i < n_preload && !C->free_slots.empty(); i++) {
            const int L = cands[(size_t)i].layer, e = cands[(size_t)i].expert;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const int slot_id = C->free_slots.back();
            C->free_slots.pop_back();
            const int is_k2 = (C->loc[k].avail == 2) ? 1 : 0;
            const int stg = i % n_stage;
            uint64_t rb = 0;
            if (pex_arq_upload_expert_data(C, L, e, slot_id, stg, C->copy_s, &rb) ||
                pex_arq_patch_rtab_expert(T, C, L, e, slot_id, is_k2, C->copy_s)) {
                pex_arq_cache_free(C); return -1;
            }
            C->stat_nvme_bytes += rb;
            C->exp_slot[k] = slot_id;
            const uint8_t is_hard = (i < hard_n) ? 1 : 0;
            const float init_pr = is_hard ? 1e9f : (seed_sc[k] > 0.01f ? seed_sc[k] : 0.01f);
            if (is_hard) {
                C->n_pinned++;
            } else {
                C->exp_score[k] = init_pr;
                C->slot_from_init[(size_t)slot_id] = 1;
                C->n_init_soft++;
            }
            C->slots[(size_t)slot_id] = {L, e, 1, is_hard, init_pr, 0, 0, 0, 0, 0, 0};
            if (((i + 1) % n_stage) == 0) cudaStreamSynchronize(C->copy_s);
        }
        if (cudaStreamSynchronize(C->copy_s) != cudaSuccess) { pex_arq_cache_free(C); return -1; }
    } else {
        const char* pin_mask_path = getenv("K31_PEX_ARQ_PIN_MASK");
        const char* pin_pct_s = getenv("K31_PEX_ARQ_PIN_PCT");
        const int pin_pct = (pin_pct_s && atoi(pin_pct_s) > 0) ? atoi(pin_pct_s) : 0;
        if ((pin_mask_path && *pin_mask_path) || pin_pct > 0) {
            std::vector<uint8_t> pmask((size_t)K31_LAYERS * K31_E, 0);
            int max_pin = C->resident_cap_exp;
            if (pin_mask_path && *pin_mask_path) {
                FILE* f = fopen(pin_mask_path, "rb");
                const bool ok = f && fread(pmask.data(), 1, pmask.size(), f) == pmask.size();
                if (f) fclose(f);
                if (!ok) { fprintf(stderr, "pex-arq-cache: bad K31_PEX_ARQ_PIN_MASK %s\n", pin_mask_path); pex_arq_cache_free(C); return -1; }
            } else {
                max_pin = (C->resident_cap_exp * pin_pct) / 100;
                if (max_pin > C->resident_cap_exp) max_pin = C->resident_cap_exp;
                memset(pmask.data(), 1, pmask.size());
            }
            for (int L = 1; L < K31_LAYERS && C->n_pinned < max_pin && !C->free_slots.empty(); L++) {
                if (!C->active_layer[L]) continue;
                for (int e = 0; e < K31_E && C->n_pinned < max_pin && !C->free_slots.empty(); e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (!pmask[k] || !C->loc[k].avail) continue;
                    const int slot_id = C->free_slots.back();
                    C->free_slots.pop_back();
                    const int is_k2 = (C->loc[k].avail == 2) ? 1 : 0;
                    const int stg = C->n_pinned % n_stage;
                    uint64_t rb = 0;
                    if (pex_arq_upload_expert_data(C, L, e, slot_id, stg, C->copy_s, &rb) ||
                        pex_arq_patch_rtab_expert(T, C, L, e, slot_id, is_k2, C->copy_s)) {
                        pex_arq_cache_free(C); return -1;
                    }
                    C->stat_nvme_bytes += rb;
                    C->exp_slot[k] = slot_id;
                    C->slots[(size_t)slot_id] = {L, e, 1, 1, 1e9f, 0, 0, 0, 0, 0, 0};
                    C->n_pinned++;
                    if ((C->n_pinned % n_stage) == 0) cudaStreamSynchronize(C->copy_s);
                }
            }
            if (cudaStreamSynchronize(C->copy_s) != cudaSuccess) { pex_arq_cache_free(C); return -1; }
        }
    }
    C->n_active_exp = C->n_pinned + C->n_init_soft;
    for (int i = 0; i < cap_exp; i++) {
        if (!C->slots[(size_t)i].pinned) C->dyn_slots.push_back(i);
    }
    for (size_t fi = 0; fi < C->fds.size(); fi++) {
        if (C->fds[fi] >= 0) posix_fadvise(C->fds[fi], 0, 0, POSIX_FADV_DONTNEED);
    }

    if (C->async_mode) {
        if (cudaEventCreateWithFlags(&C->bg_ev, cudaEventDisableTiming) != cudaSuccess ||
            pthread_create(&C->bg_th, 0, pex_arq_bg_worker, C) != 0) {
            pex_arq_cache_free(C); return -1;
        }
        C->bg_started = 1;
    }

    T->n_arq = attached_layers;
    T->bytes += arq_bytes;
    T->arq_cache = C;
    fprintf(stderr, "pex p%d: ARQ Mode A CACHE ready (%d layers, async=%d, avail=%d exp, cap=%d exp [res=%d, %.1f MB VRAM], pinned=%d, softpin=%d [init=%d], promote/step=%d, admit_hits=%d from %s)\n",
            p, attached_layers, C->async_mode, C->n_avail_experts, C->cap_exp, C->resident_cap_exp, (double)arq_bytes / (1024.0 * 1024.0),
            C->n_pinned, C->softpin_on, C->n_init_soft, C->promote_per_step, C->admit_min_hits, arq_dir);
    return 0;
}

int pex_arq_on_req(k31_pex_tables* T, int L, const int32_t* ridx, int M, cudaStream_t s) {
    if (!T || !T->arq_cache || L < 1 || L >= K31_LAYERS || !ridx || M <= 0) return 0;
    k31_pex_arq_cache* C = T->arq_cache;
    std::lock_guard<std::mutex> lk(C->mu);
    const int is_dec = (M <= 16) ? 1 : 0;
    if (C->active_layer[L]) {
        const int P = M * K31_TOPK;
        if (!is_dec) {
            // Proposal A (1): Prefill (M > 16) is read-only for cache scoring/promotion so uniform prefill chunks
            // never pollute decode scores or flush warm decode dynamic slots.
            for (int i = 0; i < P; i++) {
                const int e = ridx[i];
                if (e < 0 || e >= K31_E) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!C->loc[k].avail) continue;
                const int sl = C->exp_slot[k];
                if (sl >= 0) {
                    C->stat_pf_hits++;
                    if (!C->slots[(size_t)sl].pinned) C->slots[(size_t)sl].post_pf_hits++;
                } else {
                    C->stat_pf_misses++;
                }
            }
            return 0;
        }
        // Proposal A (3): Match TP8 row-multiplicity scoring (no within-request seen[e] dedup) so experts
        // shared across multiple tokens in the step accumulate higher score than one-off draft picks.
        for (int i = 0; i < P; i++) {
            const int e = ridx[i];
            if (e < 0 || e >= K31_E) continue;
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (!C->loc[k].avail) continue;
            C->exp_score[k] += C->softpin_on ? C->w_hit[k] : 1.0f;
            C->exp_hits[k]++;
            const int sl = C->exp_slot[k];
            if (sl >= 0) {
                C->stat_hits++;
                pex_arq_slot& ent = C->slots[(size_t)sl];
                if (ent.pinned) {
                    C->stat_dec_pin_hits++;
                } else {
                    if (C->softpin_on && (size_t)sl < C->slot_from_init.size() && C->slot_from_init[(size_t)sl])
                        C->stat_dec_pin_hits++;
                    else
                        C->stat_dec_dyn_hits++;
                    ent.post_row_hits++;
                    if (ent.last_dec_hit_step != C->dec_steps + 1) {
                        ent.post_dec_hits++;
                        ent.last_dec_hit_step = C->dec_steps + 1;
                    }
                }
                ent.priority = C->exp_score[k];
                ent.last_step = C->step_num;
            } else {
                C->stat_misses++;
                C->stat_dec_misses++;
                if (sl == -1 && !C->in_pending[k]) {
                    C->in_pending[k] = 1;
                    C->pending_cold.push_back({L, e, C->exp_score[k]});
                }
            }
        }
    }
    if (is_dec && L == C->last_layer) {
        return pex_arq_step_end_locked(C, T, s, 1);
    }
    return 0;
}

int pex_arq_step_end(k31_pex_tables* T, cudaStream_t s) {
    if (!T || !T->arq_cache) return 0;
    k31_pex_arq_cache* C = T->arq_cache;
    std::lock_guard<std::mutex> lk(C->mu);
    return pex_arq_step_end_locked(C, T, s);
}

void pex_arq_print_stats(const k31_pex_tables* T) {
    if (!T || !T->arq_cache) return;
    pex_arq_print_stats_locked(T->arq_cache);
}

int pex_arq_stats(const k31_pex_tables* T, uint64_t* hits, uint64_t* misses, uint64_t* promotes, uint64_t* evictions, uint64_t* nvme_bytes) {
    if (!T || !T->arq_cache) return -1;
    const k31_pex_arq_cache* C = T->arq_cache;
    if (hits) *hits = C->stat_hits;
    if (misses) *misses = C->stat_misses;
    if (promotes) *promotes = C->stat_promotes;
    if (evictions) *evictions = C->stat_evictions;
    if (nvme_bytes) *nvme_bytes = C->stat_nvme_bytes;
    return 0;
}

int pex_tables_load(k31_pex_tables* T, const char* dir, int p, const k31_pex_map* map) {
    memset(T, 0, sizeof *T);
    snprintf(T->dir, sizeof T->dir, "%s", dir); T->pex = p;      // pex_node_bits
    // K31_XMIX=<file> (tests; host/model.cpp): u8 [93][896], 1 = MXFP4. A layer's owned experts all MXFP4:
    // the q files (as an MXFP4 pack); all EXL3: the s files; both: pex_layer_load_mixed. The directory holds both forms.
    static uint8_t xmix[K31_LAYERS][K31_E]; int xmix_on = 0;
    {
        const char* xm = getenv("K31_XMIX");
        if (xm && *xm) {
            FILE* f = fopen(xm, "rb");
            const bool ok = f && fread(xmix, 1, sizeof xmix, f) == sizeof xmix && fgetc(f) == EOF;
            if (f) fclose(f);
            if (!ok) { fprintf(stderr, "pex: K31_XMIX: %s is not %zu bytes\n", xm, sizeof xmix); return -1; }
            xmix_on = 1;
        }
    }
    const size_t PIN = (size_t)64 << 20;
    void* pin = 0;
    PEX_CU(cudaMallocHost(&pin, PIN));
    std::vector<k31_moe_expert> h(K31_E);
    const char* wn[3] = {"w1", "w3", "w2"};          // k31_moe_expert order
    int err = 0;
    for (int L = 1; L < K31_LAYERS && !err; L++) {
        int any = 0;
        for (int e = 0; e < K31_E; e++) any |= map->owner[L][e] == p;
        if (!any) continue;
        T->have[L] = 1;
        if (pex_dir3()) {      // a placement: key by key from the parts' files and its own (the others load whole files)
            static const uint8_t none[K31_E] = {0};
            if (pex_layer_load_mixed(T, dir, p, map, L, xmix_on ? xmix[L] : none, pin, PIN)) err++;
            continue;
        }
        if (xmix_on) {      // (K31_XMIX) the form of the owned experts decides (with K31_LIVE_MIX=1, always load mixed-ready)
            if (livemix_want()) { if (pex_layer_load_mixed(T, dir, p, map, L, xmix[L], pin, PIN)) err++; continue; }
            int nmx = 0, nx3 = 0;
            for (int e = 0; e < K31_E; e++) if (map->owner[L][e] == p) { if (xmix[L][e]) nmx++; else nx3++; }
            if (nmx && nx3) { if (pex_layer_load_mixed(T, dir, p, map, L, xmix[L], pin, PIN)) err++; continue; }
            if (nmx) { if (pex_layer_load_mx4(T, dir, p, map, L, pin, PIN)) err++; continue; }
            // all EXL3: the slice files below
        } else {   // an MXFP4 layer (no EXL3 slice file s0): tools/mx4_pack.py's files
            char p0[512]; pex_fpath(p0, sizeof p0, dir, p, L, 's', 0);
            if (access(p0, R_OK)) { if (pex_layer_load_mx4(T, dir, p, map, L, pin, PIN)) err++; continue; }
        }
        for (int s = 0; s < 8 && !err; s++) {
            char path[512]; pex_fpath(path, sizeof path, dir, p, L, 's', s);
            st_file f;
            if (st_open(path, &f)) { fprintf(stderr, "pex: cannot open %s\n", path); err++; break; }
            if (cudaMalloc(&T->buf[L][s], (size_t)f.data_bytes) != cudaSuccess ||
                st_load_data(&f, T->buf[L][s], pin, PIN)) { fprintf(stderr, "pex: cannot load %s\n", path); err++; break; }
            T->bytes += (size_t)f.data_bytes;
            memset(h.data(), 0, h.size() * sizeof h[0]);
            int K = 0;
            for (int e = 0; e < K31_E && !err; e++) {
                if (map->owner[L][e] != p) continue;
                for (int j = 0; j < 3; j++) {
                    char kb[160]; snprintf(kb, sizeof kb, "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s.", L, e, wn[j]);
                    std::string k = kb;
                    auto t = f.tensors.find(k + "trellis"), u = f.tensors.find(k + "suh"), v = f.tensors.find(k + "svh");
                    if (t == f.tensors.end() || u == f.tensors.end() || v == f.tensors.end() || t->second.shape.size() != 3) {
                        fprintf(stderr, "pex: %s: expert %d %s missing\n", path, e, wn[j]); err++; break;
                    }
                    const int kk = (int)t->second.shape[0] * 16, nn = (int)t->second.shape[1] * 16, KK = (int)t->second.shape[2] / 16;
                    const int want_k = j < 2 ? K31_D : K31_I_R, want_n = j < 2 ? K31_I_R : K31_D;
                    if (kk != want_k || nn != want_n || (K && KK != K) || KK < 2 || KK > 4) {
                        fprintf(stderr, "pex: %s: expert %d %s shape %dx%d K%d\n", path, e, wn[j], kk, nn, KK); err++; break;
                    }
                    K = KK;
                    uint8_t* b = (uint8_t*)T->buf[L][s];
                    h[e].tr[j] = (const int16_t*)(b + t->second.begin);
                    h[e].suh[j] = (const __half*)(b + u->second.begin);
                    h[e].svh[j] = (const __half*)(b + v->second.begin);
                    if (((uintptr_t)h[e].tr[j] | (uintptr_t)h[e].suh[j] | (uintptr_t)h[e].svh[j]) & 3) { fprintf(stderr, "pex: %s: misaligned\n", path); err++; break; }
                }
            }
            if (err) break;
            k31_moe_expert* dtab = 0;
            if (cudaMalloc((void**)&dtab, h.size() * sizeof h[0]) != cudaSuccess ||
                cudaMemcpy(dtab, h.data(), h.size() * sizeof h[0], cudaMemcpyHostToDevice) != cudaSuccess) { err++; break; }
            k31_moe_layer* t = &T->t[L][s];
            memset(t, 0, sizeof *t);
            t->experts = dtab; t->n_experts = K31_E; t->d = K31_D; t->i = K31_I_R; t->K = K;
            t->skip = 1;                                   // non-owned experts are absent: their slots come as -1
            // prefill pair plane as on the TP ranks (host/model.cpp): int8 by default, K31_MOE_PLANE8=0 fp16, K31_MOE_PLANE16=0 fp32
            { const char* p16 = getenv("K31_MOE_PLANE16"); t->plane16 = !(p16 && !strcmp(p16, "0"));
              const char* p8 = getenv("K31_MOE_PLANE8"); if (t->plane16 && !(p8 && !strcmp(p8, "0"))) t->plane16 = 2; }
        }
    }
    if (!err) {
        const char* arq_dir = getenv("K31_PEX_ARQ_DIR");
        if (!arq_dir || !*arq_dir) arq_dir = getenv("K31_ARQ_DIR");
        if (arq_dir && *arq_dir) {
            const char* mode = getenv("K31_PEX_ARQ_MODE");
            if (!mode || !*mode) mode = getenv("K31_ARQ_MODE");
            if (mode && !strcmp(mode, "cache")) {
                if (pex_tables_attach_arq_cache(T, arq_dir, p, map)) err++;
            } else {
                if (pex_tables_attach_arq(T, arq_dir, p, map, pin, PIN)) err++;
            }
        }
        if (!err && xmix_on && livemix_want()) {
            if (livemix_pex_init(T, dir, p, map)) err++;
        }
    }
    cudaFreeHost(pin);
    if (err) { pex_tables_free(T); return -1; }
    return 0;
}

// -------------------------------------------------------------------------------------------------------- kernels
__global__ void pex_k_mask_tp(const int32_t* __restrict__ ridx, const int8_t* __restrict__ own, int P, int32_t* __restrict__ out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        out[i] = (e >= 0 && own[e] >= 0) ? -1 : e;
    }
}
__global__ void pex_k_mask_own(const int32_t* __restrict__ ridx, const int8_t* __restrict__ own, int p, int P, int32_t* __restrict__ out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        out[i] = (e >= 0 && own[e] == p) ? e : -1;
    }
}
// req = header (16 B) | lat [M][D] bf16 | ridx [M][16] int32 | rw [M][16] fp32, copied as 16-byte words
__global__ void pex_k_pack(uint4* __restrict__ req, int L, int M, const uint4* __restrict__ lat, const uint4* __restrict__ ridx,
                           const uint4* __restrict__ rw) {
    const int nl = M * K31_D * 2 / 16, ni = M * K31_TOPK * 4 / 16;
    if (blockIdx.x == 0 && threadIdx.x == 0) req[0] = make_uint4(K31_PEX_MAGIC, (unsigned)L, (unsigned)M, 0u);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nl + 2 * ni; i += gridDim.x * blockDim.x)
        req[1 + i] = i < nl ? lat[i] : i < nl + ni ? ridx[i - nl] : rw[i - nl - ni];
}
// the same request written straight into the link's pinned send area, and cond[0] = 1 if a slot routes to node p
__global__ void pex_k_pack_cond(uint4* __restrict__ req, int L, int M, const uint4* __restrict__ lat, const uint4* __restrict__ ridx,
                                const uint4* __restrict__ rw, const int8_t* __restrict__ own, int p, uint32_t* __restrict__ cond) {
    const int nl = M * K31_D * 2 / 16, ni = M * K31_TOPK * 4 / 16;
    if (blockIdx.x == 0) {
        __shared__ int any;
        if (threadIdx.x == 0) { any = 0; req[0] = make_uint4(K31_PEX_MAGIC, (unsigned)L, (unsigned)M, 0u); }
        __syncthreads();
        const int32_t* r = reinterpret_cast<const int32_t*>(ridx);
        for (int i = threadIdx.x; i < M * K31_TOPK; i += blockDim.x) { const int e = r[i]; if (e >= 0 && own[e] == p) any = 1; }
        __syncthreads();
        if (threadIdx.x == 0) *cond = any ? 1u : 0u;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nl + 2 * ni; i += gridDim.x * blockDim.x)
        req[1 + i] = i < nl ? lat[i] : i < nl + ni ? ridx[i - nl] : rw[i - nl - ni];
}
// the rows in [row_begin, row_end) with a slot of node p, in row order -> rows[0 .. *cnt):
// one block of 1024 threads, each a contiguous run of rows, then a block scan of the runs' counts
__global__ void __launch_bounds__(1024) pex_k_rows_range(const int32_t* __restrict__ ridx, const int8_t* __restrict__ own, int p,
                                                         int row_begin, int row_end, int32_t* __restrict__ rows, int32_t* __restrict__ cnt) {
    __shared__ int ws[32];
    const int span = row_end > row_begin ? row_end - row_begin : 0;
    const int t = threadIdx.x, per = (span + 1023) / 1024;
    const int r0 = row_begin + t * per, r1 = r0 + per < row_end ? r0 + per : row_end;
    int c = 0;
    for (int m = r0; m < r1; m++) {
        int any = 0;
        for (int q = 0; q < K31_TOPK; q++) { const int e = ridx[m * K31_TOPK + q]; any |= e >= 0 && own[e] == p; }
        c += any;
    }
    int x = c;      // inclusive scan in the warp, then over the warps
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if ((t & 31) >= o) x += y; }
    if ((t & 31) == 31) ws[t >> 5] = x;
    __syncthreads();
    if (t < 32) { int w = ws[t]; for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, w, o); if (t >= o) w += y; } ws[t] = w; }
    __syncthreads();
    int base = x - c + ((t >> 5) ? ws[(t >> 5) - 1] : 0);
    for (int m = r0; m < r1; m++) {
        int any = 0;
        for (int q = 0; q < K31_TOPK; q++) { const int e = ridx[m * K31_TOPK + q]; any |= e >= 0 && own[e] == p; }
        if (any) rows[base++] = m;
    }
    if (t == 1023) *cnt = ws[31];
}
// header {magic, L, n, flags} + the n rows' latents, routing and weights (the request layout of n rows)
__global__ void pex_k_pack_rows(uint4* __restrict__ req, int L, int n, uint32_t flags, const uint4* __restrict__ lat,
                                const uint4* __restrict__ ridx, const uint4* __restrict__ rw, const int32_t* __restrict__ rows) {
    const int LW = K31_D * 2 / 16, RW = K31_TOPK * 4 / 16, per = LW + 2 * RW;
    if (blockIdx.x == 0 && threadIdx.x == 0) req[0] = make_uint4(K31_PEX_MAGIC, (unsigned)L, (unsigned)n, flags);
    uint4* ol = req + 1; uint4* oi = ol + (size_t)n * LW; uint4* ow = oi + (size_t)n * RW;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)n * per; i += (size_t)gridDim.x * blockDim.x) {
        const size_t k = i / per; const int c = (int)(i - k * per); const size_t m = (size_t)rows[k];
        if (c < LW) ol[k * LW + c] = lat[m * LW + c];
        else if (c < LW + RW) oi[k * RW + c - LW] = ridx[m * RW + c - LW];
        else ow[k * RW + c - LW - RW] = rw[m * RW + c - LW - RW];
    }
}
// Zero-host-sync compact pack (+ optional piggybacked Stateless Co-Compute xn slice): reads *cnt_d directly on GPU
__global__ void __launch_bounds__(256) pex_k_pack_rows_dyn(uint4* __restrict__ req, int L, const int32_t* __restrict__ cnt_d,
                                                           uint32_t flags, const uint4* __restrict__ lat,
                                                           const uint4* __restrict__ ridx, const uint4* __restrict__ rw,
                                                           const int32_t* __restrict__ rows,
                                                           const uint4* __restrict__ cc_xn, int cc_m) {
    __shared__ int sh_n;
    if (threadIdx.x == 0) {
        const int c = *cnt_d;
        const int n = c > 0 ? c : 0;
        sh_n = n;
        if (blockIdx.x == 0) req[0] = make_uint4(K31_PEX_MAGIC, (unsigned)L, (unsigned)n, flags);
    }
    __syncthreads();
    const int n = sh_n;
    const int LW = K31_D * 2 / 16, RW = K31_TOPK * 4 / 16, per = LW + 2 * RW, HW = K31_H * 2 / 16;
    const size_t pex_w = (size_t)n * per, cc_w = cc_m > 0 ? (size_t)cc_m * HW : 0, tot = pex_w + cc_w;
    if (tot == 0) return;
    uint4* ol = req + 1; uint4* oi = ol + (size_t)n * LW; uint4* ow = oi + (size_t)n * RW;
    uint4* ox = ol + pex_w;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += (size_t)gridDim.x * blockDim.x) {
        if (i < pex_w) {
            const size_t k = i / per; const int c = (int)(i - k * per); const size_t m = (size_t)rows[k];
            if (c < LW) ol[k * LW + c] = lat[m * LW + c];
            else if (c < LW + RW) oi[k * RW + c - LW] = ridx[m * RW + c - LW];
            else ow[k * RW + c - LW - RW] = rw[m * RW + c - LW - RW];
        } else {
            ox[i - pex_w] = cc_xn[i - pex_w];
        }
    }
}
__global__ void pex_k_scatter_add(float4* __restrict__ y, const float4* __restrict__ x, const int32_t* __restrict__ rows, int n) {
    const int D4 = K31_D / 4;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)n * D4; i += (size_t)gridDim.x * blockDim.x) {
        const size_t k = i / D4; const int c = (int)(i - k * D4);
        float4 a = y[(size_t)rows[k] * D4 + c]; const float4 b = x[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        y[(size_t)rows[k] * D4 + c] = a;
    }
}
__global__ void pex_k_add(float4* __restrict__ y, const float4* __restrict__ x, size_t n4) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float4 a = y[i]; const float4 b = x[i];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        y[i] = a;
    }
}

int pex_mask_tp(const int32_t* ridx, const int8_t* owner_L, int P, int32_t* ridx_tp, cudaStream_t s) {
    pex_k_mask_tp<<<(P + 255) / 256, 256, 0, s>>>(ridx, owner_L, P, ridx_tp);
    PEX_CU(cudaGetLastError()); return 0;
}
int pex_mask_own(const int32_t* ridx, const int8_t* owner_L, int p, int P, int32_t* ridx_p, cudaStream_t s) {
    pex_k_mask_own<<<(P + 255) / 256, 256, 0, s>>>(ridx, owner_L, p, P, ridx_p);
    PEX_CU(cudaGetLastError()); return 0;
}
int pex_pack_req(uint8_t* req, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, cudaStream_t s) {
    if (((uintptr_t)req | (uintptr_t)lat | (uintptr_t)ridx | (uintptr_t)rw) & 15) return -1;
    const int n = (M * K31_PEX_ROW) / 16;
    pex_k_pack<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, s>>>((uint4*)req, L, M, (const uint4*)lat, (const uint4*)ridx, (const uint4*)rw);
    PEX_CU(cudaGetLastError()); return 0;
}
int pex_add_f32(float* y, const float* x, size_t n, cudaStream_t s) {
    if ((n & 3) || (((uintptr_t)y | (uintptr_t)x) & 15)) return -1;
    const size_t n4 = n / 4; const int b = (int)((n4 + 255) / 256 < 128 ? (n4 + 255) / 256 : 128);
    pex_k_add<<<b, 256, 0, s>>>((float4*)y, (const float4*)x, n4);
    PEX_CU(cudaGetLastError()); return 0;
}

__global__ void pex_k_sum8(float4* __restrict__ y, const float4* __restrict__ a0, const float4* __restrict__ a1, const float4* __restrict__ a2,
                           const float4* __restrict__ a3, const float4* __restrict__ a4, const float4* __restrict__ a5,
                           const float4* __restrict__ a6, const float4* __restrict__ a7, size_t n4) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4* a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
        float4 v = a[0][i];
#pragma unroll
        for (int r = 1; r < 8; r++) { const float4 b = a[r][i]; v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w; }
        y[i] = v;
    }
}
int pex_tables_par(k31_pex_tables* T) { return pex_tables_par_rows(T, K31_PEX_MROWS); }
int pex_tables_par_rows(k31_pex_tables* T, int rows) {
    if (rows < K31_PEX_MROWS) rows = K31_PEX_MROWS;
    const size_t wb = pex_tables_ws_bytes(T, rows);
    // T->py[0..7] is only written by decode/non-multi paths (M <= K31_PEX_MROWS when K31_PEX_MULTI=1), saving 906 MB VRAM on Pendants.
    const int py_rows = (getenv("K31_PEX_MULTI") && !strcmp(getenv("K31_PEX_MULTI"), "0")) ? rows : K31_PEX_MROWS;
    T->pws_bytes = wb;
    PEX_CU(cudaEventCreateWithFlags(&T->ev_fork, cudaEventDisableTiming));
    for (int r = 0; r < 8; r++) {
        PEX_CU(cudaStreamCreateWithFlags(&T->ps[r], cudaStreamNonBlocking));
        if (T->n_mix1 && k31_moe_mix_prepare(T->ps[r])) return -1;      // side stream, before any capture
        PEX_CU(cudaEventCreateWithFlags(&T->ev_join[r], cudaEventDisableTiming));
        PEX_CU(cudaMalloc(&T->pws[r], wb + 256));
        PEX_CU(cudaMalloc((void**)&T->py[r], (size_t)py_rows * K31_D * 4));
    }
    T->par = 1; T->par_rows = rows;
    return 0;
}
size_t pex_tables_ws_bytes(const k31_pex_tables* T, int rows) {
    size_t wb = 0;
    for (int L = 1; L < K31_LAYERS; L++) if (T->have[L]) {
        size_t w = k31_moe_workspace_bytes(&T->t[L][0], rows); if (w > wb) wb = w;
        if (T->mixed[L]) { w = k31_moe_workspace_bytes(&T->t2[L][0], rows); if (w > wb) wb = w; }      // (K31_XMIX)
    }
    return wb;
}
// the calling thread's scratch for the mixed layers (pexd: one link thread a stream)
static thread_local int32_t *mix_ra = 0, *mix_rb = 0;
static thread_local float* mix_y = 0;
static thread_local int mix_rows = 0;
int pex_mix_buffers(const k31_pex_tables* T, int rows) {
    if (!T->n_mixed || rows <= mix_rows) return 0;
    if (mix_ra) { cudaFree(mix_ra); cudaFree(mix_rb); cudaFree(mix_y); mix_ra = mix_rb = 0; mix_y = 0; mix_rows = 0; }
    PEX_CU(cudaMalloc((void**)&mix_ra, (size_t)rows * K31_TOPK * 4));
    PEX_CU(cudaMalloc((void**)&mix_rb, (size_t)rows * K31_TOPK * 4));
    PEX_CU(cudaMalloc((void**)&mix_y, (size_t)rows * K31_D * 4));
    mix_rows = rows;
    return 0;
}
__global__ void pex_k_mix_split(const int32_t* __restrict__ ridx, const uint8_t* __restrict__ mx, int P, int32_t* __restrict__ ra, int32_t* __restrict__ rb) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        const int e = ridx[i];
        const int b = e >= 0 && e < K31_E && mx[e];
        ra[i] = b ? -1 : e; rb[i] = b ? e : -1;
    }
}
extern "C" int k31_moe_experts_multi_split2_bf16(const k31_moe_layer* const* Ls, int n, const __nv_bfloat16* lat, const int32_t* ridx,
                                                 const float* rw, int M, __nv_bfloat16* out0, int M0, __nv_bfloat16* out1,
                                                 void* const* ws, size_t ws_bytes, const cudaStream_t* ss, cudaStream_t s0,
                                                 const cudaEvent_t* evs);

// one table set (tab[0..7]: the 8 slices) on the node's own routing ridx_p (its experts, the rest -1)
static int pex_run(const k31_pex_tables* T, const k31_moe_layer* tab, int L, const __nv_bfloat16* lat, const int32_t* ridx_p,
                   const float* rw, int M, float* y, float* ytmp, void* ws, size_t ws_bytes, cudaStream_t s) {
    // prefill: one route for the 8 slices, their gate/up + down side by side, one combine over the 8 planes
    // (k31_moe_experts_multi: the same bits as the 8 calls and the sum below); K31_PEX_MULTI=0: the 8 whole calls
    static int multi_env = -1; if (multi_env < 0) multi_env = getenv("K31_PEX_MULTI") ? atoi(getenv("K31_PEX_MULTI")) : 1;
    if (T->par && !T->whole && M > K31_PEX_MROWS && M <= T->par_rows && multi_env) {
        const k31_moe_layer* Ls[8]; void* wss[8]; cudaEvent_t evs[9]; cudaStream_t ps_eff[8];
        evs[0] = T->ev_fork;
        for (int r = 0; r < 8; r++) { Ls[r] = &tab[r]; wss[r] = T->pws[r]; evs[1 + r] = T->ev_join[r]; ps_eff[r] = (r == 0) ? s : T->ps[r]; }
        if (k31_moe_experts_multi(Ls, 8, lat, ridx_p, rw, M, y, wss, T->pws_bytes, ps_eff, s, evs) == 0) return 0;
        fprintf(stderr, "pex: L%d M%d multi-slice call failed, the 8 calls instead\n", L, M);
        multi_env = 0;
    }
    // decode: K31_PEX_DMULTI=2 (default): one route for the 8
    // slices (k31_moe_experts_multi_dec, the routed experts touched a block a slice) and one combine over the 8 planes (a warp
    // a slice, then the slices added in order): a 1-row request 144.0 -> 139.1 us on the GPU, 4-row steps -1.6 ms; 1: the one
    // route, each slice's own combine, the sum below (142.3 us); 0: every slice its own route and combine as before. The same bits
    static int dmulti = -1; if (dmulti < 0) dmulti = getenv("K31_PEX_DMULTI") ? atoi(getenv("K31_PEX_DMULTI")) : 2;
    if (T->par && !T->whole && M <= K31_PEX_MROWS && M <= T->par_rows && dmulti > 0) {
        const k31_moe_layer* Ls[8]; void* wss[8]; cudaEvent_t evs[9]; float* ys[8];
        evs[0] = T->ev_fork;
        for (int r = 0; r < 8; r++) { Ls[r] = &tab[r]; wss[r] = T->pws[r]; evs[1 + r] = T->ev_join[r]; ys[r] = T->py[r]; }
        const int comb = dmulti >= 2;
        if (k31_moe_experts_multi_dec(Ls, 8, lat, ridx_p, rw, M, y, ys, wss, T->pws_bytes, T->ps, s, evs, comb) == 0) {
            if (comb) return 0;
            const size_t n4 = (size_t)M * K31_D / 4; const int b = (int)((n4 + 255) / 256 < 384 ? (n4 + 255) / 256 : 384);
            pex_k_sum8<<<b, 256, 0, s>>>((float4*)y, (const float4*)T->py[0], (const float4*)T->py[1], (const float4*)T->py[2], (const float4*)T->py[3],
                                         (const float4*)T->py[4], (const float4*)T->py[5], (const float4*)T->py[6], (const float4*)T->py[7], n4);
            PEX_CU(cudaGetLastError());
            return 0;
        }
        fprintf(stderr, "pex: L%d M%d decode multi-slice call failed, the 8 calls instead\n", L, M);
        dmulti = 0;
    }
    if (T->par && !T->whole && M <= (multi_env ? K31_PEX_MROWS : T->par_rows)) {      // the 8 slices side by side, then the sum in slice order (same bits as below)
        PEX_CU(cudaEventRecord(T->ev_fork, s));
        for (int r = 0; r < 8; r++) {
            PEX_CU(cudaStreamWaitEvent(T->ps[r], T->ev_fork, 0));
            if (k31_moe_experts_dev(&tab[r], lat, ridx_p, rw, M, T->py[r], T->pws[r], T->pws_bytes, T->ps[r])) {
                fprintf(stderr, "pex: L%d slice %d experts failed\n", L, r); return -1;
            }
            PEX_CU(cudaEventRecord(T->ev_join[r], T->ps[r]));
            PEX_CU(cudaStreamWaitEvent(s, T->ev_join[r], 0));
        }
        const size_t n4 = (size_t)M * K31_D / 4; const int b = (int)((n4 + 255) / 256 < 384 ? (n4 + 255) / 256 : 384);
        pex_k_sum8<<<b, 256, 0, s>>>((float4*)y, (const float4*)T->py[0], (const float4*)T->py[1], (const float4*)T->py[2], (const float4*)T->py[3],
                                     (const float4*)T->py[4], (const float4*)T->py[5], (const float4*)T->py[6], (const float4*)T->py[7], n4);
        PEX_CU(cudaGetLastError());
        return 0;
    }
    if (T->whole) {                     // the whole experts in one call (sum over the 3072 inputs of w2 in one pass)
        if (k31_moe_experts_dev(&T->w[L], lat, ridx_p, rw, M, y, ws, ws_bytes, s)) { fprintf(stderr, "pex: L%d whole experts failed\n", L); return -1; }
        return 0;
    }
    for (int r = 0; r < 8; r++) {       // slice order = TP rank order: y = ((y0 + y1) + y2) ...
        if (k31_moe_experts_dev(&tab[r], lat, ridx_p, rw, M, r ? ytmp : y, ws, ws_bytes, s)) {
            fprintf(stderr, "pex: L%d slice %d experts failed\n", L, r); return -1;
        }
        if (r && pex_add_f32(y, ytmp, (size_t)M * K31_D, s)) return -1;
    }
    return 0;
}
int pex_compute(const k31_pex_tables* T, int L, const int8_t* owner_L, int p, const __nv_bfloat16* lat, const int32_t* ridx,
                const float* rw, int M, float* y, float* ytmp, int32_t* ridx_p, void* ws, size_t ws_bytes, cudaStream_t s) {
    if (!T->have[L]) { PEX_CU(cudaMemsetAsync(y, 0, (size_t)M * K31_D * 4, s)); return 0; }
    if (pex_mask_own(ridx, owner_L, p, M * K31_TOPK, ridx_p, s)) return -1;
    if (!T->mixed[L]) return pex_run(T, T->t[L], L, lat, ridx_p, rw, M, y, ytmp, ws, ws_bytes, s);
    // (K31_XMIX) both forms: the EXL3 slices on the EXL3 experts' slots into y, the MXFP4 ones into mix_y, y += mix_y
    if (M > mix_rows) { fprintf(stderr, "pex: L%d M%d: no K31_XMIX scratch on this thread (pex_mix_buffers %d rows)\n", L, M, mix_rows); return -1; }
    const int P = M * K31_TOPK;
    pex_k_mix_split<<<(P + 255) / 256 < 1024 ? (P + 255) / 256 : 1024, 256, 0, s>>>(ridx_p, T->mx_d[L], P, mix_ra, mix_rb);
    PEX_CU(cudaGetLastError());
    if (pex_run(T, T->t[L], L, lat, mix_ra, rw, M, y, ytmp, ws, ws_bytes, s)) return -1;
    if (pex_run(T, T->t2[L], L, lat, mix_rb, rw, M, mix_y, ytmp, ws, ws_bytes, s)) return -1;
    return pex_add_f32(y, mix_y, (size_t)M * K31_D, s);
}

// Fused prefill BF16 compute: skips pex_mask_own when ridx was already masked during merge, runs slice 0 on s,
// and combines all 8 slices directly into BF16 RDMA send buffers out0 [0..M0) and out1 [M0..M) (eliminating 220 MB/layer FP32 y).
int pex_compute_bf16(const k31_pex_tables* T, int L, const int8_t* owner_L, int p, int already_masked,
                     const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, int M,
                     __nv_bfloat16* out0, int M0, __nv_bfloat16* out1,
                     float* y, float* ytmp, int32_t* ridx_p, void* ws, size_t ws_bytes, cudaStream_t s, int* wrote_bf16) {
    *wrote_bf16 = 0;
    if (!T->have[L]) { PEX_CU(cudaMemsetAsync(y, 0, (size_t)M * K31_D * 4, s)); return 0; }
    const int32_t* rx = already_masked ? ridx : ridx_p;
    if (!already_masked && pex_mask_own(ridx, owner_L, p, M * K31_TOPK, ridx_p, s)) return -1;
    static int multi_bf_env = -1;
    if (multi_bf_env < 0) multi_bf_env = getenv("K31_PEX_MULTI_BF16") ? atoi(getenv("K31_PEX_MULTI_BF16")) : 1;
    if (multi_bf_env && !T->mixed[L] && T->par && !T->whole && M > K31_PEX_MROWS && M <= T->par_rows) {
        const k31_moe_layer* tab = T->t[L];
        const k31_moe_layer* Ls[8]; void* wss[8]; cudaEvent_t evs[9]; cudaStream_t ps_eff[8];
        evs[0] = T->ev_fork;
        for (int r = 0; r < 8; r++) {
            Ls[r] = &tab[r]; wss[r] = T->pws[r]; evs[1 + r] = T->ev_join[r];
            ps_eff[r] = (r == 0) ? s : T->ps[r];
        }
        if (k31_moe_experts_multi_split2_bf16(Ls, 8, lat, rx, rw, M, out0, M0, out1, wss, T->pws_bytes, ps_eff, s, evs) == 0) {
            *wrote_bf16 = 1;
            return 0;
        }
    }
    if (!T->mixed[L]) return pex_run(T, T->t[L], L, lat, rx, rw, M, y, ytmp, ws, ws_bytes, s);
    if (M > mix_rows) { fprintf(stderr, "pex: L%d M%d: no K31_XMIX scratch on this thread (pex_mix_buffers %d rows)\n", L, M, mix_rows); return -1; }
    const int P = M * K31_TOPK;
    pex_k_mix_split<<<(P + 255) / 256 < 1024 ? (P + 255) / 256 : 1024, 256, 0, s>>>(rx, T->mx_d[L], P, mix_ra, mix_rb);
    PEX_CU(cudaGetLastError());
    if (pex_run(T, T->t[L], L, lat, mix_ra, rw, M, y, ytmp, ws, ws_bytes, s)) return -1;
    if (pex_run(T, T->t2[L], L, lat, mix_rb, rw, M, mix_y, ytmp, ws, ws_bytes, s)) return -1;
    return pex_add_f32(y, mix_y, (size_t)M * K31_D, s);
}

// ---------------------------------------------------------------------------------------------------- engine side
#define K31_PEX_LINKS_MAX (2 * K31_PEX_MAX)
struct k31_pex_eng {
    int mmax;                                // rows a request (decode 16 .. prefill --mmax)
    k31_pex_map map;
    int home2[K31_PEX_MAX];                  // secondary TP parent rank of node p (-1 = single-parent)
    int8_t* owner_d;                         // [93][896]
    int layer_has[K31_LAYERS];
    int rank, n_my, my[K31_PEX_LINKS_MAX];   // PEX nodes linked at this rank (role 0 = home[p], role 1 = home2[p])
    int my_role[K31_PEX_LINKS_MAX];          // 0 = primary link (decode + prefill half 0), 1 = secondary link (prefill half 1)
    int dual_on;                             // K31_PEX_DUAL (default 1): split compact prefill 50/50 across (home, home2)
    int emu; k31_pex_tables* tabs[K31_PEX_LINKS_MAX];
    int link_on; void* link[K31_PEX_LINKS_MAX]; // k31_pexlink* (K31_PEXLINK builds)
    int32_t *ridx_tp, *ridx_p;
    float *ytmp, *yres;
    uint8_t* req;
    int check; unsigned* d_bad; long ck_calls, ck_bad, ck_vals; int ck_last_layer;
    int cond_on; uint32_t* cond;             // device words: request j has slots of node my[j] (K31_PEX_COND=0: always send)
    // prefill (M > K31_PEX_MROWS): only the rows with a slot of the node go out, the response comes back as bf16
    // and is added to their rows (K31_PEX_COMPACT=0: every row, fp32, as before); one host read of the row counts a layer
    int compact; int32_t* rows; int32_t* cnt_d; int32_t* h_cnt; int32_t* cnt_dyn_d;
    int mp[K31_PEX_LINKS_MAX], sent[K31_PEX_LINKS_MAX], dyn_sent[K31_PEX_LINKS_MAX], r_lo[K31_PEX_LINKS_MAX], r_hi[K31_PEX_LINKS_MAX];
    float* ycomp;
    int cc_on, cc_inflight_M;
    size_t cc_req_max, cc_res_max;
};

static struct k31_roce* pex_proxy_host;
void pex_eng_set_proxy_host(struct k31_roce* roce) { pex_proxy_host = roce; }

int pex_eng_init(k31_pex_eng** out, int rank, int world, int mmax) {
    *out = 0;
    const char* mp = getenv("K31_PEX");
    if (!mp || !*mp) return 0;
    if (world != K31_TP) { fprintf(stderr, "[rank %d] pex: TP8 only\n", rank); return -1; }
    k31_pex_eng* P = (k31_pex_eng*)calloc(1, sizeof *P);
    if (!P || pex_map_load(mp, &P->map)) { free(P); return -1; }
    P->rank = rank;
    P->mmax = mmax < K31_PEX_MROWS ? K31_PEX_MROWS : mmax;
    if (P->mmax > K31_PEX_MMAX) { fprintf(stderr, "[rank %d] pex: --mmax %d above %d (the link's 128 MiB response)\n", rank, mmax, K31_PEX_MMAX); return -1; }
    for (int q = 0; q < K31_PEX_MAX; q++) P->home2[q] = -1;
    P->dual_on = !(getenv("K31_PEX_DUAL") && !strcmp(getenv("K31_PEX_DUAL"), "0"));
    const size_t MR = (size_t)P->mmax;
    int npx = 0;
    for (int L = 0; L < K31_LAYERS; L++) for (int e = 0; e < K31_E; e++) if (P->map.owner[L][e] >= 0) { P->layer_has[L] = 1; npx++; }
    const char* emu = getenv("K31_PEX_EMU");
    const char* lk = getenv("K31_PEX_LINK");
    struct pex_ep { int ok; char dev[64]; char ip[64]; int port; };
    pex_ep pri_ep[K31_PEX_MAX] = {}, sec_ep[K31_PEX_MAX] = {};
    if (!(emu && *emu) && lk && *lk) {
        // K31_PEX_LINK="p:dev:server_ip:port[,p@home2:dev:server_ip2:port2,...]"
        std::string s = lk;
        size_t at = 0;
        while (at < s.size()) {
            size_t e = s.find(',', at); if (e == std::string::npos) e = s.size();
            std::string it = s.substr(at, e - at);
            int q = -1, r2 = -1, port = 0; char dev[64] = "", ip[64] = "";
            if (sscanf(it.c_str(), "%d@%d:%63[^:]:%63[^:]:%d", &q, &r2, dev, ip, &port) == 5) {
                if (q < 0 || q >= P->map.n_pex || r2 < 0 || r2 >= K31_TP || r2 == P->map.home[q]) {
                    fprintf(stderr, "[rank %d] pex: bad secondary K31_PEX_LINK entry %s\n", rank, it.c_str()); free(P); return -1;
                }
                for (char* q2 = dev; *q2; q2++) if (*q2 == '+') *q2 = ',';
                P->home2[q] = r2;
                sec_ep[q].ok = 1; snprintf(sec_ep[q].dev, sizeof sec_ep[q].dev, "%s", dev);
                snprintf(sec_ep[q].ip, sizeof sec_ep[q].ip, "%s", ip); sec_ep[q].port = port;
            } else if (sscanf(it.c_str(), "%d:%63[^:]:%63[^:]:%d", &q, dev, ip, &port) == 4) {
                if (q >= 0 && q < P->map.n_pex) {
                    for (char* q2 = dev; *q2; q2++) if (*q2 == '+') *q2 = ',';
                    pri_ep[q].ok = 1; snprintf(pri_ep[q].dev, sizeof pri_ep[q].dev, "%s", dev);
                    snprintf(pri_ep[q].ip, sizeof pri_ep[q].ip, "%s", ip); pri_ep[q].port = port;
                }
            }
            at = e + 1;
        }
    }
    for (int q = 0; q < P->map.n_pex; q++) {
        if (P->map.home[q] == rank && P->n_my < K31_PEX_LINKS_MAX) {
            P->my[P->n_my] = q; P->my_role[P->n_my] = 0; P->n_my++;
        }
    }
    if (!(emu && *emu)) {
        for (int q = 0; q < P->map.n_pex; q++) {
            if (P->home2[q] == rank && P->n_my < K31_PEX_LINKS_MAX) {
                P->my[P->n_my] = q; P->my_role[P->n_my] = 1; P->n_my++;
            }
        }
    }
    const size_t n_slots = P->n_my > 0 ? (size_t)P->n_my : 1;
    PEX_CU(cudaMalloc((void**)&P->owner_d, sizeof P->map.owner));
    PEX_CU(cudaMemcpy(P->owner_d, P->map.owner, sizeof P->map.owner, cudaMemcpyHostToDevice));
    PEX_CU(cudaMalloc((void**)&P->ridx_tp, MR * K31_TOPK * 4));
    PEX_CU(cudaMalloc((void**)&P->ridx_p, MR * K31_TOPK * 4));
    PEX_CU(cudaMalloc((void**)&P->ytmp, MR * K31_PEX_RES_ROW));
    PEX_CU(cudaMalloc((void**)&P->yres, MR * K31_PEX_RES_ROW));
    PEX_CU(cudaMalloc((void**)&P->req, K31_PEX_HDR + MR * K31_PEX_ROW));
    P->cond_on = !(getenv("K31_PEX_COND") && !strcmp(getenv("K31_PEX_COND"), "0"));
    PEX_CU(cudaMalloc((void**)&P->cond, K31_PEX_LINKS_MAX * 4));
    PEX_CU(cudaMemset(P->cond, 0, K31_PEX_LINKS_MAX * 4));
    P->compact = !(getenv("K31_PEX_COMPACT") && !strcmp(getenv("K31_PEX_COMPACT"), "0"));
    PEX_CU(cudaMalloc((void**)&P->rows, MR * n_slots * 4));
    PEX_CU(cudaHostAlloc((void**)&P->h_cnt, K31_PEX_LINKS_MAX * 4, cudaHostAllocMapped));
    PEX_CU(cudaHostGetDevicePointer((void**)&P->cnt_d, P->h_cnt, 0));
    PEX_CU(cudaMalloc((void**)&P->cnt_dyn_d, K31_PEX_LINKS_MAX * 4));
    PEX_CU(cudaMemset(P->cnt_dyn_d, 0, K31_PEX_LINKS_MAX * 4));
    PEX_CU(cudaMalloc((void**)&P->ycomp, MR * K31_PEX_RES_ROW));
    P->check = getenv("K31_PEX_CHECK") && atoi(getenv("K31_PEX_CHECK")) > 0;
    if (P->check) PEX_CU(cudaMalloc((void**)&P->d_bad, 4));
    size_t tb = 0;
    if (emu && *emu) {
        P->emu = 1;
        for (int j = 0; j < P->n_my; j++) {
            P->tabs[j] = (k31_pex_tables*)calloc(1, sizeof(k31_pex_tables));
            if (!P->tabs[j] || pex_tables_load(P->tabs[j], emu, P->my[j], &P->map)) { fprintf(stderr, "[rank %d] pex: emulation tables of node %d failed\n", rank, P->my[j]); return -1; }
            if (getenv("K31_PEX_WHOLE") && !strcmp(getenv("K31_PEX_WHOLE"), "1") && pex_tables_whole(P->tabs[j], &P->map, P->my[j])) return -1;
            if (!(getenv("K31_PEX_PAR") && !strcmp(getenv("K31_PEX_PAR"), "0")) && pex_tables_par(P->tabs[j])) return -1;
            tb += P->tabs[j]->bytes;
        }
    } else if (P->n_my) {
#ifdef K31_PEXLINK
        for (int j = 0; j < P->n_my; j++) {
            const int q = P->my[j], role = P->my_role[j];
            const pex_ep& ep = role == 0 ? pri_ep[q] : sec_ep[q];
            if (!ep.ok) { fprintf(stderr, "[rank %d] pex: K31_PEX_LINK has no %s entry for node %d\n", rank, role ? "secondary" : "primary", q); return -1; }
            const size_t req_max = K31_PEX_HDR + MR * K31_PEX_ROW;
            const size_t res_max = MR * K31_PEX_RES_ROW;
            if (j == 0) { P->cc_req_max = req_max; P->cc_res_max = res_max; }
            k31_pexlink* l = 0;
            // K31_PEX_SHARE_PROXY (default 1): the link's proxy work runs in the RoCE proxy
            // thread (one spinning core on the home ranks instead of two)
            static int share = -1; if (share < 0) share = getenv("K31_PEX_SHARE_PROXY") ? atoi(getenv("K31_PEX_SHARE_PROXY")) : 1;
            const int hosted = share && pex_proxy_host;
            const int rc = hosted ? k31_pexlink_init_hosted(&l, K31_PEX_CLIENT, ep.dev, ep.ip, ep.port, req_max, res_max)
                                  : k31_pexlink_init(&l, K31_PEX_CLIENT, ep.dev, ep.ip, ep.port, req_max, res_max);
            if (rc) {
                fprintf(stderr, "[rank %d] pex: %s link to node %d (%s %s:%d) failed\n", rank, role ? "secondary" : "primary", q, ep.dev, ep.ip, ep.port); return -1;
            }
            if (hosted) {
                if (k31_roce_add_poller(pex_proxy_host, k31_pexlink_poll, l)) { fprintf(stderr, "[rank %d] pex: the RoCE proxy has no room for link %d\n", rank, q); return -1; }
                fprintf(stderr, "[rank %d] pex: %s link to node %d runs in the RoCE proxy thread (K31_PEX_SHARE_PROXY)\n", rank, role ? "secondary" : "primary", q);
            }
            P->link[j] = l;
        }
        P->link_on = 1;
#else
        (void)lk;
        fprintf(stderr, "[rank %d] pex: this build has no links (K31_PEXLINK); use K31_PEX_EMU\n", rank); return -1;
#endif
    }
    fprintf(stderr, "[rank %d] PEX: map %s, %d nodes, %d experts on them, homes", rank, mp, P->map.n_pex, npx);
    for (int q = 0; q < P->map.n_pex; q++) {
        if (P->home2[q] >= 0) fprintf(stderr, " %d+%d", P->map.home[q], P->home2[q]);
        else fprintf(stderr, " %d", P->map.home[q]);
    }
    fprintf(stderr, "; here %d link(s)%s (dual=%d), tables %.2f GB\n", P->n_my, P->emu ? " (emulation)" : P->link_on ? " (links)" : "", P->dual_on, tb / 1e9);
    *out = P;
    return 0;
}

int pex_eng_on(const k31_pex_eng* P, int L, int M) { return P && M <= P->mmax && L > 0 && L < K31_LAYERS && P->layer_has[L]; }
int pex_eng_home(const k31_pex_eng* P) {
    if (!P) return 0;
    for (int j = 0; j < P->n_my; j++) {
        if (P->my_role[j] == 0) return 1;
        if (P->my_role[j] == 1 && P->dual_on && P->compact) return 1;
    }
    return 0;
}
int pex_eng_info(const k31_pex_eng* P, int* n_pex, float* pex_share) {
    if (!P || P->map.n_pex <= 0) {
        if (n_pex) *n_pex = 0;
        if (pex_share) *pex_share = 0.0f;
        return 0;
    }
    if (n_pex) *n_pex = P->map.n_pex;
    if (pex_share) {
        long tot = 0, owned = 0;
        for (int L = 1; L < K31_LAYERS; L++) {
            for (int e = 0; e < K31_E; e++) {
                tot++;
                if (P->map.owner[L][e] >= 0) owned++;
            }
        }
        *pex_share = tot > 0 ? (float)((double)owned / (double)tot) : 0.0f;
    }
    return 0;
}

#ifdef K31_PEXLINK
#define K31_PEX_CC_INIT_FLAG 0x800u
#define K31_PEX_CC_RUN_FLAG  0x1000u

extern "C" int k31_pexlink_send_req_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t hdr_bytes, size_t row_bytes, cudaStream_t s);
extern "C" int k31_pexlink_recv_wait_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s);
extern "C" int k31_pexlink_recv_done_dyn(k31_pexlink* l, const int32_t* cnt_d, size_t row_bytes, size_t extra_bytes, cudaStream_t s);
int pex_eng_cc_can(const k31_pex_eng* P, int L, int M);

static int pex_eng_launch_compact_dyn(k31_pex_eng* P, int j, int L, int r0, int r1, int dual,
                                      const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                                      const __nv_bfloat16* cc_xn0, int cc_M, cudaStream_t s) {
    const int8_t* own = P->owner_d + (size_t)L * K31_E;
    const int q = P->my[j], role = P->my_role[j];
    P->r_lo[j] = r0; P->r_hi[j] = r1;
    P->mp[j] = 0; P->sent[j] = 0; P->dyn_sent[j] = 0;
    pex_k_rows_range<<<1, 1024, 0, s>>>(ridx, own, q, r0, r1, P->rows + (size_t)j * P->mmax, P->cnt_dyn_d + j);
    k31_pexlink* lk = (k31_pexlink*)P->link[j];
    uint4* dst = (uint4*)k31_pexlink_send_ptr(lk);
    const int max_span = r1 > r0 ? (r1 - r0) : 0;
    int cc_m = 0;
    const uint4* cc_ptr = 0;
    uint32_t flags = 1u | (dual ? K31_PEX_DUAL_FLAG : 0u);
    if (dual && cc_xn0 && cc_M > 0 && pex_eng_cc_can(P, L, cc_M)) {
        const int m0 = cc_M >> 1;
        const int r_off = (role == 0) ? 0 : m0;
        const int r_cnt = (role == 0) ? m0 : (cc_M - m0);
        if (r_cnt >= 0 && r_cnt <= 32767 &&
            K31_PEX_HDR + (size_t)max_span * K31_PEX_ROW + (size_t)r_cnt * K31_H * 2 <= P->cc_req_max &&
            (size_t)max_span * K31_D * 2 + (size_t)cc_M * K31_H * 2 <= P->cc_res_max) {
            cc_m = r_cnt;
            cc_ptr = (const uint4*)(cc_xn0 + (size_t)r_off * K31_H);
            flags |= K31_PEX_CC_RUN_FLAG | ((uint32_t)cc_m << 16);
            P->cc_inflight_M = cc_M;
        }
    }
    const size_t max_units = (size_t)max_span * (K31_PEX_ROW / 16) + (size_t)cc_m * (K31_H * 2 / 16);
    int nb = (int)((max_units + 255) / 256);
    if (nb < 1) nb = 1;
    if (nb > 512) nb = 512;
    pex_k_pack_rows_dyn<<<nb, 256, 0, s>>>(dst, L, P->cnt_dyn_d + j, flags,
                                           (const uint4*)lat, (const uint4*)ridx, (const uint4*)rw,
                                           P->rows + (size_t)j * P->mmax, cc_ptr, cc_m);
    if (cudaGetLastError() != cudaSuccess ||
        k31_pexlink_send_req_dyn(lk, P->cnt_dyn_d + j, K31_PEX_HDR + (size_t)cc_m * K31_H * 2, K31_PEX_ROW, s)) return -1;
    P->dyn_sent[j] = 1;
    return 0;
}
#endif

int pex_eng_begin_async_half0(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                              const __nv_bfloat16* cc_xn0, int cc_M, cudaStream_t s) {
    if (!P) return 0;
    P->cc_inflight_M = 0;
    for (int j = 0; j < P->n_my; j++) { P->mp[j] = 0; P->sent[j] = 0; P->dyn_sent[j] = 0; P->r_lo[j] = P->r_hi[j] = 0; }
#ifdef K31_PEXLINK
    if (!P->link_on || !P->n_my || !P->compact || M <= K31_PEX_MROWS) return 0;
    for (int j = 0; j < P->n_my; j++) {
        const int q = P->my[j], role = P->my_role[j];
        const int dual = P->dual_on && P->home2[q] >= 0;
        if (!dual || role != 0) continue;
        if (pex_eng_launch_compact_dyn(P, j, L, 0, M >> 1, 1, lat, ridx, rw, cc_xn0, cc_M, s)) return -1;
    }
    return 0;
#else
    (void)L; (void)M; (void)lat; (void)ridx; (void)rw; (void)cc_xn0; (void)cc_M; (void)s;
    return -1;
#endif
}

const int32_t* pex_eng_begin_async_rest(k31_pex_eng* P, int L, int M, int did_half0, const __nv_bfloat16* lat, const int32_t* ridx,
                                        const float* rw, const __nv_bfloat16* cc_xn0, int cc_M, cudaStream_t s, int* err) {
    *err = 0;
    const int8_t* own = P->owner_d + (size_t)L * K31_E;
    if (pex_mask_tp(ridx, own, M * K31_TOPK, P->ridx_tp, s)) { *err = 1; return ridx; }
    if (!did_half0) {
        P->cc_inflight_M = 0;
        for (int j = 0; j < P->n_my; j++) { P->mp[j] = 0; P->sent[j] = 0; P->dyn_sent[j] = 0; P->r_lo[j] = P->r_hi[j] = 0; }
    }
#ifdef K31_PEXLINK
    if (P->link_on && P->n_my && P->compact && M > K31_PEX_MROWS) {
        for (int j = 0; j < P->n_my; j++) {
            if (did_half0 && P->dyn_sent[j]) continue;
            const int q = P->my[j], role = P->my_role[j];
            const int dual = P->dual_on && P->home2[q] >= 0;
            if (role == 1 && !dual) continue;
            const int r0 = !dual ? 0 : (role == 0 ? 0 : (M >> 1));
            const int r1 = !dual ? M : (role == 0 ? (M >> 1) : M);
            if (pex_eng_launch_compact_dyn(P, j, L, r0, r1, dual, lat, ridx, rw, did_half0 ? cc_xn0 : 0, did_half0 ? cc_M : 0, s)) { *err = 1; return ridx; }
        }
    }
#else
    (void)lat; (void)rw; (void)cc_xn0; (void)cc_M;
#endif
    return P->ridx_tp;
}

const int32_t* pex_eng_begin(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                             cudaStream_t s, int* err) {
    *err = 0;
    for (int j = 0; j < P->n_my; j++) P->dyn_sent[j] = 0;
    const int8_t* own = P->owner_d + (size_t)L * K31_E;
    if (pex_mask_tp(ridx, own, M * K31_TOPK, P->ridx_tp, s)) { *err = 1; return ridx; }
#ifdef K31_PEXLINK
    if (P->link_on && P->n_my && P->compact && M > K31_PEX_MROWS) {      // prefill: the node's rows only, bf16 back (dual-parent 50/50 split when home2 >= 0)
        int n_act = 0;
        for (int j = 0; j < P->n_my; j++) {
            P->mp[j] = 0; P->sent[j] = 0; P->r_lo[j] = P->r_hi[j] = 0;
            const int q = P->my[j], role = P->my_role[j];
            const int dual = P->dual_on && P->home2[q] >= 0;
            if (role == 1 && !dual) continue;
            const int r0 = !dual ? 0 : (role == 0 ? 0 : (M >> 1));
            const int r1 = !dual ? M : (role == 0 ? (M >> 1) : M);
            P->r_lo[j] = r0; P->r_hi[j] = r1;
            pex_k_rows_range<<<1, 1024, 0, s>>>(ridx, own, q, r0, r1, P->rows + (size_t)j * P->mmax, P->cnt_d + j);
            n_act++;
        }
        if (!n_act) return P->ridx_tp;
        if (cudaGetLastError() != cudaSuccess || k31_sync_pex(s) != cudaSuccess) { *err = 1; return ridx; }      // K31_CUDA_SYNC_PEX (host/cores.h)
        for (int j = 0; j < P->n_my; j++) {
            const int q = P->my[j], role = P->my_role[j];
            const int dual = P->dual_on && P->home2[q] >= 0;
            if (role == 1 && !dual) continue;
            const int n = P->h_cnt[j];
            P->mp[j] = n;
            if (n <= 0 && !dual) continue;
            k31_pexlink* lk = (k31_pexlink*)P->link[j];
            uint4* dst = (uint4*)k31_pexlink_send_ptr(lk);
            const uint32_t flags = 1u | (dual ? K31_PEX_DUAL_FLAG : 0u);
            const int n_pack = n > 0 ? n : 0;
            const size_t units = (size_t)n_pack * (K31_PEX_ROW / 16);
            int nb = (int)((units + 255) / 256);
            if (nb < 1) nb = 1;
            if (nb > 512) nb = 512;
            pex_k_pack_rows<<<nb, 256, 0, s>>>(dst, L, n_pack, flags, (const uint4*)lat, (const uint4*)ridx, (const uint4*)rw, P->rows + (size_t)j * P->mmax);
            if (cudaGetLastError() != cudaSuccess || k31_pexlink_send_req(lk, dst, K31_PEX_HDR + (size_t)n_pack * K31_PEX_ROW, s)) { *err = 1; return ridx; }
            P->sent[j] = 1;
        }
        return P->ridx_tp;
    }
    if (P->link_on && P->n_my) {
        for (int j = 0; j < P->n_my; j++) { P->mp[j] = 0; P->sent[j] = 0; P->r_lo[j] = P->r_hi[j] = 0; }
        int has_pri = 0;
        for (int j = 0; j < P->n_my; j++) if (P->my_role[j] == 0) has_pri = 1;
        if (has_pri) {
            const size_t bytes = K31_PEX_HDR + (size_t)M * K31_PEX_ROW;
            if (P->cond_on) {      // each request written into its link's send area, sent only when it has slots of that node
                for (int j = 0; j < P->n_my; j++) {
                    if (P->my_role[j] != 0) continue;
                    k31_pexlink* lk = (k31_pexlink*)P->link[j];
                    uint4* dst = (uint4*)k31_pexlink_send_ptr(lk);
                    const int n = (M * K31_PEX_ROW) / 16, nb = (n + 255) / 256 < 64 ? (n + 255) / 256 : 64;
                    pex_k_pack_cond<<<nb, 256, 0, s>>>(dst, L, M, (const uint4*)lat, (const uint4*)ridx, (const uint4*)rw, own, P->my[j], P->cond + j);
                    if (cudaGetLastError() != cudaSuccess || k31_pexlink_send_req_if(lk, dst, bytes, P->cond + j, s)) { *err = 1; return ridx; }
                }
            } else {
                if (pex_pack_req(P->req, L, M, lat, ridx, rw, s)) { *err = 1; return ridx; }
                for (int j = 0; j < P->n_my; j++) {
                    if (P->my_role[j] != 0) continue;
                    if (k31_pexlink_send_req((k31_pexlink*)P->link[j], P->req, bytes, s)) { *err = 1; return ridx; }
                }
            }
        }
    }
#else
    (void)lat; (void)rw;
#endif
    return P->ridx_tp;
}

int pex_eng_end(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, float* y32,
                void* ws, size_t ws_bytes, cudaStream_t s) {
    if (!P->n_my) return 0;
    const int8_t* own = P->owner_d + (size_t)L * K31_E;
    if (P->emu) {
        for (int j = 0; j < P->n_my; j++) {
            if (pex_compute(P->tabs[j], L, own, P->my[j], lat, ridx, rw, M, P->yres, P->ytmp, P->ridx_p, ws, ws_bytes, s)) return -1;
            if (pex_add_f32(y32, P->yres, (size_t)M * K31_D, s)) return -1;
        }
        return 0;
    }
#ifdef K31_PEXLINK
    if (P->compact && M > K31_PEX_MROWS) {
        for (int j = 0; j < P->n_my; j++) {
            if (!P->sent[j]) continue;
            P->sent[j] = 0;
            const int n = P->mp[j];
            k31_pexlink* lk = (k31_pexlink*)P->link[j];
            if (n <= 0) {
                if (k31_pexlink_recv_add_f32(lk, P->ycomp, 0, s)) return -1;
                continue;
            }
            // K31_PEX_DIRECT=1: the bf16 answer straight into its rows of y32 (+= fp32, the
            // same sums: 0 + x = x before), instead of zeroing a fp32 copy, adding into it, then scattering it. Default 0:
            // measured slower (DCP 1, 131K 118.6 -> 125.6 s alone, 113.4 -> 116.6 s with K31_MOE_SKIPZ) [the receive kernel
            // has one CTA a 1 MiB chunk: the scattered read-modify-write of y32 runs on few SMs, the separate scatter pass on 512 blocks]
            static int direct = -1; if (direct < 0) direct = getenv("K31_PEX_DIRECT") ? atoi(getenv("K31_PEX_DIRECT")) : 0;
            if (direct) { if (k31_pexlink_recv_scatter_add_bf16(lk, y32, P->rows + (size_t)j * P->mmax, (size_t)n, K31_D, s)) return -1; continue; }
            if (cudaMemsetAsync(P->ycomp, 0, (size_t)n * K31_PEX_RES_ROW, s) != cudaSuccess ||
                k31_pexlink_recv_add_bf16(lk, P->ycomp, (size_t)n * K31_D, s)) return -1;
            const size_t n4 = (size_t)n * K31_D / 4; const int nb = (int)((n4 + 255) / 256 < 512 ? (n4 + 255) / 256 : 512);
            pex_k_scatter_add<<<nb, 256, 0, s>>>((float4*)y32, (const float4*)P->ycomp, P->rows + (size_t)j * P->mmax, n);
            PEX_CU(cudaGetLastError());
        }
        return 0;
    }
    for (int j = 0; j < P->n_my; j++) {
        if (P->my_role[j] != 0) continue;
        k31_pexlink* lk = (k31_pexlink*)P->link[j];
        if (P->cond_on ? k31_pexlink_recv_add_f32_if(lk, y32, (size_t)M * K31_D, P->cond + j, s)
                       : k31_pexlink_recv_add_f32(lk, y32, (size_t)M * K31_D, s)) return -1;
    }
    return 0;
#else
    return -1;
#endif
}

#ifdef K31_PEXLINK
static __device__ __forceinline__ uint4 pex_ld_sys_v4(const void* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
// Direct BF16 scatter-add of compact PEX rows in [row_lo, row_hi) straight into chunk_base [(row_hi - row_lo)][K31_D].
// rows[0..n) is strictly ascending (written by pex_k_rows), so thread 0 finds [k0, k1) in O(log n) in shared memory.
__global__ void __launch_bounds__(256) pex_k_scatter_add_y16_chunk(__nv_bfloat16* __restrict__ chunk_base,
                                                                   const uint8_t* __restrict__ recv_bf16,
                                                                   const int32_t* __restrict__ rows, int n,
                                                                   int row_lo, int row_hi) {
    __shared__ int sh_k0, sh_k1;
    if (threadIdx.x == 0) {
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (rows[mid] < row_lo) lo = mid + 1; else hi = mid;
        }
        const int k0 = lo;
        hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (rows[mid] < row_hi) lo = mid + 1; else hi = mid;
        }
        sh_k0 = k0;
        sh_k1 = lo;
    }
    __syncthreads();
    const int k0 = sh_k0, k1 = sh_k1;
    if (k0 >= k1) return;
    const int W8 = K31_D / 8;
    const size_t packs = (size_t)(k1 - k0) * (size_t)W8;
    uint4* dst4 = reinterpret_cast<uint4*>(chunk_base);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += (size_t)gridDim.x * blockDim.x) {
        const int k = k0 + (int)(i / (size_t)W8);
        const int c8 = (int)(i % (size_t)W8);
        const int r_rel = rows[k] - row_lo;
        const uint4 rv = pex_ld_sys_v4(recv_bf16 + ((size_t)k * (size_t)W8 + (size_t)c8) * 16);
        const size_t doff = (size_t)r_rel * (size_t)W8 + (size_t)c8;
        const uint4 yv = dst4[doff];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
        __nv_bfloat162 o2[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float2 rf = __bfloat1622float2(r2[u]);
            const float2 yf = __bfloat1622float2(y2[u]);
            o2[u] = __floats2bfloat162_rn(yf.x + rf.x, yf.y + rf.y);
        }
        dst4[doff] = *reinterpret_cast<const uint4*>(o2);
    }
}

__global__ void __launch_bounds__(256) pex_k_scatter_add_y16_chunk_dyn(__nv_bfloat16* __restrict__ chunk_base,
                                                                        const uint8_t* __restrict__ recv_bf16,
                                                                        const int32_t* __restrict__ rows,
                                                                        const int32_t* __restrict__ cnt_d,
                                                                        int row_lo, int row_hi) {
    __shared__ int sh_k0, sh_k1;
    if (threadIdx.x == 0) {
        const int c = *cnt_d;
        const int n = c > 0 ? c : 0;
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (rows[mid] < row_lo) lo = mid + 1; else hi = mid;
        }
        const int k0 = lo;
        hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (rows[mid] < row_hi) lo = mid + 1; else hi = mid;
        }
        sh_k0 = k0;
        sh_k1 = lo;
    }
    __syncthreads();
    const int k0 = sh_k0, k1 = sh_k1;
    if (k0 >= k1) return;
    const int W8 = K31_D / 8;
    const size_t packs = (size_t)(k1 - k0) * (size_t)W8;
    uint4* dst4 = reinterpret_cast<uint4*>(chunk_base);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += (size_t)gridDim.x * blockDim.x) {
        const int k = k0 + (int)(i / (size_t)W8);
        const int c8 = (int)(i % (size_t)W8);
        const int r_rel = rows[k] - row_lo;
        const uint4 rv = pex_ld_sys_v4(recv_bf16 + ((size_t)k * (size_t)W8 + (size_t)c8) * 16);
        const size_t doff = (size_t)r_rel * (size_t)W8 + (size_t)c8;
        const uint4 yv = dst4[doff];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv);
        __nv_bfloat162 o2[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float2 rf = __bfloat1622float2(r2[u]);
            const float2 yf = __bfloat1622float2(y2[u]);
            o2[u] = __floats2bfloat162_rn(yf.x + rf.x, yf.y + rf.y);
        }
        dst4[doff] = *reinterpret_cast<const uint4*>(o2);
    }
}

__global__ void __launch_bounds__(256) pex_k_copy_cc_tail_dyn(uint4* __restrict__ dst, const uint8_t* __restrict__ recv_base,
                                                              const int32_t* __restrict__ cnt_d, size_t n4) {
    __shared__ size_t sh_off;
    if (threadIdx.x == 0) {
        const int c = *cnt_d > 0 ? *cnt_d : 0;
        sh_off = (size_t)c * (size_t)(K31_D * 2);
    }
    __syncthreads();
    const uint8_t* src = recv_base + sh_off;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = pex_ld_sys_v4(src + i * 16);
    }
}
#endif

static inline size_t pex_al256(size_t b) { return (b + 255u) & ~(size_t)255u; }

int pex_eng_init_cocompute(k31_pex_eng* P, const k31_exl3_mat* sh_mats, int ne_bits, cudaStream_t s) {
    if (!P) return 0;
    P->cc_on = 0; P->cc_inflight_M = 0;
#ifdef K31_PEXLINK
    if (!P->link_on || P->emu || !P->dual_on || !P->compact || !sh_mats || ne_bits <= 0) return 0;
    // Opt-in via K31_PEX_COCOMPUTE=1 (measured: 56.9 MB/chunk RDMA + late Reduce-Scatter > 0.31 ms local GB10 Tensor Cores)
    if (!(getenv("K31_PEX_COCOMPUTE") && atoi(getenv("K31_PEX_COCOMPUTE")) > 0)) return 0;
    uint32_t mask = 0;
    for (int q = 0; q < P->map.n_pex; q++) {
        const int h0 = P->map.home[q], h1 = P->home2[q];
        if (h0 < 0 || h0 >= K31_TP || h1 < 0 || h1 >= K31_TP || h0 == h1) return 0;
        if ((mask & (1u << h0)) || (mask & (1u << h1))) return 0;
        mask |= (1u << h0) | (1u << h1);
    }
    if (mask != 0xffu || P->n_my != 1) return 0;
    int cc_max_L = getenv("K31_PEX_CC_LAYERS") ? atoi(getenv("K31_PEX_CC_LAYERS")) : 56;
    if (cc_max_L <= 0) return 0;
    if (cc_max_L >= K31_LAYERS) cc_max_L = K31_LAYERS - 1;
    size_t total_blob = 0, max_layer_bytes = 0;
    for (int L = 1; L <= cc_max_L; L++) {
        size_t lb = 0;
        for (int mj = 0; mj < 3; mj++) {
            const k31_exl3_mat* w = &sh_mats[L * 3 + mj];
            if (!w->trellis || !w->suh || !w->svh || w->K < 2 || w->K > 6) return 0;
            const size_t tr_b = (size_t)(w->k / 16) * (size_t)(w->n / 16) * (size_t)(16 * w->K * 2);
            const size_t su_b = (size_t)w->k * 2, sv_b = (size_t)w->n * 2;
            lb += pex_al256(tr_b) + pex_al256(su_b) + pex_al256(sv_b);
        }
        total_blob += lb;
        if (lb > max_layer_bytes) max_layer_bytes = lb;
    }
    const size_t mr1 = (size_t)pex_dual_mmax1(P->mmax);
    const size_t min_req_max = K31_PEX_HDR + mr1 * K31_PEX_ROW;
    if (256 + max_layer_bytes > min_req_max || 256 + max_layer_bytes > P->cc_req_max) return 0;
    k31_pexlink* lk = (k31_pexlink*)P->link[0];
    uint8_t* dst = (uint8_t*)k31_pexlink_send_ptr(lk);
    if (!dst) return -1;
    const double t0 = (double)clock() / CLOCKS_PER_SEC;
    size_t layer_off = 0;
    for (int L = 1; L <= cc_max_L; L++) {
        uint32_t hd[64];
        memset(hd, 0, sizeof hd);
        hd[0] = K31_PEX_MAGIC;
        hd[1] = (uint32_t)L;
        hd[2] = 3u;
        hd[3] = K31_PEX_CC_INIT_FLAG | (L == cc_max_L ? 0x2000u : 0u);
        hd[4] = (uint32_t)(total_blob & 0xffffffffu);
        hd[5] = (uint32_t)(total_blob >> 32);
        hd[6] = (uint32_t)(layer_off & 0xffffffffu);
        hd[7] = (uint32_t)(layer_off >> 32);
        size_t cur = 256;
        for (int mj = 0; mj < 3; mj++) {
            const k31_exl3_mat* w = &sh_mats[L * 3 + mj];
            const size_t tr_b = (size_t)(w->k / 16) * (size_t)(w->n / 16) * (size_t)(16 * w->K * 2);
            const size_t su_b = (size_t)w->k * 2, sv_b = (size_t)w->n * 2;
            const size_t tr_al = pex_al256(tr_b), su_al = pex_al256(su_b), sv_al = pex_al256(sv_b);
            const size_t mat_al = tr_al + su_al + sv_al;
            const int b = 8 + mj * 8;
            hd[b + 0] = (uint32_t)w->k; hd[b + 1] = (uint32_t)w->n;
            hd[b + 2] = (uint32_t)w->K; hd[b + 3] = (uint32_t)w->mcg;
            hd[b + 4] = (uint32_t)tr_b; hd[b + 5] = (uint32_t)su_b;
            hd[b + 6] = (uint32_t)sv_b; hd[b + 7] = (uint32_t)mat_al;
            PEX_CU(cudaMemcpyAsync(dst + cur, w->trellis, tr_b, cudaMemcpyDeviceToHost, s));
            PEX_CU(cudaMemcpyAsync(dst + cur + tr_al, w->suh, su_b, cudaMemcpyDeviceToHost, s));
            PEX_CU(cudaMemcpyAsync(dst + cur + tr_al + su_al, w->svh, sv_b, cudaMemcpyDeviceToHost, s));
            cur += mat_al;
        }
        memcpy(dst, hd, sizeof hd);
        PEX_CU(cudaStreamSynchronize(s));
        if (k31_pexlink_send_req(lk, dst, cur, s) ||
            k31_pexlink_recv_wait_only(lk, 16, s) ||
            k31_pexlink_recv_mark_done(lk, 16, s)) {
            fprintf(stderr, "[rank %d] pex cocompute: weight init L%d failed\n", P->rank, L);
            return -1;
        }
        PEX_CU(cudaStreamSynchronize(s));
        layer_off += (cur - 256);
    }
    P->cc_on = cc_max_L;
    if (P->rank == 0) {
        fprintf(stderr, "[rank 0] PEX Stateless Co-Compute ready: %d MoE shared-expert slices streamed per parent (%.2f MB/link, %.2f s)\n",
                cc_max_L, total_blob / 1e6, (double)clock() / CLOCKS_PER_SEC - t0);
    }
    return 0;
#else
    (void)sh_mats; (void)ne_bits; (void)s;
    return 0;
#endif
}

int pex_eng_cc_can(const k31_pex_eng* P, int L, int M) {
#ifdef K31_PEXLINK
    if (!P || P->cc_on <= 0 || P->n_my != 1 || L < 1 || L > P->cc_on || M < 128 || (M & 7)) return 0;
    const size_t half_m = (size_t)((M + 1) >> 1);
    if (K31_PEX_HDR + half_m * K31_H * 2 > P->cc_req_max) return 0;
    if ((size_t)M * K31_H * 2 > P->cc_res_max) return 0;
    return 1;
#else
    (void)P; (void)L; (void)M;
    return 0;
#endif
}

int pex_eng_take_cc_y16(k31_pex_eng* P, __nv_bfloat16* dst_part_bf, cudaStream_t s) {
#ifdef K31_PEXLINK
    if (!P || P->cc_inflight_M <= 0) return 0;
    if (!dst_part_bf || ((uintptr_t)dst_part_bf & 15)) return -1;
    const size_t n4 = ((size_t)P->cc_inflight_M * K31_H * 2) / 16;
    int nb = (int)((n4 + 255) / 256);
    if (nb < 1) nb = 1;
    if (nb > 512) nb = 512;
    k31_pexlink* lk = (k31_pexlink*)P->link[0];
    pex_k_copy_cc_tail_dyn<<<nb, 256, 0, s>>>((uint4*)dst_part_bf, (const uint8_t*)k31_pexlink_recv_ptr(lk),
                                              P->cnt_dyn_d + 0, n4);
    PEX_CU(cudaGetLastError());
    return 0;
#else
    (void)P; (void)dst_part_bf; (void)s;
    return -1;
#endif
}

int pex_eng_can_y16(const k31_pex_eng* P, int M) {
#ifdef K31_PEXLINK
    return P && !P->emu && P->compact && M > K31_PEX_MROWS && (P->n_my == 0 || P->link_on);
#else
    (void)P; (void)M;
    return 0;
#endif
}

int pex_eng_chunk_needs_y16(const k31_pex_eng* P, int row_lo, int row_hi) {
    if (!P || !P->n_my || row_hi <= row_lo) return 0;
    for (int j = 0; j < P->n_my; j++) {
        if (P->dyn_sent[j] && row_lo < P->r_hi[j] && row_hi > P->r_lo[j]) return 1;
        if (P->sent[j] && P->mp[j] > 0 && row_lo < P->r_hi[j] && row_hi > P->r_lo[j]) return 1;
    }
    return 0;
}

int pex_eng_wait_y16(k31_pex_eng* P, cudaStream_t s) {
    if (!P || !P->n_my) return 0;
#ifdef K31_PEXLINK
    const size_t extra_b = P->cc_inflight_M > 0 ? (size_t)P->cc_inflight_M * K31_H * 2 : 0;
    for (int j = 0; j < P->n_my; j++) {
        if (P->dyn_sent[j]) {
            if (k31_pexlink_recv_wait_dyn((k31_pexlink*)P->link[j], P->cnt_dyn_d + j, K31_D * 2, extra_b, s)) return -1;
            continue;
        }
        if (!P->sent[j]) continue;
        const int n = P->mp[j] > 0 ? P->mp[j] : 0;
        if (k31_pexlink_recv_wait_only((k31_pexlink*)P->link[j], (size_t)n * K31_D * 2, s)) return -1;
    }
    return 0;
#else
    (void)s;
    return -1;
#endif
}

int pex_eng_scatter_chunk_y16(k31_pex_eng* P, __nv_bfloat16* chunk_base, int row_lo, int row_hi, cudaStream_t s) {
    if (!P || !P->n_my || row_hi <= row_lo) return 0;
#ifdef K31_PEXLINK
    if (!chunk_base || ((uintptr_t)chunk_base & 15)) return -1;
    for (int j = 0; j < P->n_my; j++) {
        if (P->dyn_sent[j]) {
            if (row_hi <= P->r_lo[j] || row_lo >= P->r_hi[j]) continue;
            k31_pexlink* lk = (k31_pexlink*)P->link[j];
            const uint8_t* recv_bf16 = (const uint8_t*)k31_pexlink_recv_ptr(lk);
            const int span_j = P->r_hi[j] - P->r_lo[j];
            const int max_rows = (row_hi - row_lo) < span_j ? (row_hi - row_lo) : span_j;
            const size_t max_packs = (size_t)max_rows * (K31_D / 8);
            int nb = (int)((max_packs + 255) / 256);
            if (nb < 1) nb = 1;
            if (nb > 512) nb = 512;
            pex_k_scatter_add_y16_chunk_dyn<<<nb, 256, 0, s>>>(chunk_base, recv_bf16, P->rows + (size_t)j * P->mmax,
                                                               P->cnt_dyn_d + j, row_lo, row_hi);
            PEX_CU(cudaGetLastError());
            continue;
        }
        if (!P->sent[j]) continue;
        const int n = P->mp[j];
        if (n <= 0 || row_hi <= P->r_lo[j] || row_lo >= P->r_hi[j]) continue;
        k31_pexlink* lk = (k31_pexlink*)P->link[j];
        const uint8_t* recv_bf16 = (const uint8_t*)k31_pexlink_recv_ptr(lk);
        const int max_rows = row_hi - row_lo < n ? (row_hi - row_lo) : n;
        const size_t max_packs = (size_t)max_rows * (K31_D / 8);
        int nb = (int)((max_packs + 255) / 256);
        if (nb < 1) nb = 1;
        if (nb > 512) nb = 512;
        pex_k_scatter_add_y16_chunk<<<nb, 256, 0, s>>>(chunk_base, recv_bf16, P->rows + (size_t)j * P->mmax, n, row_lo, row_hi);
        PEX_CU(cudaGetLastError());
    }
    return 0;
#else
    (void)chunk_base; (void)row_lo; (void)row_hi; (void)s;
    return -1;
#endif
}

int pex_eng_done_y16(k31_pex_eng* P, cudaStream_t s) {
    if (!P || !P->n_my) return 0;
#ifdef K31_PEXLINK
    const size_t extra_b = P->cc_inflight_M > 0 ? (size_t)P->cc_inflight_M * K31_H * 2 : 0;
    P->cc_inflight_M = 0;
    for (int j = 0; j < P->n_my; j++) {
        if (P->dyn_sent[j]) {
            P->dyn_sent[j] = 0;
            if (k31_pexlink_recv_done_dyn((k31_pexlink*)P->link[j], P->cnt_dyn_d + j, K31_D * 2, extra_b, s)) return -1;
            continue;
        }
        if (!P->sent[j]) continue;
        const int n = P->mp[j] > 0 ? P->mp[j] : 0;
        P->sent[j] = 0;
        if (k31_pexlink_recv_mark_done((k31_pexlink*)P->link[j], (size_t)n * K31_D * 2, s)) return -1;
    }
    return 0;
#else
    (void)s;
    return -1;
#endif
}

// ---------------------------------------------------------------------------------------------------------- check
__global__ void pex_k_cmp(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, size_t n, unsigned* bad) {
    unsigned c = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) c += a[i] != b[i];
    if (c) atomicAdd(bad, c);
}
int pex_eng_check(k31_pex_eng* P, int L, int M, const k31_moe_layer* own, const __nv_bfloat16* lat, const int32_t* ridx,
                  const float* rw, void* ws, size_t ws_bytes, cudaStream_t s) {
    if (!P->check || !P->emu || !P->n_my || M > K31_PEX_MROWS) return 0;
    const int8_t* ow = P->owner_d + (size_t)L * K31_E;
    for (int j = 0; j < P->n_my; j++) {
        const k31_pex_tables* T = P->tabs[j];
        if (!T->have[L]) continue;
        if (pex_mask_own(ridx, ow, P->my[j], M * K31_TOPK, P->ridx_p, s)) return -1;
        if (k31_moe_experts_dev(own, lat, P->ridx_p, rw, M, P->ytmp, ws, ws_bytes, s) ||
            k31_moe_experts_dev(&T->t[L][P->rank], lat, P->ridx_p, rw, M, P->yres, ws, ws_bytes, s)) return -1;
        PEX_CU(cudaMemsetAsync(P->d_bad, 0, 4, s));
        pex_k_cmp<<<64, 256, 0, s>>>((const uint32_t*)P->ytmp, (const uint32_t*)P->yres, (size_t)M * K31_D, P->d_bad);
        unsigned bad = 0;
        PEX_CU(cudaMemcpyAsync(&bad, P->d_bad, 4, cudaMemcpyDeviceToHost, s));
        PEX_CU(cudaStreamSynchronize(s));
        P->ck_calls++; P->ck_bad += bad; P->ck_vals += (long)M * K31_D;
        if (bad) fprintf(stderr, "[rank %d] PEX_CHECK MISMATCH L%d node %d M %d: %u of %d values differ\n", P->rank, L, P->my[j], M, bad, M * K31_D);
    }
    if (L < P->ck_last_layer) fprintf(stderr, "[rank %d] PEX_CHECK %ld calls, %ld fp32 values, %ld bitwise differences\n", P->rank, P->ck_calls, P->ck_vals, P->ck_bad);
    P->ck_last_layer = L;
    return 0;
}

// ------------------------------------------------------------------------------------------- the exchange (pex.h)
static int swap_entry(const k31_moe_layer* t, int e, k31_moe_expert* out) {
    return cudaMemcpy(out, t->experts + e, sizeof *out, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}
static int swap_present(const k31_moe_expert* x) { return x->tr[0] && x->tr[1] && x->tr[2]; }
static int swap_absent(const k31_moe_expert* x) { return !x->tr[0] && !x->tr[1] && !x->tr[2]; }
int pex_eng_swap_cap(const k31_pex_eng* P) {
    if (!P || !P->link_on) return 0;
    const size_t rq = K31_PEX_HDR + (size_t)P->mmax * K31_PEX_ROW, rs = (size_t)P->mmax * K31_PEX_RES_ROW;
    size_t n = rq > K31_PEX_SWAP_HDR ? (rq - K31_PEX_SWAP_HDR) / K31_PEX_SWAP_EXPERT : 0;
    if (rs / K31_PEX_SWAP_EXPERT < n) n = rs / K31_PEX_SWAP_EXPERT;
    return (int)(n < K31_PEX_SWAP_MAX ? n : K31_PEX_SWAP_MAX);
}
int pex_eng_swap_check(const k31_pex_eng* P, const k31_moe_layer* own, int L, int p, const int* a, const int* b, int n) {
    if (!P || P->emu) return 1;
    if (L < 1 || L >= K31_LAYERS || p < 0 || p >= P->map.n_pex || !own) return 2;
    if (own->fmt != K31_MOE_FMT_MX4 || !own->skip) return 3;
    if (n < 1 || n > K31_PEX_SWAP_MAX) return 7;
    for (int k = 0; k < n; k++) {
        if (a[k] < 0 || a[k] >= K31_E || b[k] < 0 || b[k] >= K31_E) return 4;
        if (P->map.owner[L][a[k]] != p || P->map.owner[L][b[k]] != -1) return 4;
        for (int q = 0; q < k; q++) if (a[q] == a[k] || b[q] == b[k]) return 5;
    }
    // every rank has the link sizes of its own start; the home ranks' links were made with the same --mmax
    const size_t rq = K31_PEX_HDR + (size_t)P->mmax * K31_PEX_ROW, rs = (size_t)P->mmax * K31_PEX_RES_ROW;
    if (rq < K31_PEX_SWAP_HDR + K31_PEX_SWAP_EXPERT || rs < K31_PEX_SWAP_EXPERT) return 6;
    return 0;
}
// the home rank's talk with the node: the b's whole to it, the a's whole back into snd (rank sl's block). 0 ok
static int swap_node(k31_pex_eng* P, int L, int p, const int* a, const int* b, int n, uint8_t* snd, const uint8_t* rcv, size_t bpp, cudaStream_t s) {
    const size_t XB = 3 * (size_t)K31_MX4_SLICE_BYTES;
    const int h = P->map.home[p], me = P->rank;
    int li = -1; for (int j = 0; j < P->n_my; j++) if (P->my[j] == p && P->my_role[j] == 0) li = j;
    const int cap = pex_eng_swap_cap(P);
    if (li < 0 || cap < 1) { fprintf(stderr, "[rank %d] pex swap: no link to node %d here\n", me, p); return -1; }
    k31_pexlink* lk = (k31_pexlink*)P->link[li];
    for (int k0 = 0; k0 < n; k0 += cap) {      // the link holds `cap` experts a request
        const int nn = n - k0 < cap ? n - k0 : cap;
        const size_t body = (size_t)nn * K31_PEX_SWAP_EXPERT;
        uint32_t hd[K31_PEX_SWAP_HDR / 4]; memset(hd, 0, sizeof hd);
        hd[0] = K31_PEX_MAGIC; hd[1] = (uint32_t)L; hd[2] = (uint32_t)nn; hd[3] = K31_PEX_SWAP_FLAG;
        for (int i = 0; i < nn; i++) { hd[4 + 2 * i] = (uint32_t)a[k0 + i]; hd[5 + 2 * i] = (uint32_t)b[k0 + i]; }
        if (cudaMemcpyAsync(P->req, hd, sizeof hd, cudaMemcpyHostToDevice, s) != cudaSuccess || k31_sync(s) != cudaSuccess) return -1;      // hd is on the stack
        for (int i = 0; i < nn; i++) for (int sl = 0; sl < 8; sl++) {      // rank sl's slices (its own from the send buffer)
            const uint8_t* src = (sl == me ? snd : rcv) + (size_t)(sl == me ? h : sl) * bpp + (size_t)(k0 + i) * XB;
            if (cudaMemcpyAsync(P->req + K31_PEX_SWAP_HDR + ((size_t)i * 8 + sl) * XB, src, XB, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
        }
        // the answer is taken by the link's add kernel (it waits and marks the response used; its sums in yres are
        // not used) and then read as it came from the link's receive area
        if (k31_pexlink_send_req(lk, P->req, K31_PEX_SWAP_HDR + body, s) || k31_pexlink_recv_add_f32(lk, P->yres, body / 4, s) ||
            k31_sync(s) != cudaSuccess) { fprintf(stderr, "[rank %d] pex swap: the request to node %d failed\n", me, p); return -1; }
        { char msg[300]; if (k31_pexlink_status(lk, msg, sizeof msg)) { fprintf(stderr, "[rank %d] pex swap: link to node %d: %s\n", me, p, msg); return -1; } }
        const uint8_t* rs = (const uint8_t*)k31_pexlink_recv_ptr(lk);
        for (int i = 0; i < nn; i++) for (int sl = 0; sl < 8; sl++)
            if (cudaMemcpyAsync(snd + (size_t)sl * bpp + (size_t)(k0 + i) * XB, rs + ((size_t)i * 8 + sl) * XB, XB, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
        if (k31_sync(s) != cudaSuccess) return -1;
    }
    return 0;
}
// a rank's word to every other rank, at the end of each peer's block: 1 = fine so far, 2 = it could not
static int swap_word_put(uint8_t* snd, int W, size_t bpp, size_t dat, int word, cudaStream_t s) {
    const uint32_t nt[2] = {K31_PEX_SWAP_WORD, (uint32_t)word};
    for (int r = 0; r < W; r++)
        if (cudaMemcpyAsync(snd + (size_t)r * bpp + dat, nt, sizeof nt, cudaMemcpyHostToDevice, s) != cudaSuccess) return -1;
    return k31_sync(s) == cudaSuccess ? 0 : -1;      // nt is on the stack
}
static int swap_word_get(const uint8_t* rcv, int from, size_t bpp, size_t dat, int* word) {
    uint32_t nt[2] = {0, 0};
    if (cudaMemcpy(nt, rcv + (size_t)from * bpp + dat, sizeof nt, cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (nt[0] != K31_PEX_SWAP_WORD || nt[1] != 1) *word = 2;
    return 0;
}
// Every peer's block ends with a word (K31_PEX_SWAP_NOTE bytes). In
// the first exchange every rank says whether its own tables allow the batch; in the second the home rank says whether
// the node took the experts. So when a rank or the node cannot, every rank learns it at the same point and returns -3
// together with its own experts unchanged, and no rank waits for one that left. (A rank that fails alone, with a CUDA
// or NCCL error or no memory, still returns < 0 by itself: the others may then wait, as in any step of the engine.)
int pex_eng_swap(k31_pex_eng* P, struct k31_comm* c, k31_moe_layer* own, int L, int p, const int* a, const int* b, int n, cudaStream_t s) {
    const size_t SB = K31_MX4_SLICE_BYTES, XB = 3 * SB, dat = (size_t)n * XB, bpp = dat + K31_PEX_SWAP_NOTE;      // a peer's block: a rank's part of the batch, the word
    const int W = c->world, h = P->map.home[p], me = P->rank;
    if (W != K31_TP || h < 0 || h >= W) return -1;
    k31_moe_expert* tab = (k31_moe_expert*)own->experts;
    k31_moe_expert eb[K31_PEX_SWAP_MAX], ea;
    uint8_t *snd = 0, *rcv = 0;
    int rc = -1, word = 1;
    if (cudaMalloc((void**)&snd, (size_t)W * bpp) != cudaSuccess || cudaMalloc((void**)&rcv, (size_t)W * bpp) != cudaSuccess ||
        cudaMemsetAsync(snd, 0, (size_t)W * bpp, s) != cudaSuccess) { fprintf(stderr, "[rank %d] pex swap: no memory for %zu MB\n", me, 2 * W * bpp >> 20); goto out; }
    // 1. this rank's slices of the experts that leave the TP ranks, to the home rank of the node
    for (int k = 0; k < n && word == 1; k++) {
        if (swap_entry(own, b[k], &eb[k]) || swap_entry(own, a[k], &ea)) goto out;
        if (!swap_present(&eb[k]) || !swap_absent(&ea)) {
            fprintf(stderr, "[rank %d] pex swap: L%d the table disagrees with the map (expert %d present %d, expert %d absent %d)\n", me, L, b[k],
                    swap_present(&eb[k]), a[k], swap_absent(&ea));
            word = 2; break;
        }
        for (int j = 0; j < 3; j++)
            if (cudaMemcpyAsync(snd + (size_t)h * bpp + (size_t)k * XB + (size_t)j * SB, eb[k].tr[j], SB, cudaMemcpyDeviceToDevice, s) != cudaSuccess) goto out;
    }
    if (swap_word_put(snd, W, bpp, dat, word, s)) goto out;
    if (comm_alltoall(c, snd, rcv, bpp, s) || k31_sync(s) != cudaSuccess) { fprintf(stderr, "[rank %d] pex swap: the first exchange between the ranks failed\n", me); goto out;
    }
    for (int r = 0; r < W; r++) if (r != me && swap_word_get(rcv, r, bpp, dat, &word)) goto out;
    if (word != 1) {
        fprintf(stderr, "[rank %d] pex swap: L%d node %d: a rank's tables do not allow the batch; nothing was changed anywhere\n", me, L, p);
        rc = -3; goto out;
    }
    // 2. the home rank: the b's whole to the node, the a's whole back; its word to every rank
    if (me == h) {
        if (swap_node(P, L, p, a, b, n, snd, rcv, bpp, s)) word = 2;
        if (swap_word_put(snd, W, bpp, dat, word, s)) goto out;
    }
    rc = -2;      // from here the node may hold the new experts
    // 3. every rank its slice of the experts that come, with the home rank's word
    if (comm_alltoall(c, snd, rcv, bpp, s) || k31_sync(s) != cudaSuccess) { fprintf(stderr, "[rank %d] pex swap: the second exchange between the ranks failed\n", me); goto out; }
    if (me != h && swap_word_get(rcv, h, bpp, dat, &word)) goto out;
    if (word != 1) {
        fprintf(stderr, "[rank %d] pex swap: L%d node %d did not take the experts (the word of its home rank %d): this rank's experts are as before, "
                "the node's may not be\n", me, L, p, h);
        rc = -3; goto out;
    }
    // 4. over the leaving experts' bytes; the table entries move with them; the map
    for (int k = 0; k < n; k++) {
        const uint8_t* src = (me == h ? snd : rcv) + (size_t)h * bpp + (size_t)k * XB;
        for (int j = 0; j < 3; j++)
            if (cudaMemcpyAsync((void*)eb[k].tr[j], src + (size_t)j * SB, SB, cudaMemcpyDeviceToDevice, s) != cudaSuccess) goto out;
    }
    if (k31_sync(s) != cudaSuccess) goto out;
    memset(&ea, 0, sizeof ea);
    for (int k = 0; k < n; k++) {
        if (cudaMemcpy(tab + a[k], &eb[k], sizeof ea, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(tab + b[k], &ea, sizeof ea, cudaMemcpyHostToDevice) != cudaSuccess) goto out;
        P->map.owner[L][a[k]] = -1; P->map.owner[L][b[k]] = (int8_t)p;
    }
    if (cudaMemcpy(P->owner_d + (size_t)L * K31_E, P->map.owner[L], K31_E, cudaMemcpyHostToDevice) != cudaSuccess) goto out;
    rc = 0;
out:
    if (snd) cudaFree(snd);
    if (rcv) cudaFree(rcv);
    return rc;
}
int pex_node_swap(k31_pex_tables* T, int8_t* own_h, int8_t* owner_d, int pex, const void* req, size_t bytes, void* out, size_t out_max,
                  size_t* out_bytes, cudaStream_t s) {
    const size_t SB = K31_MX4_SLICE_BYTES, XB = 3 * SB;
    const uint32_t* h = (const uint32_t*)req;
    const int L = (int)h[1], n = (int)h[2];
    *out_bytes = 0;
    if (bytes < K31_PEX_SWAP_HDR || h[0] != K31_PEX_MAGIC || !(h[3] & K31_PEX_SWAP_FLAG) || L < 1 || L >= K31_LAYERS || n < 1 || n > K31_PEX_SWAP_MAX ||
        bytes != K31_PEX_SWAP_HDR + (size_t)n * K31_PEX_SWAP_EXPERT || (size_t)n * K31_PEX_SWAP_EXPERT > out_max || T->whole || !T->have[L]) {
        fprintf(stderr, "pex swap (node %d): bad request (L %d, %d pairs, %zu bytes%s)\n", pex, L, n, bytes, T->whole ? ", whole tables: not supported" : "");
        return -1;
    }
    const int32_t* pr = (const int32_t*)(h + 4);
    const uint8_t* in = (const uint8_t*)req + K31_PEX_SWAP_HDR;
    int8_t* row = own_h + (size_t)L * K31_E;
    std::vector<k31_moe_expert> ea((size_t)n * 8);
    for (int k = 0; k < n; k++) {
        const int a = pr[2 * k], b = pr[2 * k + 1];
        if (a < 0 || a >= K31_E || b < 0 || b >= K31_E || row[a] != pex || row[b] == pex) { fprintf(stderr, "pex swap (node %d): L%d pair %d <-> %d is not (mine, not mine)\n", pex, L, a, b); return -1; }
        for (int q = 0; q < k; q++) if (pr[2 * q] == a || pr[2 * q + 1] == b) return -1;
        for (int sl = 0; sl < 8; sl++) {
            k31_moe_expert eb;
            if (T->t[L][sl].fmt != K31_MOE_FMT_MX4 || swap_entry(&T->t[L][sl], a, &ea[(size_t)k * 8 + sl]) || swap_entry(&T->t[L][sl], b, &eb) ||
                !swap_present(&ea[(size_t)k * 8 + sl]) || !swap_absent(&eb)) { fprintf(stderr, "pex swap (node %d): L%d slice %d: tables not as the map says (or not MXFP4)\n", pex, L, sl); return -1; }
        }
    }
    // the experts that leave, into the answer; only then the ones that come over their bytes
    for (int k = 0; k < n; k++) for (int sl = 0; sl < 8; sl++) for (int j = 0; j < 3; j++)
        if (cudaMemcpyAsync((uint8_t*)out + ((size_t)k * 8 + sl) * XB + (size_t)j * SB, ea[(size_t)k * 8 + sl].tr[j], SB, cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -1;
    if (k31_sync(s) != cudaSuccess) return -1;
    for (int k = 0; k < n; k++) for (int sl = 0; sl < 8; sl++) for (int j = 0; j < 3; j++)
        if (cudaMemcpyAsync((void*)ea[(size_t)k * 8 + sl].tr[j], in + ((size_t)k * 8 + sl) * XB + (size_t)j * SB, SB, cudaMemcpyHostToDevice, s) != cudaSuccess) return 1;
    if (k31_sync(s) != cudaSuccess) return 1;
    k31_moe_expert z; memset(&z, 0, sizeof z);
    for (int k = 0; k < n; k++) {
        const int a = pr[2 * k], b = pr[2 * k + 1];
        for (int sl = 0; sl < 8; sl++) {
            k31_moe_expert* tab = (k31_moe_expert*)T->t[L][sl].experts;
            if (cudaMemcpy(tab + b, &ea[(size_t)k * 8 + sl], sizeof z, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemcpy(tab + a, &z, sizeof z, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        }
        row[a] = -1; row[b] = (int8_t)pex;
    }
    if (cudaMemcpy(owner_d + (size_t)L * K31_E, row, K31_E, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
    *out_bytes = (size_t)n * K31_PEX_SWAP_EXPERT;
    return 0;
}

// ------------------------------------------------------------------------------------------- the 3 / 4 bit exchange (pex.h, host/bits.h)
int pex_eng_nodes(const k31_pex_eng* P) { return P ? P->map.n_pex : 0; }
int pex_eng_owner(const k31_pex_eng* P, int L, int e) {
    return P && L >= 0 && L < K31_LAYERS && e >= 0 && e < K31_E ? P->map.owner[L][e] : -1;
}
int pex_eng_bits_req(k31_pex_eng* P, int p, int op, int arg, const int32_t* body, int n, int32_t* ans, cudaStream_t s) {
    if (!P) return -1;
    int li = -1; for (int j = 0; j < P->n_my; j++) if (P->my[j] == p && P->my_role[j] == 0) li = j;
    if (li < 0) return 1;
    if (P->emu || !P->link_on || !P->link[li] || n < 0 || n % K31_BITS_PAIR_INTS) return -1;
    k31_pexlink* lk = (k31_pexlink*)P->link[li];
    const size_t bytes = K31_PEX_HDR + (size_t)n * 4;
    if (bytes > K31_PEX_HDR + (size_t)P->mmax * K31_PEX_ROW) { fprintf(stderr, "[rank %d] pex bits: %d pairs do not fit the link's request area\n", P->rank, n / K31_BITS_PAIR_INTS); return -1; }
    std::vector<uint32_t> hb(bytes / 4, 0);
    hb[0] = K31_PEX_MAGIC; hb[1] = (uint32_t)arg; hb[2] = (uint32_t)(n / K31_BITS_PAIR_INTS); hb[3] = K31_PEX_BITS_FLAG | (uint32_t)op;
    if (n) memcpy(&hb[4], body, (size_t)n * 4);
    if (cudaMemcpyAsync(P->req, hb.data(), bytes, cudaMemcpyHostToDevice, s) != cudaSuccess || k31_sync(s) != cudaSuccess) return -1;      // hb is on the heap of this call
    // the answer (16 bytes) is taken by the link's add kernel (its sums in yres are not used) and read as it came
    if (k31_pexlink_send_req(lk, P->req, bytes, s) || k31_pexlink_recv_add_f32(lk, P->yres, 4, s) || k31_sync(s) != cudaSuccess) {
        fprintf(stderr, "[rank %d] pex bits: the request to node %d failed\n", P->rank, p); return -1;
    }
    { char msg[300]; if (k31_pexlink_status(lk, msg, sizeof msg)) { fprintf(stderr, "[rank %d] pex bits: link to node %d: %s\n", P->rank, p, msg); return -1; } }
    if (cudaMemcpy(ans, k31_pexlink_recv_ptr(lk), 16, cudaMemcpyDefault) != cudaSuccess || ans[0] != K31_PEX_BITS_WORD) {
        fprintf(stderr, "[rank %d] pex bits: node %d answered something else\n", P->rank, p); return -1;
    }
    return 0;
}

static bx_job PJ;          // pexd: this node's exchange (one at a time, on its one link thread)
static int PJ_on;
int pex_node_bits(k31_pex_tables* T, const int8_t* own_h, int pex, const void* req, size_t bytes, int32_t* ans, cudaStream_t s) {
    const uint32_t* h = (const uint32_t*)req;
    const int op = (int)(h[3] & 0xffu), arg = (int)h[1], n = (int)h[2];
    ans[0] = K31_PEX_BITS_WORD; ans[1] = 0; ans[2] = 0; ans[3] = 0;
    if (op == K31_PEX_BITS_ABORT) {
        if (PJ_on) { bx_end(&PJ); PJ_on = 0; fprintf(stderr, "pexd %d: bit exchange aborted (another rank refused), nothing changed\n", pex); }
        return 0;
    }
    if (op == K31_PEX_BITS_COMMIT) {
        int k = -1;
        for (int i = 0; PJ_on && i < PJ.nb; i++) if (PJ.ext[(size_t)i] == arg) k = i;
        if (k < 0 || k != PJ.committed || bx_commit(&PJ, k, s)) {
            fprintf(stderr, "pexd %d: bit exchange: batch %d could not go into the tables (%s)\n", pex, arg, k < 0 ? "not in the plan" : "read or copy failed");
            ans[1] = -1; return -1;
        }
        if (k == PJ.nb - 1) {
            fprintf(stderr, "pexd %d: bit exchange done: %zu pairs, %.2f GB read in %.1f s of reads\n", pex, PJ.it.size(), PJ.bytes_read / 1e9, PJ.t_read);
            bx_end(&PJ); PJ_on = 0;
        }
        return 0;
    }
    if (op != K31_PEX_BITS_PLAN || n < 1 || bytes != K31_PEX_HDR + (size_t)n * 4 * K31_BITS_PAIR_INTS) { ans[1] = K31_BITS_E_LIST; return 0; }
    if (PJ_on) { ans[1] = K31_BITS_E_BUSY; return 0; }
    if (T->whole) { ans[1] = K31_BITS_E_TABLE; return 0; }
    const int32_t* v = (const int32_t*)((const uint8_t*)req + K31_PEX_HDR);
    const char* wj[3] = {"w1", "w3", "w2"};            // table order
    const char* part[3] = {"trellis", "suh", "svh"};
    std::map<std::string, st_file> hdr;
    auto header = [&](const std::string& path) -> const st_file* {
        auto it = hdr.find(path);
        if (it != hdr.end()) return &it->second;
        st_file f;
        if (st_open(path.c_str(), &f)) { fprintf(stderr, "pexd %d: bits: cannot open %s\n", pex, path.c_str()); return 0; }
        return &hdr.emplace(path, f).first->second;
    };
    auto src = [&](const st_file* f, const std::string& key, const char* dtype, bx_src* out) -> int {
        auto t = f->tensors.find(key);
        if (t == f->tensors.end() || t->second.dtype != dtype) return -1;
        out->file = bx_file(&PJ, f->path); out->off = f->data_base + t->second.begin; out->bytes = t->second.end - t->second.begin;
        return 0;
    };
    int code = K31_BITS_OK, last = -1;
    std::vector<uint8_t> seen((size_t)K31_LAYERS * K31_E, 0);
    for (int i = 0; i < n && !code; i++) {
        const int32_t* r = v + (size_t)K31_BITS_PAIR_INTS * i;      // {engine batch, Lu, u, Ld, d}
        const int b = r[0], Lu = r[1], u = r[2], Ld = r[3], d = r[4];
        if (b < last || Lu < 1 || Lu >= K31_LAYERS || Ld < 1 || Ld >= K31_LAYERS || u < 0 || u >= K31_E || d < 0 || d >= K31_E ||
            (Lu == Ld && u == d) || seen[(size_t)Lu * K31_E + u]++ || seen[(size_t)Ld * K31_E + d]++) { code = K31_BITS_E_LIST; break; }
        if (own_h[(size_t)Lu * K31_E + u] != pex || own_h[(size_t)Ld * K31_E + d] != pex) { code = K31_BITS_E_PLACE; break; }
        if (b != last) { PJ.ext.push_back(b); last = b; }
        bx_item x; x.Lu = Lu; x.u = u; x.Ld = Ld; x.d = d; x.batch = (int)PJ.ext.size() - 1;
        char preu[160], pred[160];
        snprintf(preu, sizeof preu, "language_model.model.layers.%d.block_sparse_moe.experts.", Lu);
        snprintf(pred, sizeof pred, "language_model.model.layers.%d.block_sparse_moe.experts.", Ld);
        for (int sl = 0; sl < 8 && !code; sl++) {
            bx_slice z; memset(&z, 0, sizeof z); z.tu = &T->t[Lu][sl]; z.td = &T->t[Ld][sl];
            for (int q = 0; q < 12; q++) z.s[q].file = -1;
            for (int j = 0; j < 3 && !code; j++) {      // u's MXFP4 slice: in one of the source files L??.q<Q> of Lu
                char kb[200]; snprintf(kb, sizeof kb, "%s%d.%s.mx4@tp%d", preu, u, wj[j], sl);
                for (int QQ = 0; QQ < 16 && z.s[j].file < 0; QQ++) {      // 8..15: a placement's (K31_PEX_DIR3)
                    char path[512];
                    if (QQ < 8) { pex_fpath(path, sizeof path, T->dir, pex, Lu, 'q', QQ); if (access(path, R_OK)) continue; }
                    else if (pex_fpath3(path, sizeof path, pex, Lu, 'q', QQ - 8)) continue;
                    const st_file* f = header(path);
                    if (!f) { code = K31_BITS_E_FILE; break; }
                    src(f, kb, "U8", &z.s[j]);
                }
                if (z.s[j].file < 0 && !code) { fprintf(stderr, "pexd %d: bits: %s in no L%02d.q? file\n", pex, kb, Lu); code = K31_BITS_E_FILE; }
            }
            char path[512]; pex_fpath(path, sizeof path, T->dir, pex, Ld, 's', sl);      // d's EXL3 slice: L??.s<sl> of Ld
            char path3[512]; const int has3 = !pex_fpath3(path3, sizeof path3, pex, Ld, 's', sl);      // a placement's
            const st_file* f = code || (has3 && access(path, R_OK)) ? 0 : header(path);
            const st_file* f3 = code || !has3 ? 0 : header(path3);
            if (!code && !f && !f3) code = K31_BITS_E_FILE;
            for (int j = 0; j < 3 && !code; j++) for (int q = 0; q < 3 && !code; q++) {
                const std::string k = std::string(pred) + std::to_string(d) + "." + wj[j] + "." + part[q];
                if ((!f || src(f, k, q ? "F16" : "I16", &z.s[3 + 3 * j + q])) && (!f3 || src(f3, k, q ? "F16" : "I16", &z.s[3 + 3 * j + q]))) {
                    fprintf(stderr, "pexd %d: bits: %s not in %s%s%s\n", pex, k.c_str(), path, f3 ? " nor " : "", f3 ? path3 : ""); code = K31_BITS_E_FILE;
                }
            }
            x.sl.push_back(z);
        }
        if (!code) code = bx_check(&PJ, x);
        if (code) fprintf(stderr, "pexd %d: bits: L%d u %d / L%d d %d: %s\n", pex, Lu, u, Ld, d, bits_why(code));
        else PJ.it.push_back(x);
    }
    if (!code) code = bx_layout(&PJ);
    if (!code) code = bx_go(&PJ);
    if (code) { bx_end(&PJ); ans[1] = code; return 0; }
    PJ_on = 1;
    double mb = 0; for (size_t k = 0; k < PJ.bbytes.size(); k++) mb += (double)PJ.bbytes[k] / 1e6;
    fprintf(stderr, "pexd %d: bit exchange of %d pairs planned: %d batches, %.1f MB to read, buffers 2 x %.1f MB\n", pex, n, PJ.nb, mb, PJ.cap / 1e6);
    return 0;
}
