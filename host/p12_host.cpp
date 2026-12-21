// host/p12_host.cpp: the host side of the lossless 12-bit form of BF16 matrices (include/k31_p12.h; kernels/linear/p12.cu): pack, unpack and the
// main walk's weight bits. Plain C++, no GPU. The loader packs with it; tests/linear/test_p12.cu and
// tests/linear/p12_cpu.cpp check it (pack -> unpack gives the bits back for every bf16 value).
#include "k31_p12.h"
#include <string.h>
#include <thread>
#include <vector>

static inline int p12_ok(int n, int k) { return n > 0 && k >= K31_P12_CHUNK && k % K31_P12_CHUNK == 0 && k <= 65536; }
static inline int p12_exp(uint16_t w) { return (w >> 7) & 0xff; }
// the group's base B (at least 15, so that B - 15 + e, e = 1..15, is a valid field). When all the group's non-zero
// weights fit one window of 15 exponents, B is the largest exponent field (the usual case). Else
// B is the top of the window [B - 14, B] that holds the most weights: the few weights above it become the exceptions.
// Ties: the larger B.
static inline int p12_base(const uint16_t* w) {
    int lo = 256, hi = 0;
    for (int j = 0; j < K31_P12_CHUNK; j++) { const int e = p12_exp(w[j]); if (e) { if (e < lo) lo = e; if (e > hi) hi = e; } }
    if (hi == 0) return 15;                             // only zeros / denormals
    if (hi - lo <= 14) return hi > 15 ? hi : 15;
    int h[256];
    memset(h, 0, sizeof h);
    for (int j = 0; j < K31_P12_CHUNK; j++) h[p12_exp(w[j])]++;
    int best = 15, bc = -1, c = 0;
    for (int e = 1; e <= 15; e++) c += h[e];            // the window [1, 15] of B = 15
    for (int B = 15; B <= 255; B++) {
        if (B > 15) c += h[B] - h[B - 15];              // [B - 14, B] from [B - 15, B - 1]
        if (c >= bc) { bc = c; best = B; }
    }
    return best;
}
// the code of w in a group of base B, or 0 when it is an exception (exponent field 0 = zero / denormal, more than 14
// below B, or above B). A code never is 0 otherwise (its e is 1..15).
static inline uint32_t p12_code(uint16_t w, int B) {
    const int ex = p12_exp(w), e = ex - B + 15;
    if (ex == 0 || e < 1 || e > 15) return 0;
    return ((uint32_t)(w >> 15) << 11) | ((uint32_t)e << 7) | (w & 0x7fu);
}

extern "C" long long k31_p12_count_exc(const uint16_t* W, int n, int k) {
    if (!W || !p12_ok(n, k)) return -1;
    long long c = 0;
    for (int i = 0; i < n; i++)
        for (int c0 = 0; c0 < k; c0 += K31_P12_CHUNK) {
            const uint16_t* g = W + (size_t)i * k + c0;
            const int B = p12_base(g);
            for (int j = 0; j < K31_P12_CHUNK; j++) c += (g[j] != 0u && p12_code(g[j], B) == 0);
        }
    return c;
}

extern "C" int k31_p12_pack_host(const uint16_t* W, int n, int k, uint8_t* data, uint8_t* base, uint32_t* exc_ptr, uint32_t* exc) {
    if (!W || !data || !base || !exc_ptr || !p12_ok(n, k)) return -1;
    const int nch = k / K31_P12_CHUNK;
    uint32_t ne = 0;
    for (int i = 0; i < n; i++) {
        exc_ptr[i] = ne;
        for (int c = 0; c < nch; c++) {
            const uint16_t* g = W + (size_t)i * k + (size_t)c * K31_P12_CHUNK;
            uint8_t* d = data + ((size_t)i * nch + c) * K31_P12_CHUNK_B;
            const int B = p12_base(g);
            base[(size_t)i * nch + c] = (uint8_t)B;
            for (int l = 0; l < 32; l++) {
                uint32_t w0 = 0, w1 = 0, w2 = 0;      // the lane's 96 bits, code t at bits 12 t ..
                for (int t = 0; t < 8; t++) {
                    const uint16_t wv = g[8 * l + t];
                    const uint32_t cd = p12_code(wv, B);
                    if (!cd && wv != 0u) { if (!exc) return -1; exc[ne++] = ((uint32_t)wv << 16) | (uint32_t)(c * K31_P12_CHUNK + 8 * l + t); }
                    const int b = 12 * t;             // bit position in the 96
                    if (b < 32) { w0 |= cd << b; if (b > 20) w1 |= cd >> (32 - b); }
                    else if (b < 64) { w1 |= cd << (b - 32); if (b > 52) w2 |= cd >> (64 - b); }
                    else w2 |= cd << (b - 64);
                }
                memcpy(d + 8 * l, &w0, 4); memcpy(d + 8 * l + 4, &w1, 4); memcpy(d + 256 + 4 * l, &w2, 4);
            }
        }
    }
    exc_ptr[n] = ne;
    return 0;
}

// the lane's 8 codes from its three words (the kernel's extraction, written the same way)
static inline void p12_codes(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t* c) {
    c[0] = w0 & 0xfffu; c[1] = (w0 >> 12) & 0xfffu; c[2] = ((w0 >> 24) | (w1 << 8)) & 0xfffu; c[3] = (w1 >> 4) & 0xfffu;
    c[4] = (w1 >> 16) & 0xfffu; c[5] = ((w1 >> 28) | (w2 << 4)) & 0xfffu; c[6] = (w2 >> 8) & 0xfffu; c[7] = w2 >> 20;
}
// fp32 bits of a code in a group of base B (the kernel's formula): 0 for the escape
static inline uint32_t p12_bits(uint32_t v, int B) {
    const uint32_t b = ((uint32_t)(B - 15) << 23) + ((v & 0x7ffu) << 16) + ((v & 0x800u) << 20);
    return (v & 0x780u) ? b : 0u;
}

extern "C" uint32_t k31_p12_main_bits(const k31_p12_mat* p, int i, int j) {
    const int nch = p->k / K31_P12_CHUNK, c = j / K31_P12_CHUNK, l = (j % K31_P12_CHUNK) / 8, t = j % 8;
    const uint8_t* d = p->data + ((size_t)i * nch + c) * K31_P12_CHUNK_B;
    uint32_t w0, w1, w2, cd[8];
    memcpy(&w0, d + 8 * l, 4); memcpy(&w1, d + 8 * l + 4, 4); memcpy(&w2, d + 256 + 4 * l, 4);
    p12_codes(w0, w1, w2, cd);
    return p12_bits(cd[t], p->base[(size_t)i * nch + c]);
}

extern "C" int k31_p12_unpack_host(const k31_p12_mat* p, uint16_t* W) {
    if (!p || !W || !p->data || !p->base || !p->exc_ptr || !p12_ok(p->n, p->k)) return -1;
    const int n = p->n, k = p->k, nch = k / K31_P12_CHUNK;
    for (int i = 0; i < n; i++) {
        for (int c = 0; c < nch; c++) {
            const uint8_t* d = p->data + ((size_t)i * nch + c) * K31_P12_CHUNK_B;
            const int B = p->base[(size_t)i * nch + c];
            for (int l = 0; l < 32; l++) {
                uint32_t w0, w1, w2, cd[8];
                memcpy(&w0, d + 8 * l, 4); memcpy(&w1, d + 8 * l + 4, 4); memcpy(&w2, d + 256 + 4 * l, 4);
                p12_codes(w0, w1, w2, cd);
                for (int t = 0; t < 8; t++) W[(size_t)i * k + (size_t)c * K31_P12_CHUNK + 8 * l + t] = (uint16_t)(p12_bits(cd[t], B) >> 16);
            }
        }
        for (uint32_t e = p->exc_ptr[i]; e < p->exc_ptr[i + 1]; e++) {
            if (!p->exc) return -1;
            W[(size_t)i * k + (p->exc[e] & 0xffffu)] = (uint16_t)(p->exc[e] >> 16);
        }
    }
    return 0;
}

// ---- the loader's entry: one blob a matrix, packed by row ranges in threads
static inline size_t p12_al(size_t x) { return (x + 255) & ~(size_t)255; }
namespace {
struct p12_part { int i0, i1, rc; std::vector<uint32_t> ptr, exc; };
}
int k31_p12_pack_blob(const uint16_t* W, int n, int k, int threads, int verify, std::vector<uint8_t>* blob, size_t off[4], uint32_t* n_exc) {
    if (!W || !blob || !off || !n_exc || !p12_ok(n, k)) return -1;
    const int nch = k / K31_P12_CHUNK;
    int T = threads < 1 ? 1 : threads;
    if (T > n) T = n;
    if (T > 64) T = 64;
    off[0] = 0;
    off[1] = p12_al(k31_p12_data_bytes(n, k));
    off[2] = off[1] + p12_al(k31_p12_base_bytes(n, k));
    off[3] = off[2] + p12_al(((size_t)n + 1) * 4);
    blob->assign(off[3], 0);
    uint8_t* const B = blob->data();      // (not resized while the threads run)
    std::vector<p12_part> P((size_t)T);
    for (int t = 0; t < T; t++) { P[t].i0 = (int)((long long)n * t / T); P[t].i1 = (int)((long long)n * (t + 1) / T); P[t].rc = 0; }
    auto work = [&](p12_part* q) {
        const int ni = q->i1 - q->i0;
        const uint16_t* w = W + (size_t)q->i0 * k;
        const long long ne = k31_p12_count_exc(w, ni, k);
        if (ne < 0) { q->rc = -1; return; }
        q->ptr.assign((size_t)ni + 1, 0); q->exc.assign((size_t)ne + 1, 0);
        uint8_t* d = B + off[0] + (size_t)q->i0 * nch * K31_P12_CHUNK_B;
        uint8_t* b = B + off[1] + (size_t)q->i0 * nch;
        q->rc = k31_p12_pack_host(w, ni, k, d, b, q->ptr.data(), q->exc.data());
        if (!q->rc && q->ptr[ni] != (uint32_t)ne) q->rc = -1;
        if (!q->rc && verify) {
            k31_p12_mat m;
            m.data = d; m.base = b; m.exc_ptr = q->ptr.data(); m.exc = q->exc.data(); m.n = ni; m.k = k; m.n_exc = (uint32_t)ne;
            std::vector<uint16_t> u((size_t)ni * k);
            if (k31_p12_unpack_host(&m, u.data()) || memcmp(u.data(), w, (size_t)ni * k * 2)) q->rc = -2;
        }
        q->exc.resize((size_t)ne);
    };
    if (T == 1) work(&P[0]);
    else {
        std::vector<std::thread> th;
        for (int t = 0; t < T; t++) th.emplace_back(work, &P[t]);
        for (auto& x : th) x.join();
    }
    size_t ne = 0;
    for (int t = 0; t < T; t++) { if (P[t].rc) return P[t].rc; ne += P[t].exc.size(); }
    if (ne > 0xffffffffull) return -1;
    blob->resize(off[3] + p12_al(ne * 4), 0);
    uint32_t* ep = reinterpret_cast<uint32_t*>(blob->data() + off[2]);
    uint32_t* ex = reinterpret_cast<uint32_t*>(blob->data() + off[3]);
    uint32_t at = 0;
    for (int t = 0; t < T; t++) {
        for (int i = P[t].i0; i < P[t].i1; i++) ep[i] = at + P[t].ptr[(size_t)(i - P[t].i0)];
        if (!P[t].exc.empty()) memcpy(ex + at, P[t].exc.data(), P[t].exc.size() * 4);
        at += (uint32_t)P[t].exc.size();
    }
    ep[n] = at;
    *n_exc = at;
    return 0;
}
