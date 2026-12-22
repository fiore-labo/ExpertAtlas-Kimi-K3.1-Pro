// host/s8_store.cpp: Universal Slice-8 (IR = 384) Canonical Cache, Distributed Startup Slicer,
// Peer-to-Peer RoCE Completer, and 3-Tier Lossless Verifier.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "s8_store.h"
#include "st.h"
#include <malloc.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_SHA2))
#include <arm_neon.h>
#define K31_S8_HW_SHA256 1
#endif

static double s8_now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline uint64_t s8_rotl64(uint64_t x, int r) {
    return r ? ((x << r) | (x >> (64 - r))) : x;
}

// ---------------------------------------------------------------------------
// 1. Hardware-accelerated Castagnoli CRC32C-pair (64-bit) & FIPS-180-4 SHA-256
// ---------------------------------------------------------------------------
#if !(defined(__aarch64__) && defined(__ARM_FEATURE_CRC32))
static uint32_t s8_crc32c_tab[256];
static pthread_once_t s8_crc_once = PTHREAD_ONCE_INIT;

static void s8_init_crc_tab() {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        s8_crc32c_tab[i] = c;
    }
}

static uint32_t s8_crc32c_sw(uint32_t crc, const uint8_t* p, size_t n) {
    pthread_once(&s8_crc_once, s8_init_crc_tab);
    for (size_t i = 0; i < n; i++) crc = s8_crc32c_tab[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return crc;
}
#endif

static uint32_t s8_crc32c_fast(uint32_t crc, const uint8_t* p, size_t n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (n > 0 && ((uintptr_t)p & 7u)) { crc = __crc32cb(crc, *p++); n--; }
    while (n >= 8) {
        uint64_t w;
        memcpy(&w, p, 8);
        crc = __crc32cd(crc, w);
        p += 8; n -= 8;
    }
    while (n > 0) { crc = __crc32cb(crc, *p++); n--; }
    return crc;
#else
    return s8_crc32c_sw(crc, p, n);
#endif
}

uint64_t s8_crc64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    const uint32_t lo = s8_crc32c_fast(0xffffffffu, p, len) ^ 0xffffffffu;
    const uint32_t hi = s8_crc32c_fast(0x9e3779b9u, p, len) ^ 0xffffffffu;
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

namespace {
struct sha256_ctx {
    uint32_t h[8];
    uint64_t bits;
    uint8_t  buf[64];
    size_t   nbuf;
};

static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfc, 0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(sha256_ctx* c, const uint8_t blk[64]) {
#if defined(K31_S8_HW_SHA256)
    uint32x4_t state0 = vld1q_u32(&c->h[0]);
    uint32x4_t state1 = vld1q_u32(&c->h[4]);
    const uint32x4_t orig0 = state0;
    const uint32x4_t orig1 = state1;

    uint32x4_t msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0)));
    uint32x4_t msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));

    uint32x4_t tmp, sav;
    #define S8_SHA_RND_UPD(m0, m1, m2, m3, koff) do { \
        tmp = vaddq_u32((m0), vld1q_u32(&SHA256_K[(koff)])); \
        sav = state0; \
        state0 = vsha256hq_u32(state0, state1, tmp); \
        state1 = vsha256h2q_u32(state1, sav, tmp); \
        (m0) = vsha256su0q_u32((m0), (m1)); \
        (m0) = vsha256su1q_u32((m0), (m2), (m3)); \
    } while (0)
    #define S8_SHA_RND_FIN(m0, koff) do { \
        tmp = vaddq_u32((m0), vld1q_u32(&SHA256_K[(koff)])); \
        sav = state0; \
        state0 = vsha256hq_u32(state0, state1, tmp); \
        state1 = vsha256h2q_u32(state1, sav, tmp); \
    } while (0)

    S8_SHA_RND_UPD(msg0, msg1, msg2, msg3,  0);
    S8_SHA_RND_UPD(msg1, msg2, msg3, msg0,  4);
    S8_SHA_RND_UPD(msg2, msg3, msg0, msg1,  8);
    S8_SHA_RND_UPD(msg3, msg0, msg1, msg2, 12);
    S8_SHA_RND_UPD(msg0, msg1, msg2, msg3, 16);
    S8_SHA_RND_UPD(msg1, msg2, msg3, msg0, 20);
    S8_SHA_RND_UPD(msg2, msg3, msg0, msg1, 24);
    S8_SHA_RND_UPD(msg3, msg0, msg1, msg2, 28);
    S8_SHA_RND_UPD(msg0, msg1, msg2, msg3, 32);
    S8_SHA_RND_UPD(msg1, msg2, msg3, msg0, 36);
    S8_SHA_RND_UPD(msg2, msg3, msg0, msg1, 40);
    S8_SHA_RND_UPD(msg3, msg0, msg1, msg2, 44);
    S8_SHA_RND_FIN(msg0, 48);
    S8_SHA_RND_FIN(msg1, 52);
    S8_SHA_RND_FIN(msg2, 56);
    S8_SHA_RND_FIN(msg3, 60);

    #undef S8_SHA_RND_UPD
    #undef S8_SHA_RND_FIN

    vst1q_u32(&c->h[0], vaddq_u32(state0, orig0));
    vst1q_u32(&c->h[4], vaddq_u32(state1, orig1));
#else
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) | ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ror32(w[i-15], 7) ^ ror32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ror32(w[i-2], 17) ^ ror32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = c->h[0], b = c->h[1], cc = c->h[2], d = c->h[3];
    uint32_t e = c->h[4], f = c->h[5], g = c->h[6], hh = c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g;  c->h[7] += hh;
#endif
}

static void sha256_init(sha256_ctx* c) {
    c->h[0] = 0x6a09e667u; c->h[1] = 0xbb67ae85u; c->h[2] = 0x3c6ef372u; c->h[3] = 0xa54ff53au;
    c->h[4] = 0x510e527fu; c->h[5] = 0x9b05688cu; c->h[6] = 0x1f83d9abu; c->h[7] = 0x5be0cd19u;
    c->bits = 0; c->nbuf = 0;
}

static void sha256_update(sha256_ctx* c, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    c->bits += (uint64_t)len * 8u;
    if (c->nbuf) {
        size_t take = 64 - c->nbuf;
        if (take > len) take = len;
        memcpy(c->buf + c->nbuf, p, take);
        c->nbuf += take; p += take; len -= take;
        if (c->nbuf == 64) { sha256_block(c, c->buf); c->nbuf = 0; }
    }
    while (len >= 64) { sha256_block(c, p); p += 64; len -= 64; }
    if (len) { memcpy(c->buf, p, len); c->nbuf = len; }
}

static void sha256_final(sha256_ctx* c, uint8_t out[32]) {
    c->buf[c->nbuf++] = 0x80u;
    if (c->nbuf > 56) {
        memset(c->buf + c->nbuf, 0, 64 - c->nbuf);
        sha256_block(c, c->buf);
        c->nbuf = 0;
    }
    memset(c->buf + c->nbuf, 0, 56 - c->nbuf);
    for (int i = 0; i < 8; i++) c->buf[56 + i] = (uint8_t)(c->bits >> (56 - 8 * i));
    sha256_block(c, c->buf);
    for (int i = 0; i < 8; i++) {
        out[4*i]   = (uint8_t)(c->h[i] >> 24);
        out[4*i+1] = (uint8_t)(c->h[i] >> 16);
        out[4*i+2] = (uint8_t)(c->h[i] >> 8);
        out[4*i+3] = (uint8_t)(c->h[i]);
    }
}
} // namespace

void s8_sha256(const void* data, size_t len, uint8_t out32[32]) {
    sha256_ctx c;
    sha256_init(&c);
    sha256_update(&c, data, len);
    sha256_final(&c, out32);
}

// ---------------------------------------------------------------------------
// 2. Record pointer binders & inline record verifiers
// ---------------------------------------------------------------------------
k31_moe_expert s8_x1_expert_from_rec(const void* dev_rec_base) {
    const uint8_t* p = (const uint8_t*)dev_rec_base;
    k31_moe_expert e;
    e.tr[0]  = (const int16_t*)(p + K31_S8_X1_OFF_TR0);
    e.tr[1]  = (const int16_t*)(p + K31_S8_X1_OFF_TR1);
    e.tr[2]  = (const int16_t*)(p + K31_S8_X1_OFF_TR2);
    e.suh[0] = (const __half*)(p + K31_S8_X1_OFF_SU0);
    e.svh[0] = (const __half*)(p + K31_S8_X1_OFF_SV0);
    e.suh[1] = (const __half*)(p + K31_S8_X1_OFF_SU1);
    e.svh[1] = (const __half*)(p + K31_S8_X1_OFF_SV1);
    e.suh[2] = (const __half*)(p + K31_S8_X1_OFF_SU2);
    e.svh[2] = (const __half*)(p + K31_S8_X1_OFF_SV2);
    return e;
}

k31_moe_expert s8_x2_expert_from_rec(const void* dev_rec_base) {
    const uint8_t* p = (const uint8_t*)dev_rec_base;
    k31_moe_expert e;
    e.tr[0]  = (const int16_t*)(p + K31_S8_X2_OFF_TR0);
    e.tr[1]  = (const int16_t*)(p + K31_S8_X2_OFF_TR1);
    e.tr[2]  = (const int16_t*)(p + K31_S8_X2_OFF_TR2);
    e.suh[0] = (const __half*)(p + K31_S8_X2_OFF_SU0);
    e.svh[0] = (const __half*)(p + K31_S8_X2_OFF_SV0);
    e.suh[1] = (const __half*)(p + K31_S8_X2_OFF_SU1);
    e.svh[1] = (const __half*)(p + K31_S8_X2_OFF_SV1);
    e.suh[2] = (const __half*)(p + K31_S8_X2_OFF_SU2);
    e.svh[2] = (const __half*)(p + K31_S8_X2_OFF_SV2);
    return e;
}

void s8_pack_x1_compact_h1(void* dst_compact_h1, const void* src_full_rec) {
    uint8_t* dst = (uint8_t*)dst_compact_h1;
    const uint8_t* src = (const uint8_t*)src_full_rec;
    if (dst != src) memmove(dst, src, 3u * K31_S8_X1_TR_B);
    memmove(dst + K31_S8_X1_CH1_OFF_SV0, src + K31_S8_X1_OFF_SV0, K31_S8_X1_SV_I_B);
    memmove(dst + K31_S8_X1_CH1_OFF_SV1, src + K31_S8_X1_OFF_SV1, K31_S8_X1_SV_I_B);
    memmove(dst + K31_S8_X1_CH1_OFF_SU2, src + K31_S8_X1_OFF_SU2, K31_S8_X1_SV_I_B);
}

void s8_pack_x2_compact_h1(void* dst_compact_h1, const void* src_full_rec) {
    uint8_t* dst = (uint8_t*)dst_compact_h1;
    const uint8_t* src = (const uint8_t*)src_full_rec;
    if (dst != src) memmove(dst, src, 3u * K31_S8_X2_TR_B);
    memmove(dst + K31_S8_X2_CH1_OFF_SV0, src + K31_S8_X2_OFF_SV0, K31_S8_X2_SV_I_B);
    memmove(dst + K31_S8_X2_CH1_OFF_SV1, src + K31_S8_X2_OFF_SV1, K31_S8_X2_SV_I_B);
    memmove(dst + K31_S8_X2_CH1_OFF_SU2, src + K31_S8_X2_OFF_SU2, K31_S8_X2_SV_I_B);
}

k31_moe_expert s8_x1_expert_from_compact_h1(const void* dev_h1_compact, const void* dev_h0_full) {
    const uint8_t* p1 = (const uint8_t*)dev_h1_compact;
    const uint8_t* p0 = (const uint8_t*)dev_h0_full;
    k31_moe_expert e;
    e.tr[0]  = (const int16_t*)(p1 + K31_S8_X1_OFF_TR0);
    e.tr[1]  = (const int16_t*)(p1 + K31_S8_X1_OFF_TR1);
    e.tr[2]  = (const int16_t*)(p1 + K31_S8_X1_OFF_TR2);
    e.suh[0] = (const __half*)(p0 + K31_S8_X1_OFF_SU0);
    e.svh[0] = (const __half*)(p1 + K31_S8_X1_CH1_OFF_SV0);
    e.suh[1] = (const __half*)(p0 + K31_S8_X1_OFF_SU1);
    e.svh[1] = (const __half*)(p1 + K31_S8_X1_CH1_OFF_SV1);
    e.suh[2] = (const __half*)(p1 + K31_S8_X1_CH1_OFF_SU2);
    e.svh[2] = (const __half*)(p0 + K31_S8_X1_OFF_SV2);
    return e;
}

k31_moe_expert s8_x2_expert_from_compact_h1(const void* dev_h1_compact, const void* dev_h0_full) {
    const uint8_t* p1 = (const uint8_t*)dev_h1_compact;
    const uint8_t* p0 = (const uint8_t*)dev_h0_full;
    k31_moe_expert e;
    e.tr[0]  = (const int16_t*)(p1 + K31_S8_X2_OFF_TR0);
    e.tr[1]  = (const int16_t*)(p1 + K31_S8_X2_OFF_TR1);
    e.tr[2]  = (const int16_t*)(p1 + K31_S8_X2_OFF_TR2);
    e.suh[0] = (const __half*)(p0 + K31_S8_X2_OFF_SU0);
    e.svh[0] = (const __half*)(p1 + K31_S8_X2_CH1_OFF_SV0);
    e.suh[1] = (const __half*)(p0 + K31_S8_X2_OFF_SU1);
    e.svh[1] = (const __half*)(p1 + K31_S8_X2_CH1_OFF_SV1);
    e.suh[2] = (const __half*)(p1 + K31_S8_X2_CH1_OFF_SU2);
    e.svh[2] = (const __half*)(p0 + K31_S8_X2_OFF_SV2);
    return e;
}

k31_moe_expert s8_x3_expert_from_rec(const void* dev_rec_base) {
    const uint8_t* p = (const uint8_t*)dev_rec_base;
    k31_moe_expert e;
    e.tr[0]  = (const int16_t*)(p + K31_S8_X3_OFF_TR0);
    e.tr[1]  = (const int16_t*)(p + K31_S8_X3_OFF_TR1);
    e.tr[2]  = (const int16_t*)(p + K31_S8_X3_OFF_TR2);
    e.suh[0] = (const __half*)(p + K31_S8_X3_OFF_SU0);
    e.svh[0] = (const __half*)(p + K31_S8_X3_OFF_SV0);
    e.suh[1] = (const __half*)(p + K31_S8_X3_OFF_SU1);
    e.svh[1] = (const __half*)(p + K31_S8_X3_OFF_SV1);
    e.suh[2] = (const __half*)(p + K31_S8_X3_OFF_SU2);
    e.svh[2] = (const __half*)(p + K31_S8_X3_OFF_SV2);
    return e;
}

k31_moe_expert s8_mx4_expert_from_rec(const void* dev_rec_base) {
    const uint8_t* p = (const uint8_t*)dev_rec_base;
    k31_moe_expert e;
    for (int j = 0; j < 3; j++) {
        const void* m = p + (size_t)j * K31_S8_MX4_MAT_B;
        e.tr[j]  = (const int16_t*)m;
        e.suh[j] = (const __half*)m;
        e.svh[j] = (const __half*)m;
    }
    return e;
}

int s8_verify_x1_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_X1_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8X1\0", 8) != 0 || t->bits != 1) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_X1_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

int s8_verify_x2_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_X2_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8X2\0", 8) != 0 || t->bits != 2) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_X2_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

int s8_verify_x3_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_X3_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8X3\0", 8) != 0 || t->bits != 3) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_X3_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

int s8_verify_mx4_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_MX4_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8MX\0", 8) != 0 || t->bits != 4) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_MX4_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

int s8_verify_r1_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_R1_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8R1\0", 8) != 0 || t->bits != 1) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_R1_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

int s8_verify_r2_record(const void* rec, int expect_L, int expect_e, int expect_s) {
    if (!rec) return -1;
    const uint8_t* p = (const uint8_t*)rec;
    const s8_rec_tail* t = (const s8_rec_tail*)(p + K31_S8_R2_PAYLOAD_B);
    if (memcmp(t->magic, "K31S8R2\0", 8) != 0 || t->bits != 2) return -1;
    if (expect_L >= 0 && (int)t->layer != expect_L) return -1;
    if (expect_e >= 0 && (int)t->expert != expect_e) return -1;
    if (expect_s >= 0 && (int)t->slice != expect_s) return -1;
    if (s8_crc64(p, K31_S8_R2_PAYLOAD_B) != t->crc64) return -1;
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Bijective MXFP4 pack/canon/unpack & EXL3-3 lossless slice/join
// ---------------------------------------------------------------------------
int s8_mx4_canon_and_pack(const uint8_t* wp_in, const uint8_t* sc_in, int N, int K,
                          uint8_t* wp_canon_out, uint8_t* sc_canon_out, uint8_t* mx4t_out) {
    if ((N & 15) || (K & 31) || N <= 0 || K <= 0) return -1;
    const int nt = N >> 4, nk = K >> 5, k2 = K >> 1;
    for (int tk = 0; tk < nk; tk++) {
        for (int tn = 0; tn < nt; tn++) {
            uint8_t* dst_tile = mx4t_out + (size_t)(tk * nt + tn) * 272u;
            for (int h = 0; h < 2; h++) {
                for (int g = 0; g < 8; g++) {
                    const int r = tn * 16 + h * 8 + g;
                    const uint8_t sv = sc_in[(size_t)r * nk + tk];
                    if (sv == 1u || sv > 252u) return -1; // invalid scale outside 0 or 2..252
                    const int z = (sv == 0u);
                    const uint8_t sc_c = z ? 127u : sv;
                    if (sc_canon_out) sc_canon_out[(size_t)r * nk + tk] = sc_c;
                    dst_tile[256 + g * 2 + h] = sc_c;
                    const uint8_t* src_row = wp_in + (size_t)r * k2 + (size_t)tk * 16u;
                    uint8_t* can_row = wp_canon_out ? (wp_canon_out + (size_t)r * k2 + (size_t)tk * 16u) : nullptr;
                    for (int j = 0; j < 2; j++) {
                        for (int t = 0; t < 2; t++) {
                            for (int w = 0; w < 4; w++) {
                                const int idx = j * 8 + t * 4 + w;
                                uint8_t b = src_row[idx];
                                if (z) b &= 0x88u;
                                if (can_row) can_row[idx] = b;
                                dst_tile[((((j * 8 + g) * 4 + w) * 2 + t) * 2) + h] = b;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

void s8_mx4_unpack(const uint8_t* mx4t_in, int N, int K, uint8_t* wp_out, uint8_t* sc_out) {
    const int nt = N >> 4, nk = K >> 5, k2 = K >> 1;
    for (int tk = 0; tk < nk; tk++) {
        for (int tn = 0; tn < nt; tn++) {
            const uint8_t* tile = mx4t_in + (size_t)(tk * nt + tn) * 272u;
            for (int h = 0; h < 2; h++) {
                for (int g = 0; g < 8; g++) {
                    const int r = tn * 16 + h * 8 + g;
                    sc_out[(size_t)r * nk + tk] = tile[256 + g * 2 + h];
                    uint8_t* dst_row = wp_out + (size_t)r * k2 + (size_t)tk * 16u;
                    for (int j = 0; j < 2; j++) {
                        for (int t = 0; t < 2; t++) {
                            for (int w = 0; w < 4; w++) {
                                dst_row[j * 8 + t * 4 + w] = tile[((((j * 8 + g) * 4 + w) * 2 + t) * 2) + h];
                            }
                        }
                    }
                }
            }
        }
    }
}

int s8_verify_x1_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv) {
    const size_t row_13 = 192u * 16u * 2u;   // 6,144 B per outer row of whole w1/w3
    const size_t slc_13 = 24u * 16u * 2u;    //   768 B per slice of outer row
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_X1_RECORD_B;
        if (s8_verify_x1_record(rec, L, e, s) != 0) return -1;
        for (int o = 0; o < 224; o++) {
            if (memcmp(rec + K31_S8_X1_OFF_TR0 + (size_t)o * slc_13,
                       (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
            if (memcmp(rec + K31_S8_X1_OFF_TR1 + (size_t)o * slc_13,
                       (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
        }
        if (memcmp(rec + K31_S8_X1_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X1_TR_B, K31_S8_X1_TR_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SU0, w1_su, K31_S8_X1_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SU1, w3_su, K31_S8_X1_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X1_OFF_SV2, w2_sv, K31_S8_X1_SU_D_B) != 0) return -1;
    }
    return 0;
}

int s8_slice_x1_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip) {
    const size_t row_13 = 192u * 16u * 2u;
    const size_t slc_13 = 24u * 16u * 2u;
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_X1_RECORD_B;
        for (int o = 0; o < 224; o++) {
            memcpy(rec + K31_S8_X1_OFF_TR0 + (size_t)o * slc_13,
                   (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
            memcpy(rec + K31_S8_X1_OFF_TR1 + (size_t)o * slc_13,
                   (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
        }
        memcpy(rec + K31_S8_X1_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X1_TR_B, K31_S8_X1_TR_B);
        memcpy(rec + K31_S8_X1_OFF_SU0, w1_su, K31_S8_X1_SU_D_B);
        memcpy(rec + K31_S8_X1_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B);
        memcpy(rec + K31_S8_X1_OFF_SU1, w3_su, K31_S8_X1_SU_D_B);
        memcpy(rec + K31_S8_X1_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B);
        memcpy(rec + K31_S8_X1_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X1_SV_I_B, K31_S8_X1_SV_I_B);
        memcpy(rec + K31_S8_X1_OFF_SV2, w2_sv, K31_S8_X1_SU_D_B);

        memset(rec + K31_S8_X1_PAYLOAD_B, 0, K31_S8_X1_RECORD_B - K31_S8_X1_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_X1_PAYLOAD_B);
        memcpy(tail->magic, "K31S8X1\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 1;
        tail->crc64  = s8_crc64(rec, K31_S8_X1_PAYLOAD_B);
        s8_sha256(rec, K31_S8_X1_PAYLOAD_B, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_x1_roundtrip_8(L, e, out_recs_8, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv);
    }
    return 0;
}

int s8_verify_x2_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv) {
    const size_t row_13 = 192u * 32u * 2u;   // 12,288 B per outer row of whole w1/w3
    const size_t slc_13 = 24u * 32u * 2u;    //  1,536 B per slice of outer row
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_X2_RECORD_B;
        if (s8_verify_x2_record(rec, L, e, s) != 0) return -1;
        for (int o = 0; o < 224; o++) {
            if (memcmp(rec + K31_S8_X2_OFF_TR0 + (size_t)o * slc_13,
                       (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
            if (memcmp(rec + K31_S8_X2_OFF_TR1 + (size_t)o * slc_13,
                       (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
        }
        if (memcmp(rec + K31_S8_X2_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X2_TR_B, K31_S8_X2_TR_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SU0, w1_su, K31_S8_X2_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SU1, w3_su, K31_S8_X2_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X2_OFF_SV2, w2_sv, K31_S8_X2_SU_D_B) != 0) return -1;
    }
    return 0;
}

int s8_slice_x2_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip) {
    const size_t row_13 = 192u * 32u * 2u;
    const size_t slc_13 = 24u * 32u * 2u;
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_X2_RECORD_B;
        for (int o = 0; o < 224; o++) {
            memcpy(rec + K31_S8_X2_OFF_TR0 + (size_t)o * slc_13,
                   (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
            memcpy(rec + K31_S8_X2_OFF_TR1 + (size_t)o * slc_13,
                   (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
        }
        memcpy(rec + K31_S8_X2_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X2_TR_B, K31_S8_X2_TR_B);
        memcpy(rec + K31_S8_X2_OFF_SU0, w1_su, K31_S8_X2_SU_D_B);
        memcpy(rec + K31_S8_X2_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B);
        memcpy(rec + K31_S8_X2_OFF_SU1, w3_su, K31_S8_X2_SU_D_B);
        memcpy(rec + K31_S8_X2_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B);
        memcpy(rec + K31_S8_X2_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X2_SV_I_B, K31_S8_X2_SV_I_B);
        memcpy(rec + K31_S8_X2_OFF_SV2, w2_sv, K31_S8_X2_SU_D_B);

        memset(rec + K31_S8_X2_PAYLOAD_B, 0, K31_S8_X2_RECORD_B - K31_S8_X2_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_X2_PAYLOAD_B);
        memcpy(tail->magic, "K31S8X2\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 2;
        tail->crc64  = s8_crc64(rec, K31_S8_X2_PAYLOAD_B);
        s8_sha256(rec, K31_S8_X2_PAYLOAD_B, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_x2_roundtrip_8(L, e, out_recs_8, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv);
    }
    return 0;
}

int s8_verify_x3_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv) {
    const size_t row_13 = 192u * 48u * 2u;   // 18,432 B per outer row of whole w1/w3
    const size_t slc_13 = 24u * 48u * 2u;    //  2,304 B per slice of outer row
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_X3_RECORD_B;
        if (s8_verify_x3_record(rec, L, e, s) != 0) return -1;
        // w1 & w3 trellis [224, 24s:24(s+1), 48]
        for (int o = 0; o < 224; o++) {
            if (memcmp(rec + K31_S8_X3_OFF_TR0 + (size_t)o * slc_13,
                       (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
            if (memcmp(rec + K31_S8_X3_OFF_TR1 + (size_t)o * slc_13,
                       (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13) != 0) return -1;
        }
        // w2 trellis [24s:24(s+1), 224, 48] (contiguous!)
        if (memcmp(rec + K31_S8_X3_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X3_TR_B, K31_S8_X3_TR_B) != 0) return -1;
        // suh / svh
        if (memcmp(rec + K31_S8_X3_OFF_SU0, w1_su, K31_S8_X3_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X3_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X3_OFF_SU1, w3_su, K31_S8_X3_SU_D_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X3_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X3_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B) != 0) return -1;
        if (memcmp(rec + K31_S8_X3_OFF_SV2, w2_sv, K31_S8_X3_SU_D_B) != 0) return -1;
    }
    return 0;
}

int s8_slice_x3_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip) {
    const size_t row_13 = 192u * 48u * 2u;
    const size_t slc_13 = 24u * 48u * 2u;
    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_X3_RECORD_B;
        for (int o = 0; o < 224; o++) {
            memcpy(rec + K31_S8_X3_OFF_TR0 + (size_t)o * slc_13,
                   (const uint8_t*)w1_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
            memcpy(rec + K31_S8_X3_OFF_TR1 + (size_t)o * slc_13,
                   (const uint8_t*)w3_tr + (size_t)o * row_13 + (size_t)s * slc_13, slc_13);
        }
        memcpy(rec + K31_S8_X3_OFF_TR2, (const uint8_t*)w2_tr + (size_t)s * K31_S8_X3_TR_B, K31_S8_X3_TR_B);
        memcpy(rec + K31_S8_X3_OFF_SU0, w1_su, K31_S8_X3_SU_D_B);
        memcpy(rec + K31_S8_X3_OFF_SV0, (const uint8_t*)w1_sv + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B);
        memcpy(rec + K31_S8_X3_OFF_SU1, w3_su, K31_S8_X3_SU_D_B);
        memcpy(rec + K31_S8_X3_OFF_SV1, (const uint8_t*)w3_sv + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B);
        memcpy(rec + K31_S8_X3_OFF_SU2, (const uint8_t*)w2_su + (size_t)s * K31_S8_X3_SV_I_B, K31_S8_X3_SV_I_B);
        memcpy(rec + K31_S8_X3_OFF_SV2, w2_sv, K31_S8_X3_SU_D_B);

        memset(rec + K31_S8_X3_PAYLOAD_B, 0, K31_S8_X3_RECORD_B - K31_S8_X3_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_X3_PAYLOAD_B);
        memcpy(tail->magic, "K31S8X3\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 3;
        tail->crc64  = s8_crc64(rec, K31_S8_X3_PAYLOAD_B);
        s8_sha256(rec, K31_S8_X3_PAYLOAD_B, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_x3_roundtrip_8(L, e, out_recs_8, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv);
    }
    return 0;
}

static void s8_canon_raw_slice(const uint8_t* wp, const uint8_t* sc, int N, int K,
                               std::vector<uint8_t>& wp_c, std::vector<uint8_t>& sc_c, int* bad) {
    const int nk = K >> 5, k2 = K >> 1;
    wp_c.assign(wp, wp + (size_t)N * k2);
    sc_c.assign(sc, sc + (size_t)N * nk);
    for (int r = 0; r < N; r++) {
        for (int tk = 0; tk < nk; tk++) {
            uint8_t sv = sc_c[(size_t)r * nk + tk];
            if (sv == 1u || sv > 252u) { (*bad)++; continue; }
            if (sv == 0u) {
                sc_c[(size_t)r * nk + tk] = 127u;
                uint8_t* row = wp_c.data() + (size_t)r * k2 + (size_t)tk * 16u;
                for (int i = 0; i < 16; i++) row[i] &= 0x88u;
            }
        }
    }
}

int s8_verify_mx4_roundtrip_8(int L, int e, const uint8_t* recs_8,
                              const uint8_t* w1_wp, const uint8_t* w1_sc,
                              const uint8_t* w2_wp, const uint8_t* w2_sc,
                              const uint8_t* w3_wp, const uint8_t* w3_sc) {
    const int D = K31_D, I = K31_I, IR = K31_I_R;
    int bad = 0;
    std::vector<uint8_t> c1_wp, c1_sc, c2_wp, c2_sc, c3_wp, c3_sc;
    s8_canon_raw_slice(w1_wp, w1_sc, I, D, c1_wp, c1_sc, &bad);
    s8_canon_raw_slice(w3_wp, w3_sc, I, D, c3_wp, c3_sc, &bad);
    s8_canon_raw_slice(w2_wp, w2_sc, D, I, c2_wp, c2_sc, &bad);
    if (bad) return -1;

    std::vector<uint8_t> u_wp((size_t)IR * (D >> 1)), u_sc((size_t)IR * (D >> 5));
    std::vector<uint8_t> u2_wp((size_t)D * (IR >> 1)), u2_sc((size_t)D * (IR >> 5));

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_MX4_RECORD_B;
        if (s8_verify_mx4_record(rec, L, e, s) != 0) return -1;

        sha256_ctx sha;
        sha256_init(&sha);

        // j=0: w1 [IR*s .. IR*(s+1), D]
        s8_mx4_unpack(rec + 0 * K31_S8_MX4_MAT_B, IR, D, u_wp.data(), u_sc.data());
        if (memcmp(u_wp.data(), c1_wp.data() + (size_t)s * IR * (D >> 1), u_wp.size()) != 0) return -1;
        if (memcmp(u_sc.data(), c1_sc.data() + (size_t)s * IR * (D >> 5), u_sc.size()) != 0) return -1;
        sha256_update(&sha, u_wp.data(), u_wp.size());
        sha256_update(&sha, u_sc.data(), u_sc.size());

        // j=1: w3 [IR*s .. IR*(s+1), D]
        s8_mx4_unpack(rec + 1 * K31_S8_MX4_MAT_B, IR, D, u_wp.data(), u_sc.data());
        if (memcmp(u_wp.data(), c3_wp.data() + (size_t)s * IR * (D >> 1), u_wp.size()) != 0) return -1;
        if (memcmp(u_sc.data(), c3_sc.data() + (size_t)s * IR * (D >> 5), u_sc.size()) != 0) return -1;
        sha256_update(&sha, u_wp.data(), u_wp.size());
        sha256_update(&sha, u_sc.data(), u_sc.size());

        // j=2: w2 [D, 192*s .. 192*(s+1)]
        s8_mx4_unpack(rec + 2 * K31_S8_MX4_MAT_B, D, IR, u2_wp.data(), u2_sc.data());
        for (int r = 0; r < D; r++) {
            if (memcmp(u2_wp.data() + (size_t)r * 192u, c2_wp.data() + (size_t)r * 1536u + (size_t)s * 192u, 192u) != 0) return -1;
            if (memcmp(u2_sc.data() + (size_t)r * 12u,  c2_sc.data() + (size_t)r * 96u   + (size_t)s * 12u,  12u)  != 0) return -1;
        }
        sha256_update(&sha, u2_wp.data(), u2_wp.size());
        sha256_update(&sha, u2_sc.data(), u2_sc.size());

        uint8_t expect_sha[32];
        sha256_final(&sha, expect_sha);
        const s8_rec_tail* tail = (const s8_rec_tail*)(rec + K31_S8_MX4_PAYLOAD_B);
        if (memcmp(tail->sha256, expect_sha, 32) != 0) return -1;
    }
    return 0;
}

int s8_slice_mx4_expert(int L, int e,
                        const uint8_t* w1_wp, const uint8_t* w1_sc,
                        const uint8_t* w2_wp, const uint8_t* w2_sc,
                        const uint8_t* w3_wp, const uint8_t* w3_sc,
                        uint8_t* out_recs_8, int verify_roundtrip) {
    const int D = K31_D, IR = K31_I_R;
    std::vector<uint8_t> cw1_wp((size_t)IR * (D >> 1)), cw1_sc((size_t)IR * (D >> 5));
    std::vector<uint8_t> cw3_wp((size_t)IR * (D >> 1)), cw3_sc((size_t)IR * (D >> 5));
    std::vector<uint8_t> sw2_wp((size_t)D * (IR >> 1)), sw2_sc((size_t)D * (IR >> 5));
    std::vector<uint8_t> cw2_wp((size_t)D * (IR >> 1)), cw2_sc((size_t)D * (IR >> 5));

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_MX4_RECORD_B;
        if (s8_mx4_canon_and_pack(w1_wp + (size_t)s * IR * (D >> 1), w1_sc + (size_t)s * IR * (D >> 5),
                                  IR, D, cw1_wp.data(), cw1_sc.data(), rec + 0 * K31_S8_MX4_MAT_B) != 0) return -1;
        if (s8_mx4_canon_and_pack(w3_wp + (size_t)s * IR * (D >> 1), w3_sc + (size_t)s * IR * (D >> 5),
                                  IR, D, cw3_wp.data(), cw3_sc.data(), rec + 1 * K31_S8_MX4_MAT_B) != 0) return -1;
        // Extract w2 columns [192*s .. 192*(s+1)) and [12*s .. 12*(s+1))
        for (int r = 0; r < D; r++) {
            memcpy(sw2_wp.data() + (size_t)r * 192u, w2_wp + (size_t)r * 1536u + (size_t)s * 192u, 192u);
            memcpy(sw2_sc.data() + (size_t)r * 12u,  w2_sc + (size_t)r * 96u   + (size_t)s * 12u,  12u);
        }
        if (s8_mx4_canon_and_pack(sw2_wp.data(), sw2_sc.data(), D, IR,
                                  cw2_wp.data(), cw2_sc.data(), rec + 2 * K31_S8_MX4_MAT_B) != 0) return -1;

        memset(rec + K31_S8_MX4_PAYLOAD_B, 0, K31_S8_MX4_RECORD_B - K31_S8_MX4_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_MX4_PAYLOAD_B);
        memcpy(tail->magic, "K31S8MX\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 4;
        tail->crc64  = s8_crc64(rec, K31_S8_MX4_PAYLOAD_B);

        sha256_ctx sha;
        sha256_init(&sha);
        sha256_update(&sha, cw1_wp.data(), cw1_wp.size());
        sha256_update(&sha, cw1_sc.data(), cw1_sc.size());
        sha256_update(&sha, cw3_wp.data(), cw3_wp.size());
        sha256_update(&sha, cw3_sc.data(), cw3_sc.size());
        sha256_update(&sha, cw2_wp.data(), cw2_wp.size());
        sha256_update(&sha, cw2_sc.data(), cw2_sc.size());
        sha256_final(&sha, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_mx4_roundtrip_8(L, e, out_recs_8, w1_wp, w1_sc, w2_wp, w2_sc, w3_wp, w3_sc);
    }
    return 0;
}

int s8_verify_r1_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_d1, const void* w1_d1s,
                             const void* w2_d1, const void* w2_d1s,
                             const void* w3_d1, const void* w3_d1s) {
    if (!recs_8 || !w1_d1 || !w1_d1s || !w2_d1 || !w2_d1s || !w3_d1 || !w3_d1s) return -1;
    const size_t whole_d1_b  = 8u * K31_S8_R1_D1_B;   // 1,376,256 B
    const size_t whole_d1s_b = 8u * K31_S8_R1_D1S_B;  // 1,344 B
    std::vector<uint8_t> jw1_d1(whole_d1_b), jw3_d1(whole_d1_b), jw2_d1(whole_d1_b);
    std::vector<uint8_t> jw1_s(whole_d1s_b), jw3_s(whole_d1s_b), jw2_s(whole_d1s_b);

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_R1_RECORD_B;
        if (s8_verify_r1_record(rec, L, e, s) != 0) return -1;
        uint8_t expect_sha[32];
        s8_sha256(rec, K31_S8_R1_PAYLOAD_B, expect_sha);
        const s8_rec_tail* tail = (const s8_rec_tail*)(rec + K31_S8_R1_PAYLOAD_B);
        if (memcmp(tail->sha256, expect_sha, 32) != 0) return -1;

        memcpy(jw1_d1.data() + (size_t)s * K31_S8_R1_D1_B,  rec + K31_S8_R1_OFF_W1_D1,  K31_S8_R1_D1_B);
        memcpy(jw3_d1.data() + (size_t)s * K31_S8_R1_D1_B,  rec + K31_S8_R1_OFF_W3_D1,  K31_S8_R1_D1_B);
        memcpy(jw1_s.data()  + (size_t)s * K31_S8_R1_D1S_B, rec + K31_S8_R1_OFF_W1_D1S, K31_S8_R1_D1S_B);
        memcpy(jw3_s.data()  + (size_t)s * K31_S8_R1_D1S_B, rec + K31_S8_R1_OFF_W3_D1S, K31_S8_R1_D1S_B);

        const uint8_t* s_w2_d1  = rec + K31_S8_R1_OFF_W2_D1;
        const uint8_t* s_w2_d1s = rec + K31_S8_R1_OFF_W2_D1S;
        for (int r = 0; r < 28; r++) {
            memcpy(jw2_d1.data() + (size_t)r * 49152u + (size_t)s * 6144u, s_w2_d1  + (size_t)r * 6144u, 6144u);
            memcpy(jw2_s.data()  + (size_t)r * 48u    + (size_t)s * 6u,    s_w2_d1s + (size_t)r * 6u,    6u);
        }
    }
    if (memcmp(jw1_d1.data(), w1_d1,  whole_d1_b)  != 0) return -1;
    if (memcmp(jw1_s.data(),  w1_d1s, whole_d1s_b) != 0) return -1;
    if (memcmp(jw2_d1.data(), w2_d1,  whole_d1_b)  != 0) return -1;
    if (memcmp(jw2_s.data(),  w2_d1s, whole_d1s_b) != 0) return -1;
    if (memcmp(jw3_d1.data(), w3_d1,  whole_d1_b)  != 0) return -1;
    if (memcmp(jw3_s.data(),  w3_d1s, whole_d1s_b) != 0) return -1;
    return 0;
}

int s8_slice_r1_expert(int L, int e,
                       const void* w1_d1, const void* w1_d1s,
                       const void* w2_d1, const void* w2_d1s,
                       const void* w3_d1, const void* w3_d1s,
                       uint8_t* out_recs_8, int verify_roundtrip) {
    if (!out_recs_8 || !w1_d1 || !w1_d1s || !w2_d1 || !w2_d1s || !w3_d1 || !w3_d1s) return -1;
    const uint8_t* p1_d1 = (const uint8_t*)w1_d1;
    const uint8_t* p1_s  = (const uint8_t*)w1_d1s;
    const uint8_t* p2_d1 = (const uint8_t*)w2_d1;
    const uint8_t* p2_s  = (const uint8_t*)w2_d1s;
    const uint8_t* p3_d1 = (const uint8_t*)w3_d1;
    const uint8_t* p3_s  = (const uint8_t*)w3_d1s;

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_R1_RECORD_B;
        memcpy(rec + K31_S8_R1_OFF_W1_D1,  p1_d1 + (size_t)s * K31_S8_R1_D1_B,  K31_S8_R1_D1_B);
        memcpy(rec + K31_S8_R1_OFF_W3_D1,  p3_d1 + (size_t)s * K31_S8_R1_D1_B,  K31_S8_R1_D1_B);
        memcpy(rec + K31_S8_R1_OFF_W1_D1S, p1_s  + (size_t)s * K31_S8_R1_D1S_B, K31_S8_R1_D1S_B);
        memcpy(rec + K31_S8_R1_OFF_W3_D1S, p3_s  + (size_t)s * K31_S8_R1_D1S_B, K31_S8_R1_D1S_B);

        uint8_t* dst_w2_d1 = rec + K31_S8_R1_OFF_W2_D1;
        uint8_t* dst_w2_s  = rec + K31_S8_R1_OFF_W2_D1S;
        for (int r = 0; r < 28; r++) {
            memcpy(dst_w2_d1 + (size_t)r * 6144u, p2_d1 + (size_t)r * 49152u + (size_t)s * 6144u, 6144u);
            memcpy(dst_w2_s  + (size_t)r * 6u,    p2_s  + (size_t)r * 48u    + (size_t)s * 6u,    6u);
        }

        memset(rec + K31_S8_R1_PAYLOAD_B, 0, K31_S8_R1_RECORD_B - K31_S8_R1_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_R1_PAYLOAD_B);
        memcpy(tail->magic, "K31S8R1\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 1;
        tail->crc64  = s8_crc64(rec, K31_S8_R1_PAYLOAD_B);
        s8_sha256(rec, K31_S8_R1_PAYLOAD_B, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_r1_roundtrip_8(L, e, out_recs_8, w1_d1, w1_d1s, w2_d1, w2_d1s, w3_d1, w3_d1s);
    }
    return 0;
}

int s8_verify_r2_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_r2, const void* w1_r2s,
                             const void* w2_r2, const void* w2_r2s,
                             const void* w3_r2, const void* w3_r2s) {
    if (!recs_8 || !w1_r2 || !w1_r2s || !w2_r2 || !w2_r2s || !w3_r2 || !w3_r2s) return -1;
    const size_t whole_r2_b  = 8u * K31_S8_R2_DAT_B; // 2,752,512 B
    const size_t whole_r2s_b = 8u * K31_S8_R2_SC_B;  // 1,344 B
    std::vector<uint8_t> jw1_r2(whole_r2_b), jw3_r2(whole_r2_b), jw2_r2(whole_r2_b);
    std::vector<uint8_t> jw1_s(whole_r2s_b), jw3_s(whole_r2s_b), jw2_s(whole_r2s_b);

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        const uint8_t* rec = recs_8 + (size_t)s * K31_S8_R2_RECORD_B;
        if (s8_verify_r2_record(rec, L, e, s) != 0) return -1;
        uint8_t expect_sha[32];
        s8_sha256(rec, K31_S8_R2_PAYLOAD_B, expect_sha);
        const s8_rec_tail* tail = (const s8_rec_tail*)(rec + K31_S8_R2_PAYLOAD_B);
        if (memcmp(tail->sha256, expect_sha, 32) != 0) return -1;

        memcpy(jw1_r2.data() + (size_t)s * K31_S8_R2_DAT_B, rec + K31_S8_R2_OFF_W1_R2,  K31_S8_R2_DAT_B);
        memcpy(jw3_r2.data() + (size_t)s * K31_S8_R2_DAT_B, rec + K31_S8_R2_OFF_W3_R2,  K31_S8_R2_DAT_B);
        memcpy(jw1_s.data()  + (size_t)s * K31_S8_R2_SC_B,  rec + K31_S8_R2_OFF_W1_R2S, K31_S8_R2_SC_B);
        memcpy(jw3_s.data()  + (size_t)s * K31_S8_R2_SC_B,  rec + K31_S8_R2_OFF_W3_R2S, K31_S8_R2_SC_B);

        const uint8_t* s_w2_r2  = rec + K31_S8_R2_OFF_W2_R2;
        const uint8_t* s_w2_r2s = rec + K31_S8_R2_OFF_W2_R2S;
        for (int r = 0; r < 28; r++) {
            memcpy(jw2_r2.data() + (size_t)r * 98304u + (size_t)s * 12288u, s_w2_r2  + (size_t)r * 12288u, 12288u);
            memcpy(jw2_s.data()  + (size_t)r * 48u    + (size_t)s * 6u,     s_w2_r2s + (size_t)r * 6u,     6u);
        }
    }
    if (memcmp(jw1_r2.data(), w1_r2,  whole_r2_b)  != 0) return -1;
    if (memcmp(jw1_s.data(),  w1_r2s, whole_r2s_b) != 0) return -1;
    if (memcmp(jw2_r2.data(), w2_r2,  whole_r2_b)  != 0) return -1;
    if (memcmp(jw2_s.data(),  w2_r2s, whole_r2s_b) != 0) return -1;
    if (memcmp(jw3_r2.data(), w3_r2,  whole_r2_b)  != 0) return -1;
    if (memcmp(jw3_s.data(),  w3_r2s, whole_r2s_b) != 0) return -1;
    return 0;
}

int s8_slice_r2_expert(int L, int e,
                       const void* w1_r2, const void* w1_r2s,
                       const void* w2_r2, const void* w2_r2s,
                       const void* w3_r2, const void* w3_r2s,
                       uint8_t* out_recs_8, int verify_roundtrip) {
    if (!out_recs_8 || !w1_r2 || !w1_r2s || !w2_r2 || !w2_r2s || !w3_r2 || !w3_r2s) return -1;
    const uint8_t* p1_r2 = (const uint8_t*)w1_r2;
    const uint8_t* p1_s  = (const uint8_t*)w1_r2s;
    const uint8_t* p2_r2 = (const uint8_t*)w2_r2;
    const uint8_t* p2_s  = (const uint8_t*)w2_r2s;
    const uint8_t* p3_r2 = (const uint8_t*)w3_r2;
    const uint8_t* p3_s  = (const uint8_t*)w3_r2s;

    for (int s = 0; s < K31_S8_NSLICES; s++) {
        uint8_t* rec = out_recs_8 + (size_t)s * K31_S8_R2_RECORD_B;
        memcpy(rec + K31_S8_R2_OFF_W1_R2,  p1_r2 + (size_t)s * K31_S8_R2_DAT_B, K31_S8_R2_DAT_B);
        memcpy(rec + K31_S8_R2_OFF_W3_R2,  p3_r2 + (size_t)s * K31_S8_R2_DAT_B, K31_S8_R2_DAT_B);
        memcpy(rec + K31_S8_R2_OFF_W1_R2S, p1_s  + (size_t)s * K31_S8_R2_SC_B,  K31_S8_R2_SC_B);
        memcpy(rec + K31_S8_R2_OFF_W3_R2S, p3_s  + (size_t)s * K31_S8_R2_SC_B,  K31_S8_R2_SC_B);

        uint8_t* dst_w2_r2 = rec + K31_S8_R2_OFF_W2_R2;
        uint8_t* dst_w2_s  = rec + K31_S8_R2_OFF_W2_R2S;
        for (int r = 0; r < 28; r++) {
            memcpy(dst_w2_r2 + (size_t)r * 12288u, p2_r2 + (size_t)r * 98304u + (size_t)s * 12288u, 12288u);
            memcpy(dst_w2_s  + (size_t)r * 6u,     p2_s  + (size_t)r * 48u    + (size_t)s * 6u,     6u);
        }

        memset(rec + K31_S8_R2_PAYLOAD_B, 0, K31_S8_R2_RECORD_B - K31_S8_R2_PAYLOAD_B);
        s8_rec_tail* tail = (s8_rec_tail*)(rec + K31_S8_R2_PAYLOAD_B);
        memcpy(tail->magic, "K31S8R2\0", 8);
        tail->layer  = (uint16_t)L;
        tail->expert = (uint16_t)e;
        tail->slice  = (uint16_t)s;
        tail->bits   = 2;
        tail->crc64  = s8_crc64(rec, K31_S8_R2_PAYLOAD_B);
        s8_sha256(rec, K31_S8_R2_PAYLOAD_B, tail->sha256);
    }
    if (verify_roundtrip) {
        return s8_verify_r2_roundtrip_8(L, e, out_recs_8, w1_r2, w1_r2s, w2_r2, w2_r2s, w3_r2, w3_r2s);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Filesystem & Safetensors helpers (pread + POSIX_FADV_DONTNEED, atomic write)
// ---------------------------------------------------------------------------
namespace {

static int mkdir_p(const std::string& dir) {
    char tmp[1024];
    if (dir.size() >= sizeof(tmp)) return -1;
    snprintf(tmp, sizeof(tmp), "%s", dir.c_str());
    for (char* p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = 0;
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int pread_full(int fd, void* buf, size_t n, int64_t off, int drop_cache = 1) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + (int64_t)got));
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        got += (size_t)r;
    }
#ifdef POSIX_FADV_DONTNEED
    if (drop_cache) posix_fadvise(fd, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
#endif
    return 0;
}

static int write_full(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t r = write(fd, p + put, n - put);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        put += (size_t)r;
    }
    return 0;
}

static int write_atomic_file(const std::string& path, const void* data, size_t len, uint64_t* written_acc) {
    size_t slash = path.rfind('/');
    if (slash != std::string::npos && mkdir_p(path.substr(0, slash)) != 0) return -1;
    char tmp[1200];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path.c_str(), (int)getpid());
    int fd = open(tmp, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return -1;
    if (write_full(fd, data, len) != 0 || fdatasync(fd) != 0) {
        close(fd); unlink(tmp); return -1;
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rename(tmp, path.c_str()) != 0) { unlink(tmp); return -1; }
    if (written_acc) *written_acc += (uint64_t)len;
    return 0;
}

static uint64_t s8_mx4_hdr_compute_crc(const s8_mx4_file_hdr& h) {
    s8_mx4_file_hdr copy = h;
    copy.hdr_crc64 = 0;
    return s8_crc64(&copy, sizeof(s8_mx4_file_hdr));
}

// Check O_RDONLY whether s<s>/{x1,x2,x3}/L{L:02d}.s8 is complete and has a valid footer.
static int s8_check_xb_file_ready(const std::string& path, int L, int s, int n_exp, int base_bits) {
    struct stat st;
    const size_t rec_b = (base_bits == 1) ? K31_S8_X1_RECORD_B : ((base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B);
    const size_t want_sz = (size_t)n_exp * rec_b + sizeof(s8_x3_file_ftr);
    if (stat(path.c_str(), &st) != 0 || (size_t)st.st_size != want_sz) return 0;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    s8_x3_file_ftr ftr;
    int ok = (pread_full(fd, &ftr, sizeof(ftr), (int64_t)n_exp * (int64_t)rec_b, 0) == 0 &&
              memcmp(ftr.magic, "K31S8FT\0", 8) == 0 &&
              (int)ftr.layer == L && (int)ftr.slice == s && (int)ftr.n_experts == n_exp &&
              s8_crc64(&ftr, 32) == ftr.ftr_crc64);
    close(fd);
    return ok;
}

// Read s<s>/mx4/L{L:02d}.s8 header O_RDONLY; returns 1 if valid and covers every expert with want_e[e] != 0.
static int s8_check_mx4_file_ready(const std::string& path, int L, int s, const uint8_t want_e[K31_E],
                                   s8_mx4_file_hdr* hdr_out = nullptr) {
    int any_want = 0;
    for (int e = 0; e < K31_E; e++) if (want_e[e]) { any_want = 1; break; }
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || (size_t)st.st_size < sizeof(s8_mx4_file_hdr)) {
        return any_want ? 0 : 1;
    }
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    s8_mx4_file_hdr hdr;
    int ok = (pread_full(fd, &hdr, sizeof(hdr), 0, 0) == 0);
    close(fd);
    if (!ok || memcmp(hdr.magic, "K31MXDR\0", 8) != 0 || (int)hdr.layer != L || (int)hdr.slice != s) return 0;
    if (s8_mx4_hdr_compute_crc(hdr) != hdr.hdr_crc64) return 0;
    if ((size_t)st.st_size != sizeof(s8_mx4_file_hdr) + (size_t)hdr.n_stored * K31_S8_MX4_RECORD_B) return 0;
    if (hdr_out) *hdr_out = hdr;
    for (int e = 0; e < K31_E; e++) {
        if (want_e[e] && (hdr.slot_of_exp[e] < 0 || (uint32_t)hdr.slot_of_exp[e] >= hdr.n_stored)) return 0;
    }
    return 1;
}

// Read s<s>/{r1,k2r1,r2}/L{L:02d}.s8 header O_RDONLY; returns 1 if valid and stores >= min(want_per_l, avail_override > 0 ? avail_override : available_in_hdr).
static int s8_check_arq_file_ready(const std::string& path, int L, int s, int want_per_l, int n_exp, int res_k,
                                   s8_mx4_file_hdr* hdr_out = nullptr, int src_avail_override = 0) {
    const char* want_magic = (res_k == 2) ? "K31R2DR\0" : "K31R1DR\0";
    const size_t rec_b = (res_k == 2) ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
    struct stat st;
    if (stat(path.c_str(), &st) != 0 || (size_t)st.st_size < sizeof(s8_mx4_file_hdr)) {
        return (want_per_l > 0) ? 0 : 1;
    }
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    s8_mx4_file_hdr hdr;
    int ok = (pread_full(fd, &hdr, sizeof(hdr), 0, 0) == 0);
    close(fd);
    if (!ok || memcmp(hdr.magic, want_magic, 8) != 0 || (int)hdr.layer != L || (int)hdr.slice != s) return 0;
    if (s8_mx4_hdr_compute_crc(hdr) != hdr.hdr_crc64) return 0;
    if ((size_t)st.st_size != sizeof(s8_mx4_file_hdr) + (size_t)hdr.n_stored * rec_b) return 0;
    int n_avail = 0;
    for (int e = 0; e < n_exp; e++) {
        const int32_t sl = hdr.slot_of_exp[e];
        if (sl >= (int32_t)hdr.n_stored) return 0;
        if (sl != -2) n_avail++;
    }
    if (src_avail_override > n_avail) n_avail = src_avail_override;
    if (hdr_out) *hdr_out = hdr;
    if (want_per_l <= 0) return 1;
    const int need_n = std::min(want_per_l, n_avail);
    return ((int)hdr.n_stored >= need_n) ? 1 : 0;
}

static int s8_check_ne_ready(const std::string& cache_dir, int s, int long_ctx) {
    char p[1024];
    snprintf(p, sizeof(p), "%s/ne/.ready.tp%d", cache_dir.c_str(), s);
    if (access(p, R_OK) != 0) return 0;
    const char* req[4] = {"even", "exl3-K5", "head-K6", long_ctx ? "dsa" : "even"};
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof(p), "%s/ne/index.tp%d.%s.json", cache_dir.c_str(), s, req[i]);
        if (access(p, R_OK) != 0) return 0;
    }
    snprintf(p, sizeof(p), "%s/ne/index.latup.json", cache_dir.c_str());
    return access(p, R_OK) == 0;
}

// Search colon-separated src_dirs for a relative or direct filename.
static std::string find_source_file(const std::vector<std::string>& roots, const std::string& fname,
                                    const char* const* subdirs, int n_sub) {
    for (const std::string& r : roots) {
        if (r.empty()) continue;
        std::string p0 = r + "/" + fname;
        if (access(p0.c_str(), R_OK) == 0) return p0;
        for (int i = 0; i < n_sub; i++) {
            std::string p = r + "/" + subdirs[i] + "/" + fname;
            if (access(p.c_str(), R_OK) == 0) return p;
        }
    }
    return "";
}

static std::string find_arq_source_file(const std::vector<std::string>& src_roots, int base_bits, int res_k, int L, int r) {
    static const char* const r1_k3_subs[] = {"arq-r1", "arq-k3r1", "arq-r1/out", "20261207-arq-k3r1/out"};
    static const char* const r1_k2_subs[] = {"arq-k2r1", "arq-k2r1/out", "20261213-arq-k2r1/out", "arq-k2-r1"};
    static const char* const r2_subs[]    = {"arq-k2r2", "arq-r2", "arq-r2/out", "20261212-arq-k2r2/out"};
    char fn[64];
    if (res_k == 2) {
        snprintf(fn, sizeof(fn), "experts-r2-L%02d.rank%d.safetensors", L, r);
        return find_source_file(src_roots, fn, r2_subs, 4);
    }
    if (base_bits == 2) {
        snprintf(fn, sizeof(fn), "experts-k2r1-L%02d.rank%d.safetensors", L, r);
        std::string p = find_source_file(src_roots, fn, r1_k2_subs, 4);
        if (!p.empty()) return p;
        snprintf(fn, sizeof(fn), "experts-d1-L%02d.rank%d.safetensors", L, r);
        return find_source_file(src_roots, fn, r1_k2_subs, 4);
    }
    snprintf(fn, sizeof(fn), "experts-d1-L%02d.rank%d.safetensors", L, r);
    return find_source_file(src_roots, fn, r1_k3_subs, 4);
}

static uint8_t count_arq_source_experts(const std::string& fp, int L, int nE, int res_k) {
    if (fp.empty()) return 0;
    st_file sf;
    if (st_open(fp.c_str(), &sf) != 0) return 0;
    const char* sfx = (res_k == 2) ? "w1.r2" : "w1.d1";
    int cnt = 0;
    char key[160];
    for (int e = 0; e < nE; e++) {
        snprintf(key, sizeof(key), "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s", L, e, sfx);
        if (sf.tensors.find(key) != sf.tensors.end()) cnt++;
    }
    return (uint8_t)std::min(cnt, 255);
}

static std::vector<std::string> split_colon(const char* s) {
    std::vector<std::string> out;
    if (!s || !*s) return out;
    const char* p = s;
    while (*p) {
        const char* c = strchr(p, ':');
        std::string item = c ? std::string(p, (size_t)(c - p)) : std::string(p);
        if (!item.empty()) out.push_back(item);
        if (!c) break;
        p = c + 1;
    }
    return out;
}

// Write a 4K-data-aligned, 256B-tensor-aligned safetensors file + update weight_map entries.
struct st_entry_w {
    std::string key;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
};

static int write_aligned_safetensors(const std::string& full_path, const std::string& rel_path,
                                     const std::vector<st_entry_w>& entries,
                                     std::map<std::string, std::string>& wmap,
                                     uint64_t* written_acc) {
    std::vector<size_t> offs(entries.size());
    size_t cur = 0;
    for (size_t i = 0; i < entries.size(); i++) {
        // 4-byte mcg scalars packed at end; larger tensors 256-byte aligned
        if (entries[i].data.size() > 4) cur = (cur + 255u) & ~(size_t)255u;
        offs[i] = cur;
        cur += entries[i].data.size();
    }
    std::string hdr = "{";
    for (size_t i = 0; i < entries.size(); i++) {
        const st_entry_w& e = entries[i];
        hdr += "\"" + e.key + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t d = 0; d < e.shape.size(); d++) {
            if (d) hdr += ",";
            hdr += std::to_string(e.shape[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(offs[i]) + "," + std::to_string(offs[i] + e.data.size()) + "]},";
        wmap[e.key] = rel_path;
    }
    hdr += "\"__metadata__\":{\"format\":\"k31-s8\"}}";
    size_t pad = (4096u - ((8u + hdr.size()) % 4096u)) % 4096u;
    hdr.append(pad, ' ');

    size_t slash = full_path.rfind('/');
    if (slash != std::string::npos && mkdir_p(full_path.substr(0, slash)) != 0) return -1;
    char tmp[1200];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", full_path.c_str(), (int)getpid());
    int fd = open(tmp, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) return -1;
    uint64_t hlen = (uint64_t)hdr.size();
    if (write_full(fd, &hlen, 8) != 0 || write_full(fd, hdr.data(), hdr.size()) != 0) {
        close(fd); unlink(tmp); return -1;
    }
    size_t pos = 0;
    uint8_t zeros[256]; memset(zeros, 0, sizeof(zeros));
    for (size_t i = 0; i < entries.size(); i++) {
        if (offs[i] > pos) {
            if (write_full(fd, zeros, offs[i] - pos) != 0) { close(fd); unlink(tmp); return -1; }
            pos = offs[i];
        }
        if (write_full(fd, entries[i].data.data(), entries[i].data.size()) != 0) {
            close(fd); unlink(tmp); return -1;
        }
        pos += entries[i].data.size();
    }
    if (fdatasync(fd) != 0) { close(fd); unlink(tmp); return -1; }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(fd);
    if (rename(tmp, full_path.c_str()) != 0) { unlink(tmp); return -1; }
    if (written_acc) *written_acc += 8u + hdr.size() + pos;
    return 0;
}

static int write_wmap_json(const std::string& path, const std::map<std::string, std::string>& wmap, uint64_t* written_acc) {
    std::string j = "{\"metadata\":{\"format\":\"k31-s8\"},\"weight_map\":{";
    bool first = true;
    for (auto& kv : wmap) {
        if (!first) j += ",";
        first = false;
        j += "\"" + kv.first + "\":\"" + kv.second + "\"";
    }
    j += "}}\n";
    return write_atomic_file(path, j.data(), j.size(), written_acc);
}

// Slice dimension helper for C-contiguous tensor [shape...]
static void slice_tensor_dim(const uint8_t* src, const std::vector<int64_t>& shape, size_t esz,
                             int dim, int64_t a, int64_t b, std::vector<uint8_t>& out) {
    size_t outer = 1;
    for (int i = 0; i < dim; i++) outer *= (size_t)shape[(size_t)i];
    size_t inner = esz;
    for (size_t i = (size_t)(dim + 1); i < shape.size(); i++) inner *= (size_t)shape[i];
    const size_t row_b = (size_t)shape[(size_t)dim] * inner;
    const size_t slc_b = (size_t)(b - a) * inner;
    out.resize(outer * slc_b);
    for (size_t o = 0; o < outer; o++) {
        memcpy(out.data() + o * slc_b, src + o * row_b + (size_t)a * inner, slc_b);
    }
}

static size_t dt_esize(const std::string& dt) {
    if (dt == "U8" || dt == "I8" || dt == "F8_E4M3") return 1;
    if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
    if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
    if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
    return 0;
}

// Exact TP8 non-expert slicing rule (matches tools/weights/tp8_reslice.py ne_rule & tp8_reslice_ne_exl3.py).
// Returns 0 if replicated, 1 if sliced along (*dim_out) in [*a_out .. *b_out), -1 on unknown tensor.
static int s8_ne_rule(const std::string& name_no_pfx, const std::vector<int64_t>& shape, int s, int aligned_lat,
                      int* dim_out, int64_t* a_out, int64_t* b_out) {
    auto ends = [&](const char* sfx) {
        size_t l1 = name_no_pfx.size(), l2 = strlen(sfx);
        return l1 >= l2 && memcmp(name_no_pfx.data() + l1 - l2, sfx, l2) == 0;
    };
    if (ends(".input_layernorm.weight") || ends(".post_attention_layernorm.weight") ||
        ends("_res_norm.weight") || ends("_res_proj.weight") || ends("model.norm.weight")) return 0;
    if (name_no_pfx == "model.embed_tokens.weight" || name_no_pfx == "lm_head.weight") {
        *dim_out = 0; *a_out = 20480ll * s; *b_out = 20480ll * (s + 1); return 1;
    }
    std::string leaf = name_no_pfx;
    size_t lp = name_no_pfx.find(".layers.");
    if (lp != std::string::npos) {
        size_t dot = name_no_pfx.find('.', lp + 8);
        if (dot != std::string::npos) leaf = name_no_pfx.substr(dot + 1);
    }
    static const char* const repl[] = {
        "self_attn.f_a_proj.weight", "self_attn.A_log", "self_attn.o_norm.weight",
        "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight",
        "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight",
        "self_attn.indexer.wk.weight", "self_attn.indexer.k_norm.weight", "self_attn.indexer.k_norm.bias",
        "block_sparse_moe.gate.e_score_correction_bias", "block_sparse_moe.routed_expert_norm.weight",
        "model.output_attn_res_norm.weight", "model.output_attn_res_proj.weight"
    };
    for (size_t i = 0; i < sizeof(repl)/sizeof(repl[0]); i++) {
        if (leaf == repl[i] || name_no_pfx == repl[i]) return 0;
    }
    if (leaf == "self_attn.dt_bias") {
        int64_t step = shape[0] / 8;
        *dim_out = 0; *a_out = step * s; *b_out = step * (s + 1); return 1;
    }
    if (leaf == "block_sparse_moe.routed_expert_down_proj.weight") {
        static const int64_t al_st[9] = {0, 512, 1024, 1536, 2048, 2432, 2816, 3200, 3584};
        *dim_out = 0;
        *a_out = aligned_lat ? al_st[s] : 448ll * s;
        *b_out = aligned_lat ? al_st[s + 1] : 448ll * (s + 1);
        return 1;
    }
    struct row_rule { const char* leaf; int dim; int64_t n; };
    static const row_rule rules[] = {
        {"self_attn.q_proj.weight", 0, 1536}, {"self_attn.k_proj.weight", 0, 1536},
        {"self_attn.v_proj.weight", 0, 1536}, {"self_attn.g_proj.weight", 0, 1536},
        {"self_attn.f_b_proj.weight", 0, 1536}, {"self_attn.b_proj.weight", 0, 12},
        {"self_attn.q_conv1d.weight", 0, 1536}, {"self_attn.k_conv1d.weight", 0, 1536},
        {"self_attn.v_conv1d.weight", 0, 1536}, {"self_attn.o_proj.weight", 1, 1536},
        {"self_attn.q_b_proj.weight", 0, 2304}, {"self_attn.kv_b_proj.weight", 0, 3072},
        {"self_attn.indexer.wq_b.weight", 0, 512}, {"self_attn.indexer.weights_proj.weight", 0, 4},
        {"block_sparse_moe.gate.weight", 0, 112}, {"block_sparse_moe.routed_expert_up_proj.weight", 0, 896},
        {"block_sparse_moe.shared_experts.gate_proj.weight", 0, 768},
        {"block_sparse_moe.shared_experts.up_proj.weight", 0, 768},
        {"block_sparse_moe.shared_experts.down_proj.weight", 1, 768},
        {"mlp.gate_proj.weight", 0, 4224}, {"mlp.up_proj.weight", 0, 4224}, {"mlp.down_proj.weight", 1, 4224},
    };
    for (size_t i = 0; i < sizeof(rules)/sizeof(rules[0]); i++) {
        if (leaf == rules[i].leaf) {
            *dim_out = rules[i].dim;
            *a_out = rules[i].n * s;
            *b_out = rules[i].n * (s + 1);
            return 1;
        }
    }
    return -1;
}

// NCCL chunked byte transfer over 200GbE RoCE (handles arbitrarily large buffers in <= 128 MiB steps).
static int s8_nccl_bcast_bytes(k31_comm* comm, int root_rank, void* host_buf, size_t nbytes,
                               void* h_bounce, void* d_bounce, size_t bounce_cap, cudaStream_t s) {
    if (comm->world <= 1) return 0;
    uint8_t* p = (uint8_t*)host_buf;
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = std::min(bounce_cap, nbytes - off);
        if (comm->rank == root_rank) memcpy(h_bounce, p + off, chunk);
        cudaStreamSynchronize(s);
        if (ncclBroadcast(d_bounce, d_bounce, chunk, ncclUint8, root_rank, comm->nccl, s) != ncclSuccess) return -1;
        if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
        if (comm->rank != root_rank) memcpy(p + off, h_bounce, chunk);
        off += chunk;
    }
    return 0;
}

static int s8_nccl_p2p_bytes(k31_comm* comm, int src_rank, int dst_rank, const void* send_host, void* recv_host,
                             size_t nbytes, void* h_bounce, void* d_bounce, size_t bounce_cap, cudaStream_t s) {
    if (src_rank == dst_rank) {
        if (comm->rank == src_rank && send_host != recv_host) memcpy(recv_host, send_host, nbytes);
        return 0;
    }
    if (comm->rank != src_rank && comm->rank != dst_rank) return 0;
    // On a 4-node switchless ring, opposite ranks ((src ^ dst) == 2) have no direct CX7 link;
    // stream directly over the persistent management-LAN TCP socket without touching uninvolved ranks.
    if (comm->ring4 && comm->world == 4 && ((src_rank ^ dst_rank) == 2)) {
        return comm_p2p_host(comm, src_rank, dst_rank, send_host, recv_host, nbytes);
    }
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = std::min(bounce_cap, nbytes - off);
        if (comm->rank == src_rank) memcpy(h_bounce, (const uint8_t*)send_host + off, chunk);
        cudaStreamSynchronize(s);
        ncclGroupStart();
        if (comm->rank == src_rank) ncclSend(d_bounce, chunk, ncclUint8, dst_rank, comm->nccl, s);
        if (comm->rank == dst_rank) ncclRecv(d_bounce, chunk, ncclUint8, src_rank, comm->nccl, s);
        if (ncclGroupEnd() != ncclSuccess || cudaStreamSynchronize(s) != cudaSuccess) return -1;
        if (comm->rank == dst_rank) memcpy((uint8_t*)recv_host + off, h_bounce, chunk);
        off += chunk;
    }
    return 0;
}

// Collective variant of s8_nccl_p2p_bytes called in lockstep by all ranks during s8_bootstrap:
// on a 4-node switchless ring, streams opposite-rank payloads over the 200GbE CX7 NCCL ring broadcast
// instead of management-LAN TCP (avoiding management link contention with NFS/SSH and 40x faster).
static int s8_nccl_p2p_bytes_coll(k31_comm* comm, int src_rank, int dst_rank, const void* send_host, void* recv_host,
                                  size_t nbytes, void* h_bounce, void* d_bounce, size_t bounce_cap, cudaStream_t s) {
    if (src_rank == dst_rank) {
        if (comm->rank == src_rank && send_host != recv_host && nbytes) memcpy(recv_host, send_host, nbytes);
        return 0;
    }
    if (comm->ring4 && comm->world == 4 && ((src_rank ^ dst_rank) == 2)) {
        size_t off = 0;
        while (off < nbytes) {
            size_t chunk = std::min(bounce_cap, nbytes - off);
            if (comm->rank == src_rank) memcpy(h_bounce, (const uint8_t*)send_host + off, chunk);
            cudaStreamSynchronize(s);
            if (ncclBroadcast(d_bounce, d_bounce, chunk, ncclUint8, src_rank, comm->nccl, s) != ncclSuccess) return -1;
            if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
            if (recv_host && comm->rank != src_rank) memcpy((uint8_t*)recv_host + off, h_bounce, chunk);
            off += chunk;
        }
        return 0;
    }
    return s8_nccl_p2p_bytes(comm, src_rank, dst_rank, send_host, recv_host, nbytes, h_bounce, d_bounce, bounce_cap, s);
}

static int s8_nccl_allgather_bytes(k31_comm* comm, const void* send_host, void* recv_host, size_t send_bytes,
                                   void* h_bounce, void* d_bounce, cudaStream_t s) {
    if (comm->world <= 1) {
        if (send_host != recv_host) memcpy(recv_host, send_host, send_bytes);
        return 0;
    }
    const size_t rx_off = (send_bytes + 255u) & ~(size_t)255u;
    memcpy(h_bounce, send_host, send_bytes);
    cudaStreamSynchronize(s);
    if (ncclAllGather(d_bounce, (uint8_t*)d_bounce + rx_off, send_bytes, ncclUint8, comm->nccl, s) != ncclSuccess) return -1;
    if (cudaStreamSynchronize(s) != cudaSuccess) return -1;
    memcpy(recv_host, (const uint8_t*)h_bounce + rx_off, send_bytes * (size_t)comm->world);
    return 0;
}

static int s8_nccl_barrier(k31_comm* comm, void* d_bounce, cudaStream_t s) {
    if (comm->world <= 1) return 0;
    if (ncclAllReduce(d_bounce, d_bounce, 4, ncclUint8, ncclSum, comm->nccl, s) != ncclSuccess) return -1;
    return cudaStreamSynchronize(s) == cudaSuccess ? 0 : -1;
}

static void s8_worker_use_all_cores() {
#ifdef __linux__
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        for (int c = 0; c < ncpu && c < CPU_SETSIZE; c++) {
            if (c != 13 && c != 14) CPU_SET(c, &cs); // leave RoCE/PEX proxy cores undisturbed
        }
        pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#endif
}

// Build & distribute all 8 Non-Expert Slice-8 sets from un-sliced original (on orig_owner_rank) + ne-exl3-v3 (on ne5_owner_rank)!
static int s8_distribute_ne_from_source(k31_comm* comm, int orig_owner_rank, int ne5_owner_rank,
                                        const std::string& cache_dir,
                                        const std::string& orig_dir, const std::string& ne5_dir,
                                        uint8_t want_mask_local, int long_ctx,
                                        void* h_bounce, void* d_bounce, size_t bounce_cap,
                                        cudaStream_t stream, s8_boot_stats* stats) {
    const int rank = comm->rank;
    // Gather global union of needed slices across all ranks (via NCCL, never k31_roce 30s timeout!)
    uint8_t all_want[16]; memset(all_want, 0, sizeof(all_want));
    if (s8_nccl_allgather_bytes(comm, &want_mask_local, all_want, 1, h_bounce, d_bounce, stream) != 0) return -1;
    uint8_t union_want = 0;
    for (int r = 0; r < comm->world; r++) union_want |= all_want[r];
    if (!union_want) return 0;

    // 1) ne5_owner_rank slices EXL3-K5 (L00..L92) + EXL3-K6 head + latup-all; orig_owner_rank slices kept BF16 + DSA
    std::vector<st_entry_w> ne5_ents[8], hd6_ents[8], bf16_ents[8], dsa_ents, latup_ents[8];
    std::set<std::string> replaced_bf16;

    int err = 0;
    if (rank == ne5_owner_rank) {
        double t0 = s8_now_s();
        // A) Head K6: ne-exl3-K6-head.safetensors
        {
            std::string hp = ne5_dir + "/ne-exl3-K6-head.safetensors";
            st_file sf;
            if (st_open(hp.c_str(), &sf) != 0) {
                fprintf(stderr, "[s8] missing %s\n", hp.c_str()); err = 1;
            } else {
                int fd = open(hp.c_str(), O_RDONLY);
                const char* parts[4] = {"trellis", "suh", "svh", "mcg"};
                std::vector<uint8_t> raw[4];
                std::vector<int64_t> shp[4];
                std::string dt[4];
                for (int p = 0; p < 4 && !err; p++) {
                    std::string k = std::string("language_model.lm_head.") + parts[p];
                    auto it = sf.tensors.find(k);
                    if (it == sf.tensors.end()) { err = 1; break; }
                    raw[p].resize((size_t)(it->second.end - it->second.begin));
                    shp[p] = it->second.shape; dt[p] = it->second.dtype;
                    if (pread_full(fd, raw[p].data(), raw[p].size(), sf.data_base + it->second.begin) != 0) err = 1;
                }
                if (fd >= 0) close(fd);
                if (!err) {
                    replaced_bf16.insert("language_model.lm_head.weight");
                    for (int s = 0; s < 8; s++) {
                        // lm_head [163840, 7168]: output split a=20480*s .. 20480*(s+1) -> trellis[:, 1280s:1280(s+1), :]
                        st_entry_w e_tr, e_su, e_sv, e_mc;
                        e_tr.key = "language_model.lm_head.trellis"; e_tr.dtype = dt[0];
                        e_tr.shape = {shp[0][0], 1280, shp[0][2]};
                        slice_tensor_dim(raw[0].data(), shp[0], 2, 1, 1280ll * s, 1280ll * (s + 1), e_tr.data);

                        e_su.key = "language_model.lm_head.suh"; e_su.dtype = dt[1]; e_su.shape = shp[1]; e_su.data = raw[1];
                        e_sv.key = "language_model.lm_head.svh"; e_sv.dtype = dt[2]; e_sv.shape = {20480};
                        slice_tensor_dim(raw[2].data(), shp[2], 2, 0, 20480ll * s, 20480ll * (s + 1), e_sv.data);
                        e_mc.key = "language_model.lm_head.mcg"; e_mc.dtype = dt[3]; e_mc.shape = shp[3]; e_mc.data = raw[3];
                        hd6_ents[s] = {e_tr, e_su, e_sv, e_mc};
                    }
                    // Verify lossless join of lm_head trellis & svh across 8 slices
                    for (int o = 0; o < (int)shp[0][0] && !err; o++) {
                        const size_t slc = 1280u * (size_t)shp[0][2] * 2u;
                        for (int s = 0; s < 8; s++) {
                            if (memcmp(hd6_ents[s][0].data.data() + (size_t)o * slc,
                                       raw[0].data() + (size_t)o * 8u * slc + (size_t)s * slc, slc) != 0) err = 1;
                        }
                    }
                }
            }
        }

        // B) EXL3-K5 non-experts L00..L92 + latup-all
        for (int L = 0; L < K31_LAYERS && !err; L++) {
            char fn[1024];
            snprintf(fn, sizeof(fn), "%s/ne-exl3-K5-L%02d.safetensors", ne5_dir.c_str(), L);
            st_file sf;
            if (st_open(fn, &sf) != 0) { fprintf(stderr, "[s8] missing %s\n", fn); err = 1; break; }
            int fd = open(fn, O_RDONLY);
            if (fd < 0) { err = 1; break; }

            // Collect unique matrix bases in this layer file
            std::set<std::string> bases;
            for (auto& kv : sf.tensors) {
                size_t dot = kv.first.rfind('.');
                if (dot != std::string::npos) bases.insert(kv.first.substr(0, dot));
            }
            for (const std::string& base : bases) {
                replaced_bf16.insert(base + ".weight");
                const char* parts[4] = {"trellis", "suh", "svh", "mcg"};
                std::vector<uint8_t> raw[4];
                std::vector<int64_t> shp[4];
                std::string dt[4];
                for (int p = 0; p < 4 && !err; p++) {
                    auto it = sf.tensors.find(base + "." + parts[p]);
                    if (it == sf.tensors.end()) { err = 1; break; }
                    raw[p].resize((size_t)(it->second.end - it->second.begin));
                    shp[p] = it->second.shape; dt[p] = it->second.dtype;
                    if (pread_full(fd, raw[p].data(), raw[p].size(), sf.data_base + it->second.begin) != 0) err = 1;
                }
                if (err) break;
                const int64_t k_w = shp[0][0] * 16, n_w = shp[0][1] * 16;
                std::string no_pfx = base.substr(strlen("language_model.")) + ".weight";
                const bool is_latup = (base.find(".routed_expert_up_proj") != std::string::npos);

                size_t sum_tr_b = 0;
                for (int s = 0; s < 8; s++) {
                    int dim = 0; int64_t a = 0, b = 0;
                    if (s8_ne_rule(no_pfx, {n_w, k_w}, s, /*aligned_lat=*/1, &dim, &a, &b) != 1) { err = 1; break; }
                    st_entry_w e_tr, e_su, e_sv, e_mc;
                    e_tr.key = base + ".trellis"; e_tr.dtype = dt[0];
                    e_su.key = base + ".suh";     e_su.dtype = dt[1];
                    e_sv.key = base + ".svh";     e_sv.dtype = dt[2];
                    e_mc.key = base + ".mcg";     e_mc.dtype = dt[3]; e_mc.shape = shp[3]; e_mc.data = raw[3];
                    if (dim == 0) { // output split
                        e_tr.shape = {shp[0][0], (b - a) / 16, shp[0][2]};
                        slice_tensor_dim(raw[0].data(), shp[0], 2, 1, a / 16, b / 16, e_tr.data);
                        e_su.shape = shp[1]; e_su.data = raw[1];
                        e_sv.shape = {b - a};
                        slice_tensor_dim(raw[2].data(), shp[2], 2, 0, a, b, e_sv.data);
                    } else {        // input split
                        e_tr.shape = {(b - a) / 16, shp[0][1], shp[0][2]};
                        slice_tensor_dim(raw[0].data(), shp[0], 2, 0, a / 16, b / 16, e_tr.data);
                        e_su.shape = {b - a};
                        slice_tensor_dim(raw[1].data(), shp[1], 2, 0, a, b, e_su.data);
                        e_sv.shape = shp[2]; e_sv.data = raw[2];
                    }
                    sum_tr_b += e_tr.data.size();
                    if (is_latup) {
                        char sfx[16]; snprintf(sfx, sizeof(sfx), "@tp%d", s);
                        st_entry_w l0 = e_tr, l1 = e_su, l2 = e_sv;
                        l0.key += sfx; l1.key += sfx; l2.key += sfx;
                        latup_ents[s].push_back(std::move(l0));
                        latup_ents[s].push_back(std::move(l1));
                        latup_ents[s].push_back(std::move(l2));
                    }
                    ne5_ents[s].push_back(std::move(e_tr));
                    ne5_ents[s].push_back(std::move(e_su));
                    ne5_ents[s].push_back(std::move(e_sv));
                    ne5_ents[s].push_back(std::move(e_mc));
                }
                if (sum_tr_b != raw[0].size()) err = 1; // exact conservation check
            }
            close(fd);
        }
        if (!err) {
            fprintf(stderr, "[s8] rank %d sliced EXL3-K5/K6 Non-Expert Slice-8 sets in %.2f s (ne5=%zu)\n",
                    rank, s8_now_s() - t0, ne5_ents[0].size());
        }
    }

    if (s8_nccl_bcast_bytes(comm, ne5_owner_rank, &err, sizeof(err), h_bounce, d_bounce, bounce_cap, stream) != 0 || err) return -1;

    // Share replaced_bf16 key list with orig_owner_rank when original lives on a different storage node
    if (orig_owner_rank != ne5_owner_rank) {
        std::vector<uint8_t> rbuf;
        if (rank == ne5_owner_rank) {
            uint32_t cnt = (uint32_t)replaced_bf16.size();
            rbuf.insert(rbuf.end(), (uint8_t*)&cnt, (uint8_t*)&cnt + 4);
            for (const std::string& s : replaced_bf16) {
                uint32_t sl = (uint32_t)s.size();
                rbuf.insert(rbuf.end(), (uint8_t*)&sl, (uint8_t*)&sl + 4);
                rbuf.insert(rbuf.end(), s.begin(), s.end());
            }
        }
        uint64_t rsz = (rank == ne5_owner_rank) ? (uint64_t)rbuf.size() : 0;
        if (s8_nccl_bcast_bytes(comm, ne5_owner_rank, &rsz, 8, h_bounce, d_bounce, bounce_cap, stream) != 0) return -1;
        if (rank != ne5_owner_rank) rbuf.resize((size_t)rsz);
        if (s8_nccl_bcast_bytes(comm, ne5_owner_rank, rbuf.data(), (size_t)rsz, h_bounce, d_bounce, bounce_cap, stream) != 0) return -1;
        if (rank == orig_owner_rank) {
            const uint8_t* p = rbuf.data();
            const uint8_t* end = p + rbuf.size();
            if (p + 4 > end) return -1;
            uint32_t cnt = 0; memcpy(&cnt, p, 4); p += 4;
            for (uint32_t i = 0; i < cnt; i++) {
                if (p + 4 > end) return -1;
                uint32_t sl = 0; memcpy(&sl, p, 4); p += 4;
                if (p + sl > end) return -1;
                replaced_bf16.emplace((const char*)p, sl);
                p += sl;
            }
        }
    }

    if (rank == orig_owner_rank) {
        double t0_orig = s8_now_s();
        // C) Kept BF16 tensors + full replicated DSA indexer from original/model.safetensors.index.json
        if (!err) {
            std::string idx_p = orig_dir + "/model.safetensors.index.json";
            std::string txt;
            FILE* f = fopen(idx_p.c_str(), "rb");
            if (!f) { fprintf(stderr, "[s8] missing %s\n", idx_p.c_str()); err = 1; }
            else {
                fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
                txt.resize((size_t)sz);
                if (fread(&txt[0], 1, (size_t)sz, f) != (size_t)sz) err = 1;
                fclose(f);
            }
            jnode jroot;
            if (!err && json_parse(txt.data(), txt.size(), &jroot) != 0) err = 1;
            const jnode* wm = !err ? json_get(&jroot, "weight_map") : nullptr;
            if (!wm) err = 1;
            if (!err) {
                std::map<std::string, std::vector<std::string>> by_file;
                for (auto& kv : wm->obj) {
                    const std::string& k = kv.first;
                    if (k.compare(0, 15, "language_model.") != 0) continue;
                    if (k.find(".block_sparse_moe.experts.") != std::string::npos) continue;
                    if (replaced_bf16.count(k)) continue; // skipped! saves ~100 GB of unused BF16 reads!
                    by_file[kv.second.str].push_back(k);
                }
                for (auto& fk : by_file) {
                    if (err) break;
                    std::string fp = orig_dir + "/" + fk.first;
                    st_file sf;
                    if (st_open(fp.c_str(), &sf) != 0) { err = 1; break; }
                    int fd = open(fp.c_str(), O_RDONLY);
                    if (fd < 0) { err = 1; break; }
                    std::sort(fk.second.begin(), fk.second.end());
                    for (const std::string& k : fk.second) {
                        auto it = sf.tensors.find(k);
                        if (it == sf.tensors.end()) { err = 1; break; }
                        std::vector<uint8_t> raw((size_t)(it->second.end - it->second.begin));
                        if (pread_full(fd, raw.data(), raw.size(), sf.data_base + it->second.begin) != 0) { err = 1; break; }
                        const size_t esz = dt_esize(it->second.dtype);
                        if (!esz) { err = 1; break; }

                        // Replicated DSA full tensors (wq_b.weight, weights_proj.weight on MLA layers)
                        if (k.find(".self_attn.indexer.wq_b.weight") != std::string::npos ||
                            k.find(".self_attn.indexer.weights_proj.weight") != std::string::npos) {
                            st_entry_w de;
                            de.key = k; de.dtype = it->second.dtype; de.shape = it->second.shape; de.data = raw;
                            dsa_ents.push_back(std::move(de));
                        }
                        std::string no_pfx = k.substr(strlen("language_model."));
                        int dim = 0; int64_t a = 0, b = 0;
                        int rc = s8_ne_rule(no_pfx, it->second.shape, 0, /*aligned_lat=*/0, &dim, &a, &b);
                        if (rc < 0) { fprintf(stderr, "[s8] unknown BF16 tensor %s\n", k.c_str()); err = 1; break; }
                        if (rc == 0) {
                            for (int s = 0; s < 8; s++) {
                                st_entry_w be;
                                be.key = k; be.dtype = it->second.dtype; be.shape = it->second.shape; be.data = raw;
                                bf16_ents[s].push_back(std::move(be));
                            }
                        } else {
                            size_t sum_b = 0;
                            for (int s = 0; s < 8; s++) {
                                s8_ne_rule(no_pfx, it->second.shape, s, /*aligned_lat=*/0, &dim, &a, &b);
                                st_entry_w be;
                                be.key = k; be.dtype = it->second.dtype; be.shape = it->second.shape;
                                be.shape[(size_t)dim] = b - a;
                                slice_tensor_dim(raw.data(), it->second.shape, esz, dim, a, b, be.data);
                                sum_b += be.data.size();
                                bf16_ents[s].push_back(std::move(be));
                            }
                            if (sum_b != raw.size()) { err = 1; break; }
                        }
                    }
                    close(fd);
                }
            }
        }
        if (!err) {
            fprintf(stderr, "[s8] rank %d sliced BF16/DSA Non-Expert Slice-8 sets in %.2f s (bf16_kept=%zu, dsa=%zu)\n",
                    rank, s8_now_s() - t0_orig, bf16_ents[0].size(), dsa_ents.size());
        }
    }

    // Broadcast err status from orig_owner_rank
    if (s8_nccl_bcast_bytes(comm, orig_owner_rank, &err, sizeof(err), h_bounce, d_bounce, bounce_cap, stream) != 0 || err) return -1;

    // Serialize & broadcast shared DSA + LatUp once, and send each slice s to ranks wanting s!
    auto pack_entries = [](const std::vector<st_entry_w>& ents, std::vector<uint8_t>& blob) {
        blob.clear();
        size_t tot = 12;
        for (const auto& e : ents) tot += 20 + e.key.size() + e.dtype.size() + e.shape.size() * 8 + e.data.size();
        blob.reserve(tot);
        uint32_t n = (uint32_t)ents.size();
        blob.insert(blob.end(), (uint8_t*)&n, (uint8_t*)&n + 4);
        for (const auto& e : ents) {
            uint32_t kl = (uint32_t)e.key.size(), dl = (uint32_t)e.dtype.size(), nd = (uint32_t)e.shape.size();
            uint64_t bl = (uint64_t)e.data.size();
            blob.insert(blob.end(), (uint8_t*)&kl, (uint8_t*)&kl + 4);
            blob.insert(blob.end(), e.key.begin(), e.key.end());
            blob.insert(blob.end(), (uint8_t*)&dl, (uint8_t*)&dl + 4);
            blob.insert(blob.end(), e.dtype.begin(), e.dtype.end());
            blob.insert(blob.end(), (uint8_t*)&nd, (uint8_t*)&nd + 4);
            if (nd) blob.insert(blob.end(), (uint8_t*)e.shape.data(), (uint8_t*)(e.shape.data() + nd));
            blob.insert(blob.end(), (uint8_t*)&bl, (uint8_t*)&bl + 8);
            blob.insert(blob.end(), e.data.begin(), e.data.end());
        }
        uint64_t crc = s8_crc64(blob.data(), blob.size());
        blob.insert(blob.end(), (uint8_t*)&crc, (uint8_t*)&crc + 8);
    };
    auto unpack_entries = [](const std::vector<uint8_t>& blob, std::vector<st_entry_w>& ents) -> int {
        if (blob.size() < 12) return -1;
        uint64_t got_crc = 0;
        memcpy(&got_crc, blob.data() + blob.size() - 8, 8);
        if (s8_crc64(blob.data(), blob.size() - 8) != got_crc) return -1;
        const uint8_t* p = blob.data();
        const uint8_t* end = blob.data() + blob.size() - 8;
        uint32_t n = 0; memcpy(&n, p, 4); p += 4;
        ents.clear(); ents.reserve(n);
        for (uint32_t i = 0; i < n; i++) {
            if (p + 4 > end) return -1;
            uint32_t kl = 0; memcpy(&kl, p, 4); p += 4;
            if (p + kl + 4 > end) return -1;
            st_entry_w e;
            e.key.assign((const char*)p, kl); p += kl;
            uint32_t dl = 0; memcpy(&dl, p, 4); p += 4;
            if (p + dl + 4 > end) return -1;
            e.dtype.assign((const char*)p, dl); p += dl;
            uint32_t nd = 0; memcpy(&nd, p, 4); p += 4;
            if (p + (size_t)nd * 8 + 8 > end) return -1;
            e.shape.resize(nd);
            if (nd) memcpy(e.shape.data(), p, (size_t)nd * 8);
            p += (size_t)nd * 8;
            uint64_t bl = 0; memcpy(&bl, p, 8); p += 8;
            if (p + bl > end) return -1;
            e.data.assign(p, p + bl); p += bl;
            ents.push_back(std::move(e));
        }
        return p == end ? 0 : -1;
    };

    auto bcast_vec = [&](int src_rank, std::vector<uint8_t>& v) -> int {
        uint64_t sz = (rank == src_rank) ? (uint64_t)v.size() : 0;
        if (s8_nccl_bcast_bytes(comm, src_rank, &sz, 8, h_bounce, d_bounce, bounce_cap, stream) != 0) return -1;
        if (rank != src_rank) v.resize((size_t)sz);
        return s8_nccl_bcast_bytes(comm, src_rank, v.data(), (size_t)sz, h_bounce, d_bounce, bounce_cap, stream);
    };

    // Shared DSA (from orig_owner_rank) + LatUp (from ne5_owner_rank) broadcast to all ranks needing any NE slice
    std::vector<uint8_t> blob;
    if (rank == orig_owner_rank) pack_entries(dsa_ents, blob);
    if (bcast_vec(orig_owner_rank, blob) != 0) return -1;
    if (rank != orig_owner_rank && unpack_entries(blob, dsa_ents) != 0) return -1;

    for (int t = 0; t < 8; t++) {
        if (rank == ne5_owner_rank) pack_entries(latup_ents[t], blob);
        if (bcast_vec(ne5_owner_rank, blob) != 0) return -1;
        if (rank != ne5_owner_rank && unpack_entries(blob, latup_ents[t]) != 0) return -1;
    }

    if (want_mask_local) {
        std::map<std::string, std::string> dsa_wm, lu_wm;
        if (!dsa_ents.empty()) {
            if (write_aligned_safetensors(cache_dir + "/ne/dsa/dsa-indexer.safetensors",
                                          "dsa/dsa-indexer.safetensors", dsa_ents, dsa_wm,
                                          stats ? &stats->disk_written : nullptr) != 0) return -1;
        }
        for (int t = 0; t < 8; t++) {
            char rel[64]; snprintf(rel, sizeof(rel), "latup-all/latup.tp%d.safetensors", t);
            if (write_aligned_safetensors(cache_dir + "/ne/" + rel, rel, latup_ents[t], lu_wm,
                                          stats ? &stats->disk_written : nullptr) != 0) return -1;
        }
        if (write_wmap_json(cache_dir + "/ne/index.latup.json", lu_wm, stats ? &stats->disk_written : nullptr) != 0) return -1;
        for (int s = 0; s < 8; s++) {
            if (!(want_mask_local & (1u << s))) continue;
            char ip[1024]; snprintf(ip, sizeof(ip), "%s/ne/index.tp%d.dsa.json", cache_dir.c_str(), s);
            if (write_wmap_json(ip, dsa_wm, stats ? &stats->disk_written : nullptr) != 0) return -1;
        }
    }

    // Per-slice s (0..7): send to every rank wanting slice s
    for (int s = 0; s < 8; s++) {
        if (!(union_want & (1u << s))) continue;
        std::vector<st_entry_w>* sets[3] = {&bf16_ents[s], &ne5_ents[s], &hd6_ents[s]};
        const char* rel_fmt[3] = {"ne-even/ne.tp%d.safetensors", "ne-exl3-K5/ne5.tp%d.safetensors", "head-exl3-K6/hd6.tp%d.safetensors"};
        const char* idx_fmt[3] = {"index.tp%d.even.json", "index.tp%d.exl3-K5.json", "index.tp%d.head-K6.json"};

        for (int k = 0; k < 3; k++) {
            const int k_owner = (k == 0) ? orig_owner_rank : ne5_owner_rank;
            if (rank == k_owner) pack_entries(*sets[k], blob);
            for (int r = 0; r < comm->world; r++) {
                if (!(all_want[r] & (1u << s))) continue;
                uint64_t sz = (rank == k_owner) ? (uint64_t)blob.size() : 0;
                if (s8_nccl_p2p_bytes_coll(comm, k_owner, r, &sz, &sz, 8, h_bounce, d_bounce, bounce_cap, stream) != 0) return -1;
                std::vector<uint8_t> rblob;
                if (rank == r && r != k_owner) rblob.resize((size_t)sz);
                if (s8_nccl_p2p_bytes_coll(comm, k_owner, r,
                                           rank == k_owner ? blob.data() : nullptr,
                                           rank == r ? (r == k_owner ? blob.data() : rblob.data()) : nullptr,
                                           (size_t)sz, h_bounce, d_bounce, bounce_cap, stream) != 0) return -1;
                if (rank == r) {
                    if (stats) stats->sliced_bytes += sz;
                    std::vector<st_entry_w> got_ents;
                    const std::vector<uint8_t>& src_b = (r == k_owner) ? blob : rblob;
                    if (unpack_entries(src_b, got_ents) != 0) return -1;
                    char rel[128], idxn[128];
                    snprintf(rel, sizeof(rel), rel_fmt[k], s);
                    snprintf(idxn, sizeof(idxn), idx_fmt[k], s);
                    std::map<std::string, std::string> wm;
                    if (write_aligned_safetensors(cache_dir + "/ne/" + rel, rel, got_ents, wm,
                                                  stats ? &stats->disk_written : nullptr) != 0) return -1;
                    if (write_wmap_json(cache_dir + "/ne/" + idxn, wm,
                                        stats ? &stats->disk_written : nullptr) != 0) return -1;
                }
            }
        }
        if (want_mask_local & (1u << s)) {
            char rp[1024]; snprintf(rp, sizeof(rp), "%s/ne/.ready.tp%d", cache_dir.c_str(), s);
            const char* ok_str = "READY\n";
            if (write_atomic_file(rp, ok_str, strlen(ok_str), stats ? &stats->disk_written : nullptr) != 0) return -1;
        }
    }
    return 0;
}

// Multi-threaded worker context for slicing 112 experts of one experts-L??.rank?.safetensors file (K=2 or K=3)
struct x3_slice_ctx {
    int L, r_src, n_exp_limit, base_bits;
    const st_file* sf;
    const uint8_t* file_blob;
    uint8_t* slice_bufs[8]; // each [n_this * rec_b]
    const std::vector<int>* exp_list;
    std::atomic<int> next_idx;
    std::atomic<int> err;
};

static void* x3_slice_worker(void* arg) {
    s8_worker_use_all_cores();
    x3_slice_ctx* C = (x3_slice_ctx*)arg;
    const size_t rec_b = (C->base_bits == 1) ? K31_S8_X1_RECORD_B : ((C->base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B);
    const size_t whole_tr = 224u * 192u * (size_t)(16 * C->base_bits) * 2u;
    std::vector<uint8_t> tmp8(8u * rec_b);
    for (;;) {
        int idx = C->next_idx.fetch_add(1);
        if (idx >= (int)C->exp_list->size() || C->err.load()) break;
        const int e = (*C->exp_list)[(size_t)idx];
        char pfx[160];
        snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", C->L, e);
        auto get_ptr = [&](const char* sfx, size_t want_b) -> const void* {
            auto it = C->sf->tensors.find(std::string(pfx) + sfx);
            if (it == C->sf->tensors.end()) return nullptr;
            if ((size_t)(it->second.end - it->second.begin) != want_b) return nullptr;
            return C->file_blob + C->sf->data_base + it->second.begin;
        };
        const void* w1_tr = get_ptr("w1.trellis", whole_tr);
        const void* w1_su = get_ptr("w1.suh", 3584u * 2u);
        const void* w1_sv = get_ptr("w1.svh", 3072u * 2u);
        const void* w2_tr = get_ptr("w2.trellis", whole_tr);
        const void* w2_su = get_ptr("w2.suh", 3072u * 2u);
        const void* w2_sv = get_ptr("w2.svh", 3584u * 2u);
        const void* w3_tr = get_ptr("w3.trellis", whole_tr);
        const void* w3_su = get_ptr("w3.suh", 3584u * 2u);
        const void* w3_sv = get_ptr("w3.svh", 3072u * 2u);
        if (!w1_tr || !w1_su || !w1_sv || !w2_tr || !w2_su || !w2_sv || !w3_tr || !w3_su || !w3_sv) {
            C->err.store(1); break;
        }
        // Slice & verify 100% lossless round-trip inline!
        const int src_rc = (C->base_bits == 1)
            ? s8_slice_x1_expert(C->L, e, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv, tmp8.data(), 1)
            : ((C->base_bits == 2)
                ? s8_slice_x2_expert(C->L, e, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv, tmp8.data(), 1)
                : s8_slice_x3_expert(C->L, e, w1_tr, w1_su, w1_sv, w2_tr, w2_su, w2_sv, w3_tr, w3_su, w3_sv, tmp8.data(), 1));
        if (src_rc != 0) {
            C->err.store(1); break;
        }
        for (int s = 0; s < 8; s++) {
            memcpy(C->slice_bufs[s] + (size_t)idx * rec_b,
                   tmp8.data() + (size_t)s * rec_b, rec_b);
        }
    }
    return nullptr;
}

} // namespace

// ---------------------------------------------------------------------------
// 5. Distributed Startup Bootstrap (Cache Hit -> P2P RoCE -> Source Slice+Scatter)
// ---------------------------------------------------------------------------
int s8_bootstrap(k31_comm* comm, const char* cache_dir_c, const char* src_dirs_c,
                 const uint8_t* mx4_want_in, int long_ctx,
                 int n_layers_limit, int n_experts_limit, s8_boot_stats* stats_out) {
    if (!comm || !cache_dir_c || !*cache_dir_c) return -1;
    const int rank = comm->rank, world = comm->world;
    if (world != 1 && world != 2 && world != 4 && world != 8) return -1;
    const int nL = (n_layers_limit > 0 && n_layers_limit <= 92) ? n_layers_limit : 92;
    const int nE = (n_experts_limit > 0 && n_experts_limit <= K31_E) ? n_experts_limit : K31_E;

    s8_boot_stats st; memset(&st, 0, sizeof(st));
    const std::string cache_dir(cache_dir_c);
    const std::vector<std::string> src_roots = split_colon(src_dirs_c);

    // Determine which atomic Slice-8 IDs (0..7) this rank requires
    const int sp_rank = 8 / world;
    uint8_t my_slices_mask = 0;
    for (int k = 0; k < sp_rank; k++) my_slices_mask |= (uint8_t)(1u << (rank * sp_rank + k));

    // Load Soft-Pin rank_sc [93 * 896] once (shared by MXFP4 and 1-bit ARQ Slice-8 selection)
    const size_t sp_nm = (size_t)K31_LAYERS * K31_E;
    std::vector<float> sp_rank_sc(sp_nm, 0.0f);
    int has_sp_rank = 0;
    {
        const char* sp_p = getenv("K31_ARQ_SOFTPIN_FILE");
        if (!sp_p || !*sp_p) sp_p = getenv("K31_LIVE_MIX_SOFTPIN");
        if (sp_p && *sp_p) {
            FILE* f = fopen(sp_p, "rb");
            if (f) {
                char hdr[16];
                std::vector<float> w_hit(sp_nm);
                if (fread(hdr, 1, 16, f) == 16 && memcmp(hdr, "ARQSP001", 8) == 0 &&
                    fread(w_hit.data(), 4, sp_nm, f) == sp_nm &&
                    fread(sp_rank_sc.data(), 4, sp_nm, f) == sp_nm) {
                    has_sp_rank = 1;
                }
                fclose(f);
            }
        }
    }
    const int env_bb = getenv("K31_S8_BASE_BITS") ? atoi(getenv("K31_S8_BASE_BITS")) : 3;
    const int base_bits = (env_bb == 1) ? 1 : ((env_bb == 2) ? 2 : 3);
    const char* xb_sub = (base_bits == 1) ? "x1" : ((base_bits == 2) ? "x2" : "x3");
    const char* r1_sub = (base_bits <= 2) ? "k2r1" : "r1";
    const size_t xb_rec_b = (base_bits == 1) ? K31_S8_X1_RECORD_B : ((base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B);
    const size_t xb_pay_b = (base_bits == 1) ? K31_S8_X1_PAYLOAD_B : ((base_bits == 2) ? K31_S8_X2_PAYLOAD_B : K31_S8_X3_PAYLOAD_B);
    const char* r1_env = (base_bits == 2 && getenv("K31_S8_K2R1_CACHE_PER_L"))
        ? getenv("K31_S8_K2R1_CACHE_PER_L") : getenv("K31_S8_R1_CACHE_PER_L");
    const int r1_want_per_l = (base_bits == 1) ? 0 : (r1_env ? std::max(0, std::min(nE, atoi(r1_env))) : 0);
    const int r2_want_per_l = (base_bits == 1) ? 0 : (getenv("K31_S8_R2_CACHE_PER_L") ? std::max(0, std::min(nE, atoi(getenv("K31_S8_R2_CACHE_PER_L")))) : 0);

    // Build MXFP4 wanted mask [93 * 896]: union of K31_XMIX + top Soft-Pin swap pool (default 20% = 180/layer; 0 when base_bits == 2 unless explicitly set)
    std::vector<uint8_t> mx4_want((size_t)K31_LAYERS * K31_E, 0);
    if (mx4_want_in) {
        memcpy(mx4_want.data(), mx4_want_in, mx4_want.size());
    } else {
        const char* xmix_p = getenv("K31_XMIX");
        if (xmix_p && *xmix_p) {
            FILE* f = fopen(xmix_p, "rb");
            if (f) {
                if (fread(mx4_want.data(), 1, mx4_want.size(), f) != mx4_want.size())
                    memset(mx4_want.data(), 0, mx4_want.size());
                fclose(f);
            }
        }
        // Also ensure top K31_S8_MX4_CACHE_PER_L experts by Soft-Pin rank_sc are cached for LIVE_MIX promotions
        const int def_mx_per_l = (base_bits <= 2) ? 0 : 180;
        const int extra_per_l = getenv("K31_S8_MX4_CACHE_PER_L") ? atoi(getenv("K31_S8_MX4_CACHE_PER_L")) : def_mx_per_l;
        if (has_sp_rank && extra_per_l > 0) {
            std::vector<int> idx((size_t)nE);
            for (int L = 1; L <= nL; L++) {
                for (int e = 0; e < nE; e++) idx[(size_t)e] = e;
                const float* sc = sp_rank_sc.data() + (size_t)L * K31_E;
                std::sort(idx.begin(), idx.end(), [&](int a, int b) { return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b); });
                const int lim = std::min(nE, extra_per_l);
                for (int i = 0; i < lim; i++) mx4_want[(size_t)L * K31_E + (size_t)idx[(size_t)i]] = 1;
            }
        }
    }
    for (int L = 1; L <= nL; L++)
        for (int e = nE; e < K31_E; e++) mx4_want[(size_t)L * K31_E + (size_t)e] = 0;

    // -----------------------------------------------------------------------
    // STEP 1: Pure O_RDONLY Local Cache Inventory Check (0 writes!)
    // -----------------------------------------------------------------------
    struct rank_inv {
        uint8_t ne_have_mask;           // bit s = has ne/.ready.tp<s>
        uint8_t ne_need_mask;           // bit s = needs ne/.ready.tp<s>
        uint8_t x3_have[93];            // bit s = has s<s>/{x2,x3}/L{L}.s8
        uint8_t x3_need[93];
        uint8_t mx4_have[93];           // bit s = has s<s>/mx4/L{L}.s8 covering mx4_want[L]
        uint8_t mx4_need[93];
        uint8_t r1_have[93];            // bit s = has s<s>/{r1,k2r1}/L{L}.s8 covering r1_want_per_l
        uint8_t r1_need[93];
        uint8_t r2_have[93];            // bit s = has s<s>/r2/L{L}.s8 covering r2_want_per_l
        uint8_t r2_need[93];
        uint16_t r1_stored[93][8];      // n_stored currently in local s<s>/{r1,k2r1}/L{L}.s8 (0 if missing/invalid)
        uint16_t r2_stored[93][8];      // n_stored currently in local s<s>/r2/L{L}.s8 (0 if missing/invalid)
        uint8_t has_orig_src;
        uint8_t has_ne5_src;
        int8_t  x3_src_owner[93][8];    // 1 if this rank locally sees experts-L{L}.rank{r}.safetensors (matching base_bits)
        uint8_t r1_src_owner[93][8];    // expert count (>0 if this rank locally sees 1-bit ARQ rank{r} safetensors)
        uint8_t r2_src_owner[93][8];    // expert count (>0 if this rank locally sees 2-bit Direct R2 rank{r} safetensors)
    };
    rank_inv my_inv; memset(&my_inv, 0, sizeof(my_inv));

    // Scan local cache for ALL 8 slices (even slices we don't need today, so we can serve peers via P2P!)
    if (long_ctx < 0) {
        my_inv.ne_have_mask = 0xFFu;
        my_inv.ne_need_mask = 0;
    } else {
        for (int s = 0; s < 8; s++) {
            if (s8_check_ne_ready(cache_dir, s, long_ctx)) my_inv.ne_have_mask |= (uint8_t)(1u << s);
            if ((my_slices_mask & (1u << s)) && !(my_inv.ne_have_mask & (1u << s)))
                my_inv.ne_need_mask |= (uint8_t)(1u << s);
        }
    }
    if (!my_inv.ne_need_mask) st.ne_cached_hit = 1;

    for (int L = 1; L <= nL; L++) {
        int all_x3_ok = 1, all_mx_ok = 1, all_r1_ok = 1, all_r2_ok = 1;
        for (int s = 0; s < 8; s++) {
            char xp[1024], mp[1024], rp[1024], r2p[1024];
            snprintf(xp, sizeof(xp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
            snprintf(mp, sizeof(mp), "%s/s%d/mx4/L%02d.s8", cache_dir.c_str(), s, L);
            snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, r1_sub, L);
            snprintf(r2p, sizeof(r2p), "%s/s%d/r2/L%02d.s8", cache_dir.c_str(), s, L);
            if (s8_check_xb_file_ready(xp, L, s, nE, base_bits)) my_inv.x3_have[L] |= (uint8_t)(1u << s);
            else if (my_slices_mask & (1u << s)) { my_inv.x3_need[L] |= (uint8_t)(1u << s); all_x3_ok = 0; }

            if (s8_check_mx4_file_ready(mp, L, s, mx4_want.data() + (size_t)L * K31_E))
                my_inv.mx4_have[L] |= (uint8_t)(1u << s);
            else if (my_slices_mask & (1u << s)) { my_inv.mx4_need[L] |= (uint8_t)(1u << s); all_mx_ok = 0; }

            s8_mx4_file_hdr h1 = {}, h2 = {};
            if (s8_check_arq_file_ready(rp, L, s, r1_want_per_l, nE, 1, &h1)) {
                my_inv.r1_have[L] |= (uint8_t)(1u << s);
                my_inv.r1_stored[L][s] = (uint16_t)((r1_want_per_l > 0) ? h1.n_stored : 0);
            } else if (my_slices_mask & (1u << s)) { my_inv.r1_need[L] |= (uint8_t)(1u << s); all_r1_ok = 0; }

            if (s8_check_arq_file_ready(r2p, L, s, r2_want_per_l, nE, 2, &h2)) {
                my_inv.r2_have[L] |= (uint8_t)(1u << s);
                my_inv.r2_stored[L][s] = (uint16_t)((r2_want_per_l > 0) ? h2.n_stored : 0);
            } else if (my_slices_mask & (1u << s)) { my_inv.r2_need[L] |= (uint8_t)(1u << s); all_r2_ok = 0; }
        }
        if (all_x3_ok) st.x3_layers_hit++;
        if (all_mx_ok) st.mx4_layers_hit++;
        if (all_r1_ok) st.r1_layers_hit++;
        if (all_r2_ok) st.r2_layers_hit++;
    }

    // Discover any local un-sliced sources
    static const char* const orig_subs[] = {"original/Kimi-K3.1-Pro", "original", "Kimi-K3.1-Pro"};
    static const char* const ne5_subs[]  = {"ne-exl3-v3", "ne-exl3", "neq_all"};
    static const char* const x3_subs[]   = {"exl3-3-v3", "exl3-3-v3/experts", "experts"};
    static const char* const x2_subs[]   = {"exl3-2-v3", "exl3-2-v3/experts", "exl3-2", "experts"};
    static const char* const x1_subs[]   = {"exl3-1-v3", "exl3-1-v3/experts", "exl3-1", "experts"};
    const char* const* xb_subs = (base_bits == 1) ? x1_subs : ((base_bits == 2) ? x2_subs : x3_subs);
    const int n_xb_subs = (base_bits <= 2) ? 4 : 3;
    std::string my_orig_dir, my_ne5_dir;
    {
        std::string p = find_source_file(src_roots, "model.safetensors.index.json", orig_subs, 3);
        if (!p.empty()) { my_orig_dir = p.substr(0, p.rfind('/')); my_inv.has_orig_src = 1; }
        std::string q = find_source_file(src_roots, "ne-exl3-K5-L00.safetensors", ne5_subs, 3);
        if (!q.empty()) { my_ne5_dir = q.substr(0, q.rfind('/')); my_inv.has_ne5_src = 1; }
        for (int L = 1; L <= nL; L++) {
            for (int r = 0; r < 8; r++) {
                char fn[64]; snprintf(fn, sizeof(fn), "experts-L%02d.rank%d.safetensors", L, r);
                if (!find_source_file(src_roots, fn, xb_subs, n_xb_subs).empty()) my_inv.x3_src_owner[L][r] = 1;
                if (r1_want_per_l > 0) {
                    std::string r1fp = find_arq_source_file(src_roots, base_bits, 1, L, r);
                    if (!r1fp.empty()) my_inv.r1_src_owner[L][r] = std::max<uint8_t>(1, count_arq_source_experts(r1fp, L, nE, 1));
                }
                if (r2_want_per_l > 0) {
                    std::string r2fp = find_arq_source_file(src_roots, base_bits, 2, L, r);
                    if (!r2fp.empty()) my_inv.r2_src_owner[L][r] = std::max<uint8_t>(1, count_arq_source_experts(r2fp, L, nE, 2));
                }
            }
        }
    }

    cudaStream_t stream = 0;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return -1;

    const size_t bounce_cap = 64u << 20; // 64 MiB mapped RoCE bounce buffer
    void *h_bounce = nullptr, *d_bounce = nullptr;
    if (cudaHostAlloc(&h_bounce, bounce_cap + 65536u, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_bounce, h_bounce, 0) != cudaSuccess) {
        if (h_bounce) cudaFreeHost(h_bounce);
        cudaStreamDestroy(stream);
        return -1;
    }

    std::vector<rank_inv> all_inv((size_t)world);
    if (s8_nccl_allgather_bytes(comm, &my_inv, all_inv.data(), sizeof(rank_inv),
                                (uint8_t*)h_bounce + bounce_cap, (uint8_t*)d_bounce + bounce_cap, stream) != 0) {
        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
    }

    // Reconcile partial ARQ caches (e.g. 72/layer -> 896/layer upgrade!) against global un-sliced source expert counts
    for (int L = 1; L <= nL; L++) {
        int src_r1_tot = 0, src_r2_tot = 0, r1_all_shards = 1, r2_all_shards = 1;
        const int n_sh = std::min(8, nE);
        for (int rs = 0; rs < n_sh; rs++) {
            int mx1 = 0, mx2 = 0;
            for (int r = 0; r < world; r++) {
                mx1 = std::max(mx1, (int)all_inv[(size_t)r].r1_src_owner[L][rs]);
                mx2 = std::max(mx2, (int)all_inv[(size_t)r].r2_src_owner[L][rs]);
            }
            if (mx1 == 0) r1_all_shards = 0;
            if (mx2 == 0) r2_all_shards = 0;
            src_r1_tot += mx1;
            src_r2_tot += mx2;
        }
        if (r1_want_per_l > 0 && r1_all_shards && src_r1_tot > 0) {
            const int target1 = std::min(r1_want_per_l, src_r1_tot);
            for (int r = 0; r < world; r++) {
                const uint8_t r_mask = (uint8_t)(((1u << sp_rank) - 1u) << (r * sp_rank));
                int lost = 0;
                for (int s = 0; s < 8; s++) {
                    if ((all_inv[(size_t)r].r1_have[L] & (1u << s)) && (int)all_inv[(size_t)r].r1_stored[L][s] < target1) {
                        all_inv[(size_t)r].r1_have[L] &= (uint8_t)~(1u << s);
                        if (r_mask & (1u << s)) { all_inv[(size_t)r].r1_need[L] |= (uint8_t)(1u << s); lost = 1; }
                    }
                }
                if (r == rank && lost && st.r1_layers_hit > 0) st.r1_layers_hit--;
            }
        }
        if (r2_want_per_l > 0 && r2_all_shards && src_r2_tot > 0) {
            const int target2 = std::min(r2_want_per_l, src_r2_tot);
            for (int r = 0; r < world; r++) {
                const uint8_t r_mask = (uint8_t)(((1u << sp_rank) - 1u) << (r * sp_rank));
                int lost = 0;
                for (int s = 0; s < 8; s++) {
                    if ((all_inv[(size_t)r].r2_have[L] & (1u << s)) && (int)all_inv[(size_t)r].r2_stored[L][s] < target2) {
                        all_inv[(size_t)r].r2_have[L] &= (uint8_t)~(1u << s);
                        if (r_mask & (1u << s)) { all_inv[(size_t)r].r2_need[L] |= (uint8_t)(1u << s); lost = 1; }
                    }
                }
                if (r == rank && lost && st.r2_layers_hit > 0) st.r2_layers_hit--;
            }
        }
    }

    int any_global_need = 0;
    for (int r = 0; r < world; r++) {
        if (all_inv[(size_t)r].ne_need_mask) any_global_need = 1;
        for (int L = 1; L <= nL; L++)
            if (all_inv[(size_t)r].x3_need[L] || all_inv[(size_t)r].mx4_need[L] ||
                all_inv[(size_t)r].r1_need[L] || all_inv[(size_t)r].r2_need[L])
                any_global_need = 1;
    }

    if (!any_global_need) {
        if (rank == 0) {
            fprintf(stderr, "[s8] cache hit 100%% across %d rank(s) (ne=ok, %s=%d/%d, mx4=%d/%d, r1=%d/%d, r2=%d/%d): 0 B distributed, 0 B written (O_RDONLY)\n",
                    world, xb_sub, st.x3_layers_hit, nL, st.mx4_layers_hit, nL, st.r1_layers_hit, nL, st.r2_layers_hit, nL);
        }
        if (stats_out) *stats_out = st;
        cudaFreeHost(h_bounce);
        cudaStreamDestroy(stream);
        return 0;
    }

    double t_boot = s8_now_s();

    // -----------------------------------------------------------------------
    // STEP 2: Non-Expert Slice-8 (Source Slice if needed)
    // -----------------------------------------------------------------------
    uint8_t global_ne_need = 0;
    for (int r = 0; r < world; r++) global_ne_need |= all_inv[(size_t)r].ne_need_mask;
    if (global_ne_need) {
        int orig_src_rank = -1, ne5_src_rank = -1;
        for (int r = 0; r < world; r++) {
            if (orig_src_rank < 0 && all_inv[(size_t)r].has_orig_src) orig_src_rank = r;
            if (ne5_src_rank < 0 && all_inv[(size_t)r].has_ne5_src) ne5_src_rank = r;
        }
        if (orig_src_rank < 0 || ne5_src_rank < 0) {
            if (rank == 0) fprintf(stderr, "[s8] ERROR: Non-Expert slices missing and un-sliced sources incomplete across ranks (orig_rank=%d, ne5_rank=%d)!\n",
                                   orig_src_rank, ne5_src_rank);
            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
        }
        if (s8_distribute_ne_from_source(comm, orig_src_rank, ne5_src_rank, cache_dir, my_orig_dir, my_ne5_dir,
                                         my_inv.ne_need_mask, long_ctx, h_bounce, d_bounce, bounce_cap, stream, &st) != 0) {
            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
        }
    }

    // -----------------------------------------------------------------------
    // STEP 3: EXL3-{2,3} Slice-8 — First P2P from peer caches, then Parallel 8-Layer Window Source Slice!
    // -----------------------------------------------------------------------
    auto verify_xb_rec = [&](const void* rec, int L, int e, int s) -> int {
        return (base_bits == 1) ? s8_verify_x1_record(rec, L, e, s)
             : ((base_bits == 2) ? s8_verify_x2_record(rec, L, e, s) : s8_verify_x3_record(rec, L, e, s));
    };
    for (int L = 1; L <= nL; L++) {
        // 3A) P2P completion for any slice s that ALREADY exists on another rank!
        for (int s = 0; s < 8; s++) {
            int peer_have = -1;
            for (int r = 0; r < world; r++) if (all_inv[(size_t)r].x3_have[L] & (1u << s)) { peer_have = r; break; }
            if (peer_have < 0) continue;

            for (int dst_r = 0; dst_r < world; dst_r++) {
                if (!(all_inv[(size_t)dst_r].x3_need[L] & (1u << s))) continue;
                const size_t fsz = (size_t)nE * xb_rec_b + sizeof(s8_x3_file_ftr);
                std::vector<uint8_t> buf;
                if (rank == peer_have) {
                    buf.resize(fsz);
                    char sp[1024]; snprintf(sp, sizeof(sp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
                    int fd = open(sp, O_RDONLY);
                    if (fd < 0 || pread_full(fd, buf.data(), fsz, 0) != 0) { if (fd >= 0) close(fd); return -1; }
                    close(fd);
                } else if (rank == dst_r) {
                    buf.resize(fsz);
                }
                if (s8_nccl_p2p_bytes_coll(comm, peer_have, dst_r,
                                           rank == peer_have ? buf.data() : nullptr,
                                           rank == dst_r ? buf.data() : nullptr,
                                           fsz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
                if (rank == dst_r) {
                    for (int e = 0; e < nE; e++) {
                        if (verify_xb_rec(buf.data() + (size_t)e * xb_rec_b, L, e, s) != 0) {
                            fprintf(stderr, "[s8] rank %d P2P EXL3-%d record verification FAILED L%02d e%d s%d\n", rank, base_bits, L, e, s);
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                    }
                    char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
                    if (write_atomic_file(dp, buf.data(), fsz, &st.disk_written) != 0) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    st.p2p_bytes += fsz;
                }
                all_inv[(size_t)dst_r].x3_need[L] &= (uint8_t)~(1u << s);
                all_inv[(size_t)dst_r].x3_have[L] |= (uint8_t)(1u << s);
            }
        }
    }

    // 3B) Parallel 8-Layer Window Source Slicing across ALL nodes simultaneously!
    const int n_rsrc = std::min(8, nE);
    for (int L_win = 1; L_win <= nL; L_win += 8) {
        const int L_end = std::min(nL, L_win + 7);
        int win_any = 0;
        int owner_tab[8][8];
        for (int wi = 0; wi < 8; wi++) for (int rs = 0; rs < 8; rs++) owner_tab[wi][rs] = -1;

        for (int L = L_win; L <= L_end; L++) {
            uint8_t rem_mask = 0;
            for (int r = 0; r < world; r++) rem_mask |= all_inv[(size_t)r].x3_need[L];
            if (!rem_mask) continue;
            win_any = 1;
            const int wi = L - L_win;
            for (int rs = 0; rs < n_rsrc; rs++) {
                int owner = -1;
                for (int step = 0; step < world; step++) {
                    int cand = (rs + L + step) % world;
                    if (all_inv[(size_t)cand].x3_src_owner[L][rs]) { owner = cand; break; }
                }
                if (owner < 0) {
                    if (rank == 0) fprintf(stderr, "[s8] ERROR: missing un-sliced EXL3-%d experts-L%02d.rank%d.safetensors across all ranks!\n", base_bits, L, rs);
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
                owner_tab[wi][rs] = owner;
            }
        }
        if (!win_any) continue;

        // Phase 3B-1: Every rank slices its locally-owned (L, rs) files CONCURRENTLY across all 8 nodes!
        std::vector<uint8_t> pre_sliced[8][8][8]; // [wi][rs][s]
        int local_err = 0;
        for (int L = L_win; L <= L_end && !local_err; L++) {
            const int wi = L - L_win;
            for (int rs = 0; rs < n_rsrc && !local_err; rs++) {
                if (owner_tab[wi][rs] != rank) continue;
                std::vector<int> exp_list;
                for (int e = rs; e < nE; e += 8) exp_list.push_back(e);
                if (exp_list.empty()) continue;
                const size_t chunk_sz = exp_list.size() * xb_rec_b;

                char fn[64]; snprintf(fn, sizeof(fn), "experts-L%02d.rank%d.safetensors", L, rs);
                std::string fp = find_source_file(src_roots, fn, xb_subs, n_xb_subs);
                st_file sf;
                struct stat fst;
                if (fp.empty() || stat(fp.c_str(), &fst) != 0 || st_open(fp.c_str(), &sf) != 0) {
                    local_err = 1; break;
                }
                std::vector<uint8_t> fblob((size_t)fst.st_size);
                int fd = open(fp.c_str(), O_RDONLY);
                if (fd < 0 || pread_full(fd, fblob.data(), fblob.size(), 0) != 0) local_err = 1;
                if (fd >= 0) close(fd);
                if (local_err) break;

                for (int s = 0; s < 8; s++) pre_sliced[wi][rs][s].resize(chunk_sz);
                x3_slice_ctx ctx;
                ctx.L = L; ctx.r_src = rs; ctx.n_exp_limit = nE; ctx.base_bits = base_bits;
                ctx.sf = &sf; ctx.file_blob = fblob.data();
                for (int s = 0; s < 8; s++) ctx.slice_bufs[s] = pre_sliced[wi][rs][s].data();
                ctx.exp_list = &exp_list;
                ctx.next_idx.store(0); ctx.err.store(0);
                const int nth = 12;
                pthread_t ths[nth];
                for (int t = 0; t < nth; t++) pthread_create(&ths[t], nullptr, x3_slice_worker, &ctx);
                for (int t = 0; t < nth; t++) pthread_join(ths[t], nullptr);
                if (ctx.err.load()) local_err = 1;
            }
        }

        // Check global error across window (via NCCL so asymmetric node work never trips k31_roce 30s timeout!)
        if (world > 1) {
            int all_errs[16]; memset(all_errs, 0, sizeof(all_errs));
            if (s8_nccl_allgather_bytes(comm, &local_err, all_errs, 4, h_bounce, d_bounce, stream) != 0) {
                cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
            }
            for (int r = 0; r < world; r++) if (all_errs[r]) local_err = 1;
        }
        if (local_err) {
            if (rank == 0) fprintf(stderr, "[s8] ERROR slicing/verifying EXL3-%d window L%02d..L%02d\n", base_bits, L_win, L_end);
            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
        }

        // Phase 3B-2: Fast 200GbE RoCE scatter + parallel 8-NVMe write for each layer in window
        for (int L = L_win; L <= L_end; L++) {
            const int wi = L - L_win;
            if (owner_tab[wi][0] < 0) continue;

            std::vector<uint8_t> my_layer_buf[8];
            for (int s = 0; s < 8; s++) {
                if (all_inv[(size_t)rank].x3_need[L] & (1u << s))
                    my_layer_buf[s].resize((size_t)nE * xb_rec_b + sizeof(s8_x3_file_ftr), 0);
            }

            std::vector<uint8_t> recv_chunk;
            for (int rs = 0; rs < n_rsrc; rs++) {
                std::vector<int> exp_list;
                for (int e = rs; e < nE; e += 8) exp_list.push_back(e);
                if (exp_list.empty()) continue;
                const int owner = owner_tab[wi][rs];
                const size_t chunk_sz = exp_list.size() * xb_rec_b;

                for (int s = 0; s < 8; s++) {
                    for (int dst_r = 0; dst_r < world; dst_r++) {
                        if (!(all_inv[(size_t)dst_r].x3_need[L] & (1u << s))) continue;
                        if (rank == dst_r && dst_r != owner) recv_chunk.resize(chunk_sz);
                        if (s8_nccl_p2p_bytes_coll(comm, owner, dst_r,
                                                   rank == owner ? pre_sliced[wi][rs][s].data() : nullptr,
                                                   rank == dst_r ? (dst_r == owner ? pre_sliced[wi][rs][s].data() : recv_chunk.data()) : nullptr,
                                                   chunk_sz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        if (rank == dst_r) {
                            const uint8_t* src_p = (dst_r == owner) ? pre_sliced[wi][rs][s].data() : recv_chunk.data();
                            for (size_t i = 0; i < exp_list.size(); i++) {
                                const int e = exp_list[i];
                                const uint8_t* rec = src_p + i * xb_rec_b;
                                if (verify_xb_rec(rec, L, e, s) != 0) {
                                    fprintf(stderr, "[s8] rank %d post-RoCE EXL3-%d CRC mismatch L%02d e%d s%d\n", rank, base_bits, L, e, s);
                                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                                }
                                memcpy(my_layer_buf[s].data() + (size_t)e * xb_rec_b, rec, xb_rec_b);
                            }
                            st.sliced_bytes += chunk_sz;
                        }
                    }
                    if (rank == owner) { std::vector<uint8_t>().swap(pre_sliced[wi][rs][s]); }
                }
            }

            // All 8 ranks verify & write their s<s>/{x2,x3}/L{L:02d}.s8 to local NVMes in parallel!
            for (int s = 0; s < 8; s++) {
                if (!(all_inv[(size_t)rank].x3_need[L] & (1u << s))) continue;
                uint64_t xor_crc = 0;
                for (int e = 0; e < nE; e++) {
                    const uint8_t* rec = my_layer_buf[s].data() + (size_t)e * xb_rec_b;
                    const s8_rec_tail* tl = (const s8_rec_tail*)(rec + xb_pay_b);
                    xor_crc ^= s8_rotl64(tl->crc64, e & 63);
                }
                s8_x3_file_ftr* ftr = (s8_x3_file_ftr*)(my_layer_buf[s].data() + (size_t)nE * xb_rec_b);
                memset(ftr, 0, sizeof(*ftr));
                memcpy(ftr->magic, "K31S8FT\0", 8);
                ftr->layer = (uint32_t)L;
                ftr->slice = (uint32_t)s;
                ftr->n_experts = (uint32_t)nE;
                ftr->xor_crc64 = xor_crc;
                ftr->ftr_crc64 = s8_crc64(ftr, 32);

                char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
                if (write_atomic_file(dp, my_layer_buf[s].data(), my_layer_buf[s].size(), &st.disk_written) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
            }
            if (rank == 0 && (L == 1 || L % 8 == 0 || L == nL)) {
                fprintf(stderr, "[s8] EXL3-%d Slice-8 distributed & verified L%02d/%02d (%.1f s)\n", base_bits, L, nL, s8_now_s() - t_boot);
            }
        }
    }

    // -----------------------------------------------------------------------
    // STEP 4: MXFP4 Selected Experts Slice-8 — P2P first, then Source pread+pack!
    // -----------------------------------------------------------------------
    int any_mx_need = 0;
    for (int r = 0; r < world; r++)
        for (int L = 1; L <= nL; L++) if (all_inv[(size_t)r].mx4_need[L]) any_mx_need = 1;

    if (any_mx_need) {
        int mx_owner = -1;
        for (int r = 0; r < world; r++) if (all_inv[(size_t)r].has_orig_src) { mx_owner = r; break; }

        // Parse original/model.safetensors.index.json once on mx_owner
        std::unordered_map<std::string, std::string> orig_wmap;
        std::unordered_map<std::string, st_file> orig_hdr_cache;
        int mx_err = 0;
        if (rank == mx_owner) {
            std::string idx_p = my_orig_dir + "/model.safetensors.index.json";
            std::string txt;
            FILE* f = fopen(idx_p.c_str(), "rb");
            if (!f) mx_err = 1;
            else {
                fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
                txt.resize((size_t)sz);
                if (fread(&txt[0], 1, (size_t)sz, f) != (size_t)sz) mx_err = 1;
                fclose(f);
            }
            jnode jr;
            if (!mx_err && json_parse(txt.data(), txt.size(), &jr) == 0) {
                if (const jnode* wm = json_get(&jr, "weight_map")) {
                    for (auto& kv : wm->obj) orig_wmap[kv.first] = kv.second.str;
                } else mx_err = 1;
            } else mx_err = 1;
        }

        for (int L = 1; L <= nL; L++) {
            const uint8_t* want_L = mx4_want.data() + (size_t)L * K31_E;

            // 4A) P2P completion for any slice s where a peer already satisfies want_L!
            for (int s = 0; s < 8; s++) {
                int peer_have = -1;
                for (int r = 0; r < world; r++) if (all_inv[(size_t)r].mx4_have[L] & (1u << s)) { peer_have = r; break; }
                if (peer_have < 0) continue;
                for (int dst_r = 0; dst_r < world; dst_r++) {
                    if (!(all_inv[(size_t)dst_r].mx4_need[L] & (1u << s))) continue;
                    std::vector<uint8_t> fbuf;
                    uint64_t fsz = 0;
                    if (rank == peer_have) {
                        char sp[1024]; snprintf(sp, sizeof(sp), "%s/s%d/mx4/L%02d.s8", cache_dir.c_str(), s, L);
                        struct stat fst;
                        if (stat(sp, &fst) == 0 && fst.st_size >= (off_t)sizeof(s8_mx4_file_hdr)) {
                            fsz = (uint64_t)fst.st_size;
                            fbuf.resize((size_t)fsz);
                            int fd = open(sp, O_RDONLY);
                            if (fd < 0 || pread_full(fd, fbuf.data(), (size_t)fsz, 0) != 0) fsz = 0;
                            if (fd >= 0) close(fd);
                        }
                    }
                    if (s8_nccl_p2p_bytes_coll(comm, peer_have, dst_r, &fsz, &fsz, 8, h_bounce, d_bounce, bounce_cap, stream) != 0 || !fsz) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    if (rank == dst_r && dst_r != peer_have) fbuf.resize((size_t)fsz);
                    if (s8_nccl_p2p_bytes_coll(comm, peer_have, dst_r,
                                               rank == peer_have ? fbuf.data() : nullptr,
                                               rank == dst_r ? fbuf.data() : nullptr,
                                               (size_t)fsz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    if (rank == dst_r) {
                        const s8_mx4_file_hdr* hh = (const s8_mx4_file_hdr*)fbuf.data();
                        if (s8_mx4_hdr_compute_crc(*hh) != hh->hdr_crc64) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        for (int e = 0; e < nE; e++) {
                            if (hh->slot_of_exp[e] >= 0) {
                                const uint8_t* rec = fbuf.data() + sizeof(s8_mx4_file_hdr) + (size_t)hh->slot_of_exp[e] * K31_S8_MX4_RECORD_B;
                                if (s8_verify_mx4_record(rec, L, e, s) != 0) {
                                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                                }
                            }
                        }
                        char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/mx4/L%02d.s8", cache_dir.c_str(), s, L);
                        if (write_atomic_file(dp, fbuf.data(), fbuf.size(), &st.disk_written) != 0) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        st.p2p_bytes += fsz;
                    }
                    all_inv[(size_t)dst_r].mx4_need[L] &= (uint8_t)~(1u << s);
                    all_inv[(size_t)dst_r].mx4_have[L] |= (uint8_t)(1u << s);
                }
            }

            uint8_t rem_mx = 0;
            for (int r = 0; r < world; r++) rem_mx |= all_inv[(size_t)r].mx4_need[L];
            if (!rem_mx) continue;
            if (mx_owner < 0 || mx_err) {
                if (rank == 0) fprintf(stderr, "[s8] ERROR: MXFP4 slices needed for L%02d but no rank holds un-sliced original!\n", L);
                cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
            }

            std::vector<int> want_exps;
            for (int e = 0; e < nE; e++) if (want_L[e]) want_exps.push_back(e);

            // Load any already-cached records on destination ranks so incremental expansion never re-writes unnecessarily
            s8_mx4_file_hdr my_hdr[8];
            std::vector<uint8_t> my_mx_recs[8];
            for (int s = 0; s < 8; s++) {
                if (!(all_inv[(size_t)rank].mx4_need[L] & (1u << s))) continue;
                memset(&my_hdr[s], 0, sizeof(s8_mx4_file_hdr));
                memcpy(my_hdr[s].magic, "K31MXDR\0", 8);
                my_hdr[s].layer = (uint32_t)L;
                my_hdr[s].slice = (uint32_t)s;
                my_hdr[s].n_experts = (uint32_t)K31_E;
                for (int e = 0; e < K31_E; e++) my_hdr[s].slot_of_exp[e] = -1;

                char mp[1024]; snprintf(mp, sizeof(mp), "%s/s%d/mx4/L%02d.s8", cache_dir.c_str(), s, L);
                uint8_t zero_want[K31_E]; memset(zero_want, 0, sizeof(zero_want));
                s8_mx4_file_hdr old_h;
                if (s8_check_mx4_file_ready(mp, L, s, zero_want, &old_h) && old_h.n_stored > 0) {
                    int fd = open(mp, O_RDONLY);
                    if (fd >= 0) {
                        my_mx_recs[s].resize((size_t)old_h.n_stored * K31_S8_MX4_RECORD_B);
                        if (pread_full(fd, my_mx_recs[s].data(), my_mx_recs[s].size(), sizeof(s8_mx4_file_hdr)) == 0) {
                            my_hdr[s] = old_h;
                        } else {
                            my_mx_recs[s].clear();
                        }
                        close(fd);
                    }
                }
            }

            const size_t n_want = want_exps.size();
            std::vector<uint8_t> sliced_mx[8];
            int l_err = 0;
            if (rank == mx_owner && n_want > 0) {
                for (int s = 0; s < 8; s++) sliced_mx[s].resize(n_want * K31_S8_MX4_RECORD_B);
                std::unordered_map<std::string, int> open_fds;
                struct mx_tloc { int fd; int64_t off; size_t nb; };
                std::vector<mx_tloc> tlocs(n_want * 6, {-1, 0, 0});
                const size_t wp_b = (size_t)K31_I * (K31_D / 2); // 5,505,024 B
                const size_t sc_b = (size_t)K31_I * (K31_D / 32); //  344,064 B
                static const char* const mx_tname[6] = {
                    "w1.weight_packed", "w1.weight_scale",
                    "w2.weight_packed", "w2.weight_scale",
                    "w3.weight_packed", "w3.weight_scale"
                };

                for (size_t i = 0; i < n_want && !l_err; i++) {
                    char pfx[160];
                    snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", L, want_exps[i]);
                    for (int q = 0; q < 6; q++) {
                        std::string key = std::string(pfx) + mx_tname[q];
                        const size_t expect_b = (q & 1) ? sc_b : wp_b;
                        auto wit = orig_wmap.find(key);
                        if (wit == orig_wmap.end()) { l_err = 1; break; }
                        const std::string& fn = wit->second;
                        auto hit = orig_hdr_cache.find(fn);
                        if (hit == orig_hdr_cache.end()) {
                            st_file sf;
                            std::string fp = my_orig_dir + "/" + fn;
                            if (st_open(fp.c_str(), &sf) != 0) { l_err = 1; break; }
                            hit = orig_hdr_cache.emplace(fn, std::move(sf)).first;
                        }
                        auto tit = hit->second.tensors.find(key);
                        if (tit == hit->second.tensors.end()) { l_err = 1; break; }
                        const size_t nb = (size_t)(tit->second.end - tit->second.begin);
                        if (nb != expect_b) { l_err = 1; break; }
                        int fd = -1;
                        auto fit = open_fds.find(fn);
                        if (fit != open_fds.end()) fd = fit->second;
                        else {
                            std::string fp = my_orig_dir + "/" + fn;
                            fd = open(fp.c_str(), O_RDONLY);
                            if (fd < 0) { l_err = 1; break; }
                            open_fds[fn] = fd;
                        }
                        tlocs[i * 6 + (size_t)q] = {fd, hit->second.data_base + tit->second.begin, nb};
                    }
                }

                if (!l_err) {
                    struct mx_par_ctx {
                        int L;
                        size_t n_want, wp_b, sc_b;
                        const std::vector<int>* want_exps;
                        const mx_tloc* tlocs;
                        uint8_t* out_s[8];
                        std::atomic<size_t> next_i;
                        std::atomic<int> err;
                    } mctx;
                    mctx.L = L; mctx.n_want = n_want; mctx.wp_b = wp_b; mctx.sc_b = sc_b;
                    mctx.want_exps = &want_exps; mctx.tlocs = tlocs.data();
                    for (int s = 0; s < 8; s++) mctx.out_s[s] = sliced_mx[s].data();
                    mctx.next_i.store(0); mctx.err.store(0);

                    auto worker_fn = [](void* arg) -> void* {
                        s8_worker_use_all_cores();
                        mx_par_ctx* C = (mx_par_ctx*)arg;
                        std::vector<uint8_t> bufs[6] = {
                            std::vector<uint8_t>(C->wp_b), std::vector<uint8_t>(C->sc_b),
                            std::vector<uint8_t>(C->wp_b), std::vector<uint8_t>(C->sc_b),
                            std::vector<uint8_t>(C->wp_b), std::vector<uint8_t>(C->sc_b)
                        };
                        std::vector<uint8_t> tmp8(8u * K31_S8_MX4_RECORD_B);
                        for (;;) {
                            size_t i = C->next_i.fetch_add(1);
                            if (i >= C->n_want || C->err.load()) break;
                            int bad = 0;
                            for (int q = 0; q < 6; q++) {
                                const mx_tloc& lc = C->tlocs[i * 6 + (size_t)q];
                                if (pread_full(lc.fd, bufs[q].data(), lc.nb, lc.off) != 0) { bad = 1; break; }
                            }
                            if (!bad && s8_slice_mx4_expert(C->L, (*C->want_exps)[i],
                                                            bufs[0].data(), bufs[1].data(),
                                                            bufs[2].data(), bufs[3].data(),
                                                            bufs[4].data(), bufs[5].data(),
                                                            tmp8.data(), /*verify_roundtrip=*/1) != 0) {
                                bad = 1;
                            }
                            if (bad) { C->err.store(1); break; }
                            for (int s = 0; s < 8; s++) {
                                memcpy(C->out_s[s] + i * K31_S8_MX4_RECORD_B,
                                       tmp8.data() + (size_t)s * K31_S8_MX4_RECORD_B, K31_S8_MX4_RECORD_B);
                            }
                        }
                        return nullptr;
                    };
                    const int nth = (int)std::min<size_t>(12, n_want);
                    std::vector<pthread_t> ths((size_t)nth);
                    for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, +worker_fn, &mctx);
                    for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
                    if (mctx.err.load()) l_err = 1;
                }
                for (auto& kv : open_fds) close(kv.second);
            }
            if (s8_nccl_bcast_bytes(comm, mx_owner, &l_err, sizeof(l_err), h_bounce, d_bounce, bounce_cap, stream) != 0 || l_err) {
                if (rank == 0) fprintf(stderr, "[s8] ERROR slicing/verifying MXFP4 layer L%02d\n", L);
                cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
            }

            if (n_want > 0) {
                const size_t chunk_sz = n_want * K31_S8_MX4_RECORD_B;
                std::vector<uint8_t> recv_mx;
                for (int s = 0; s < 8; s++) {
                    for (int dst_r = 0; dst_r < world; dst_r++) {
                        if (!(all_inv[(size_t)dst_r].mx4_need[L] & (1u << s))) continue;
                        if (rank == dst_r && dst_r != mx_owner) recv_mx.resize(chunk_sz);
                        if (s8_nccl_p2p_bytes_coll(comm, mx_owner, dst_r,
                                                   rank == mx_owner ? sliced_mx[s].data() : nullptr,
                                                   rank == dst_r ? (dst_r == mx_owner ? sliced_mx[s].data() : recv_mx.data()) : nullptr,
                                                   chunk_sz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        if (rank == dst_r) {
                            const uint8_t* src_p = (dst_r == mx_owner) ? sliced_mx[s].data() : recv_mx.data();
                            for (size_t i = 0; i < n_want; i++) {
                                const int e = want_exps[i];
                                const uint8_t* rec = src_p + i * K31_S8_MX4_RECORD_B;
                                if (s8_verify_mx4_record(rec, L, e, s) != 0) {
                                    fprintf(stderr, "[s8] rank %d post-RoCE MXFP4 CRC mismatch L%02d e%d s%d\n", rank, L, e, s);
                                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                                }
                                if (my_hdr[s].slot_of_exp[e] < 0) {
                                    int32_t slot = (int32_t)my_hdr[s].n_stored++;
                                    my_hdr[s].slot_of_exp[e] = slot;
                                    my_mx_recs[s].insert(my_mx_recs[s].end(), rec, rec + K31_S8_MX4_RECORD_B);
                                }
                            }
                            st.sliced_bytes += chunk_sz;
                        }
                    }
                }
            }

            // Write verified s<s>/mx4/L{L:02d}.s8
            for (int s = 0; s < 8; s++) {
                if (!(all_inv[(size_t)rank].mx4_need[L] & (1u << s))) continue;
                my_hdr[s].hdr_crc64 = s8_mx4_hdr_compute_crc(my_hdr[s]);
                std::vector<uint8_t> out_file(sizeof(s8_mx4_file_hdr) + my_mx_recs[s].size());
                memcpy(out_file.data(), &my_hdr[s], sizeof(s8_mx4_file_hdr));
                if (!my_mx_recs[s].empty())
                    memcpy(out_file.data() + sizeof(s8_mx4_file_hdr), my_mx_recs[s].data(), my_mx_recs[s].size());
                char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/mx4/L%02d.s8", cache_dir.c_str(), s, L);
                if (write_atomic_file(dp, out_file.data(), out_file.size(), &st.disk_written) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
            }
            if (rank == 0 && (L == 1 || L % 10 == 0 || L == nL)) {
                fprintf(stderr, "[s8] MXFP4 Slice-8 (%zu experts/L) distributed & verified L%02d/%02d (%.1f s)\n",
                        n_want, L, nL, s8_now_s() - t_boot);
            }
        }
    }

    // -----------------------------------------------------------------------
    // STEP 5: 1-bit ARQ & 2-bit ARQ Direct R2 Selected Experts Slice-8 — P2P first, then Source slice+verify+scatter!
    // -----------------------------------------------------------------------
    for (int res_k = 1; res_k <= 2; res_k++) {
        const int want_per_l = (res_k == 2) ? r2_want_per_l : r1_want_per_l;
        if (want_per_l <= 0) continue;
        int any_arq_need = 0;
        for (int r = 0; r < world; r++)
            for (int L = 1; L <= nL; L++)
                if (res_k == 2 ? all_inv[(size_t)r].r2_need[L] : all_inv[(size_t)r].r1_need[L]) any_arq_need = 1;
        if (!any_arq_need) continue;

        const char* sub_name  = (res_k == 2) ? "r2" : r1_sub;
        const char* hdr_magic = (res_k == 2) ? "K31R2DR\0" : "K31R1DR\0";
        const char* src_fmt   = (res_k == 2) ? "experts-r2-L%02d.rank%d.safetensors"
                                             : ((base_bits == 2) ? "experts-k2r1-L%02d.rank%d.safetensors" : "experts-d1-L%02d.rank%d.safetensors");
        const size_t rec_b       = (res_k == 2) ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
        const size_t whole_dat_b = 8u * ((res_k == 2) ? K31_S8_R2_DAT_B : K31_S8_R1_D1_B);
        const size_t whole_sc_b  = 8u * ((res_k == 2) ? K31_S8_R2_SC_B  : K31_S8_R1_D1S_B);
        static const char* const r1_tname[6] = {"w1.d1", "w1.d1s", "w2.d1", "w2.d1s", "w3.d1", "w3.d1s"};
        static const char* const r2_tname[6] = {"w1.r2", "w1.r2s", "w2.r2", "w2.r2s", "w3.r2", "w3.r2s"};
        const char* const* tname = (res_k == 2) ? r2_tname : r1_tname;
        auto need_ref = [&](int r, int L) -> uint8_t& { return (res_k == 2) ? all_inv[(size_t)r].r2_need[L] : all_inv[(size_t)r].r1_need[L]; };
        auto have_ref = [&](int r, int L) -> uint8_t& { return (res_k == 2) ? all_inv[(size_t)r].r2_have[L] : all_inv[(size_t)r].r1_have[L]; };
        auto src_own  = [&](int r, int L, int rs) -> uint8_t { return (res_k == 2) ? all_inv[(size_t)r].r2_src_owner[L][rs] : all_inv[(size_t)r].r1_src_owner[L][rs]; };
        auto verify_rec = [&](const void* rec, int L, int e, int s) -> int {
            return (res_k == 2) ? s8_verify_r2_record(rec, L, e, s) : s8_verify_r1_record(rec, L, e, s);
        };

        for (int L = 1; L <= nL; L++) {
            // 5A) P2P completion for any slice s where a peer already satisfies want_per_l!
            for (int s = 0; s < 8; s++) {
                int peer_have = -1;
                for (int r = 0; r < world; r++) if (have_ref(r, L) & (1u << s)) { peer_have = r; break; }
                if (peer_have < 0) continue;
                for (int dst_r = 0; dst_r < world; dst_r++) {
                    if (!(need_ref(dst_r, L) & (1u << s))) continue;
                    std::vector<uint8_t> fbuf;
                    uint64_t fsz = 0;
                    if (rank == peer_have) {
                        char sp[1024]; snprintf(sp, sizeof(sp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                        struct stat fst;
                        if (stat(sp, &fst) == 0 && fst.st_size >= (off_t)sizeof(s8_mx4_file_hdr)) {
                            fsz = (uint64_t)fst.st_size;
                            fbuf.resize((size_t)fsz);
                            int fd = open(sp, O_RDONLY);
                            if (fd < 0 || pread_full(fd, fbuf.data(), (size_t)fsz, 0) != 0) fsz = 0;
                            if (fd >= 0) close(fd);
                        }
                    }
                    if (s8_nccl_p2p_bytes_coll(comm, peer_have, dst_r, &fsz, &fsz, 8, h_bounce, d_bounce, bounce_cap, stream) != 0 || !fsz) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    if (rank == dst_r && dst_r != peer_have) fbuf.resize((size_t)fsz);
                    if (s8_nccl_p2p_bytes_coll(comm, peer_have, dst_r,
                                               rank == peer_have ? fbuf.data() : nullptr,
                                               rank == dst_r ? fbuf.data() : nullptr,
                                               (size_t)fsz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    if (rank == dst_r) {
                        const s8_mx4_file_hdr* hh = (const s8_mx4_file_hdr*)fbuf.data();
                        if (memcmp(hh->magic, hdr_magic, 8) != 0 || s8_mx4_hdr_compute_crc(*hh) != hh->hdr_crc64) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        for (int e = 0; e < nE; e++) {
                            if (hh->slot_of_exp[e] >= 0) {
                                const uint8_t* rec = fbuf.data() + sizeof(s8_mx4_file_hdr) + (size_t)hh->slot_of_exp[e] * rec_b;
                                if (verify_rec(rec, L, e, s) != 0) {
                                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                                }
                            }
                        }
                        char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                        if (write_atomic_file(dp, fbuf.data(), fbuf.size(), &st.disk_written) != 0) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        st.p2p_bytes += fsz;
                    }
                    need_ref(dst_r, L) &= (uint8_t)~(1u << s);
                    have_ref(dst_r, L) |= (uint8_t)(1u << s);
                }
            }

            uint8_t rem_arq = 0;
            for (int r = 0; r < world; r++) rem_arq |= need_ref(r, L);
            if (!rem_arq) continue;

            // 5B) Discover available experts across experts-{d1,r2}-L{L:02d}.rank{0..7}.safetensors
            const int n_shards = std::min(8, nE);
            int owner_rs[8];
            for (int rs = 0; rs < 8; rs++) {
                owner_rs[rs] = -1;
                if (rs >= n_shards) continue;
                for (int r = 0; r < world; r++) {
                    if (src_own(r, L, rs)) {
                        const int rr = ((L - 1 + rs) % world);
                        if (src_own(rr, L, rs)) { owner_rs[rs] = rr; break; }
                        owner_rs[rs] = r;
                        break;
                    }
                }
                if (owner_rs[rs] < 0) {
                    if (rank == 0) {
                        char rfn[64]; snprintf(rfn, sizeof(rfn), src_fmt, L, rs);
                        fprintf(stderr, "[s8] ERROR: %d-bit ARQ source %s not found on any rank!\n", res_k, rfn);
                    }
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
            }

            st_file my_sf[8];
            std::string my_fp[8];
            int8_t exp_rs_map[K31_E];
            memset(exp_rs_map, -1, sizeof(exp_rs_map));
            int hdr_err = 0;

            for (int rs = 0; rs < n_shards; rs++) {
                const int ow = owner_rs[rs];
                uint8_t avail_rs[K31_E];
                memset(avail_rs, 0, sizeof(avail_rs));
                int rs_err = 0;
                if (rank == ow) {
                    my_fp[rs] = find_arq_source_file(src_roots, base_bits, res_k, L, rs);
                    if (my_fp[rs].empty() || st_open(my_fp[rs].c_str(), &my_sf[rs]) != 0) {
                        rs_err = 1;
                    } else {
                        for (int e = 0; e < nE; e++) {
                            char pfx[160];
                            snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", L, e);
                            int ok6 = 1;
                            for (int q = 0; q < 6; q++) {
                                auto tit = my_sf[rs].tensors.find(std::string(pfx) + tname[q]);
                                const size_t expect_b = (q & 1) ? whole_sc_b : whole_dat_b;
                                if (tit == my_sf[rs].tensors.end() || (size_t)(tit->second.end - tit->second.begin) != expect_b) {
                                    ok6 = 0; break;
                                }
                            }
                            if (ok6) avail_rs[e] = 1;
                        }
                    }
                }
                if (world > 1) {
                    if (s8_nccl_bcast_bytes(comm, ow, &rs_err, sizeof(rs_err), h_bounce, d_bounce, bounce_cap, stream) != 0) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    if (!rs_err && s8_nccl_bcast_bytes(comm, ow, avail_rs, sizeof(avail_rs), h_bounce, d_bounce, bounce_cap, stream) != 0) {
                        cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                }
                if (rs_err) { hdr_err = 1; break; }
                for (int e = 0; e < nE; e++) if (avail_rs[e] && exp_rs_map[e] < 0) exp_rs_map[e] = (int8_t)rs;
            }
            if (hdr_err) {
                if (rank == 0) fprintf(stderr, "[s8] ERROR reading %d-bit ARQ safetensors headers for L%02d\n", res_k, L);
                cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
            }

            // Deterministically rank all available experts in layer L by Soft-Pin rank_sc
            std::vector<int> avail_exps;
            for (int e = 0; e < nE; e++) if (exp_rs_map[e] >= 0) avail_exps.push_back(e);
            if (has_sp_rank) {
                const float* sc = sp_rank_sc.data() + (size_t)L * K31_E;
                std::sort(avail_exps.begin(), avail_exps.end(), [&](int a, int b) {
                    return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (a < b);
                });
            }
            const size_t n_take = std::min<size_t>(avail_exps.size(), (size_t)want_per_l);
            std::vector<int> shard_exps[8];
            for (size_t i = 0; i < n_take; i++) {
                const int e = avail_exps[i];
                shard_exps[(int)exp_rs_map[e]].push_back(e);
            }

            // Prepare destination headers & preserve any already-cached records
            s8_mx4_file_hdr my_hdr[8];
            std::vector<uint8_t> my_recs[8];
            for (int s = 0; s < 8; s++) {
                if (!(need_ref(rank, L) & (1u << s))) continue;
                memset(&my_hdr[s], 0, sizeof(s8_mx4_file_hdr));
                memcpy(my_hdr[s].magic, hdr_magic, 8);
                my_hdr[s].layer = (uint32_t)L;
                my_hdr[s].slice = (uint32_t)s;
                my_hdr[s].n_experts = (uint32_t)K31_E;
                for (int e = 0; e < K31_E; e++) {
                    my_hdr[s].slot_of_exp[e] = (e < nE && exp_rs_map[e] < 0) ? -2 : -1;
                }
                char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                s8_mx4_file_hdr old_h;
                if (s8_check_arq_file_ready(rp, L, s, 0, nE, res_k, &old_h) && old_h.n_stored > 0) {
                    int fd = open(rp, O_RDONLY);
                    if (fd >= 0) {
                        my_recs[s].resize((size_t)old_h.n_stored * rec_b);
                        if (pread_full(fd, my_recs[s].data(), my_recs[s].size(), sizeof(s8_mx4_file_hdr)) == 0) {
                            my_hdr[s] = old_h;
                            for (int e = 0; e < nE; e++) {
                                if (exp_rs_map[e] < 0 && my_hdr[s].slot_of_exp[e] < 0) my_hdr[s].slot_of_exp[e] = -2;
                                else if (exp_rs_map[e] >= 0 && my_hdr[s].slot_of_exp[e] == -2) my_hdr[s].slot_of_exp[e] = -1;
                            }
                        } else {
                            my_recs[s].clear();
                        }
                        close(fd);
                    }
                }
            }

            // Slice & scatter shard by shard (parallel multi-threaded slicing + inline round-trip check!)
            for (int rs = 0; rs < n_shards; rs++) {
                const std::vector<int>& exps = shard_exps[rs];
                if (exps.empty()) continue;
                const int ow = owner_rs[rs];
                const size_t nw = exps.size();
                std::vector<uint8_t> sliced_arq[8];
                int rs_err = 0;

                if (rank == ow) {
                    for (int s = 0; s < 8; s++) sliced_arq[s].resize(nw * rec_b);
                    int sfd = open(my_fp[rs].c_str(), O_RDONLY);
                    if (sfd < 0) {
                        rs_err = 1;
                    } else {
                        struct arq_tloc { int64_t off; size_t nb; };
                        std::vector<arq_tloc> tlocs(nw * 6);
                        for (size_t i = 0; i < nw; i++) {
                            char pfx[160];
                            snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", L, exps[i]);
                            for (int q = 0; q < 6; q++) {
                                const st_tensor& t = my_sf[rs].tensors[std::string(pfx) + tname[q]];
                                tlocs[i * 6 + (size_t)q] = {my_sf[rs].data_base + t.begin, (size_t)(t.end - t.begin)};
                            }
                        }
                        struct arq_par_ctx {
                            int L, sfd, res_k;
                            size_t nw, dat_b, sc_b, rec_b;
                            const std::vector<int>* exps;
                            const arq_tloc* tlocs;
                            uint8_t* out_s[8];
                            std::atomic<size_t> next_i;
                            std::atomic<int> err;
                        } rctx;
                        rctx.L = L; rctx.sfd = sfd; rctx.res_k = res_k; rctx.nw = nw;
                        rctx.dat_b = whole_dat_b; rctx.sc_b = whole_sc_b; rctx.rec_b = rec_b;
                        rctx.exps = &exps; rctx.tlocs = tlocs.data();
                        for (int s = 0; s < 8; s++) rctx.out_s[s] = sliced_arq[s].data();
                        rctx.next_i.store(0); rctx.err.store(0);

                        auto arq_worker = [](void* arg) -> void* {
                            s8_worker_use_all_cores();
                            arq_par_ctx* C = (arq_par_ctx*)arg;
                            std::vector<uint8_t> bufs[6] = {
                                std::vector<uint8_t>(C->dat_b), std::vector<uint8_t>(C->sc_b),
                                std::vector<uint8_t>(C->dat_b), std::vector<uint8_t>(C->sc_b),
                                std::vector<uint8_t>(C->dat_b), std::vector<uint8_t>(C->sc_b)
                            };
                            std::vector<uint8_t> tmp8(8u * C->rec_b);
                            for (;;) {
                                size_t i = C->next_i.fetch_add(1);
                                if (i >= C->nw || C->err.load()) break;
                                int bad = 0;
                                for (int q = 0; q < 6; q++) {
                                    const arq_tloc& lc = C->tlocs[i * 6 + (size_t)q];
                                    if (pread_full(C->sfd, bufs[q].data(), lc.nb, lc.off) != 0) { bad = 1; break; }
                                }
                                if (!bad) {
                                    const int rc_sl = (C->res_k == 2)
                                        ? s8_slice_r2_expert(C->L, (*C->exps)[i], bufs[0].data(), bufs[1].data(),
                                                             bufs[2].data(), bufs[3].data(), bufs[4].data(), bufs[5].data(), tmp8.data(), 1)
                                        : s8_slice_r1_expert(C->L, (*C->exps)[i], bufs[0].data(), bufs[1].data(),
                                                             bufs[2].data(), bufs[3].data(), bufs[4].data(), bufs[5].data(), tmp8.data(), 1);
                                    if (rc_sl != 0) bad = 1;
                                }
                                if (bad) { C->err.store(1); break; }
                                for (int s = 0; s < 8; s++) {
                                    memcpy(C->out_s[s] + i * C->rec_b,
                                           tmp8.data() + (size_t)s * C->rec_b, C->rec_b);
                                }
                            }
                            return nullptr;
                        };
                        const int nth = (int)std::min<size_t>(12, nw);
                        std::vector<pthread_t> ths((size_t)nth);
                        for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, +arq_worker, &rctx);
                        for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
                        if (rctx.err.load()) rs_err = 1;
                        close(sfd);
                    }
                }
                if (world > 1 && s8_nccl_bcast_bytes(comm, ow, &rs_err, sizeof(rs_err), h_bounce, d_bounce, bounce_cap, stream) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
                if (rs_err) {
                    if (rank == 0) fprintf(stderr, "[s8] ERROR slicing/verifying %d-bit ARQ L%02d shard %d\n", res_k, L, rs);
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }

                const size_t chunk_sz = nw * rec_b;
                std::vector<uint8_t> recv_arq;
                for (int s = 0; s < 8; s++) {
                    for (int dst_r = 0; dst_r < world; dst_r++) {
                        if (!(need_ref(dst_r, L) & (1u << s))) continue;
                        if (rank == dst_r && dst_r != ow) recv_arq.resize(chunk_sz);
                        if (s8_nccl_p2p_bytes_coll(comm, ow, dst_r,
                                                   rank == ow ? sliced_arq[s].data() : nullptr,
                                                   rank == dst_r ? (dst_r == ow ? sliced_arq[s].data() : recv_arq.data()) : nullptr,
                                                   chunk_sz, h_bounce, d_bounce, bounce_cap, stream) != 0) {
                            cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                        }
                        if (rank == dst_r) {
                            const uint8_t* src_p = (dst_r == ow) ? sliced_arq[s].data() : recv_arq.data();
                            for (size_t i = 0; i < nw; i++) {
                                const int e = exps[i];
                                const uint8_t* rec = src_p + i * rec_b;
                                if (verify_rec(rec, L, e, s) != 0) {
                                    fprintf(stderr, "[s8] rank %d post-RoCE %d-bit ARQ CRC mismatch L%02d e%d s%d\n", rank, res_k, L, e, s);
                                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                                }
                                if (my_hdr[s].slot_of_exp[e] < 0) {
                                    int32_t slot = (int32_t)my_hdr[s].n_stored++;
                                    my_hdr[s].slot_of_exp[e] = slot;
                                    my_recs[s].insert(my_recs[s].end(), rec, rec + rec_b);
                                }
                            }
                            st.sliced_bytes += chunk_sz;
                        }
                    }
                }
            }

            // Write verified s<s>/{r1,r2}/L{L:02d}.s8 atomically
            for (int s = 0; s < 8; s++) {
                if (!(need_ref(rank, L) & (1u << s))) continue;
                my_hdr[s].hdr_crc64 = s8_mx4_hdr_compute_crc(my_hdr[s]);
                std::vector<uint8_t> out_file(sizeof(s8_mx4_file_hdr) + my_recs[s].size());
                memcpy(out_file.data(), &my_hdr[s], sizeof(s8_mx4_file_hdr));
                if (!my_recs[s].empty())
                    memcpy(out_file.data() + sizeof(s8_mx4_file_hdr), my_recs[s].data(), my_recs[s].size());
                char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                if (write_atomic_file(dp, out_file.data(), out_file.size(), &st.disk_written) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
            }
            if (rank == 0 && (L == 1 || L % 10 == 0 || L == nL)) {
                fprintf(stderr, "[s8] %d-bit ARQ Slice-8 (%zu experts/L) distributed & verified L%02d/%02d (%.1f s)\n",
                        res_k, n_take, L, nL, s8_now_s() - t_boot);
            }
        }
    }

    if (world > 1) s8_nccl_barrier(comm, d_bounce, stream);
    if (rank == 0) {
        fprintf(stderr, "[s8] bootstrap complete in %.1f s (rank 0: sliced %.2f GB, p2p %.2f GB, written %.2f GB)\n",
                s8_now_s() - t_boot, st.sliced_bytes / 1e9, st.p2p_bytes / 1e9, st.disk_written / 1e9);
    }
    if (stats_out) *stats_out = st;
    cudaFreeHost(h_bounce);
    cudaStreamDestroy(stream);
#ifdef __GLIBC__
    malloc_trim(0); // Return all temporary bootstrap slicer arenas (~25 GB on rank 0) to OS before UMA VRAM model_load!
#endif
    return 0;
}

int s8_verify_cluster_against_source(k31_comm* comm, const char* cache_dir_c, const char* src_dirs_c,
                                     int layer_lo, int layer_hi) {
    if (!comm || (comm->world != 8 && comm->world != 4 && comm->world != 1)) return -1;
    const int rank = comm->rank, world = comm->world;
    const int s_first = (world == 4) ? (2 * rank) : (world == 1 ? 0 : rank);
    const std::string cache_dir(cache_dir_c);
    const std::vector<std::string> src_roots = split_colon(src_dirs_c);
    static const char* const x3_subs[] = {"exl3-3-v3", "exl3-3-v3/experts", "experts"};
    static const char* const x2_subs[] = {"exl3-2-v3", "exl3-2-v3/experts", "exl3-2", "experts"};
    static const char* const x1_subs[] = {"exl3-1-v3", "exl3-1-v3/experts", "exl3-1", "experts"};
    const int env_bb_v = getenv("K31_S8_BASE_BITS") ? atoi(getenv("K31_S8_BASE_BITS")) : 3;
    int base_bits = (env_bb_v == 1) ? 1 : ((env_bb_v == 2) ? 2 : 3);
    {
        char p3[1024], p2[1024], p1[1024];
        snprintf(p3, sizeof(p3), "%s/s%d/x3/L%02d.s8", cache_dir.c_str(), s_first, layer_lo);
        snprintf(p2, sizeof(p2), "%s/s%d/x2/L%02d.s8", cache_dir.c_str(), s_first, layer_lo);
        snprintf(p1, sizeof(p1), "%s/s%d/x1/L%02d.s8", cache_dir.c_str(), s_first, layer_lo);
        if (!getenv("K31_S8_BASE_BITS") && access(p3, R_OK) != 0) {
            if (access(p2, R_OK) == 0) base_bits = 2;
            else if (access(p1, R_OK) == 0) base_bits = 1;
        }
    }
    const char* xb_sub = (base_bits == 1) ? "x1" : ((base_bits == 2) ? "x2" : "x3");
    const size_t xb_rec_b = (base_bits == 1) ? K31_S8_X1_RECORD_B : ((base_bits == 2) ? K31_S8_X2_RECORD_B : K31_S8_X3_RECORD_B);
    const char* const* xb_subs = (base_bits == 1) ? x1_subs : ((base_bits == 2) ? x2_subs : x3_subs);
    const int n_xb_subs = (base_bits <= 2) ? 4 : 3;

    cudaStream_t stream = 0;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    const size_t bounce_cap = 32u << 20;
    void *h_bounce = nullptr, *d_bounce = nullptr;
    if (cudaHostAlloc(&h_bounce, bounce_cap, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_bounce, h_bounce, 0) != cudaSuccess) return -1;

    int total_checked = 0;
    for (int L = layer_lo; L <= layer_hi; L++) {
        int fds[8]; for (int s = 0; s < 8; s++) fds[s] = -1;
        if (world == 1) {
            for (int s = 0; s < 8; s++) {
                char xp[1024]; snprintf(xp, sizeof(xp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
                fds[s] = open(xp, O_RDONLY);
                if (fds[s] < 0) { for (int k = 0; k < s; k++) close(fds[k]); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }
            }
        } else if (world == 4) {
            for (int h = 0; h < 2; h++) {
                const int s = 2 * rank + h;
                char xp[1024]; snprintf(xp, sizeof(xp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, xb_sub, L);
                fds[s] = open(xp, O_RDONLY);
                if (fds[s] < 0) { for (int k = 0; k < 8; k++) if (fds[k] >= 0) close(fds[k]); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }
            }
        } else {
            char xp[1024]; snprintf(xp, sizeof(xp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), rank, xb_sub, L);
            fds[rank] = open(xp, O_RDONLY);
            if (fds[rank] < 0) { cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }
        }
        auto close_all_fds = [&]() { for (int s = 0; s < 8; s++) if (fds[s] >= 0) close(fds[s]); };

        for (int rs = 0; rs < 8; rs++) {
            char fn[64]; snprintf(fn, sizeof(fn), "experts-L%02d.rank%d.safetensors", L, rs);
            std::string fp = find_source_file(src_roots, fn, xb_subs, n_xb_subs);
            int have = !fp.empty() ? rank : 999;
            int owner = 999;
            if (world == 1) {
                owner = have;
            } else {
                int all_h[8];
                if (s8_nccl_allgather_bytes(comm, &have, all_h, 4, h_bounce, d_bounce, stream) != 0) {
                    close_all_fds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
                for (int r = 0; r < world; r++) if (all_h[r] < owner) owner = all_h[r];
            }
            if (owner >= world) { close_all_fds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }

            st_file sf;
            std::vector<uint8_t> fblob;
            int n_exp_file = 0;
            if (rank == owner) {
                struct stat fst;
                if (stat(fp.c_str(), &fst) != 0 || st_open(fp.c_str(), &sf) != 0) { close_all_fds(); return -1; }
                fblob.resize((size_t)fst.st_size);
                int sfd = open(fp.c_str(), O_RDONLY);
                if (sfd < 0 || pread_full(sfd, fblob.data(), fblob.size(), 0) != 0) { if (sfd >= 0) close(sfd); close_all_fds(); return -1; }
                close(sfd);
                for (int e = rs; e < K31_E; e += 8) {
                    char pfx[160]; snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.w1.trellis", L, e);
                    if (sf.tensors.count(pfx)) n_exp_file = e + 1;
                }
            }
            if (world > 1) s8_nccl_bcast_bytes(comm, owner, &n_exp_file, sizeof(n_exp_file), h_bounce, d_bounce, bounce_cap, stream);

            std::vector<uint8_t> my_rec(xb_rec_b);
            std::vector<uint8_t> recs8(8u * xb_rec_b);
            int bad = 0;
            for (int e = rs; e < n_exp_file; e += 8) {
                if (world == 1) {
                    for (int s = 0; s < 8; s++) {
                        if (pread_full(fds[s], recs8.data() + (size_t)s * xb_rec_b, xb_rec_b,
                                       (int64_t)e * (int64_t)xb_rec_b) != 0) bad = 1;
                    }
                } else if (world == 4) {
                    for (int h = 0; h < 2; h++) {
                        const int sl_me = 2 * rank + h;
                        if (pread_full(fds[sl_me], my_rec.data(), xb_rec_b, (int64_t)e * (int64_t)xb_rec_b) != 0) bad = 1;
                        for (int s = 0; s < 8; s++) {
                            if (s / 2 == rank && s == sl_me) {
                                s8_nccl_p2p_bytes(comm, s / 2, owner, my_rec.data(), recs8.data() + (size_t)s * xb_rec_b,
                                                  xb_rec_b, h_bounce, d_bounce, bounce_cap, stream);
                            } else if (rank == owner && s / 2 != rank) {
                                s8_nccl_p2p_bytes(comm, s / 2, owner, my_rec.data(), recs8.data() + (size_t)s * xb_rec_b,
                                                  xb_rec_b, h_bounce, d_bounce, bounce_cap, stream);
                            }
                        }
                    }
                } else {
                    if (pread_full(fds[rank], my_rec.data(), xb_rec_b, (int64_t)e * (int64_t)xb_rec_b) != 0) bad = 1;
                    for (int s = 0; s < 8; s++) {
                        s8_nccl_p2p_bytes(comm, s, owner, my_rec.data(), recs8.data() + (size_t)s * xb_rec_b,
                                          xb_rec_b, h_bounce, d_bounce, bounce_cap, stream);
                    }
                }
                if (rank == owner && !bad) {
                    char pfx[160];
                    snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", L, e);
                    auto gp = [&](const char* sfx) { return fblob.data() + sf.data_base + sf.tensors[std::string(pfx) + sfx].begin; };
                    const int vrc = (base_bits == 1)
                        ? s8_verify_x1_roundtrip_8(L, e, recs8.data(),
                                                   gp("w1.trellis"), gp("w1.suh"), gp("w1.svh"),
                                                   gp("w2.trellis"), gp("w2.suh"), gp("w2.svh"),
                                                   gp("w3.trellis"), gp("w3.suh"), gp("w3.svh"))
                        : ((base_bits == 2)
                            ? s8_verify_x2_roundtrip_8(L, e, recs8.data(),
                                                       gp("w1.trellis"), gp("w1.suh"), gp("w1.svh"),
                                                       gp("w2.trellis"), gp("w2.suh"), gp("w2.svh"),
                                                       gp("w3.trellis"), gp("w3.suh"), gp("w3.svh"))
                            : s8_verify_x3_roundtrip_8(L, e, recs8.data(),
                                                       gp("w1.trellis"), gp("w1.suh"), gp("w1.svh"),
                                                       gp("w2.trellis"), gp("w2.suh"), gp("w2.svh"),
                                                       gp("w3.trellis"), gp("w3.suh"), gp("w3.svh")));
                    if (vrc != 0) bad = 1;
                }
                if (world > 1) s8_nccl_bcast_bytes(comm, owner, &bad, sizeof(bad), h_bounce, d_bounce, bounce_cap, stream);
                if (bad) { close_all_fds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }
                total_checked++;
            }
        }
        close_all_fds();

        // Also verify any cached 1-bit ARQ ({r1,k2r1}) and 2-bit Direct R2 (r2) Slice-8 records against un-sliced sources!
        for (int res_k = 1; res_k <= 2; res_k++) {
            const char* sub_name  = (res_k == 2) ? "r2" : ((base_bits == 2) ? "k2r1" : "r1");
            const char* hdr_magic = (res_k == 2) ? "K31R2DR\0" : "K31R1DR\0";
            const size_t rec_b    = (res_k == 2) ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
            const char* k1_sfx    = (res_k == 2) ? "w1.r2" : "w1.d1";

            int has_local = 0;
            if (world == 1) {
                has_local = 1;
                for (int s = 0; s < 8; s++) {
                    char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                    if (access(rp, R_OK) != 0) has_local = 0;
                }
            } else if (world == 4) {
                has_local = 1;
                for (int h = 0; h < 2; h++) {
                    char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), 2 * rank + h, sub_name, L);
                    if (access(rp, R_OK) != 0) has_local = 0;
                }
            } else {
                char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), rank, sub_name, L);
                has_local = (access(rp, R_OK) == 0) ? 1 : 0;
            }
            int all_has = has_local;
            if (world > 1) {
                int hr[8];
                if (s8_nccl_allgather_bytes(comm, &has_local, hr, 4, h_bounce, d_bounce, stream) != 0) {
                    cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                }
                for (int r = 0; r < world; r++) if (!hr[r]) all_has = 0;
            }
            if (!all_has) continue;

            int rfds[8]; for (int s = 0; s < 8; s++) rfds[s] = -1;
            s8_mx4_file_hdr rhdr[8];
            int rbad = 0;
            if (world == 1) {
                for (int s = 0; s < 8; s++) {
                    char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                    rfds[s] = open(rp, O_RDONLY);
                    if (rfds[s] < 0 || pread_full(rfds[s], &rhdr[s], sizeof(s8_mx4_file_hdr), 0, 0) != 0 ||
                        memcmp(rhdr[s].magic, hdr_magic, 8) != 0 || s8_mx4_hdr_compute_crc(rhdr[s]) != rhdr[s].hdr_crc64) rbad = 1;
                }
            } else if (world == 4) {
                for (int h = 0; h < 2; h++) {
                    const int s = 2 * rank + h;
                    char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), s, sub_name, L);
                    rfds[s] = open(rp, O_RDONLY);
                    if (rfds[s] < 0 || pread_full(rfds[s], &rhdr[s], sizeof(s8_mx4_file_hdr), 0, 0) != 0 ||
                        memcmp(rhdr[s].magic, hdr_magic, 8) != 0 || s8_mx4_hdr_compute_crc(rhdr[s]) != rhdr[s].hdr_crc64) rbad = 1;
                }
            } else {
                char rp[1024]; snprintf(rp, sizeof(rp), "%s/s%d/%s/L%02d.s8", cache_dir.c_str(), rank, sub_name, L);
                rfds[rank] = open(rp, O_RDONLY);
                if (rfds[rank] < 0 || pread_full(rfds[rank], &rhdr[rank], sizeof(s8_mx4_file_hdr), 0, 0) != 0 ||
                    memcmp(rhdr[rank].magic, hdr_magic, 8) != 0 || s8_mx4_hdr_compute_crc(rhdr[rank]) != rhdr[rank].hdr_crc64) rbad = 1;
            }
            auto close_rfds = [&]() { for (int s = 0; s < 8; s++) if (rfds[s] >= 0) close(rfds[s]); };
            if (rbad) { close_rfds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }

            const s8_mx4_file_hdr& h_ref = (world == 1) ? rhdr[0] : rhdr[s_first];
            for (int rs = 0; rs < 8; rs++) {
                std::string rfp = find_arq_source_file(src_roots, base_bits, res_k, L, rs);
                int rhave = !rfp.empty() ? rank : 999;
                int rowner = 999;
                if (world == 1) rowner = rhave;
                else {
                    int all_rh[8];
                    if (s8_nccl_allgather_bytes(comm, &rhave, all_rh, 4, h_bounce, d_bounce, stream) != 0) {
                        close_rfds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1;
                    }
                    for (int r = 0; r < world; r++) if (all_rh[r] < rowner) rowner = all_rh[r];
                }
                if (rowner >= world) continue;

                st_file rsf;
                std::vector<uint8_t> rfblob;
                std::vector<int> check_exps;
                if (rank == rowner) {
                    struct stat fst;
                    if (stat(rfp.c_str(), &fst) != 0 || st_open(rfp.c_str(), &rsf) != 0) { close_rfds(); return -1; }
                    rfblob.resize((size_t)fst.st_size);
                    int sfd = open(rfp.c_str(), O_RDONLY);
                    if (sfd < 0 || pread_full(sfd, rfblob.data(), rfblob.size(), 0) != 0) { if (sfd >= 0) close(sfd); close_rfds(); return -1; }
                    close(sfd);
                    for (int e = 0; e < K31_E; e++) {
                        if (h_ref.slot_of_exp[e] >= 0) {
                            char k1[160]; snprintf(k1, sizeof(k1), "language_model.model.layers.%d.block_sparse_moe.experts.%d.%s", L, e, k1_sfx);
                            if (rsf.tensors.count(k1)) check_exps.push_back(e);
                        }
                    }
                }
                int n_chk = (int)check_exps.size();
                if (world > 1) {
                    s8_nccl_bcast_bytes(comm, rowner, &n_chk, sizeof(n_chk), h_bounce, d_bounce, bounce_cap, stream);
                    if (rank != rowner) check_exps.resize((size_t)n_chk);
                    if (n_chk > 0) s8_nccl_bcast_bytes(comm, rowner, check_exps.data(), (size_t)n_chk * 4, h_bounce, d_bounce, bounce_cap, stream);
                }
                std::vector<uint8_t> my_rrec(rec_b);
                std::vector<uint8_t> rrecs8(8u * rec_b);
                for (int idx_e = 0; idx_e < n_chk; idx_e++) {
                    const int e = check_exps[(size_t)idx_e];
                    if (world == 1) {
                        for (int s = 0; s < 8; s++) {
                            const int32_t sl = rhdr[s].slot_of_exp[e];
                            if (sl < 0 || pread_full(rfds[s], rrecs8.data() + (size_t)s * rec_b, rec_b,
                                                     sizeof(s8_mx4_file_hdr) + (int64_t)sl * (int64_t)rec_b) != 0) rbad = 1;
                        }
                    } else {
                        const int32_t sl = rhdr[rank].slot_of_exp[e];
                        if (sl < 0 || pread_full(rfds[rank], my_rrec.data(), rec_b,
                                                 sizeof(s8_mx4_file_hdr) + (int64_t)sl * (int64_t)rec_b) != 0) rbad = 1;
                        for (int s = 0; s < 8; s++) {
                            s8_nccl_p2p_bytes(comm, s, rowner, my_rrec.data(), rrecs8.data() + (size_t)s * rec_b,
                                              rec_b, h_bounce, d_bounce, bounce_cap, stream);
                        }
                    }
                    if (rank == rowner && !rbad) {
                        char pfx[160]; snprintf(pfx, sizeof(pfx), "language_model.model.layers.%d.block_sparse_moe.experts.%d.", L, e);
                        auto gp = [&](const char* sfx) { return rfblob.data() + rsf.data_base + rsf.tensors[std::string(pfx) + sfx].begin; };
                        const int vrc = (res_k == 2)
                            ? s8_verify_r2_roundtrip_8(L, e, rrecs8.data(),
                                                       gp("w1.r2"), gp("w1.r2s"),
                                                       gp("w2.r2"), gp("w2.r2s"),
                                                       gp("w3.r2"), gp("w3.r2s"))
                            : s8_verify_r1_roundtrip_8(L, e, rrecs8.data(),
                                                       gp("w1.d1"), gp("w1.d1s"),
                                                       gp("w2.d1"), gp("w2.d1s"),
                                                       gp("w3.d1"), gp("w3.d1s"));
                        if (vrc != 0) rbad = 1;
                    }
                    if (world > 1) s8_nccl_bcast_bytes(comm, rowner, &rbad, sizeof(rbad), h_bounce, d_bounce, bounce_cap, stream);
                    if (rbad) { close_rfds(); cudaFreeHost(h_bounce); cudaStreamDestroy(stream); return -1; }
                    total_checked++;
                }
            }
            close_rfds();
        }
    }
    if (rank == 0) fprintf(stderr, "[s8] VERIFY_OK: %d full 8-slice experts joined and matched un-sliced source bit-for-bit!\n", total_checked);
    cudaFreeHost(h_bounce);
    cudaStreamDestroy(stream);
    return 0;
}

int s8_slice_x1_layer_local(const char* src_dir_c, const char* cache_dir_c, int L, int nth) {
    if (!src_dir_c || !cache_dir_c || L < 1 || L >= K31_LAYERS) return -1;
    if (nth < 1) nth = 1;
    if (nth > 16) nth = 16;
    const std::string src_dir(src_dir_c), cache_dir(cache_dir_c);
    const int nE = K31_E;
    const size_t rec_b = K31_S8_X1_RECORD_B;
    const size_t pay_b = K31_S8_X1_PAYLOAD_B;

    int all_ready = 1;
    for (int s = 0; s < 8; s++) {
        char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/x1/L%02d.s8", cache_dir.c_str(), s, L);
        if (!s8_check_xb_file_ready(dp, L, s, nE, 1)) { all_ready = 0; break; }
    }
    if (all_ready) return 0;

    std::vector<uint8_t> layer_buf[8];
    for (int s = 0; s < 8; s++) layer_buf[s].resize((size_t)nE * rec_b + sizeof(s8_x3_file_ftr), 0);

    for (int rs = 0; rs < 8; rs++) {
        std::vector<int> exp_list;
        for (int e = rs; e < nE; e += 8) exp_list.push_back(e);
        char fp[1024];
        snprintf(fp, sizeof(fp), "%s/experts-L%02d.rank%d.safetensors", src_dir.c_str(), L, rs);
        st_file sf;
        struct stat fst;
        if (stat(fp, &fst) != 0 || st_open(fp, &sf) != 0) {
            fprintf(stderr, "[s8_x1] missing or invalid %s\n", fp);
            return -1;
        }
        std::vector<uint8_t> fblob((size_t)fst.st_size);
        int fd = open(fp, O_RDONLY);
        int ok = (fd >= 0 && pread_full(fd, fblob.data(), fblob.size(), 0) == 0);
        if (fd >= 0) close(fd);
        if (!ok) return -1;

        const size_t chunk_sz = exp_list.size() * rec_b;
        std::vector<uint8_t> pre_s[8];
        for (int s = 0; s < 8; s++) pre_s[s].resize(chunk_sz);

        x3_slice_ctx ctx;
        ctx.L = L; ctx.r_src = rs; ctx.n_exp_limit = nE; ctx.base_bits = 1;
        ctx.sf = &sf; ctx.file_blob = fblob.data();
        for (int s = 0; s < 8; s++) ctx.slice_bufs[s] = pre_s[s].data();
        ctx.exp_list = &exp_list;
        ctx.next_idx.store(0); ctx.err.store(0);
        std::vector<pthread_t> ths((size_t)nth);
        for (int t = 0; t < nth; t++) pthread_create(&ths[(size_t)t], nullptr, x3_slice_worker, &ctx);
        for (int t = 0; t < nth; t++) pthread_join(ths[(size_t)t], nullptr);
        if (ctx.err.load()) {
            fprintf(stderr, "[s8_x1] slice/roundtrip error on L%02d rank%d\n", L, rs);
            return -1;
        }
        for (int s = 0; s < 8; s++) {
            for (size_t i = 0; i < exp_list.size(); i++) {
                const int e = exp_list[i];
                const uint8_t* rec = pre_s[s].data() + i * rec_b;
                if (s8_verify_x1_record(rec, L, e, s) != 0) return -1;
                memcpy(layer_buf[s].data() + (size_t)e * rec_b, rec, rec_b);
            }
        }
    }

    uint64_t written = 0;
    for (int s = 0; s < 8; s++) {
        uint64_t xor_crc = 0;
        for (int e = 0; e < nE; e++) {
            const uint8_t* rec = layer_buf[s].data() + (size_t)e * rec_b;
            const s8_rec_tail* tl = (const s8_rec_tail*)(rec + pay_b);
            xor_crc ^= s8_rotl64(tl->crc64, e & 63);
        }
        s8_x3_file_ftr* ftr = (s8_x3_file_ftr*)(layer_buf[s].data() + (size_t)nE * rec_b);
        memset(ftr, 0, sizeof(*ftr));
        memcpy(ftr->magic, "K31S8FT\0", 8);
        ftr->layer = (uint32_t)L;
        ftr->slice = (uint32_t)s;
        ftr->n_experts = (uint32_t)nE;
        ftr->xor_crc64 = xor_crc;
        ftr->ftr_crc64 = s8_crc64(ftr, 32);

        char dp[1024]; snprintf(dp, sizeof(dp), "%s/s%d/x1/L%02d.s8", cache_dir.c_str(), s, L);
        if (write_atomic_file(dp, layer_buf[s].data(), layer_buf[s].size(), &written) != 0) return -1;
        if (!s8_check_xb_file_ready(dp, L, s, nE, 1)) return -1;
    }
    return 0;
}
