// k31_roce12.cuh: lossless 12-bit RoCE packet compression (ROCE12) for TP8 switch BF16 async collectives.
//
// Each peer slice of N BF16 elements (N % 256 == 0, G = N / 256 blocks, raw_bytes = G * 512) is encoded into
// a self-contained RDMA payload (stride_bytes = raw_bytes + 64 in the pinned send/recv slot):
//   [0  .. 16): roce12_hdr { uint32_t wire_bytes; uint32_t spill_cnt; uint32_t mode; uint32_t magic; }
//   mode == 0 (normal lossless 12-bit):
//     [16 .. 16 + G * 416): G x 416-byte blocks (18.75% smaller than 512 B):
//       [0   .. 256): uint2    lo[32]      (low 64 bits of each lane's 8 x 12-bit codes)
//       [256 .. 384): uint32_t hi[32]      (high 32 bits of each lane's 8 x 12-bit codes)
//       [384 .. 392): uint8_t  base[8]     (one adaptive max exponent B in [15..254] per 32-BF16 sub-block)
//       [392]       : uint8_t  n_exc       (0..7 inline exceptions; 0xff = raw 512-B block at spill tail)
//       [393 .. 400): uint8_t  exc_col[7]  (column index 0..255 within the 256-BF16 block)
//       [400 .. 414): uint16_t exc_val[7]  (exact 16-bit BF16 bits)
//       [414 .. 416): uint16_t spill_idx   (index into [16 + G * 416 + spill_idx * 512] when n_exc == 0xff)
//     [16 + G * 416 .. wire_bytes): spill_cnt x 512-B raw spill blocks (0 in >99.9999% of slices)
//   mode == 1 (pathological overflow fallback when spill_cnt > max_spills):
//     [16 .. 16 + G * 512): verbatim raw BF16 bytes (100% lossless for arbitrary bit patterns).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define ROCE12_BLK_ELEMS  256u
#define ROCE12_BLK_RAW_B  512u
#define ROCE12_BLK_P12_B  416u
#define ROCE12_HDR_B      16u
#define ROCE12_SLICE_PAD  64u
#define ROCE12_MAGIC      0x52433132u

struct roce12_hdr {
    uint32_t wire_bytes;
    uint32_t spill_cnt;
    uint32_t mode;
    uint32_t magic;
};

#ifdef __CUDACC__

static __device__ __forceinline__ uint32_t roce12_bf16(uint32_t v, uint32_t b16) {
    return (v & 0x780u) ? ((b16 + (v & 0x7ffu)) | ((v & 0x800u) << 4)) : 0u;
}

static __device__ __forceinline__ uint4 roce12_decode8(uint2 lo, uint32_t hi, uint32_t B) {
    const uint32_t b16 = (B >= 15u ? (B - 15u) : 0u) << 7;
    const uint32_t c0 = lo.x;
    const uint32_t c1 = lo.x >> 12;
    const uint32_t c2 = (lo.x >> 24) | (lo.y << 8);
    const uint32_t c3 = lo.y >> 4;
    const uint32_t c4 = lo.y >> 16;
    const uint32_t c5 = (lo.y >> 28) | (hi << 4);
    const uint32_t c6 = hi >> 8;
    const uint32_t c7 = hi >> 20;
    uint4 u;
    u.x = roce12_bf16(c0, b16) | (roce12_bf16(c1, b16) << 16);
    u.y = roce12_bf16(c2, b16) | (roce12_bf16(c3, b16) << 16);
    u.z = roce12_bf16(c4, b16) | (roce12_bf16(c5, b16) << 16);
    u.w = roce12_bf16(c6, b16) | (roce12_bf16(c7, b16) << 16);
    return u;
}

static __device__ __forceinline__ uint4 roce12_patch8(uint4 u, int lane, uint32_t n_exc, uint4 tr0, uint4 tr1) {
    uint16_t w[8] = {
        (uint16_t)(u.x & 0xffffu), (uint16_t)(u.x >> 16),
        (uint16_t)(u.y & 0xffffu), (uint16_t)(u.y >> 16),
        (uint16_t)(u.z & 0xffffu), (uint16_t)(u.z >> 16),
        (uint16_t)(u.w & 0xffffu), (uint16_t)(u.w >> 16),
    };
    const uint32_t cols[7] = {
        (tr0.z >> 8) & 0xffu, (tr0.z >> 16) & 0xffu, (tr0.z >> 24) & 0xffu,
        tr0.w & 0xffu, (tr0.w >> 8) & 0xffu, (tr0.w >> 16) & 0xffu, (tr0.w >> 24) & 0xffu,
    };
    const uint16_t vals[7] = {
        (uint16_t)(tr1.x & 0xffffu), (uint16_t)(tr1.x >> 16),
        (uint16_t)(tr1.y & 0xffffu), (uint16_t)(tr1.y >> 16),
        (uint16_t)(tr1.z & 0xffffu), (uint16_t)(tr1.z >> 16),
        (uint16_t)(tr1.w & 0xffffu),
    };
    for (uint32_t e = 0; e < n_exc && e < 7u; e++) {
        const uint32_t c = cols[e];
        if ((c >> 3) == (uint32_t)lane) w[c & 7u] = vals[e];
    }
    u.x = (uint32_t)w[0] | ((uint32_t)w[1] << 16);
    u.y = (uint32_t)w[2] | ((uint32_t)w[3] << 16);
    u.z = (uint32_t)w[4] | ((uint32_t)w[5] << 16);
    u.w = (uint32_t)w[6] | ((uint32_t)w[7] << 16);
    return u;
}

// Warp-cooperative pack of one 256-BF16 block (lane holds u = 8 BF16) into slice_base (G blocks total in slice).
static __device__ __forceinline__ void roce12_pack_blk256(uint4 u, uint8_t* slice_base, uint32_t b, uint32_t G,
                                                          uint32_t max_spills, int lane) {
    uint8_t* blk = slice_base + ROCE12_HDR_B + (size_t)b * ROCE12_BLK_P12_B;
    const uint16_t w[8] = {
        (uint16_t)(u.x & 0xffffu), (uint16_t)(u.x >> 16),
        (uint16_t)(u.y & 0xffffu), (uint16_t)(u.y >> 16),
        (uint16_t)(u.z & 0xffffu), (uint16_t)(u.z >> 16),
        (uint16_t)(u.w & 0xffffu), (uint16_t)(u.w >> 16),
    };
    uint32_t emax = 15u;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        const uint32_t e = (w[t] >> 7) & 0xffu;
        if (e > 0u && e < 255u && e > emax) emax = e;
    }
    emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
    emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
    const int b0 = (int)emax - 15;

    uint32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t my_exc[8];
    int my_n = 0;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        const uint32_t wv = w[t];
        if (wv != 0x0000u) {
            const int e = (int)((wv >> 7) & 0xffu);
            const int er = e - b0;
            if (e > 0 && e < 255 && er >= 1 && er <= 15) {
                c[t] = ((wv & 0x8000u) >> 4) | ((uint32_t)er << 7) | (wv & 0x7fu);
            } else {
                my_exc[my_n++] = ((uint32_t)(lane * 8 + t) << 16) | wv;
            }
        }
    }
    uint2 lo;
    lo.x = c[0] | (c[1] << 12) | (c[2] << 24);
    lo.y = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
    const uint32_t hi = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);

    reinterpret_cast<uint2*>(blk)[lane] = lo;
    reinterpret_cast<uint32_t*>(blk + 256)[lane] = hi;
    if ((lane & 3) == 0) blk[384 + (lane >> 2)] = (uint8_t)emax;

    const unsigned any = __ballot_sync(0xffffffffu, my_n != 0);
    if (!any) {
        if (lane < 6) reinterpret_cast<uint32_t*>(blk + 392)[lane] = 0u;
        return;
    }

    int scan = my_n;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o) scan += v;
    }
    const int tot_exc = __shfl_sync(0xffffffffu, scan, 31);
    const int off = scan - my_n;
    if (tot_exc <= 7) {
        if (lane < 6) reinterpret_cast<uint32_t*>(blk + 392)[lane] = 0u;
        __syncwarp();
        uint8_t* ecol = blk + 393;
        uint16_t* eval = reinterpret_cast<uint16_t*>(blk + 400);
        for (int i = 0; i < my_n; i++) {
            ecol[off + i] = (uint8_t)(my_exc[i] >> 16);
            eval[off + i] = (uint16_t)(my_exc[i] & 0xffffu);
        }
        if (lane == 0) blk[392] = (uint8_t)tot_exc;
    } else {
        roce12_hdr* hdr = reinterpret_cast<roce12_hdr*>(slice_base);
        uint32_t sp = 0u;
        if (lane == 0) sp = atomicAdd(&hdr->spill_cnt, 1u);
        sp = __shfl_sync(0xffffffffu, sp, 0);
        if (sp < max_spills) {
            uint4* sp_dst = reinterpret_cast<uint4*>(slice_base + ROCE12_HDR_B + (size_t)G * ROCE12_BLK_P12_B + (size_t)sp * ROCE12_BLK_RAW_B);
            sp_dst[lane] = u;
            if (lane < 6) reinterpret_cast<uint32_t*>(blk + 392)[lane] = 0u;
            __syncwarp();
            if (lane == 0) {
                blk[392] = 0xffu;
                *reinterpret_cast<uint16_t*>(blk + 414) = (uint16_t)sp;
                atomicMax(&hdr->wire_bytes, ROCE12_HDR_B + G * ROCE12_BLK_P12_B + (sp + 1u) * ROCE12_BLK_RAW_B);
            }
        } else if (lane == 0) {
            hdr->mode = 1u;
        }
    }
}

#endif // __CUDACC__

#include "roce.h"

#ifdef __cplusplus
extern "C" {
#endif
int k31_roce_post_bcast_p12(k31_roce* c, int slot, const void* src_bf16, size_t raw_bytes, cudaStream_t s);
int k31_roce_post_scatter_p12(k31_roce* c, int slot, const void* src_bf16, size_t raw_bytes, size_t raw_chunk, cudaStream_t s);
int k31_roce_post_scatter_p12_f32(k31_roce* c, int slot, const float* src_f32, __nv_bfloat16* own_bf16,
                                  size_t total_elems, size_t chunk_elems, cudaStream_t s);
int k31_roce_take_gather_p12(k31_roce* c, int slot, const void* mine_bf16, void* out_bf16, size_t raw_chunk, cudaStream_t s);
int k31_roce_take_reduce_bf16_p12(k31_roce* c, int slot, const void* mine_bf16, void* out_bf16, size_t chunk_elems, int mode, cudaStream_t s);
int k31_roce_p12_selftest(cudaStream_t s);

int k31_roce_dev_post_p12(const k31_roce_dev* g, const k31_roce_aslot* a, int slot, int scatter,
                          const void* src, __nv_bfloat16* own_bf16, int from_f32,
                          size_t raw_chunk, cudaStream_t s);
int k31_roce_dev_take_gather_p12(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine_bf16,
                                 void* out_bf16, size_t raw_chunk, cudaStream_t s);
int k31_roce_dev_take_reduce_p12(const k31_roce_dev* g, const k31_roce_aslot* a, const void* mine_bf16,
                                 void* out_bf16, size_t chunk_elems, int mode, cudaStream_t s);
#ifdef __cplusplus
}
#endif
