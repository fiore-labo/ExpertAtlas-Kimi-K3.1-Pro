// k31_mlat12.cuh: fixed-stride 896-byte lossless 12-bit row codec for MLA [576] BF16 latent KV cache rows.
//
// Each 576-BF16 row (1,152 B raw) is encoded into an exact 896-byte (7 x 128 B, 22.22% smaller) record:
//   [0   .. 576): uint2    lo[72]     (low 64 bits of each 8-element 12-bit pack)
//   [576 .. 864): uint32_t hi[72]     (high 32 bits of each 8-element 12-bit pack)
//   [864 .. 882): uint8_t  base[18]   (one adaptive max exponent B in [15..254] per 32-element group)
//   [882]       : uint8_t  n_exc      (number of inline exceptions 0..3 when flags == 0)
//   [883]       : uint8_t  flags      (0 = inline <= 3 exceptions; 1 = raw 576-BF16 row in spill_buf[exc[0]])
//   [884 .. 896): uint32_t exc[3]     (inline (col16 << 16) | bf16_bits, or exc[0] = spill_slot when flags == 1)
//
// Inside mla_idx_attn_kernel_t / mla_uni_attn_kernel, shared-memory key rows have stride LROW = 584 BF16 = 1,168 B.
// TMA bulk_g2s deposits the 896-B compressed row at byte offset MLAT12_SMEM_OFF = 272 (16-B aligned, 272 + 896 = 1168),
// and one warp unpacks it in-place into [0 .. 1152) in registers with zero extra shared memory and zero bank conflicts.
#pragma once
#include <stdint.h>
#include <cuda_bf16.h>

#define MLAT12_DIM       576
#define MLAT12_PACKS     72
#define MLAT12_GROUPS    18
#define MLAT12_ROW_BYTES 896
#define MLAT12_SMEM_OFF  272
#define MLAT12_SPILL_CAP 16384u

#ifdef __CUDACC__

static __device__ __forceinline__ uint32_t mlat12_bf16(uint32_t v, uint32_t b16) {
    return (v & 0x780u) ? ((b16 + (v & 0x7ffu)) | ((v & 0x800u) << 4)) : 0u;
}

static __device__ __forceinline__ uint4 mlat12_decode8(uint2 lo, uint32_t hi, uint32_t B) {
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
    u.x = mlat12_bf16(c0, b16) | (mlat12_bf16(c1, b16) << 16);
    u.y = mlat12_bf16(c2, b16) | (mlat12_bf16(c3, b16) << 16);
    u.z = mlat12_bf16(c4, b16) | (mlat12_bf16(c5, b16) << 16);
    u.w = mlat12_bf16(c6, b16) | (mlat12_bf16(c7, b16) << 16);
    return u;
}

// Warp-cooperative in-place unpack of one 896-B record staged at ((uint8_t*)row_smem + MLAT12_SMEM_OFF)
// into row_smem[0 .. 575]. All 32 lanes of the warp must participate.
static __device__ __forceinline__ void mlat12_unpack_row_smem(__nv_bfloat16* row_smem, int lane,
                                                              const __nv_bfloat16* spill_buf) {
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(row_smem) + MLAT12_SMEM_OFF;
    const uint32_t tailw = *reinterpret_cast<const uint32_t*>(raw + 880);
    const uint32_t ex = lane < 3 ? *reinterpret_cast<const uint32_t*>(raw + 884 + lane * 4) : 0u;
    if ((tailw >> 24) & 1u) {
        const uint32_t sp = __shfl_sync(0xffffffffu, ex, 0) & (MLAT12_SPILL_CAP - 1u);
        __syncwarp();
        uint4* dst4 = reinterpret_cast<uint4*>(row_smem);
        if (spill_buf) {
            const uint4* sr = reinterpret_cast<const uint4*>(spill_buf + (size_t)sp * MLAT12_DIM);
            dst4[lane] = sr[lane];
            dst4[32 + lane] = sr[32 + lane];
            if (lane < 8) dst4[64 + lane] = sr[64 + lane];
        } else {
            dst4[lane] = make_uint4(0, 0, 0, 0);
            dst4[32 + lane] = make_uint4(0, 0, 0, 0);
            if (lane < 8) dst4[64 + lane] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    const uint2 lo0 = *reinterpret_cast<const uint2*>(raw + lane * 8);
    const uint32_t hi0 = *reinterpret_cast<const uint32_t*>(raw + 576 + lane * 4);
    const uint2 lo1 = *reinterpret_cast<const uint2*>(raw + 256 + lane * 8);
    const uint32_t hi1 = *reinterpret_cast<const uint32_t*>(raw + 704 + lane * 4);
    const uint2 lo2 = lane < 8 ? *reinterpret_cast<const uint2*>(raw + 512 + lane * 8) : make_uint2(0u, 0u);
    const uint32_t hi2 = lane < 8 ? *reinterpret_cast<const uint32_t*>(raw + 832 + lane * 4) : 0u;
    const uint32_t b0 = raw[864 + (lane >> 2)];
    const uint32_t b1 = raw[872 + (lane >> 2)];
    const uint32_t b2 = lane < 8 ? ((tailw >> ((lane >> 2) * 8)) & 0xffu) : 15u;
    __syncwarp();

    uint4* dst4 = reinterpret_cast<uint4*>(row_smem);
    dst4[lane] = mlat12_decode8(lo0, hi0, b0);
    dst4[32 + lane] = mlat12_decode8(lo1, hi1, b1);
    if (lane < 8) dst4[64 + lane] = mlat12_decode8(lo2, hi2, b2);

    const uint32_t n_exc = (tailw >> 16) & 0xffu;
    if (n_exc) {
        __syncwarp();
        const uint32_t col = ex >> 16;
        if ((uint32_t)lane < n_exc && lane < 3 && col < MLAT12_DIM)
            reinterpret_cast<uint16_t*>(row_smem)[col] = (uint16_t)(ex & 0xffffu);
    }
}

// Warp-cooperative global -> global unpack of one 896-B record into dst_row[0 .. 575].
static __device__ __forceinline__ void mlat12_unpack_row_gmem(const uint8_t* raw, __nv_bfloat16* dst_row, int lane,
                                                              const __nv_bfloat16* spill_buf) {
    const uint32_t tailw = *reinterpret_cast<const uint32_t*>(raw + 880);
    const uint32_t ex = lane < 3 ? *reinterpret_cast<const uint32_t*>(raw + 884 + lane * 4) : 0u;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
    if ((tailw >> 24) & 1u) {
        const uint32_t sp = __shfl_sync(0xffffffffu, ex, 0) & (MLAT12_SPILL_CAP - 1u);
        if (spill_buf) {
            const uint4* sr = reinterpret_cast<const uint4*>(spill_buf + (size_t)sp * MLAT12_DIM);
            dst4[lane] = sr[lane];
            dst4[32 + lane] = sr[32 + lane];
            if (lane < 8) dst4[64 + lane] = sr[64 + lane];
        }
        return;
    }
    const uint2 lo0 = *reinterpret_cast<const uint2*>(raw + lane * 8);
    const uint32_t hi0 = *reinterpret_cast<const uint32_t*>(raw + 576 + lane * 4);
    const uint2 lo1 = *reinterpret_cast<const uint2*>(raw + 256 + lane * 8);
    const uint32_t hi1 = *reinterpret_cast<const uint32_t*>(raw + 704 + lane * 4);
    const uint2 lo2 = lane < 8 ? *reinterpret_cast<const uint2*>(raw + 512 + lane * 8) : make_uint2(0u, 0u);
    const uint32_t hi2 = lane < 8 ? *reinterpret_cast<const uint32_t*>(raw + 832 + lane * 4) : 0u;
    const uint32_t b0 = raw[864 + (lane >> 2)];
    const uint32_t b1 = raw[872 + (lane >> 2)];
    const uint32_t b2 = lane < 8 ? ((tailw >> ((lane >> 2) * 8)) & 0xffu) : 15u;

    dst4[lane] = mlat12_decode8(lo0, hi0, b0);
    dst4[32 + lane] = mlat12_decode8(lo1, hi1, b1);
    if (lane < 8) dst4[64 + lane] = mlat12_decode8(lo2, hi2, b2);

    const uint32_t n_exc = (tailw >> 16) & 0xffu;
    if (n_exc) {
        __syncwarp();
        const uint32_t col = ex >> 16;
        if ((uint32_t)lane < n_exc && lane < 3 && col < MLAT12_DIM)
            reinterpret_cast<uint16_t*>(dst_row)[col] = (uint16_t)(ex & 0xffffu);
    }
}

static __device__ __forceinline__ void mlat12_encode_pack8(uint4 u, int pack_idx, int lane, uint8_t* out_B,
                                                           uint2* out_lo, uint32_t* out_hi,
                                                           uint32_t* my_exc, int* my_n) {
    const uint16_t w[8] = {
        (uint16_t)(u.x & 0xffffu), (uint16_t)(u.x >> 16),
        (uint16_t)(u.y & 0xffffu), (uint16_t)(u.y >> 16),
        (uint16_t)(u.z & 0xffffu), (uint16_t)(u.z >> 16),
        (uint16_t)(u.w & 0xffffu), (uint16_t)(u.w >> 16),
    };
    uint32_t emax = 15u;
    if (pack_idx < MLAT12_PACKS) {
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const uint32_t e = (w[t] >> 7) & 0xffu;
            if (e > 0u && e < 255u && e > emax) emax = e;
        }
    }
    emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 1));
    emax = max(emax, __shfl_xor_sync(0xffffffffu, emax, 2));
    *out_B = (uint8_t)emax;
    const int b0 = (int)emax - 15;
    uint32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (pack_idx < MLAT12_PACKS) {
#pragma unroll
        for (int t = 0; t < 8; t++) {
            const uint32_t wv = w[t];
            if (wv != 0x0000u) {
                const int e = (int)((wv >> 7) & 0xffu);
                const int er = e - b0;
                if (e > 0 && e < 255 && er >= 1 && er <= 15) {
                    c[t] = ((wv & 0x8000u) >> 4) | ((uint32_t)er << 7) | (wv & 0x7fu);
                } else {
                    my_exc[(*my_n)++] = ((uint32_t)(pack_idx * 8 + t) << 16) | wv;
                }
            }
        }
    }
    (void)lane;
    out_lo->x = c[0] | (c[1] << 12) | (c[2] << 24);
    out_lo->y = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
    *out_hi = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
}

// Warp-cooperative lossless pack of src_row[0 .. 575] into dst896[0 .. 895].
static __device__ __forceinline__ void mlat12_pack_row_warp(const __nv_bfloat16* src_row, uint8_t* dst896, int lane,
                                                            __nv_bfloat16* spill_buf, uint32_t* spill_cnt) {
    const uint4* sr = reinterpret_cast<const uint4*>(src_row);
    uint32_t my_exc[24];
    int my_n = 0;

    uint8_t B0 = 15u, B1 = 15u, B2 = 15u;
    uint2 lo0, lo1, lo2;
    uint32_t hi0 = 0u, hi1 = 0u, hi2 = 0u;

    mlat12_encode_pack8(sr[lane], lane, lane, &B0, &lo0, &hi0, my_exc, &my_n);
    mlat12_encode_pack8(sr[32 + lane], 32 + lane, lane, &B1, &lo1, &hi1, my_exc, &my_n);
    const uint4 u2 = lane < 8 ? sr[64 + lane] : make_uint4(0u, 0u, 0u, 0u);
    mlat12_encode_pack8(u2, 64 + lane, lane, &B2, &lo2, &hi2, my_exc, &my_n);

    reinterpret_cast<uint2*>(dst896)[lane] = lo0;
    reinterpret_cast<uint2*>(dst896)[32 + lane] = lo1;
    if (lane < 8) reinterpret_cast<uint2*>(dst896)[64 + lane] = lo2;

    reinterpret_cast<uint32_t*>(dst896 + 576)[lane] = hi0;
    reinterpret_cast<uint32_t*>(dst896 + 704)[lane] = hi1;
    if (lane < 8) reinterpret_cast<uint32_t*>(dst896 + 832)[lane] = hi2;

    if ((lane & 3) == 0) {
        dst896[864 + (lane >> 2)] = B0;
        dst896[872 + (lane >> 2)] = B1;
        if (lane < 8) dst896[880 + (lane >> 2)] = B2;
    }

    uint32_t* exc_out = reinterpret_cast<uint32_t*>(dst896 + 884);
    const unsigned any = __ballot_sync(0xffffffffu, my_n != 0);
    if (!any) {
        if (lane == 0) {
            dst896[882] = 0u;
            dst896[883] = 0u;
        }
        if (lane < 3) exc_out[lane] = 0u;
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
    if (tot_exc <= 3) {
        if (lane < 3) exc_out[lane] = 0u;
        __syncwarp();
        for (int i = 0; i < my_n; i++) exc_out[off + i] = my_exc[i];
        if (lane == 0) {
            dst896[882] = (uint8_t)tot_exc;
            dst896[883] = 0u;
        }
    } else if (spill_buf && spill_cnt) {
        uint32_t sp = 0u;
        if (lane == 0) sp = atomicAdd(spill_cnt, 1u) & (MLAT12_SPILL_CAP - 1u);
        sp = __shfl_sync(0xffffffffu, sp, 0);
        uint4* sp_dst = reinterpret_cast<uint4*>(spill_buf + (size_t)sp * MLAT12_DIM);
        sp_dst[lane] = sr[lane];
        sp_dst[32 + lane] = sr[32 + lane];
        if (lane < 8) sp_dst[64 + lane] = sr[64 + lane];
        if (lane == 0) {
            dst896[882] = 1u;
            dst896[883] = 1u;
            exc_out[0] = sp;
            exc_out[1] = 0u;
            exc_out[2] = 0u;
        }
    }
}

#endif // __CUDACC__

#ifdef __cplusplus
extern "C" {
#endif
int k31_mla_set_mlat12(int on, const __nv_bfloat16* spill_buf);
int hk_set_mlat12(int on, __nv_bfloat16* spill_buf, uint32_t* spill_cnt);
int hk_mlat12_unpack_rows(const void* src_mlat12, int nrows, __nv_bfloat16* dst_bf16, cudaStream_t s);
int hk_mlat12_selftest(cudaStream_t s);
#ifdef __cplusplus
}
#endif
