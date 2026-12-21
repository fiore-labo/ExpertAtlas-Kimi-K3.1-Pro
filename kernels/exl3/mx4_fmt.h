// mx4_fmt.h: the slice format of the routed experts' MXFP4 weights ("MX4T") and its exact decode to bf16.
// Own code.
// Plain C / C++ / CUDA: the kernels (moe_mx4.cuh), the host and the CPU test (tests/exl3/mx4_cpu.cpp) share it.
//
// Source (the checkpoint, mxfp4-pack-quantized): a matrix W [N outputs][K inputs] is weight_packed uint8 [N][K / 2]
// (byte b of a row = inputs 2 b (low nibble) and 2 b + 1; nibble = sign << 3 | code, code -> {0, 0.5, 1, 1.5, 2, 3, 4, 6})
// and weight_scale uint8 [N][K / 32]: the inputs 32 j .. 32 j + 31 of a row are multiplied by 2^(scale - 127)
// (ref/ours/real_L0_4_lib.py, MX4Linear.dequant).
//
// MX4T (tools/mx4_pack.py): the same bytes in the order of a walk over the inputs. A slice [N][K] is
// blocks [K / 32][N / 16] of 272 bytes; block (j, c) = outputs 16 c .. 16 c + 15 ("strip" c), inputs 32 j .. 32 j + 31:
//   bytes   0..127  tile 0 (inputs 32 j .. 32 j + 15)
//   bytes 128..255  tile 1 (inputs 32 j + 16 .. 32 j + 31)
//       a tile = 32 lanes x 4 bytes; lane L = 4 g + t (g = 0..7, t = 0..3); byte bp = 2 w + h of the lane = the
//       checkpoint byte of output 16 c + g + 8 h, inputs (the tile's first) + 2 t + 8 w and + 1. So the lane's 32-bit
//       word holds, byte by byte, the four A-fragment registers of mma.m16n8k16 (A row = output inside the strip,
//       A column = input inside the tile) in the instruction's order.
//   bytes 256..271  the block's scales: byte 2 g + h = weight_scale of output 16 c + g + 8 h, input group j
// A TP8 slice of w1 / w3 (N = 384, K = 3584) and of w2 (N = 3584, K = 384) both take 731,136 bytes, exactly the
// checkpoint's bytes of that slice. One k step (32 inputs) of all strips is contiguous ((N / 16) x 272 bytes), and so
// are the strips c0 .. c1 of one k step; 272 = 17 x 16, so both can be bulk-copied (16-byte units).
//
// Decode: a 256-entry table (mx4_lut_entry) gives the two elements of a checkpoint byte as bf16 x 2 with exponent
// fields 1..4 (0.5 -> 1, 1 and 1.5 -> 2, 2 and 3 -> 3, 4 and 6 -> 4); a zero stays zero (with its sign); bit 0 of a
// non-zero element is set (a flag in a mantissa bit the values never use). The scale s then adds (s - 2) << 7 to the
// exponent field of the non-zero elements and clears their flags in one multiply-add (mx4_scale):
//     p + (p & 0x00010001) * (((s - 2) << 7) - 1)
// The result is bit for bit bf16(code * 2^(s - 127)) for 2 <= s <= 252 (exponent fields 1 .. 254: no subnormal, no
// overflow, no carry into the sign or the neighbour half). tools/mx4_pack.py checks every scale byte of the model:
// a group with s = 0 is all zeros in the checkpoint's own dequant (the factor is +0.0) and is stored as zeros with
// their signs; any other value outside 2..252 is refused.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __CUDACC__
#define MX4_FN static __host__ __device__ __forceinline__
#else
#define MX4_FN static inline
#endif

#define MX4_BLK       272                  // bytes of a block (16 outputs x 32 inputs + 16 scales)
#define MX4_TILE      128                  // bytes of one 16 x 16 tile
#define MX4_SMIN      2                    // scale bytes the decode handles (exactly)
#define MX4_SMAX      252
#define MX4_FLAGS     0x00010001u          // the "non-zero" flags of a table entry's two elements
#define MX4_LUT_BYTES 1024                 // 256 entries x 4 bytes

// bf16 bits (exponent field 1..4, flag in bit 0) of one nibble
MX4_FN uint32_t mx4_half(uint32_t nib) {
    const uint32_t c = nib & 7u, s = (nib & 8u) << 12;
    if (!c) return s;
    return s | ((1u + (c >> 1)) << 7) | ((c >= 2u && (c & 1u)) ? 0x40u : 0u) | 1u;
}
// table entry of a checkpoint byte: low nibble in the low half
MX4_FN uint32_t mx4_lut_entry(uint32_t byte) { return mx4_half(byte & 15u) | (mx4_half(byte >> 4) << 16); }
// the scale term of a scale byte s, and its application to a table entry -> two exact bf16
MX4_FN uint32_t mx4_sk(uint32_t s) { return ((s - 2u) << 7) - 1u; }
MX4_FN uint32_t mx4_scale(uint32_t p, uint32_t sk) { return p + (p & MX4_FLAGS) * sk; }

MX4_FN size_t mx4_bytes(int k, int n) { return (size_t)(k >> 5) * (size_t)(n >> 4) * MX4_BLK; }
// byte offset of block (k step j, strip c) of a slice with nt = n / 16 strips
MX4_FN size_t mx4_blk(int j, int c, int nt) { return ((size_t)j * (size_t)nt + (size_t)c) * MX4_BLK; }
// where the element pair of (tile, lane, byte bp) of a block sits in the matrix: output row and first input
MX4_FN int mx4_row(int c, int lane, int bp) { return 16 * c + (lane >> 2) + 8 * (bp & 1); }
MX4_FN int mx4_col(int j, int tile, int lane, int bp) { return 32 * j + 16 * tile + 2 * (lane & 3) + 8 * (bp >> 1); }

// The strip kernels' input buffer (the mma's B fragments): [row group][k16 step][32 lanes][2 words]; lane L = 4 g + t
// holds row g of its group, word w = the inputs 16 q + 2 t + 8 w and + 1 of k16 step q (two bf16).
// mx4_xword = the 32-bit word index of the pair (row r of the unit; inputs kk and kk + 1, kk even, counted from the
// buffer's first input) in a buffer with NQ k16 steps a row group. The pair kk + 2 of the same row is 2 words on
// when kk is a multiple of 4.
MX4_FN int mx4_xword(int r, int kk, int NQ) {
    const int kq = kk & 15;
    return ((((r >> 3) * NQ + (kk >> 4)) * 32 + (r & 7) * 4 + ((kq & 7) >> 1)) << 1) + (kq >> 3);
}

// ---------------------------------------------------------------------------------------------------- host reference
// the checkpoint's dequant of one nibble: fp32 (code value) * fp32 (bits s << 23), rounded to bf16 (nearest even)
static inline uint16_t mx4_ref_bits(uint32_t nib, uint32_t s) {
    static const float val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = val[nib & 7u];
    if (nib & 8u) v = -v;
    const uint32_t sb = s << 23;
    float f; memcpy(&f, &sb, 4);
    const float p = v * f;
    uint32_t u; memcpy(&u, &p, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
// dense decode of an MX4T slice with the kernels' arithmetic: W [n][k] bf16 bits (torch layout [out][in])
static inline void mx4_dense(const uint8_t* blob, int k, int n, uint16_t* W) {
    const int nt = n >> 4, nk = k >> 5;
    for (int j = 0; j < nk; j++)
        for (int c = 0; c < nt; c++) {
            const uint8_t* b = blob + mx4_blk(j, c, nt);
            for (int tile = 0; tile < 2; tile++)
                for (int lane = 0; lane < 32; lane++)
                    for (int bp = 0; bp < 4; bp++) {
                        const uint32_t sc = b[256 + 2 * (lane >> 2) + (bp & 1)];
                        const uint32_t p = mx4_scale(mx4_lut_entry(b[tile * MX4_TILE + 4 * lane + bp]), mx4_sk(sc));
                        uint16_t* o = W + (size_t)mx4_row(c, lane, bp) * k + mx4_col(j, tile, lane, bp);
                        o[0] = (uint16_t)(p & 0xffffu); o[1] = (uint16_t)(p >> 16);
                    }
        }
}
