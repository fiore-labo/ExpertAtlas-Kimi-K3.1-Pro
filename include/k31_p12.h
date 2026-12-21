// k31_p12.h: BF16 weight matrices in a lossless 12-bit form ("P12"; kernels/linear/p12.cu, p12_host.cpp).
//
// Why: a decode step reads every non-expert matrix once, and with BF16 non-experts that read (14.5 GB a step) sets the
// step time. P12 holds the same values in 12.03 bits a weight instead of 16: 25 % fewer bytes to read, and as much
// less device memory. Every weight is exactly the BF16 weight (pack -> unpack gives the same bits).
//
// Form of a matrix W [n][k] (bf16, row-major, k a multiple of 256, k <= 65536):
//   a weight is the 12-bit code  s:1 | e:4 | m:7  (bits 11 | 10..7 | 6..0): sign, exponent step, mantissa.
//       bf16 exponent field = B - 15 + e, B = the base of the weight's group (one byte a group, at least 15), e = 1..15.
//       B is the largest exponent field of the group when all its non-zero weights fit the 15 steps below it; else
//       the top of the 15-step window that holds the most of them (a group with a few far larger weights keeps the
//       many ordinary ones in the form). e = 0 is the escape: the code is 0, the kernel takes the weight as +0 in the
//       main walk, and the real bf16 bits stand in the exception list (zeros, denormals, weights more than 2^14 below
//       the base or above it: about 1 in 10^4).
//   group = one row's 256-column chunk c (columns 256 c .. 256 c + 255): base[i * (k / 256) + c] = B (one byte).
//   data: per row i and chunk c 384 bytes at (i * (k / 256) + c) * 384. Lane l (0..31) owns the columns
//       256 c + 8 l + t, t = 0..7 (the decomposition of k31_bf16_linear): its 96 bits (code t at bits 12 t ..) are
//       the little-endian words w0 w1 w2 with w0 w1 at byte 8 l and w2 at byte 256 + 4 l of the 384. So the 32 lanes
//       of a warp read one 256-byte and one 128-byte run, both coalesced and aligned.
//   exceptions: exc_ptr[n + 1] and exc[exc_ptr[n]], row by row, ascending column: (raw bf16 bits << 16) | column.
//
// k31_p12_linear (M <= 16 rows, decode / verify): out[m][i] = sum_j x[m][j] W[i][j] in fp32, as bf16 (round to nearest
// even) or as fp32. Sum order, deterministic and the same for every M, stride and block decomposition:
//   per lane l one FMA chain from +0 over its columns j = 256 c + 8 l + t in ascending order with the weights of the
//   main walk (an escaped weight enters as +0), then the row's exceptions whose column belongs to the lane, in
//   ascending column, with their real weights; then the 32 lane sums by the xor-shuffle tree (16, 8, 4, 2, 1).
//   (k31_bf16_linear's order plus the exception steps. A row without a non-zero exception gives k31_bf16_linear's
//   bits; in a row with one, that weight's term enters at the end of its lane's chain instead of at its column, so
//   the fp32 sum can differ in its last bit: a few percent of the fp32 sums, about 1 bf16 output in 10^5 for
//   bell-shaped weights. Results differ from cuBLAS at rounding level, as k31_bf16_linear's do.)
// k31_p12_unpack: the matrix as bf16 [n][k] row-major with row stride ld (elements) for the paths that need the dense
// matrix (prefill GEMMs): the main walk's weights, then the exceptions patched in. Exactly the packed BF16 bits.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define K31_P12_CHUNK      256      // columns of a group
#define K31_P12_CHUNK_B    384      // bytes of a group
#define K31_P12_MAXM       16

typedef struct {
    const uint8_t* data;        // n * (k / 256) * 384 bytes, 128-byte aligned
    const uint8_t* base;        // n * (k / 256) bytes
    const uint32_t* exc_ptr;    // n + 1
    const uint32_t* exc;        // n_exc entries (may be null when there is none)
    int n, k;
    uint32_t n_exc;             // = exc_ptr[n] (the host knows it; the device calls check exc against it)
} k31_p12_mat;

#ifdef __cplusplus
extern "C" {
#endif
// ---- host side (host/p12_host.cpp; plain C++, no GPU)
static inline size_t k31_p12_data_bytes(int n, int k) { return (size_t)n * (size_t)(k / K31_P12_CHUNK) * K31_P12_CHUNK_B; }
static inline size_t k31_p12_base_bytes(int n, int k) { return (size_t)n * (size_t)(k / K31_P12_CHUNK); }
// number of exceptions of W [n][k] (bf16 bits, row stride k); -1 for a bad shape
long long k31_p12_count_exc(const uint16_t* W, int n, int k);
// pack W: data [k31_p12_data_bytes], base [k31_p12_base_bytes], exc_ptr [n + 1], exc [k31_p12_count_exc]. 0 = ok
int k31_p12_pack_host(const uint16_t* W, int n, int k, uint8_t* data, uint8_t* base, uint32_t* exc_ptr, uint32_t* exc);
// the packed matrix back as bf16 bits [n][k] (host pointers in p). 0 = ok
int k31_p12_unpack_host(const k31_p12_mat* p, uint16_t* W);
// the main walk's weight of (row i, column j) as fp32 bits (an escape gives 0): what the kernel multiplies with
uint32_t k31_p12_main_bits(const k31_p12_mat* p, int i, int j);

// ---- device side (p12.cu). The pointers in w are device pointers. Return K31_OK / K31_ERR_* (k31.h)
// out: bf16 [M][ld_out] (out_f32 = 0) or fp32 [M][ld_out] (1). x: bf16 rows of stride ldx (multiple of 8, >= k),
// 16-byte aligned. 1 <= M <= 16. One launch, no workspace, never synchronizes, graph-capturable; the first call sets a
// kernel attribute (call k31_p12_init before a graph capture).
int k31_p12_init(void);
int k31_p12_linear(const __nv_bfloat16* x, int ldx, const k31_p12_mat* w, int M, void* out, int ld_out, int out_f32,
                   cudaStream_t stream);
// dst [n][ld] bf16 (ld >= k, ld a multiple of 8, dst 16-byte aligned): two launches on the stream (walk, then patch)
int k31_p12_unpack(const k31_p12_mat* w, __nv_bfloat16* dst, int ld, cudaStream_t stream);
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <vector>
// host (host/p12_host.cpp): pack W [n][k] with `threads` threads into one blob laid out for a single device allocation,
// [data | base | exc_ptr | exc], each part at a 256-byte boundary of the blob: off[4] = the parts' byte offsets, *n_exc
// = the number of exceptions. The bytes are those of k31_p12_pack_host (the row ranges are packed side by side and
// their lists joined). verify != 0: every row range is unpacked again and compared with W. 0 = ok, -1 = bad arguments,
// -2 = the round trip differs (never seen; the loader stops on it).
int k31_p12_pack_blob(const uint16_t* W, int n, int k, int threads, int verify, std::vector<uint8_t>* blob, size_t off[4], uint32_t* n_exc);
#endif
