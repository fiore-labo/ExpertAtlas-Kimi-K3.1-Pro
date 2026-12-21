// dsa_dcp.h: DSA indexer under decode context parallelism (DCP), module A2 (kernels/dsa/dsa.cu). Description, exact
// semantics, timings: kernels/dsa/README.md, section "DCP". Design: (2, 3).
//
// A DCP group has D members (D = 1, 2, 4 or 8), member index j in [0, D). Positions are global token positions. The key
// cache keeps the layout of k31.h (pages of K31_DSA_PAGE = 64 positions, K31_DSA_PAGE_BYTES each); global page P = p / 64
// is owned by member P % D and stored in that member's cache at local page P / D, slot p % 64. The local index of an
// owned position is l = (P / D) * 64 + p % 64; it grows with p, so "ascending local index" = "ascending position".
// D = 1, j = 0 is today's layout: every call below then equals its k31.h counterpart bit for bit.
// Same rules as k31.h: graph-capturable, the position comes from device memory (*d_pos = position of row 0, row m is
// position *d_pos + m), grids do not depend on the context length, no host reads, no allocation, deterministic.
#pragma once
#include "k31.h"

#ifdef __cplusplus
extern "C" {
#endif

// Key cache of one layer and member: ceil(ceil(Cmax / 64) / D) pages (16-byte aligned).
size_t k31_dsa_cache_bytes_dcp(int Cmax, int D);
// Certified Box n Ball per-page bounds tail (288 B per 64-token physical page) appended behind each layer's key cache
// when k31_dsa_enable_bounds(npages) is enabled (npages = physical pages per layer cache; 0 = disabled).
size_t k31_dsa_bounds_bytes(int Cmax);
int k31_dsa_enable_bounds(int npages);
// Workspace of k31_dsa_select_local (one per stream; the workspace of k31_dsa_select for the local capacity
// ceil(ceil(Cmax / 64) / D) * 64, so <= k31_dsa_workspace_bytes(M, Cmax)): M <= 16, 256-byte aligned. Its contents
// on entry do not matter. Merge and sel_local need no workspace.
size_t k31_dsa_workspace_bytes_dcp(int M, int Cmax, int D);

// K1 with DCP stores: the same keys as k31_dsa_key_store / k31_dsa_key_append (identical bits), but only rows whose page
// is owned by j are written, at their local index; other rows are skipped (rows at or beyond Cmax as well).
// key_append_dcp: M <= 16, gates (if not NULL) are computed for every row as in k31_dsa_key_append.
int k31_dsa_key_store_dcp(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                          const int* d_pos, int Cmax, int D, int j, cudaStream_t stream);
int k31_dsa_key_append_dcp(const k31_dsa_params* p, const __nv_bfloat16* x, int ldx, int M, uint8_t* cache,
                           const int* d_pos, int Cmax, int D, int j, __nv_bfloat16* gates, void* ws, int* d_sync,
                           cudaStream_t stream);

// K3, local part: for row m (position pm = *d_pos + m) the exact top-2048 of the scores of the positions 0 .. pm that j
// owns, under the order of k31_dsa_select (score descending, then position ascending; -0 = +0), as GLOBAL positions
// cand_pos [M][2048] int32 in ascending position order, their keys cand_key [M][2048] uint32 (the order-preserving
// 32-bit image of the score: larger score = larger key; the score itself is bit-identical to k31_dsa_select's), and
// cand_count [M]. A row that sees <= 2048 owned positions returns all of them (scored as well when the row is sparse
// globally, i.e. min(pm + 1, Cmax) > 2048). Rows with min(pm + 1, Cmax) <= 2048 (dense rows of k31_dsa_select) are not
// scored: their owned positions with key 0. Slots >= cand_count: position -1, key 0 (consumers go by the count).
// M <= 16, Cmax <= 2^24, cache = this member's cache (k31_dsa_cache_bytes_dcp), ws: k31_dsa_workspace_bytes_dcp
// (scores of the last call readable at ws + K31_DSA_WS_SCORES, row stride = the local capacity, by local index).
// 4 launches (as k31_dsa_select); needs k31_dsa_init().
int k31_dsa_select_local(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D, int j,
                         int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count, void* ws, cudaStream_t stream);
int k31_dsa_select_local_tree(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D, int j,
                              const k31_tree_dev* d_tree, int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count,
                              void* ws, cudaStream_t stream);
// the same for M rows in 16-row groups in 4 launches (prefill: one batch instead of a call per 16 rows;
// identical results). Group g's queries at qbuf + 16 g rows, d_pos[g] = the position of its first row, pos_last = the
// position of the last row (host; sizes the row stride). Output row r of the batch -> row (orow0 + r) of a member-major
// layout of orows rows a member: cand_pos / cand_key + k * ostr + row * 2048 and cand_count + k * cstr + row (elements;
// ostr, cstr >= 0). ws / ws_bytes: any workspace holding the batch (k31_dsa_select_local_rows rows; the call fails with
// K31_ERR_ARG otherwise).
int k31_dsa_select_local_batch(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int pos_last, int Cmax,
                               int D, int j, int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count, int orow0,
                               int orows, long long ostr, long long cstr, void* ws, size_t ws_bytes, cudaStream_t stream);
// how many rows (a multiple of 16) one k31_dsa_select_local_batch can take in ws_bytes when its last row is at pos_last
int k31_dsa_select_local_rows(int pos_last, int Cmax, int D, int j, size_t ws_bytes);
// bytes a row of such a batch keeps in the workspace between its kernels (scores, candidates, meta)
long long k31_dsa_select_local_row_bytes(int pos_last, int Cmax, int D, int j);

// K3, merge: the candidates of all D members, member-major: cand_pos / cand_key [D][M][2048], cand_count [D][M] (member
// k's lists as written by k31_dsa_select_local: ascending positions, disjoint between members). Output exactly what
// k31_dsa_select returns for these rows: sel [M][2048] ascending positions, count [M]; rows with pm + 1 <= 2048 get
// 0 .. pm (count pm + 1, the rest -1); their candidate slots are read but not used (they must be allocated, contents
// arbitrary). Any M >= 1 (one 1024-thread block per row, so the prefill can merge all rows of a chunk in one call);
// D in {1, 2, 4, 8}. ws: unused (may be NULL). One launch. cand_pos / cand_key 16-byte aligned.
int k31_dsa_select_merge(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D, int M,
                         int32_t* sel, int32_t* count, const int* d_pos, void* ws, cudaStream_t stream);
int k31_dsa_select_merge_tree(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D, int M,
                              const k31_tree_dev* d_tree, int32_t* sel, int32_t* count, const int* d_pos, void* ws,
                              cudaStream_t stream);
// Zero-copy packed RoCE gather buffer form: member k's block starts at (const char*)pack_r + k * pack_stride_bytes and
// holds [pos (ld_rows * 2048 int32) | key (ld_rows * 2048 uint32) | count (ld_rows int32) | ...]. pack_r and
// pack_stride_bytes must be 16-byte aligned. Eliminates all 3 cudaMemcpy2DAsync unpack launches per MLA layer.
int k31_dsa_select_merge_packed_tree(const void* pack_r, size_t pack_stride_bytes, int D, int M,
                                     const k31_tree_dev* d_tree, int32_t* sel, int32_t* count, const int* d_pos,
                                     void* ws, cudaStream_t stream);
int k31_dsa_select_merge_packed_ld(const void* pack_r, size_t pack_stride_bytes, int D, int M, int ld_rows,
                                   int32_t* sel, int32_t* count, const int* d_pos, void* ws, cudaStream_t stream);
int k31_dsa_select_merge_packed_blk(const void* pack_r, size_t pack_stride_bytes, int D, int M, int ld_rows,
                                    int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                                    cudaStream_t stream);
// The same with a member stride: member k's candidates of row r at (k * ld_rows + r) * 2048, its count at
// k * ld_rows + r (M <= ld_rows; k31_dsa_select_merge = the case ld_rows == M). E.g. 16-row groups of a member's block
// of prefill rows: cand_* + g * 16 * 2048, cand_count + g * 16, ld_rows = the block's row count, d_pos = the group's.
int k31_dsa_select_merge_ld(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D, int M,
                            int ld_rows, int32_t* sel, int32_t* count, const int* d_pos, void* ws, cudaStream_t stream);

// Block descriptor forms (the batched decode's blocks, host/fwd.h mb_blk): d_blk = device int[2] {r0, n},
// read by the kernels: the call is the n-row call (n <= M, M = the launch bound, <= 16) on rows r0 .. r0 + n - 1 of its
// row-indexed inputs and outputs, which are given at row 0 (a: rows of lda; qbuf: rows of K31_DSA_Q_BYTES; cand_* / sel /
// count: rows of 2048 / 1, member stride ld_rows rows for the merge); d_pos = the position of row r0. Results bit for
// bit those of the plain call with M = n on the shifted pointers; rows n .. M - 1 of the launch write nothing. The
// grids and the workspace layout follow M (one graph node for any (r0, n)); same workspace as the plain call for M.
int k31_dsa_key_store_dcp_blk(const k31_dsa_params* p, const __nv_bfloat16* a, int lda, int M, uint8_t* cache,
                              const int* d_pos, int Cmax, int D, int j, const int* d_blk, cudaStream_t stream);
int k31_dsa_select_local_blk(const void* qbuf, int M, const uint8_t* cache, const int* d_pos, int Cmax, int D, int j,
                             int32_t* cand_pos, uint32_t* cand_key, int32_t* cand_count, const int* d_blk, void* ws,
                             cudaStream_t stream);
int k31_dsa_select_merge_blk(const int32_t* cand_pos, const uint32_t* cand_key, const int32_t* cand_count, int D, int M,
                             int ld_rows, int32_t* sel, int32_t* count, const int* d_pos, const int* d_blk,
                             cudaStream_t stream);

// Per-member filter of a selection for the attention over the local shard: for every row m of sel [M][sel_ld] (the first
// count[m] entries, ascending positions, as written by k31_dsa_select / k31_dsa_select_merge), the entries whose page is
// owned by j, as local indices (P / D) * 64 + p % 64 in ascending order: sel_local [M][2048], count_local [M], the rest
// -1. Any M >= 1; sel_ld >= 2048 and a multiple of 4, sel / sel_local 16-byte aligned. One launch.
int k31_dsa_sel_local(const int32_t* sel, const int32_t* count, int M, int sel_ld, int D, int j, int32_t* sel_local,
                      int32_t* count_local, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
