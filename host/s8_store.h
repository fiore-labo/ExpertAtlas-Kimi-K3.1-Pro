// host/s8_store.h: Universal Slice-8 (IR = 384) Canonical Cache, Distributed Startup Slicer,
// Peer-to-Peer RoCE Completer, and 3-Tier Lossless Verifier.
//
// Design:
//   - Every fleet topology (TP8, TP8 + Pendant 1..8, TP4, TP2) is an exact multiple of Slice-8 (s in 0..7, IR = 384).
//   - First-time boot requires ONLY un-sliced Hugging Face weights (on rank 0, NAS, or sharded across any ranks).
//   - Slices are cut in memory, round-trip verified bit-for-bit against the un-sliced source tensors, tagged with
//     64-bit hardware CRC32C-pair + SHA-256 footers inside 4K-aligned O_DIRECT records, scattered over 200GbE RoCE
//     (NCCL), verified again on arrival, and committed atomically (.tmp -> fdatasync -> rename).
//   - Subsequent boots with the same configuration open everything O_RDONLY: 0 bytes redistributed, 0 bytes written.
//   - Changing node counts reuses existing Slice-8 files via P2P RoCE transfer before touching un-sliced sources.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include "k31.h"
#include "comm.h"

#define K31_S8_ALIGN         4096
#define K31_S8_NSLICES       8

// EXL3-1 Slice-8 record geometry (D = 3584, IR = 384, K = 1): 132 * 4096 = 540,672 B (payload 539,904 = 2109 * 256 B)
#define K31_S8_X1_TR_B       172032u     // (3584/16) * (384/16) * (16*1) * 2
#define K31_S8_X1_SU_D_B     7168u       // 3584 * 2
#define K31_S8_X1_SV_I_B     768u        // 384 * 2
#define K31_S8_X1_PAYLOAD_B  539904u     // 3 * 172032 + 3 * (7168 + 768)
#define K31_S8_X1_RECORD_B   540672u     // 132 * 4096 B (768 B trailing room for s8_rec_tail)

#define K31_S8_X1_OFF_TR0    0u
#define K31_S8_X1_OFF_TR1    172032u
#define K31_S8_X1_OFF_TR2    344064u
#define K31_S8_X1_OFF_SU0    516096u
#define K31_S8_X1_OFF_SV0    523264u
#define K31_S8_X1_OFF_SU1    524032u
#define K31_S8_X1_OFF_SV1    531200u
#define K31_S8_X1_OFF_SU2    531968u
#define K31_S8_X1_OFF_SV2    532736u

// Compact TP4 Half-1 EXL3-1 payload (deduplicates bit-identical full-D SU0/SU1/SV2 [3 * 7,168 = 21,504 B] from Half-0):
//   [TR0..TR2: 516,096 B][SV0: 768 B][SV1: 768 B][SU2: 768 B] = 518,400 B (exact 2,025 * 256 B alignment)
#define K31_S8_X1_CH1_OFF_SV0   516096u
#define K31_S8_X1_CH1_OFF_SV1   516864u
#define K31_S8_X1_CH1_OFF_SU2   517632u
#define K31_S8_X1_COMPACT_H1_B  518400u
#define K31_S8_H1_DEDUP_SAVED_B 21504u

// EXL3-2 Slice-8 record geometry (D = 3584, IR = 384, K = 2): 258 * 4096 = 1,056,768 B
#define K31_S8_X2_TR_B       344064u     // (3584/16) * (384/16) * (16*2) * 2
#define K31_S8_X2_SU_D_B     7168u       // 3584 * 2
#define K31_S8_X2_SV_I_B     768u        // 384 * 2
#define K31_S8_X2_PAYLOAD_B  1056000u    // 3 * 344064 + 3 * (7168 + 768)
#define K31_S8_X2_RECORD_B   1056768u    // 258 * 4096 B (768 B trailing room for s8_rec_tail)

#define K31_S8_X2_OFF_TR0    0u
#define K31_S8_X2_OFF_TR1    344064u
#define K31_S8_X2_OFF_TR2    688128u
#define K31_S8_X2_OFF_SU0    1032192u
#define K31_S8_X2_OFF_SV0    1039360u
#define K31_S8_X2_OFF_SU1    1040128u
#define K31_S8_X2_OFF_SV1    1047296u
#define K31_S8_X2_OFF_SU2    1048064u
#define K31_S8_X2_OFF_SV2    1048832u

// Compact TP4 Half-1 EXL3-2 payload (deduplicates bit-identical full-D SU0/SU1/SV2 [3 * 7,168 = 21,504 B] from Half-0):
//   [TR0..TR2: 1,032,192 B][SV0: 768 B][SV1: 768 B][SU2: 768 B] = 1,034,496 B (exact 4,041 * 256 B alignment)
#define K31_S8_X2_CH1_OFF_SV0   1032192u
#define K31_S8_X2_CH1_OFF_SV1   1032960u
#define K31_S8_X2_CH1_OFF_SU2   1033728u
#define K31_S8_X2_COMPACT_H1_B  1034496u

// EXL3-3 Slice-8 record geometry (D = 3584, IR = 384, K = 3): exact 1.500000 MiB = 384 * 4096 B!
#define K31_S8_X3_TR_B       516096u     // (3584/16) * (384/16) * (16*3) * 2
#define K31_S8_X3_SU_D_B     7168u       // 3584 * 2
#define K31_S8_X3_SV_I_B     768u        // 384 * 2
#define K31_S8_X3_PAYLOAD_B  1572096u    // 3 * 516096 + 3 * (7168 + 768)
#define K31_S8_X3_RECORD_B   1572864u    // 384 * 4096 B (768 B trailing room for s8_rec_tail)

// Offsets within an EXL3-3 Slice-8 record (j = 0: w1, 1: w3, 2: w2; every offset is a multiple of 256 B)
#define K31_S8_X3_OFF_TR0    0u
#define K31_S8_X3_OFF_TR1    516096u
#define K31_S8_X3_OFF_TR2    1032192u
#define K31_S8_X3_OFF_SU0    1548288u
#define K31_S8_X3_OFF_SV0    1555456u
#define K31_S8_X3_OFF_SU1    1556224u
#define K31_S8_X3_OFF_SV1    1563392u
#define K31_S8_X3_OFF_SU2    1564160u
#define K31_S8_X3_OFF_SV2    1564928u

// MXFP4 Slice-8 record geometry (D = 3584, IR = 384): 3 * 731,136 B = 2,193,408 B -> 536 * 4096 = 2,195,456 B
#define K31_S8_MX4_MAT_B     731136u     // (3584/32) * (384/16) * 272
#define K31_S8_MX4_PAYLOAD_B 2193408u    // 3 * 731136 (j = 0: w1, 1: w3, 2: w2)
#define K31_S8_MX4_RECORD_B  2195456u    // 536 * 4096 B (2048 B trailing room for s8_rec_tail)

// 1-bit ARQ (res_k = 1, trellis mcg, gn = 128) Slice-8 record geometry (D = 3584, IR = 384):
//   w1.d1, w3.d1: [3, 224, 8, 16] i16 = 172,032 B; w2.d1: [28, 24, 8, 16] i16 = 172,032 B
//   w1.d1s, w3.d1s: [3, 28, 1] f16 = 168 B;        w2.d1s: [28, 3, 1] f16 = 168 B
#define K31_S8_R1_D1_B       172032u
#define K31_S8_R1_D1S_B      168u
#define K31_S8_R1_OFF_W1_D1  0u
#define K31_S8_R1_OFF_W3_D1  172032u
#define K31_S8_R1_OFF_W2_D1  344064u
#define K31_S8_R1_OFF_W1_D1S 516096u
#define K31_S8_R1_OFF_W3_D1S 516264u
#define K31_S8_R1_OFF_W2_D1S 516432u
#define K31_S8_R1_PAYLOAD_B  516600u     // 3 * 172032 + 3 * 168
#define K31_S8_R1_RECORD_B   524288u     // 128 * 4096 B = 512 KiB (7688 B trailing room for s8_rec_tail)

// 2-bit ARQ Direct R2 (res_k = 2, trellis mcg, gn = 128) Slice-8 record geometry (D = 3584, IR = 384):
//   w1.r2, w3.r2: [3, 224, 8, 32] i16 = 344,064 B; w2.r2: [28, 24, 8, 32] i16 = 344,064 B
//   w1.r2s, w3.r2s: [3, 28, 1] f16 = 168 B;        w2.r2s: [28, 3, 1] f16 = 168 B
#define K31_S8_R2_DAT_B      344064u
#define K31_S8_R2_SC_B       168u
#define K31_S8_R2_OFF_W1_R2  0u
#define K31_S8_R2_OFF_W3_R2  344064u
#define K31_S8_R2_OFF_W2_R2  688128u
#define K31_S8_R2_OFF_W1_R2S 1032192u
#define K31_S8_R2_OFF_W3_R2S 1032360u
#define K31_S8_R2_OFF_W2_R2S 1032528u
#define K31_S8_R2_PAYLOAD_B  1032696u    // 3 * 344064 + 3 * 168
#define K31_S8_R2_RECORD_B   1036288u    // 253 * 4096 B (3592 B trailing room for s8_rec_tail)

// Embedded 64-byte integrity footer stored at payload_bytes inside every 4K-aligned EXL3-3 / MXFP4 record.
struct __attribute__((packed)) s8_rec_tail {
    char     magic[8];       // "K31S8X3" or "K31S8MX" (NUL-padded)
    uint16_t layer;          // 1..92
    uint16_t expert;         // 0..895
    uint16_t slice;          // 0..7
    uint16_t bits;           // 3 (EXL3-3) or 4 (MXFP4)
    uint64_t crc64;          // dual-seed Castagnoli CRC32C over [0 .. payload_bytes)
    uint8_t  sha256[32];     // SHA-256 of [0 .. payload_bytes) for EXL3-3, or of canon(wp_slice, sc_slice) for MXFP4
    uint64_t reserved;
};

// 4096-byte file footer at offset n_experts * K31_S8_X3_RECORD_B of s<t>/x3/L{L:02d}.s8
struct __attribute__((packed)) s8_x3_file_ftr {
    char     magic[8];       // "K31S8FT"
    uint32_t layer;
    uint32_t slice;
    uint32_t n_experts;      // 896 (or subset in unit tests)
    uint32_t flags;
    uint64_t xor_crc64;      // XOR of rotl64(rec_crc64, e & 63) over all records
    uint64_t ftr_crc64;      // s8_crc64 over first 32 bytes of this footer
    uint8_t  pad[4056];
};

// 4096-byte directory header at offset 0 of s<t>/mx4/L{L:02d}.s8
struct __attribute__((packed)) s8_mx4_file_hdr {
    char     magic[8];       // "K31MXDR"
    uint32_t layer;
    uint32_t slice;
    uint32_t n_experts;      // 896
    uint32_t n_stored;       // number of 4K-aligned records following this 4096-B header
    uint64_t hdr_crc64;      // s8_crc64 over magic..n_stored + slot_of_exp[896] (computed with hdr_crc64 = 0)
    int32_t  slot_of_exp[K31_E]; // -1 if absent, >= 0 => record at 4096 + slot * K31_S8_MX4_RECORD_B
    uint8_t  pad[480];
};

// ---- Fast hardware-accelerated 64-bit CRC32C-pair & FIPS-180-4 SHA-256 ----
uint64_t s8_crc64(const void* data, size_t len);
void     s8_sha256(const void* data, size_t len, uint8_t out32[32]);

// ---- Record builders, pointer binders & inline verifiers ----
k31_moe_expert s8_x1_expert_from_rec(const void* dev_rec_base);
k31_moe_expert s8_x2_expert_from_rec(const void* dev_rec_base);
k31_moe_expert s8_x3_expert_from_rec(const void* dev_rec_base);
k31_moe_expert s8_mx4_expert_from_rec(const void* dev_rec_base);
void           s8_pack_x1_compact_h1(void* dst_compact_h1, const void* src_full_rec);
void           s8_pack_x2_compact_h1(void* dst_compact_h1, const void* src_full_rec);
k31_moe_expert s8_x1_expert_from_compact_h1(const void* dev_h1_compact, const void* dev_h0_full);
k31_moe_expert s8_x2_expert_from_compact_h1(const void* dev_h1_compact, const void* dev_h0_full);

// Verify a single 4K-aligned EXL3-1, EXL3-2, EXL3-3, MXFP4, R1, or R2 record read from disk / network (checks magic, L, e, s, and crc64).
// Returns 0 on exact match, -1 on corruption / mismatch.
int s8_verify_x1_record(const void* rec, int expect_L, int expect_e, int expect_s);
int s8_verify_x2_record(const void* rec, int expect_L, int expect_e, int expect_s);
int s8_verify_x3_record(const void* rec, int expect_L, int expect_e, int expect_s);
int s8_verify_mx4_record(const void* rec, int expect_L, int expect_e, int expect_s);
int s8_verify_r1_record(const void* rec, int expect_L, int expect_e, int expect_s);
int s8_verify_r2_record(const void* rec, int expect_L, int expect_e, int expect_s);

// ---- Bijective MXFP4 MX4T pack / canon / unpack & EXL3-3 lossless slice / join ----
// Canonicalize (wp [N, K/2], sc [N, K/32]) in place (scale==0 -> wp &= 0x88, sc = 127; fails if scale==1 or >252)
// and pack into MX4T block order [(K/32) * (N/16) * 272].
int  s8_mx4_canon_and_pack(const uint8_t* wp_in, const uint8_t* sc_in, int N, int K,
                           uint8_t* wp_canon_out, uint8_t* sc_canon_out, uint8_t* mx4t_out);
void s8_mx4_unpack(const uint8_t* mx4t_in, int N, int K, uint8_t* wp_out, uint8_t* sc_out);

// Slice one whole un-sliced EXL3-3 expert (w1, w2, w3 each whole [3584,3072] or [3072,3584], K=3) into 8 Slice-8 records
// out_recs[s * K31_S8_X3_RECORD_B] (s=0..7), populate footers, and when verify_roundtrip != 0 re-join all 8 slices in
// memory and compare byte-for-byte with the whole source buffers!
int s8_slice_x1_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip);
int s8_verify_x1_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv);

int s8_slice_x2_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip);
int s8_verify_x2_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv);

int s8_slice_x3_expert(int L, int e,
                       const void* w1_tr, const void* w1_su, const void* w1_sv,
                       const void* w2_tr, const void* w2_su, const void* w2_sv,
                       const void* w3_tr, const void* w3_su, const void* w3_sv,
                       uint8_t* out_recs_8, int verify_roundtrip);

// Slice one whole un-sliced MXFP4 expert (w1, w2, w3 packed + scale) into 8 Slice-8 records out_recs[s * K31_S8_MX4_RECORD_B],
// populate footers (with SHA-256 of canonicalized source slice), and when verify_roundtrip != 0 unpack all 8 MX4T records
// and verify byte-for-byte equality against canonicalized whole source!
int s8_slice_mx4_expert(int L, int e,
                        const uint8_t* w1_wp, const uint8_t* w1_sc,
                        const uint8_t* w2_wp, const uint8_t* w2_sc,
                        const uint8_t* w3_wp, const uint8_t* w3_sc,
                        uint8_t* out_recs_8, int verify_roundtrip);

// Re-join 8 Slice-8 EXL3-3 or MXFP4 records from disk/memory and compare byte-for-byte against un-sliced source tensors.
int s8_verify_x3_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_tr, const void* w1_su, const void* w1_sv,
                             const void* w2_tr, const void* w2_su, const void* w2_sv,
                             const void* w3_tr, const void* w3_su, const void* w3_sv);
int s8_verify_mx4_roundtrip_8(int L, int e, const uint8_t* recs_8,
                              const uint8_t* w1_wp, const uint8_t* w1_sc,
                              const uint8_t* w2_wp, const uint8_t* w2_sc,
                              const uint8_t* w3_wp, const uint8_t* w3_sc);

// Slice one whole un-sliced 1-bit ARQ expert (w1, w2, w3 d1 + d1s, res_k=1 trellis gn=128) into 8 Slice-8 records
// out_recs_8[s * K31_S8_R1_RECORD_B], stamp CRC64 + SHA-256 footers, and when verify_roundtrip != 0 re-join all 8 slices
// in memory and compare byte-for-byte against all 6 whole source tensors!
int s8_slice_r1_expert(int L, int e,
                       const void* w1_d1, const void* w1_d1s,
                       const void* w2_d1, const void* w2_d1s,
                       const void* w3_d1, const void* w3_d1s,
                       uint8_t* out_recs_8, int verify_roundtrip);
int s8_verify_r1_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_d1, const void* w1_d1s,
                             const void* w2_d1, const void* w2_d1s,
                             const void* w3_d1, const void* w3_d1s);

// Slice one whole un-sliced 2-bit ARQ Direct R2 expert (w1, w2, w3 r2 + r2s, res_k=2 trellis gn=128) into 8 Slice-8 records
// out_recs_8[s * K31_S8_R2_RECORD_B], stamp CRC64 + SHA-256 footers, and when verify_roundtrip != 0 re-join all 8 slices
// in memory and compare byte-for-byte against all 6 whole source tensors!
int s8_slice_r2_expert(int L, int e,
                       const void* w1_r2, const void* w1_r2s,
                       const void* w2_r2, const void* w2_r2s,
                       const void* w3_r2, const void* w3_r2s,
                       uint8_t* out_recs_8, int verify_roundtrip);
int s8_verify_r2_roundtrip_8(int L, int e, const uint8_t* recs_8,
                             const void* w1_r2, const void* w1_r2s,
                             const void* w2_r2, const void* w2_r2s,
                             const void* w3_r2, const void* w3_r2s);

// ---- Distributed Startup Bootstrap & Post-Hoc Verifier ----
struct s8_boot_stats {
    uint64_t p2p_bytes;         // bytes copied from peer Slice-8 caches (0 on warm same-config boot)
    uint64_t sliced_bytes;      // bytes newly sliced from un-sliced HF sources (0 on warm boot)
    uint64_t disk_written;      // bytes written to local NVMe cache (0 on warm boot -> pure O_RDONLY)
    int      ne_cached_hit;     // 1 if non-expert slice was already ready
    int      x3_layers_hit;     // count of EXL3-3 (or EXL3-2 when K31_S8_BASE_BITS=2) layers already ready locally
    int      mx4_layers_hit;    // count of MXFP4 layers already covering all wanted experts locally
    int      r1_layers_hit;     // count of 1-bit ARQ layers already covering all wanted experts locally
    int      r2_layers_hit;     // count of 2-bit ARQ (Direct R2) layers already covering all wanted experts locally
};

// Ensure this rank's required Slice-8 directories (<cache_dir>/s<s>/{ne,x3,mx4}) are complete and verified.
//   - cache_dir: local NVMe cache root (e.g. /w/s8_cache).
//   - src_dirs: colon-separated search paths for un-sliced HF weights on this node (may be empty on worker nodes
//     if sources live on other nodes, or sharded across nodes!).
//   - mx4_want_u8: optional [K31_LAYERS * K31_E] mask of MXFP4 experts to ensure in s<s>/mx4/ (if NULL, auto-builds
//     from K31_XMIX + K31_S8_MX4_CACHE_TOP using Soft-Pin scores).
//   - n_layers_limit / n_experts_limit: 92 / 896 in production (smaller allowed in unit tests).
int s8_bootstrap(k31_comm* comm, const char* cache_dir, const char* src_dirs,
                 const uint8_t* mx4_want_u8, int long_ctx,
                 int n_layers_limit, int n_experts_limit, s8_boot_stats* stats_out);

// Post-hoc full round-trip check of cached s0..s7 against un-sliced source files across the communicator.
int s8_verify_cluster_against_source(k31_comm* comm, const char* cache_dir, const char* src_dirs,
                                     int layer_lo, int layer_hi);

// Pure-CPU single-layer EXL3-1 (x1) Slice-8 slicer with inline 8-slice lossless round-trip verification & K31S8FT footer.
int s8_slice_x1_layer_local(const char* src_dir, const char* cache_dir, int L, int nth);
