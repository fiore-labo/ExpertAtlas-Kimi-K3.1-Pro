// mla_absorbed.cu: k31 MLA decode / verify (T <= 16) over a latent cache, kv_b absorbed (A3). Own code.
// See kernels/mla/README.md ("Absorbed decode") for the math, the rounding points and the cache layout.
//
//   cache  lat [Cmax][576] bf16 per MLA layer and rank: [0, 512) = kv_a_layernorm(kv_a[:, :512]), [512, 576) = kv_a's
//          64 tail ("rope", not rotated) columns, shared by all heads. Written by k31_mla_cache_append at *d_pos.
//   decode (one call = 4 kernels, every grid a function of T and Cmax only, so a captured graph serves every C):
//     1 mla_qabs_kernel     q_abs[t][h] = [ bf16(q_nope[t][h] . W_kb[h]) (512) | q_tail[t][h] (64) ]
//     2 mla_lat_attn_kernel rows r = 12 t + h (all heads and new rows share the latent keys): 64-key tile per block,
//                           S = q_abs . lat^T (576 dims, tensor cores), causal softmax (fp32, bf16 weights),
//                           O_part = P . lat[:, :512]; fp32 partials (m, l, o) per 64-key split
//     3 mla_lat_combine     O_lat[r] = sum_s w_s o_s / sum_s w_s l_s   (fp32)
//     4 mla_vproj_kernel    out[t][h*128 + d] = bf16(W_vb[h][d] . O_lat[12 t + h])   (fp32 dot products)
//   W_kb[h] = kv_b_proj.weight rows [256 h, 256 h + 128), W_vb[h] = rows [256 h + 128, 256 h + 256) of the TP8 slice
//   [3072, 512] (torch Linear [out, in] layout, used as stored).
//   indexed (DSA selection, long contexts): row t attends its own list sel[t][0 .. count[t]) of cache positions.
//     decode / verify (T <= 16): kernels 1, 3, 4 as above; kernel 2 = mla_idx_attn_kernel: block (split s, row t)
//       gathers the row's key tiles sel[t][64 j ..] (one bulk copy per cache row) for j in its tps tiles and folds them
//       with an online softmax in registers; T = 1: 32 blocks x 1 tile (the dense arithmetic, bit for bit),
//       T >= 2: ~48 blocks.
//     prefill (any T): per group of 96 rows (q_abs / o_lat stay in L2): mla_qabs_tc_kernel (tensor-core q absorption),
//       mla_idx_attn_kernel with one block per row over all 32 tiles (no partials; o_lat as bf16 hi / lo pairs),
//       mla_vproj_tc_kernel (tensor-core v projection of hi + lo).
//     union prefill (env K31_MLA_UNION = G, 2..4; default off): chunks of 48 G rows: q absorption, mla_union_build_kernel
//       (sorted union of the selections of G consecutive rows + a membership bit per row), mla_uni_attn_kernel (one
//       block per group: union tiles of 32 keys staged once for all 12 G (row, head) pairs, each pair masked to its own
//       selection), the per-row kernel for the groups the build sent back (little overlap, unsorted lists), v projection.
//   DCP (mla_dcp.h): the same kernels write the log-sum-exp of every (row, head) (one writer each: the T = 1 fused
//     combine, the split combine, the one-split attention block, the union block) and optionally an fp32 output; the
//     decode plan can spread the tiles by the rows' largest count (local lists of ~2048 / D slots).
#include "k31.h"
#include "mla_dev.cuh"
#include "mla_dcp.h"
#include "k31_mlat12.cuh"
#include <math.h>
#include <string.h>
#include <stdlib.h>

typedef __nv_bfloat16 bf16;

#define NH        K31_HEADS_R      // 12
#define DLAT      512
#define DQK       576              // latent + tail
#define DNOPE     128
#define DQ        192              // q head: 128 nope + 64 tail
#define AKV       64               // keys per attention block (one split)
#define LROW      (DQK + 8)        // smem row stride (elements) of q / latent tiles: 1168 B, conflict-free ldmatrix
#define PROW      (AKV + 8)        // P tile row stride: 144 B
#define ATT_SMEM  ((16 * LROW + AKV * LROW + 16 * PROW) * 2 + 2 * 4 * 16 * 4)   // 96,256 B: one block per SM
#define MAXT      16
#define ATT_GPB   4                // attention: row groups (16 rows) per block sharing one latent tile
#define MAXSPLIT  128              // dense path: at most 8192 visible positions
#define IDX_K     K31_MLA_TOPK     // 2048 selected positions per row
#define IDX_TILES (IDX_K / AKV)    // 32 key tiles per row
#define IDX_SMEM  (ATT_SMEM + AKV * 4)   // + the tile's 64 selected positions
#define IDX_CHUNK 96               // prefill: rows per launch group
#define IDX_LOOKAHEAD 1            // mla_idx_attn_kernel mode bits: L2 prefetch of the block's next tile,
#define IDX_BULK  2                //   gather by one bulk copy per row

// Test / benchmark knob (not for production): bit mask of the decode kernels to launch (1 qabs, 2 attn, 4 combine,
// 8 vproj); default all.
extern "C" { int k31_mla_dec_stages = 15; }
// Test / benchmark knobs: k31_mla_dec_prefetch 1 = kernel 1 asks the L2 for the latent cache rows (after its W_kb
// slice landed) and kernel 2 for W_vb (default);
// k31_mla_dec_pdl 1 = kernels 1..4 use programmatic dependent launch (default); k31_mla_dec_fuse 1 = for T = 1 one
// kernel does the split merge and the v projection (default).
extern "C" { int k31_mla_dec_prefetch = 1; int k31_mla_dec_pdl = 1; int k31_mla_dec_fuse = 1; }
// Test knobs of the indexed path: k31_mla_idx_tps > 0 forces the key tiles per block for T <= 16 (1 = the dense
// kernel's split structure: results equal k31_mla_decode_absorbed bit for bit on an identity selection);
// k31_mla_idx_chunk = prefill rows per launch group; k31_mla_idx_bulk 0 = gather by 16-byte cp.async instead of one
// bulk copy per row (same data, slower).
extern "C" { int k31_mla_idx_tps = 0; int k31_mla_idx_chunk = IDX_CHUNK; int k31_mla_idx_bulk = 1; }
// Union gather of the prefill entry: k31_mla_union = G (2..4) groups G consecutive rows (-1: from env K31_MLA_UNION at
// the first call, default 0 = per-row kernel only). k31_mla_union_cost[G] = cost of one 32-key union tile relative to
// one 64-key per-row tile, x256; a chunk takes the union kernel iff sum ceil(union / 32) * cost <= sum 256 * (per-row
// tiles) over its groups (uni_mode), i.e. for full lists iff the union ratio |U| / (2048 G) <= 128 / cost. Groups whose
// largest position is >= k31_mla_union_far use k31_mla_union_cost_far[G] instead (per-row gathers then come from DRAM,
// where the union path wins even without overlap). Defaults from the timings in README: near G = 2 / 3 / 4:
// ratio <= 0.75 / 0.65 / 0.8, far: always. 0 = always union, a huge value = never (costs are clamped to 2^20).
// k31_mla_union_waves: union chunk = G * 48 * waves rows (48 groups = one block per SM per wave; 2 waves gave nothing).
extern "C" { int k31_mla_union = -1; int k31_mla_union_cost[5] = {256, 256, 171, 197, 160}; int k31_mla_union_waves = 1; }
extern "C" { int k31_mla_union_cost_far[5] = {128, 128, 128, 128, 128}; int k31_mla_union_far = 24576; }
// test knob: k31_mla_union_dbg bit 1 = the union kernel skips its gathers, bit 2 = its MMAs (timing breakdown only)
extern "C" { int k31_mla_union_dbg = 0; }
// DCP decode entries with one head block: 1 = the q absorption also asks the L2 for the W_vb rows (the v projection's
// blocks cannot start streaming them while the attention blocks hold the SMs); prefetch only, the results do not change
extern "C" { int k31_mla_dcp_vbpf = 1; }

// pool cache (k31_mla_set_pmap): the indexed paths read the latent cache through the page table (local row r ->
// physical row); the dense paths read a contiguous buffer (the dense region) and are not translated
__device__ const int* g_mla_pm = nullptr;
__device__ int g_mla_mlat12 = 0;
__device__ const bf16* g_mla_mlat12_spill = nullptr;
static __device__ __forceinline__ int mla_prow(int r) {
    const int* pm = g_mla_pm;
    return pm && r >= 0 ? (__ldg(pm + (r >> 6)) << 6) | (r & 63) : r;
}
static __device__ __forceinline__ const void* mla_lat_row_ptr(const bf16* lat, int pr) {
    return g_mla_mlat12 ? (const void*)((const uint8_t*)lat + (size_t)pr * MLAT12_ROW_BYTES)
                        : (const void*)(lat + (size_t)pr * DQK);
}
static __device__ __forceinline__ uint32_t mla_lat_row_bytes() {
    return g_mla_mlat12 ? MLAT12_ROW_BYTES : (DQK * 2);
}
// The selection of the indexed path, by value to the kernels (sel == 0: dense path).
typedef struct {
    const int32_t* sel;            // [T][sel_ld] positions, slots [0, cnt[t]) of row t
    const int32_t* cnt;            // [T]
    int sel_ld, Ccap;              // slots per row (>= 2048), cache capacity (positions outside [0, Ccap) are ignored)
    int tps, nsplit;               // key tiles per block, blocks per row
    int hilo;                      // nsplit = 1: o_lat as bf16 pairs hi / lo (prefill) instead of fp32
    const int32_t* uinfo;          // union prefill (K31_MLA_UNION): per group of ug rows [union size, lists valid,
    int ug;                        //   union cost, per-row cost] (uni_mode); 0: no union path
    // DCP entries (kernels/mla/mla_dcp.h); all 0 for the plain entries
    float* lse;                    // [T][12] natural log of the normalizer of each (row, head), -inf without keys
    int dyn;                       // decode: key tiles per block from the rows' largest count (idx_tps) instead of tps
    // DCP multi-block decode: head block hb (an extra grid index) uses q + hb qbs, kvb_w + hb wbs, out + hb obs,
    // lse + hb lbs (elements) and its own workspace section at + hb wsbs bytes; all 0 with one head block
    long long qbs, wbs, obs, lbs, wsbs;
    long long qabsbs;              // bytes between the head blocks' q_abs (workspace sections, or the latent core's input)
    long long qabs_mbs;            // optional (>0): bytes between members when each member packs 2 halves (DUAL=1)
    void* part;                    // DCP latent core: the combine writes the normalized o_lat of head block hb to
    int pf32;                      //   part + out_hb obs (elements, [12 T][512], fp32 if pf32 else bf16) instead of olat
    int deint_d;                   // optional (>0): combine maps hb -> (hb & 1) * deint_d + (hb >> 1)
    // DCP latent core with a block descriptor (k31_mla_dcp_core_args.blk): device {r0, n}; the kernels take
    // n (<= the launch T) rows from row r0 of qabs / sel / cnt / part / lse and the plan of n rows (core_plan)
    const int* blk;
} idx_sel;
static __device__ __forceinline__ void* hb_off(const void* p, int hb, long long bytes) {
    return (void*)((const char*)p + hb * bytes);
}
static __device__ __forceinline__ int idx_count(const idx_sel& x, int t) {
    const int c = x.cnt[t];
    return c < 0 ? 0 : (c > IDX_K ? IDX_K : c);
}
// key tiles per block of the decode plan (T rows): tps, or with dyn the fewest that cover the largest row's tiles with
// the plan's nsplit blocks per row (DCP local lists of ~2048 / D slots; equal to tps for full lists, since
// tps = ceil(32 / ns) and nsplit = ceil(32 / tps) give ceil(32 / nsplit) = tps for every ns of idx_plan)
static __device__ __forceinline__ int idx_tps(const idx_sel& x, int T) {
    if (!x.dyn) return x.tps;
    int mx = 0;
    for (int t = 0; t < T; ++t) mx = max(mx, idx_count(x, t));
    const int nt = (mx + AKV - 1) / AKV;
    return max(1, (nt + x.nsplit - 1) / x.nsplit);
}
// the latent core's decode plan for T rows (idx_plan without the test knob): blocks per row, key tiles per
// block. Host and device (a block descriptor's plan is made by the kernels from the device row count).
static __host__ __device__ __forceinline__ void core_plan(int T, int* nsplit, int* tps) {
    int ns = 48 / T;
    if (ns < 1) ns = 1;
    if (ns > IDX_TILES) ns = IDX_TILES;
    *tps = (IDX_TILES + ns - 1) / ns;
    *nsplit = (IDX_TILES + *tps - 1) / *tps;
}
// number of splits of row t that hold keys
static __device__ __forceinline__ int idx_nsplits(const idx_sel& x, int t, int tps) {
    return ((idx_count(x, t) + AKV - 1) / AKV + tps - 1) / tps;
}
// natural-log normalizer from the log2-domain running max m and the sum l of the (bf16) weights 2^(s - m) actually used:
// ln(2^m l) = (m + log2 l) ln 2; -inf when there was no key (l = 0)
static __device__ __forceinline__ float lse_of(float m, float l) {
    return l > 0.0f ? (m + log2f(l)) * 0.693147180559945309f : -INFINITY;
}
// union prefill: does group grp of the chunk's ng groups take the union kernel? One decision per chunk (mixed chunks
// schedule badly: big union blocks next to long per-row blocks): union iff the sum of the union costs <= the sum of
// the per-row costs over the groups with valid lists; a group with invalid lists always goes per-row. Every thread of
// the block calls it (one barrier); integer sums in a fixed order, so every block decides the same.
static __device__ __forceinline__ int uni_mode(const idx_sel& x, int grp, int ng, int* sh) {
    if (threadIdx.x < 32) {
        long long cu = 0, cr = 0;
        for (int i = threadIdx.x; i < ng; i += 32) {
            const int4 e = *(const int4*)(x.uinfo + 4 * i);
            if (e.y) {
                cu += e.z;
                cr += e.w;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            cu += __shfl_xor_sync(0xffffffffu, cu, o);
            cr += __shfl_xor_sync(0xffffffffu, cr, o);
        }
        if (threadIdx.x == 0) *sh = x.uinfo[4 * grp + 1] && cu <= cr;
    }
    __syncthreads();
    return *sh;
}

// Programmatic dependent launch: a kernel lets its successor launch once its own inputs have landed (trigger; earlier
// triggers let a chain of waiting blocks race ahead and crowd the SMs) and waits for its predecessor's
// results (wait; a no-op without the launch attribute). Before the wait a kernel reads only data that no kernel of
// the current decode chain writes: weights, the latent cache (written by k31_mla_cache_append, a plain launch that
// completed before kernel 1 started) and *d_pos.
static __device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

// ------------------------------------------------------------------------------------------------ cache append
// grid (M), 64 threads x 8 elements: lat[p][0:512] = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))) (KimiRMSNorm op order,
// fp32 statistics), lat[p][512:576] = kva[m][512:576], p = *d_pos + m (rows p >= Cmax are skipped).
__global__ void __launch_bounds__(64) mla_cache_append_kernel(const bf16* __restrict__ kva, const bf16* __restrict__ w,
                                                              float eps, const int* __restrict__ d_pos,
                                                              bf16* __restrict__ lat, int Cmax) {
    __shared__ float red[2];
    const int m = blockIdx.x, tid = threadIdx.x;
    const int p = *d_pos + m;
    if (p < 0 || p >= Cmax) return;
    const bf16* x = kva + (size_t)m * DQK;
    const uint4 u = *(const uint4*)(x + tid * 8);
    const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
    float f[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[2 * j] = bf_lo(uw[j]);
        f[2 * j + 1] = bf_hi(uw[j]);
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc = __fadd_rn(acc, __fmul_rn(f[j], f[j]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    const float var = __fmul_rn(__fadd_rn(red[0], red[1]), 1.0f / DLAT);
    const float r = rsqrtf(__fadd_rn(var, eps));
    const uint4 wu = *(const uint4*)(w + tid * 8);
    const uint32_t ww[4] = {wu.x, wu.y, wu.z, wu.w};
    uint32_t y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // one rounding, as SGLang's RMSNorm: bf16(w * (x * r)) (it was bf16(w * bf16(x * r)), as HF)
        y[j] = pack_bf16(__fmul_rn(bf_lo(ww[j]), __fmul_rn(f[2 * j], r)), __fmul_rn(bf_hi(ww[j]), __fmul_rn(f[2 * j + 1], r)));
    }
    bf16* dst = lat + (size_t)p * DQK;
    *(uint4*)(dst + tid * 8) = make_uint4(y[0], y[1], y[2], y[3]);
    if (tid < 8) *(uint4*)(dst + DLAT + tid * 8) = *(const uint4*)(x + DLAT + tid * 8);
}

// L2 prefetch of [p, p + bytes) by the TMA engine (fire and forget; bytes a multiple of 16)
static __device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
// bulk (TMA engine) global -> shared copies that complete on an mbarrier
static __device__ __forceinline__ void mbar_init(uint32_t bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
static __device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
static __device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n"
                 ".reg .pred P1;\n"
                 "LAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\n"
                 "bra LAB_WAIT;\n"
                 "DONE:\n"
                 "}\n" ::"r"(bar), "r"(parity) : "memory");
}
static __device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// part `part` of `nparts` of the region [base, base + bytes) (16-byte granules), in pieces of <= 8 KB by the threads
static __device__ __forceinline__ void l2_prefetch_part(const char* base, size_t bytes, int part, int nparts, int tid,
                                                        int nthr) {
    const size_t gran = bytes >> 4, per = (gran + nparts - 1) / nparts;
    const size_t g0 = per * part, g1 = g0 + per < gran ? g0 + per : gran;
    for (size_t g = g0 + (size_t)tid * 512; g < g1; g += (size_t)nthr * 512) {
        const size_t n = g1 - g < 512 ? g1 - g : 512;
        l2_prefetch(base + g * 16, (uint32_t)(n * 16));
    }
}

// ------------------------------------------------------------------------------------------------ 1: q absorption
// grid (12, 8, ceil(T / 16)), 128 threads: head h, latent columns [64 y, 64 y + 64), rows [16 z, 16 z + 16). The
// W_kb[h] slice [128][64] (16 KB) goes to shared memory in one burst of cp.async;
// q_lat[t][c] = bf16(sum_{i=0..127} q_nope[t][i] W_kb[h][i][c]) (fp32, i ascending). q_abs [T][12][576] bf16 (the 64
// tail dims pass through). With prefetch != 0 the blocks also ask the L2 for the latent rows kernel 2 reads next:
// dense: the cache rows [0, C); indexed: the first key tile of every (row, split) block (the blocks prefetch their
// later tiles themselves).
#define QA_LD 72                                       // W slice row stride (elements), 144 B
__global__ void __launch_bounds__(128) mla_qabs_kernel(const bf16* __restrict__ q, int q_ld, int T,
                                                       const bf16* __restrict__ kvb_w, bf16* __restrict__ qabs,
                                                       const bf16* __restrict__ lat, const int* __restrict__ d_pos,
                                                       int prefetch, idx_sel sx) {
    __shared__ __align__(16) bf16 ws[DNOPE * QA_LD];
    __shared__ float qs[MAXT][DNOPE];
    const int h = blockIdx.x, c0 = blockIdx.y * 64, tid = threadIdx.x;
    const int nzb = (T + MAXT - 1) / MAXT, hb = blockIdx.z / nzb;   // head block (DCP), row group
    const int t0 = (blockIdx.z - hb * nzb) * MAXT, Tb = min(MAXT, T - t0);
    q += hb * sx.qbs;
    kvb_w += hb * sx.wbs;
    qabs = (bf16*)hb_off(qabs, hb, sx.qabsbs);
    const bf16* wsrc = kvb_w + (size_t)h * 256 * DLAT + c0;
    for (int c = tid; c < DNOPE * 8; c += 128) {
        const int i = c >> 3, ch = c & 7;
        cp16(smem_u32(ws + i * QA_LD + ch * 8), wsrc + (size_t)i * DLAT + ch * 8, 16);
    }
    cp_commit();
    pdl_wait();                                        // q is the previous kernels' output
    for (int i = tid; i < Tb * DNOPE; i += 128) {
        const int t = i >> 7, k = i & 127;
        qs[t][k] = __bfloat162float(q[(size_t)(t0 + t) * q_ld + h * DQ + k]);
    }
    if (blockIdx.y == 0)
        for (int i = tid; i < Tb * 64; i += 128) {
            const int t = i >> 6, k = i & 63;
            qabs[((size_t)(t0 + t) * NH + h) * DQK + DLAT + k] = q[(size_t)(t0 + t) * q_ld + h * DQ + DNOPE + k];
        }
    cp_wait0();
    // DRAM order = order of need: this block's W_kb slice has landed, now the latent rows for kernel 2 (the head blocks
    // share them: head block 0 asks); prefetch bit 2 (DCP decode): then this head block's W_vb rows [16 y, 16 y + 16) of
    // head h for the v projection
    if ((prefetch & 1) && hb == 0) {
        if (!sx.sel) {                                 // dense: the cache rows [0, C)
            l2_prefetch_part((const char*)lat, (size_t)(*d_pos + T) * DQK * 2, blockIdx.y * NH + h, NH * (DLAT / 64), tid,
                             128);
        } else {                                       // indexed: slot i of the first tile of block (row t, split sp)
            const unsigned gi = (((blockIdx.z - hb * nzb) * (DLAT / 64) + blockIdx.y) * NH + h) * 128u + tid;
            const unsigned per = (unsigned)sx.nsplit * AKV;
            if (gi < (unsigned)T * per) {
                const int t = gi / per, rem = gi - t * per, slot = (rem >> 6) * idx_tps(sx, T) * AKV + (rem & 63);
                if (slot < idx_count(sx, t)) {
                    const int p = sx.sel[(size_t)t * sx.sel_ld + slot];
                    if (p >= 0 && p < sx.Ccap) l2_prefetch(mla_lat_row_ptr(lat, mla_prow(p)), mla_lat_row_bytes());
                }
            }
        }
    }
    if ((prefetch & 2) && tid < 2 && blockIdx.z == hb * nzb)
        l2_prefetch(kvb_w + ((size_t)h * 256 + DNOPE + blockIdx.y * 16 + tid * 8) * DLAT, 8 * DLAT * 2);
    __syncthreads();
    pdl_trigger();                                     // inputs landed: kernel 2 may launch (and stage its keys)
    const int c = tid & 63;
    for (int t = tid >> 6; t < Tb; t += 2) {
        float acc = 0.0f;
#pragma unroll 16
        for (int i = 0; i < DNOPE; ++i) acc = fmaf(qs[t][i], __bfloat162float(ws[i * QA_LD + c]), acc);
        qabs[((size_t)(t0 + t) * NH + h) * DQK + c0 + c] = __float2bfloat16_rn(acc);
    }
}

// ------------------------------------------------------------------------------------------------ 2: latent attention
// grid (ceil(Cmax / 64), ceil(ceil(12 T / 16) / 4)), 128 threads, ATT_SMEM dynamic shared memory. Block (s, y): keys
// [64 s, 64 s + 64) ∩ [0, C), C = *d_pos + T, loaded once, for the row groups g = 4 y .. 4 y + 3, group g = rows
// r = 16 g .. 16 g + 15 (r < 12 T; t = r / 12, h = r % 12); exits at once when no row reaches key 64 s. Scores: warp w takes keys 16 w .. 16 w + 15 (36 k-steps
// of 16 over the 576 dims); one shared-memory exchange gives the tile max per row; P (bf16) goes through shared memory;
// P.V: warp w takes latent dims [128 w, 128 w + 128). Partials (log2 domain): wo [s][r][512], wm / wl [s][r].
__global__ void __launch_bounds__(128, 1) mla_lat_attn_kernel(const bf16* __restrict__ qabs, const bf16* __restrict__ lat,
                                                              int T, const int* __restrict__ d_pos, float sl2,
                                                              float* __restrict__ wo, float* __restrict__ wm,
                                                              float* __restrict__ wl, const bf16* __restrict__ kvb_w,
                                                              int prefetch, const k31_tree_dev* __restrict__ d_tree) {
    extern __shared__ __align__(128) unsigned char smem[];
    bf16* Qs = (bf16*)smem;              // [16][LROW]
    bf16* Ls = Qs + 16 * LROW;           // [AKV][LROW]
    bf16* Ps = Ls + AKV * LROW;          // [16][PROW]
    float* rmx = (float*)(Ps + 16 * PROW);   // [4][16]
    float* rsm = rmx + 64;                   // [4][16]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int s = blockIdx.x, R = NH * T, G = (R + 15) / 16;
    const int g0 = blockIdx.y * ATT_GPB, g1 = min(G, g0 + ATT_GPB);
    const int P = *d_pos, C = P + T;
    const int pmax = P + min(R - 1, g1 * 16 - 1) / NH;   // last key any row of this block's groups sees
    const int k0 = s * AKV;
    if (k0 > pmax) return;

    for (int c = tid; c < AKV * 72; c += 128) {         // the latent keys (not written by this chain) ...
        const int r = c / 72, ch = c - r * 72, p = k0 + r, ok = p < C;
        cp16(smem_u32(Ls + r * LROW + ch * 8), lat + (size_t)(ok ? p : 0) * DQK + ch * 8, ok ? 16 : 0);
    }
    cp_commit();
    if (prefetch && blockIdx.y == 0)                   // W_vb (12 x 128 KB) for kernel 4, behind this block's keys
        for (int hh = 0; hh < NH; ++hh)
            l2_prefetch_part((const char*)(kvb_w + ((size_t)hh * 256 + DNOPE) * DLAT), (size_t)DNOPE * DLAT * 2, s,
                             pmax / AKV + 1, tid, 128);     // shared among the active blocks of group 0
    pdl_wait();                                        // ... then q_abs from kernel 1
    bool trig = false;
    for (int grp = g0; grp < g1; ++grp) {              // the latent tile stays in shared memory for every group
    const int r0 = grp * 16;
    if (k0 > P + min(R - 1, r0 + 15) / NH) continue;   // no row of this group reaches key k0 (block-uniform)
    for (int c = tid; c < 16 * 72; c += 128) {
        const int r = c / 72, ch = c - r * 72, ok = r0 + r < R;
        cp16(smem_u32(Qs + r * LROW + ch * 8), qabs + (size_t)(ok ? r0 + r : 0) * DQK + ch * 8, ok ? 16 : 0);
    }
    cp_commit();
    cp_wait0();
    __syncthreads();
    if (!trig) {                                       // inputs landed: kernel 3 may launch
        pdl_trigger();
        trig = true;
    }

    // scores of the warp's 16 keys for the 16 rows
    float sc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
    {
        const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, acol = (lane >> 4) * 8;
        const int brow = warp * 16 + (lane & 7) + (lane >> 4) * 8, bcol = ((lane >> 3) & 1) * 8;
        const uint32_t qa = smem_u32(Qs + arow * LROW + acol), ka = smem_u32(Ls + brow * LROW + bcol);
#pragma unroll 12
        for (int ks = 0; ks < DQK / 16; ++ks) {
            uint32_t a[4], b[4];
            ldsm4(a, qa + ks * 32);
            ldsm4(b, ka + ks * 32);
            mma16816(sc[0], a, b[0], b[1]);
            mma16816(sc[1], a, b[2], b[3]);
        }
    }
    const int ra = r0 + g, rb = ra + 8;
    const int tqa = ra < R ? ra / NH : -1, tqb = rb < R ? rb / NH : -1;
    const int qpa = tqa >= 0 ? P + tqa : -1, qpb = tqb >= 0 ? P + tqb : -1;   // padding rows: all masked
    const bool tr = d_tree && d_tree->active;
    const uint16_t anca = (tr && tqa >= 0) ? d_tree->anc_mask[tqa] : 0u;
    const uint16_t ancb = (tr && tqb >= 0) ? d_tree->anc_mask[tqb] : 0u;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int kp = k0 + warp * 16 + nt * 8 + tq * 2 + (e & 1);
            bool bad;
            if (!tr) {
                const int qp = e < 2 ? qpa : qpb;
                bad = (kp > qp || kp >= C);
            } else {
                const int tqr = e < 2 ? tqa : tqb;
                const uint16_t anc = e < 2 ? anca : ancb;
                bad = (tqr < 0 || kp >= C || (kp >= P && !((anc >> (kp - P)) & 1u)));
            }
            sc[nt][e] = bad ? -INFINITY : sc[nt][e] * sl2;
        }
    }
    float mx0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
    float mx1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (tq == 0) {
        rmx[warp * 16 + g] = mx0;
        rmx[warp * 16 + g + 8] = mx1;
    }
    __syncthreads();
    const float M0 = fmaxf(fmaxf(rmx[g], rmx[16 + g]), fmaxf(rmx[32 + g], rmx[48 + g]));
    const float M1 = fmaxf(fmaxf(rmx[8 + g], rmx[24 + g]), fmaxf(rmx[40 + g], rmx[56 + g]));
    const float mu0 = M0 == -INFINITY ? 0.0f : M0, mu1 = M1 == -INFINITY ? 0.0f : M1;
    {
        // the fp32 weights form the normalizer; P.V uses them rounded to bf16
        const float e00 = exp2f(sc[0][0] - mu0), e01 = exp2f(sc[0][1] - mu0), e02 = exp2f(sc[0][2] - mu1), e03 = exp2f(sc[0][3] - mu1);
        const float e10 = exp2f(sc[1][0] - mu0), e11 = exp2f(sc[1][1] - mu0), e12 = exp2f(sc[1][2] - mu1), e13 = exp2f(sc[1][3] - mu1);
        const uint32_t p00 = pack_bf16(e00, e01);
        const uint32_t p01 = pack_bf16(e02, e03);
        const uint32_t p10 = pack_bf16(e10, e11);
        const uint32_t p11 = pack_bf16(e12, e13);
        bf16* pr = Ps + warp * 16 + tq * 2;
        *(uint32_t*)(pr + g * PROW) = p00;
        *(uint32_t*)(pr + (g + 8) * PROW) = p01;
        *(uint32_t*)(pr + g * PROW + 8) = p10;
        *(uint32_t*)(pr + (g + 8) * PROW + 8) = p11;
        float l0 = (e00 + e01) + (e10 + e11);      // fp32 weights (it was the bf16 ones P.V uses)
        float l1 = (e02 + e03) + (e12 + e13);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        if (tq == 0) {
            rsm[warp * 16 + g] = l0;
            rsm[warp * 16 + g + 8] = l1;
        }
    }
    __syncthreads();

    // P.V for the warp's 128 latent dims
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    {
        const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, acol = (lane >> 4) * 8;
        const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;
#pragma unroll
        for (int kk = 0; kk < AKV / 16; ++kk) {
            uint32_t a[4];
            ldsm4(a, smem_u32(Ps + arow * PROW + kk * 16 + acol));
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b[4];
                ldsm4t(b, smem_u32(Ls + (kk * 16 + vrow) * LROW + warp * 128 + dp * 16 + vcol));
                mma16816(o[2 * dp], a, b[0], b[1]);
                mma16816(o[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
    const float L0 = (rsm[g] + rsm[16 + g]) + (rsm[32 + g] + rsm[48 + g]);
    const float L1 = (rsm[8 + g] + rsm[24 + g]) + (rsm[40 + g] + rsm[56 + g]);
    if (ra < R) {
        float* dst = wo + ((size_t)s * R + ra) * DLAT + warp * 128 + tq * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][0], o[i][1]);
        if (warp == 0 && tq == 0) {
            wm[(size_t)s * R + ra] = M0;
            wl[(size_t)s * R + ra] = L0;
        }
    }
    if (rb < R) {
        float* dst = wo + ((size_t)s * R + rb) * DLAT + warp * 128 + tq * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][2], o[i][3]);
        if (warp == 0 && tq == 0) {
            wm[(size_t)s * R + rb] = M1;
            wl[(size_t)s * R + rb] = L1;
        }
    }
    __syncthreads();                                   // Qs, Ps, rmx, rsm are reused by the next group
    }
}

// ------------------------------------------------------------------------------------------------ 3: combine
// grid (12 T, 4), 128 threads: row r, dims d = 128 y + tid; splits s < tiles(row) = (*d_pos + t) / 64 + 1 (dense) or
// idx_nsplits(row) (indexed). Every warp
// turns the splits' (m, l) into weights 2^(m_s - max) itself (lane = split, warp max and sum by fixed butterflies) and
// broadcasts them by shuffles; each thread issues its partial loads together with the (m, l) loads and adds them in
// split order. O_lat = sum_s w_s o_s / sum_s w_s l_s (fp32). No block barrier.
// one (row r, latent dim d): R = the call's 12 T rows (the partials' row stride), ns of its splits; ro: the output row
// offset (block descriptor: 12 r0, else 0)
static __device__ __forceinline__ void lat_combine_one(int r, int ro, int d, int R, int ns, const float* __restrict__ wo,
                                                       const float* __restrict__ wm, const float* __restrict__ wl,
                                                       float* __restrict__ olat, float* lse, const idx_sel& sx, int hb) {
    const int tid = threadIdx.x, lane = tid & 31;
    pdl_wait();                                        // the partials are kernel 2's
    float O = 0.0f, L = 0.0f, Mrun = -INFINITY;
    for (int c0 = 0; c0 < ns; c0 += 32) {             // chunks of 32 splits (one chunk for Cmax <= 2048)
        const int i = c0 + lane;
        const float m = i < ns ? wm[(size_t)i * R + r] : -INFINITY;
        const float l = i < ns ? wl[(size_t)i * R + r] : 0.0f;
        float v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = c0 + j < ns ? wo[((size_t)(c0 + j) * R + r) * DLAT + d] : 0.0f;
        float M = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float Mn = fmaxf(Mrun, M);
        const float so = Mrun == -INFINITY ? 0.0f : exp2f(Mrun - Mn);   // rescale the earlier chunks
        O *= so;
        L *= so;
        const float wgt = m == -INFINITY ? 0.0f : exp2f(m - Mn);
        float lw = wgt * l;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xffffffffu, lw, o);
        L += lw;
#pragma unroll
        for (int j = 0; j < 32; ++j) O = fmaf(__shfl_sync(0xffffffffu, wgt, j), v[j], O);
        Mrun = Mn;
    }
    pdl_trigger();                                     // kernel 4 may launch (and stage W_vb)
    const float ov = L > 0.0f ? O / L : 0.0f;          // L = 0: a row without keys (indexed path, count 0)
    if (sx.part) {                                     // DCP latent core: the head block's partial to its buffer
        const size_t k = (size_t)hb * sx.obs + (size_t)(ro + r) * DLAT + d;
        if (sx.pf32) ((float*)sx.part)[k] = ov;
        else ((bf16*)sx.part)[k] = __float2bfloat16_rn(ov);
    } else {
        olat[(size_t)r * DLAT + d] = ov;
    }
    if (lse && blockIdx.y == 0 && tid == 0) lse[ro + r] = lse_of(Mrun, L);   // the one writer of (row, head) r
}
// BLK: the block-descriptor form (k31_mla_dcp_attn_core with a->blk) as its own instance; with the
// descriptor branch in the one kernel the plain form had 96 -> 128 registers (and mla_idx_attn_kernel 170 -> 193)
template <int BLK>
__global__ void __launch_bounds__(128) mla_lat_combine_kernel_t(int T, const int* __restrict__ d_pos,
                                                              const float* __restrict__ wo, const float* __restrict__ wm,
                                                              const float* __restrict__ wl, float* __restrict__ olat,
                                                              idx_sel sx) {
    const int d = blockIdx.y * 128 + threadIdx.x;
    const int hb = blockIdx.z;                         // head block (DCP multi-block decode)
    const int out_hb = sx.deint_d > 0 ? ((hb & 1) * sx.deint_d + (hb >> 1)) : hb;
    wo = (const float*)hb_off(wo, hb, sx.wsbs);
    wm = (const float*)hb_off(wm, hb, sx.wsbs);
    wl = (const float*)hb_off(wl, hb, sx.wsbs);
    olat = (float*)hb_off(olat, hb, sx.wsbs);
    float* const lse = sx.lse ? sx.lse + out_hb * sx.lbs : 0;
    if (BLK && sx.blk) {                               // block descriptor: n rows from r0, the rows of the
        const int r0 = sx.blk[0];                      // call strided over the grid's blocks
        T = min(T, sx.blk[1]);
        if (T < 1) return;
        core_plan(T, &sx.nsplit, &sx.tps);
        sx.sel += (size_t)r0 * sx.sel_ld;
        sx.cnt += r0;
        const int R = NH * T, tp = idx_tps(sx, T);
        for (int r = blockIdx.x; r < R; r += gridDim.x)
            lat_combine_one(r, NH * r0, d, R, idx_nsplits(sx, r / NH, tp), wo, wm, wl, olat, lse, sx, out_hb);
        return;
    }
    const int r = blockIdx.x, R = NH * T;
    const int ns = sx.sel ? idx_nsplits(sx, r / NH, idx_tps(sx, T)) : (*d_pos + r / NH) / AKV + 1;
    lat_combine_one(r, 0, d, R, ns, wo, wm, wl, olat, lse, sx, out_hb);
}

// ------------------------------------------------------------------------------------------------ 4: v projection
// grid (12, 16, ceil(T / 16)), 128 threads: head h, output dims d = 8 y + (tid >> 4), rows [16 z, 16 z + 16). W_vb
// rows [8][512] (8 KB) go to shared memory
// in one burst (row stride 1040 B); thread part k = tid & 15 sums the 16-byte chunks k, k + 16, k + 32, k + 48 of the
// row (8 latent dims each, ascending) for every t; the 16 parts are added by a fixed butterfly (8, 4, 2, 1).
#define VP_LD (DLAT + 8)
__global__ void __launch_bounds__(128) mla_vproj_kernel(int T, const float* __restrict__ olat,
                                                       const bf16* __restrict__ kvb_w, bf16* __restrict__ out,
                                                       int out_ld, float* __restrict__ out32, idx_sel sx) {
    __shared__ __align__(16) bf16 ws[8 * VP_LD];
    __shared__ __align__(16) float os[MAXT][DLAT];
    const int h = blockIdx.x, tid = threadIdx.x, k = tid & 15, dl = tid >> 4, d = blockIdx.y * 8 + dl;
    const int nzb = (T + MAXT - 1) / MAXT, hb = blockIdx.z / nzb;   // head block (DCP), row group
    const int t0 = (blockIdx.z - hb * nzb) * MAXT, Tb = min(MAXT, T - t0);
    olat = (const float*)hb_off(olat, hb, sx.wsbs);
    kvb_w += hb * sx.wbs;
    if (out) out += hb * sx.obs;
    if (out32) out32 += hb * sx.obs;
    const bf16* wsrc = kvb_w + ((size_t)h * 256 + DNOPE + blockIdx.y * 8) * DLAT;
    for (int c = tid; c < 8 * 64; c += 128) {
        const int r = c >> 6, ch = c & 63;
        cp16(smem_u32(ws + r * VP_LD + ch * 8), wsrc + (size_t)r * DLAT + ch * 8, 16);
    }
    cp_commit();
    pdl_wait();                                        // O_lat is kernel 3's
    for (int i = tid; i < Tb * DLAT / 4; i += 128) {
        const int t = i / (DLAT / 4), c4 = i - t * (DLAT / 4);
        *(float4*)&os[t][c4 * 4] = *(const float4*)(olat + ((size_t)(t0 + t) * NH + h) * DLAT + c4 * 4);
    }
    cp_wait0();
    __syncthreads();
    pdl_trigger();
    float acc[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ch = k + 16 * j;
        const uint4 u = *(const uint4*)(ws + dl * VP_LD + ch * 8);
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
        float wv[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            wv[2 * e] = bf_lo(uw[e]);
            wv[2 * e + 1] = bf_hi(uw[e]);
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < Tb) {
                const float4 o0 = *(const float4*)&os[t][ch * 8], o1 = *(const float4*)&os[t][ch * 8 + 4];
                float a = acc[t];
                a = fmaf(wv[0], o0.x, a); a = fmaf(wv[1], o0.y, a); a = fmaf(wv[2], o0.z, a); a = fmaf(wv[3], o0.w, a);
                a = fmaf(wv[4], o1.x, a); a = fmaf(wv[5], o1.y, a); a = fmaf(wv[6], o1.z, a); a = fmaf(wv[7], o1.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < Tb) {
            float v = acc[t];
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (k == 0) {
                if (out32) out32[(size_t)(t0 + t) * out_ld + h * 128 + d] = v;   // DCP comparison mode: fp32 output
                else out[(size_t)(t0 + t) * out_ld + h * 128 + d] = __float2bfloat16_rn(v);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ 3+4 fused (T = 1)
// grid (12, 4), 256 threads: head h (row r = h), output dims [32 y, 32 y + 32). W_vb rows [32][512] go to shared
// memory before the wait. Each thread merges 2 latent dims over the splits s < *d_pos / 64 + 1: every warp derives
// the weights itself (lane = split, chunks of 32, online rescale, fixed butterflies), all loads of a chunk are in flight
// at once, no block barrier until o_lat is complete; then out = bf16(W_vb . o_lat), 8 parts per row (chunks k, k + 8,
// ... of 8 dims) added by a butterfly (4, 2, 1). One launch instead of kernels 3 + 4 for the decode step.
#define VF_ROWS 32
__global__ void __launch_bounds__(256) mla_vproj_fused1_kernel(const int* __restrict__ d_pos,
                                                              const float* __restrict__ wo, const float* __restrict__ wm,
                                                              const float* __restrict__ wl, const bf16* __restrict__ kvb_w,
                                                              bf16* __restrict__ out, idx_sel sx, float* __restrict__ out32) {
    __shared__ __align__(16) bf16 ws[VF_ROWS * VP_LD];
    __shared__ __align__(16) float os[DLAT];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int hb = blockIdx.z;                         // head block (DCP multi-block decode)
    wo = (const float*)hb_off(wo, hb, sx.wsbs);
    wm = (const float*)hb_off(wm, hb, sx.wsbs);
    wl = (const float*)hb_off(wl, hb, sx.wsbs);
    kvb_w += hb * sx.wbs;
    if (out) out += hb * sx.obs;
    if (out32) out32 += hb * sx.obs;
    float* const lse = sx.lse ? sx.lse + hb * sx.lbs : 0;
    const bf16* wsrc = kvb_w + ((size_t)h * 256 + DNOPE + blockIdx.y * VF_ROWS) * DLAT;
    for (int c = tid; c < VF_ROWS * 64; c += 256) {
        const int r = c >> 6, ch = c & 63;
        cp16(smem_u32(ws + r * VP_LD + ch * 8), wsrc + (size_t)r * DLAT + ch * 8, 16);
    }
    cp_commit();
    pdl_wait();                                        // the partials (and the indexed path's count) are earlier kernels'
    const int ns = sx.sel ? idx_nsplits(sx, 0, idx_tps(sx, 1)) : *d_pos / AKV + 1;
    float ax = 0.0f, ay = 0.0f, L = 0.0f, Mrun = -INFINITY;
    for (int c0 = 0; c0 < ns; c0 += 32) {
        const int i = c0 + lane;
        const float m = i < ns ? wm[(size_t)i * NH + h] : -INFINITY;
        const float l = i < ns ? wl[(size_t)i * NH + h] : 0.0f;
        float2 v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j)
            v[j] = c0 + j < ns ? *(const float2*)(wo + ((size_t)(c0 + j) * NH + h) * DLAT + 2 * tid) : make_float2(0.0f, 0.0f);
        float M = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        const float Mn = fmaxf(Mrun, M);
        const float so = Mrun == -INFINITY ? 0.0f : exp2f(Mrun - Mn);
        ax *= so;
        ay *= so;
        L *= so;
        const float wgt = m == -INFINITY ? 0.0f : exp2f(m - Mn);
        float lw = wgt * l;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xffffffffu, lw, o);
        L += lw;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float w = __shfl_sync(0xffffffffu, wgt, j);
            ax = fmaf(w, v[j].x, ax);
            ay = fmaf(w, v[j].y, ay);
        }
        Mrun = Mn;
    }
    os[2 * tid] = L > 0.0f ? ax / L : 0.0f;            // L = 0: no keys (indexed path, count 0)
    os[2 * tid + 1] = L > 0.0f ? ay / L : 0.0f;
    if (lse && blockIdx.y == 0 && tid == 0) lse[h] = lse_of(Mrun, L);   // the one writer of (row 0, head h)
    cp_wait0();
    __syncthreads();
    pdl_trigger();
    const int k = tid & 7, dl = tid >> 3, d = blockIdx.y * VF_ROWS + dl;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = k + 8 * j;
        const uint4 u = *(const uint4*)(ws + dl * VP_LD + ch * 8);
        const float4 o0 = *(const float4*)&os[ch * 8], o1 = *(const float4*)&os[ch * 8 + 4];
        acc = fmaf(bf_lo(u.x), o0.x, acc); acc = fmaf(bf_hi(u.x), o0.y, acc);
        acc = fmaf(bf_lo(u.y), o0.z, acc); acc = fmaf(bf_hi(u.y), o0.w, acc);
        acc = fmaf(bf_lo(u.z), o1.x, acc); acc = fmaf(bf_hi(u.z), o1.y, acc);
        acc = fmaf(bf_lo(u.w), o1.z, acc); acc = fmaf(bf_hi(u.w), o1.w, acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (k == 0) {
        if (out32) out32[h * 128 + d] = acc;           // DCP comparison mode: fp32 output
        else out[h * 128 + d] = __float2bfloat16_rn(acc);
    }
}

// ------------------------------------------------------------------------------------------------ DCP latent merge
// Absorbed exchange (mla_dcp.h, k31_mla_dcp_merge_vproj): the owner of a head block merges the D members' normalized
// latent partials (o_lat [T][12][512], bf16 or fp32, member m at part + m pbs elements) by their lse (natural log, member
// m at lse + m lbs) and projects with its own W_vb. Weights as k31_mla_dcp_merge: M = max of the finite lse,
// w_m = exp(lse_m - M) / sum (member order); members with lse = -inf are not read; one finite member: w = 1 exactly.
#define DCP_MAXD 16
static __device__ __forceinline__ unsigned dcp_weights(const float* __restrict__ lse, long long lbs, int D, size_t k,
                                                        float* w) {
    float mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < DCP_MAXD; ++m) {
        w[m] = m < D ? lse[m * lbs + k] : -INFINITY;
        mx = fmaxf(mx, w[m]);
    }
    unsigned msk = 0;
    if (!(mx > -INFINITY)) return 0;
    float S = 0.0f;
#pragma unroll
    for (int m = 0; m < DCP_MAXD; ++m) S += w[m] > -INFINITY ? expf(w[m] - mx) : 0.0f;
    const float inv = 1.0f / S;
#pragma unroll
    for (int m = 0; m < DCP_MAXD; ++m) {
        const bool f = w[m] > -INFINITY;
        msk |= (f ? 1u : 0u) << m;
        w[m] = f ? expf(w[m] - mx) * inv : 0.0f;
    }
    return msk;
}
// T = 1: grid (12, 4), 256 threads, as mla_vproj_fused1_kernel: W_vb rows [32][512] to shared memory first; every thread
// merges latent dims 2 tid, 2 tid + 1 of head h over the members (fp32, member order), then out = bf16(W_vb . o_lat) with
// fused1's summation order (so a single member with fp32 partials gives the plain decode call's output bit for bit).
__global__ void __launch_bounds__(256) mla_dcp_mvproj1_kernel(const void* __restrict__ part, int pf32, long long pbs,
                                                              const float* __restrict__ lse, long long lbs, int D,
                                                              const bf16* __restrict__ kvb_w, bf16* __restrict__ out) {
    __shared__ __align__(16) bf16 ws[VF_ROWS * VP_LD];
    __shared__ __align__(16) float os[DLAT];
    const int h = blockIdx.x, tid = threadIdx.x;
    const bf16* wsrc = kvb_w + ((size_t)h * 256 + DNOPE + blockIdx.y * VF_ROWS) * DLAT;
    for (int c = tid; c < VF_ROWS * 64; c += 256) {
        const int r = c >> 6, ch = c & 63;
        cp16(smem_u32(ws + r * VP_LD + ch * 8), wsrc + (size_t)r * DLAT + ch * 8, 16);
    }
    cp_commit();
    pdl_wait();                                        // partials / lse: the exchange's (plain launch: no-op)
    float w[DCP_MAXD];
    const unsigned msk = dcp_weights(lse, lbs, D, (size_t)h, w);
    float ax = 0.0f, ay = 0.0f;
#pragma unroll
    for (int m = 0; m < DCP_MAXD; ++m) {
        if (!((msk >> m) & 1u)) continue;
        const size_t k = (size_t)m * pbs + (size_t)h * DLAT + 2 * tid;
        float vx, vy;
        if (pf32) {
            const float2 v = *(const float2*)((const float*)part + k);
            vx = v.x;
            vy = v.y;
        } else {
            const uint32_t u = *(const uint32_t*)((const bf16*)part + k);
            vx = bf_lo(u);
            vy = bf_hi(u);
        }
        ax = fmaf(w[m], vx, ax);
        ay = fmaf(w[m], vy, ay);
    }
    os[2 * tid] = ax;
    os[2 * tid + 1] = ay;
    cp_wait0();
    __syncthreads();
    pdl_trigger();
    const int k = tid & 7, dl = tid >> 3, d = blockIdx.y * VF_ROWS + dl;
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = k + 8 * j;
        const uint4 u = *(const uint4*)(ws + dl * VP_LD + ch * 8);
        const float4 o0 = *(const float4*)&os[ch * 8], o1 = *(const float4*)&os[ch * 8 + 4];
        acc = fmaf(bf_lo(u.x), o0.x, acc); acc = fmaf(bf_hi(u.x), o0.y, acc);
        acc = fmaf(bf_lo(u.y), o0.z, acc); acc = fmaf(bf_hi(u.y), o0.w, acc);
        acc = fmaf(bf_lo(u.z), o1.x, acc); acc = fmaf(bf_hi(u.z), o1.y, acc);
        acc = fmaf(bf_lo(u.w), o1.z, acc); acc = fmaf(bf_hi(u.w), o1.w, acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (k == 0) out[h * 128 + d] = __float2bfloat16_rn(acc);
}
// T >= 2: grid (12 T, 4), 128 threads: o_lat[r][d] (r = 12 t + h, d = 128 y + tid) = sum_m w_m part_m[r][d] (fp32) into
// the workspace; mla_vproj_kernel follows (the plain path's stage 4).
__global__ void __launch_bounds__(128) mla_dcp_lmerge_kernel(const void* __restrict__ part, int pf32, long long pbs,
                                                             const float* __restrict__ lse, long long lbs, int D,
                                                             float* __restrict__ olat) {
    const int r = blockIdx.x, d = blockIdx.y * 128 + threadIdx.x;
    pdl_wait();
    float w[DCP_MAXD];
    const unsigned msk = dcp_weights(lse, lbs, D, (size_t)r, w);
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < DCP_MAXD; ++m) {
        if (!((msk >> m) & 1u)) continue;
        const size_t k = (size_t)m * pbs + (size_t)r * DLAT + d;
        acc = fmaf(w[m], pf32 ? ((const float*)part)[k] : __bfloat162float(((const bf16*)part)[k]), acc);
    }
    pdl_trigger();
    olat[(size_t)r * DLAT + d] = acc;
}

// ------------------------------------------------------------------------------------------------ 2i: indexed attention
// grid (nsplit, T), 128 threads, IDX_SMEM dynamic shared memory. Block (s, t): the 12 heads of query row t (MMA rows
// 0..11, rows 12..15 padding) over the row's key tiles j = s tps .. s tps + tps - 1 (clipped to ceil(count[t] / 64)),
// tile j = the cache rows sel[t][64 j .. 64 j + 63] gathered into shared memory (slots >= count[t], negative or
// >= Ccap positions: zero rows, masked). Per tile the arithmetic is mla_lat_attn_kernel's (warp w: scores of slots
// 16 w .. 16 w + 15, one exchange for the tile max, bf16 weights through shared memory, P.V for latent dims
// [128 w, 128 w + 128)); the tiles of a block are folded by an online softmax in registers (running max m, weight
// sum l, o rescaled by 2^(m_old - m_new)). Gather: one bulk (TMA) copy per cache row into the padded tile rows,
// completion on an mbarrier; with IDX_LOOKAHEAD the block also asks the L2 for its next tile while it works.
// Output: nsplit > 1: the fp32 partial (m, l, o) of the split, wo [s][12 T][512], wm / wl [s][12 T];
//         nsplit = 1: o_lat [12 T][512] = o / l directly (no merge pass).
template <int BLK, int DUAL = 0> // BLK = 1: block-descriptor form; DUAL = 1: 2-level (member, half) qabs stride
__global__ void __launch_bounds__(128, 1) mla_idx_attn_kernel_t(const bf16* __restrict__ qabs, const bf16* __restrict__ lat,
                                                              int T, idx_sel sx, float sl2, float* __restrict__ wo,
                                                              float* __restrict__ wm, float* __restrict__ wl,
                                                              float* __restrict__ olat, int mode) {
    extern __shared__ __align__(128) unsigned char smem[];
    bf16* Qs = (bf16*)smem;              // [16][LROW]
    bf16* Ls = Qs + 16 * LROW;           // [AKV][LROW]
    bf16* Ps = Ls + AKV * LROW;          // [16][PROW]
    float* rmx = (float*)(Ps + 16 * PROW);   // [4][16]
    float* rsm = rmx + 64;                   // [4][16]
    int* sv = (int*)(rsm + 64);              // [AKV] the tile's positions (-1: no key)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    int s = blockIdx.x, t = blockIdx.y;
    if (BLK && sx.blk) {                               // block descriptor (k31_mla_dcp_attn_core): n rows from
        const int r0 = sx.blk[0];                      // r0 with the plan of n rows; block x = row t, split s of it
        T = min(T, sx.blk[1]);
        if (T < 1) return;
        core_plan(T, &sx.nsplit, &sx.tps);
        t = s / sx.nsplit;
        s -= t * sx.nsplit;
        if (t >= T) return;
        qabs += (size_t)r0 * NH * DQK;
        sx.sel += (size_t)r0 * sx.sel_ld;
        sx.cnt += r0;
        if (sx.lse) sx.lse += (size_t)r0 * NH;
    }
    const int R = NH * T;
    const int hb = blockIdx.z;                         // head block (DCP multi-block decode; 0 in prefill)
    if (DUAL) qabs = (const bf16*)((const char*)qabs + (long long)(hb >> 1) * sx.qabs_mbs + (long long)(hb & 1) * sx.qabsbs);
    else      qabs = (const bf16*)hb_off(qabs, hb, sx.qabsbs);
    wo = (float*)hb_off(wo, hb, sx.wsbs);
    wm = (float*)hb_off(wm, hb, sx.wsbs);
    wl = (float*)hb_off(wl, hb, sx.wsbs);
    olat = (float*)hb_off(olat, hb, sx.wsbs);
    float* const lse = sx.lse ? sx.lse + hb * sx.lbs : 0;
    if (sx.uinfo) {                                    // union prefill: the group's mode is the union build's result
        __shared__ int ush;
        pdl_wait();
        if (uni_mode(sx, t / sx.ug, (T + sx.ug - 1) / sx.ug, &ush)) return;   // the union kernel takes this row
    }
    const int count = idx_count(sx, t), nt = (count + AKV - 1) / AKV, tps = idx_tps(sx, T);
    const int j0 = s * tps, j1 = min(nt, j0 + tps);
    const int32_t* selrow = sx.sel + (size_t)t * sx.sel_ld;
    if (j0 >= j1) {                                    // no keys for this block (the merge skips it)
        if (sx.nsplit == 1 && lse && tid < NH) lse[(size_t)t * NH + tid] = -INFINITY;   // a row without keys
        if (sx.nsplit == 1)
            for (int i = tid; i < NH * DLAT; i += 128) {
                if (sx.hilo) {
                    ((bf16*)olat)[(size_t)t * NH * DLAT + i] = __float2bfloat16_rn(0.0f);
                    ((bf16*)wo)[(size_t)t * NH * DLAT + i] = __float2bfloat16_rn(0.0f);
                } else {
                    olat[(size_t)t * NH * DLAT + i] = 0.0f;
                }
            }
        return;
    }
    if (tid < AKV) {
        const int slot = j0 * AKV + tid;
        const int p = slot < count ? selrow[slot] : -1;
        sv[tid] = p < sx.Ccap ? mla_prow(p) : -1;
    }
    __shared__ __align__(8) unsigned long long bar_;
    const uint32_t bar = smem_u32(&bar_);
    const int mlat12 = g_mla_mlat12;
    const bool bulk = mlat12 || (mode & IDX_BULK) != 0;          // gather by one bulk copy per row instead of 72 x 16 B
    const uint32_t rbytes = mlat12 ? MLAT12_ROW_BYTES : (DQK * 2);
    const uint32_t sm_off = mlat12 ? MLAT12_SMEM_OFF : 0u;
    uint32_t phase = 0;
    if (bulk && tid == 0) mbar_init(bar);
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, L0 = 0.0f, L1 = 0.0f;   // rows g and g + 8
    const bool va = g < NH, vb = g + 8 < NH;           // real head rows of this thread
    for (int j = j0; j < j1; ++j) {
        // gather the tile's 64 latent rows
        if (bulk) {                                    // one bulk copy per row, issued by warp 0; completion
            const int ns = min(AKV, count - j * AKV);  // on the mbarrier (masked slots copy row 0, slots past the
            for (int c = ns * 72 + tid; c < AKV * 72; c += 128)    // count become zero rows)
                *(uint4*)(Ls + (c / 72) * LROW + (c % 72) * 8) = make_uint4(0, 0, 0, 0);
            if (tid < 32) {
                if (tid == 0) mbar_expect(bar, (uint32_t)ns * rbytes);
                __syncwarp();
                for (int r = tid; r < ns; r += 32) {
                    const int p = sv[r];
                    bulk_g2s(smem_u32((uint8_t*)(Ls + r * LROW) + sm_off), mla_lat_row_ptr(lat, p >= 0 ? p : 0), rbytes, bar);
                }
            }
        } else {                                       // 72 x 16-byte cp.async per row
            for (int c = tid; c < AKV * 72; c += 128) {
                const int r = c / 72, ch = c - r * 72, p = sv[r], ok = p >= 0;
                cp16(smem_u32(Ls + r * LROW + ch * 8), lat + (size_t)(ok ? p : 0) * DQK + ch * 8, ok ? 16 : 0);
            }
            cp_commit();
        }
        if ((mode & IDX_LOOKAHEAD) && j + 1 < j1 && tid < AKV) {   // the next tile's rows on their way to L2 meanwhile
            const int slot = (j + 1) * AKV + tid;
            if (slot < count) {
                const int p = selrow[slot];
                if (p >= 0 && p < sx.Ccap) l2_prefetch(mla_lat_row_ptr(lat, mla_prow(p)), rbytes);
            }
        }
        if (j == j0) {
            pdl_wait();                                // q_abs is kernel 1's
            for (int c = tid; c < 16 * 72; c += 128) {
                const int r = c / 72, ch = c - r * 72, ok = r < NH;
                cp16(smem_u32(Qs + r * LROW + ch * 8), qabs + ((size_t)t * NH + (ok ? r : 0)) * DQK + ch * 8, ok ? 16 : 0);
            }
            cp_commit();
        }
        cp_wait0();
        if (bulk) {
            mbar_wait(bar, phase);
            phase ^= 1u;
            if (mlat12) {
                const int ns = min(AKV, count - j * AKV);
                for (int r = warp; r < ns; r += 4)
                    mlat12_unpack_row_smem(Ls + r * LROW, lane, g_mla_mlat12_spill);
            }
        }
        __syncthreads();
        if (j == j0) pdl_trigger();                    // inputs landed: the next kernel may launch

        // scores of the warp's 16 slots for the 16 rows
        float sc[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.0f;
        {
            const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, acol = (lane >> 4) * 8;
            const int brow = warp * 16 + (lane & 7) + (lane >> 4) * 8, bcol = ((lane >> 3) & 1) * 8;
            const uint32_t qa = smem_u32(Qs + arow * LROW + acol), ka = smem_u32(Ls + brow * LROW + bcol);
#pragma unroll 12
            for (int ks = 0; ks < DQK / 16; ++ks) {
                uint32_t a[4], b[4];
                ldsm4(a, qa + ks * 32);
                ldsm4(b, ka + ks * 32);
                mma16816(sc[0], a, b[0], b[1]);
                mma16816(sc[1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int n8 = 0; n8 < 2; ++n8) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool key = sv[warp * 16 + n8 * 8 + tq * 2 + (e & 1)] >= 0, row = e < 2 ? va : vb;
                sc[n8][e] = (key && row) ? sc[n8][e] * sl2 : -INFINITY;
            }
        }
        float mx0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
        float mx1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (tq == 0) {
            rmx[warp * 16 + g] = mx0;
            rmx[warp * 16 + g + 8] = mx1;
        }
        __syncthreads();                               // every mask is done: sv may take the next tile's positions
        if (j + 1 < j1 && tid < AKV) {
            const int slot = (j + 1) * AKV + tid;
            const int p = slot < count ? selrow[slot] : -1;
            sv[tid] = p < sx.Ccap ? mla_prow(p) : -1;
        }
        const float T0 = fmaxf(fmaxf(rmx[g], rmx[16 + g]), fmaxf(rmx[32 + g], rmx[48 + g]));
        const float T1 = fmaxf(fmaxf(rmx[8 + g], rmx[24 + g]), fmaxf(rmx[40 + g], rmx[56 + g]));
        const float n0 = fmaxf(m0, T0), n1 = fmaxf(m1, T1);            // running max
        const float mu0 = n0 == -INFINITY ? 0.0f : n0, mu1 = n1 == -INFINITY ? 0.0f : n1;
        const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);      // 0 for the first tile
        m0 = n0;
        m1 = n1;
        {
            // the fp32 weights form the normalizer; P.V uses them rounded to bf16
            const float e00 = exp2f(sc[0][0] - mu0), e01 = exp2f(sc[0][1] - mu0), e02 = exp2f(sc[0][2] - mu1), e03 = exp2f(sc[0][3] - mu1);
            const float e10 = exp2f(sc[1][0] - mu0), e11 = exp2f(sc[1][1] - mu0), e12 = exp2f(sc[1][2] - mu1), e13 = exp2f(sc[1][3] - mu1);
            const uint32_t p00 = pack_bf16(e00, e01);
            const uint32_t p01 = pack_bf16(e02, e03);
            const uint32_t p10 = pack_bf16(e10, e11);
            const uint32_t p11 = pack_bf16(e12, e13);
            bf16* pr = Ps + warp * 16 + tq * 2;
            *(uint32_t*)(pr + g * PROW) = p00;
            *(uint32_t*)(pr + (g + 8) * PROW) = p01;
            *(uint32_t*)(pr + g * PROW + 8) = p10;
            *(uint32_t*)(pr + (g + 8) * PROW + 8) = p11;
            float l0 = (e00 + e01) + (e10 + e11);      // fp32 weights (it was the bf16 ones P.V uses)
            float l1 = (e02 + e03) + (e12 + e13);
            l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
            l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
            if (tq == 0) {
                rsm[warp * 16 + g] = l0;
                rsm[warp * 16 + g + 8] = l1;
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i][0] *= al0;
            o[i][1] *= al0;
            o[i][2] *= al1;
            o[i][3] *= al1;
        }
        {                                              // P.V for the warp's 128 latent dims
            const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, acol = (lane >> 4) * 8;
            const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;
#pragma unroll
            for (int kk = 0; kk < AKV / 16; ++kk) {
                uint32_t a[4];
                ldsm4(a, smem_u32(Ps + arow * PROW + kk * 16 + acol));
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    ldsm4t(b, smem_u32(Ls + (kk * 16 + vrow) * LROW + warp * 128 + dp * 16 + vcol));
                    mma16816(o[2 * dp], a, b[0], b[1]);
                    mma16816(o[2 * dp + 1], a, b[2], b[3]);
                }
            }
        }
        L0 = L0 * al0 + ((rsm[g] + rsm[16 + g]) + (rsm[32 + g] + rsm[48 + g]));
        L1 = L1 * al1 + ((rsm[8 + g] + rsm[24 + g]) + (rsm[40 + g] + rsm[56 + g]));
        __syncthreads();                               // Ls, Ps, rmx, rsm are reused by the next tile
    }
    const size_t ra = (size_t)t * NH + g, rb = ra + 8;
    if (sx.nsplit == 1 && lse && warp == 0 && tq == 0) {   // one split: this block is the one writer of the row
        if (va) lse[ra] = lse_of(m0, L0);
        if (vb) lse[rb] = lse_of(m1, L1);
    }
    if (sx.nsplit > 1) {
        if (va) {
            float* dst = wo + ((size_t)s * R + ra) * DLAT + warp * 128 + tq * 2;
#pragma unroll
            for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][0], o[i][1]);
            if (warp == 0 && tq == 0) {
                wm[(size_t)s * R + ra] = m0;
                wl[(size_t)s * R + ra] = L0;
            }
        }
        if (vb) {
            float* dst = wo + ((size_t)s * R + rb) * DLAT + warp * 128 + tq * 2;
#pragma unroll
            for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][2], o[i][3]);
            if (warp == 0 && tq == 0) {
                wm[(size_t)s * R + rb] = m1;
                wl[(size_t)s * R + rb] = L1;
            }
        }
    } else if (!sx.hilo) {
        const float i0 = L0 > 0.0f ? 1.0f / L0 : 0.0f, i1 = L1 > 0.0f ? 1.0f / L1 : 0.0f;
        if (va) {
            float* dst = olat + ra * DLAT + warp * 128 + tq * 2;
#pragma unroll
            for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][0] * i0, o[i][1] * i0);
        }
        if (vb) {
            float* dst = olat + rb * DLAT + warp * 128 + tq * 2;
#pragma unroll
            for (int i = 0; i < 16; ++i) *(float2*)(dst + i * 8) = make_float2(o[i][2] * i1, o[i][3] * i1);
        }
    } else {                                           // hi = bf16(o_lat), lo = bf16(o_lat - hi): [12 T][512] each
        const float i0 = L0 > 0.0f ? 1.0f / L0 : 0.0f, i1 = L1 > 0.0f ? 1.0f / L1 : 0.0f;
        bf16* ohi = (bf16*)olat;
        bf16* olo = (bf16*)wo;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const size_t col = warp * 128 + tq * 2 + i * 8;
            if (va) {
                const float x0 = o[i][0] * i0, x1 = o[i][1] * i0;
                const uint32_t hi = pack_bf16(x0, x1);
                *(uint32_t*)(ohi + ra * DLAT + col) = hi;
                *(uint32_t*)(olo + ra * DLAT + col) = pack_bf16(x0 - bf_lo(hi), x1 - bf_hi(hi));
            }
            if (vb) {
                const float x0 = o[i][2] * i1, x1 = o[i][3] * i1;
                const uint32_t hi = pack_bf16(x0, x1);
                *(uint32_t*)(ohi + rb * DLAT + col) = hi;
                *(uint32_t*)(olo + rb * DLAT + col) = pack_bf16(x0 - bf_lo(hi), x1 - bf_hi(hi));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ 1p: q absorption, prefill
// grid (12, 4, ceil(T / 64)), 128 threads: head h, latent columns [128 y, 128 y + 128), rows [64 z, 64 z + 64) (16 per
// warp). The W_kb[h] slice [128 i][128 c] goes to shared memory (i is the MMA k dim: transposed ldmatrix), the query A
// fragments come straight from global memory; q_lat = bf16 of the fp32 tensor-core sums over i (the scalar kernel's
// sums in another order: equal up to fp32 rounding before the bf16 round). The blocks also ask the L2 for the first
// key tile of every row.
#define QT_LD (128 + 8)
__global__ void __launch_bounds__(128, 2) mla_qabs_tc_kernel(const bf16* __restrict__ q, int q_ld, int T,
                                                             const bf16* __restrict__ kvb_w, bf16* __restrict__ qabs,
                                                             const bf16* __restrict__ lat, int prefetch, idx_sel sx,
                                                             int late) {
    __shared__ __align__(16) bf16 ws[DNOPE * QT_LD];   // 34,816 B
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, c0 = blockIdx.y * 128, t0 = blockIdx.z * 64;
    const bf16* wsrc = kvb_w + (size_t)h * 256 * DLAT + c0;
    for (int c = tid; c < DNOPE * 16; c += 128) {
        const int i = c >> 4, ch = c & 15;
        cp16(smem_u32(ws + i * QT_LD + ch * 8), wsrc + (size_t)i * DLAT + ch * 8, 16);
    }
    cp_commit();
    // q (and sel / count) are earlier kernels' outputs. late (union prefill): the predecessor is the union build, which
    // waited for them before it let this kernel launch; this kernel then waits at its end, so that its completion
    // implies the build's.
    if (!late) pdl_wait();
    const int r0 = t0 + warp * 16 + g, r1 = r0 + 8;
    const bool ok0 = r0 < T, ok1 = r1 < T;
    uint32_t qf[8][4];
    {
        const uint32_t* p0 = (const uint32_t*)(q + (size_t)(ok0 ? r0 : 0) * q_ld + h * DQ) + tq;
        const uint32_t* p1 = (const uint32_t*)(q + (size_t)(ok1 ? r1 : 0) * q_ld + h * DQ) + tq;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qf[ks][0] = ok0 ? __ldg(p0 + 8 * ks) : 0u;
            qf[ks][1] = ok1 ? __ldg(p1 + 8 * ks) : 0u;
            qf[ks][2] = ok0 ? __ldg(p0 + 8 * ks + 4) : 0u;
            qf[ks][3] = ok1 ? __ldg(p1 + 8 * ks + 4) : 0u;
        }
    }
    if (blockIdx.y == 0)                               // the 64 tail dims pass through
        for (int i = tid; i < 64 * 32; i += 128) {
            const int t = t0 + (i >> 5), w = i & 31;
            if (t < T)
                ((uint32_t*)(qabs + ((size_t)t * NH + h) * DQK + DLAT))[w] =
                    ((const uint32_t*)(q + (size_t)t * q_ld + h * DQ + DNOPE))[w];
        }
    if (prefetch & 1) {                                // slot i of the first key tile of row t
        const unsigned gi = ((blockIdx.z * 4 + blockIdx.y) * NH + h) * 128u + tid;
        if (gi < (unsigned)T * AKV) {
            const int t = gi >> 6, slot = gi & 63;
            if (slot < idx_count(sx, t)) {
                const int p = sx.sel[(size_t)t * sx.sel_ld + slot];
                if (p >= 0 && p < sx.Ccap) l2_prefetch(mla_lat_row_ptr(lat, mla_prow(p)), mla_lat_row_bytes());
            }
        }
    }
    cp_wait0();
    __syncthreads();
    pdl_trigger();
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8, vcol = (lane >> 4) * 8;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t b[4];
            ldsm4t(b, smem_u32(ws + (ks * 16 + vrow) * QT_LD + np * 16 + vcol));
            mma16816(acc[2 * np], qf[ks], b[0], b[1]);
            mma16816(acc[2 * np + 1], qf[ks], b[2], b[3]);
        }
    }
    if (ok0) {
        bf16* d = qabs + ((size_t)r0 * NH + h) * DQK + c0 + tq * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(uint32_t*)(d + i * 8) = pack_bf16(acc[i][0], acc[i][1]);
    }
    if (ok1) {
        bf16* d = qabs + ((size_t)r1 * NH + h) * DQK + c0 + tq * 2;
#pragma unroll
        for (int i = 0; i < 16; ++i) *(uint32_t*)(d + i * 8) = pack_bf16(acc[i][2], acc[i][3]);
    }
    if (late) pdl_wait();
}

// ------------------------------------------------------------------------------------------------ 4p: v projection, prefill
// grid (12, 2, nz), 128 threads, VT_SMEM dynamic shared memory: head h, output dims [64 y, 64 y + 64) (16 per warp:
// the MMA rows), row groups of 8 query rows (the MMA columns) of this block's share of the chunk. W_vb rows [64][512]
// go to shared memory once; per row group the o_lat rows come as bf16 pairs hi = bf16(o), lo = bf16(o - hi) (the
// indexed attention writes them), and out = bf16(W_vb . hi + W_vb . lo) with fp32 tensor-core sums: o_lat enters with
// 2^-18 relative error, so this equals the fp32 projection up to fp32 rounding.
#define VT_LD (DLAT + 8)
#define VT_SMEM ((64 + 16) * VT_LD * 2)                // 83,200 B
__global__ void __launch_bounds__(128, 1) mla_vproj_tc_kernel(int T, const bf16* __restrict__ ohi,
                                                              const bf16* __restrict__ olo, const bf16* __restrict__ kvb_w,
                                                              bf16* __restrict__ out, int out_ld, float* __restrict__ out32) {
    extern __shared__ __align__(128) unsigned char smem[];
    bf16* Ws = (bf16*)smem;              // [64][VT_LD]
    bf16* Oh = Ws + 64 * VT_LD;          // [8][VT_LD]
    bf16* Ol = Oh + 8 * VT_LD;           // [8][VT_LD]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, d0 = blockIdx.y * 64;
    const int ng = (T + 7) / 8, gpb = (ng + gridDim.z - 1) / gridDim.z;
    const int g0 = blockIdx.z * gpb, g1 = min(ng, g0 + gpb);
    if (g0 >= g1) return;
    const bf16* wsrc = kvb_w + ((size_t)h * 256 + DNOPE + d0) * DLAT;
    for (int c = tid; c < 64 * 64; c += 128) {
        const int r = c >> 6, ch = c & 63;
        cp16(smem_u32(Ws + r * VT_LD + ch * 8), wsrc + (size_t)r * DLAT + ch * 8, 16);
    }
    cp_commit();
    pdl_wait();                                        // o_lat is the attention's
    const uint32_t aa = smem_u32(Ws + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * VT_LD + (lane >> 4) * 8);
    // B: ldmatrix matrices 0, 1 = hi (dims +0, +8), 2, 3 = lo
    const uint32_t ba = smem_u32((lane < 16 ? Oh : Ol) + (lane & 7) * VT_LD + ((lane >> 3) & 1) * 8);
    const int d = d0 + warp * 16 + g;
    for (int gi = g0; gi < g1; ++gi) {
        const int tg = gi * 8;
        for (int c = tid; c < 2 * 8 * 64; c += 128) {
            const int lo = c >> 9, cc = c & 511, r = cc >> 6, ch = cc & 63, t = tg + r, ok = t < T;
            cp16(smem_u32((lo ? Ol : Oh) + r * VT_LD + ch * 8),
                 (lo ? olo : ohi) + ((size_t)(ok ? t : 0) * NH + h) * DLAT + ch * 8, ok ? 16 : 0);
        }
        cp_commit();
        cp_wait0();
        __syncthreads();
        if (gi == g0) pdl_trigger();
        float ah[4] = {0.0f, 0.0f, 0.0f, 0.0f}, al[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
        for (int ks = 0; ks < DLAT / 16; ++ks) {
            uint32_t a[4], b[4];
            ldsm4(a, aa + ks * 32);
            ldsm4(b, ba + ks * 32);
            mma16816(ah, a, b[0], b[1]);
            mma16816(al, a, b[2], b[3]);
        }
        const int ta = tg + tq * 2;                    // C fragment: rows d, d + 8; columns ta, ta + 1
        if (out32) {                                   // DCP comparison mode: fp32 output
            if (ta < T) {
                out32[(size_t)ta * out_ld + h * 128 + d] = ah[0] + al[0];
                out32[(size_t)ta * out_ld + h * 128 + d + 8] = ah[2] + al[2];
            }
            if (ta + 1 < T) {
                out32[(size_t)(ta + 1) * out_ld + h * 128 + d] = ah[1] + al[1];
                out32[(size_t)(ta + 1) * out_ld + h * 128 + d + 8] = ah[3] + al[3];
            }
        } else {
            if (ta < T) {
                out[(size_t)ta * out_ld + h * 128 + d] = __float2bfloat16_rn(ah[0] + al[0]);
                out[(size_t)ta * out_ld + h * 128 + d + 8] = __float2bfloat16_rn(ah[2] + al[2]);
            }
            if (ta + 1 < T) {
                out[(size_t)(ta + 1) * out_ld + h * 128 + d] = __float2bfloat16_rn(ah[1] + al[1]);
                out[(size_t)(ta + 1) * out_ld + h * 128 + d + 8] = __float2bfloat16_rn(ah[3] + al[3]);
            }
        }
        __syncthreads();                               // Oh / Ol are reused by the next row group
    }
}

// ------------------------------------------------------------------------------------------------ union gather (prefill)
// K31_MLA_UNION = G (2..4): the prefill entry treats G consecutive rows as one group. A build kernel merges their
// selections into the sorted union U (duplicates removed) with a membership bit per row, and the union kernel stages
// every position of U once for all 12 G (row, head) pairs; each pair attends only over its own members (mask), so a
// row's key set is exactly its selection, as in the per-row kernel. A chunk whose unions are too large for their cost
// (little overlap, see uni_mode), and any group whose lists are not strictly ascending or hold invalid slots, go through
// the per-row kernel (today's arithmetic, bit for bit).
#define UMAXG    4                 // rows per group, at most
#define UKV      32                // keys per union tile (two buffers of 32 key rows fit next to P and the partials)
#define UPROW    (UKV + 8)         // P tile row stride: 80 B, conflict-free ldmatrix
#define UMAXR    (NH * UMAXG)      // 48 MMA rows = 3 row tiles of 16
#define UB_THR   512
#define UB_SMEM(G) ((size_t)(G) * IDX_K * 7)      // the G lists (int32), their merge (uint16), membership bits (uint8)
#define UB_PAD   0x7fffffff        // list slots past the count

// grid (ceil(T / G)), UB_THR threads, UB_SMEM(G) dynamic shared memory (56 KB at G = 4: a q-absorption block fits next to
// it, and the q absorption runs concurrently: this kernel comes first). Group b = rows [b G, b G + gn). The rows'
// lists (slots [0, count), the rest UB_PAD) go to shared memory, all loads of a thread in flight at once; any slot
// outside [0, Ccap) or a list that is not strictly ascending sends the group to the per-row kernel (whose semantics
// cover them: ignored slots, repeats weighted twice). Merge: entry (u, i) with value p takes rank
// i + sum_{v<u} #{L_v <= p} + sum_{v>u} #{L_v < p} (a stable merge by value, then row) from one branch-free 12-step
// binary search per other list (entries independent, so their searches overlap); the merged slot holds the source
// entry of a first occurrence (no lower row holds the value), 0xffff for a repeat. A two-pass warp-segmented stream
// compaction of
// the merged array gives U in ascending order: ulist[b][0 .. nu), entries (p << 4) | membership bits.
// uinfo[b] = [nu, lists valid, ceil(nu / 32) * cost, 256 * (the group's 64-key tiles in the per-row kernel)] (see
// uni_mode), cost = cost_far if the group's largest position >= far (the per-row gathers then come from DRAM rather
// than the L2, which favours the union), else cost_near.
__global__ void __launch_bounds__(UB_THR) mla_union_build_kernel(idx_sel sx, int T, int32_t* __restrict__ ulist,
                                                                 int32_t* __restrict__ uinfo, int cost_near, int cost_far,
                                                                 int far) {
    extern __shared__ __align__(16) int32_t ubuf[];
    __shared__ int nr[UMAXG], wt[UB_THR / 32];
    const int G = sx.ug;
    int32_t* Ls = ubuf;                                // [G][2048] the rows' lists
    uint16_t* Mg = (uint16_t*)(ubuf + G * IDX_K);      // [N] merged order: source entry u * 2048 + i, 0xffff = repeat
    uint8_t* Mk = (uint8_t*)(Mg + G * IDX_K);          // [G][2048] membership bits of entry (u, i)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int grp = blockIdx.x, r0 = grp * G, gn = min(G, T - r0), NE = G * (IDX_K / UB_THR);
    pdl_wait();                                        // sel / count are the predecessor's (the select kernel's) output
    pdl_trigger();                                     // the q absorption may launch and run next to this kernel
    if (tid < UMAXG) nr[tid] = tid < gn ? idx_count(sx, r0 + tid) : 0;
    __syncthreads();
    int v[UMAXG * (IDX_K / UB_THR)];                   // entry e = tid + k UB_THR: row e / 2048, slot e % 2048
#pragma unroll
    for (int k = 0; k < UMAXG * (IDX_K / UB_THR); ++k) {
        const int e = tid + k * UB_THR, u = e >> 11, i = e & (IDX_K - 1);
        v[k] = (k < NE && u < gn && i < nr[u]) ? sx.sel[(size_t)(r0 + u) * sx.sel_ld + i] : UB_PAD;
    }
    bool bad = false;
#pragma unroll
    for (int k = 0; k < UMAXG * (IDX_K / UB_THR); ++k) {
        const int e = tid + k * UB_THR, u = e >> 11, i = e & (IDX_K - 1);
        if (k < NE) Ls[e] = v[k];
        if (k < NE && u < gn && i < nr[u] && (v[k] < 0 || v[k] >= sx.Ccap)) bad = true;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < UMAXG * (IDX_K / UB_THR); ++k) {
        const int e = tid + k * UB_THR, u = e >> 11, i = e & (IDX_K - 1);
        if (k < NE && u < gn && i + 1 < nr[u] && v[k] >= Ls[e + 1]) bad = true;
    }
    const int anybad = __syncthreads_or(bad);
    int ntr = 0, N = 0;
    for (int u = 0; u < gn; ++u) {
        ntr += (nr[u] + AKV - 1) / AKV;
        N += nr[u];
    }
    int nu = 0;
    if (!anybad) {
#pragma unroll
        for (int k = 0; k < UMAXG * (IDX_K / UB_THR); ++k) {
            const int e = tid + k * UB_THR, u = e >> 11, i = e & (IDX_K - 1);
            if (k >= NE || u >= gn || i >= nr[u]) continue;
            const int p = v[k];
            int rank = i, mask = 1 << u, rep = 1;
#pragma unroll
            for (int w = 0; w < UMAXG; ++w) {
                if (w >= gn || w == u) continue;
                const int32_t* Lw = Ls + w * IDX_K;
                int b = 0;
#pragma unroll
                for (int st = IDX_K / 2; st > 0; st >>= 1) b += Lw[b + st - 1] < p ? st : 0;
                b += Lw[b] < p ? 1 : 0;                // b = #{L_w < p} (the padding is larger than any position)
                const int pres = b < nr[w] && Lw[b] == p;
                rank += b + (w < u ? pres : 0);
                mask |= pres << w;
                if (w < u && pres) rep = 0;
            }
            Mg[rank] = rep ? (uint16_t)e : (uint16_t)0xffff;
            Mk[e] = (uint8_t)mask;
        }
        __syncthreads();
        // compaction: warp w owns merged entries [w S, w S + S); pass 1 counts, one barrier, pass 2 writes
        const int S = ((N + UB_THR / 32 - 1) / (UB_THR / 32) + 31) & ~31;
        const int a0 = min(N, warp * S), a1 = min(N, a0 + S);
        int cnt = 0;
        for (int k0 = a0; k0 < a1; k0 += 32) {
            const int k = k0 + lane;
            cnt += __popc(__ballot_sync(0xffffffffu, k < a1 && Mg[k] != 0xffff));
        }
        if (lane == 0) wt[warp] = cnt;
        __syncthreads();
        int off = 0;
#pragma unroll
        for (int w = 0; w < UB_THR / 32; ++w) {
            off += w < warp ? wt[w] : 0;
            nu += wt[w];
        }
        int32_t* dst = ulist + (size_t)grp * G * IDX_K;
        for (int k0 = a0; k0 < a1; k0 += 32) {
            const int k = k0 + lane, src = k < a1 ? Mg[k] : 0xffff;
            const unsigned bal = __ballot_sync(0xffffffffu, src != 0xffff);
            if (src != 0xffff) dst[off + __popc(bal & ((1u << lane) - 1u))] = (Ls[src] << 4) | Mk[src];
            off += __popc(bal);
        }
    }
    if (tid == 0) {
        int pmax = -1;
        for (int u = 0; u < gn; ++u)
            if (nr[u] > 0) pmax = max(pmax, Ls[u * IDX_K + nr[u] - 1]);
        const int cost = min(pmax >= far ? cost_far : cost_near, 1 << 20);
        *(int4*)(uinfo + 4 * grp) = make_int4(nu, !anybad, ((nu + UKV - 1) / UKV) * cost, ntr * 256);
    }
}

// grid (ceil(T / G)), 128 * ceil(12 G / 16) threads, UNI_SMEM dynamic shared memory, one block per SM. Group b (if the
// chunk is in union mode): MMA rows r = 12 u + h (row b G + u, head h; rows >= 12 gn padding) in row tiles rt = r / 16;
// warp (rt, kq) = (warp / 4, warp % 4). The union list in tiles of 32 positions, each gathered once by one bulk copy
// per cache row (warp 0, mbarrier), into two buffers: tile j + 2 is in flight during tiles j and j + 1. Q stays in
// registers: warp (rt, kq) holds the A fragments of its 16 rows for dims [144 kq, 144 kq + 144) (36 registers) and
// computes partial scores of all 32 keys over them (fp32 MMA); warps kq = 1..3 hand their partials to warp kq = 0
// through shared memory, which adds them ((own + p1) + p2) + p3, masks (a key counts for row r iff its membership bit
// u = r / 12 is set, else -inf), and runs the online softmax of the row tile (row max by shuffles, bf16 weights to
// shared memory, the rescale factor of each row for the P.V warps). P.V: warp (rt, kq) latent dims
// [128 kq, 128 kq + 128) over the 32 keys, fp32 accumulators in registers. Output o_lat as bf16 hi / lo pairs, as the
// per-row prefill kernel writes them. (A first version kept Q in shared memory, 56 KB, which left room for one key
// buffer only: no overlap of gathers and work; it was 18-48 % slower and is not kept, see README.)
#define UNI_RED  (3 * 3 * 16 * 32)                  // partial scores [rt][kq - 1][16 values][32 lanes] fp32
#define UNI_SMEM ((2 * UKV * LROW + UMAXR * UPROW) * 2 + (UNI_RED + 2 * UMAXR) * 4 + 2 * UKV * 4)   // 97,664 B
__global__ void __launch_bounds__(384, 1) mla_uni_attn_kernel(const bf16* __restrict__ qabs, const bf16* __restrict__ lat,
                                                               int T, idx_sel sx, float sl2, const int32_t* __restrict__ ulist,
                                                               bf16* __restrict__ ohi, bf16* __restrict__ olo, int dbg) {
    extern __shared__ __align__(128) unsigned char smem[];
    bf16* Ls = (bf16*)smem;                      // [2][UKV][LROW]
    bf16* Ps = Ls + 2 * UKV * LROW;              // [48][UPROW]
    float* red = (float*)(Ps + UMAXR * UPROW);   // [UNI_RED]
    float* al_s = red + UNI_RED;                  // [48] rescale factor of the tile, then 1 / L
    float* l_s = al_s + UMAXR;                   // [48]
    int* sm = (int*)(l_s + UMAXR);               // [2][UKV] membership bits of the buffered tiles
    __shared__ __align__(8) unsigned long long bar_[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int rt = warp >> 2, kq = warp & 3;
    const int G = sx.ug, grp = blockIdx.x, r0 = grp * G, gn = min(G, T - r0), R = NH * gn;
    __shared__ int ush;
    // No wait before reading: this kernel follows the per-row kernel, so it launches only after every block of that
    // kernel waited for the q absorption (which waited for the union build). The wait before exiting makes this
    // kernel's completion imply the per-row kernel's, which the v projection relies on.
    if (!uni_mode(sx, grp, gridDim.x, &ush)) {         // the per-row kernel takes this group
        pdl_wait();
        return;
    }
    const int nu = sx.uinfo[4 * grp], ntile = (nu + UKV - 1) / UKV;
    const int32_t* ul = ulist + (size_t)grp * G * IDX_K;
    const uint32_t bar0 = smem_u32(&bar_[0]), bar1 = smem_u32(&bar_[1]);
    const int mlat12 = g_mla_mlat12;
    const uint32_t rbytes = mlat12 ? MLAT12_ROW_BYTES : (DQK * 2);
    const uint32_t sm_off = mlat12 ? MLAT12_SMEM_OFF : 0u;
    const int ra = rt * 16 + g, rb = ra + 8;
    const int ua = ra < R ? ra / NH : 8, ub = rb < R ? rb / NH : 8;
    if (tid == 0) {
        mbar_init(bar0);
        mbar_init(bar1);
    }
    __syncthreads();
    // warp 0 gathers tile jj into buffer jj & 1: lane k copies union slot 32 jj + k, entry ee (loaded ahead; rows past
    // the union: zeros)
#define UNI_ENTRY(jj) ((jj) * UKV + lane < nu ? ul[(jj) * UKV + lane] : -1)
#define UNI_ISSUE(jj, ee)                                                                                               \
    do {                                                                                                               \
        const int b_ = (jj) & 1, ns_ = min(UKV, nu - (jj) * UKV), e_ = (ee);                                           \
        bf16* Lb_ = Ls + b_ * UKV * LROW;                                                                              \
        sm[b_ * UKV + lane] = e_ >= 0 ? e_ & 15 : 0;                                                                   \
        if (!(dbg & 1)) {                                                                                              \
            for (int c_ = ns_ * 72 + lane; c_ < UKV * 72; c_ += 32)                                                    \
                *(uint4*)(Lb_ + (c_ / 72) * LROW + (c_ % 72) * 8) = make_uint4(0, 0, 0, 0);                            \
            if (lane == 0) mbar_expect(b_ ? bar1 : bar0, (uint32_t)ns_ * rbytes);                                      \
            __syncwarp();                                                                                              \
            if (e_ >= 0) bulk_g2s(smem_u32((uint8_t*)(Lb_ + lane * LROW) + sm_off), mla_lat_row_ptr(lat, mla_prow(e_ >> 4)), rbytes, b_ ? bar1 : bar0); \
        }                                                                                                              \
    } while (0)
    if (warp == 0) {
        const int e0 = UNI_ENTRY(0), e1 = UNI_ENTRY(1);
        if (ntile > 0) UNI_ISSUE(0, e0);
        if (ntile > 1) UNI_ISSUE(1, e1);
    }
    uint32_t qf[9][4];                                 // Q A fragments: rows ra / rb, dims 144 kq + 16 ks + ...
    {
        const bool ok0 = ra < R, ok1 = rb < R;
        const uint32_t* p0 = (const uint32_t*)(qabs + ((size_t)r0 * NH + (ok0 ? ra : 0)) * DQK + 144 * kq) + tq;
        const uint32_t* p1 = (const uint32_t*)(qabs + ((size_t)r0 * NH + (ok1 ? rb : 0)) * DQK + 144 * kq) + tq;
#pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            qf[ks][0] = ok0 ? p0[8 * ks] : 0u;
            qf[ks][1] = ok1 ? p1[8 * ks] : 0u;
            qf[ks][2] = ok0 ? p0[8 * ks + 4] : 0u;
            qf[ks][3] = ok1 ? p1[8 * ks + 4] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, L0 = 0.0f, L1 = 0.0f;   // kq = 0 warps
    __syncthreads();                                   // sm of tiles 0, 1
    for (int j = 0; j < ntile; ++j) {
        const int b = j & 1;
        bf16* Lb = Ls + b * UKV * LROW;
        const int enext = warp == 0 && j + 2 < ntile ? UNI_ENTRY(j + 2) : -1;   // in flight during this tile
        if (!(dbg & 1)) {
            mbar_wait(b ? bar1 : bar0, (uint32_t)(j >> 1) & 1u);
            if (mlat12) {
                const int ns_cur = min(UKV, nu - j * UKV);
                for (int r = warp; r < ns_cur; r += (int)(blockDim.x >> 5))
                    mlat12_unpack_row_smem(Lb + r * LROW, lane, g_mla_mlat12_spill);
                __syncthreads();
            }
        }
        if (j == 0) pdl_trigger();                     // inputs landed: the v projection may launch (it waits)
        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
        {
            const uint32_t kb = smem_u32(Lb + ((lane & 7) + (lane >> 4) * 8) * LROW + 144 * kq + ((lane >> 3) & 1) * 8);
#pragma unroll
            for (int ks = 0; ks < (dbg & 2 ? 0 : 9); ++ks) {
                uint32_t b0[4], b1[4];
                ldsm4(b0, kb + ks * 32);
                ldsm4(b1, kb + 16 * LROW * 2 + ks * 32);
                mma16816(sc[0], qf[ks], b0[0], b0[1]);
                mma16816(sc[1], qf[ks], b0[2], b0[3]);
                mma16816(sc[2], qf[ks], b1[0], b1[1]);
                mma16816(sc[3], qf[ks], b1[2], b1[3]);
            }
        }
        if (kq) {
            float* rp = red + (rt * 3 + kq - 1) * 16 * 32 + lane;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) rp[(n * 4 + e) * 32] = sc[n][e];
        }
        __syncthreads();                               // partials in shared memory
        if (kq == 0) {
            const float* rp = red + rt * 3 * 16 * 32 + lane;
            const int* smb = sm + b * UKV;
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int s0 = smb[8 * n + 2 * tq], s1 = smb[8 * n + 2 * tq + 1];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int q = n * 4 + e;
                    const float v = ((sc[n][e] + rp[q * 32]) + rp[(16 + q) * 32]) + rp[(32 + q) * 32];
                    const int bits = (e & 1) ? s1 : s0, u = e < 2 ? ua : ub;
                    sc[n][e] = ((bits >> u) & 1) ? v * sl2 : -INFINITY;
                }
                mx0 = fmaxf(mx0, fmaxf(sc[n][0], sc[n][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[n][2], sc[n][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
            const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
            const float mu0 = n0 == -INFINITY ? 0.0f : n0, mu1 = n1 == -INFINITY ? 0.0f : n1;
            const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
            m0 = n0;
            m1 = n1;
            float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                // the fp32 weights form the normalizer; P.V uses them rounded to bf16
                const float e0 = exp2f(sc[n][0] - mu0), e1 = exp2f(sc[n][1] - mu0), e2 = exp2f(sc[n][2] - mu1), e3 = exp2f(sc[n][3] - mu1);
                const uint32_t p0 = pack_bf16(e0, e1);
                const uint32_t p1 = pack_bf16(e2, e3);
                *(uint32_t*)(Ps + ra * UPROW + 8 * n + 2 * tq) = p0;
                *(uint32_t*)(Ps + rb * UPROW + 8 * n + 2 * tq) = p1;
                l0 += e0 + e1;
                l1 += e2 + e3;
            }
            l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
            l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
            L0 = L0 * al0 + l0;
            L1 = L1 * al1 + l1;
            if (tq == 0) {
                al_s[ra] = al0;
                al_s[rb] = al1;
            }
        }
        __syncthreads();                               // P and the rescale factors in shared memory
        {
            const float a0 = al_s[ra], a1 = al_s[rb];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][0] *= a0;
                o[i][1] *= a0;
                o[i][2] *= a1;
                o[i][3] *= a1;
            }
            const int arow = (lane & 7) + ((lane >> 3) & 1) * 8, acol = (lane >> 4) * 8;
#pragma unroll
            for (int kk = 0; kk < UKV / 16; ++kk) {
                if (dbg & 2) break;
                uint32_t a[4];
                ldsm4(a, smem_u32(Ps + (rt * 16 + arow) * UPROW + kk * 16 + acol));
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t bb[4];
                    ldsm4t(bb, smem_u32(Lb + (kk * 16 + arow) * LROW + kq * 128 + dp * 16 + acol));
                    mma16816(o[2 * dp], a, bb[0], bb[1]);
                    mma16816(o[2 * dp + 1], a, bb[2], bb[3]);
                }
            }
        }
        __syncthreads();                               // buffer b, P, the partials and al_s are free
        if (warp == 0 && j + 2 < ntile) UNI_ISSUE(j + 2, enext);
    }
#undef UNI_ISSUE
#undef UNI_ENTRY
    if (kq == 0 && tq == 0) {
        l_s[ra] = L0;
        l_s[rb] = L1;
        if (sx.lse) {                                  // the one writer of these (row, head) pairs; a row of the group
            if (ra < R) sx.lse[(size_t)r0 * NH + ra] = lse_of(m0, L0);   // with no member key: -inf
            if (rb < R) sx.lse[(size_t)r0 * NH + rb] = lse_of(m1, L1);
        }
    }
    __syncthreads();
    const float la = l_s[ra], lb = l_s[rb];
    const float i0 = la > 0.0f ? 1.0f / la : 0.0f, i1 = lb > 0.0f ? 1.0f / lb : 0.0f;
    const size_t ga = (size_t)r0 * NH + ra, gb = (size_t)r0 * NH + rb;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const size_t col = kq * 128 + tq * 2 + i * 8;
        if (ra < R) {
            const float x0 = o[i][0] * i0, x1 = o[i][1] * i0;
            const uint32_t hi = pack_bf16(x0, x1);
            *(uint32_t*)(ohi + ga * DLAT + col) = hi;
            *(uint32_t*)(olo + ga * DLAT + col) = pack_bf16(x0 - bf_lo(hi), x1 - bf_hi(hi));
        }
        if (rb < R) {
            const float x0 = o[i][2] * i1, x1 = o[i][3] * i1;
            const uint32_t hi = pack_bf16(x0, x1);
            *(uint32_t*)(ohi + gb * DLAT + col) = hi;
            *(uint32_t*)(olo + gb * DLAT + col) = pack_bf16(x0 - bf_lo(hi), x1 - bf_hi(hi));
        }
    }
    pdl_wait();
}

// grid (48), 128 threads: L2 prefetch of the kv_b slice (W_kb and W_vb, 3 MB) and the latent cache rows [0, C).
__global__ void __launch_bounds__(128) mla_prefetch_kernel(const bf16* __restrict__ kvb_w, const bf16* __restrict__ lat,
                                                           const int* __restrict__ d_pos, int T, int cap) {
    l2_prefetch_part((const char*)kvb_w, (size_t)NH * 256 * DLAT * 2, blockIdx.x, gridDim.x, threadIdx.x, 128);
    l2_prefetch_part((const char*)lat, (size_t)min(*d_pos + T, cap) * DQK * 2, blockIdx.x, gridDim.x, threadIdx.x, 128);
}

// ------------------------------------------------------------------------------------------------ host side
extern "C" int k31_mla_set_pmap(const int* pm) { return cudaMemcpyToSymbol(g_mla_pm, &pm, sizeof pm) == cudaSuccess ? 0 : -1; }
extern "C" int k31_mla_set_mlat12(int on, const __nv_bfloat16* spill_buf) {
    if (cudaMemcpyToSymbol(g_mla_mlat12, &on, sizeof on) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbol(g_mla_mlat12_spill, &spill_buf, sizeof spill_buf) != cudaSuccess) return -1;
    return 0;
}
static size_t a256(size_t x) { return (x + 255) & ~(size_t)255; }

typedef struct { size_t qabs, wo, wm, wl, olat, bytes; } dec_layout;

static void dec_plan_ns(int T, size_t ns, dec_layout* L) {
    const size_t R = (size_t)NH * T;
    L->qabs = 0;
    L->wo = L->qabs + a256(R * DQK * 2);
    L->wm = L->wo + a256(ns * R * DLAT * 4);
    L->wl = L->wm + a256(ns * R * 4);
    L->olat = L->wl + a256(ns * R * 4);
    L->bytes = L->olat + a256(R * DLAT * 4);
}
static void dec_plan(int T, int Cmax, dec_layout* L) { dec_plan_ns(T, (size_t)((Cmax + AKV - 1) / AKV), L); }

// prefill chunk of T rows: q_abs [12 T][576] bf16, o_lat hi and lo [12 T][512] bf16 each
static size_t pf_bytes(int T) { return a256((size_t)NH * T * DQK * 2) + 2 * a256((size_t)NH * T * DLAT * 2); }

// indexed path, T <= 16: blocks per row and key tiles per block (about 48 blocks, one per SM; T = 1: 32 x 1)
static void idx_plan(int T, int* nsplit, int* tps) {
    int ns = 48 / T;
    if (ns < 1) ns = 1;
    if (ns > IDX_TILES) ns = IDX_TILES;
    int tp = (IDX_TILES + ns - 1) / ns;
    if (k31_mla_idx_tps > 0) tp = k31_mla_idx_tps > IDX_TILES ? IDX_TILES : k31_mla_idx_tps;
    *tps = tp;
    *nsplit = (IDX_TILES + tp - 1) / tp;
}

static int g_attn_smem_set = 0;
static int set_attn_smem() {
    if (g_attn_smem_set) return K31_OK;
    K31_CUDA(cudaFuncSetAttribute(mla_lat_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ATT_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_idx_attn_kernel_t<0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_idx_attn_kernel_t<1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_idx_attn_kernel_t<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_idx_attn_kernel_t<1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_vproj_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, VT_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_uni_attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, UNI_SMEM));
    K31_CUDA(cudaFuncSetAttribute(mla_union_build_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)UB_SMEM(UMAXG)));
    g_attn_smem_set = 1;
    return K31_OK;
}

// union group size of the prefill entry (0: off); the env is read once
static int union_g() {
    if (k31_mla_union < 0) {
        const char* e = getenv("K31_MLA_UNION");
        k31_mla_union = e ? atoi(e) : 0;
    }
    return k31_mla_union >= 2 && k31_mla_union <= UMAXG ? k31_mla_union : 0;
}
static int union_chunk(int G) { return G * 48 * (k31_mla_union_waves < 1 ? 1 : k31_mla_union_waves); }
// union prefill chunk of T rows: q_abs, o_lat hi / lo as pf_bytes, then the union lists [T][2048] and [T][4] int32
static size_t uni_bytes(int T) { return pf_bytes(T) + a256((size_t)T * IDX_K * 4) + a256((size_t)T * 16); }

extern "C" size_t k31_mla_decode_workspace_bytes(int T, int Cmax) {
    if (T < 1 || T > MAXT || Cmax < 1 || Cmax > AKV * MAXSPLIT) return 0;
    if (set_attn_smem()) return 0;             // one-time kernel attribute, done outside any graph capture
    dec_layout L;
    dec_plan(T, Cmax, &L);
    return L.bytes;
}

static int al16(const void* p) { return ((uintptr_t)p & 15) == 0; }

// launch with the programmatic-stream-serialization attribute (pdl != 0) or plainly
static int launch(const void* fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, void** args, int pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 1 : 0;
    K31_CUDA(cudaLaunchKernelExC(&cfg, fn, args));
    return K31_OK;
}

extern "C" int k31_mla_cache_append(const __nv_bfloat16* kva, int M, const __nv_bfloat16* norm_w, float eps,
                                    const int* d_pos, __nv_bfloat16* lat, int Cmax, cudaStream_t stream) {
    if (M < 0 || !kva || !norm_w || !d_pos || !lat || Cmax < 1) return K31_ERR_ARG;
    if (!al16(kva) || !al16(norm_w) || !al16(lat)) return K31_ERR_ARG;
    if (M == 0) return K31_OK;
    mla_cache_append_kernel<<<M, 64, 0, stream>>>(kva, norm_w, eps, d_pos, lat, Cmax);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_mla_decode_absorbed_tree(const k31_mla_dec_args* a, int T, const k31_tree_dev* d_tree,
                                            void* workspace, cudaStream_t stream) {
    if (!a || T < 1 || T > MAXT || a->Cmax < 1 || a->Cmax > AKV * MAXSPLIT) return K31_ERR_ARG;
    if (!a->q || !a->lat || !a->kvb_w || !a->out || !a->d_pos || !workspace) return K31_ERR_ARG;
    if (!al16(a->lat) || !al16(a->kvb_w) || ((uintptr_t)a->q & 3) || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
    if (a->q_ld < NH * DQ || a->out_ld < NH * 128) return K31_ERR_ARG;
    if (set_attn_smem()) return K31_ERR_CUDA;
    dec_layout L;
    dec_plan(T, a->Cmax, &L);
    char* w = (char*)workspace;
    bf16* qabs = (bf16*)(w + L.qabs);
    float* wo = (float*)(w + L.wo);
    float* wm = (float*)(w + L.wm);
    float* wl = (float*)(w + L.wl);
    float* olat = (float*)(w + L.olat);
    const float sl2 = (float)(1.0 / sqrt((double)DQ) * 1.4426950408889634);
    const int R = NH * T, ns = (a->Cmax + AKV - 1) / AKV;
    const bf16* q = a->q;
    int q_ld = a->q_ld, Tv = T, out_ld = a->out_ld, pf = k31_mla_dec_prefetch;
    const bf16* kvb_w = a->kvb_w;
    const bf16* lat = a->lat;
    const int* d_pos = a->d_pos;
    const k31_tree_dev* dt_arg = (T >= 3) ? d_tree : 0;
    bf16* out = a->out;
    float slv = sl2;
    const bf16* qabs_c = qabs;
    const float* wo_c = wo;
    const float* wm_c = wm;
    const float* wl_c = wl;
    const float* olat_c = olat;
    idx_sel sx = {};                                   // dense: no selection
    float* o32 = 0;                                    // bf16 output
    if (k31_mla_dec_stages & 1) {
        void* args[] = {&q, &q_ld, &Tv, &kvb_w, &qabs, &lat, &d_pos, &pf, &sx};
        if (launch((const void*)mla_qabs_kernel, dim3(NH, DLAT / 64), dim3(128), 0, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 2) {
        void* args[] = {&qabs_c, &lat, &Tv, &d_pos, &slv, &wo, &wm, &wl, &kvb_w, &pf, &dt_arg};
        if (launch((const void*)mla_lat_attn_kernel, dim3(ns, ((R + 15) / 16 + ATT_GPB - 1) / ATT_GPB), dim3(128), ATT_SMEM, stream, args,
                   k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (T == 1 && k31_mla_dec_fuse) {                  // decode: kernels 3 + 4 in one launch
        if (k31_mla_dec_stages & 12) {
            void* args[] = {&d_pos, &wo_c, &wm_c, &wl_c, &kvb_w, &out, &sx, &o32};
            if (launch((const void*)mla_vproj_fused1_kernel, dim3(NH, 128 / VF_ROWS), dim3(256), 0, stream, args,
                       k31_mla_dec_pdl))
                return K31_ERR_CUDA;
        }
        return K31_OK;
    }
    if (k31_mla_dec_stages & 4) {
        void* args[] = {&Tv, &d_pos, &wo_c, &wm_c, &wl_c, &olat, &sx};
        if (launch((const void*)mla_lat_combine_kernel_t<0>, dim3(R, DLAT / 128), dim3(128), 0, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 8) {
        void* args[] = {&Tv, &olat_c, &kvb_w, &out, &out_ld, &o32, &sx};
        if (launch((const void*)mla_vproj_kernel, dim3(NH, 128 / 8), dim3(128), 0, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    return K31_OK;
}

extern "C" int k31_mla_decode_absorbed(const k31_mla_dec_args* a, int T, void* workspace, cudaStream_t stream) {
    return k31_mla_decode_absorbed_tree(a, T, 0, workspace, stream);
}

extern "C" int k31_mla_decode_prefetch(const k31_mla_dec_args* a, int T, cudaStream_t stream) {
    if (!a || T < 1 || T > MAXT || !a->lat || !a->kvb_w || !a->d_pos || a->Cmax < 1) return K31_ERR_ARG;
    mla_prefetch_kernel<<<48, 128, 0, stream>>>(a->kvb_w, a->lat, a->d_pos, T, a->Cmax);
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ indexed entries
extern "C" size_t k31_mla_idx_workspace_bytes(int T) {
    if (T < 1) return 0;
    if (set_attn_smem()) return 0;             // one-time kernel attributes, done outside any graph capture
    size_t best = 0;
    dec_layout L;
    for (int t = 1; t <= (T < MAXT ? T : MAXT); ++t) {
        int ns, tps;
        idx_plan(t, &ns, &tps);
        dec_plan_ns(t, (size_t)ns, &L);
        if (L.bytes > best) best = L.bytes;
    }
    size_t pf = pf_bytes(T < k31_mla_idx_chunk ? T : k31_mla_idx_chunk);   // prefill entry: one chunk
    const int G = union_g();
    if (G) {                                           // union prefill: one union chunk
        const size_t u = uni_bytes(T < union_chunk(G) ? T : union_chunk(G));
        if (u > pf) pf = u;
    }
    return pf > best ? pf : best;
}

// the DCP outputs of a call (kernels/mla/mla_dcp.h): lse [T][12], fp32 output [T][out_ld] instead of the bf16 one, the
// count-driven decode plan; all 0 for the plain entries
typedef struct {
    float* lse;
    float* out32;
    int dyn;
    int nb;                                            // head blocks (decode: one launch set over all; prefill: a loop)
    long long qbs, wbs, obs, lbs;                      // element strides between head blocks: q, kvb_w, out / out32, lse
} dcp_out;

static int idx_check(const k31_mla_idx_args* a, int T, const void* workspace, const dcp_out* o) {
    if (!a || T < 1 || !a->q || !a->lat || !a->kvb_w || !(a->out || o->out32) || !a->sel || !a->count || !workspace)
        return K31_ERR_ARG;
    if (!al16(a->lat) || !al16(a->kvb_w) || ((uintptr_t)a->q & 3) || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
    if (a->q_ld < NH * DQ || a->out_ld < NH * 128 || a->sel_ld < IDX_K || a->Ccap < 1) return K31_ERR_ARG;
    if (((uintptr_t)o->lse & 3) || ((uintptr_t)o->out32 & 3)) return K31_ERR_ARG;
    return K31_OK;
}

// q_abs, indexed attention and the merge / v projection of rows [row0, row0 + T) (T <= 16 when nsplit > 1)
static int idx_launch(const k31_mla_idx_args* a, int row0, int T, int nsplit, int tps, const dcp_out* od, void* workspace,
                      cudaStream_t stream) {
    dec_layout L;
    dec_plan_ns(T, (size_t)nsplit, &L);
    const int nb = od->nb < 1 ? 1 : od->nb;            // head block hb: its own workspace section at hb L.bytes
    char* w = (char*)workspace;
    bf16* qabs = (bf16*)(w + L.qabs);
    float* wo = (float*)(w + L.wo);
    float* wm = (float*)(w + L.wm);
    float* wl = (float*)(w + L.wl);
    float* olat = (float*)(w + L.olat);
    float sl2 = (float)(1.0 / sqrt((double)DQ) * 1.4426950408889634);
    const bf16* q = a->q + (size_t)row0 * a->q_ld;
    bf16* out = od->out32 ? 0 : a->out + (size_t)row0 * a->out_ld;
    float* o32 = od->out32 ? od->out32 + (size_t)row0 * a->out_ld : 0;
    int q_ld = a->q_ld, Tv = T, out_ld = a->out_ld, pf = k31_mla_dec_prefetch;
    int mode = (pf ? IDX_LOOKAHEAD : 0) | (k31_mla_idx_bulk ? IDX_BULK : 0);
    const bf16* kvb_w = a->kvb_w;
    const bf16* lat = a->lat;
    const int* d_pos = 0;
    const bf16* qabs_c = qabs;
    const float* wo_c = wo;
    const float* wm_c = wm;
    const float* wl_c = wl;
    const float* olat_c = olat;
    idx_sel sx = {};
    sx.sel = a->sel + (size_t)row0 * a->sel_ld;
    sx.cnt = a->count + row0;
    sx.sel_ld = a->sel_ld;
    sx.Ccap = a->Ccap;
    sx.tps = tps;
    sx.nsplit = nsplit;
    sx.hilo = 0;
    sx.lse = od->lse ? od->lse + (size_t)row0 * NH : 0;
    sx.dyn = od->dyn;
    // + the W_vb prefetch of the single-block DCP decode entry (with several head blocks it slows the W_kb stream down:
    // T = 1, nb = 8: 151 instead of 145 us, T = 4: 225 instead of 188 us; one block: 22.8 instead of 25.2 us a call)
    const int pfq = pf | (od->dyn && nb == 1 && k31_mla_dcp_vbpf ? 2 : 0);
    if (nb > 1) {
        sx.qbs = od->qbs;
        sx.wbs = od->wbs;
        sx.obs = od->obs;
        sx.lbs = od->lbs;
        sx.wsbs = (long long)L.bytes;
        sx.qabsbs = (long long)L.bytes;
    }
    const int nz = (T + MAXT - 1) / MAXT;
    if (k31_mla_dec_stages & 1) {
        void* args[] = {&q, &q_ld, &Tv, &kvb_w, &qabs, &lat, &d_pos, (void*)&pfq, &sx};
        if (launch((const void*)mla_qabs_kernel, dim3(NH, DLAT / 64, nz * nb), dim3(128), 0, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 2) {
        void* args[] = {&qabs_c, &lat, &Tv, &sx, &sl2, &wo, &wm, &wl, &olat, &mode};
        if (launch((const void*)mla_idx_attn_kernel_t<0>, dim3(nsplit, T, nb), dim3(128), IDX_SMEM, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (nsplit > 1 && T == 1 && k31_mla_dec_fuse) {    // decode: split merge + v projection in one launch
        if (k31_mla_dec_stages & 12) {
            void* args[] = {&d_pos, &wo_c, &wm_c, &wl_c, &kvb_w, &out, &sx, &o32};
            if (launch((const void*)mla_vproj_fused1_kernel, dim3(NH, 128 / VF_ROWS, nb), dim3(256), 0, stream, args,
                       k31_mla_dec_pdl))
                return K31_ERR_CUDA;
        }
        return K31_OK;
    }
    if (nsplit > 1 && (k31_mla_dec_stages & 4)) {
        void* args[] = {&Tv, &d_pos, &wo_c, &wm_c, &wl_c, &olat, &sx};
        if (launch((const void*)mla_lat_combine_kernel_t<0>, dim3(NH * T, DLAT / 128, nb), dim3(128), 0, stream, args,
                   k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 8) {
        void* args[] = {&Tv, &olat_c, &kvb_w, &out, &out_ld, &o32, &sx};
        if (launch((const void*)mla_vproj_kernel, dim3(NH, 128 / 8, nz * nb), dim3(128), 0, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    return K31_OK;
}

static int decode_idx(const k31_mla_idx_args* a, int T, const dcp_out* od, void* workspace, cudaStream_t stream) {
    if (T > MAXT) return K31_ERR_ARG;
    const int rc = idx_check(a, T, workspace, od);
    if (rc) return rc;
    if (set_attn_smem()) return K31_ERR_CUDA;
    int nsplit, tps;
    idx_plan(T, &nsplit, &tps);
    return idx_launch(a, 0, T, nsplit, tps, od, workspace, stream);
}

extern "C" int k31_mla_decode_absorbed_idx(const k31_mla_idx_args* a, int T, void* workspace, cudaStream_t stream) {
    const dcp_out od = {0, 0, 0, 1, 0, 0, 0, 0};
    return decode_idx(a, T, &od, workspace, stream);
}

// prefill group of rows [row0, row0 + T): tensor-core q_abs, one attention block per row (32 tiles, o_lat as hi / lo),
// tensor-core v projection
static int pf_launch(const k31_mla_idx_args* a, int row0, int T, const dcp_out* od, void* workspace, cudaStream_t stream) {
    char* w = (char*)workspace;
    bf16* qabs = (bf16*)w;
    float* ohi = (float*)(w + a256((size_t)NH * T * DQK * 2));
    float* olo = (float*)((char*)ohi + a256((size_t)NH * T * DLAT * 2));
    float sl2 = (float)(1.0 / sqrt((double)DQ) * 1.4426950408889634);
    const bf16* q = a->q + (size_t)row0 * a->q_ld;
    bf16* out = od->out32 ? 0 : a->out + (size_t)row0 * a->out_ld;
    float* o32 = od->out32 ? od->out32 + (size_t)row0 * a->out_ld : 0;
    int q_ld = a->q_ld, Tv = T, out_ld = a->out_ld, pf = k31_mla_dec_prefetch;
    const bf16* kvb_w = a->kvb_w;
    const bf16* lat = a->lat;
    const bf16* qabs_c = qabs;
    const bf16* ohi_c = (const bf16*)ohi;
    const bf16* olo_c = (const bf16*)olo;
    float* nul = 0;
    int late = 0;
    idx_sel sx = {};
    sx.sel = a->sel + (size_t)row0 * a->sel_ld;
    sx.cnt = a->count + row0;
    sx.sel_ld = a->sel_ld;
    sx.Ccap = a->Ccap;
    sx.tps = IDX_TILES;
    sx.nsplit = 1;
    sx.hilo = 1;
    sx.lse = od->lse ? od->lse + (size_t)row0 * NH : 0;
    if (k31_mla_dec_stages & 1) {
        void* args[] = {&q, &q_ld, &Tv, &kvb_w, &qabs, &lat, &pf, &sx, &late};
        if (launch((const void*)mla_qabs_tc_kernel, dim3(NH, DLAT / 128, (T + 63) / 64), dim3(128), 0, stream, args,
                   k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 2) {                      // wo = o_lat lo, olat = o_lat hi; no lookahead prefetch
        int mode = k31_mla_idx_bulk ? IDX_BULK : 0;
        void* args[] = {&qabs_c, &lat, &Tv, &sx, &sl2, &olo, &nul, &nul, &ohi, &mode};
        if (launch((const void*)mla_idx_attn_kernel_t<0>, dim3(1, T), dim3(128), IDX_SMEM, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 8) {
        const int nz = T > 48 ? 2 : 1;                 // 48 blocks from 49 rows on
        void* args[] = {&Tv, &ohi_c, &olo_c, &kvb_w, &out, &out_ld, &o32};
        if (launch((const void*)mla_vproj_tc_kernel, dim3(NH, 2, nz), dim3(128), VT_SMEM, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    return K31_OK;
}

// union prefill group of rows [row0, row0 + T), groups of G rows: union build, tensor-core q_abs (concurrent with the
// build), per-row attention (the groups of a chunk the decision sends back; blocks of union rows exit), union attention
// (the other groups, on the SMs the per-row blocks leave), tensor-core v projection
// first = 0 (DCP multi-block prefill, head blocks after the first of a chunk): the chunk's union lists are already in the
// workspace (same selections), so no build; the q absorption then waits for its predecessor (the previous head block's
// v projection) at its start as usual.
static int pf_launch_union(const k31_mla_idx_args* a, int row0, int T, int G, const dcp_out* od, int first, void* workspace,
                           cudaStream_t stream) {
    char* w = (char*)workspace;
    const size_t oq = a256((size_t)NH * T * DQK * 2), oo = a256((size_t)NH * T * DLAT * 2);
    bf16* qabs = (bf16*)w;
    bf16* ohi = (bf16*)(w + oq);
    bf16* olo = (bf16*)(w + oq + oo);
    int32_t* ulist = (int32_t*)(w + oq + 2 * oo);
    int32_t* uinfo = (int32_t*)(w + oq + 2 * oo + a256((size_t)T * IDX_K * 4));
    float sl2 = (float)(1.0 / sqrt((double)DQ) * 1.4426950408889634);
    const bf16* q = a->q + (size_t)row0 * a->q_ld;
    bf16* out = od->out32 ? 0 : a->out + (size_t)row0 * a->out_ld;
    float* o32 = od->out32 ? od->out32 + (size_t)row0 * a->out_ld : 0;
    int q_ld = a->q_ld, Tv = T, out_ld = a->out_ld, pf = k31_mla_dec_prefetch;
    int cost = k31_mla_union_cost[G], cost_far = k31_mla_union_cost_far[G], far = k31_mla_union_far;
    const bf16* kvb_w = a->kvb_w;
    const bf16* lat = a->lat;
    const bf16* qabs_c = qabs;
    const bf16* ohi_c = ohi;
    const bf16* olo_c = olo;
    const int32_t* ulist_c = ulist;
    float* ohi_f = (float*)ohi;
    float* olo_f = (float*)olo;
    float* nul = 0;
    idx_sel sx = {};
    sx.sel = a->sel + (size_t)row0 * a->sel_ld;
    sx.cnt = a->count + row0;
    sx.sel_ld = a->sel_ld;
    sx.Ccap = a->Ccap;
    sx.tps = IDX_TILES;
    sx.nsplit = 1;
    sx.hilo = 1;
    sx.ug = G;
    sx.lse = od->lse ? od->lse + (size_t)row0 * NH : 0;
    const int ng = (T + G - 1) / G, nrt = (NH * G + 15) / 16;
    int late = first && (k31_mla_dec_stages & (2 | 16)) ? 1 : 0;
    if (first && (k31_mla_dec_stages & (2 | 16))) {    // the build first (16: the build alone, test knob)
        void* args[] = {&sx, &Tv, &ulist, &uinfo, &cost, &cost_far, &far};
        if (launch((const void*)mla_union_build_kernel, dim3(ng), dim3(UB_THR), UB_SMEM(G), stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 1) {                      // runs next to the build, waits for it at its end
        void* args[] = {&q, &q_ld, &Tv, &kvb_w, &qabs, &lat, &pf, &sx, &late};
        if (launch((const void*)mla_qabs_tc_kernel, dim3(NH, DLAT / 128, (T + 63) / 64), dim3(128), 0, stream, args,
                   k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    sx.uinfo = uinfo;
    if (k31_mla_dec_stages & 2) {                      // per-row kernel first: its groups then run next to the union ones
        {
            int mode = k31_mla_idx_bulk ? IDX_BULK : 0;
            void* args[] = {&qabs_c, &lat, &Tv, &sx, &sl2, &olo_f, &nul, &nul, &ohi_f, &mode};
            if (launch((const void*)mla_idx_attn_kernel_t<0>, dim3(1, T), dim3(128), IDX_SMEM, stream, args, k31_mla_dec_pdl))
                return K31_ERR_CUDA;
        }
        int dbg = k31_mla_union_dbg;
        void* args[] = {&qabs_c, &lat, &Tv, &sx, &sl2, &ulist_c, &ohi, &olo, &dbg};
        if (launch((const void*)mla_uni_attn_kernel, dim3(ng), dim3(128 * nrt), UNI_SMEM, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    if (k31_mla_dec_stages & 8) {
        const int nz = T > 48 ? 2 : 1;
        void* args[] = {&Tv, &ohi_c, &olo_c, &kvb_w, &out, &out_ld, &o32};
        if (launch((const void*)mla_vproj_tc_kernel, dim3(NH, 2, nz), dim3(128), VT_SMEM, stream, args, k31_mla_dec_pdl))
            return K31_ERR_CUDA;
    }
    return K31_OK;
}

// head block hb of a DCP call: its q / kvb_w / out / out32 / lse
static void hb_args(const k31_mla_idx_args* a, const dcp_out* od, int hb, k31_mla_idx_args* ab, dcp_out* ob) {
    *ab = *a;
    *ob = *od;
    ab->q = a->q + hb * od->qbs;
    ab->kvb_w = a->kvb_w + hb * od->wbs;
    if (a->out) ab->out = a->out + hb * od->obs;
    if (od->out32) ob->out32 = od->out32 + hb * od->obs;
    if (od->lse) ob->lse = od->lse + hb * od->lbs;
    ob->nb = 1;
}

// prefill: chunks of rows, and per chunk the head blocks one after the other (one union build per chunk; the chunk's
// gathered rows are then still in the L2 for the next head block). Each head block runs exactly the single-block
// kernels on the same chunks, so the result is bit for bit that of one call per head block.
static int prefill_idx(const k31_mla_idx_args* a, int T, const dcp_out* od, void* workspace, cudaStream_t stream) {
    const int rc = idx_check(a, T, workspace, od);
    if (rc) return rc;
    const int nb = od->nb < 1 ? 1 : od->nb;
    if (!od->out32 && (((uintptr_t)a->out & 1) || (a->out_ld & 1) || (nb > 1 && (od->obs & 1)))) return K31_ERR_ARG;
    if (nb > 1 && ((od->qbs & 1) || (od->wbs & 7) || od->qbs < 0 || od->wbs < 0 || od->obs < 0 || od->lbs < 0))
        return K31_ERR_ARG;
    if (set_attn_smem()) return K31_ERR_CUDA;
    const int G = union_g();
    k31_mla_idx_args ab;
    dcp_out ob;
    if (G && a->Ccap <= (1 << 27)) {                   // union entries hold (position << 4) | membership bits
        const int uc = union_chunk(G);
        for (int r0 = 0; r0 < T; r0 += uc)
            for (int hb = 0; hb < nb; ++hb) {
                hb_args(a, od, hb, &ab, &ob);
                const int rc2 = pf_launch_union(&ab, r0, T - r0 < uc ? T - r0 : uc, G, &ob, hb == 0, workspace, stream);
                if (rc2) return rc2;
            }
        return K31_OK;
    }
    const int ch = k31_mla_idx_chunk < 1 ? 1 : k31_mla_idx_chunk;
    for (int r0 = 0; r0 < T; r0 += ch)
        for (int hb = 0; hb < nb; ++hb) {
            hb_args(a, od, hb, &ab, &ob);
            const int rc2 = pf_launch(&ab, r0, T - r0 < ch ? T - r0 : ch, &ob, workspace, stream);
            if (rc2) return rc2;
        }
    return K31_OK;
}

extern "C" int k31_mla_prefill_absorbed_idx(const k31_mla_idx_args* a, int T, void* workspace, cudaStream_t stream) {
    const dcp_out od = {0, 0, 0, 1, 0, 0, 0, 0};
    return prefill_idx(a, T, &od, workspace, stream);
}

// ------------------------------------------------------------------------------------------------ DCP entries (mla_dcp.h)
// The same calls with the lse / fp32 outputs; the decode plan spreads the tiles by the largest count (dyn).
extern "C" int k31_mla_decode_absorbed_idx_lse(const k31_mla_idx_args* a, float* lse, float* out32, int T, void* workspace,
                                               cudaStream_t stream) {
    const dcp_out od = {lse, out32, 1, 1, 0, 0, 0, 0};
    return decode_idx(a, T, &od, workspace, stream);
}
extern "C" int k31_mla_prefill_absorbed_idx_lse(const k31_mla_idx_args* a, float* lse, float* out32, int T, void* workspace,
                                                cudaStream_t stream) {
    const dcp_out od = {lse, out32, 0, 1, 0, 0, 0, 0};
    return prefill_idx(a, T, &od, workspace, stream);
}

// head blocks of a DCP call: block hb at q + hb q_bs, kvb_w + hb kvb_bs, out (out32) + hb out_bs, lse + hb lse_bs
static int dcp_od(const k31_mla_dcp_args* d, int dyn, dcp_out* od) {
    if (!d || d->nb < 1 || d->nb > K31_MLA_DCP_MAXB) return K31_ERR_ARG;
    od->lse = d->lse;
    od->out32 = d->out32;
    od->dyn = dyn;
    od->nb = d->nb;
    od->qbs = d->q_bs;
    od->wbs = d->kvb_bs;
    od->obs = d->out_bs;
    od->lbs = d->lse_bs;
    return K31_OK;
}
extern "C" size_t k31_mla_dcp_workspace_bytes(int T, int nb) {
    if (T < 1 || nb < 1 || nb > K31_MLA_DCP_MAXB) return 0;
    size_t best = k31_mla_idx_workspace_bytes(T);       // prefill: the head blocks reuse one chunk's buffers in turn
    if (!best) return 0;
    dec_layout L;
    for (int t = 1; t <= (T < MAXT ? T : MAXT); ++t) {  // decode: one workspace section per head block
        int ns, tps;
        idx_plan(t, &ns, &tps);
        dec_plan_ns(t, (size_t)ns, &L);
        if ((size_t)nb * L.bytes > best) best = (size_t)nb * L.bytes;
    }
    return best;
}
extern "C" int k31_mla_decode_absorbed_idx_dcp(const k31_mla_dcp_args* d, int T, void* workspace, cudaStream_t stream) {
    dcp_out od;
    if (dcp_od(d, 1, &od)) return K31_ERR_ARG;
    if (d->nb > 1 && ((od.qbs & 1) || (od.wbs & 7) || od.qbs < 0 || od.wbs < 0 || od.obs < 0 || od.lbs < 0)) return K31_ERR_ARG;
    return decode_idx(&d->a, T, &od, workspace, stream);
}
extern "C" int k31_mla_prefill_absorbed_idx_dcp(const k31_mla_dcp_args* d, int T, void* workspace, cudaStream_t stream) {
    dcp_out od;
    if (dcp_od(d, 0, &od)) return K31_ERR_ARG;
    return prefill_idx(&d->a, T, &od, workspace, stream);
}
extern "C" int k31_mla_prefill_absorbed_idx_dcp2(const k31_mla_dcp_args* d0, const k31_mla_dcp_args* d1, int T,
                                                 void* workspace, cudaStream_t stream) {
    dcp_out od0, od1;
    if (dcp_od(d0, 0, &od0) || dcp_od(d1, 0, &od1)) return K31_ERR_ARG;
    const k31_mla_idx_args *a0 = &d0->a, *a1 = &d1->a;
    if (a0->lat != a1->lat || a0->Ccap != a1->Ccap || a0->sel != a1->sel || a0->sel_ld != a1->sel_ld || a0->count != a1->count)
        return K31_ERR_ARG;
    int rc = idx_check(a0, T, workspace, &od0);
    if (rc) return rc;
    rc = idx_check(a1, T, workspace, &od1);
    if (rc) return rc;
    const int nb0 = od0.nb < 1 ? 1 : od0.nb, nb1 = od1.nb < 1 ? 1 : od1.nb;
    if (!od0.out32 && (((uintptr_t)a0->out & 1) || (a0->out_ld & 1) || (nb0 > 1 && (od0.obs & 1)))) return K31_ERR_ARG;
    if (!od1.out32 && (((uintptr_t)a1->out & 1) || (a1->out_ld & 1) || (nb1 > 1 && (od1.obs & 1)))) return K31_ERR_ARG;
    if (nb0 > 1 && ((od0.qbs & 1) || (od0.wbs & 7) || od0.qbs < 0 || od0.wbs < 0 || od0.obs < 0 || od0.lbs < 0)) return K31_ERR_ARG;
    if (nb1 > 1 && ((od1.qbs & 1) || (od1.wbs & 7) || od1.qbs < 0 || od1.wbs < 0 || od1.obs < 0 || od1.lbs < 0)) return K31_ERR_ARG;
    if (set_attn_smem()) return K31_ERR_CUDA;
    const int G = union_g();
    k31_mla_idx_args ab;
    dcp_out ob;
    if (G && a0->Ccap <= (1 << 27)) {
        const int uc = union_chunk(G);
        for (int r0 = 0; r0 < T; r0 += uc) {
            const int tc = T - r0 < uc ? T - r0 : uc;
            for (int hb = 0; hb < nb0; ++hb) {
                hb_args(a0, &od0, hb, &ab, &ob);
                const int rc2 = pf_launch_union(&ab, r0, tc, G, &ob, hb == 0, workspace, stream);
                if (rc2) return rc2;
            }
            for (int hb = 0; hb < nb1; ++hb) {
                hb_args(a1, &od1, hb, &ab, &ob);
                const int rc2 = pf_launch_union(&ab, r0, tc, G, &ob, 0, workspace, stream);
                if (rc2) return rc2;
            }
        }
        return K31_OK;
    }
    const int ch = k31_mla_idx_chunk < 1 ? 1 : k31_mla_idx_chunk;
    for (int r0 = 0; r0 < T; r0 += ch) {
        const int tc = T - r0 < ch ? T - r0 : ch;
        for (int hb = 0; hb < nb0; ++hb) {
            hb_args(a0, &od0, hb, &ab, &ob);
            const int rc2 = pf_launch(&ab, r0, tc, &ob, workspace, stream);
            if (rc2) return rc2;
        }
        for (int hb = 0; hb < nb1; ++hb) {
            hb_args(a1, &od1, hb, &ab, &ob);
            const int rc2 = pf_launch(&ab, r0, tc, &ob, workspace, stream);
            if (rc2) return rc2;
        }
    }
    return K31_OK;
}

// ------------------------------------------------------------------------------------------------ DCP absorbed exchange
// Decode / verify (T <= 16) under DCP with the exchange of absorbed queries and latent partials (mla_dcp.h): a member
// absorbs only its own heads (a), runs the attention core of the group's D head blocks over its local lists with no
// kv_b reads (b), and the owner of a head block merges the D latent partials and projects with its own W_vb (c). The
// first kernel of each entry is launched plainly (its predecessor is a collective or the select step).
extern "C" int k31_mla_dcp_qabs(const __nv_bfloat16* q, int q_ld, int T, const __nv_bfloat16* kvb_w, __nv_bfloat16* qabs,
                                cudaStream_t stream) {
    if (!q || !kvb_w || !qabs || T < 1 || T > MAXT || q_ld < NH * DQ) return K31_ERR_ARG;
    if (((uintptr_t)q & 3) || !al16(kvb_w) || !al16(qabs)) return K31_ERR_ARG;
    idx_sel sx = {};
    int Tv = T, pf = 0;                                // no prefetch (no selection yet): the q absorption alone
    const int* d_pos = 0;
    const bf16* lat = 0;
    void* args[] = {(void*)&q, &q_ld, &Tv, (void*)&kvb_w, &qabs, &lat, &d_pos, &pf, &sx};
    return launch((const void*)mla_qabs_kernel, dim3(NH, DLAT / 64, 1), dim3(128), 0, stream, args, 0);
}

extern "C" int k31_mla_dcp_attn_core(const k31_mla_dcp_core_args* a, int T, void* workspace, cudaStream_t stream) {
    if (!a || T < 1 || T > MAXT || a->nb < 1 || a->nb > K31_MLA_DCP_MAXB || !workspace || ((uintptr_t)workspace & 255))
        return K31_ERR_ARG;
    if (!a->qabs || !al16(a->qabs) || (a->qabs_bs & 7) || a->qabs_bs < 0 || !a->lat || !al16(a->lat) || a->Ccap < 1)
        return K31_ERR_ARG;
    if (a->qabs_mbs < 0 || (a->qabs_mbs & 7) || (a->qabs_mbs > 0 && (a->nb & 1))) return K31_ERR_ARG;
    if (a->out_deinterleave && (a->nb & 1)) return K31_ERR_ARG;
    if (!a->sel || !a->count || a->sel_ld < IDX_K || !a->part || a->part_bs < 0 || a->lse_bs < 0) return K31_ERR_ARG;
    if (((uintptr_t)a->part & (a->part_f32 ? 3 : 1)) || ((uintptr_t)a->lse & 3)) return K31_ERR_ARG;
    if (set_attn_smem()) return K31_ERR_CUDA;
    // the decode plan without the test knob (a one-split plan would bypass the combine that writes the partials)
    int tps, nsplit;
    core_plan(T, &nsplit, &tps);
    const int nb = a->nb;
    dec_layout L;
    dec_plan_ns(T, (size_t)nsplit, &L);
    // block descriptor: n <= T rows from the device, the plan of n rows made by the kernels. Grids for any n:
    // attention (gx, 1, nb), gx = the most (row, split) blocks of an n <= T; combine (min(12 T, 48), 4, nb) over the
    // 12 n rows. One workspace layout for every n: wo [gx][12][512] fp32 at 0, wm / wl [gx][12] (<= the T-row layout
    // of the n with the most blocks: within k31_mla_dcp_workspace_bytes(T, nb))
    int gx = 0;
    if (a->blk) {
        for (int t = 1; t <= T; ++t) {
            int nst, tpt;
            core_plan(t, &nst, &tpt);
            if (nst * t > gx) gx = nst * t;
        }
        L.wo = 0;
        L.wm = a256((size_t)gx * NH * DLAT * 4);
        L.wl = L.wm + a256((size_t)gx * NH * 4);
        L.olat = L.wl;                                 // not written (the combine writes part)
        L.bytes = L.wl + a256((size_t)gx * NH * 4);
    }
    char* w = (char*)workspace;
    float* wo = (float*)(w + L.wo);
    float* wm = (float*)(w + L.wm);
    float* wl = (float*)(w + L.wl);
    float* olat = (float*)(w + L.olat);
    const float* wo_c = wo;
    const float* wm_c = wm;
    const float* wl_c = wl;
    float sl2 = (float)(1.0 / sqrt((double)DQ) * 1.4426950408889634);
    int Tv = T, mode = (k31_mla_dec_prefetch ? IDX_LOOKAHEAD : 0) | (k31_mla_idx_bulk ? IDX_BULK : 0);
    const bf16* qabs = a->qabs;
    const bf16* lat = a->lat;
    const int* d_pos = 0;
    idx_sel sx = {};
    sx.sel = a->sel;
    sx.cnt = a->count;
    sx.sel_ld = a->sel_ld;
    sx.Ccap = a->Ccap;
    sx.tps = tps;
    sx.nsplit = nsplit;
    sx.dyn = 1;
    sx.lse = a->lse;
    sx.lbs = a->lse_bs;
    sx.obs = a->part_bs;
    sx.wsbs = (long long)L.bytes;
    sx.qabsbs = a->qabs_bs * 2;
    sx.qabs_mbs = a->qabs_mbs * 2;
    sx.part = a->part;
    sx.pf32 = a->part_f32 ? 1 : 0;
    sx.deint_d = a->out_deinterleave ? (nb >> 1) : 0;
    sx.blk = a->blk;
    const dim3 ga = a->blk ? dim3(gx, 1, nb) : dim3(nsplit, T, nb);
    const dim3 gc = a->blk ? dim3(NH * T < 48 ? NH * T : 48, DLAT / 128, nb) : dim3(NH * T, DLAT / 128, nb);
    {
        void* args[] = {&qabs, &lat, &Tv, &sx, &sl2, &wo, &wm, &wl, &olat, &mode};
        const void* fk = a->blk
            ? (a->qabs_mbs > 0 ? (const void*)mla_idx_attn_kernel_t<1, 1> : (const void*)mla_idx_attn_kernel_t<1, 0>)
            : (a->qabs_mbs > 0 ? (const void*)mla_idx_attn_kernel_t<0, 1> : (const void*)mla_idx_attn_kernel_t<0, 0>);
        if (launch(fk, ga, dim3(128), IDX_SMEM, stream, args, 0)) return K31_ERR_CUDA;
    }
    void* args[] = {&Tv, &d_pos, &wo_c, &wm_c, &wl_c, &olat, &sx};
    if (launch(a->blk ? (const void*)mla_lat_combine_kernel_t<1> : (const void*)mla_lat_combine_kernel_t<0>, gc, dim3(128), 0, stream, args, k31_mla_dec_pdl))
        return K31_ERR_CUDA;
    return K31_OK;
}

extern "C" int k31_mla_dcp_merge_vproj(const k31_mla_dcp_vmerge_args* a, int T, void* workspace, cudaStream_t stream) {
    if (!a || T < 1 || T > MAXT || a->D < 1 || a->D > DCP_MAXD || !a->part || !a->lse || !a->kvb_w || !a->out) return K31_ERR_ARG;
    if (a->out_ld < NH * 128 || !al16(a->kvb_w) || ((uintptr_t)a->lse & 3) || a->part_bs < 0 || a->lse_bs < 0) return K31_ERR_ARG;
    if (((uintptr_t)a->part & (a->part_f32 ? 7 : 3)) || (a->part_bs & 1)) return K31_ERR_ARG;   // pairs of dims (T = 1)
    const void* part = a->part;
    int pf32 = a->part_f32 ? 1 : 0, D = a->D;
    long long pbs = a->part_bs, lbs = a->lse_bs;
    const float* lse = a->lse;
    const bf16* kvb_w = a->kvb_w;
    bf16* out = a->out;
    if (T == 1) {
        void* args[] = {(void*)&part, &pf32, &pbs, (void*)&lse, &lbs, &D, (void*)&kvb_w, &out};
        return launch((const void*)mla_dcp_mvproj1_kernel, dim3(NH, 128 / VF_ROWS), dim3(256), 0, stream, args, 0);
    }
    if (!workspace || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
    float* olat = (float*)workspace;                   // [12 T][512] fp32
    const float* olat_c = olat;
    {
        void* args[] = {(void*)&part, &pf32, &pbs, (void*)&lse, &lbs, &D, &olat};
        if (launch((const void*)mla_dcp_lmerge_kernel, dim3(NH * T, DLAT / 128), dim3(128), 0, stream, args, 0)) return K31_ERR_CUDA;
    }
    int Tv = T, out_ld = a->out_ld;
    float* o32 = 0;
    idx_sel sx = {};
    void* args[] = {&Tv, &olat_c, (void*)&kvb_w, &out, &out_ld, &o32, &sx};
    if (launch((const void*)mla_vproj_kernel, dim3(NH, 128 / 8, 1), dim3(128), 0, stream, args, k31_mla_dec_pdl)) return K31_ERR_CUDA;
    return K31_OK;
}
