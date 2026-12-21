// pex.h: PEX (Pendant EXperts) - cold routed experts computed on pendant nodes outside the TP group.
//
// A PEX node is linked to one TP rank (its "home") by a direct cable. For a MoE layer the TP ranks route as usual
// (every rank has the same latent rows and top-16); the experts the map gives to PEX node p are taken out of the TP
// ranks' slots (ridx -1, so the TP ranks neither read their weights nor add them), the home rank of p sends the latent
// rows and the routing to p, p computes its experts whole (the 8 TP slices one after the other, each exactly as that TP
// rank would) and sends back y_p[M][3584] fp32, which the home rank adds to its fp32 partial sums before the MoE
// all-reduce. Sum over the ranks + the PEX outputs = the layer's routed output (fp32 order differs from the TP-only
// path at rounding level). Decode / verify steps (M <= 16) only so far; prefill keeps every expert on the TP ranks.
//
// Map (tools/pex_map.py): "PEXMAP1\0", int32 n_pex, int32 home[n_pex], int8 owner[93][896] (-1 = TP).
// Slices (tools/pex_pack.py): DIR/p<p>/L??.s<r>.safetensors = TP rank r's slices of the experts p owns in layer L.
// Engine env: K31_PEX=<map> turns PEX on; K31_PEX_EMU=<dir>: emulation, the home rank computes its PEX nodes' experts
// itself from DIR (same arithmetic as a PEX node, no link; to check the split and the merge); K31_PEX_LINK=
// "p:dev:server_ip:port[,...]": the links of this rank's PEX nodes (host/pexlink.h).
#pragma once
#include "k31.h"
#include <stdint.h>
#include <cuda_runtime.h>

#define K31_PEX_MAX     8
#define K31_PEX_HDR     16                                 // request header: u32 magic, layer, M, 0
#define K31_PEX_MAGIC   0x31584550u                        // "PEX1"
#define K31_PEX_ROW     (K31_D * 2 + K31_TOPK * 8)         // request bytes a row: bf16 latent, int32 ridx[16], fp32 rw[16]
#define K31_PEX_RES_ROW (K31_D * 4)                        // response bytes a row: fp32 [3584]
#define K31_PEX_MROWS   16                                 // decode / verify rows (graphs, parallel slices)
#define K31_PEX_MMAX    7936                               // prefill rows a request (the engine's --mmax)
#define K31_PEX_DUAL_FLAG 0x400u                           // compact prefill split across 2 TP parents (Link 0 + Link 1)
static inline int pex_dual_mmax1(int mmax) { return (mmax + 1) / 2 + 16; }

struct k31_pex_map { int n_pex; int home[K31_PEX_MAX]; int8_t owner[K31_LAYERS][K31_E]; };
struct k31_pex_arq_cache;
struct k31_pex_tables {                                    // the experts one PEX node owns, as the 8 TP slices of a layer
    k31_moe_layer t[K31_LAYERS][8];                        // tables of all 896 entries; non-owned entries are null
    int have[K31_LAYERS];                                  // layer has owned experts
    void* buf[K31_LAYERS][8];
    size_t bytes;
    // the same experts whole (the 8 slices put back together: w1 / w3 columns, w2 rows; i = 3072): one
    // k31_moe_experts_dev call a request instead of 8 (each call has ~40 us of fixed cost at decode sizes)
    int whole;                                             // pex_compute uses w (1) or the slices (0)
    k31_moe_layer w[K31_LAYERS];
    void* wbuf[K31_LAYERS];
    // the 8 slice calls side by side on 8 streams (fork / join with events, capturable), each with its own
    // workspace and output, then y = ((y0 + y1) + ...) + y7 in one kernel: the same bits as the calls one after another
    int par;
    cudaStream_t ps[8]; cudaEvent_t ev_fork, ev_join[8];
    void* pws[8]; size_t pws_bytes; float* py[8];
    int par_rows;                                          // rows the parallel buffers cover (decode 16; pexd: prefill too)
    // K31_XMIX (tests): a layer whose owned experts come in both forms (u8 [93][896] file, 1 = MXFP4): t
    // holds the EXL3 ones, t2 the MXFP4 ones (each with the other form's experts absent, only their tensors loaded);
    // mx_d [896] u8 on the device; pex_compute splits the routing and adds the two sums (pex_mix_buffers first)
    int mixed[K31_LAYERS]; int n_mixed;                  // K31_XMIX_TWO=1: two tables (t, t2), two calls a slice
    int n_mix1;                                          // default: layers in one table of both forms (K31_MOE_FMT_MIX in t)
    k31_moe_layer t2[K31_LAYERS][8]; void* buf2[K31_LAYERS][8]; uint8_t* mx_d[K31_LAYERS];
    char dir[512]; int pex;                              // where the tables came from (pex_node_bits reads there again)
    // a placement (K31_PEX_DIR3): the buffers of the experts read from its files
    // (EXL3 slice s, MXFP4 slice q) beside the parts' ones (buf, buf2)
    void* buf3[K31_LAYERS][8]; void* buf4[K31_LAYERS][8];
    // optional ARQ residual pools attached to T->t[L][s] via K31_PEX_ARQ_DIR / K31_ARQ_DIR
    int n_arq;
    uint32_t* arq_gu_d1[K31_LAYERS][8];
    __half*   arq_gu_d1s[K31_LAYERS][8];
    uint32_t* arq_dn_d1[K31_LAYERS][8];
    __half*   arq_dn_d1s[K31_LAYERS][8];
    int32_t*  arq_rtab[K31_LAYERS][8][3];
    // optional dynamic NVMe cache (K31_PEX_ARQ_MODE=cache)
    struct k31_pex_arq_cache* arq_cache;
    // optional async EXL3-3 <-> MXFP4 live swapper (K31_LIVE_MIX=1)
    struct k31_livemix* livemix;
};
// K31_XMIX: the calling thread's scratch for mixed layers (split routing, the second sum) for requests up to
// `rows` rows; call before any capture (pexd: in each link thread). No-op without mixed layers.
int pex_mix_buffers(const k31_pex_tables* T, int rows);
// the largest k31_moe_workspace_bytes over the node's tables (t and t2) for `rows` rows
size_t pex_tables_ws_bytes(const k31_pex_tables* T, int rows);
// set up the parallel slice calls (streams, events, workspaces for up to K31_PEX_MROWS rows); T->par = 1
int pex_tables_par(k31_pex_tables* T);
// the same for requests up to `rows` rows (prefill waves on a PEX node: 8 workspaces and outputs of that size)
int pex_tables_par_rows(k31_pex_tables* T, int rows);
// build T->w from the slices (after pex_tables_load); checks that the shared vectors agree across the slices
int pex_tables_whole(k31_pex_tables* T, const k31_pex_map* map, int p);

int pex_map_load(const char* path, k31_pex_map* m);
// load the slices of PEX node p (bits checked against the files, one K a layer)
int pex_tables_load(k31_pex_tables* T, const char* dir, int p, const k31_pex_map* map);
void pex_tables_free(k31_pex_tables* T);

// PEX dynamic NVMe residual cache hooks (no-op when T->arq_cache == NULL)
int  pex_arq_on_req(k31_pex_tables* T, int L, const int32_t* ridx, int M, cudaStream_t s);
int  pex_arq_step_end(k31_pex_tables* T, cudaStream_t s);
void pex_arq_print_stats(const k31_pex_tables* T);
int  pex_arq_stats(const k31_pex_tables* T, uint64_t* hits, uint64_t* misses, uint64_t* promotes, uint64_t* evictions, uint64_t* nvme_bytes);

// kernels (host/pex.cu); P = M * 16 slots
int pex_mask_tp(const int32_t* ridx, const int8_t* owner_L, int P, int32_t* ridx_tp, cudaStream_t s);          // PEX -> -1
int pex_mask_own(const int32_t* ridx, const int8_t* owner_L, int p, int P, int32_t* ridx_p, cudaStream_t s);   // not p -> -1
int pex_pack_req(uint8_t* req, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, cudaStream_t s);
int pex_add_f32(float* y, const float* x, size_t n, cudaStream_t s);
// a PEX node's work for one request: y[M][D] = sum over s = 0..7 (in order, fp32) of the slice-s experts of node p
// (ridx masked to p's experts; ytmp [M][D], ridx_p [M * 16] scratch; ws for k31_moe_experts_dev)
int pex_compute(const k31_pex_tables* T, int L, const int8_t* owner_L, int p, const __nv_bfloat16* lat, const int32_t* ridx,
                const float* rw, int M, float* y, float* ytmp, int32_t* ridx_p, void* ws, size_t ws_bytes, cudaStream_t s);

// ---- engine side (host/fwd.cpp calls these)
struct k31_pex_eng;
// from env (K31_PEX, K31_PEX_EMU, K31_PEX_LINK); 0 = PEX off (*out = 0) or on, < 0 = error
int pex_eng_init(k31_pex_eng** out, int rank, int world, int mmax);
// the RoCE communicator whose proxy thread also runs this rank's PEX link proxies (call before
// pex_eng_init; K31_PEX_SHARE_PROXY=0: the links keep their own proxy threads, as before). NULL: own threads.
void pex_eng_set_proxy_host(struct k31_roce* roce);
// this layer / step uses PEX (any M <= mmax since stage 2: decode, verify and prefill; the map has PEX experts in the layer)
int pex_eng_on(const k31_pex_eng* P, int L, int M);
int pex_eng_home(const k31_pex_eng* P);      // 1 = this rank has PEX nodes (it waits for their answers)
int pex_eng_info(const k31_pex_eng* P, int* n_pex, float* pex_share);   // rank-identical PEX node count & offloaded expert fraction
// right after the top-k: the TP slots without the PEX experts (returned), and the home rank's requests on their way
const int32_t* pex_eng_begin(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw,
                             cudaStream_t s, int* err);
// after this rank's experts: the home rank adds its PEX nodes' outputs to y32 (link: wait for the response; emulation:
// compute them here)
int pex_eng_end(k31_pex_eng* P, int L, int M, const __nv_bfloat16* lat, const int32_t* ridx, const float* rw, float* y32,
                void* ws, size_t ws_bytes, cudaStream_t s);
// direct BF16 chunk scatter-add of compact PEX responses straight into AS_M(c) RoCE send slots (zero FP32 y32/ycomp bounce)
int pex_eng_can_y16(const k31_pex_eng* P, int M);
int pex_eng_chunk_needs_y16(const k31_pex_eng* P, int row_lo, int row_hi);
int pex_eng_wait_y16(k31_pex_eng* P, cudaStream_t s);
int pex_eng_scatter_chunk_y16(k31_pex_eng* P, __nv_bfloat16* chunk_base, int row_lo, int row_hi, cudaStream_t s);
int pex_eng_done_y16(k31_pex_eng* P, cudaStream_t s);
// K31_PEX_CHECK=1 (emulation, K31_GRAPH=0): the home rank also runs its OWN slice of its PEX nodes' experts twice, from
// its model table (own) and from the PEX slice of the same rank (the copied bytes), and counts the bitwise differences
// of the two fp32 outputs (must be 0); a line a step with the totals (host sync: for checks only)
int pex_eng_check(k31_pex_eng* P, int L, int M, const k31_moe_layer* own, const __nv_bfloat16* lat, const int32_t* ridx,
                  const float* rw, void* ws, size_t ws_bytes, cudaStream_t s);

// ---- the exchange: experts change places between a PEX node and the TP ranks while the engine runs
// . MXFP4 tables only: every expert's slices have the same size (3 matrices x
// K31_MX4_SLICE_BYTES a rank, 8 ranks), so the one that comes is written over the bytes of the one that leaves, and the
// device tables (entries read by the kernels at run time) and the owner map are rewritten: no allocation, no file, the
// captured graphs stay. A pair = expert a on PEX node p and expert b on the TP ranks, same layer; counts do not change.
//   every TP rank: its slices of the b's -> the home rank of p (all-to-all); the home rank: one link request with the
//   b's 8 slices each, the node writes them over the a's and answers with the a's 8 slices; the home rank -> every rank
//   its slice of the a's (all-to-all); every rank writes them over its b's, moves the table entries, sets the map.
// The engine must be idle (no step between). A failure after the node has answered leaves the ranks unlike: the caller
// stops every rank (as Expert Atlas's swap). The packs on disk still hold the old placement: a restart needs them packed
// for the new map.
// Link request of an exchange: header {magic, layer, n pairs, K31_PEX_SWAP_FLAG}, then n x {int32 a, int32 b} in a
// block of K31_PEX_SWAP_MAX pairs, then n x [8 slices][3 matrices in table order w1, w3, w2] of the b's; the answer is
// the same block of the a's.
#define K31_PEX_SWAP_FLAG   0x100u
#define K31_PEX_SWAP_MAX    8
#define K31_PEX_SWAP_HDR    (K31_PEX_HDR + K31_PEX_SWAP_MAX * 8)
#define K31_PEX_SWAP_EXPERT ((size_t)24 * K31_MX4_SLICE_BYTES)
#define K31_PEX_SWAP_NOTE   64            // between the ranks: every peer's block ends with a word {K31_PEX_SWAP_WORD, 1 fine | 2 could not}
#define K31_PEX_SWAP_WORD   0x50575358u   // "XSWP"
struct k31_comm;
// pairs one link request holds (0: the link's areas are smaller than an expert, a small --mmax; or no links)
int pex_eng_swap_cap(const k31_pex_eng* P);
// can these pairs be exchanged? From the map and the layer's table kind only, so every rank answers the same.
// 0 yes; 1 no PEX links here (emulation / off); 2 bad layer or node; 3 not MXFP4; 4 a is not on node p or b is not on TP;
// 5 an expert twice; 6 the link is too small; 7 too many pairs
int pex_eng_swap_check(const k31_pex_eng* P, const k31_moe_layer* own, int L, int p, const int* a, const int* b, int n);
// the exchange of n <= K31_PEX_SWAP_MAX pairs (checked before), on every rank in step. 0 ok; < 0: stop every rank.
// -3: a rank's tables or the node could not, and every rank was told: all return it at the same point, the TP ranks'
// experts unchanged (the node's may be changed). Other < 0: this rank failed alone (CUDA, NCCL, memory).
int pex_eng_swap(k31_pex_eng* P, struct k31_comm* c, k31_moe_layer* own, int L, int p, const int* a, const int* b, int n, cudaStream_t s);
// the node's side (pexd): writes the b's over the a's, moves the 8 tables' entries and the owner map (host and device),
// puts the a's into out. 0 ok (*out_bytes = the answer), < 0 refused before anything changed, > 0 failed after.
int pex_node_swap(k31_pex_tables* T, int8_t* own_h, int8_t* owner_d, int pex, const void* req, size_t bytes, void* out, size_t out_max,
                  size_t* out_bytes, cudaStream_t s);

// ---- the 3 / 4
// bit exchange on a Pendant: its experts keep their place, a pair (u of Lu EXL3 -> MXFP4, d of Ld MXFP4 -> EXL3) changes
// bytes and the two entries in each of the 8 slice tables. The node reads the new bytes from its own pack files (the EXL3-3
// part's at --dir, the MXFP4 part's at K31_PEX_DIR2). Link requests: header {magic, arg, n, K31_PEX_BITS_FLAG | op}:
//   PLAN (op 1, n x int32 {engine batch, Lu, u, Ld, d} follow): check and start reading; COMMIT (op 2, arg = engine
//   batch): wait for that batch's reads, then bytes and entries (between the steps of its home rank); ABORT (op 3).
// Answer: 16 bytes, int32 {K31_PEX_BITS_WORD, code (K31_BITS_*; COMMIT 0 / -1), 0, 0}.
#define K31_PEX_BITS_FLAG   0x200u
#define K31_PEX_BITS_WORD   0x53544942      // "BITS"
enum { K31_PEX_BITS_PLAN = 1, K31_PEX_BITS_COMMIT = 2, K31_PEX_BITS_ABORT = 3 };
int pex_eng_nodes(const k31_pex_eng* P);                        // PEX nodes of the map
int pex_eng_owner(const k31_pex_eng* P, int L, int e);          // -1 the TP ranks, else the node
// one request to node p on this rank's link and its answer (ans[4]). 0 answered, 1 this rank is not p's home, < 0 failed
int pex_eng_bits_req(k31_pex_eng* P, int p, int op, int arg, const int32_t* body, int n, int32_t* ans, cudaStream_t s);
// the node's side (pexd, on its link thread): ans[4] filled; 0 = answer it, < 0 = the tables may be half changed: stop
int pex_node_bits(k31_pex_tables* T, const int8_t* own_h, int pex, const void* req, size_t bytes, int32_t* ans, cudaStream_t s);
