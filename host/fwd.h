// fwd.h: the stage-1 (correctness) TP8 forward of Kimi-K3.1-Pro: NCCL collectives, cuBLAS BF16 GEMMs, EXL3 experts.
#pragma once
#include "model.h"
#include "comm.h"
#include "vision.h"
#include <cublas_v2.h>

#define DCP_RB 128              // DCP: rows a block of the candidate exchange (fwd.cpp)
#define K31_PROF_CAP 16384      // phase marks a profiled call (K31_PROF=2: a wave of 4 chunks x 93 layers)
#define K31_MB_MAX 8                         // lanes of a batched decode step (serve K31_LANES <= 8)
#define K31_MB_GRAPHS 64
struct k31_engine {
    k31_model* m;
    k31_comm* c;
    cudaStream_t s;
    cublasHandle_t cb;
    int Mmax, Cmax, pos;                       // rows per call, context capacity, tokens already in the caches
    // long context (Cmax > 2048): DSA indexer. Key caches per MLA layer (shared with the shadows), per-step buffers.
    int long_ctx;
    int ixb_np;                                // >0: physical pages per layer with certified DSA Box n Ball bounds tail
    uint8_t* ixk[K31_LAYERS];                  // [k31_dsa_cache_bytes(Cmax) (+ bounds)] index keys of every position (from token 0)
    BF16 *ix_gates, *ix_a, *ix_u;              // [M][32] raw gates, [M][128] wk.x (prefill), [M][4096] wq_b.q_lora (prefill)
    void* ix_qbuf; int32_t *ix_sel, *ix_count; // [M][K31_DSA_Q_BYTES], [M + 128][2048], [M]
    int32_t *ix_selr, *ix_c2048;               // shared selection: this rank's rows [M / world + 32][2048]; [M] = 2048
    int ix_share;                              // K31_IX_SHARE: -1 auto (prefill chunks from position 16384 on), 0 off, 1 on
    int *d_posg, *h_posg;                      // positions of the 16-row select groups of a prefill chunk (device, pinned)
    int* d_sync2;                              // device int for k31_dsa_key_append (stays 0)
    int Cdense;                                // positions the dense MLA paths attend: min(Cmax, 2048), the model's dense limit
    // DCP: the MLA latent and index-key caches of a group of dcp ranks
    // hold one copy split by 64-position pages (page P on member P % dcp at local page P / dcp); positions < 2048 are
    // also kept whole in mden for the dense paths. Shared with the shadows (pointers copied).
    int dcp, dcp_j, cap_local;                 // dcp = 1: off; member index; rows of a local cache (whole pages)
    int dcp_rows;                              // rows the DCP per-call buffers hold (the pipelined parent: 128; else Mmax)
    k31_comm* dc;                              // the group's communicator (dcp > 1; dcp = world: a copy of the world's)
    BF16* mden[K31_LAYERS];                    // [2048][576] the dense region of the latent cache (dcp > 1)
    BF16* kvb_g[K31_LAYERS];                   // [dcp][3072][512] kv_b slices of the group's members (dcp > 1)
    BF16* kvb_g_h1[K31_LAYERS];                // [dcp][3072][512] Half-1 kv_b slices of the group's members (TP4 with dcp > 1)
    // DCP per-call buffers (Mmax rows; dcp > 1): q_b outputs of the group, candidates of a row block, the local
    // selection, the attention partials and their lse (send / receive), the normed latent rows before the scatter
    BF16 *dq_all;                              // [dcp][M][2304]
    int32_t *dc_pos, *dc_cnt; uint32_t* dc_key;  // decode: candidates of the group [dcp][16][2048] (+ [dcp][16])
    // prefill: this member's candidates of every row [Mp][2048] (rows in order, Mp = dcp x cg x 16 padded), the ones of
    // its own rows from every member [dcp][cg x 16][2048], its merged selections [cg x 16][2048] and all counts [Mp]
    int32_t *dc_spos, *dc_scnt, *dc_rpos, *dc_rcnt, *dc_msel, *dc_mcnt, *dc_allcnt;
    uint32_t *dc_skey, *dc_rkey;
    int32_t *dsel_l, *dcnt_l;                  // [M][2048], [M]
    BF16 *dpart, *dpart_r;                     // [dcp][M][1536]
    float *dlse, *dlse_r;                      // [dcp][M][12]
    BF16* dlat_tmp;                            // [M][576]
    int* d_zero;                               // a device 0 (the position of the scratch append)
    // DCP decode over our RoCE: packed member blocks for one all-gather each
    int32_t *dc_pack_s, *dc_pack_r;            // candidates [pos M x 2048 | key M x 2048 | count M + pad] (send / [dcp] recv)
    BF16 *dpp_s, *dpp_r;                       // partials + lse [dcp][M x 1536 | M x 12 fp32] (send / [dcp][dcp] recv)
    // DCP prefill in the asynchronous wave (measure 1; dcp == world, K31_DCP_ASYNC, default 1): the sparse
    // attention of a chunk in four steps of the staggered wave, each exchange a post / take of our RoCE on the chunk's
    // slots as_dbase + 3c + {0 candidates (scatter), 1 queries (bcast), 2 partials + lse (scatter)}; the selections
    // travel in AS_S. dcp_pend: this chunk's attention of the current layer waits for steps 2..4.
    int dcp_async, dcp_pend, as_dbase;
    // DCP decode / verify with the absorbed exchange (measure 2; K31_DCP_ABS, default 1): every member
    // absorbs its own heads' queries (qabs, travels with the candidates over our RoCE), attends every member's heads over
    // its own part of the selections WITHOUT kv_b and sends each owner the 512-wide latent partials + lse of its heads;
    // the owner merges and applies its own v projection (kernels/mla/mla_dcp.h (a)-(c)).
    BF16 *dqa_s, *dqa_all;                     // NCCL form: own qabs [16][12][576], the group's [dcp][16][12][576]
    uint8_t *dpl_s, *dpl_r;                    // latent partial blocks [dcp][16 x 12 x 512 bf16 | 16 x 12 fp32] (send / recv up to [dcp][dcp])
    int as_ddec;                               // async slot of the decode partial scatter, -1: all-gather
    int as_dcand;                              // dcp < world (measure 3 for groups): async slot of the decode candidates
                                               // [+ qabs or q_b rows], broadcast in the group; -1: NCCL
    // caches
    BF16* conv_state[K31_LAYERS];              // KDA: [q,k,v][tap 3][1536] bf16 (k31.h)
    float* S[K31_LAYERS];                      // KDA: [12][128][128] fp32
    BF16* Kc[K31_LAYERS];                      // MLA expanded mode (K31_MLA=expanded): [Cmax][12][192]
    BF16* Vc[K31_LAYERS];                      // MLA expanded mode: [Cmax][12][128]
    BF16* mlat[K31_LAYERS];                    // MLA latent cache (default): [Cmax][576] = kv_a_layernorm(kv_a[:512]) | kv_a[512:]
    BF16* kvx;                                 // prefill scratch: kv_b of the cached latents [Cdense][3072]
    int mla_expanded;
    int* d_pos; int* h_pos;                    // device / pinned host position of the first new row of this call
    // step buffers (Mmax rows)
    int32_t* ids;
    BF16 *prefix, *blocks[8], *xn;
    float *ar_n2[8], *ar_dot[8];               // cached attn_res statistics of the block snapshots: [M], [M][2 K31_AR_J]
    int ar_cached;                             // K31_AR_CACHED (default 1): one-pass attn_res for steps above 64 rows
    // Sequence-parallel residual stream (prefill chunks whose rows divide by the world size): prefix, block snapshots
    // and their statistics are kept and updated only for this rank's rows (the block a reduce-scatter hands it); the
    // normed input of the next sub-block is all-gathered instead of the reduced sums. See fwd.cpp "sequence-parallel".
    int sp_on, sp;                             // K31_SP (default 1); this step runs sequence-parallel
    float* rs32b;                              // [M H / world]: this rank's rows of the reduced shared-expert sums
    // K31_PS16=1 (sequence-parallel steps only): partial sums leave the GEMMs as bf16 and are reduce-scattered in bf16
    // (what vLLM / SGLang / TensorFold send): half the reduce-scatter bytes, cheaper output writes; rounding level.
    int ps16_on;
    BF16* rs16b;                               // [M H / world]: the shared-expert sums of the own rows as bf16
    float *part_h;                             // fp32 [M, H] partial sums
    BF16* part_bf;                             // bf16 [M, H]: an all-reduced sum (comm_allreduce_f32_bf16 output)
    float* rs32; BF16* rs16;                   // [M, H / world]: this rank's block of a reduce-scatter (fp32, bf16)
    BF16 *q, *k, *v, *g, *f, *fa, *b, *o;      // KDA
    BF16 *qa, *qa_n, *qm, *kva, *lat_in, *lat_n, *kv, *att, *gproj, *gated;   // MLA
    // K31_QA_SPLIT (default 1): in a decode step (M <= 16) rank r computes rows [192 r, 192 r + 192) of q_a and [72 r, ...)
    // of kv_a (the same bits: k31_bf16_linear2's sums do not depend on the rows asked), the 8 slices gathered, then q_a's norm
    int qa_split; BF16 *qa_loc, *qa_g;         // [M][264] this rank's q_a | kv_a slice, [M][8 * 264] gathered
    float *lin32;                              // fp32 output of an EXL3 overlay linear before its bf16 cast
    BF16 *p12_tmp;                             // (K31_NE_P12) a P12 matrix unpacked for one call of more than 48 rows outside a wave (m->p12_max_bytes, on first use)
    BF16 *p12_head_tmp;                        // (K31_BF16_P12) the same for the head (its own buffer: 294 MB, test tools only)
    float *rl_local, *rl_gath, *rl, *rw; int32_t* ridx;              // router
    BF16 *lat_r, *lat_g, *lat, *ybf, *yn, *up_r, *up_g, *up;              // latent MoE
    float* y32;
    int32_t *mix_ra, *mix_rb; float* mix_y;    // the split routing and the MXFP4 table's sums (m->n_mixed > 0)
    BF16 *sg, *su, *sa;                       // shared experts / layer-0 MLP (sized for 4224)
    BF16 *xe, *g1b, *g3b, *ae;                 // expert scratch
    float *g1, *g3, *pe;
    int32_t* erows; float* ewts;               // per-call routing lists (device), (row, expert) pairs grouped by expert
    int32_t* einv;                             // [M*16]: pair (row, slot) -> its position in the grouped list
    BF16* logits;                              // [M, 20480]
    unsigned long long *amax_key, *amax_keys;  // greedy head: per-rank keys [M], gathered [W][M]
    int32_t* next_d;                           // [M] greedy next tokens (device)
    int32_t *h_ids, *h_next;                   // pinned host staging (graph-capturable copies)
    uint8_t *d_xmask, *h_xmask;                // [16] per-row XTML special-token mask codes (device / pinned host)
    int xmask_armed;                           // 1 when eng_set_xmask staged a mask for the next forward call
    void* ws; size_t ws_bytes;
    // debug dumps (rank 0): env K31_DUMP_DIR + K31_DUMP_LAYERS="0,1,11,92" write the prefix stream [M, H] bf16 after
    // those layers to <dir>/row<dump_row>_L<LL>.bin (the reference's state_after_L<LL> "prefix")
    // phase profiler (env K31_PROF=1): cudaEvents on the stream at phase starts; eng_forward accumulates the GPU time
    // between consecutive marks into prof_ms[category] (gaps, e.g. host routing, fall into the phase they precede).
    // K31_PROF=2: wave profile of the pipelined prefill: the wave's chunks, its collectives and the joint expert call
    // run on ONE stream in the wave's enqueue order (every phase alone: no overlap, the times add up to the wave), the
    // chunk engines record into the parent's arrays (prof_root), one "call" = one wave.
    int prof_on, prof_n; cudaEvent_t prof_ev[K31_PROF_CAP]; unsigned char prof_cat[K31_PROF_CAP];
    double prof_ms[32]; double prof_host_ms; long prof_calls; struct k31_engine* prof_root;
    // K31_PROF=3: the pipelined prefill as it runs (chunk streams, collective stream), timing only its collectives: an
    // event pair on the collective stream around each one (category = the chunk's last phase mark, prof_cur), so the
    // sums say how long each kind of collective takes UNDER the compute of the other chunks; "end" = the time the
    // collective stream had nothing to do between a wave's first and last collective.
    int prof_cur, prof_open;
    // Pipelined chunked prefill: pipe_chunks shadow engines (own stream, cuBLAS handle and scratch; shared model, comm,
    // sequence states and caches) run consecutive chunks of a prompt layer by layer as a wavefront. Their collectives
    // go one at a time through the collective stream zs in host enqueue order, so the wire time of one chunk overlaps
    // the compute of the others (prefill is wire-bound + compute-bound in sequence otherwise).
    // env K31_PIPE_CHUNKS (default 4; 1 = off), K31_PIPE_ROWS (rows per chunk cap, default 512).
    int pipe_chunks, pipe_rows;
    // Two waves in flight (K31_PIPE_WAVES=2): a second wave parent with its own streams, chunk engines, expert buffers,
    // decode pools and NCCL communicator; a wave is enqueued while the previous one is still running and follows it
    // layer by layer (ev_lstate), so one wave's collectives run under the other's compute.
    int pipe_waves;
    k31_engine* twin;                          // main engine: the second wave parent (0: one wave at a time)
    k31_comm comm2;                            // main engine: the twin's communicator
    // K31_COLL_OWN=1: every chunk engine has its own NCCL communicator (comm_own) and runs its
    // collectives on its own stream instead of handing them to the wave's collective stream and back. On GB10 a kernel
    // that becomes runnable on another stream starts only when a running kernel has finished (the wait equals the
    // running kernel's duration), so every hand-over costs about one GEMM.
    int coll_own; k31_comm comm_own;
    // K31_ASYNC=1: the pipelined wave on ONE stream with the asynchronous RoCE operations (host/roce.h):
    // a collective is posted right after its producer and taken where its result is needed; the bytes move while the
    // other chunks compute, and no kernel has to start on another stream (see coll_own above). Needs the
    // sequence-parallel stream with bf16 partial sums and at most 4 chunks a wave (3 slots a chunk). The reductions
    // sum the ranks' bf16 partials in fp32 in rank order and round once (NCCL's ring rounds at every hop): results
    // differ at rounding level from the NCCL path. async_direct: partial sums and the own rows' normed input are
    // produced in the slots' send areas (no staging copy; K31_ASYNC_DIRECT=0: staged from the usual buffers).
    int async_on, async_direct;
    // Prefill asynchronous-wave options (asynchronous waves only unless noted):
    //   router_cand (K31_ROUTER_CAND, default 1): the front gather carries each rank's top-16 router candidates
    //     (128 B a row) instead of its 112 logits (448 B); exact (k31_router_cand_topk).
    //   moe_b16 (K31_MOE_B16, default 1): the routed experts' combine writes the bf16 sums straight into the chunks'
    //     send areas (slot AS_M); exact (the same rounding as the cast it replaces).
    //   fuse_on (K31_FUSE, default 0; both wave kinds): matrices with the same input folded as one (shared gate + up;
    //     the 8 latent-up slices of the sequence-parallel tail) and applied as one GEMM; rounding level.
    int router_cand, moe_b16, fuse_on;
    int async_c;                               // chunk engine inside an asynchronous wave: its index (slots 5c..5c+4), else -1
    int shared_late;                           // chunk engine of the async wave: moe_front leaves the shared experts out (run after the PEX request)
    BF16* sgu;                                 // fused shared gate | up output [M][1536] (fuse_on)
    cudaEvent_t ev_lstate[K31_LAYERS];         // wave parent: its last chunk has finished the attention of layer L (sequence state, caches)
    int w_busy, w_nch, w_len[8];               // wave parent: a wave is enqueued and not yet synchronized
    int32_t* w_next;
    k31_engine* shadow;                        // [pipe_chunks], created on first use
    cudaStream_t zstream;                      // parent: the collective stream of its shadows
    cudaStream_t zs;                           // shadow: = parent's zstream (0: collectives run on s)
    cudaEvent_t ev_c, ev_state;                // shadow: collective hand-off; "sequence state of the current layer written"
    cudaEvent_t* dep;                          // shadow: the previous chunk's ev_state (0 for the first chunk of a wave)
    // decode-once prefill: W_hat (k31_exl3_prepare) of the matrices of the current layer stage, shared by the chunks
    // of a wave. Parent: the table and its pools; shadows: prep = the parent's table (0 = decode in every call).
    struct { const k31_exl3_mat* w; __half* what; k31_exl3_fold f; int cnt; } prep_tab[32];      // cnt: matrices folded as one (w = the first)     // f: when fold_on (what = the folded matrix);
                                               // 8 entries a pool (w = 0: empty), so the stages' matrices can be prepared ahead
    int fold_on, fold_fmt;                     // K31_FOLD=1: rotations folded into the wave's decoded matrices (K31_FOLD_FMT=f16 | bf16)
    int prep_n;
    k31_engine* prep;                          // engine whose prep_tab lin() looks up (0: none)
    __half* prep_pool[4]; size_t prep_cap[4];  // pools: attention stage, MLP front, latent up, head
    cudaEvent_t ev_prep, ev_exp, ev_x;         // parent: prepares done, joint experts done; shadow: its top-k done
    int nb_run, pv_run;                        // attn_res bookkeeping of the step in flight: blocks so far, prefix valid
    // speculative verify (spec_on, set before the first forward): a step of M = 2..16 rows keeps each KDA layer's inputs
    // (kin[L]: q | k | v | g | f rows [16][1536] each, then b [16][16], fa [16][128]) and the state before the step
    // (conv_prev, S_prev, written by the KDA kernel itself);
    // eng_rollback(E, T, a) then leaves the engine in the state after the first a < T rows of the last step.
    int spec_on;
    BF16* kin[K31_LAYERS]; BF16* conv_prev[K31_LAYERS]; float* S_prev[K31_LAYERS];
    cudaGraphExec_t gexec_rb[2][17];           // [gate input form of the step: 0 = f rows, 1 = fa rows (T <= 4)][a]
    int* d_sync;                               // device int for k31_bf16_linear2 with the RMSNorm epilogue (stays 0)
    // pool cache: the
    // latent and index-key caches of every MLA layer are pool_np physical pages of 64 local rows (+ the zero page
    // pool_np); pmap[lp] = the physical page of logical local page lp (identical on every rank; a pool block = one
    // page on each DCP member = 64 dcp positions). The dense region (positions < 2048) is read from mden in pool mode
    // also with dcp = 1 (eng_pool_dense rebuilds it for a resumed sequence).
    int pool, pool_np;
    int* pmap; int* h_pmap;                    // device / pinned host copy of the table [pool_np]
    int* perr;                                 // device: bit 1 = a write was refused (zero page / no page)
    uint8_t *pool_sb, *pool_rb;                // dcp > 1: the dense rebuild's all-gather (send [24][npk][64][576], recv [dcp] x)
    // decode / verify steps (M <= 16) as one CUDA graph per M, captured on first use (env K31_GRAPH=0: plain launches).
    // Needs the device-driven paths: RoCE collectives, device MoE, latent MLA cache; off with the profiler / dumps.
    int graph_on; cudaGraphExec_t gexec[2][17];   // [0: every row sees <= 2048 positions (dense), 1: indexer path][M]
    double t_enq_ms, t_wall_ms; long t_calls;  // host time to enqueue a forward vs its wall time (accumulated; caller resets)
    int pf_on;                                 // 1: L2 prefetch hints on the merged collectives (env K31_PF=0: off)
    int roce_merge;                            // 1: merged RoCE collectives for M <= 16 (4 per MoE layer; env K31_ROCE_MERGE=0: separate)
    int moe_batch;                             // 1: k31_exl3_linear_batch for M <= 16 in the host path (env K31_MOE_BATCH=0 disables)
    int moe_dev;                               // 1: k31_moe_experts_dev (GPU routing, graph-capturable; env K31_MOE_DEV=0: host path)
    struct k31_pex_eng* pex;                   // PEX (pendant expert nodes, host/pex.h; env K31_PEX): 0 = off; shadows: 0
    uint32_t* route_cnt;                       // K31_ROUTE_COUNT: routed slots a (layer, expert) [93][896], shared with shadows
    // K31_ROUTE_TOK (rank 0, tests): every routed row's 16 experts and gate weights, a layer in the order the
    // rows come (u32 = expert << 16 | fp16 weight, [93][rtok_max][16] on the device); rtok_n: rows kept a layer (host,
    // shared with the shadows, which take the same pointers)
    uint32_t* rtok; long* rtok_n; long rtok_max; int* rtok_over;
    // K31_XGAIN=<file> (tests): a gain a (layer, expert), float32 [93][896] on the device. The top-k gate
    // weights are multiplied by it right after the top-k (after K31_ROUTE_TOK has recorded them), so the TP and the PEX
    // experts' outputs scale alike (the router's w is used as is downstream). Shared with the shadows (same pointer).
    float* xgain;
    // K31_XLIVE (rank 0): the picks for the control panel. Steps of M <= 16 rows on the engine itself write
    // every layer's picks to xl_log (u16 [93][16 rows][16], pinned and mapped: the top-k kernels write it, the host reads
    // it after the step's sync); every other MoE call (M > 16, the chunks of the pipelined prefill) counts its picks in
    // xl_cnt (device u32 [93][896], shared with shadows and the twin, which have xl_log = 0 and xl_all = 1)
    uint16_t *xl_log, *xl_log_d;               // host / device address of the pick log (0: off)
    uint16_t *xl_wlog, *xl_wlog_d;             // host / device address of the fp16 gate-weight log [93][16][16] (0: off)
    uint32_t *xl_cnt, *xl_hcnt;                // prompt picks: on the device, and those folded from the log (host)
    int xl_all;                                // 1: count every call (shadows, twin)
    int xl_user;                               // 1: K31_XLIVE=1 requested by user (serve.cpp XROWS)
    int xl_pre; long xl_rows;                  // eng_xlive_prefill: the forwards are prompt rows; rows since eng_xlive_counts
    int defer_tier_acct;                       // 1: defer s8_tier/arq step-end accounting until speculative verification selects accepted rows
    const char* dump_dir; int dump_row; unsigned char dump_L[K31_LAYERS];
    // batched decode (eng_forward_mb): one step of mb_c conversations (lanes), a
    // block of rows each (stage 2: 1 row; stage 3: the latest token + its drafts), blocks in lane order, M = sum <= 16.
    // Their KDA states stay in place (the lanes' buffers, eng_state_save layout), their pool tables in d_mtbl[lane], their
    // positions in d_mpos[block]. Projections, MoE, collectives and the head run over all rows; the attention cores (KDA
    // step, latent rows, index keys, selection, attention) once a block, the DCP exchanges once for all rows. A block of
    // T >= 2 keeps the state before the step in its lane's prev buffers (eng_mb_rollback). Needs the pool and the indexer
    // path (long_ctx). The drafter's aux rows go to k31_aux_hook_mb. CUDA graphs per (lanes, rows or M, dense lane), K31_MB_GRAPH.
    int mb_n, mb_dense;                        // rows (> 0 while a batched step is enqueued); the lane the dense region is of (-1)
    int mb_c, mb_lane[K31_MB_MAX], mb_r0[K31_MB_MAX], mb_T[K31_MB_MAX];   // blocks: lane, first row, rows
    int *d_mpos, *h_mpos;                      // [K31_MB_MAX] device / pinned positions of the blocks
    int* d_mtbl[K31_MB_MAX];                   // the lanes' pool tables (pool_np entries)
    void* mb_state[K31_MB_MAX];                // the lanes' state buffers (0: lane not set)
    BF16* mb_conv[K31_MB_MAX][K31_LAYERS]; float* mb_S[K31_MB_MAX][K31_LAYERS];   // their KDA states (in place)
    void* mb_prev[K31_MB_MAX];                 // the lanes' states before their last block of T >= 2 rows (allocated on use)
    BF16* mb_cprev[K31_MB_MAX][K31_LAYERS]; float* mb_Sprev[K31_MB_MAX][K31_LAYERS];
    int mb_lastM, mb_last_r0[K31_MB_MAX], mb_last_T[K31_MB_MAX];          // the last step (rollback); T 0: lane not in it
    int mb_ng, mb_gnext; unsigned long long mb_gkey[K31_MB_GRAPHS]; cudaGraphExec_t mb_gexec[K31_MB_GRAPHS];   // graphs by key
    int mb_graph;                              // K31_MB_GRAPH (-1 = not read yet); mbcheck may set it a variant
    // block descriptors, K31_MB_DEV (default 1): the per-block calls (KDA step, latent rows, index keys,
    // local selection, merge, the DCP latent core) read their rows {r0, T} from d_mblk[block] (pinned h_mblk, copied
    // in step_begin as d_mpos) and are launched for Tmax = M - c + 1 rows: one CUDA graph per (lanes, dense lane, M)
    // serves every split of the M rows into the blocks. The DCP absorbed path only (D > 1 with K31_DCP_ABS on, the
    // default for D >= 4); otherwise the host r0 / T as before.
    int *d_mblk, *h_mblk;                      // [K31_MB_MAX][2] device / pinned {r0, T} of the blocks
    int mb_dev;                                // K31_MB_DEV (-1 = not read yet)
    int mb_blk, mb_tmax;                       // the step being enqueued uses the descriptors; their launch bound Tmax
    // TP4 (--world 4) dual-half KDA states and scratch buffers (all NULL when world == 8)
    BF16* conv_state_h1[K31_LAYERS];
    float* S_h1[K31_LAYERS];
    BF16* conv_prev_h1[K31_LAYERS];
    float* S_prev_h1[K31_LAYERS];
    BF16* kin_h1[K31_LAYERS];
    float* part_h2;                            // [M, H] fp32 half-1 partial sum scratch
    BF16* part_bf2;                            // [M, H] bf16 half-1 partial sum / embed scratch
    float *rl_h0, *rl_h1;                      // [M, 112] fp32 router half slices
    BF16 *lat_h0, *lat_h1;                     // [M, 512] bf16 latent-down half slices
    BF16 *up_h0, *up_h1;                       // [M, 896] bf16 latent-up half slices
    float* tp4_y_h1;                           // [M, D] fp32 fallback half-1 MoE scratch
    void*  tp4_ws_h1;                          // [tp4_ws_h1_bytes] half-1 decode workspace for k31_moe_experts_multi_dec (M <= 16)
    size_t tp4_ws_h1_bytes;
    cudaStream_t tp4_s_h1;                     // concurrent half-1 decode stream (graph-capturable)
    cudaEvent_t  tp4_evs[3];                   // fork + 2 join events for k31_moe_experts_multi_dec
    unsigned long long* amax_key_h1;           // [M] half-1 greedy argmax key
    BF16 *logits_h0, *logits_h1;               // [M, K31_VOCAB_R] bf16 half-0/half-1 logits scratch (concatenated into E->logits [M, 40960])
    BF16* mb_conv_h1[K31_MB_MAX][K31_LAYERS];  // batched decode per-lane KDA h1 states
    float* mb_S_h1[K31_MB_MAX][K31_LAYERS];
    BF16* mb_cprev_h1[K31_MB_MAX][K31_LAYERS];
    float* mb_Sprev_h1[K31_MB_MAX][K31_LAYERS];
    struct k31_livemix* livemix;               // optional async EXL3-3 <-> MXFP4 live swapper (K31_LIVE_MIX=1)
    uint32_t* lm_cnt;                          // [93][896] per-wave prefill routing counts for livemix
    // SpecTree (tree-structured speculative verification, M <= 16)
    k31_tree_dev *d_tree, *h_tree;             // device / pinned tree topology staged in step_begin
    BF16* mlat_step[K31_LAYERS];               // [16][576] normed latents of last M <= 16 step (dcp > 1 or pool)
    BF16* ixk_step[K31_LAYERS];                // [16][128] raw DSA wk.x rows of last M <= 16 step (long_ctx)
    BF16 **d_kin_ptrs, **d_kin_h1_ptrs;
    BF16 **d_mlat_ptrs, **d_ixk_ptrs;
    int32_t *d_tpath, *h_tpath;                // [16] accepted node path for branch compaction
    // Vision (MoonViT + PatchMergerV2) active prefill visual spans (bound only around a visual lane's prefill chunk)
    const BF16* d_vis_emb;
    int vis_n;
    k31_vis_span vis_spans[K31_VIS_MAX_SPANS];
};

extern volatile int k31_trace_L;            // crash tracing (main.cpp signal handler)
extern const char* volatile k31_trace_op;

// profiler categories (index into prof_ms); names in k31_prof_name
enum { P_EMBED, P_NORM, P_QKV, P_ATTN, P_OPROJ, P_AR_ATT, P_ROUTER, P_AG_ROUTER, P_TOPK, P_LATDOWN, P_AG_LAT,
       P_HOSTROUTE, P_EXPERTS, P_AR_MOE, P_LATUP, P_AG_UP, P_SHARED, P_AR_SHARED, P_ADD, P_DENSE, P_AR_DENSE, P_HEAD,
       P_IXKEY, P_IXSEL, P_END, P_PREP, P_AG_XN, P_MATT, P_PEXB, P_PEXW, P_NCAT };      // P_MATT: MLA attention (P_ATTN: KDA core)      // P_IXKEY / P_IXSEL: DSA indexer key store, query + top-2048 selection
extern const char* k31_prof_name[P_NCAT];
void eng_prof_print(k31_engine* E, const char* title);   // per-call averages since the last print, then reset

int eng_init(k31_engine* E, k31_model* m, k31_comm* c, int Mmax, int Cmax);
// K31_MEMTRACE=1: device free memory at the steps of start-up (every rank; the memory budget of 4-bit layers)
void eng_memtrace(int rank, const char* tag);
// K31_ROUTE_COUNT=<path>: write the routing counts (u32 [93][896], every routed slot of every MoE call since eng_init) (rank 0)
int eng_route_dump(k31_engine* E, const char* path);
// K31_ROUTE_TOK=<path> [K31_ROUTE_TOK_MAX=rows a layer, default 262144] (rank 0): every MoE call's routing,
// row by row (the order the rows come: a prefill's chunks in order). eng_route_tok_reset forgets the rows kept (mbcheck: before
// its variants, so the file's rows are the fed positions of fh_*.bin); eng_route_tok_dump writes "K31RTOK1", i32 layers,
// i32 topk, i64 rows[layers], then each layer's rows x topk u32 (expert << 16 | fp16 gate weight; 0xFFFF = none)
void eng_route_tok_reset(k31_engine* E);
int eng_route_tok_dump(k31_engine* E, const char* path);
// K31_XLIVE=1: which experts every row picks, for the control panel (the front's
// /v1/experts/*). Off: nothing is allocated and the forward launches the same kernels with the same arguments.
int eng_xlive_on(const k31_engine* E);
// the last step's picks (decode / verify, M <= 16 rows): u16 [93][16][16] = [layer][row][slot], valid after eng_forward /
// eng_forward_mb returned (they synchronize); rows past the step's M hold older steps
const uint16_t* eng_xlive_log(const k31_engine* E);
// on = 1: the forwards that follow are prompt rows (their picks are counted, also those of chunks of M <= 16 rows);
// on = 0: decode steps again
void eng_xlive_prefill(k31_engine* E, int on);
// the prompt rows' picks since the last call: out u32 [92][896] (layers 1 .. 92; layer 0 has no experts), then zeroed.
// Returns the rows counted (each row adds 16 to every layer), < 0 on an error. The engine must be idle (after eng_forward).
long eng_xlive_counts(k31_engine* E, uint32_t* out);
// the exchange of experts between a PEX node and the TP ranks while running (host/pex.h pex_eng_swap).
// v: pairs {layer, node, a, b} (a on that PEX node, b on TP). eng_swap_check: 0 when every pair can be exchanged (from
// the map alone: the same answer on every rank), else 100 * (pair index + 1) + pex_eng_swap_check's code, or 1 without
// PEX links. eng_swap_batch: pairs [i0, i1) of one layer and node, on every rank in step; non-zero: stop every rank.
int eng_swap_check(k31_engine* E, const int32_t* v, int n);
int eng_swap_batch(k31_engine* E, struct k31_comm* c, const int32_t* v, int i0, int i1);
int eng_init_pipeline(k31_engine* E);         // optional: allocate the pipelined-prefill contexts now (else at first use)
void eng_reset(k31_engine* E);                 // empty caches (pos = 0)
// run M new tokens (ids host [M]) through the model. final_h (device [M, H] bf16, may be 0) gets the normalized
// final hidden state; next (host [M], may be 0) the greedy next token of every row.
int eng_forward(k31_engine* E, const int32_t* ids, int M, BF16* final_h, int32_t* next);
// after a step of T rows (2 <= T <= 16, spec_on) of which only the first a (1 <= a < T) are kept: restore the KDA
// states to "after a rows" (state before the step + replay of the saved inputs) and move the position back.
// The MLA cache needs nothing (rows beyond the position are overwritten by the next step). Does not synchronize.
int eng_rollback(k31_engine* E, int T, int a);
int eng_prewarm_decode_graphs(k31_engine* E);
// SpecTree forward (1 <= M <= 16): parents[0] == -1 and 0 <= parents[m] < m for m >= 1 (parents == NULL: linear chain).
int eng_forward_tree(k31_engine* E, const int32_t* ids, const int32_t* parents, int M, BF16* final_h, int32_t* next);
// After eng_forward_tree of T rows (1 <= T <= 16, spec_on) where root-to-node path[0 .. a-1] (path[0] == 0,
// path[k] < path[k+1] < T, 1 <= a <= T) was accepted: compacts MLA / DSA caches along path[0 .. a-1], replays KDA
// along path[0 .. a-1], and leaves E->pos = pos0 + a. Does not synchronize.
int eng_commit_tree(k31_engine* E, int T, const int32_t* path, int a);
// Sequence state for prefix reuse: the per-sequence state that is not indexed by position = the KDA conv
// and recurrent states of every KDA layer (the MLA / index-key caches are position-indexed: rows past the position are
// overwritten by the next step). save after a shared prefix (e.g. a long document), load to run another continuation
// of it from there. dev: eng_state_bytes(E) bytes of device memory. Both enqueue on E->s and synchronize.
size_t eng_state_bytes(const k31_engine* E);
int eng_state_save(k31_engine* E, void* dev, int* pos);
int eng_state_load(k31_engine* E, const void* dev, int pos);
// Pool cache (K31_POOL=1, see the struct): set the table (logical local pages [0, n) -> physical pages, the rest -> the
// zero page) before a sequence runs; copy one physical page of every MLA layer's latent and index-key cache (a shared
// partial block made private); rebuild the dense region [0, min(len, 2048)) of the current table (DCP: one all-gather of
// the group); read and clear the refused-write flag (0 = none). All enqueue on E->s and synchronize.
int eng_pool_set_table(k31_engine* E, const int* tbl, int n);
int eng_pool_copy_page(k31_engine* E, int src, int dst);
int eng_pool_dense(k31_engine* E, int len);
int eng_pool_check(k31_engine* E);
void eng_pf_x2_kv_update(k31_engine* E, const uint64_t* free_bmap, int nwords, int reset_seq_pred, int premasked = 0);
void eng_set_defer_tier_account(k31_engine* E, int on);
int  eng_finish_tier_account(k31_engine* E, int M, int keep, const int32_t* path);
// batched decode (see the struct): lane l's KDA state lives at state (eng_state_save layout, device; the
// buffer must stay while the lane is set) and its table is tbl[0, n). Then eng_forward_mb: one step of the lanes in mask
// (ascending lane order = row order), ids / pos host [c], next host [c] = the greedy tokens (logits of every row in
// E->logits); dense_lane (-1: none) is the lane whose rows below 2048 also go into the dense region (the others' do not).
// The lanes' states advance in place; E->pos and the engine's own state are not touched.
int eng_mb_lane(k31_engine* E, int l, void* state, const int* tbl, int n);
// T: the rows of each lane's block in lane order (NULL: 1 each), ids host [M] (blocks in lane order), pos host [c] (each
// block's first position), next host [M].
int eng_forward_mb(k31_engine* E, unsigned mask, const int* T, int dense_lane, const int32_t* ids, const int* pos, int32_t* next);
// after eng_forward_mb: lane l's block of T rows keeps only its first a (1 <= a < T): its KDA states become "after a rows"
// (the state before the step + a replay of the block's saved inputs, as eng_rollback). Before the next forward. No sync.
int eng_mb_rollback(k31_engine* E, int l, int a);
// the drafter's aux capture in a batched step (host/dspark.cpp): every row's aux rows into its staging (row order)
extern int (*k31_aux_hook_mb)(k31_engine* E, int L, int M);
// DSpark aux capture (host/dspark.cpp): when set, called on E->s once the residual prefix of layer L (a MoE
// layer) is final for the step's rows r0 .. r0 + n - 1 (own = 1: the rank's sequence-parallel rows, the only valid ones
// on this rank). Every forward path calls it (direct / graph-captured steps, both prefill waves); it must enqueue
// graph-capturable work only (positions from E->d_pos).
extern int (*k31_aux_hook)(k31_engine* E, int L, int r0, int n, int own);
void eng_bind_vision(k31_engine* E, const BF16* d_vis_emb, const k31_vis_span* spans, int n_spans);
void eng_set_xmask(k31_engine* E, const uint8_t* xmask, int M);
