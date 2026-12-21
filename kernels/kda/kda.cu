// kda.cu: Kimi Delta Attention core of one TP8 rank (12 heads x 128 channels) for one sequence. Math: README.md.
// T <= 16 (decode, verify, replay): two paths with bitwise identical results (same device functions, same reduction
// orders); the faster one is taken (single launch: steps with T <= 2, state-only replays with T <= 8, knobs below):
//   single launch, kda_small_*_kernel, grid 12 (one block per head) x 512:
//     short conv + SiLU, f = f_b(fa) (optional), gate, L2 norm, beta -> shared memory; delta rule on S rows held in
//     FP32 registers; gated RMSNorm; conv-history roll; optional copies of the state before the call.
//   three launches (per-token path; also T > 16 when f is not given)
//     kda_prep_kernel   grid (T, 12) x 128: conv/gate/L2 norm/beta -> workspace (FP32)
//     kda_recur_kernel  grid (128/RPB, 12) x 128: delta rule, per-token inputs through cp.async double-buffered tiles
//     kda_norm_kernel   grid (T, 12) x 128: gated RMSNorm; rolls the conv history
// T > 16 with f given (prefill): the chunk path, three launches (README "Chunk path"): the same recurrence in chunks
//   of 16 tokens with the products of the state on the tensor core (FP32 state, 16-bit operands); 1.5x faster, results
//   equal to the per-token path up to that rounding.
//     kda_cprep_kernel  grid (T/16, 12) x 128: conv/gate/L2 norm + the chunk matrices -> workspace records
//     kda_crecur_kernel grid (4, 12) x 128: X = V - K+ S^T, U = Tm X, O = Q+ S^T + Aqk U, S = S diag(G) + U^T K^
//     kda_cnorm_kernel  grid (T/16, 12) x 128: gated RMSNorm; rolls the conv history
// The state is read from (conv_in, S_in) and written to (conv_out, S_out); in place when they alias.
#include "k31.h"
#include <cuda_pipeline.h>

#define KDA_NH    K31_HEADS_R                 // 12 heads per rank
#define KDA_D     K31_HD                      // 128 = head_k_dim = head_v_dim
#define KDA_C     K31_A_R                     // 1536 channels per rank
#define KDA_SCALE 0.08838834764831845f        // 128^-0.5 (fla default scale)
#define KDA_L2EPS 1e-6f                       // fla l2norm eps (inside the sqrt)
#define KDA_FULL  0xffffffffu

#ifndef KDA_TPR
#define KDA_TPR 4                             // threads per state row (k split); 4 or 8
#endif
#ifndef KDA_TT
#define KDA_TT 12                             // tokens per shared tile (prefill path)
#endif
#define KDA_RPB  (128 / KDA_TPR)              // state rows (v) per block (prefill path)
#define KDA_NT   128                          // threads per block (prefill path)
#define KDA_F4   (KDA_D / 4 / KDA_TPR)        // float4 of a row held by one thread
#define KDA_FT   16                           // max tokens of the single-launch path
#define KDA_FNT  (KDA_D * KDA_TPR)            // threads per block of the single-launch path (all 128 rows of a head)

// Test / tuning knobs (measured crossovers, cold states in a graph): steps with an output use the single-launch
// kernel for T <= k31_kda_fused_max, state-only steps (o == NULL) for T <= k31_kda_fused_max_state; 0 = always
// 3 launches, 16 = always single launch up to T = 16. A device-side token count always takes the single launch.
extern "C" { int k31_kda_fused_max = 2; int k31_kda_fused_max_state = 8; }

static __device__ __forceinline__ float kda_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float kda_bf(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ float kda_rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

static __device__ __forceinline__ float kda_warp_sum(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(KDA_FULL, x, o);
    return x;
}

typedef struct {
    const __nv_bfloat16 *q, *k, *v;            // [T][C] raw projections
    const __nv_bfloat16 *f;                    // [T][C] or NULL -> fa [T][128] and fb [C][128]
    const __nv_bfloat16 *fa, *fb;
    const __nv_bfloat16 *b, *g;                // [T][12], [T][C]
    const __nv_bfloat16 *hsrc;                 // conv history in
    __nv_bfloat16 *hdst, *hprev;               // conv history out, optional copy of the old one
    const float *Ssrc;
    float *Sdst, *Sprev;
    __nv_bfloat16 *o;                          // [T][C] or NULL (state only)
    const int *d_n;                            // optional device token count
    const int *d_blk;                          // optional device block descriptor {r0, n} (k31_kda_io.d_blk)
    const k31_tree_dev *d_tree;                // optional SpecTree topology (T <= 16)
    float *S_tree;                             // workspace [16][12][128][128] for branching tree states
    k31_kda_params p;
    int T;
} kda_args;

// block descriptor (k31_kda_io.d_blk, the batched decode's blocks): the row-indexed inputs and the output
// from row r0 on; without a second row there is no rollback, so no copies of the old state
static __device__ __forceinline__ void kda_blk_shift(kda_args* a, int r0, int n)
{
    const size_t rc = (size_t)r0 * KDA_C;
    a->q += rc; a->k += rc; a->v += rc;
    if (a->f) a->f += rc;
    if (a->fa) a->fa += (size_t)r0 * KDA_D;
    a->b += (size_t)r0 * KDA_NH;
    if (a->g) a->g += rc;
    if (a->o) a->o += rc;
    if (n < 2) { a->hprev = 0; a->Sprev = 0; }
}
// the single launch: n rows (<= the launch T) from the descriptor; false: no row (nothing is written)
static __device__ __forceinline__ bool kda_blk(kda_args* a)
{
    const int n = min(a->d_blk[1], a->T);
    if (n < 1) return false;
    kda_blk_shift(a, a->d_blk[0], n);
    a->T = n;
    return true;
}

// Everything one (token t, channel c) reads from global memory, issued as ONE batch of independent loads before any
// arithmetic (the SM pipeline is in order: a conv that loads its taps only after the previous conv has finished
// turns every cold weight into its own DRAM round trip).
typedef struct {
    float xq[4], xk[4], xv[4];                 // raw taps of positions t-3 .. t (carried history for positions < 0)
    float wq[4], wk[4], wv[4];                 // conv weights [c][4]
    float alog, dtb, fv;                       // A_log[head of c], dt_bias[c], f[t][c] (when f is given)
} kda_in;

static __device__ __forceinline__ void kda_load(const kda_args* a, int t, int d, int c, const bool want_q,
                                                const bool has_f, kda_in* in)
{
    int tap[4];
    if (a->d_tree && a->d_tree->active) {
        const int p3 = t;
        const int p2 = a->d_tree->parent[p3];
        const int p1 = p2 >= 0 ? a->d_tree->parent[p2] : (p2 - 1);
        const int p0 = p1 >= 0 ? a->d_tree->parent[p1] : (p1 - 1);
        tap[0] = p0; tap[1] = p1; tap[2] = p2; tap[3] = p3;
    } else {
        tap[0] = t - 3; tap[1] = t - 2; tap[2] = t - 1; tap[3] = t;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tt = tap[i];
        const size_t xo = (size_t)tt * KDA_C + c;          // used when tt >= 0
        const int ho = (3 + tt) * KDA_C + c;               // history tap 3 + tt, used when tt < 0
        in->xk[i] = kda_bf(tt >= 0 ? a->k[xo] : a->hsrc[3 * KDA_C + ho]);
        in->xv[i] = kda_bf(tt >= 0 ? a->v[xo] : a->hsrc[6 * KDA_C + ho]);
        in->wk[i] = a->p.conv_k[c * 4 + i];
        in->wv[i] = a->p.conv_v[c * 4 + i];
        if (want_q) {
            in->xq[i] = kda_bf(tt >= 0 ? a->q[xo] : a->hsrc[ho]);
            in->wq[i] = a->p.conv_q[c * 4 + i];
        }
    }
    in->alog = a->p.A_log[c / KDA_D];          // per head, as SGLang: A_log = this rank's 12 heads
    in->dtb = a->p.dt_bias[c];
    in->fv = has_f ? kda_bf(a->f[(size_t)t * KDA_C + c]) : 0.0f;
}

// Causal depthwise conv (kernel 4, FP32 weights, FP32 accumulation oldest tap first) + SiLU, rounded to bf16.
static __device__ __forceinline__ float kda_conv4(const float* x, const float* w)
{
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) acc = fmaf(x[i], w[i], acc);
    return kda_rbf(acc * kda_sigmoid(acc));
}

// ask the L2 for [p, p + bytes) (bytes a multiple of 16, <= 64 KiB; fire and forget)
static __device__ __forceinline__ void kda_l2_prefetch(const void* p, uint32_t bytes)
{
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

// f = bf16(sum_j fa[j] * fb[j]) (this rank's f_b_proj row): 4 interleaved FP32 accumulators (j mod 4), (p0+p1)+(p2+p3).
// The weight words are loaded in two batches of 8 (32 registers) BEFORE the FMAs that use them: the SM issues in
// order, a load placed after a dependent FMA waits for the previous round trip (it was 16 serialized L2 rounds).
// fa_s: 128 floats (shared memory, 16-byte aligned); fb: bf16 row, 16-byte aligned.
static __device__ __forceinline__ float kda_fdot(const float* fa_s, const __nv_bfloat16* fb)
{
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
#pragma unroll
    for (int hb = 0; hb < 2; hb++) {
        uint4 w[8];
#pragma unroll
        for (int i = 0; i < 8; i++) w[i] = reinterpret_cast<const uint4*>(fb)[hb * 8 + i];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint4 u = w[i];
            const float4 xa = *reinterpret_cast<const float4*>(fa_s + 64 * hb + 8 * i);
            const float4 xb = *reinterpret_cast<const float4*>(fa_s + 64 * hb + 8 * i + 4);
            p0 = fmaf(xa.x, __uint_as_float(u.x << 16), p0); p1 = fmaf(xa.y, __uint_as_float(u.x & 0xffff0000u), p1);
            p2 = fmaf(xa.z, __uint_as_float(u.y << 16), p2); p3 = fmaf(xa.w, __uint_as_float(u.y & 0xffff0000u), p3);
            p0 = fmaf(xb.x, __uint_as_float(u.z << 16), p0); p1 = fmaf(xb.y, __uint_as_float(u.z & 0xffff0000u), p1);
            p2 = fmaf(xb.z, __uint_as_float(u.w << 16), p2); p3 = fmaf(xb.w, __uint_as_float(u.w & 0xffff0000u), p3);
        }
    }
    return kda_rbf((p0 + p1) + (p2 + p3));
}

// exp(g), g = -5 * sigmoid(exp(A_log[h]) * (f + dt_bias[c])) in FP32; ea = exp(A_log[h]).
static __device__ __forceinline__ float kda_decay_ea(float fv, float ea, float dtb)
{
    return expf(K31_KDA_LB * kda_sigmoid(ea * (fv + dtb)));
}
static __device__ __forceinline__ float kda_decay(float fv, float alog, float dtb) { return kda_decay_ea(fv, expf(alog), dtb); }

// One token of the delta rule for thread (row, lane j of KDA_TPR): S *= exp(g); u = beta (v - S k); S += u k^T.
// With want_o the lane partial of o = S q is left in *pend and the reduction of the PREVIOUS token's pend is merged
// into the S k reduction (one shuffle round per token); the return value on lane j == KDA_TPR/2 is that reduced o.
static __device__ __forceinline__ float kda_token(float4* s, const float4* k4, const float4* d4, const float4* q4,
                                                  float vv, float bb, int j, int lane, float* pend, const bool want_o)
{
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) {
        const float4 kk = k4[i * KDA_TPR + j], dd = d4[i * KDA_TPR + j];
        s[i].x *= dd.x; s[i].y *= dd.y; s[i].z *= dd.z; s[i].w *= dd.w;
        p0 = fmaf(s[i].x, kk.x, p0); p1 = fmaf(s[i].y, kk.y, p1);
        p0 = fmaf(s[i].z, kk.z, p0); p1 = fmaf(s[i].w, kk.w, p1);
    }
    const float pr = p0 + p1;
    float x, ptot;
    if (want_o) {
        // merged reduction: the lower half of the row's lanes ends with sum(S k), the upper half with sum(pending)
        const bool up = (j & (KDA_TPR / 2)) != 0;
        x = (up ? *pend : pr) + __shfl_xor_sync(KDA_FULL, up ? pr : *pend, KDA_TPR / 2);
#pragma unroll
        for (int o = KDA_TPR / 4; o > 0; o >>= 1) x += __shfl_xor_sync(KDA_FULL, x, o);
        ptot = __shfl_sync(KDA_FULL, x, lane & ~(KDA_TPR - 1));
    } else {
        x = pr;                                        // same association as above: (j, j ^ TPR/2) first
#pragma unroll
        for (int o = KDA_TPR / 2; o > 0; o >>= 1) x += __shfl_xor_sync(KDA_FULL, x, o);
        ptot = x;
    }
    const float u = (vv - ptot) * bb;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) {
        const float4 kk = k4[i * KDA_TPR + j];
        s[i].x = fmaf(u, kk.x, s[i].x); s[i].y = fmaf(u, kk.y, s[i].y);
        s[i].z = fmaf(u, kk.z, s[i].z); s[i].w = fmaf(u, kk.w, s[i].w);
        if (want_o) {
            const float4 qq = q4[i * KDA_TPR + j];
            a0 = fmaf(s[i].x, qq.x, a0); a1 = fmaf(s[i].y, qq.y, a1);
            a0 = fmaf(s[i].z, qq.z, a0); a1 = fmaf(s[i].w, qq.w, a1);
        }
    }
    if (want_o) *pend = a0 + a1;
    return x;
}

// reduction of the last token's pending o over the row's lanes (same association as the merged reduction)
static __device__ __forceinline__ float kda_flush(float pend)
{
#pragma unroll
    for (int o = KDA_TPR / 2; o > 0; o >>= 1) pend += __shfl_xor_sync(KDA_FULL, pend, o);
    return pend;
}

// Direct (non-pipelined) single-node delta rule for SpecTree: exact same FP32 association as kda_token + kda_flush,
// with zero cross-node pending carry so s[] can jump between arbitrary ancestor states S_tree[parent[t]].
static __device__ __forceinline__ float kda_token_direct(float4* s, const float4* k4, const float4* d4,
                                                         const float4* q4, float vv, float bb, int j)
{
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) {
        const float4 kk = k4[i * KDA_TPR + j], dd = d4[i * KDA_TPR + j];
        s[i].x *= dd.x; s[i].y *= dd.y; s[i].z *= dd.z; s[i].w *= dd.w;
        p0 = fmaf(s[i].x, kk.x, p0); p1 = fmaf(s[i].y, kk.y, p1);
        p0 = fmaf(s[i].z, kk.z, p0); p1 = fmaf(s[i].w, kk.w, p1);
    }
    float ptot = p0 + p1;
#pragma unroll
    for (int o = KDA_TPR / 2; o > 0; o >>= 1) ptot += __shfl_xor_sync(KDA_FULL, ptot, o);
    const float u = (vv - ptot) * bb;
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) {
        const float4 kk = k4[i * KDA_TPR + j], qq = q4[i * KDA_TPR + j];
        s[i].x = fmaf(u, kk.x, s[i].x); s[i].y = fmaf(u, kk.y, s[i].y);
        s[i].z = fmaf(u, kk.z, s[i].z); s[i].w = fmaf(u, kk.w, s[i].w);
        a0 = fmaf(s[i].x, qq.x, a0); a1 = fmaf(s[i].y, qq.y, a1);
        a0 = fmaf(s[i].z, qq.z, a0); a1 = fmaf(s[i].w, qq.w, a1);
    }
    return kda_flush(a0 + a1);
}

// gated RMSNorm of one element: x = bf16 attention output, ss = sum of x^2 over the head's 128 v-channels
static __device__ __forceinline__ __nv_bfloat16 kda_gnorm(float x, float ss, float nw, __nv_bfloat16 g)
{
    const float rstd = 1.0f / sqrtf(ss / (float)KDA_D + K31_EPS);
    return __float2bfloat16_rn(x * rstd * nw * kda_sigmoid(kda_bf(g)));
}

// conv history of channel c: optional copy of the old taps, then new tap m = position T-3+m (this call's input,
// else old tap T+m). Every load is issued before the first store (hsrc == hdst is fine, and no load waits).
static __device__ __forceinline__ void kda_roll(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* hsrc, __nv_bfloat16* hdst, __nv_bfloat16* hprev, int T, int c)
{
    const __nv_bfloat16* xs[3] = {q, k, v};
    __nv_bfloat16 old[3][3], nw[3][3];
#pragma unroll
    for (int si = 0; si < 3; si++) {
#pragma unroll
        for (int m = 0; m < 3; m++) {
            const int pos = T - 3 + m;
            old[si][m] = hsrc[(si * 3 + m) * KDA_C + c];
            if (pos >= 0) nw[si][m] = xs[si][(size_t)pos * KDA_C + c];
        }
    }
#pragma unroll
    for (int si = 0; si < 3; si++) {
#pragma unroll
        for (int m = 0; m < 3; m++) {
            const int pos = T - 3 + m;
            if (hprev) hprev[(si * 3 + m) * KDA_C + c] = old[si][m];
            hdst[(si * 3 + m) * KDA_C + c] = pos >= 0 ? nw[si][m] : old[si][pos + 3];
        }
    }
}

// ------------------------------------------------------------------------------------------- single launch (T <= 16)
// grid 12 (head), block KDA_FNT = 128 rows x KDA_TPR lanes. Prep work is indexed (token tt, channel d = tid % 128);
// a warp is one token and 32 consecutive channels. want_o = 0 (state only) skips q, the output and the gated norm.
// has_f: f is given ([T][C]); else it is computed from fa and the f_b rows. Both are compile-time variants (the
// 512-thread block allows 128 registers per thread; one kernel holding every option spilled to local memory).
static __device__ __forceinline__ void kda_small_body(const kda_args* a, const bool want_o, const bool has_f, int h_override = -1)
{
    __shared__ __align__(16) float sq[KDA_FT][KDA_D], sk[KDA_FT][KDA_D], sd[KDA_FT][KDA_D], sv[KDA_FT][KDA_D];
    __shared__ __align__(16) float sfa[KDA_FT][KDA_D];
    __shared__ float sb[KDA_FT], rq[KDA_FT][4], rk[KDA_FT][4];
    const int h = h_override >= 0 ? h_override : (int)blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int r = tid / KDA_TPR, j = tid % KDA_TPR, d = tid % KDA_D, c = h * KDA_D + d;
    const int tt0 = tid / KDA_D, tts = KDA_FNT / KDA_D;
    int T = a->T;
    if (a->d_n) {                                      // replay: device-side token count; n >= T: nothing to do
        const int n = *a->d_n;
        if (n >= T) return;
        T = n < 0 ? 0 : n;
    }
    // S (64 KiB of this head) is needed after the prep phase: ask the L2 for it now and keep the registers free
    // (512 threads allow 128 registers each; S in registers during prep made the kernel spill)
    const size_t srow = ((size_t)h * KDA_D + r) * KDA_D;
    if (tid == 0) kda_l2_prefetch(a->Ssrc + (size_t)h * KDA_D * KDA_D, KDA_D * KDA_D * sizeof(float));
    if (!has_f) {
        __nv_bfloat16 fr[KDA_FT / (KDA_FNT / KDA_D)];
#pragma unroll
        for (int it = 0; it < KDA_FT / (KDA_FNT / KDA_D); it++)
            if (tt0 + it * tts < T) fr[it] = a->fa[(tt0 + it * tts) * KDA_D + d];
#pragma unroll
        for (int it = 0; it < KDA_FT / (KDA_FNT / KDA_D); it++)
            if (tt0 + it * tts < T) sfa[tt0 + it * tts][d] = kda_bf(fr[it]);
        __syncthreads();
    }
    // output-gate inputs of this thread's tokens: loaded with the first batch, used after the recurrence
    __nv_bfloat16 gq[KDA_FT / (KDA_FNT / KDA_D)];
    const float nw = want_o ? a->p.o_norm_w[d] : 0.0f;
#pragma unroll
    for (int it = 0; it < KDA_FT / (KDA_FNT / KDA_D); it++) {
        const int tt = tt0 + it * tts;
        if (tt < T) {
            kda_in in;
            kda_load(a, tt, d, c, want_o, has_f, &in);
            if (want_o) gq[it] = a->g[(size_t)tt * KDA_C + c];
            const float fv = has_f ? in.fv : kda_fdot(sfa[tt], a->fb + (size_t)c * KDA_D);
            const float kv = kda_conv4(in.xk, in.wk);
            sk[tt][d] = kv;
            sv[tt][d] = kda_conv4(in.xv, in.wv);
            sd[tt][d] = kda_decay(fv, in.alog, in.dtb);
            const float k2 = kda_warp_sum(__fmul_rn(kv, kv));
            if (lane == 0) rk[tt][d >> 5] = k2;
            if (want_o) {
                const float qv = kda_conv4(in.xq, in.wq);
                sq[tt][d] = qv;
                const float q2 = kda_warp_sum(__fmul_rn(qv, qv));
                if (lane == 0) rq[tt][d >> 5] = q2;
            }
        }
    }
    if (tid < T) sb[tid] = kda_sigmoid(kda_bf(a->b[tid * KDA_NH + h]));
    __syncthreads();
    for (int tt = tt0; tt < T; tt += tts) {
        sk[tt][d] = sk[tt][d] / sqrtf((rk[tt][0] + rk[tt][1]) + (rk[tt][2] + rk[tt][3]) + KDA_L2EPS);
        if (want_o)
            sq[tt][d] = sq[tt][d] / sqrtf((rq[tt][0] + rq[tt][1]) + (rq[tt][2] + rq[tt][3]) + KDA_L2EPS) * KDA_SCALE;
    }
    float4 s[KDA_F4];
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) s[i] = reinterpret_cast<const float4*>(a->Ssrc + srow)[i * KDA_TPR + j];
    __syncthreads();
    if (a->Sprev) {
#pragma unroll
        for (int i = 0; i < KDA_F4; i++) reinterpret_cast<float4*>(a->Sprev + srow)[i * KDA_TPR + j] = s[i];
    }

    float pend = 0.0f;
    for (int t = 0; t < T; t++) {
        const float x = kda_token(s, reinterpret_cast<const float4*>(sk[t]), reinterpret_cast<const float4*>(sd[t]),
                                  reinterpret_cast<const float4*>(sq[t]), sv[t][r], sb[t], j, lane, &pend, want_o);
        if (want_o && j == KDA_TPR / 2 && t > 0) sv[t - 1][r] = kda_rbf(x);   // o of token t-1 reuses its v slot
    }
    if (want_o && T > 0) {
        const float x = kda_flush(pend);
        if (j == 0) sv[T - 1][r] = kda_rbf(x);
        __syncthreads();
        for (int tt = tt0; tt < T; tt += tts) {
            const float ov = sv[tt][d];
            const float ss = kda_warp_sum(__fmul_rn(ov, ov));
            if (lane == 0) rq[tt][d >> 5] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < KDA_FT / (KDA_FNT / KDA_D); it++) {
            const int tt = tt0 + it * tts;
            if (tt < T)
                a->o[(size_t)tt * KDA_C + c] = kda_gnorm(sv[tt][d], (rq[tt][0] + rq[tt][1]) + (rq[tt][2] + rq[tt][3]),
                                                         nw, gq[it]);
        }
    }
    if (tid < KDA_D) kda_roll(a->q, a->k, a->v, a->hsrc, a->hdst, a->hprev, T, c);   // after every conv read (barriers)
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) reinterpret_cast<float4*>(a->Sdst + srow)[i * KDA_TPR + j] = s[i];
}
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_kernel(kda_args a) { kda_small_body(&a, true, true); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_fa_kernel(kda_args a) { kda_small_body(&a, true, false); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_kernel(kda_args a) { kda_small_body(&a, false, true); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_fa_kernel(kda_args a) { kda_small_body(&a, false, false); }
// with a block descriptor (d_blk): own instances, so the kernels above keep their code
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_blk_kernel(kda_args a) { if (kda_blk(&a)) kda_small_body(&a, true, true); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_fa_blk_kernel(kda_args a) { if (kda_blk(&a)) kda_small_body(&a, true, false); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_blk_kernel(kda_args a) { if (kda_blk(&a)) kda_small_body(&a, false, true); }
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_fa_blk_kernel(kda_args a) { if (kda_blk(&a)) kda_small_body(&a, false, false); }

typedef struct { kda_args a[2]; } kda_dual_small_args;
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_dual_kernel(const __grid_constant__ kda_dual_small_args d) {
    const int hi = blockIdx.x >= KDA_NH ? 1 : 0, h = (int)blockIdx.x - hi * KDA_NH;
    kda_small_body(&d.a[hi], true, true, h);
}
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_fa_dual_kernel(const __grid_constant__ kda_dual_small_args d) {
    const int hi = blockIdx.x >= KDA_NH ? 1 : 0, h = (int)blockIdx.x - hi * KDA_NH;
    kda_small_body(&d.a[hi], true, false, h);
}
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_dual_kernel(const __grid_constant__ kda_dual_small_args d) {
    const int hi = blockIdx.x >= KDA_NH ? 1 : 0, h = (int)blockIdx.x - hi * KDA_NH;
    kda_small_body(&d.a[hi], false, true, h);
}
__global__ void __launch_bounds__(KDA_FNT, 1) kda_small_state_fa_dual_kernel(const __grid_constant__ kda_dual_small_args d) {
    const int hi = blockIdx.x >= KDA_NH ? 1 : 0, h = (int)blockIdx.x - hi * KDA_NH;
    kda_small_body(&d.a[hi], false, false, h);
}

// ------------------------------------------------------------------------------------------- prefill path (T > 16)
// Sum over the 128 threads of a block. red: 4 floats of shared memory (reused across calls).
static __device__ __forceinline__ float kda_sum128(float x, float* red)
{
    x = kda_warp_sum(x);
    __syncthreads();                                   // a previous call may still read red
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

// grid (T, 12), block 128: one (token, head), thread = channel d of the head.
// Outputs: qn/kn/dec [T][C] f32, vc [T][C] bf16, beta [12][T] f32 (head-major: contiguous per head for staging).
static __device__ __forceinline__ void kda_prep_body(kda_args a, float* __restrict__ qn, float* __restrict__ kn,
    float* __restrict__ dec, __nv_bfloat16* __restrict__ vc, float* __restrict__ beta, const bool has_f, int h_override = -1)
{
    __shared__ float red[4];
    __shared__ __align__(16) float sfa[KDA_D];
    const int t = blockIdx.x, h = h_override >= 0 ? h_override : (int)blockIdx.y, d = threadIdx.x, c = h * KDA_D + d;
    const size_t o = (size_t)t * KDA_C + c;
    if (a.d_blk) {                                     // block descriptor: the first n of the launch's rows
        const int n = min(a.d_blk[1], a.T);            // (a.T stays the row stride of beta)
        if (t >= n) return;
        kda_blk_shift(&a, a.d_blk[0], n);
    }

    // the recurrence kernel (next launch) reads S from DRAM: ask the L2 for this head's 64 KiB now
    if (t == 0 && d == 0) kda_l2_prefetch(a.Ssrc + (size_t)h * KDA_D * KDA_D, KDA_D * KDA_D * sizeof(float));
    kda_in in;
    kda_load(&a, t, d, c, true, has_f, &in);
    if (!has_f) {
        sfa[d] = kda_bf(a.fa[t * KDA_D + d]);
        __syncthreads();
    }
    const float fv = has_f ? in.fv : kda_fdot(sfa, a.fb + (size_t)c * KDA_D);
    const float qv = kda_conv4(in.xq, in.wq);
    const float kv = kda_conv4(in.xk, in.wk);
    const float vv = kda_conv4(in.xv, in.wv);
    const float qs = kda_sum128(__fmul_rn(qv, qv), red);
    const float ks = kda_sum128(__fmul_rn(kv, kv), red);
    qn[o] = qv / sqrtf(qs + KDA_L2EPS) * KDA_SCALE;
    kn[o] = kv / sqrtf(ks + KDA_L2EPS);
    vc[o] = __float2bfloat16_rn(vv);
    dec[o] = kda_decay(fv, in.alog, in.dtb);
    if (d == 0) beta[(size_t)h * a.T + t] = kda_sigmoid(kda_bf(a.b[t * KDA_NH + h]));
    if (t == 0 && a.hprev) {                           // the old taps were just read by the three convs
        __nv_bfloat16 old[9];
#pragma unroll
        for (int m = 0; m < 9; m++) old[m] = a.hsrc[m * KDA_C + c];
#pragma unroll
        for (int m = 0; m < 9; m++) a.hprev[m * KDA_C + c] = old[m];
    }
}

__global__ void __launch_bounds__(128) kda_prep_kernel(kda_args a, float* qn, float* kn, float* dec, __nv_bfloat16* vc,
                                                       float* beta) { kda_prep_body(a, qn, kn, dec, vc, beta, true); }
__global__ void __launch_bounds__(128) kda_prep_fa_kernel(kda_args a, float* qn, float* kn, float* dec, __nv_bfloat16* vc,
                                                          float* beta) { kda_prep_body(a, qn, kn, dec, vc, beta, false); }

typedef struct {                                       // one shared tile of KDA_TT tokens of one head
    float q[KDA_TT][KDA_D], k[KDA_TT][KDA_D], d[KDA_TT][KDA_D];
    __nv_bfloat16 v[KDA_TT][KDA_RPB];
    float b[KDA_TT];
} kda_tile;

// issue the async copies of tokens t0..t0+n-1 of head h (block rows v0..v0+RPB-1) into tile s
static __device__ __forceinline__ void kda_stage(kda_tile* s, int t0, int n, int T, int h, int v0,
    const float* qn, const float* kn, const float* dec, const __nv_bfloat16* vc, const float* beta)
{
    for (int idx = threadIdx.x; idx < n * (KDA_D / 4); idx += KDA_NT) {
        const int tt = idx / (KDA_D / 4), e = idx % (KDA_D / 4);
        const size_t gi = (size_t)(t0 + tt) * KDA_C + h * KDA_D + 4 * e;
        __pipeline_memcpy_async(&s->q[tt][4 * e], qn + gi, 16);
        __pipeline_memcpy_async(&s->k[tt][4 * e], kn + gi, 16);
        __pipeline_memcpy_async(&s->d[tt][4 * e], dec + gi, 16);
    }
    for (int idx = threadIdx.x; idx < n * (KDA_RPB / 8); idx += KDA_NT) {       // 8 bf16 = 16 bytes per copy
        const int tt = idx / (KDA_RPB / 8), e = idx % (KDA_RPB / 8);
        __pipeline_memcpy_async(&s->v[tt][8 * e], vc + (size_t)(t0 + tt) * KDA_C + h * KDA_D + v0 + 8 * e, 16);
    }
    if ((int)threadIdx.x < n) __pipeline_memcpy_async(&s->b[threadIdx.x], beta + (size_t)h * T + t0 + threadIdx.x, 4);
    __pipeline_commit();
}

// grid (128/RPB, 12), block 128. Thread (r, j) holds S[h][v0 + r][k] for the float4 columns i*TPR + j.
static __device__ __forceinline__ void kda_recur_body(int T, int h,
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ dec,
    const __nv_bfloat16* __restrict__ vc, const float* __restrict__ beta, const float* Ssrc, float* Sdst,
    float* Sprev, __nv_bfloat16* __restrict__ opre, const int* d_blk, const k31_tree_dev* d_tree,
    float* S_tree)
{
    __shared__ __align__(16) kda_tile tiles[2];
    const int Ts = T;                                  // beta's row stride (the launch T)
    if (d_blk) {                                       // block descriptor: the first n tokens
        T = min(d_blk[1], T);
        if (T < 1) return;
        if (T < 2) Sprev = 0;
    }
    const int tid = threadIdx.x, r = tid / KDA_TPR, j = tid % KDA_TPR, lane = tid & 31;
    const int v0 = blockIdx.x * KDA_RPB, vrow = v0 + r, ntile = (T + KDA_TT - 1) / KDA_TT;
    const size_t srow = ((size_t)h * KDA_D + vrow) * KDA_D;
    const bool tr = d_tree && d_tree->active && S_tree;
    const int smask = tr ? d_tree->save_mask : 0;

    kda_stage(&tiles[0], 0, min(KDA_TT, T), Ts, h, v0, qn, kn, dec, vc, beta);
    float4 s[KDA_F4];
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) s[i] = reinterpret_cast<const float4*>(Ssrc + srow)[i * KDA_TPR + j];
    if (Sprev) {
#pragma unroll
        for (int i = 0; i < KDA_F4; i++) reinterpret_cast<float4*>(Sprev + srow)[i * KDA_TPR + j] = s[i];
    }
    float pend = 0.0f;

    for (int it = 0; it < ntile; it++) {
        const int t0 = it * KDA_TT, n = min(KDA_TT, T - t0);
        if (it + 1 < ntile) {
            kda_stage(&tiles[(it + 1) & 1], t0 + KDA_TT, min(KDA_TT, T - t0 - KDA_TT), Ts, h, v0, qn, kn, dec, vc, beta);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const kda_tile* ts = &tiles[it & 1];
        if (tr) {
            for (int tt = 0; tt < n; tt++) {
                const int t = t0 + tt;
                if (t > 0) {
                    const int par = d_tree->parent[t];
                    if (par != t - 1) {
                        const size_t prow = (size_t)par * K31_KDA_STATE_ELEMS + srow;
#pragma unroll
                        for (int i = 0; i < KDA_F4; i++) s[i] = reinterpret_cast<const float4*>(S_tree + prow)[i * KDA_TPR + j];
                    }
                }
                const float x = kda_token_direct(s, reinterpret_cast<const float4*>(ts->k[tt]),
                                                 reinterpret_cast<const float4*>(ts->d[tt]),
                                                 reinterpret_cast<const float4*>(ts->q[tt]), kda_bf(ts->v[tt][r]),
                                                 ts->b[tt], j);
                if (j == 0) opre[(size_t)t * KDA_C + h * KDA_D + vrow] = __float2bfloat16_rn(x);
                if ((smask >> t) & 1) {
                    const size_t trow = (size_t)t * K31_KDA_STATE_ELEMS + srow;
#pragma unroll
                    for (int i = 0; i < KDA_F4; i++) reinterpret_cast<float4*>(S_tree + trow)[i * KDA_TPR + j] = s[i];
                }
            }
        } else {
            for (int tt = 0; tt < n; tt++) {
                const float x = kda_token(s, reinterpret_cast<const float4*>(ts->k[tt]),
                                          reinterpret_cast<const float4*>(ts->d[tt]),
                                          reinterpret_cast<const float4*>(ts->q[tt]), kda_bf(ts->v[tt][r]), ts->b[tt], j,
                                          lane, &pend, true);
                const int t = t0 + tt;
                if (j == KDA_TPR / 2 && t > 0) opre[(size_t)(t - 1) * KDA_C + h * KDA_D + vrow] = __float2bfloat16_rn(x);
            }
        }
        __syncthreads();                                // tile it & 1 is refilled at iteration it + 1
    }
    if (!tr) {
        const float x = kda_flush(pend);
        if (j == 0) opre[(size_t)(T - 1) * KDA_C + h * KDA_D + vrow] = __float2bfloat16_rn(x);
    }
#pragma unroll
    for (int i = 0; i < KDA_F4; i++) reinterpret_cast<float4*>(Sdst + srow)[i * KDA_TPR + j] = s[i];
}

__global__ void __launch_bounds__(KDA_NT) kda_recur_kernel(int T,
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ dec,
    const __nv_bfloat16* __restrict__ vc, const float* __restrict__ beta, const float* Ssrc, float* Sdst,
    float* Sprev, __nv_bfloat16* __restrict__ opre, const int* d_blk = 0, const k31_tree_dev* d_tree = 0,
    float* S_tree = 0)
{
    kda_recur_body(T, (int)blockIdx.y, qn, kn, dec, vc, beta, Ssrc, Sdst, Sprev, opre, d_blk, d_tree, S_tree);
}

// grid (T, 12) (or (1, 12) with o == NULL: roll only), block 128: gated RMSNorm over the 128 v-channels of a head;
// the blocks of token 0 roll the conv history (the prep kernel, which read the old one, has completed: stream order).
static __device__ __forceinline__ void kda_norm_body(const float* __restrict__ nw, int T, int h,
    const __nv_bfloat16* __restrict__ opre, const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* hsrc, __nv_bfloat16* hdst, __nv_bfloat16* o, const int* d_blk)
{
    __shared__ float red[4];
    const int t = blockIdx.x, d = threadIdx.x, c = h * KDA_D + d;
    if (d_blk) {                                       // block descriptor: rows r0 .. r0 + n - 1
        T = min(d_blk[1], T);
        if (T < 1 || t >= T) return;
        const size_t rc = (size_t)d_blk[0] * KDA_C;
        q += rc; k += rc; v += rc;
        if (g) g += rc;
        if (o) o += rc;
    }
    const size_t off = (size_t)t * KDA_C + c;
    if (o) {
        const float x = kda_bf(opre[off]);
        const float ss = kda_sum128(__fmul_rn(x, x), red);
        o[off] = kda_gnorm(x, ss, nw[d], g[off]);
    }
    if (t == 0) kda_roll(q, k, v, hsrc, hdst, (__nv_bfloat16*)0, T, c);
}

__global__ void __launch_bounds__(128) kda_norm_kernel(const float* __restrict__ nw, int T,
    const __nv_bfloat16* __restrict__ opre, const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* hsrc, __nv_bfloat16* hdst, __nv_bfloat16* o, const int* d_blk = 0)
{
    kda_norm_body(nw, T, (int)blockIdx.y, opre, g, q, k, v, hsrc, hdst, o, d_blk);
}

typedef struct {
    kda_args a[2];
    float *qn[2], *kn[2], *dec[2], *beta[2];
    __nv_bfloat16 *vc[2], *opre[2];
} kda_dual_tok_args;

__global__ void __launch_bounds__(128) kda_prep_dual_kernel(const __grid_constant__ kda_dual_tok_args d) {
    const int hi = blockIdx.y >= KDA_NH ? 1 : 0, h = (int)blockIdx.y - hi * KDA_NH;
    kda_prep_body(d.a[hi], d.qn[hi], d.kn[hi], d.dec[hi], d.vc[hi], d.beta[hi], true, h);
}
__global__ void __launch_bounds__(128) kda_prep_fa_dual_kernel(const __grid_constant__ kda_dual_tok_args d) {
    const int hi = blockIdx.y >= KDA_NH ? 1 : 0, h = (int)blockIdx.y - hi * KDA_NH;
    kda_prep_body(d.a[hi], d.qn[hi], d.kn[hi], d.dec[hi], d.vc[hi], d.beta[hi], false, h);
}
__global__ void __launch_bounds__(KDA_NT) kda_recur_dual_kernel(const __grid_constant__ kda_dual_tok_args d) {
    const int hi = blockIdx.y >= KDA_NH ? 1 : 0, h = (int)blockIdx.y - hi * KDA_NH;
    const kda_args& a = d.a[hi];
    kda_recur_body(a.T, h, d.qn[hi], d.kn[hi], d.dec[hi], d.vc[hi], d.beta[hi], a.Ssrc, a.Sdst, a.Sprev, d.opre[hi],
                   a.d_blk, a.d_tree, a.S_tree);
}
__global__ void __launch_bounds__(128) kda_norm_dual_kernel(const __grid_constant__ kda_dual_tok_args d) {
    const int hi = blockIdx.y >= KDA_NH ? 1 : 0, h = (int)blockIdx.y - hi * KDA_NH;
    const kda_args& a = d.a[hi];
    kda_norm_body(a.p.o_norm_w, a.T, h, d.opre[hi], a.g, a.q, a.k, a.v, a.hsrc, a.hdst, a.o, a.d_blk);
}

// ------------------------------------------------------------------------------------------- chunk path (T > 16)
// The same recurrence in chunks of 16 tokens (README "Chunk path"). With G_j = prod_{i<=j} alpha_i (per channel k),
// R_j = prod_{i>j} alpha_i, K+ = kn G, Q+ = qn G, K- = kn / G, K^ = kn R (rows j of the chunk), A = K+ K-^T (strictly
// lower), Aqk = Q+ K-^T (lower), Tm = (I + diag(beta) A)^-1 diag(beta), and S0 the state before the chunk:
//   X = V - K+ S0^T ;  U = Tm X ;  O = Q+ S0^T + Aqk U ;  S = S0 diag(G_15) + U^T K^
// K1 (token-parallel, one block per chunk and head) does steps 1-4 of the math with the operations of the per-token
// path and the chunk algebra up to Tm in FP32 (A and Aqk by tensor core); K2 (sequential in the chunks) does the
// four products with S on the tensor core, the FP32 state in registers; K3 is the gated norm.
// Tensor-core operands are bf16 pairs (hi = x truncated to bf16, lo = bf16(x - hi)): 16 mantissa bits; a product
// X Y is Xh Yh + Xh Yl + Xl Yh, accumulated in FP32.
#define KDA_CL    16                           // tokens per chunk (exp(16 * -5) fits FP32 / bf16: no rescaling)
#define KDA_R_KQ  0                            // [8 s][32 lane][64 B]: -K+ and Q+ as mma operands, hi | lo
#define KDA_R_KH  16384                        // [16 f][32 lane][16 B]: K^ as the B operand of the state update
#define KDA_R_GAM 24576                        // [128] f32: G_15
#define KDA_R_TT  25088                        // [2][32 lane][16 B]: Tm^T as B operand
#define KDA_R_AQ  26112                        // [2][32 lane][16 B]: Aqk^T as B operand
#define KDA_REC   27136                        // bytes of one (chunk, head) record
#define KDA_VREC  4096                         // [128 v][16 tokens] bf16: y_v (K1 -> K2) / o before the norm (K2 -> K3)
#define KDA_CTILE (KDA_REC + 32 * 32)          // K2 shared tile: the record + the block's 32 rows of y_v
#define KDA_CSMEM (2 * KDA_CTILE + 4 * 32 * 64) // K2 shared memory: two tiles + the exchange of partial sums

extern "C" { int k31_kda_chunk_min = 17; }     // calls with f given and T >= this take the chunk path

static __device__ __forceinline__ void kda_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// c += X Y for X = (ah, al), Y = (bh, bl)
static __device__ __forceinline__ void kda_mma3(float* c, const uint32_t* ah, const uint32_t* al, uint32_t bh0,
                                                uint32_t bh1, uint32_t bl0, uint32_t bl1)
{
    kda_mma(c, ah, bh0, bh1);
    kda_mma(c, ah, bl0, bl1);
    kda_mma(c, al, bh0, bh1);
}
// bf16 bits of the two parts of x
static __device__ __forceinline__ void kda_split(float x, uint32_t* hi, uint32_t* lo)
{
    const uint32_t b = __float_as_uint(x);
    *hi = b >> 16;
    *lo = __bfloat16_as_ushort(__float2bfloat16_rn(x - __uint_as_float(b & 0xffff0000u)));
}
// one 32-bit operand register (two consecutive elements) of each part
static __device__ __forceinline__ void kda_pack(float x0, float x1, uint32_t* hi, uint32_t* lo)
{
    uint32_t h0, l0, h1, l1;
    kda_split(x0, &h0, &l0); kda_split(x1, &h1, &l1);
    *hi = h0 | (h1 << 16); *lo = l0 | (l1 << 16);
}
// A operand (16 rows x 16 columns) from two accumulator fragments (columns 0..7 and 8..15 of the same 16 rows)
static __device__ __forceinline__ void kda_afrag(const float* f0, const float* f1, uint32_t* ah, uint32_t* al)
{
    kda_pack(f0[0], f0[1], &ah[0], &al[0]); kda_pack(f0[2], f0[3], &ah[1], &al[1]);
    kda_pack(f1[0], f1[1], &ah[2], &al[2]); kda_pack(f1[2], f1[3], &ah[3], &al[3]);
}

// K1: grid (chunks, 12), block 128; thread = channel d of head h, 16 tokens of chunk c.
// Operand registers hold two consecutive channels, so the two threads of a pair exchange their halves by shuffle and
// the even one stores 32-bit words: -K+ / Q+ straight into the record (K2's layout), K- into shared memory in a
// layout where neither the 16 writers nor the 32 readers of a warp share a bank (16-bit stores into one word from
// two lanes, and 8 lanes per bank, cost 8x: measured, half of the kernel's time).
__global__ void __launch_bounds__(128) kda_cprep_kernel(kda_args a, uint8_t* rec, __nv_bfloat16* vt)
{
    __shared__ uint32_t skm[16 * 2 * 2 * 32];                     // K-: [k-step half sw][hi / lo][token group cf][slot]
    __shared__ float sred[2 * KDA_CL][4], srt[2 * KDA_CL], sA[KDA_CL][KDA_CL], sQ[KDA_CL][KDA_CL], sbeta[KDA_CL];
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5, ch = h * KDA_D + d;
    const int t0 = c * KDA_CL, n = min(KDA_CL, a.T - t0);
    uint8_t* R = rec + (size_t)(c * KDA_NH + h) * KDA_REC;

    if (c == 0 && d == 0) kda_l2_prefetch(a.Ssrc + (size_t)h * KDA_D * KDA_D, KDA_D * KDA_D * sizeof(float));
    // every load of this (chunk, channel) as one batch: 19 raw taps per stream (positions t0-3 .. t0+15), f, weights
    float xq[KDA_CL + 3], xk[KDA_CL + 3], xv[KDA_CL + 3], fv[KDA_CL];
#pragma unroll
    for (int i = 0; i < KDA_CL + 3; i++) {
        const int pos = t0 - 3 + i, pc = min(pos, a.T - 1);
        const size_t xo = (size_t)pc * KDA_C + ch;                 // used when pos >= 0
        const int ho = (3 + pos) * KDA_C + ch;                     // history tap 3 + pos, used when pos < 0
        xq[i] = kda_bf(pos >= 0 ? a.q[xo] : a.hsrc[ho]);
        xk[i] = kda_bf(pos >= 0 ? a.k[xo] : a.hsrc[3 * KDA_C + ho]);
        xv[i] = kda_bf(pos >= 0 ? a.v[xo] : a.hsrc[6 * KDA_C + ho]);
    }
#pragma unroll
    for (int j = 0; j < KDA_CL; j++) fv[j] = kda_bf(a.f[(size_t)min(t0 + j, a.T - 1) * KDA_C + ch]);
    const float4 wq4 = reinterpret_cast<const float4*>(a.p.conv_q)[ch], wk4 = reinterpret_cast<const float4*>(a.p.conv_k)[ch];
    const float4 wv4 = reinterpret_cast<const float4*>(a.p.conv_v)[ch];
    const float wq[4] = {wq4.x, wq4.y, wq4.z, wq4.w}, wk[4] = {wk4.x, wk4.y, wk4.z, wk4.w}, wv[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
    const float ea = expf(a.p.A_log[h]), dtb = a.p.dt_bias[ch];   // A_log per head
    if (c == 0 && a.hprev) {                                      // shadow copy of the old conv history
        __nv_bfloat16 old[9];
#pragma unroll
        for (int m = 0; m < 9; m++) old[m] = a.hsrc[m * KDA_C + ch];
#pragma unroll
        for (int m = 0; m < 9; m++) a.hprev[m * KDA_C + ch] = old[m];
    }
    if (warp == 0 && lane < KDA_CL) sbeta[lane] = lane < n ? kda_sigmoid(kda_bf(a.b[(t0 + lane) * KDA_NH + h])) : 0.0f;

    // steps 1-3 for the 16 tokens (tokens beyond T: y = 0, alpha = 1, beta = 0)
    float yq[KDA_CL], yk[KDA_CL], yv[KDA_CL], al[KDA_CL];
#pragma unroll
    for (int j = 0; j < KDA_CL; j++) {
        const bool on = j < n;
        yq[j] = on ? kda_conv4(xq + j, wq) : 0.0f;
        yk[j] = on ? kda_conv4(xk + j, wk) : 0.0f;
        yv[j] = on ? kda_conv4(xv + j, wv) : 0.0f;
        al[j] = on ? kda_decay_ea(fv[j], ea, dtb) : 1.0f;
    }
    // sums of squares over the head's 128 channels, in the order of kda_sum128
#pragma unroll
    for (int j = 0; j < KDA_CL; j++) {
        const float sq = kda_warp_sum(__fmul_rn(yq[j], yq[j])), sk = kda_warp_sum(__fmul_rn(yk[j], yk[j]));
        if (lane == 0) { sred[j][warp] = sq; sred[KDA_CL + j][warp] = sk; }
    }
    __syncthreads();
    if (warp == 0) {                                              // lane j: the q norm of token j; lane 16 + j: the k norm
        const float ss = ((sred[lane][0] + sred[lane][1]) + (sred[lane][2] + sred[lane][3])) + KDA_L2EPS;
        srt[lane] = sqrtf(ss);
    }
    __syncthreads();
    // step 2 and the chunk products
    float gam = 1.0f, kn[KDA_CL];
    const int ks = d >> 4, kap = d & 15, kt = (kap & 7) >> 1, kw = kap >> 3, sw = 2 * ks + kw;   // k-step, slot in it
    uint32_t* kqw = reinterpret_cast<uint32_t*>(R + KDA_R_KQ);
#pragma unroll
    for (int j = 0; j < KDA_CL; j++) {
        const float rq = srt[j], rk = srt[KDA_CL + j];
        const float qn = yq[j] / rq * KDA_SCALE;
        kn[j] = yk[j] / rk;
        gam = gam * al[j];
        uint32_t h0, l0, h1, l1, h2, l2;
        kda_split(-(kn[j] * gam), &h0, &l0);
        kda_split(qn * gam, &h1, &l1);
        kda_split(kn[j] / gam, &h2, &l2);
        // own halves | the neighbour channel's: lane d ^ 1 holds the other element of each operand register
        const uint32_t pk = __shfl_xor_sync(KDA_FULL, h0 | (l0 << 16), 1), pq = __shfl_xor_sync(KDA_FULL, h1 | (l1 << 16), 1);
        const uint32_t pm = __shfl_xor_sync(KDA_FULL, h2 | (l2 << 16), 1);
        if (!(d & 1)) {
            const int g8 = j & 7, cf = j >> 3;
            uint32_t* w = kqw + (ks * 32 + 4 * g8 + kt) * 16 + cf * 2 + kw;       // word of (-K+, hi); Q+: +4; lo: +8
            w[0] = h0 | (pk << 16); w[4] = h1 | (pq << 16); w[8] = l0 | (pk & 0xffff0000u); w[12] = l1 | (pq & 0xffff0000u);
            uint32_t* m = skm + (sw * 4 + cf) * 32 + 4 * ((g8 + sw) & 7) + kt;    // hi; lo: + 64
            m[0] = h2 | (pm << 16); m[64] = l2 | (pm & 0xffff0000u);
        }
    }
    {
        float r = 1.0f, kh[KDA_CL];                               // K^ = kn R, R_j = prod_{i > j} alpha_i
#pragma unroll
        for (int j = KDA_CL - 1; j >= 0; j--) { kh[j] = kn[j] * r; r = r * al[j]; }
        uint4* khp = reinterpret_cast<uint4*>(R + KDA_R_KH) + (d >> 3) * 32 + 4 * (d & 7);
#pragma unroll
        for (int tq = 0; tq < 4; tq++) {
            uint4 w;
            kda_pack(kh[2 * tq], kh[2 * tq + 1], &w.x, &w.z);
            kda_pack(kh[2 * tq + 8], kh[2 * tq + 9], &w.y, &w.w);
            khp[tq] = w;
        }
        reinterpret_cast<float*>(R + KDA_R_GAM)[d] = gam;
        uint4* vp = reinterpret_cast<uint4*>(vt + (size_t)(c * KDA_NH + h) * (KDA_VREC / 2)) + 2 * d;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                w[i] = (__float_as_uint(yv[8 * e + 2 * i]) >> 16) | (__float_as_uint(yv[8 * e + 2 * i + 1]) & 0xffff0000u);
            vp[e] = make_uint4(w[0], w[1], w[2], w[3]);
        }
    }
    __syncthreads();
    {   // warp 0, 1: -A = (-K+) K-^T, columns 0..7 / 8..15; warp 2, 3: Aqk = Q+ K-^T. A operands: the record just written.
        const int X = warp >> 1, cf = warp & 1, g = lane >> 2, t = lane & 3;
        uint4 xh[8], xl[8];
#pragma unroll
        for (int s2 = 0; s2 < 8; s2++) {
            const uint4* kq = reinterpret_cast<const uint4*>(R + KDA_R_KQ) + (s2 * 32 + lane) * 4;
            xh[s2] = kq[X]; xl[s2] = kq[2 + X];
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s2 = 0; s2 < 8; s2++) {
            const uint32_t ah[4] = {xh[s2].x, xh[s2].z, xh[s2].y, xh[s2].w}, alo[4] = {xl[s2].x, xl[s2].z, xl[s2].y, xl[s2].w};
            const uint32_t* m0 = skm + (2 * s2 * 4 + cf) * 32 + 4 * ((g + 2 * s2) & 7) + t;          // sw = 2 s2
            const uint32_t* m1 = skm + ((2 * s2 + 1) * 4 + cf) * 32 + 4 * ((g + 2 * s2 + 1) & 7) + t;  // sw = 2 s2 + 1
            kda_mma3(acc, ah, alo, m0[0], m1[0], m0[64], m1[64]);
        }
        const int j0 = 8 * cf + 2 * t;
        float (*dst)[KDA_CL] = X ? sQ : sA;
        const float sg = X ? 1.0f : -1.0f;
        dst[g][j0] = sg * acc[0]; dst[g][j0 + 1] = sg * acc[1]; dst[g + 8][j0] = sg * acc[2]; dst[g + 8][j0 + 1] = sg * acc[3];
    }
    __syncthreads();
    if (warp < 2 && lane < KDA_CL) {
        // warp 0, lane jc: column jc of Tm (row i: beta_i (e_i - sum_{j<i} A_ij Tm_j)); warp 1: column jc of Aqk
        uint32_t* dst = reinterpret_cast<uint32_t*>(R + (warp == 0 ? KDA_R_TT : KDA_R_AQ));
        const int tq = (lane & 7) >> 1, w = lane >> 3;
        float col[KDA_CL];
#pragma unroll
        for (int i = 0; i < KDA_CL; i++) {
            if (warp == 0) {
                float acc = i == lane ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < i; j++) acc = fmaf(-sA[i][j], col[j], acc);
                col[i] = __fmul_rn(sbeta[i], acc);
            } else {
                col[i] = lane <= i ? sQ[i][lane] : 0.0f;
            }
            uint32_t hi, lo;
            kda_split(col[i], &hi, &lo);
            const uint32_t pn = __shfl_xor_sync(0x0000ffffu, hi | (lo << 16), 1);     // column jc ^ 1
            if (!(lane & 1)) {
                uint32_t* p = dst + ((i >> 3) * 32 + 4 * (i & 7) + tq) * 4 + w;        // hi; lo: + 2
                p[0] = hi | (pn << 16); p[2] = lo | (pn & 0xffff0000u);
            }
        }
    }
}

// K2: grid (4, 12), block 128 = 4 warps: warp (rg, hf) holds rows 16 rg .. 16 rg + 15 of the block's 32 state rows and
// the column half hf (64 columns) as 8 FP32 accumulator fragments of 8 columns. The two warps of a row group add up
// their halves of X and O0 through shared memory (one barrier), both compute U, each updates its own columns.
// (One warp per 16 rows x 128 columns was 1.5x slower: two warps per SM cannot fill its pipeline.)
__global__ void __launch_bounds__(128) kda_crecur_kernel(int T, const uint8_t* __restrict__ rec,
    const __nv_bfloat16* __restrict__ vt, const float* Ssrc, float* Sdst, float* Sprev, __nv_bfloat16* __restrict__ op)
{
    extern __shared__ __align__(16) uint8_t kda_ct[];            // two tiles of KDA_CTILE bytes, then the exchange
    const int h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, wi = tid >> 5;
    const int rg = wi >> 1, hf = wi & 1, row0 = blockIdx.x * 32 + rg * 16, nc = (T + KDA_CL - 1) / KDA_CL;
    const size_t s0 = ((size_t)h * KDA_D + row0 + g) * KDA_D + 64 * hf + 2 * t, s1 = s0 + 8 * KDA_D;   // rows g, g + 8
    float4* xs = reinterpret_cast<float4*>(kda_ct + 2 * KDA_CTILE);                                  // [4 warps][32][4]

#define KDA_CSTAGE(tile, cc)                                                                             \
    for (int u_ = tid; u_ < KDA_CTILE / 16; u_ += 128) {                                                 \
        const uint8_t* src_ = u_ < KDA_REC / 16                                                          \
            ? rec + (size_t)((cc) * KDA_NH + h) * KDA_REC + (size_t)u_ * 16                              \
            : reinterpret_cast<const uint8_t*>(vt) + (size_t)((cc) * KDA_NH + h) * KDA_VREC + blockIdx.x * 1024 + (size_t)(u_ - KDA_REC / 16) * 16; \
        __pipeline_memcpy_async(kda_ct + (tile) * KDA_CTILE + (size_t)u_ * 16, src_, 16);                \
    }                                                                                                    \
    __pipeline_commit();

    KDA_CSTAGE(0, 0)
    float s[8][4];
#pragma unroll
    for (int f = 0; f < 8; f++) {
        const float2 x0 = *reinterpret_cast<const float2*>(Ssrc + s0 + 8 * f), x1 = *reinterpret_cast<const float2*>(Ssrc + s1 + 8 * f);
        s[f][0] = x0.x; s[f][1] = x0.y; s[f][2] = x1.x; s[f][3] = x1.y;
    }
    if (Sprev) {
#pragma unroll
        for (int f = 0; f < 8; f++) {
            *reinterpret_cast<float2*>(Sprev + s0 + 8 * f) = make_float2(s[f][0], s[f][1]);
            *reinterpret_cast<float2*>(Sprev + s1 + 8 * f) = make_float2(s[f][2], s[f][3]);
        }
    }
#pragma unroll 1
    for (int c = 0; c < nc; c++) {
        if (c + 1 < nc) {
            KDA_CSTAGE((c + 1) & 1, c + 1)
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const uint8_t* R = kda_ct + (c & 1) * KDA_CTILE;
        // this warp's half of X = V - S0 K+^T (the record holds -K+; the hf = 0 warp starts at V) and of O0 = S0 Q+^T.
        // The three products of a pair (hi hi, hi lo, lo hi) have their own accumulators (independent mma chains).
        float P[2][4], O[2][4], Pb[2][4], Pc[2][4], Ob[2][4], Oc[2][4];
        const uint32_t* vr = reinterpret_cast<const uint32_t*>(R + KDA_REC + (rg * 16 + g) * 32);   // row g: 16 tokens
#pragma unroll
        for (int cf = 0; cf < 2; cf++) {
            const uint32_t v0 = vr[4 * cf + t], v1 = vr[64 + 4 * cf + t];
            P[cf][0] = hf ? 0.0f : __uint_as_float(v0 << 16); P[cf][1] = hf ? 0.0f : __uint_as_float(v0 & 0xffff0000u);
            P[cf][2] = hf ? 0.0f : __uint_as_float(v1 << 16); P[cf][3] = hf ? 0.0f : __uint_as_float(v1 & 0xffff0000u);
#pragma unroll
            for (int i = 0; i < 4; i++) { O[cf][i] = 0.0f; Pb[cf][i] = 0.0f; Pc[cf][i] = 0.0f; Ob[cf][i] = 0.0f; Oc[cf][i] = 0.0f; }
        }
#pragma unroll
        for (int k4 = 0; k4 < 4; k4++) {
            uint32_t ah[4], al[4];
            kda_afrag(s[2 * k4], s[2 * k4 + 1], ah, al);
            const uint4* kq = reinterpret_cast<const uint4*>(R + KDA_R_KQ) + ((4 * hf + k4) * 32 + lane) * 4;
            const uint4 kh = kq[0], qh = kq[1], kl = kq[2], ql = kq[3];
            kda_mma(P[0], ah, kh.x, kh.y); kda_mma(P[1], ah, kh.z, kh.w);
            kda_mma(Pb[0], ah, kl.x, kl.y); kda_mma(Pb[1], ah, kl.z, kl.w);
            kda_mma(Pc[0], al, kh.x, kh.y); kda_mma(Pc[1], al, kh.z, kh.w);
            if (op) {
                kda_mma(O[0], ah, qh.x, qh.y); kda_mma(O[1], ah, qh.z, qh.w);
                kda_mma(Ob[0], ah, ql.x, ql.y); kda_mma(Ob[1], ah, ql.z, ql.w);
                kda_mma(Oc[0], al, qh.x, qh.y); kda_mma(Oc[1], al, qh.z, qh.w);
            }
        }
#pragma unroll
        for (int cf = 0; cf < 2; cf++) {
#pragma unroll
            for (int i = 0; i < 4; i++) { P[cf][i] += Pb[cf][i] + Pc[cf][i]; O[cf][i] += Ob[cf][i] + Oc[cf][i]; }
            xs[(wi * 32 + lane) * 4 + cf] = make_float4(P[cf][0], P[cf][1], P[cf][2], P[cf][3]);
            xs[(wi * 32 + lane) * 4 + 2 + cf] = make_float4(O[cf][0], O[cf][1], O[cf][2], O[cf][3]);
        }
        __syncthreads();                                         // the other half of the row group
#pragma unroll
        for (int cf = 0; cf < 2; cf++) {
            const float4 pp = xs[((wi ^ 1) * 32 + lane) * 4 + cf], po = xs[((wi ^ 1) * 32 + lane) * 4 + 2 + cf];
            P[cf][0] += pp.x; P[cf][1] += pp.y; P[cf][2] += pp.z; P[cf][3] += pp.w;
            O[cf][0] += po.x; O[cf][1] += po.y; O[cf][2] += po.z; O[cf][3] += po.w;
        }
        // U = Tm X (both warps of the row group, the same operations)
        uint32_t xh[4], xl[4], uh[4], ul[4];
        kda_afrag(P[0], P[1], xh, xl);
        float U[2][4];
#pragma unroll
        for (int ci = 0; ci < 2; ci++) {
            const uint4 tt = reinterpret_cast<const uint4*>(R + KDA_R_TT)[ci * 32 + lane];
#pragma unroll
            for (int i = 0; i < 4; i++) U[ci][i] = 0.0f;
            kda_mma3(U[ci], xh, xl, tt.x, tt.y, tt.z, tt.w);
        }
        kda_afrag(U[0], U[1], uh, ul);
        if (op && hf == 0) {                                      // O = O0 + Aqk U, rounded to bf16
            uint32_t* od = reinterpret_cast<uint32_t*>(op + (size_t)(c * KDA_NH + h) * (KDA_VREC / 2) + (row0 + g) * 16);
#pragma unroll
            for (int ci = 0; ci < 2; ci++) {
                const uint4 aq = reinterpret_cast<const uint4*>(R + KDA_R_AQ)[ci * 32 + lane];
                kda_mma3(O[ci], uh, ul, aq.x, aq.y, aq.z, aq.w);
                od[4 * ci + t] = (__float_as_uint(kda_rbf(O[ci][0])) >> 16) | (__float_as_uint(kda_rbf(O[ci][1])) & 0xffff0000u);
                od[64 + 4 * ci + t] = (__float_as_uint(kda_rbf(O[ci][2])) >> 16) | (__float_as_uint(kda_rbf(O[ci][3])) & 0xffff0000u);
            }
        }
        // S = S0 diag(G_15) + U^T K^ (this warp's 64 columns)
#pragma unroll
        for (int f = 0; f < 8; f++) {
            const float2 gm = *reinterpret_cast<const float2*>(R + KDA_R_GAM + (64 * hf + 8 * f + 2 * t) * 4);
            const uint4 kh = reinterpret_cast<const uint4*>(R + KDA_R_KH)[(8 * hf + f) * 32 + lane];
            s[f][0] = __fmul_rn(s[f][0], gm.x); s[f][1] = __fmul_rn(s[f][1], gm.y);
            s[f][2] = __fmul_rn(s[f][2], gm.x); s[f][3] = __fmul_rn(s[f][3], gm.y);
            kda_mma3(s[f], uh, ul, kh.x, kh.y, kh.z, kh.w);
        }
        __syncthreads();                                         // tile c & 1 and the exchange are rewritten next
    }
#pragma unroll
    for (int f = 0; f < 8; f++) {
        *reinterpret_cast<float2*>(Sdst + s0 + 8 * f) = make_float2(s[f][0], s[f][1]);
        *reinterpret_cast<float2*>(Sdst + s1 + 8 * f) = make_float2(s[f][2], s[f][3]);
    }
}

// K3: grid (chunks, 12) (or (1, 12) with o == NULL: roll only), block 128: gated RMSNorm of the chunk's 16 tokens,
// thread = v-channel; the blocks of chunk 0 roll the conv history (K1, which read the old one, has completed).
__global__ void __launch_bounds__(128) kda_cnorm_kernel(const float* __restrict__ nw, int T,
    const __nv_bfloat16* __restrict__ op, const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* hsrc, __nv_bfloat16* hdst, __nv_bfloat16* o)
{
    __shared__ float sred[KDA_CL][4];
    const int c = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5, ch = h * KDA_D + d;
    const int t0 = c * KDA_CL, n = min(KDA_CL, T - t0);
    if (o) {
        const uint4* xp = reinterpret_cast<const uint4*>(op + (size_t)(c * KDA_NH + h) * (KDA_VREC / 2)) + 2 * d;
        const uint4 x4[2] = {xp[0], xp[1]};
        __nv_bfloat16 gv[KDA_CL];
#pragma unroll
        for (int j = 0; j < KDA_CL; j++) gv[j] = g[(size_t)min(t0 + j, T - 1) * KDA_C + ch];
        const float nwd = nw[d];
        const uint32_t xw[8] = {x4[0].x, x4[0].y, x4[0].z, x4[0].w, x4[1].x, x4[1].y, x4[1].z, x4[1].w};
        float x[KDA_CL];
#pragma unroll
        for (int j = 0; j < KDA_CL; j++) {
            const uint32_t w = xw[j >> 1];
            x[j] = __uint_as_float((j & 1) ? (w & 0xffff0000u) : (w << 16));
            const float ss = kda_warp_sum(__fmul_rn(x[j], x[j]));
            if (lane == 0) sred[j][warp] = ss;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < KDA_CL; j++) {
            const float ss = (sred[j][0] + sred[j][1]) + (sred[j][2] + sred[j][3]);
            if (j < n) o[(size_t)(t0 + j) * KDA_C + ch] = kda_gnorm(x[j], ss, nwd, gv[j]);
        }
    }
    if (c == 0) kda_roll(q, k, v, hsrc, hdst, (__nv_bfloat16*)0, T, ch);
}

static size_t kda_al(size_t x) { return (x + 255) & ~(size_t)255; }

static size_t kda_tok_ws(int T)
{
    const size_t n = (size_t)T * KDA_C;
    return 3 * kda_al(n * sizeof(float)) + 2 * kda_al(n * sizeof(__nv_bfloat16)) + kda_al((size_t)T * KDA_NH * sizeof(float));
}

extern "C" size_t k31_kda_workspace_bytes(int T)
{
    if (T <= 0) return 0;
    const size_t nrec = (size_t)((T + KDA_CL - 1) / KDA_CL) * KDA_NH;
    const size_t tok = kda_tok_ws(T);
    const size_t chunk = kda_al(nrec * KDA_REC) + 2 * kda_al(nrec * KDA_VREC);
    return tok > chunk ? tok : chunk;
}

extern "C" size_t k31_kda_tree_workspace_bytes(int T)
{
    if (T <= 0) return 0;
    const int Tm = T > KDA_FT ? T : KDA_FT;
    return kda_tok_ws(Tm) + kda_al((size_t)KDA_FT * K31_KDA_STATE_ELEMS * sizeof(float));
}

// The launches of a call with T > 16 (or the 3-launch path of a small one): the first `stages` of them (3 in the
// library; fewer in tests/kda/bench_prefill.cu). chunk: the chunk path (needs a->f).
static int kda_chunk_attr = 0;
static int kda_prefill_launch(const kda_args* ap, const k31_kda_params* p, void* workspace, cudaStream_t stream,
                              int chunk, int stages)
{
    const kda_args a = *ap;
    const int T = a.T;
    char* w = (char*)workspace;
    if (chunk) {
        if (!kda_chunk_attr) {
            K31_CUDA(cudaFuncSetAttribute(kda_crecur_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, KDA_CSMEM));
            kda_chunk_attr = 1;
        }
        const int nc = (T + KDA_CL - 1) / KDA_CL;
        const size_t nrec = (size_t)nc * KDA_NH;
        uint8_t* rec = (uint8_t*)w;                  w += kda_al(nrec * KDA_REC);
        __nv_bfloat16* vt = (__nv_bfloat16*)w;       w += kda_al(nrec * KDA_VREC);
        __nv_bfloat16* op = (__nv_bfloat16*)w;
        if (stages > 0) kda_cprep_kernel<<<dim3(nc, KDA_NH), 128, 0, stream>>>(a, rec, vt);
        if (stages > 1) kda_crecur_kernel<<<dim3(4, KDA_NH), 128, KDA_CSMEM, stream>>>(T, rec, vt, a.Ssrc, a.Sdst, a.Sprev,
                                                                                    a.o ? op : (__nv_bfloat16*)0);
        if (stages > 2) kda_cnorm_kernel<<<dim3(a.o ? nc : 1, KDA_NH), 128, 0, stream>>>(p->o_norm_w, T, op, a.g, a.q, a.k, a.v,
                                                                                        a.hsrc, a.hdst, a.o);
    } else {
        const size_t n = (size_t)T * KDA_C;
        float* qn = (float*)w;                    w += kda_al(n * sizeof(float));
        float* kn = (float*)w;                    w += kda_al(n * sizeof(float));
        float* dec = (float*)w;                   w += kda_al(n * sizeof(float));
        __nv_bfloat16* vc = (__nv_bfloat16*)w;    w += kda_al(n * sizeof(__nv_bfloat16));
        __nv_bfloat16* opre = (__nv_bfloat16*)w;  w += kda_al(n * sizeof(__nv_bfloat16));
        float* beta = (float*)w;
        if (stages > 0) {
            if (a.f) kda_prep_kernel<<<dim3(T, KDA_NH), 128, 0, stream>>>(a, qn, kn, dec, vc, beta);
            else kda_prep_fa_kernel<<<dim3(T, KDA_NH), 128, 0, stream>>>(a, qn, kn, dec, vc, beta);
        }
        if (stages > 1) kda_recur_kernel<<<dim3(KDA_D / KDA_RPB, KDA_NH), KDA_NT, 0, stream>>>(T, qn, kn, dec, vc, beta, a.Ssrc,
                                                                                             a.Sdst, a.Sprev, opre, a.d_blk,
                                                                                             a.d_tree, a.S_tree);
        if (stages > 2) kda_norm_kernel<<<dim3(a.o ? T : 1, KDA_NH), 128, 0, stream>>>(p->o_norm_w, T, opre, a.g, a.q, a.k, a.v,
                                                                                      a.hsrc, a.hdst, a.o, a.d_blk);
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_kda_step_tree(const k31_kda_params* p, int T, const k31_kda_io* io, const k31_tree_dev* d_tree,
                                 void* workspace, cudaStream_t stream)
{
    if (!p || !io || T <= 0) return K31_ERR_ARG;
    if (!p->conv_q || !p->conv_k || !p->conv_v || !p->A_log || !p->dt_bias || !p->o_norm_w) return K31_ERR_ARG;
    if (!io->q || !io->k || !io->v || !io->b || !io->conv_in || !io->S_in || !io->conv_out || !io->S_out) return K31_ERR_ARG;
    if (!io->f && (!io->fa || !io->fb_w)) return K31_ERR_ARG;
    if (io->o && !io->g) return K31_ERR_ARG;
    if (((uintptr_t)io->S_in & 15) || ((uintptr_t)io->S_out & 15) || ((uintptr_t)io->S_prev & 15) ||
        ((uintptr_t)io->fb_w & 15)) return K31_ERR_ARG;
    if (io->d_count && T > KDA_FT) return K31_ERR_ARG;  // a device-side count needs the single-launch path
    if (io->d_blk && (T > KDA_FT || io->d_count)) return K31_ERR_ARG;   // a block descriptor: T <= 16, no count
    if (d_tree && (T > KDA_FT || io->d_count || io->d_blk || !io->o)) return K31_ERR_ARG;
    const int fmax = io->d_count ? KDA_FT : (io->o ? k31_kda_fused_max : k31_kda_fused_max_state);
    // Note: a valid topological tree with T <= 2 cannot branch (active == 0 always); for T >= 3 with d_tree we always take
    // the 48-SM 3-launch path so kda_small_* keeps its exact 128-register budget untouched.
    const int fused = (d_tree && T >= 3) ? 0 : (T <= fmax && T <= KDA_FT);

    kda_args a;
    a.q = io->q; a.k = io->k; a.v = io->v; a.f = io->f; a.fa = io->fa; a.fb = io->fb_w; a.b = io->b; a.g = io->g;
    a.hsrc = io->conv_in; a.hdst = io->conv_out; a.hprev = io->conv_prev;
    a.Ssrc = io->S_in; a.Sdst = io->S_out; a.Sprev = io->S_prev;
    a.o = io->o; a.d_n = io->d_count; a.d_blk = io->d_blk;
    a.d_tree = (T >= 3) ? d_tree : 0;
    a.S_tree = (d_tree && T >= 3 && workspace) ? (float*)((char*)workspace + kda_tok_ws(KDA_FT)) : 0;
    a.p = *p; a.T = T;

    if (fused && a.d_blk) {      // the descriptor's instances (n rows of the launch's T from the device)
        if (a.o && a.f) kda_small_blk_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else if (a.o) kda_small_fa_blk_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else if (a.f) kda_small_state_blk_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else kda_small_state_fa_blk_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
    } else if (fused) {
        if (a.o && a.f) kda_small_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else if (a.o) kda_small_fa_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else if (a.f) kda_small_state_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
        else kda_small_state_fa_kernel<<<KDA_NH, KDA_FNT, 0, stream>>>(a);
    } else {
        if (!workspace || ((uintptr_t)workspace & 255)) return K31_ERR_ARG;
        return kda_prefill_launch(&a, p, workspace, stream, !d_tree && a.f && T >= k31_kda_chunk_min && T > KDA_FT, 3);
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_kda_step(const k31_kda_params* p, int T, const k31_kda_io* io, void* workspace, cudaStream_t stream)
{
    return k31_kda_step_tree(p, T, io, 0, workspace, stream);
}

extern "C" int k31_kda_step_tree_dual(const k31_kda_params* p0, const k31_kda_params* p1, int T,
                                      const k31_kda_io* io0, const k31_kda_io* io1, const k31_tree_dev* d_tree,
                                      void* ws0, void* ws1, cudaStream_t stream)
{
    if (!p0 || !p1 || !io0 || !io1 || T <= 0) return K31_ERR_ARG;
    if (T > KDA_FT || io0->d_count || io1->d_count || io0->d_blk || io1->d_blk ||
        ((io0->o != 0) != (io1->o != 0)) || ((io0->f != 0) != (io1->f != 0))) {
        int rc = k31_kda_step_tree(p0, T, io0, d_tree, ws0, stream);
        if (rc != K31_OK) return rc;
        return k31_kda_step_tree(p1, T, io1, d_tree, ws1 ? ws1 : ws0, stream);
    }
    const k31_kda_params* ps[2] = {p0, p1};
    const k31_kda_io* ios[2] = {io0, io1};
    void* wss[2] = {ws0, ws1};
    const int fmax = io0->o ? k31_kda_fused_max : k31_kda_fused_max_state;
    const int fused = (d_tree && T >= 3) ? 0 : (T <= fmax && T <= KDA_FT);
    if (!fused && (!ws0 || !ws1 || ((uintptr_t)ws0 & 255) || ((uintptr_t)ws1 & 255))) {
        int rc = k31_kda_step_tree(p0, T, io0, d_tree, ws0, stream);
        if (rc != K31_OK) return rc;
        return k31_kda_step_tree(p1, T, io1, d_tree, ws1 ? ws1 : ws0, stream);
    }

    kda_dual_tok_args da;
    for (int hi = 0; hi < 2; hi++) {
        const k31_kda_params* p = ps[hi];
        const k31_kda_io* io = ios[hi];
        if (!p->conv_q || !p->conv_k || !p->conv_v || !p->A_log || !p->dt_bias || !p->o_norm_w) return K31_ERR_ARG;
        if (!io->q || !io->k || !io->v || !io->b || !io->conv_in || !io->S_in || !io->conv_out || !io->S_out) return K31_ERR_ARG;
        if (!io->f && (!io->fa || !io->fb_w)) return K31_ERR_ARG;
        if (io->o && !io->g) return K31_ERR_ARG;
        if (((uintptr_t)io->S_in & 15) || ((uintptr_t)io->S_out & 15) || ((uintptr_t)io->S_prev & 15) ||
            ((uintptr_t)io->fb_w & 15)) return K31_ERR_ARG;
        if (d_tree && !io->o) return K31_ERR_ARG;
        kda_args& a = da.a[hi];
        a.q = io->q; a.k = io->k; a.v = io->v; a.f = io->f; a.fa = io->fa; a.fb = io->fb_w; a.b = io->b; a.g = io->g;
        a.hsrc = io->conv_in; a.hdst = io->conv_out; a.hprev = io->conv_prev;
        a.Ssrc = io->S_in; a.Sdst = io->S_out; a.Sprev = io->S_prev;
        a.o = io->o; a.d_n = 0; a.d_blk = 0;
        a.d_tree = (T >= 3) ? d_tree : 0;
        a.S_tree = (d_tree && T >= 3 && wss[hi]) ? (float*)((char*)wss[hi] + kda_tok_ws(KDA_FT)) : 0;
        a.p = *p; a.T = T;
    }

    if (fused) {
        kda_dual_small_args ds;
        ds.a[0] = da.a[0];
        ds.a[1] = da.a[1];
        if (io0->o && io0->f) kda_small_dual_kernel<<<2 * KDA_NH, KDA_FNT, 0, stream>>>(ds);
        else if (io0->o) kda_small_fa_dual_kernel<<<2 * KDA_NH, KDA_FNT, 0, stream>>>(ds);
        else if (io0->f) kda_small_state_dual_kernel<<<2 * KDA_NH, KDA_FNT, 0, stream>>>(ds);
        else kda_small_state_fa_dual_kernel<<<2 * KDA_NH, KDA_FNT, 0, stream>>>(ds);
    } else {
        const size_t n = (size_t)T * KDA_C;
        for (int hi = 0; hi < 2; hi++) {
            char* w = (char*)wss[hi];
            da.qn[hi] = (float*)w;                    w += kda_al(n * sizeof(float));
            da.kn[hi] = (float*)w;                    w += kda_al(n * sizeof(float));
            da.dec[hi] = (float*)w;                   w += kda_al(n * sizeof(float));
            da.vc[hi] = (__nv_bfloat16*)w;            w += kda_al(n * sizeof(__nv_bfloat16));
            da.opre[hi] = (__nv_bfloat16*)w;          w += kda_al(n * sizeof(__nv_bfloat16));
            da.beta[hi] = (float*)w;
        }
        if (io0->f) kda_prep_dual_kernel<<<dim3(T, 2 * KDA_NH), 128, 0, stream>>>(da);
        else kda_prep_fa_dual_kernel<<<dim3(T, 2 * KDA_NH), 128, 0, stream>>>(da);
        kda_recur_dual_kernel<<<dim3(KDA_D / KDA_RPB, 2 * KDA_NH), KDA_NT, 0, stream>>>(da);
        kda_norm_dual_kernel<<<dim3(io0->o ? T : 1, 2 * KDA_NH), 128, 0, stream>>>(da);
    }
    K31_CUDA(cudaGetLastError());
    return K31_OK;
}

extern "C" int k31_kda_prefetch_regions(const k31_kda_params* p, const __nv_bfloat16* conv_state, const float* S,
                                        k31_pf_region* out)
{
    int n = 0;
    if (S) { out[n].ptr = S; out[n].bytes = (size_t)K31_KDA_STATE_ELEMS * sizeof(float); n++; }
    if (conv_state) { out[n].ptr = conv_state; out[n].bytes = (size_t)K31_KDA_CONV_ELEMS * sizeof(__nv_bfloat16); n++; }
    if (p) {
        out[n].ptr = p->conv_q; out[n].bytes = (size_t)KDA_C * 4 * sizeof(float); n++;
        out[n].ptr = p->conv_k; out[n].bytes = (size_t)KDA_C * 4 * sizeof(float); n++;
        out[n].ptr = p->conv_v; out[n].bytes = (size_t)KDA_C * 4 * sizeof(float); n++;
        out[n].ptr = p->dt_bias; out[n].bytes = (size_t)KDA_C * sizeof(float); n++;
    }
    return n;
}

extern "C" int k31_kda_forward(const k31_kda_params* p, int T,
                               const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                               const __nv_bfloat16* f, const __nv_bfloat16* b, const __nv_bfloat16* g,
                               __nv_bfloat16* conv_state, float* S, __nv_bfloat16* o, void* workspace,
                               cudaStream_t stream)
{
    if (!f || !g || !o) return K31_ERR_ARG;
    k31_kda_io io;
    io.q = q; io.k = k; io.v = v; io.f = f; io.fa = 0; io.fb_w = 0; io.b = b; io.g = g;
    io.conv_in = conv_state; io.S_in = S; io.conv_out = conv_state; io.S_out = S; io.conv_prev = 0; io.S_prev = 0;
    io.o = o; io.d_count = 0; io.d_blk = 0;
    return k31_kda_step(p, T, &io, workspace, stream);
}
