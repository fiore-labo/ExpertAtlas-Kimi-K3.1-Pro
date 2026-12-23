// host/arq.cpp: ARQ v3.2 host-side residual pool, slot allocator, rtab state machine & persistence.
// Better-C rules: plain structs, free functions, no templates/classes-with-methods/exceptions/RTTI.
#include "arq.h"
#ifndef K31_ARQ_HOST_ONLY
#include "model.h"
#include "st.h"
#include "s8_store.h"
#include "s8_tier.h"
#include <sys/stat.h>

extern int  s8_tier_is_x1_unavailable(const s8_tier_model* S, int L, int e);
extern void s8_tier_2pass_ext_arq_caps(const s8_tier_model* S, int* out_ext_r2, int* out_ext_r1);
extern void s8_tier_x1_arena_bind_arq(k31_model* m);
extern "C" void k31_moe_set_arq_ext_pool(const k31_moe_layer* L, const uint32_t* gu_d1, const __half* gu_d1s,
                                         const uint32_t* dn_d1, const __half* dn_d1s);

#ifndef K31_ARQ_EXT_FLAG
#define K31_ARQ_EXT_FLAG      0x20000000
#define K31_ARQ_EXT_SLOT_MASK 0x1FFFFFFF
#endif
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <math.h>
#include <sys/resource.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_set>

static inline double arq_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

extern int s8_tier_2pass_in_draft(void);
extern int s8_tier_2pass_in_verify(void);
extern int s8_tier_2pass_is_active(void);

static int fsync_dir_path(const std::string& dir) {
    int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return -1;
    int rc = fsync(fd);
    close(fd);
    return rc;
}

static int atomic_write_file(const std::string& dir, const std::string& name, const std::string& data) {
    const std::string tmp = dir + "/" + name + ".tmp";
    const std::string dst = dir + "/" + name;
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < data.size()) {
        ssize_t w = write(fd, data.data() + off, data.size() - off);
        if (w <= 0) { close(fd); unlink(tmp.c_str()); return -1; }
        off += (size_t)w;
    }
    if (fsync(fd) != 0) { close(fd); unlink(tmp.c_str()); return -1; }
    close(fd);
    if (rename(tmp.c_str(), dst.c_str()) != 0) { unlink(tmp.c_str()); return -1; }
    if (fsync_dir_path(dir) != 0) return -1;
    return 0;
}

int arq_scale_stride_h(int k_groups, int gn) {
    const int n_groups = 128 / gn;
    const int raw = k_groups * n_groups;
    return (raw + 7) & ~7; // 8 halfs = 16 B alignment (Decision 6, v3.2 #11)
}

// ---- Fixed-capacity slot pool -------------------------------------------------------------------

int arq_slot_pool_init(arq_slot_pool* p, int cap) {
    if (!p || cap < 0) return K31_ARQ_E_ARG;
    p->cap = cap;
    p->used = 0;
    p->free_stack.resize((size_t)cap);
    p->in_use.assign((size_t)cap, 0);
    for (int i = 0; i < cap; i++) p->free_stack[(size_t)i] = cap - 1 - i; // pop gives 0, 1, 2...
    return K31_ARQ_OK;
}

int arq_slot_alloc(arq_slot_pool* p, int32_t* out_slot) {
    if (!p || !out_slot) return K31_ARQ_E_ARG;
    if (p->free_stack.empty()) return K31_ARQ_E_CAP;
    int32_t s = p->free_stack.back();
    p->free_stack.pop_back();
    if (s < 0 || s >= p->cap || p->in_use[(size_t)s]) return K31_ARQ_E_STATE;
    p->in_use[(size_t)s] = 1;
    p->used++;
    *out_slot = s;
    return K31_ARQ_OK;
}

int arq_slot_free(arq_slot_pool* p, int32_t slot) {
    if (!p || slot < 0 || slot >= p->cap) return K31_ARQ_E_ARG;
    if (!p->in_use[(size_t)slot]) return K31_ARQ_E_STATE;
    p->in_use[(size_t)slot] = 0;
    p->used--;
    p->free_stack.push_back(slot);
    return K31_ARQ_OK;
}

int arq_slot_free_count(const arq_slot_pool* p) {
    return p ? (p->cap - p->used) : 0;
}

// ---- Slice host state ---------------------------------------------------------------------------

static uint64_t unit_pack_id(const arq_unit_key& u) {
    return ((uint64_t)(uint32_t)u.layer << 32) | ((uint64_t)(uint32_t)u.expert << 16) |
           ((uint64_t)(uint32_t)u.kind << 8) | (uint64_t)(uint32_t)u.block_c;
}

static int unit_valid(const arq_slice_state* st, const arq_unit_key& u) {
    if (u.layer < 1 || u.layer >= K31_LAYERS) return 0;
    if (u.expert < 0 || u.expert >= K31_E) return 0;
    if (u.kind == 0) return u.block_c >= 0 && u.block_c < st->nbr_gu;
    if (u.kind == 1) return u.block_c >= 0 && u.block_c < st->nbr_dn;
    return 0;
}

int arq_slice_init_host(arq_slice_state* st, int rc, int gn, int cap_gu, int cap_dn,
                        const std::string& base_digest, const std::string& state_dir) {
    if (!st) return K31_ARQ_E_ARG;
    if (rc != K31_ARQ_RC_NONE && rc != K31_ARQ_RC_TRELLIS && rc != K31_ARQ_RC_SIGN && rc != K31_ARQ_RC_TRELLIS_R2 && rc != K31_ARQ_RC_PAIR_TCQ) return K31_ARQ_E_ARG;
    if (gn != 128 && gn != 16 && gn != 1) return K31_ARQ_E_ARG;

    st->rc = rc;
    st->gn = gn;
    st->nbr_gu = K31_ARQ_GU_BLOCKS_SLICE;
    st->nbr_dn = K31_ARQ_DN_BLOCKS_SLICE;
    st->gu_scale_stride_h = arq_scale_stride_h(K31_ARQ_GU_KGROUPS, gn);
    st->dn_scale_stride_h = arq_scale_stride_h(K31_ARQ_DN_KGROUPS, gn);
    st->d_gu_d1 = 0; st->d_gu_d1s = 0; st->d_dn_d1 = 0; st->d_dn_d1s = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        for (int j = 0; j < 3; j++) {
            st->d_rtab[L][j] = 0;
            if (L >= 1) {
                const int nbr = j < 2 ? st->nbr_gu : st->nbr_dn;
                st->rtab_h[L][j].assign((size_t)K31_E * (size_t)nbr, -1);
            } else {
                st->rtab_h[L][j].clear();
            }
        }
    }
    if (arq_slot_pool_init(&st->gu_slots, cap_gu) != K31_ARQ_OK) return K31_ARQ_E_ARG;
    if (arq_slot_pool_init(&st->dn_slots, cap_dn) != K31_ARQ_OK) return K31_ARQ_E_ARG;
    st->gen_active = 0;
    st->gen_max = 0;
    st->base_digest = base_digest;
    st->state_dir = state_dir;
    return K31_ARQ_OK;
}

void arq_slice_free_host(arq_slice_state* st) {
    if (!st) return;
    for (int L = 0; L < K31_LAYERS; L++)
        for (int j = 0; j < 3; j++) st->rtab_h[L][j].clear();
    st->gu_slots.free_stack.clear(); st->gu_slots.in_use.clear();
    st->dn_slots.free_stack.clear(); st->dn_slots.in_use.clear();
}

int arq_needs_two_phase(const arq_slice_state* st, const std::vector<arq_unit_key>& target_units) {
    if (!st) return 0;
    int add_gu = 0, add_dn = 0;
    std::unordered_set<uint64_t> seen;
    for (size_t i = 0; i < target_units.size(); i++) {
        const arq_unit_key& u = target_units[i];
        if (!unit_valid(st, u)) continue;
        if (!seen.insert(unit_pack_id(u)).second) continue;
        if (u.kind == 0) {
            const int idx = u.expert * st->nbr_gu + u.block_c;
            if (st->rtab_h[u.layer][0][(size_t)idx] < 0) add_gu += 2;
        } else {
            const int idx = u.expert * st->nbr_dn + u.block_c;
            if (st->rtab_h[u.layer][2][(size_t)idx] < 0) add_dn += 1;
        }
    }
    return (add_gu > arq_slot_free_count(&st->gu_slots) || add_dn > arq_slot_free_count(&st->dn_slots)) ? 1 : 0;
}

std::vector<arq_unit_key> arq_compute_intersection(const arq_slice_state* st,
                                                   const std::vector<arq_unit_key>& target_units) {
    std::vector<arq_unit_key> inter;
    if (!st) return inter;
    std::unordered_set<uint64_t> seen;
    for (size_t i = 0; i < target_units.size(); i++) {
        const arq_unit_key& u = target_units[i];
        if (!unit_valid(st, u)) continue;
        if (!seen.insert(unit_pack_id(u)).second) continue;
        if (u.kind == 0) {
            const int idx = u.expert * st->nbr_gu + u.block_c;
            if (st->rtab_h[u.layer][0][(size_t)idx] >= 0) inter.push_back(u);
        } else {
            const int idx = u.expert * st->nbr_dn + u.block_c;
            if (st->rtab_h[u.layer][2][(size_t)idx] >= 0) inter.push_back(u);
        }
    }
    return inter;
}

// ---- §7.1 Commit-point state machine ------------------------------------------------------------

static void tx_reset(arq_tx* tx) {
    tx->active = 0;
    tx->stage = 0;
    tx->committed = 0;
    tx->gen_new = 0;
    tx->txid.clear();
    tx->target_base_digest.clear();
    tx->target_plan_digest.clear();
    tx->staged_gu_slots.clear();
    tx->staged_dn_slots.clear();
    tx->retire_gu_slots.clear();
    tx->retire_dn_slots.clear();
    tx->patches.clear();
}

int arq_tx_prepare(arq_slice_state* st, arq_tx* tx, const std::string& txid,
                   const std::string& base_digest, const std::string& plan_digest,
                   const std::vector<arq_unit_key>& target_units) {
    if (!st || !tx || txid.empty()) return K31_ARQ_E_ARG;
    if (tx->active) return K31_ARQ_E_STATE;
    if (base_digest != st->base_digest) return K31_ARQ_E_BASE;

    // Validate target units and build target set
    std::unordered_set<uint64_t> target_set;
    std::vector<arq_unit_key> unique_targets;
    unique_targets.reserve(target_units.size());
    for (size_t i = 0; i < target_units.size(); i++) {
        const arq_unit_key& u = target_units[i];
        if (!unit_valid(st, u)) return K31_ARQ_E_ARG;
        if (target_set.insert(unit_pack_id(u)).second) unique_targets.push_back(u);
    }

    // Count required new slots for (new \ old)
    int need_gu = 0, need_dn = 0;
    for (size_t i = 0; i < unique_targets.size(); i++) {
        const arq_unit_key& u = unique_targets[i];
        if (u.kind == 0) {
            const int idx = u.expert * st->nbr_gu + u.block_c;
            if (st->rtab_h[u.layer][0][(size_t)idx] < 0) need_gu += 2;
        } else {
            const int idx = u.expert * st->nbr_dn + u.block_c;
            if (st->rtab_h[u.layer][2][(size_t)idx] < 0) need_dn += 1;
        }
    }
    if (need_gu > arq_slot_free_count(&st->gu_slots) || need_dn > arq_slot_free_count(&st->dn_slots))
        return K31_ARQ_E_CAP;

    // Stage 0: monotonically advance gen_max and persist gen_max before proposal (v3.2 §7.1)
    const uint64_t gen_next = st->gen_max + 1;
    if (!st->state_dir.empty()) {
        char buf[64];
        snprintf(buf, sizeof buf, "%llu\n", (unsigned long long)gen_next);
        if (atomic_write_file(st->state_dir, "gen_max.txt", buf) != 0) return K31_ARQ_E_IO;
    }
    st->gen_max = gen_next;

    tx_reset(tx);
    tx->active = 1;
    tx->stage = 2;
    tx->gen_new = gen_next;
    tx->txid = txid;
    tx->target_base_digest = base_digest;
    tx->target_plan_digest = plan_digest;

    // Stage 2: allocate slots for (new \ old)
    for (size_t i = 0; i < unique_targets.size(); i++) {
        const arq_unit_key& u = unique_targets[i];
        if (u.kind == 0) {
            const int idx = u.expert * st->nbr_gu + u.block_c;
            if (st->rtab_h[u.layer][0][(size_t)idx] < 0) {
                int32_t sg = -1, su = -1;
                if (arq_slot_alloc(&st->gu_slots, &sg) != K31_ARQ_OK ||
                    arq_slot_alloc(&st->gu_slots, &su) != K31_ARQ_OK) {
                    if (sg >= 0) arq_slot_free(&st->gu_slots, sg);
                    arq_tx_rollback(st, tx, 0, 0);
                    return K31_ARQ_E_CAP;
                }
                tx->staged_gu_slots.push_back(sg);
                tx->staged_gu_slots.push_back(su);
                tx->patches.push_back({u.layer, 0, idx, -1, sg});
                tx->patches.push_back({u.layer, 1, idx, -1, su});
            }
        } else {
            const int idx = u.expert * st->nbr_dn + u.block_c;
            if (st->rtab_h[u.layer][2][(size_t)idx] < 0) {
                int32_t sd = -1;
                if (arq_slot_alloc(&st->dn_slots, &sd) != K31_ARQ_OK) {
                    arq_tx_rollback(st, tx, 0, 0);
                    return K31_ARQ_E_CAP;
                }
                tx->staged_dn_slots.push_back(sd);
                tx->patches.push_back({u.layer, 2, idx, -1, sd});
            }
        }
    }

    // Identify (old \ new) slots to retire ONLY in stage 6 after commit point
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int e = 0; e < K31_E; e++) {
            for (int c = 0; c < st->nbr_gu; c++) {
                const int idx = e * st->nbr_gu + c;
                const int32_t og = st->rtab_h[L][0][(size_t)idx];
                const int32_t ou = st->rtab_h[L][1][(size_t)idx];
                if (og >= 0) {
                    arq_unit_key k = {L, e, 0, c};
                    if (target_set.find(unit_pack_id(k)) == target_set.end()) {
                        tx->retire_gu_slots.push_back(og);
                        if (ou >= 0) tx->retire_gu_slots.push_back(ou);
                        tx->patches.push_back({L, 0, idx, og, -1});
                        tx->patches.push_back({L, 1, idx, ou, -1});
                    }
                }
            }
            for (int c = 0; c < st->nbr_dn; c++) {
                const int idx = e * st->nbr_dn + c;
                const int32_t od = st->rtab_h[L][2][(size_t)idx];
                if (od >= 0) {
                    arq_unit_key k = {L, e, 1, c};
                    if (target_set.find(unit_pack_id(k)) == target_set.end()) {
                        tx->retire_dn_slots.push_back(od);
                        tx->patches.push_back({L, 2, idx, od, -1});
                    }
                }
            }
        }
    }
    return K31_ARQ_OK;
}

int arq_tx_apply_rtab(arq_slice_state* st, arq_tx* tx, int sync_device, cudaStream_t stream) {
    if (!st || !tx || !tx->active || tx->stage != 2) return K31_ARQ_E_STATE;
    for (size_t i = 0; i < tx->patches.size(); i++) {
        const arq_tx::rtab_patch& p = tx->patches[i];
        st->rtab_h[p.layer][p.proj][(size_t)p.idx] = p.new_slot;
    }
    if (sync_device) {
#ifndef K31_ARQ_HOST_ONLY
        std::unordered_set<int> dirty;
        for (size_t i = 0; i < tx->patches.size(); i++) {
            const arq_tx::rtab_patch& p = tx->patches[i];
            dirty.insert(p.layer * 4 + p.proj);
        }
        for (auto it = dirty.begin(); it != dirty.end(); ++it) {
            const int L = (*it) / 4, j = (*it) % 4;
            if (st->d_rtab[L][j]) {
                if (cudaMemcpyAsync(st->d_rtab[L][j], st->rtab_h[L][j].data(),
                                    st->rtab_h[L][j].size() * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess)
                    return K31_ARQ_E_CUDA;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return K31_ARQ_E_CUDA;
#else
        (void)stream;
#endif
    }
    tx->stage = 3;
    return K31_ARQ_OK;
}

int arq_tx_on_drop_caches(arq_slice_state* st, arq_tx* tx, int drop_ok) {
    (void)st;
    if (!tx || !tx->active || tx->stage != 3) return K31_ARQ_E_STATE;
    if (!drop_ok) {
        // v3.2 #1 (Critical): never resume on old rtab after partial/failed dropCaches -> caller must exit(70)
        return K31_ARQ_E_FATAL_RESTART;
    }
    tx->stage = 4;
    return K31_ARQ_OK;
}

int arq_tx_commit_point(arq_slice_state* st, arq_tx* tx, int persist_on_disk) {
    if (!st || !tx || !tx->active || tx->stage != 4) return K31_ARQ_E_STATE;
    if (persist_on_disk && !st->state_dir.empty()) {
        std::string json = "{\"gen\":" + std::to_string(tx->gen_new) +
                           ",\"txid\":\"" + tx->txid +
                           "\",\"base\":\"" + tx->target_base_digest +
                           "\",\"digest\":\"" + tx->target_plan_digest + "\"}\n";
        if (atomic_write_file(st->state_dir, "arq_plan_committed.json", json) != 0)
            return K31_ARQ_E_IO; // pre-commit failure -> caller may roll back
    }
    tx->committed = 1;
    tx->stage = 5;
    return K31_ARQ_OK;
}

int arq_tx_finalize(arq_slice_state* st, arq_tx* tx) {
    if (!st || !tx || !tx->active || !tx->committed || tx->stage != 5) return K31_ARQ_E_STATE;
    st->gen_active = tx->gen_new;
    // Free ONLY (old \ new) slots; keep (old ∩ new) intact (v3.2 §7.1 stage 6)
    for (size_t i = 0; i < tx->retire_gu_slots.size(); i++)
        arq_slot_free(&st->gu_slots, tx->retire_gu_slots[i]);
    for (size_t i = 0; i < tx->retire_dn_slots.size(); i++)
        arq_slot_free(&st->dn_slots, tx->retire_dn_slots[i]);
    tx->stage = 7;
    tx_reset(tx);
    return K31_ARQ_OK;
}

int arq_tx_rollback(arq_slice_state* st, arq_tx* tx, int sync_device, cudaStream_t stream) {
    if (!st || !tx || !tx->active) return K31_ARQ_E_STATE;
    if (tx->committed) {
        // Post-commit point: never roll back; caller must restart from persisted rank0 plan
        return K31_ARQ_E_FATAL_RESTART;
    }
    // Restore old rtab if stage >= 3
    if (tx->stage >= 3) {
        for (size_t i = 0; i < tx->patches.size(); i++) {
            const arq_tx::rtab_patch& p = tx->patches[i];
            st->rtab_h[p.layer][p.proj][(size_t)p.idx] = p.old_slot;
        }
        if (sync_device) {
#ifndef K31_ARQ_HOST_ONLY
            std::unordered_set<int> dirty;
            for (size_t i = 0; i < tx->patches.size(); i++) {
                const arq_tx::rtab_patch& p = tx->patches[i];
                dirty.insert(p.layer * 4 + p.proj);
            }
            for (auto it = dirty.begin(); it != dirty.end(); ++it) {
                const int L = (*it) / 4, j = (*it) % 4;
                if (st->d_rtab[L][j]) {
                    if (cudaMemcpyAsync(st->d_rtab[L][j], st->rtab_h[L][j].data(),
                                        st->rtab_h[L][j].size() * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
                        return K31_ARQ_E_FATAL_RESTART;
                }
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) return K31_ARQ_E_FATAL_RESTART;
#else
            (void)stream;
#endif
        }
    }
    // Release staged (new \ old) slots so rollback never leaks slots (v3.2 #1)
    for (size_t i = 0; i < tx->staged_gu_slots.size(); i++)
        arq_slot_free(&st->gu_slots, tx->staged_gu_slots[i]);
    for (size_t i = 0; i < tx->staged_dn_slots.size(); i++)
        arq_slot_free(&st->dn_slots, tx->staged_dn_slots[i]);
    tx_reset(tx);
    return K31_ARQ_OK;
}

#ifndef K31_ARQ_HOST_ONLY
int arq_slice_alloc_device(arq_slice_state* st) {
    if (!st) return K31_ARQ_E_ARG;
    const size_t gu_d1_b = (size_t)st->gu_slots.cap * (size_t)arq_gu_slot_words(st->rc) * sizeof(uint32_t);
    const size_t gu_s_b  = (size_t)st->gu_slots.cap * (size_t)st->gu_scale_stride_h * sizeof(__half);
    const size_t dn_d1_b = (size_t)st->dn_slots.cap * (size_t)arq_dn_slot_words(st->rc) * sizeof(uint32_t);
    const size_t dn_s_b  = (size_t)st->dn_slots.cap * (size_t)st->dn_scale_stride_h * sizeof(__half);
    if (gu_d1_b && cudaMalloc((void**)&st->d_gu_d1, gu_d1_b) != cudaSuccess) goto fail;
    if (gu_s_b  && cudaMalloc((void**)&st->d_gu_d1s, gu_s_b) != cudaSuccess) goto fail;
    if (dn_d1_b && cudaMalloc((void**)&st->d_dn_d1, dn_d1_b) != cudaSuccess) goto fail;
    if (dn_s_b  && cudaMalloc((void**)&st->d_dn_d1s, dn_s_b) != cudaSuccess) goto fail;
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int j = 0; j < 3; j++) {
            const size_t bytes = st->rtab_h[L][j].size() * sizeof(int32_t);
            if (cudaMalloc((void**)&st->d_rtab[L][j], bytes) != cudaSuccess) goto fail;
            if (cudaMemcpy(st->d_rtab[L][j], st->rtab_h[L][j].data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) goto fail;
        }
    }
    return K31_ARQ_OK;
fail:
    arq_slice_free_device(st);
    return K31_ARQ_E_CUDA;
}

void arq_slice_free_device(arq_slice_state* st) {
    if (!st) return;
    if (st->d_gu_d1)  { cudaFree(st->d_gu_d1);  st->d_gu_d1 = 0; }
    if (st->d_gu_d1s) { cudaFree(st->d_gu_d1s); st->d_gu_d1s = 0; }
    if (st->d_dn_d1)  { cudaFree(st->d_dn_d1);  st->d_dn_d1 = 0; }
    if (st->d_dn_d1s) { cudaFree(st->d_dn_d1s); st->d_dn_d1s = 0; }
    for (int L = 1; L < K31_LAYERS; L++)
        for (int j = 0; j < 3; j++)
            if (st->d_rtab[L][j]) { cudaFree(st->d_rtab[L][j]); st->d_rtab[L][j] = 0; }
}
#endif

void arq_fill_layer_desc(const arq_slice_state* st, int layer, k31_arq_layer* out) {
    if (!out) return;
    memset(out, 0, sizeof *out);
    if (!st || layer < 1 || layer >= K31_LAYERS || st->rc == K31_ARQ_RC_NONE) return;
    out->rc = st->rc;
    out->gn = st->gn;
    out->nbr_gu = st->nbr_gu;
    out->nbr_dn = st->nbr_dn;
    for (int j = 0; j < 3; j++) out->rtab[j] = st->d_rtab[layer][j];
    out->gu_pool.d1 = st->d_gu_d1;
    out->gu_pool.d1s = st->d_gu_d1s;
    out->gu_pool.slot_words = arq_gu_slot_words(st->rc);
    out->gu_pool.scale_stride_h = st->gu_scale_stride_h;
    out->gu_pool.cap_slots = st->gu_slots.cap;
    out->dn_pool.d1 = st->d_dn_d1;
    out->dn_pool.d1s = st->d_dn_d1s;
    out->dn_pool.slot_words = arq_dn_slot_words(st->rc);
    out->dn_pool.scale_stride_h = st->dn_scale_stride_h;
    out->dn_pool.cap_slots = st->dn_slots.cap;
}

// ---- Mode A: Live step-boundary LRU/priority cache ----------------------------------------------

void arq_live_cache_init(arq_live_cache* c) {
    if (!c) return;
    c->step = 0;
    c->entries.clear();
    c->pos.clear();
}

void arq_live_cache_touch(arq_live_cache* c, const arq_unit_key& key, float priority) {
    if (!c) return;
    c->step++;
    const uint64_t target = unit_pack_id(key);
    std::unordered_map<uint64_t, size_t>::const_iterator it = c->pos.find(target);
    if (it != c->pos.end()) {
        c->entries[it->second].last_step = c->step;
        c->entries[it->second].priority = priority;
    }
}

int arq_live_cache_pick_victim(const arq_live_cache* c, int kind) {
    if (!c) return -1;
    int best = -1;
    for (size_t i = 0; i < c->entries.size(); i++) {
        const arq_cache_entry& e = c->entries[i];
        if (e.pinned || e.key.kind != kind) continue;
        if (best < 0 || e.priority < c->entries[(size_t)best].priority ||
            (e.priority == c->entries[(size_t)best].priority && e.last_step < c->entries[(size_t)best].last_step)) {
            best = (int)i;
        }
    }
    return best;
}

int arq_live_cache_promote(arq_slice_state* st, arq_live_cache* c, const arq_unit_key& key, float priority,
                           uint8_t pinned, int32_t* out_slot0, int32_t* out_slot1, int* out_evicted,
                           int* out_evicted_layer) {
    if (!st || !c || !out_slot0 || !out_slot1 || !unit_valid(st, key)) return K31_ARQ_E_ARG;
    if (out_evicted) *out_evicted = 0;
    if (out_evicted_layer) *out_evicted_layer = -1;
    c->step++;
    const uint64_t kid = unit_pack_id(key);
    std::unordered_map<uint64_t, size_t>::const_iterator it = c->pos.find(kid);
    if (it != c->pos.end()) {
        arq_cache_entry& e = c->entries[it->second];
        e.last_step = c->step;
        e.priority = priority;
        if (pinned) e.pinned = 1;
        *out_slot0 = e.slot0;
        *out_slot1 = e.slot1;
        return K31_ARQ_OK;
    }

    const int need = key.kind == 0 ? 2 : 1;
    arq_slot_pool* pool = key.kind == 0 ? &st->gu_slots : &st->dn_slots;
    if (arq_slot_free_count(pool) < need) {
        int vi = arq_live_cache_pick_victim(c, key.kind);
        if (vi < 0) return K31_ARQ_E_CAP;
        arq_cache_entry vic = c->entries[(size_t)vi];
        // Detach victim in rtab BEFORE returning its slots so kernels never read overwritten slots
        if (vic.key.kind == 0) {
            const int idx = vic.key.expert * st->nbr_gu + vic.key.block_c;
            st->rtab_h[vic.key.layer][0][(size_t)idx] = -1;
            st->rtab_h[vic.key.layer][1][(size_t)idx] = -1;
            arq_slot_free(&st->gu_slots, vic.slot0);
            arq_slot_free(&st->gu_slots, vic.slot1);
        } else {
            const int idx = vic.key.expert * st->nbr_dn + vic.key.block_c;
            st->rtab_h[vic.key.layer][2][(size_t)idx] = -1;
            arq_slot_free(&st->dn_slots, vic.slot0);
        }
        c->pos.erase(unit_pack_id(vic.key));
        if ((size_t)vi + 1 < c->entries.size()) {
            c->entries[(size_t)vi] = c->entries.back();
            c->pos[unit_pack_id(c->entries[(size_t)vi].key)] = (size_t)vi;
        }
        c->entries.pop_back();
        if (out_evicted) *out_evicted = 1;
        if (out_evicted_layer) *out_evicted_layer = vic.key.layer;
    }

    int32_t s0 = -1, s1 = -1;
    if (key.kind == 0) {
        if (arq_slot_alloc(&st->gu_slots, &s0) != K31_ARQ_OK ||
            arq_slot_alloc(&st->gu_slots, &s1) != K31_ARQ_OK) {
            if (s0 >= 0) arq_slot_free(&st->gu_slots, s0);
            return K31_ARQ_E_CAP;
        }
        const int idx = key.expert * st->nbr_gu + key.block_c;
        st->rtab_h[key.layer][0][(size_t)idx] = s0;
        st->rtab_h[key.layer][1][(size_t)idx] = s1;
    } else {
        if (arq_slot_alloc(&st->dn_slots, &s0) != K31_ARQ_OK) return K31_ARQ_E_CAP;
        const int idx = key.expert * st->nbr_dn + key.block_c;
        st->rtab_h[key.layer][2][(size_t)idx] = s0;
    }

    arq_cache_entry ne = {key, s0, s1, c->step, priority, pinned};
    c->pos[kid] = c->entries.size();
    c->entries.push_back(ne);
    *out_slot0 = s0;
    *out_slot1 = s1;
    return K31_ARQ_OK;
}

// ---- Mode B: 2-layer double-buffered on-demand D1 streaming -------------------------------------

int arq_stream_ring_init(arq_stream_ring* r, int cap_gu_per_bank, int cap_dn_per_bank) {
    if (!r || cap_gu_per_bank < 0 || cap_dn_per_bank < 0) return K31_ARQ_E_ARG;
    r->cap_gu_per_bank = cap_gu_per_bank;
    r->cap_dn_per_bank = cap_dn_per_bank;
    r->bank_layer[0] = r->bank_layer[1] = -1;
    r->bank_used_gu[0] = r->bank_used_gu[1] = 0;
    r->bank_used_dn[0] = r->bank_used_dn[1] = 0;
    return K31_ARQ_OK;
}

int arq_stream_ring_begin_layer(arq_stream_ring* r, int layer, int* out_bank) {
    if (!r || layer < 1 || layer >= K31_LAYERS || !out_bank) return K31_ARQ_E_ARG;
    const int b = layer & 1;
    r->bank_layer[b] = layer;
    r->bank_used_gu[b] = 0;
    r->bank_used_dn[b] = 0;
    *out_bank = b;
    return K31_ARQ_OK;
}

int arq_stream_ring_alloc(arq_stream_ring* r, int bank, int kind, int32_t* out_slot0, int32_t* out_slot1) {
    if (!r || (bank != 0 && bank != 1) || !out_slot0 || !out_slot1) return K31_ARQ_E_ARG;
    if (kind == 0) {
        if (r->bank_used_gu[bank] + 2 > r->cap_gu_per_bank) return K31_ARQ_E_CAP;
        const int base = bank * r->cap_gu_per_bank + r->bank_used_gu[bank];
        r->bank_used_gu[bank] += 2;
        *out_slot0 = base;
        *out_slot1 = base + 1;
        return K31_ARQ_OK;
    }
    if (kind == 1) {
        if (r->bank_used_dn[bank] + 1 > r->cap_dn_per_bank) return K31_ARQ_E_CAP;
        const int base = bank * r->cap_dn_per_bank + r->bank_used_dn[bank];
        r->bank_used_dn[bank] += 1;
        *out_slot0 = base;
        *out_slot1 = -1;
        return K31_ARQ_OK;
    }
    return K31_ARQ_E_ARG;
}

// ================================================================================================
// Disk D1/D1S Store & Engine Runtime Integration (compiled with CUDA in engine-arq)
// ================================================================================================
#ifndef K31_ARQ_HOST_ONLY

static int arq_pread_all(int fd, void* dst, size_t nbytes, int64_t off) {
    uint8_t* p = (uint8_t*)dst;
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = pread(fd, p + got, nbytes - got, (off_t)(off + (int64_t)got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    // Keep GB10 UMA free of stale NVMe page cache (page-align outwards so sub-page w2/d1s reads drop whole pages)
    const off_t p0 = (off_t)off & ~(off_t)65535;
    const off_t p1 = ((off_t)off + (off_t)nbytes + 65535) & ~(off_t)65535;
    posix_fadvise(fd, p0, p1 - p0, POSIX_FADV_DONTNEED);
    return 0;
}

static int arq_store_file_id(arq_d1_store* st, const std::string& path) {
    std::unordered_map<std::string, int>::const_iterator it = st->file_idx.find(path);
    if (it != st->file_idx.end()) return it->second;
    int id = (int)st->files.size();
    st->files.push_back(path);
    st->file_idx[path] = id;
    return id;
}

static int arq_parse_key(const std::string& k, int* out_L, int* out_e, int* out_proj, int* out_kind) {
    // out_kind: 0=d1, 1=d1s, 2=r2, 3=r2s
    int L = -1, e = -1;
    char wname[16] = {0}, kind[16] = {0};
    if (sscanf(k.c_str(), "language_model.model.layers.%d.block_sparse_moe.experts.%d.%15[^.].%15s",
               &L, &e, wname, kind) != 4) return -1;
    if (L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return -1;
    int proj = -1;
    if (!strcmp(wname, "w1")) proj = 0;
    else if (!strcmp(wname, "w3")) proj = 1;
    else if (!strcmp(wname, "w2")) proj = 2;
    else return -1;
    int kk = -1;
    if (!strcmp(kind, "d1")) kk = 0;
    else if (!strcmp(kind, "d1s")) kk = 1;
    else if (!strcmp(kind, "r2")) kk = 2;
    else if (!strcmp(kind, "r2s")) kk = 3;
    else return -1;
    *out_L = L; *out_e = e; *out_proj = proj; *out_kind = kk;
    return 0;
}

static int arq_index_load_one(arq_d1_store* st, const std::string& idx_path, int want_kind,
                              std::unordered_map<std::string, st_file>* st_cache) {
    std::string txt;
    if (read_text(idx_path.c_str(), &txt) != 0) {
        fprintf(stderr, "arq: cannot read %s\n", idx_path.c_str());
        return K31_ARQ_E_IO;
    }
    jnode root;
    if (json_parse(txt.data(), txt.size(), &root) != 0) {
        fprintf(stderr, "arq: bad json in %s\n", idx_path.c_str());
        return K31_ARQ_E_IO;
    }
    const jnode* wm = json_get(&root, "weight_map");
    if (!wm || wm->type != J_OBJ) {
        fprintf(stderr, "arq: missing weight_map in %s\n", idx_path.c_str());
        return K31_ARQ_E_IO;
    }
    for (size_t i = 0; i < wm->obj.size(); i++) {
        const std::string& key = wm->obj[i].first;
        const jnode& val = wm->obj[i].second;
        if (val.type != J_STR) continue;
        int L = 0, e = 0, proj = 0, kk = 0;
        if (arq_parse_key(key, &L, &e, &proj, &kk) != 0 || kk != want_kind) continue;
        std::string full_path = st->root_dir + "/" + val.str;
        std::unordered_map<std::string, st_file>::iterator sit = st_cache->find(full_path);
        if (sit == st_cache->end()) {
            st_file sf;
            if (st_open(full_path.c_str(), &sf) != 0) {
                fprintf(stderr, "arq: cannot open safetensors %s\n", full_path.c_str());
                return K31_ARQ_E_IO;
            }
            sit = st_cache->insert(std::make_pair(full_path, sf)).first;
        }
        const st_file& sf = sit->second;
        std::unordered_map<std::string, st_tensor>::const_iterator tit = sf.tensors.find(key);
        if (tit == sf.tensors.end()) {
            fprintf(stderr, "arq: tensor %s missing from %s\n", key.c_str(), full_path.c_str());
            return K31_ARQ_E_IO;
        }
        const st_tensor& t = tit->second;
        const int fid = arq_store_file_id(st, full_path);
        const int nb_want = (proj < 2) ? K31_ARQ_GU_BLOCKS_SLICE : K31_ARQ_DN_BLOCKS_SLICE;
        const int kg = (proj < 2) ? K31_ARQ_GU_KGROUPS : K31_ARQ_DN_KGROUPS;
        arq_proj_loc& loc = st->loc[L][(size_t)e * 3 + (size_t)proj];
        if (want_kind == 0 || want_kind == 2) {
            const int64_t mult = (want_kind == 2) ? 2 : 1;
            const int64_t blk_b = mult * (int64_t)((proj < 2) ? arq_gu_slot_words(st->codec) : arq_dn_slot_words(st->codec)) * 4;
            if (t.end - t.begin != (int64_t)nb_want * blk_b) {
                fprintf(stderr, "arq: %s byte size %lld != expected %lld\n",
                        key.c_str(), (long long)(t.end - t.begin), (long long)((int64_t)nb_want * blk_b));
                return K31_ARQ_E_IO;
            }
            if (want_kind == 0) {
                loc.d1_file = fid;
                loc.d1_off = sf.data_base + t.begin;
                loc.d1_nb = nb_want;
            } else {
                loc.r2_file = fid;
                loc.r2_off = sf.data_base + t.begin;
                if (loc.d1_nb == 0) loc.d1_nb = nb_want;
            }
        } else {
            const int blk_sb = kg * (128 / st->gn) * 2;
            if (t.end - t.begin != (int64_t)nb_want * (int64_t)blk_sb) {
                fprintf(stderr, "arq: %s scale byte size %lld != expected %lld (gn=%d)\n",
                        key.c_str(), (long long)(t.end - t.begin), (long long)((int64_t)nb_want * (int64_t)blk_sb), st->gn);
                return K31_ARQ_E_IO;
            }
            if (want_kind == 1) {
                loc.d1s_file = fid;
                loc.d1s_off = sf.data_base + t.begin;
                loc.d1s_block_bytes = blk_sb;
            } else {
                loc.r2s_file = fid;
                loc.r2s_off = sf.data_base + t.begin;
                if (loc.d1s_block_bytes == 0) loc.d1s_block_bytes = blk_sb;
            }
        }
    }
    return K31_ARQ_OK;
}

int arq_d1_store_open(arq_d1_store* store, const char* dir, int rank, int rc, int gn) {
    if (!store || !dir || !*dir) return K31_ARQ_E_ARG;
    if (rc != K31_ARQ_RC_TRELLIS && rc != K31_ARQ_RC_SIGN && rc != K31_ARQ_RC_TRELLIS_R2 && rc != K31_ARQ_RC_PAIR_TCQ) return K31_ARQ_E_ARG;
    if (gn != 128 && gn != 16 && gn != 1) return K31_ARQ_E_ARG;
    arq_d1_store_close(store);
    store->root_dir = dir;
    store->files.clear();
    store->fds.clear();
    store->file_idx.clear();
    store->codec = rc;
    store->gn = gn;
    store->n_indexed_experts = 0;
    store->n_indexed_r1 = 0;
    store->n_indexed_r2 = 0;
    store->is_s8_r1 = 0;
    store->is_s8_r2 = 0;
    store->s8_crc_checked = 0;
    store->fds_direct.clear();
    store->n_o_direct_fds = 0;

    arq_proj_loc empty_loc;
    empty_loc.d1_file = -1; empty_loc.d1_off = 0; empty_loc.d1_nb = 0;
    empty_loc.d1s_file = -1; empty_loc.d1s_off = 0; empty_loc.d1s_block_bytes = 0;
    empty_loc.r2_file = -1; empty_loc.r2_off = 0; empty_loc.r2s_file = -1; empty_loc.r2s_off = 0;
    for (int L = 0; L < K31_LAYERS; L++) {
        if (L >= 1) store->loc[L].assign((size_t)K31_E * 3, empty_loc);
        else store->loc[L].clear();
    }

    // Native Slice-8 2-bit Direct R2 directory detection (<dir>/s<rank>/r2/L01.s8 or <dir>/r2/L01.s8)
    if (rc == K31_ARQ_RC_TRELLIS_R2) {
        if (rank == 0 && !(getenv("K31_ARQ_SKIP_BASE_CHECK") && !strcmp(getenv("K31_ARQ_SKIP_BASE_CHECK"), "1"))) {
            char x2_probe[512];
            snprintf(x2_probe, sizeof x2_probe, "%s/s0/x2/L01.s8", dir);
            struct stat xst;
            if (stat(x2_probe, &xst) == 0 && xst.st_size >= (off_t)sizeof(s8_x3_file_ftr)) {
                int xfd = open(x2_probe, O_RDONLY | O_CLOEXEC);
                if (xfd >= 0) {
                    s8_x3_file_ftr ftr;
                    int rrc = arq_pread_all(xfd, &ftr, sizeof(ftr), (size_t)xst.st_size - sizeof(s8_x3_file_ftr));
                    close(xfd);
                    if (rrc == 0 && memcmp(ftr.magic, "K31S8FT\0", 8) == 0 &&
                        ftr.xor_crc64 != 0xbb3ba6dfbb3ba6dfULL) {
                        fprintf(stderr,
                                "arq: EXL3-2bit base mismatch in %s (xor_crc64=0x%016llx != 0xbb3ba6dfbb3ba6df); "
                                "ARQ R1/R2 residuals only fit fiore-lab/Kimi-K3.1-Pro-experts-EXL3-2bit. "
                                "Use pure EXL3 2bit (exl3-2) for custom 2-bit weights.\n",
                                x2_probe, (unsigned long long)ftr.xor_crc64);
                        return K31_ARQ_E_HASH;
                    }
                }
            }
        }
        char r2_probe[512], r2_fmt[512];
        snprintf(r2_probe, sizeof r2_probe, "%s/s%d/r2/L01.s8", dir, rank);
        if (access(r2_probe, R_OK) == 0) {
            snprintf(r2_fmt, sizeof r2_fmt, "%s/s%d/r2/L%%02d.s8", dir, rank);
        } else {
            snprintf(r2_probe, sizeof r2_probe, "%s/r2/L01.s8", dir);
            if (access(r2_probe, R_OK) == 0) snprintf(r2_fmt, sizeof r2_fmt, "%s/r2/L%%02d.s8", dir);
            else r2_fmt[0] = '\0';
        }
        if (r2_fmt[0] != '\0') {
            if (gn != 128) {
                fprintf(stderr, "arq: Slice-8 R2 store requires gn=128 (got gn=%d)\n", gn);
                return K31_ARQ_E_ARG;
            }
            store->is_s8_r2 = 1;
            for (int L = 1; L < K31_LAYERS; L++) {
                char lp[512];
                snprintf(lp, sizeof lp, r2_fmt, L);
                struct stat fst;
                if (stat(lp, &fst) != 0) continue;
                if ((size_t)fst.st_size < sizeof(s8_mx4_file_hdr)) return K31_ARQ_E_IO;
                int fd = open(lp, O_RDONLY | O_CLOEXEC);
                if (fd < 0) return K31_ARQ_E_IO;
                s8_mx4_file_hdr hdr;
                if (arq_pread_all(fd, &hdr, sizeof(hdr), 0) != 0) { close(fd); return K31_ARQ_E_IO; }
                close(fd);
                uint64_t want_crc = hdr.hdr_crc64;
                hdr.hdr_crc64 = 0;
                if (memcmp(hdr.magic, "K31R2DR\0", 8) != 0 || (int)hdr.layer != L || (int)hdr.slice != rank ||
                    s8_crc64(&hdr, sizeof(s8_mx4_file_hdr)) != want_crc ||
                    (size_t)fst.st_size != sizeof(s8_mx4_file_hdr) + (size_t)hdr.n_stored * K31_S8_R2_RECORD_B) {
                    fprintf(stderr, "arq: Slice-8 R2 header/CRC64 mismatch in %s\n", lp);
                    return K31_ARQ_E_HASH;
                }
                const int fid = arq_store_file_id(store, lp);
                for (int e = 0; e < K31_E; e++) {
                    const int32_t sl = hdr.slot_of_exp[e];
                    if (sl < 0) continue;
                    if ((uint32_t)sl >= hdr.n_stored) return K31_ARQ_E_IO;
                    const int64_t rec_base = (int64_t)sizeof(s8_mx4_file_hdr) + (int64_t)sl * (int64_t)K31_S8_R2_RECORD_B;
                    arq_proj_loc& l0 = store->loc[L][(size_t)e * 3 + 0];
                    arq_proj_loc& l1 = store->loc[L][(size_t)e * 3 + 1];
                    arq_proj_loc& l2 = store->loc[L][(size_t)e * 3 + 2];
                    l0.r2_file = fid;  l0.r2_off = rec_base + K31_S8_R2_OFF_W1_R2;   l0.d1_nb = K31_ARQ_GU_BLOCKS_SLICE;
                    l0.r2s_file = fid; l0.r2s_off = rec_base + K31_S8_R2_OFF_W1_R2S; l0.d1s_block_bytes = 56;
                    l1.r2_file = fid;  l1.r2_off = rec_base + K31_S8_R2_OFF_W3_R2;   l1.d1_nb = K31_ARQ_GU_BLOCKS_SLICE;
                    l1.r2s_file = fid; l1.r2s_off = rec_base + K31_S8_R2_OFF_W3_R2S; l1.d1s_block_bytes = 56;
                    l2.r2_file = fid;  l2.r2_off = rec_base + K31_S8_R2_OFF_W2_R2;   l2.d1_nb = K31_ARQ_DN_BLOCKS_SLICE;
                    l2.r2s_file = fid; l2.r2s_off = rec_base + K31_S8_R2_OFF_W2_R2S; l2.d1s_block_bytes = 6;
                }
            }
        }
    }

    // Native Slice-8 1-bit ARQ directory detection:
    //   - When rc == K31_ARQ_RC_TRELLIS_R2 (EXL3-2 base 2/3/4-bit mode): <dir>/s<rank>/k2r1/L01.s8 (or <dir>/k2r1/L01.s8)
    //   - When rc == K31_ARQ_RC_TRELLIS (EXL3-3 base 3/4-bit mode):      <dir>/s<rank>/r1/L01.s8   (or <dir>/r1/L01.s8)
    char s8_probe[512], s8_fmt[512];
    s8_fmt[0] = '\0';
    if (rc == K31_ARQ_RC_TRELLIS_R2) {
        snprintf(s8_probe, sizeof s8_probe, "%s/s%d/k2r1/L01.s8", dir, rank);
        if (access(s8_probe, R_OK) == 0) {
            snprintf(s8_fmt, sizeof s8_fmt, "%s/s%d/k2r1/L%%02d.s8", dir, rank);
        } else {
            snprintf(s8_probe, sizeof s8_probe, "%s/k2r1/L01.s8", dir);
            if (access(s8_probe, R_OK) == 0) snprintf(s8_fmt, sizeof s8_fmt, "%s/k2r1/L%%02d.s8", dir);
        }
    } else {
        const char* env_bb = getenv("K31_S8_BASE_BITS");
        const int prefer_k2 = (env_bb && atoi(env_bb) == 2) ? 1 : 0;
        const char* sub_a = prefer_k2 ? "k2r1" : "r1";
        const char* sub_b = prefer_k2 ? "r1"   : "k2r1";
        snprintf(s8_probe, sizeof s8_probe, "%s/s%d/%s/L01.s8", dir, rank, sub_a);
        if (access(s8_probe, R_OK) == 0) {
            snprintf(s8_fmt, sizeof s8_fmt, "%s/s%d/%s/L%%02d.s8", dir, rank, sub_a);
        } else {
            snprintf(s8_probe, sizeof s8_probe, "%s/%s/L01.s8", dir, sub_a);
            if (access(s8_probe, R_OK) == 0) {
                snprintf(s8_fmt, sizeof s8_fmt, "%s/%s/L%%02d.s8", dir, sub_a);
            } else {
                snprintf(s8_probe, sizeof s8_probe, "%s/s%d/%s/L01.s8", dir, rank, sub_b);
                if (access(s8_probe, R_OK) == 0) {
                    snprintf(s8_fmt, sizeof s8_fmt, "%s/s%d/%s/L%%02d.s8", dir, rank, sub_b);
                } else {
                    snprintf(s8_probe, sizeof s8_probe, "%s/%s/L01.s8", dir, sub_b);
                    if (access(s8_probe, R_OK) == 0) snprintf(s8_fmt, sizeof s8_fmt, "%s/%s/L%%02d.s8", dir, sub_b);
                }
            }
        }
    }
    if (s8_fmt[0] != '\0') {
        if ((rc != K31_ARQ_RC_TRELLIS && rc != K31_ARQ_RC_TRELLIS_R2) || gn != 128) {
            fprintf(stderr, "arq: Slice-8 R1 store requires codec=trellis/trellis_r2 gn=128 (got rc=%d gn=%d)\n", rc, gn);
            return K31_ARQ_E_ARG;
        }
        store->is_s8_r1 = 1;
        for (int L = 1; L < K31_LAYERS; L++) {
            char lp[512];
            snprintf(lp, sizeof lp, s8_fmt, L);
            struct stat fst;
            if (stat(lp, &fst) != 0) continue; // gracefully allow partial layer sets in unit tests
            if ((size_t)fst.st_size < sizeof(s8_mx4_file_hdr)) return K31_ARQ_E_IO;
            int fd = open(lp, O_RDONLY | O_CLOEXEC);
            if (fd < 0) return K31_ARQ_E_IO;
            s8_mx4_file_hdr hdr;
            if (arq_pread_all(fd, &hdr, sizeof(hdr), 0) != 0) { close(fd); return K31_ARQ_E_IO; }
            close(fd);
            uint64_t want_crc = hdr.hdr_crc64;
            hdr.hdr_crc64 = 0;
            if (memcmp(hdr.magic, "K31R1DR\0", 8) != 0 || (int)hdr.layer != L || (int)hdr.slice != rank ||
                s8_crc64(&hdr, sizeof(s8_mx4_file_hdr)) != want_crc ||
                (size_t)fst.st_size != sizeof(s8_mx4_file_hdr) + (size_t)hdr.n_stored * K31_S8_R1_RECORD_B) {
                fprintf(stderr, "arq: Slice-8 R1 header/CRC64 mismatch in %s\n", lp);
                return K31_ARQ_E_HASH;
            }
            const int fid = arq_store_file_id(store, lp);
            for (int e = 0; e < K31_E; e++) {
                const int32_t sl = hdr.slot_of_exp[e];
                if (sl < 0) continue;
                if ((uint32_t)sl >= hdr.n_stored) return K31_ARQ_E_IO;
                const int64_t rec_base = (int64_t)sizeof(s8_mx4_file_hdr) + (int64_t)sl * (int64_t)K31_S8_R1_RECORD_B;
                arq_proj_loc& l0 = store->loc[L][(size_t)e * 3 + 0];
                arq_proj_loc& l1 = store->loc[L][(size_t)e * 3 + 1];
                arq_proj_loc& l2 = store->loc[L][(size_t)e * 3 + 2];
                l0.d1_file = fid; l0.d1_off = rec_base + K31_S8_R1_OFF_W1_D1; l0.d1_nb = K31_ARQ_GU_BLOCKS_SLICE;
                l0.d1s_file = fid; l0.d1s_off = rec_base + K31_S8_R1_OFF_W1_D1S; l0.d1s_block_bytes = 56;
                l1.d1_file = fid; l1.d1_off = rec_base + K31_S8_R1_OFF_W3_D1; l1.d1_nb = K31_ARQ_GU_BLOCKS_SLICE;
                l1.d1s_file = fid; l1.d1s_off = rec_base + K31_S8_R1_OFF_W3_D1S; l1.d1s_block_bytes = 56;
                l2.d1_file = fid; l2.d1_off = rec_base + K31_S8_R1_OFF_W2_D1; l2.d1_nb = K31_ARQ_DN_BLOCKS_SLICE;
                l2.d1s_file = fid; l2.d1s_off = rec_base + K31_S8_R1_OFF_W2_D1S; l2.d1s_block_bytes = 6;
            }
        }
    }

    if (store->is_s8_r1 || store->is_s8_r2) {
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 16384) {
            rlim_t target = (rl.rlim_max < 65536) ? rl.rlim_max : (rlim_t)65536;
            if (target > rl.rlim_cur) { rl.rlim_cur = target; setrlimit(RLIMIT_NOFILE, &rl); }
        }
        const char* od_env = getenv("K31_ARQ_O_DIRECT");
        const int want_od = !(od_env && atoi(od_env) == 0);
        store->fds.assign(store->files.size(), -1);
        store->fds_direct.assign(store->files.size(), -1);
        store->n_o_direct_fds = 0;
        for (size_t fi = 0; fi < store->files.size(); fi++) {
            store->fds[fi] = open(store->files[fi].c_str(), O_RDONLY | O_CLOEXEC);
            if (want_od) {
                int dfd = open(store->files[fi].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                if (dfd >= 0) {
                    store->fds_direct[fi] = dfd;
                    store->n_o_direct_fds++;
                }
            }
        }
        int cnt = 0, cnt_r1 = 0, cnt_r2 = 0;
        for (int L = 1; L < K31_LAYERS; L++) {
            for (int e = 0; e < K31_E; e++) {
                const int h1 = arq_d1_store_has_expert(store, L, e);
                const int h2 = arq_d1_store_has_r2(store, L, e);
                if (h1) cnt_r1++;
                if (h2) cnt_r2++;
                if (h1 || h2) cnt++;
            }
        }
        store->n_indexed_r1 = cnt_r1;
        store->n_indexed_r2 = cnt_r2;
        store->n_indexed_experts = cnt;
        return (cnt > 0) ? K31_ARQ_OK : K31_ARQ_E_IO;
    }

    char p1[512], p2[512], p3[512], p4[512];
    snprintf(p1, sizeof p1, "%s/index.tp%d.d1.json", dir, rank);
    snprintf(p2, sizeof p2, "%s/index.tp%d.d1s.json", dir, rank);
    snprintf(p3, sizeof p3, "%s/index.tp%d.r2.json", dir, rank);
    snprintf(p4, sizeof p4, "%s/index.tp%d.r2s.json", dir, rank);
    std::unordered_map<std::string, st_file> st_cache;
    int has_d1_idx = (access(p1, R_OK) == 0);
    int has_r2_idx = (access(p3, R_OK) == 0);
    if (!has_d1_idx && !(rc == K31_ARQ_RC_TRELLIS_R2 && has_r2_idx)) return K31_ARQ_E_IO;
    if (has_d1_idx) {
        int rc1 = arq_index_load_one(store, p1, 0, &st_cache);
        if (rc1 != K31_ARQ_OK) return rc1;
        int rc2 = arq_index_load_one(store, p2, 1, &st_cache);
        if (rc2 != K31_ARQ_OK) return rc2;
    }
    if (rc == K31_ARQ_RC_TRELLIS_R2 && has_r2_idx) {
        int rc3 = arq_index_load_one(store, p3, 2, &st_cache);
        if (rc3 != K31_ARQ_OK) return rc3;
        int rc4 = arq_index_load_one(store, p4, 3, &st_cache);
        if (rc4 != K31_ARQ_OK) return rc4;
    }

    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur < 16384) {
        rlim_t target = (rl.rlim_max < 65536) ? rl.rlim_max : (rlim_t)65536;
        if (target > rl.rlim_cur) { rl.rlim_cur = target; setrlimit(RLIMIT_NOFILE, &rl); }
    }
    store->fds.assign(store->files.size(), -1);
    for (size_t fi = 0; fi < store->files.size(); fi++) {
        store->fds[fi] = open(store->files[fi].c_str(), O_RDONLY | O_CLOEXEC);
        if (store->fds[fi] < 0) {
            arq_d1_store_close(store);
            return K31_ARQ_E_IO;
        }
    }

    int cnt = 0, cnt_r1 = 0, cnt_r2 = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        for (int e = 0; e < K31_E; e++) {
            const int h1 = arq_d1_store_has_expert(store, L, e);
            const int h2 = arq_d1_store_has_r2(store, L, e);
            if (h1) cnt_r1++;
            if (h2) cnt_r2++;
            if (h1 || h2) cnt++;
        }
    }
    store->n_indexed_r1 = cnt_r1;
    store->n_indexed_r2 = cnt_r2;
    store->n_indexed_experts = cnt;
    return K31_ARQ_OK;
}

void arq_d1_store_close(arq_d1_store* store) {
    if (!store) return;
    for (size_t i = 0; i < store->fds.size(); i++) {
        if (store->fds[i] >= 0) close(store->fds[i]);
    }
    store->fds.clear();
    for (size_t i = 0; i < store->fds_direct.size(); i++) {
        if (store->fds_direct[i] >= 0) close(store->fds_direct[i]);
    }
    store->fds_direct.clear();
    store->n_o_direct_fds = 0;
}

static int arq_d1_store_has_gu(const arq_d1_store* store, int layer, int expert) {
    if (!store || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E || store->loc[layer].empty()) return 0;
    for (int j = 0; j < 2; j++) {
        const arq_proj_loc& loc = store->loc[layer][(size_t)expert * 3 + (size_t)j];
        if (loc.d1_file < 0 || loc.d1s_file < 0) return 0;
    }
    return 1;
}

static int arq_d1_store_has_dn(const arq_d1_store* store, int layer, int expert) {
    if (!store || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E || store->loc[layer].empty()) return 0;
    const arq_proj_loc& loc = store->loc[layer][(size_t)expert * 3 + 2u];
    return (loc.d1_file >= 0 && loc.d1s_file >= 0) ? 1 : 0;
}

int arq_d1_store_has_expert(const arq_d1_store* store, int layer, int expert) {
    return arq_d1_store_has_gu(store, layer, expert) && arq_d1_store_has_dn(store, layer, expert);
}

int arq_d1_store_has_r2(const arq_d1_store* store, int layer, int expert) {
    if (!store || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return 0;
    if (store->loc[layer].empty()) return 0;
    for (int j = 0; j < 3; j++) {
        const arq_proj_loc& loc = store->loc[layer][(size_t)expert * 3 + (size_t)j];
        if (loc.r2_file < 0 || loc.r2s_file < 0) return 0;
    }
    return 1;
}

int arq_d1_store_read_block(const arq_d1_store* store, int layer, int expert, int proj, int block_c,
                            void* d1_dst, size_t d1_bytes, void* d1s_dst, size_t d1s_bytes, int want_k2) {
    if (!store || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E || proj < 0 || proj >= 3)
        return K31_ARQ_E_ARG;
    const arq_proj_loc& loc = store->loc[layer][(size_t)expert * 3 + (size_t)proj];
    const int f_dat = want_k2 ? loc.r2_file : loc.d1_file;
    const int64_t o_dat = want_k2 ? loc.r2_off : loc.d1_off;
    const int f_sc = want_k2 ? loc.r2s_file : loc.d1s_file;
    const int64_t o_sc = want_k2 ? loc.r2s_off : loc.d1s_off;
    if (f_dat < 0 || f_sc < 0 || block_c < 0 || block_c >= loc.d1_nb) return K31_ARQ_E_IO;
    const size_t want_d1 = (size_t)(want_k2 ? 2 : 1) * (size_t)((proj < 2) ? arq_gu_slot_words(store->codec) : arq_dn_slot_words(store->codec)) * 4;
    if (d1_bytes < want_d1 || d1s_bytes < (size_t)loc.d1s_block_bytes) return K31_ARQ_E_ARG;

    int close1 = 0, fd1 = ((size_t)f_dat < store->fds.size() && store->fds[(size_t)f_dat] >= 0)
                        ? store->fds[(size_t)f_dat]
                        : (close1 = 1, open(store->files[(size_t)f_dat].c_str(), O_RDONLY | O_CLOEXEC));
    if (fd1 < 0) return K31_ARQ_E_IO;
    int r1 = arq_pread_all(fd1, d1_dst, want_d1, o_dat + (int64_t)block_c * (int64_t)want_d1);
    if (close1) close(fd1);
    if (r1 != 0) return K31_ARQ_E_IO;

    memset(d1s_dst, 0, d1s_bytes);
    int close2 = 0, fd2 = ((size_t)f_sc < store->fds.size() && store->fds[(size_t)f_sc] >= 0)
                        ? store->fds[(size_t)f_sc]
                        : (close2 = 1, open(store->files[(size_t)f_sc].c_str(), O_RDONLY | O_CLOEXEC));
    if (fd2 < 0) return K31_ARQ_E_IO;
    int r2 = arq_pread_all(fd2, d1s_dst, (size_t)loc.d1s_block_bytes,
                           o_sc + (int64_t)block_c * (int64_t)loc.d1s_block_bytes);
    if (close2) close(fd2);
    return (r2 == 0) ? K31_ARQ_OK : K31_ARQ_E_IO;
}

int arq_load_plan_file(const char* path, const arq_d1_store* store, std::vector<arq_unit_key>* out_units) {
    if (!path || !*path || !store || !out_units) return K31_ARQ_E_ARG;
    out_units->clear();
    std::string txt;
    if (read_text(path, &txt) != 0) {
        fprintf(stderr, "arq: cannot read plan %s\n", path);
        return K31_ARQ_E_IO;
    }
    jnode root;
    if (json_parse(txt.data(), txt.size(), &root) != 0 || root.type != J_OBJ) {
        fprintf(stderr, "arq: bad json in plan %s\n", path);
        return K31_ARQ_E_IO;
    }
    const jnode* units = json_get(&root, "units");
    if (units && units->type == J_ARR) {
        for (size_t i = 0; i < units->arr.size(); i++) {
            const jnode& row = units->arr[i];
            if (row.type != J_ARR || row.arr.size() < 4) continue;
            arq_unit_key u = {(int)row.arr[0].num, (int)row.arr[1].num, (int)row.arr[2].num, (int)row.arr[3].num};
            if (arq_d1_store_has_expert(store, u.layer, u.expert) || arq_d1_store_has_r2(store, u.layer, u.expert)) out_units->push_back(u);
        }
        return K31_ARQ_OK;
    }
    const jnode* exps = json_get(&root, "experts");
    if (exps && exps->type == J_ARR) {
        for (size_t i = 0; i < exps->arr.size(); i++) {
            const jnode& row = exps->arr[i];
            if (row.type != J_ARR || row.arr.size() < 2) continue;
            const int L = (int)row.arr[0].num, e = (int)row.arr[1].num;
            if (!arq_d1_store_has_expert(store, L, e) && !arq_d1_store_has_r2(store, L, e)) continue;
            for (int c = 0; c < K31_ARQ_GU_BLOCKS_SLICE; c++) {
                arq_unit_key u = {L, e, 0, c};
                out_units->push_back(u);
            }
            for (int c = 0; c < K31_ARQ_DN_BLOCKS_SLICE; c++) {
                arq_unit_key u = {L, e, 1, c};
                out_units->push_back(u);
            }
        }
        return K31_ARQ_OK;
    }
    fprintf(stderr, "arq: plan %s needs 'units' or 'experts' array\n", path);
    return K31_ARQ_E_ARG;
}

static int arq_parse_layer_mask(const char* spec, uint8_t mask[K31_LAYERS]) {
    memset(mask, 0, K31_LAYERS);
    if (!spec || !*spec) {
        for (int L = 1; L < K31_LAYERS; L++) mask[L] = 1;
        return 0;
    }
    const char* p = spec;
    while (*p) {
        char* end = 0;
        long a = strtol(p, &end, 10);
        if (end == p) return -1;
        long b = a;
        if (*end == '-') {
            p = end + 1;
            b = strtol(p, &end, 10);
            if (end == p) return -1;
        }
        if (a < 1 || b >= K31_LAYERS || a > b) return -1;
        for (long L = a; L <= b; L++) mask[L] = 1;
        p = end;
        if (*p == ',') p++;
        else if (*p != '\0') return -1;
    }
    return 0;
}

static int arq_sync_rtab_layer(const arq_slice_state* st, int L, cudaStream_t s) {
    if (!st || L < 1 || L >= K31_LAYERS) return K31_ARQ_E_ARG;
    for (int j = 0; j < 3; j++) {
        if (!st->d_rtab[L][j] || st->rtab_h[L][j].empty()) continue;
        if (cudaMemcpyAsync(st->d_rtab[L][j], st->rtab_h[L][j].data(),
                            st->rtab_h[L][j].size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s) != cudaSuccess)
            return K31_ARQ_E_CUDA;
    }
    return K31_ARQ_OK;
}

int arq_upload_unit(arq_runtime* rt, const arq_unit_key& u, int32_t s0, int32_t s1, cudaStream_t s) {
    if (!rt || !rt->h_stage) return K31_ARQ_E_ARG;
    const int want_k2 = (s0 >= 0 && (s0 & K31_ARQ_SLOT_K2_FLAG) != 0) ? 1 : 0;
    const int32_t raw_s0 = want_k2 ? (s0 & K31_ARQ_SLOT_MASK) : s0;
    const int32_t raw_s1 = (want_k2 && s1 >= 0) ? (s1 & K31_ARQ_SLOT_MASK) : s1;
    for (int h = 0; h < rt->n_halves; h++) {
        const arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
        const arq_d1_store* store = (h == 0) ? &rt->store : &rt->store_h1;
        const int sw_gu = arq_gu_slot_words(st->rc);
        const int sw_dn = arq_dn_slot_words(st->rc);
        if (u.kind == 0) {
            const size_t d1_b = (size_t)(want_k2 ? 2 : 1) * (size_t)sw_gu * 4;
            const size_t d1s_b = (size_t)st->gu_scale_stride_h * 2;
            if (2 * (d1_b + d1s_b) > rt->h_stage_bytes) return K31_ARQ_E_CAP;
            uint8_t* p_w1 = rt->h_stage;
            uint8_t* p_w1s = p_w1 + d1_b;
            uint8_t* p_w3 = p_w1s + d1s_b;
            uint8_t* p_w3s = p_w3 + d1_b;
            int rc = arq_d1_store_read_block(store, u.layer, u.expert, 0, u.block_c, p_w1, d1_b, p_w1s, d1s_b, want_k2);
            if (rc != K31_ARQ_OK) return rc;
            rc = arq_d1_store_read_block(store, u.layer, u.expert, 1, u.block_c, p_w3, d1_b, p_w3s, d1s_b, want_k2);
            if (rc != K31_ARQ_OK) return rc;
            rt->stat_bytes_read += 2 * (d1_b + (size_t)store->loc[u.layer][(size_t)u.expert * 3].d1s_block_bytes);
            if (cudaMemcpyAsync(st->d_gu_d1 + (size_t)raw_s0 * sw_gu, p_w1, d1_b, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_gu_d1s + (size_t)raw_s0 * st->gu_scale_stride_h, p_w1s, d1s_b, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_gu_d1 + (size_t)raw_s1 * sw_gu, p_w3, d1_b, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_gu_d1s + (size_t)raw_s1 * st->gu_scale_stride_h, p_w3s, d1s_b, cudaMemcpyHostToDevice, s) != cudaSuccess)
                return K31_ARQ_E_CUDA;
            if (cudaStreamSynchronize(s) != cudaSuccess) return K31_ARQ_E_CUDA;
        } else if (u.kind == 1) {
            const size_t d1_b = (size_t)(want_k2 ? 2 : 1) * (size_t)sw_dn * 4;
            const size_t d1s_b = (size_t)st->dn_scale_stride_h * 2;
            if (d1_b + d1s_b > rt->h_stage_bytes) return K31_ARQ_E_CAP;
            uint8_t* p_w2 = rt->h_stage;
            uint8_t* p_w2s = p_w2 + d1_b;
            int rc = arq_d1_store_read_block(store, u.layer, u.expert, 2, u.block_c, p_w2, d1_b, p_w2s, d1s_b, want_k2);
            if (rc != K31_ARQ_OK) return rc;
            rt->stat_bytes_read += d1_b + (size_t)store->loc[u.layer][(size_t)u.expert * 3 + 2].d1s_block_bytes;
            if (cudaMemcpyAsync(st->d_dn_d1 + (size_t)raw_s0 * sw_dn, p_w2, d1_b, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_dn_d1s + (size_t)raw_s0 * st->dn_scale_stride_h, p_w2s, d1s_b, cudaMemcpyHostToDevice, s) != cudaSuccess)
                return K31_ARQ_E_CUDA;
            if (cudaStreamSynchronize(s) != cudaSuccess) return K31_ARQ_E_CUDA;
        } else {
            return K31_ARQ_E_ARG;
        }
    }
    return K31_ARQ_OK;
}

// ---- Mode A fast whole-expert NVMe -> GPU slot uploader & non-blocking worker -------------------

static int arq_store_get_fd(const arq_d1_store* st, int fid, int* out_must_close) {
    *out_must_close = 0;
    if (fid < 0 || (size_t)fid >= st->files.size()) return -1;
    if ((size_t)fid < st->fds.size() && st->fds[(size_t)fid] >= 0) return st->fds[(size_t)fid];
    *out_must_close = 1;
    return open(st->files[(size_t)fid].c_str(), O_RDONLY | O_CLOEXEC);
}

static inline int arq_slot_is_fkv(const arq_runtime* rt, int32_t es) {
    return (rt && rt->fkv_on && es >= rt->fkv_slot_base && es < rt->fkv_slot_end) ? 1 : 0;
}

static inline int32_t arq_slot_u1_base(const arq_runtime* rt, int32_t es) {
    if (es >= 0 && (size_t)es < rt->eslots.size()) return rt->eslots[(size_t)es].u1_base;
    return es * rt->slot_mult;
}

static int arq_resolve_slot_dst(const arq_runtime* rt, int h, int32_t es, int want_k2,
                                uint32_t** out_gu_d1, __half** out_gu_d1s,
                                uint32_t** out_dn_d1, __half** out_dn_d1s,
                                int32_t* out_u1_base) {
    if (!rt || h < 0 || h >= rt->n_halves || es < 0) return K31_ARQ_E_ARG;
    const int mult = want_k2 ? 2 : 1;
    if (es < rt->cap_exp) {
        const int32_t u1_base = arq_slot_u1_base(rt, es);
        if (u1_base < 0 || u1_base + mult > rt->cap_u1 || (want_k2 && (u1_base & 1) != 0)) return K31_ARQ_E_CAP;
        const arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
        if (!st->d_gu_d1 || !st->d_gu_d1s || !st->d_dn_d1 || !st->d_dn_d1s) return K31_ARQ_E_ARG;
        *out_gu_d1 = st->d_gu_d1;
        *out_gu_d1s = st->d_gu_d1s;
        *out_dn_d1 = st->d_dn_d1;
        *out_dn_d1s = st->d_dn_d1s;
        *out_u1_base = u1_base;
        return K31_ARQ_OK;
    }
    if (arq_slot_is_fkv(rt, es) && h == 0) {
        const int idx = (int)(es - rt->fkv_slot_base);
        if (idx < 0 || (size_t)idx >= rt->fkv_meta.size()) return K31_ARQ_E_ARG;
        const arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)idx];
        if (!fm.usable || (int)fm.is_k2 != (want_k2 ? 1 : 0)) return K31_ARQ_E_CAP;
        const int32_t u1_base = arq_slot_u1_base(rt, es);
        if (u1_base < 0 || u1_base + mult > rt->fkv_cap_u1_sub || (want_k2 && (u1_base & 1) != 0)) return K31_ARQ_E_CAP;
        const arq_fkv_subpool& sb = rt->fkv_sub[fm.sub_id];
        if (!sb.d_gu_d1 || !sb.d_gu_d1s || !sb.d_dn_d1 || !sb.d_dn_d1s) return K31_ARQ_E_ARG;
        *out_gu_d1 = sb.d_gu_d1;
        *out_gu_d1s = sb.d_gu_d1s;
        *out_dn_d1 = sb.d_dn_d1;
        *out_dn_d1s = sb.d_dn_d1s;
        *out_u1_base = u1_base;
        return K31_ARQ_OK;
    }
    return K31_ARQ_E_ARG;
}

static void arq_fkv_refresh_caps(arq_runtime* rt) {
    if (!rt || !rt->fkv_on) return;
    int tot_u2 = 0, tot_u1 = 0, tot_rc2 = 0, tot_rc1 = 0, tot_a2 = 0, tot_a1 = 0;
    for (int s = 0; s < 16; s++) {
        arq_fkv_subpool& sb = rt->fkv_sub[s];
        const int sp2 = (rt->async_mode && sb.usable_r2 > 4) ? 2 : 0;
        const int sp1 = (rt->async_mode && sb.usable_r1 > 4) ? 2 : 0;
        sb.res_cap_r2 = std::max(0, sb.usable_r2 - sp2);
        sb.res_cap_r1 = std::max(0, sb.usable_r1 - sp1);
        tot_u2  += sb.usable_r2;
        tot_u1  += sb.usable_r1;
        tot_rc2 += sb.res_cap_r2;
        tot_rc1 += sb.res_cap_r1;
        tot_a2  += sb.active_r2;
        tot_a1  += sb.active_r1;
    }
    rt->fkv_usable_r2  = tot_u2;
    rt->fkv_usable_r1  = tot_u1;
    rt->fkv_res_cap_r2 = tot_rc2;
    rt->fkv_res_cap_r1 = tot_rc1;
    rt->fkv_active_r2  = tot_a2;
    rt->fkv_active_r1  = tot_a1;
}

static void arq_fkv_push_free(arq_runtime* rt, int32_t sid) {
    if (!arq_slot_is_fkv(rt, sid)) return;
    const int idx = (int)(sid - rt->fkv_slot_base);
    arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)idx];
    if (!fm.usable || fm.in_free || rt->eslots[(size_t)sid].used) return;
    fm.in_free = 1;
    arq_fkv_subpool& sb = rt->fkv_sub[fm.sub_id];
    std::vector<int32_t>& vec = fm.is_k2 ? sb.free_r2 : sb.free_r1;
    // Keep freelist sorted ascending by min_pg so .back() always pops the highest physical KV page first
    auto pos = std::upper_bound(vec.begin(), vec.end(), sid, [&](int32_t a, int32_t b) {
        const arq_fkv_slot_meta& ma = rt->fkv_meta[(size_t)(a - rt->fkv_slot_base)];
        const arq_fkv_slot_meta& mb = rt->fkv_meta[(size_t)(b - rt->fkv_slot_base)];
        return (ma.min_pg != mb.min_pg) ? (ma.min_pg < mb.min_pg) : (a < b);
    });
    vec.insert(pos, sid);
}

static int32_t arq_fkv_pop_free(arq_runtime* rt, int sub_id, int want_k2) {
    if (!rt || !rt->fkv_on || sub_id < 0 || sub_id >= 16) return -1;
    arq_fkv_subpool& sb = rt->fkv_sub[sub_id];
    std::vector<int32_t>& vec = want_k2 ? sb.free_r2 : sb.free_r1;
    while (!vec.empty()) {
        const int32_t sid = vec.back();
        vec.pop_back();
        if (!arq_slot_is_fkv(rt, sid)) continue;
        arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)(sid - rt->fkv_slot_base)];
        fm.in_free = 0;
        if (fm.usable && !rt->eslots[(size_t)sid].used && (int)fm.is_k2 == (want_k2 ? 1 : 0)) {
            return sid;
        }
    }
    return -1;
}

static int arq_fkv_has_clean_free(const arq_runtime* rt, int sub_id, int want_k2) {
    if (!rt || !rt->fkv_on || sub_id < 0 || sub_id >= 16) return 0;
    const arq_fkv_subpool& sb = rt->fkv_sub[sub_id];
    const std::vector<int32_t>& vec = want_k2 ? sb.free_r2 : sb.free_r1;
    for (size_t i = vec.size(); i-- > 0;) {
        const int32_t sid = vec[i];
        if (!arq_slot_is_fkv(rt, sid)) continue;
        const arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)(sid - rt->fkv_slot_base)];
        if (fm.usable && !rt->eslots[(size_t)sid].used && (int)fm.is_k2 == (want_k2 ? 1 : 0)) return 1;
    }
    return 0;
}

static void arq_slot_push_free_any(arq_runtime* rt, int32_t sid) {
    if (!rt || sid < 0) return;
    if (sid < rt->cap_r2) rt->free_r2_slots.push_back(sid);
    else if (sid < rt->cap_exp) rt->free_r1_slots.push_back(sid);
    else if (arq_slot_is_fkv(rt, sid)) arq_fkv_push_free(rt, sid);
}

static void arq_slot_add_active_any(arq_runtime* rt, int32_t sid, int delta) {
    if (!rt || sid < 0 || delta == 0) return;
    if (sid < rt->cap_r2) {
        rt->n_active_r2 = std::max(0, rt->n_active_r2 + delta);
        rt->n_active_exp = std::max(0, rt->n_active_exp + delta);
    } else if (sid < rt->cap_exp) {
        rt->n_active_r1 = std::max(0, rt->n_active_r1 + delta);
        rt->n_active_exp = std::max(0, rt->n_active_exp + delta);
    } else if (arq_slot_is_fkv(rt, sid)) {
        const arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)(sid - rt->fkv_slot_base)];
        arq_fkv_subpool& sb = rt->fkv_sub[fm.sub_id];
        if (fm.is_k2) {
            sb.active_r2 = std::max(0, sb.active_r2 + delta);
            rt->fkv_active_r2 = std::max(0, rt->fkv_active_r2 + delta);
        } else {
            sb.active_r1 = std::max(0, sb.active_r1 + delta);
            rt->fkv_active_r1 = std::max(0, rt->fkv_active_r1 + delta);
        }
    }
}

static int arq_stage_expert_slot_half(arq_runtime* rt, int h, int layer, int expert,
                                      int stage_slot, int want_k2, size_t* out_bytes) {
    const arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
    const arq_d1_store* store = (h == 0) ? &rt->store : &rt->store_h1;
    const int slice_id = rt->slices[h];
    const int mult = want_k2 ? 2 : 1;

    const int nb_gu = K31_ARQ_GU_BLOCKS_SLICE;
    const int nb_dn = K31_ARQ_DN_BLOCKS_SLICE;
    const int sw_gu = arq_gu_slot_words(st->rc);
    const int sw_dn = arq_dn_slot_words(st->rc);
    const int ss_gu = st->gu_scale_stride_h;
    const int ss_dn = st->dn_scale_stride_h;

    const size_t gu_dat_b = (size_t)nb_gu * (size_t)mult * (size_t)sw_gu * 4;
    const size_t dn_dat_b = (size_t)nb_dn * (size_t)mult * (size_t)sw_dn * 4;
    const size_t gu_sc_b  = (size_t)nb_gu * (size_t)mult * (size_t)ss_gu * 2;
    const size_t dn_sc_b  = (size_t)nb_dn * (size_t)mult * (size_t)ss_dn * 2;
    const size_t sc_raw_max = 2 * gu_sc_b + dn_sc_b;

    const size_t off_base = (size_t)stage_slot * rt->exp_stage_bytes;
    if (off_base + 2 * gu_dat_b + dn_dat_b + sc_raw_max > rt->h_stage_bytes) return K31_ARQ_E_CAP;

    uint8_t* h_w1 = rt->h_stage + off_base;
    uint8_t* h_w3 = h_w1 + gu_dat_b;
    uint8_t* h_w2 = h_w3 + gu_dat_b;
    __half*  h_s1 = (__half*)(h_w2 + dn_dat_b);
    __half*  h_s3 = (__half*)((uint8_t*)h_s1 + gu_sc_b);
    __half*  h_s2 = (__half*)((uint8_t*)h_s3 + gu_sc_b);
    memset(h_s1, 0, sc_raw_max);

    const int tot_io_slots = rt->n_halves * rt->n_stage_slots;
    uint8_t* pre_rec = (rt->h_io_raw && stage_slot >= 0 && stage_slot < tot_io_slots)
                     ? (rt->h_io_raw + (size_t)stage_slot * rt->h_io_slot_stride)
                     : nullptr;
    size_t total_read = 0;

    auto read_s8_rec = [&](int fid, int64_t foff, size_t rec_b, uint8_t** out_buf, void** out_free) -> int {
        *out_free = nullptr;
        uint8_t* rbuf = pre_rec;
        if (!rbuf || rt->h_io_slot_stride < rec_b) {
            void* tmp = nullptr;
            if (posix_memalign(&tmp, 4096, rec_b) != 0 || !tmp) return K31_ARQ_E_IO;
            rbuf = (uint8_t*)tmp;
            *out_free = tmp;
        }
        *out_buf = rbuf;
        if (fid >= 0 && (size_t)fid < store->fds_direct.size() && store->fds_direct[(size_t)fid] >= 0 &&
            (((uintptr_t)rbuf & 4095u) == 0) && ((foff & 4095LL) == 0) && ((rec_b & 4095u) == 0)) {
            if (arq_pread_all(store->fds_direct[(size_t)fid], rbuf, rec_b, foff) == 0) return K31_ARQ_OK;
        }
        int c1 = 0, fd = arq_store_get_fd(store, fid, &c1);
        if (fd < 0) return K31_ARQ_E_IO;
        int rr = arq_pread_all(fd, rbuf, rec_b, foff);
        if (rr == 0) posix_fadvise(fd, (off_t)foff, (off_t)rec_b, POSIX_FADV_DONTNEED);
        if (c1) close(fd);
        return (rr == 0) ? K31_ARQ_OK : K31_ARQ_E_IO;
    };

    if (store->is_s8_r1 && !want_k2) {
        const arq_proj_loc& loc0 = store->loc[layer][(size_t)expert * 3 + 0];
        if (loc0.d1_file < 0) return K31_ARQ_E_IO;
        uint8_t* rec_ptr = nullptr; void* tmp_free = nullptr;
        int rr = read_s8_rec(loc0.d1_file, loc0.d1_off, K31_S8_R1_RECORD_B, &rec_ptr, &tmp_free);
        if (rr != K31_ARQ_OK) { if (tmp_free) free(tmp_free); return rr; }
        if (s8_verify_r1_record(rec_ptr, layer, expert, slice_id) != 0) {
            if (tmp_free) free(tmp_free);
            fprintf(stderr, "[rank %d] arq: Slice-8 R1 runtime CRC64 mismatch at L%02d e%d s%d!\n", rt->rank, layer, expert, slice_id);
            return K31_ARQ_E_HASH;
        }
        __atomic_fetch_add(&store->s8_crc_checked, 1ULL, __ATOMIC_RELAXED);
        memcpy(h_w1, rec_ptr + K31_S8_R1_OFF_W1_D1, gu_dat_b);
        memcpy(h_w3, rec_ptr + K31_S8_R1_OFF_W3_D1, gu_dat_b);
        memcpy(h_w2, rec_ptr + K31_S8_R1_OFF_W2_D1, dn_dat_b);
        for (int c = 0; c < nb_gu; c++) {
            memcpy(h_s1 + (size_t)c * ss_gu, rec_ptr + K31_S8_R1_OFF_W1_D1S + (size_t)c * 56u, 56u);
            memcpy(h_s3 + (size_t)c * ss_gu, rec_ptr + K31_S8_R1_OFF_W3_D1S + (size_t)c * 56u, 56u);
        }
        for (int c = 0; c < nb_dn; c++) {
            memcpy(h_s2 + (size_t)c * ss_dn, rec_ptr + K31_S8_R1_OFF_W2_D1S + (size_t)c * 6u, 6u);
        }
        if (tmp_free) free(tmp_free);
        total_read = K31_S8_R1_RECORD_B;
    } else if (store->is_s8_r2 && want_k2) {
        const arq_proj_loc& loc0 = store->loc[layer][(size_t)expert * 3 + 0];
        if (loc0.r2_file < 0) return K31_ARQ_E_IO;
        uint8_t* rec_ptr = nullptr; void* tmp_free = nullptr;
        int rr = read_s8_rec(loc0.r2_file, loc0.r2_off, K31_S8_R2_RECORD_B, &rec_ptr, &tmp_free);
        if (rr != K31_ARQ_OK) { if (tmp_free) free(tmp_free); return rr; }
        if (s8_verify_r2_record(rec_ptr, layer, expert, slice_id) != 0) {
            if (tmp_free) free(tmp_free);
            fprintf(stderr, "[rank %d] arq: Slice-8 R2 runtime CRC64 mismatch at L%02d e%d s%d!\n", rt->rank, layer, expert, slice_id);
            return K31_ARQ_E_HASH;
        }
        __atomic_fetch_add(&store->s8_crc_checked, 1ULL, __ATOMIC_RELAXED);
        memcpy(h_w1, rec_ptr + K31_S8_R2_OFF_W1_R2, gu_dat_b);
        memcpy(h_w3, rec_ptr + K31_S8_R2_OFF_W3_R2, gu_dat_b);
        memcpy(h_w2, rec_ptr + K31_S8_R2_OFF_W2_R2, dn_dat_b);
        for (int c = 0; c < nb_gu; c++) {
            memcpy(h_s1 + (size_t)(c * mult) * ss_gu, rec_ptr + K31_S8_R2_OFF_W1_R2S + (size_t)c * 56u, 56u);
            memcpy(h_s3 + (size_t)(c * mult) * ss_gu, rec_ptr + K31_S8_R2_OFF_W3_R2S + (size_t)c * 56u, 56u);
        }
        for (int c = 0; c < nb_dn; c++) {
            memcpy(h_s2 + (size_t)(c * mult) * ss_dn, rec_ptr + K31_S8_R2_OFF_W2_R2S + (size_t)c * 6u, 6u);
        }
        if (tmp_free) free(tmp_free);
        total_read = K31_S8_R2_RECORD_B;
    } else {
        std::vector<uint8_t> sc_tmp;
        for (int proj = 0; proj < 3; proj++) {
            const arq_proj_loc& loc = store->loc[layer][(size_t)expert * 3 + (size_t)proj];
            const int f_dat = want_k2 ? loc.r2_file : loc.d1_file;
            const int64_t o_dat = want_k2 ? loc.r2_off : loc.d1_off;
            const int f_sc = want_k2 ? loc.r2s_file : loc.d1s_file;
            const int64_t o_sc = want_k2 ? loc.r2s_off : loc.d1s_off;
            const int nb = (proj < 2) ? nb_gu : nb_dn;
            if (f_dat < 0 || f_sc < 0 || loc.d1_nb != nb) return K31_ARQ_E_IO;

            uint8_t* dst_d = (proj == 0) ? h_w1 : ((proj == 1) ? h_w3 : h_w2);
            const size_t rd_d = (proj < 2) ? gu_dat_b : dn_dat_b;
            int c1 = 0, fd1 = arq_store_get_fd(store, f_dat, &c1);
            if (fd1 < 0) return K31_ARQ_E_IO;
            int r1 = arq_pread_all(fd1, dst_d, rd_d, o_dat);
            if (r1 == 0) posix_fadvise(fd1, (off_t)o_dat, (off_t)rd_d, POSIX_FADV_DONTNEED);
            if (c1) close(fd1);
            if (r1 != 0) return K31_ARQ_E_IO;

            const size_t blk_sb = (size_t)loc.d1s_block_bytes;
            const size_t rd_s = (size_t)nb * blk_sb;
            if (sc_tmp.size() < rd_s) sc_tmp.resize(rd_s);
            int c2 = 0, fd2 = arq_store_get_fd(store, f_sc, &c2);
            if (fd2 < 0) return K31_ARQ_E_IO;
            int r2 = arq_pread_all(fd2, sc_tmp.data(), rd_s, o_sc);
            if (r2 == 0) posix_fadvise(fd2, (off_t)o_sc, (off_t)rd_s, POSIX_FADV_DONTNEED);
            if (c2) close(fd2);
            if (r2 != 0) return K31_ARQ_E_IO;

            __half* dst_s = (proj == 0) ? h_s1 : ((proj == 1) ? h_s3 : h_s2);
            const int ss = (proj < 2) ? ss_gu : ss_dn;
            for (int c = 0; c < nb; c++) {
                memcpy(dst_s + (size_t)(c * mult) * ss, sc_tmp.data() + (size_t)c * blk_sb, blk_sb);
            }
            total_read += rd_d + rd_s;
        }
    }

    if (out_bytes) *out_bytes = total_read;
    return K31_ARQ_OK;
}

static int arq_enqueue_expert_slot_half_h2d_dst(arq_runtime* rt, int h,
                                                uint32_t* dst_gu_d1, __half* dst_gu_d1s,
                                                uint32_t* dst_dn_d1, __half* dst_dn_d1s,
                                                int32_t u1_base, int stage_slot, int want_k2, cudaStream_t s) {
    const arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
    const int mult = want_k2 ? 2 : 1;
    const int nb_gu = K31_ARQ_GU_BLOCKS_SLICE;
    const int nb_dn = K31_ARQ_DN_BLOCKS_SLICE;
    const int sw_gu = arq_gu_slot_words(st->rc);
    const int sw_dn = arq_dn_slot_words(st->rc);
    const int ss_gu = st->gu_scale_stride_h;
    const int ss_dn = st->dn_scale_stride_h;

    const size_t gu_dat_b = (size_t)nb_gu * (size_t)mult * (size_t)sw_gu * 4;
    const size_t dn_dat_b = (size_t)nb_dn * (size_t)mult * (size_t)sw_dn * 4;
    const size_t gu_sc_b  = (size_t)nb_gu * (size_t)mult * (size_t)ss_gu * 2;
    const size_t dn_sc_b  = (size_t)nb_dn * (size_t)mult * (size_t)ss_dn * 2;

    const size_t off_base = (size_t)stage_slot * rt->exp_stage_bytes;
    uint8_t* h_w1 = rt->h_stage + off_base;
    uint8_t* h_w3 = h_w1 + gu_dat_b;
    uint8_t* h_w2 = h_w3 + gu_dat_b;
    __half*  h_s1 = (__half*)(h_w2 + dn_dat_b);
    __half*  h_s2 = (__half*)((uint8_t*)h_s1 + 2 * gu_sc_b);

    const size_t base_gu = (size_t)u1_base * (size_t)(2 * nb_gu);
    const size_t base_dn = (size_t)u1_base * (size_t)nb_dn;
    if (cudaMemcpyAsync(dst_gu_d1  + base_gu * sw_gu, h_w1, 2 * gu_dat_b, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(dst_gu_d1s + base_gu * ss_gu, h_s1, 2 * gu_sc_b,  cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(dst_dn_d1  + base_dn * sw_dn, h_w2, dn_dat_b,     cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(dst_dn_d1s + base_dn * ss_dn, h_s2, dn_sc_b,      cudaMemcpyHostToDevice, s) != cudaSuccess)
        return K31_ARQ_E_CUDA;
    return K31_ARQ_OK;
}

static int arq_upload_expert_slot_half(arq_runtime* rt, int h, int layer, int expert, int32_t es,
                                       int stage_slot, int want_k2, cudaStream_t s, size_t* out_bytes) {
    uint32_t *d_gu = 0, *d_dn = 0;
    __half *d_gus = 0, *d_dns = 0;
    int32_t u1_base = -1;
    int rc = arq_resolve_slot_dst(rt, h, es, want_k2, &d_gu, &d_gus, &d_dn, &d_dns, &u1_base);
    if (rc != K31_ARQ_OK) return rc;
    rc = arq_stage_expert_slot_half(rt, h, layer, expert, stage_slot, want_k2, out_bytes);
    if (rc != K31_ARQ_OK) return rc;
    return arq_enqueue_expert_slot_half_h2d_dst(rt, h, d_gu, d_gus, d_dn, d_dns, u1_base, stage_slot, want_k2, s);
}

static int arq_upload_expert_slot(arq_runtime* rt, int layer, int expert, int32_t es,
                                  int stage_idx, int want_k2, cudaStream_t s, size_t* out_bytes) {
    if (!rt || !rt->h_stage) return K31_ARQ_E_ARG;
    size_t sum_b = 0;
    for (int h = 0; h < rt->n_halves; h++) {
        size_t hb = 0;
        const int stg_slot = stage_idx * rt->n_halves + h;
        int rc = arq_upload_expert_slot_half(rt, h, layer, expert, es, stg_slot, want_k2, s, &hb);
        if (rc != K31_ARQ_OK) return rc;
        sum_b += hb;
    }
    if (out_bytes) *out_bytes = sum_b;
    return K31_ARQ_OK;
}

struct arq_io_slice_task {
    int     sort_fd;
    int64_t sort_off;
    int     job_i;
    int     h;
    int     layer;
    int     expert;
    int     want_k2;
    int     stg_slot;
    size_t  bytes_read;
    int     rc;
};

struct arq_io_pool {
    arq_runtime* rt;
    int n_helpers;
    pthread_t th[15];
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    int stop;
    int gen;
    int active;
    std::atomic<size_t> next_idx{0};
    std::vector<arq_io_slice_task> tasks;
};

static void arq_io_run_tasks(arq_io_pool* P) {
    const size_t nt = P->tasks.size();
    for (;;) {
        const size_t ti = P->next_idx.fetch_add(1, std::memory_order_relaxed);
        if (ti >= nt) break;
        arq_io_slice_task& t = P->tasks[ti];
        t.bytes_read = 0;
        t.rc = arq_stage_expert_slot_half(P->rt, t.h, t.layer, t.expert, t.stg_slot, t.want_k2, &t.bytes_read);
    }
}

static void* arq_io_helper_main(void* arg) {
    arq_io_pool* P = (arq_io_pool*)arg;
    int seen_gen = 0;
    pthread_mutex_lock(&P->mu);
    while (!P->stop) {
        while (!P->stop && P->gen == seen_gen) {
            pthread_cond_wait(&P->cv_go, &P->mu);
        }
        if (P->stop) break;
        seen_gen = P->gen;
        pthread_mutex_unlock(&P->mu);

        arq_io_run_tasks(P);

        pthread_mutex_lock(&P->mu);
        P->active--;
        if (P->active == 0) pthread_cond_signal(&P->cv_done);
    }
    pthread_mutex_unlock(&P->mu);
    return 0;
}

static void arq_io_pool_init(arq_runtime* rt) {
    if (!rt || rt->io_pool) return;
    int nth = 8;
    if (const char* ev = getenv("K31_ARQ_IO_THREADS")) {
        nth = std::max(1, std::min(16, atoi(ev)));
    }
    arq_io_pool* P = new arq_io_pool();
    P->rt = rt;
    P->n_helpers = 0;
    P->stop = 0;
    P->gen = 0;
    P->active = 0;
    pthread_mutex_init(&P->mu, 0);
    pthread_cond_init(&P->cv_go, 0);
    pthread_cond_init(&P->cv_done, 0);
    for (int t = 0; t < nth - 1; t++) {
        if (pthread_create(&P->th[t], 0, arq_io_helper_main, P) == 0) {
            P->n_helpers++;
        } else {
            break;
        }
    }
    rt->io_pool = P;
}

static void arq_io_pool_free(arq_runtime* rt) {
    if (!rt || !rt->io_pool) return;
    arq_io_pool* P = rt->io_pool;
    rt->io_pool = 0;
    if (P->n_helpers > 0) {
        pthread_mutex_lock(&P->mu);
        P->stop = 1;
        pthread_cond_broadcast(&P->cv_go);
        pthread_mutex_unlock(&P->mu);
        for (int t = 0; t < P->n_helpers; t++) pthread_join(P->th[t], 0);
    }
    pthread_mutex_destroy(&P->mu);
    pthread_cond_destroy(&P->cv_go);
    pthread_cond_destroy(&P->cv_done);
    delete P;
}

static void arq_upload_a_jobs_parallel(arq_runtime* rt) {
    const size_t n = rt->a_jobs.size();
    if (n == 0) return;
    arq_io_pool* P = rt->io_pool;
    if (!P || n > (size_t)rt->n_stage_slots) {
        for (size_t i = 0; i < n; i++) {
            arq_async_job& jb = rt->a_jobs[i];
            jb.bytes_read = 0;
            int rc = arq_upload_expert_slot(rt, jb.layer, jb.expert, jb.slot_id, (int)i, jb.is_k2, rt->copy_s, &jb.bytes_read);
            jb.ok = (rc == K31_ARQ_OK) ? 1 : 0;
        }
        return;
    }

    P->tasks.clear();
    P->tasks.reserve(n * (size_t)rt->n_halves);
    for (size_t i = 0; i < n; i++) {
        arq_async_job& jb = rt->a_jobs[i];
        jb.bytes_read = 0;
        jb.ok = 0;
        uint32_t *chk_gu = 0, *chk_dn = 0;
        __half *chk_gus = 0, *chk_dns = 0;
        int32_t chk_u1 = -1;
        if (!rt->h_stage ||
            arq_resolve_slot_dst(rt, 0, jb.slot_id, jb.is_k2, &chk_gu, &chk_gus, &chk_dn, &chk_dns, &chk_u1) != K31_ARQ_OK ||
            jb.layer < 1 || jb.layer >= K31_LAYERS || jb.expert < 0 || jb.expert >= K31_E) {
            continue;
        }
        for (int h = 0; h < rt->n_halves; h++) {
            const arq_d1_store* st = (h == 0) ? &rt->store : &rt->store_h1;
            const arq_proj_loc& loc0 = st->loc[jb.layer][(size_t)jb.expert * 3 + 0];
            const int fid = jb.is_k2 ? loc0.r2_file : loc0.d1_file;
            const int64_t foff = jb.is_k2 ? loc0.r2_off : loc0.d1_off;
            int sfd = (fid >= 0 && (size_t)fid < st->fds_direct.size() && st->fds_direct[(size_t)fid] >= 0)
                    ? st->fds_direct[(size_t)fid]
                    : ((fid >= 0 && (size_t)fid < st->fds.size()) ? st->fds[(size_t)fid] : -1);
            arq_io_slice_task t;
            t.sort_fd = sfd;
            t.sort_off = foff;
            t.job_i = (int)i;
            t.h = h;
            t.layer = jb.layer;
            t.expert = jb.expert;
            t.want_k2 = jb.is_k2;
            t.stg_slot = (int)i * rt->n_halves + h;
            t.bytes_read = 0;
            t.rc = K31_ARQ_E_IO;
            P->tasks.push_back(t);
        }
    }

    std::sort(P->tasks.begin(), P->tasks.end(), [](const arq_io_slice_task& a, const arq_io_slice_task& b) {
        return (a.sort_fd != b.sort_fd) ? (a.sort_fd < b.sort_fd) : (a.sort_off < b.sort_off);
    });

    P->next_idx.store(0, std::memory_order_release);
    if (P->n_helpers > 0 && P->tasks.size() > 1) {
        pthread_mutex_lock(&P->mu);
        P->active = P->n_helpers;
        P->gen++;
        pthread_cond_broadcast(&P->cv_go);
        pthread_mutex_unlock(&P->mu);

        arq_io_run_tasks(P);

        pthread_mutex_lock(&P->mu);
        while (P->active > 0) pthread_cond_wait(&P->cv_done, &P->mu);
        pthread_mutex_unlock(&P->mu);
    } else {
        arq_io_run_tasks(P);
    }

    int half_ok[64][2];
    size_t half_bytes[64][2];
    memset(half_ok, 0, sizeof(half_ok));
    memset(half_bytes, 0, sizeof(half_bytes));
    for (size_t ti = 0; ti < P->tasks.size(); ti++) {
        const arq_io_slice_task& t = P->tasks[ti];
        if (t.job_i >= 0 && t.job_i < 64 && t.h >= 0 && t.h < 2 && t.rc == K31_ARQ_OK) {
            half_ok[t.job_i][t.h] = 1;
            half_bytes[t.job_i][t.h] = t.bytes_read;
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (i >= 64) break;
        arq_async_job& jb = rt->a_jobs[i];
        int ok = half_ok[i][0] && (rt->n_halves < 2 || half_ok[i][1]);
        if (!ok) continue;
        for (int h = 0; h < rt->n_halves; h++) {
            uint32_t *d_gu = 0, *d_dn = 0;
            __half *d_gus = 0, *d_dns = 0;
            int32_t u1_base = -1;
            const int stg_slot = (int)i * rt->n_halves + h;
            if (arq_resolve_slot_dst(rt, h, jb.slot_id, jb.is_k2, &d_gu, &d_gus, &d_dn, &d_dns, &u1_base) != K31_ARQ_OK ||
                arq_enqueue_expert_slot_half_h2d_dst(rt, h, d_gu, d_gus, d_dn, d_dns, u1_base, stg_slot, jb.is_k2, rt->copy_s) != K31_ARQ_OK) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            jb.bytes_read = half_bytes[i][0] + (rt->n_halves == 2 ? half_bytes[i][1] : 0);
            jb.ok = 1;
        }
    }
}

static int arq_patch_rtab_expert(arq_runtime* rt, int L, int e, int32_t es, int want_k2,
                                 int sync_device, cudaStream_t s) {
    const int nb_gu = rt->slice.nbr_gu;   // 3
    const int nb_dn = rt->slice.nbr_dn;   // 28
    const int mult = (es >= 0 && want_k2) ? 2 : 1;
    const int is_fkv = arq_slot_is_fkv(rt, es);
    if (is_fkv && ((L - 1) & 15) != (int)rt->fkv_meta[(size_t)(es - rt->fkv_slot_base)].sub_id) return K31_ARQ_E_ARG;
    const int32_t flag = (es >= 0) ? ((want_k2 ? (int32_t)K31_ARQ_SLOT_K2_FLAG : 0) |
                                      (is_fkv ? (int32_t)K31_ARQ_EXT_FLAG : 0)) : 0;
    const int32_t u1_base  = (es >= 0) ? arq_slot_u1_base(rt, es) : -1;
    const int32_t base_gu0 = (es >= 0) ? (u1_base * 2 * nb_gu) : -1;
    const int32_t base_gu1 = (es >= 0) ? (base_gu0 + nb_gu * mult) : -1;
    const int32_t base_dn  = (es >= 0) ? (u1_base * nb_dn) : -1;

    int32_t* p = rt->h_rtab_patch + (size_t)(rt->patch_ring_pos & 255u) * 34u;
    rt->patch_ring_pos++;
    int32_t* p_w1 = p;
    int32_t* p_w3 = p + nb_gu;
    int32_t* p_w2 = p + 2 * nb_gu;

    for (int c = 0; c < nb_gu; c++) {
        p_w1[c] = (es < 0) ? -1 : ((base_gu0 + c * mult) | flag);
        p_w3[c] = (es < 0) ? -1 : ((base_gu1 + c * mult) | flag);
    }
    for (int c = 0; c < nb_dn; c++) {
        p_w2[c] = (es < 0) ? -1 : ((base_dn + c * mult) | flag);
    }

    for (int h = 0; h < rt->n_halves; h++) {
        arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
        for (int c = 0; c < nb_gu; c++) {
            st->rtab_h[L][0][(size_t)(e * nb_gu + c)] = p_w1[c];
            st->rtab_h[L][1][(size_t)(e * nb_gu + c)] = p_w3[c];
        }
        for (int c = 0; c < nb_dn; c++) {
            st->rtab_h[L][2][(size_t)(e * nb_dn + c)] = p_w2[c];
        }
        if (sync_device && st->d_rtab[L][0]) {
            if (cudaMemcpyAsync(st->d_rtab[L][0] + (size_t)e * nb_gu, p_w1, (size_t)nb_gu * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_rtab[L][1] + (size_t)e * nb_gu, p_w3, (size_t)nb_gu * 4, cudaMemcpyHostToDevice, s) != cudaSuccess ||
                cudaMemcpyAsync(st->d_rtab[L][2] + (size_t)e * nb_dn, p_w2, (size_t)nb_dn * 4, cudaMemcpyHostToDevice, s) != cudaSuccess)
                return K31_ARQ_E_CUDA;
        }
    }
    return K31_ARQ_OK;
}

static int arq_get_min_age(const arq_runtime* rt) {
    const char* s = getenv("K31_ARQ_MIN_AGE");
    if (s && *s) return atoi(s) > 0 ? atoi(s) : 0;
    return (rt->resident_cap_exp >= 32) ? 8 : 0;
}

static float arq_get_evict_ratio(const arq_runtime* rt) {
    const char* s = getenv("K31_ARQ_EVICT_RATIO");
    if (s && *s) return (float)atof(s);
    return (rt->resident_cap_exp >= 32) ? 1.35f : 1.0f;
}

static float arq_get_admit_score(const arq_runtime* rt) {
    const char* s = getenv("K31_ARQ_ADMIT_SCORE");
    if (s && *s) return (float)atof(s);
    return (rt->resident_cap_exp >= 32) ? 1.90f : 0.0f;
}

static int32_t arq_pick_tier_victim(const arq_runtime* rt, const std::vector<int32_t>& dyn_slots, int min_age) {
    int32_t best = -1;
    for (size_t i = 0; i < dyn_slots.size(); i++) {
        const int32_t sl = dyn_slots[i];
        const arq_exp_slot& ent = rt->eslots[(size_t)sl];
        if (!ent.used || ent.pinned) continue;
        const size_t ek = (size_t)ent.layer * K31_E + (size_t)ent.expert;
        if (ek < rt->exp_upg_inflight.size() && rt->exp_upg_inflight[ek]) continue;
        if (min_age > 0 && rt->stat_steps >= ent.promoted_step &&
            (rt->stat_steps - ent.promoted_step) < (uint64_t)min_age) continue;
        if (best < 0 || ent.priority < rt->eslots[(size_t)best].priority ||
            (ent.priority == rt->eslots[(size_t)best].priority && ent.last_step < rt->eslots[(size_t)best].last_step)) {
            best = sl;
        }
    }
    return best;
}

static void arq_write_live_snapshot(const arq_runtime* rt) {
    if (!rt || rt->rank != 0 || rt->live_state_path.empty()) return;
    struct __attribute__((packed)) {
        char     magic[8];
        uint32_t base_bits;
        uint32_t is_234;
        uint32_t n_total;
        uint32_t n_r2;
        uint32_t cap_r2;
        uint32_t n_r1;
        uint32_t cap_r1;
        uint32_t _pad;
        uint64_t step;
        uint64_t hits_r2;
        uint64_t hits_r1;
        uint64_t hits_base;
        uint64_t promotes;
        uint64_t upgrades;
        uint64_t demotes;
        uint64_t evictions;
        uint8_t  bits[K31_LAYERS * K31_E];
    } snap;
    memset(&snap, 0, sizeof(snap));
    memcpy(snap.magic, "ARQLIVE1", 8);
    const bool x1_mode = (rt->model && rt->model->s8 && rt->model->s8->is_x1_mode);
    snap.base_bits = x1_mode ? 1u : (uint32_t)rt->base_bits;
    snap.is_234    = (uint32_t)rt->is_234;
    snap.n_total   = (uint32_t)rt->n_total_elig_exp;
    snap.cap_r2    = (uint32_t)(rt->resident_cap_r2 + (rt->fkv_on ? rt->fkv_res_cap_r2 : 0));
    snap.cap_r1    = (uint32_t)(rt->resident_cap_r1 + (rt->fkv_on ? rt->fkv_res_cap_r1 : 0));
    snap._pad      = ((uint32_t)(rt->world & 0xFF) << 24) | ((uint32_t)rt->n_vram_exp & 0x00FFFFFFu);
    snap.step      = rt->stat_steps;
    snap.hits_r2   = rt->stat_hits_r2;
    snap.hits_r1   = rt->stat_hits_r1;
    snap.hits_base = rt->stat_hits_base;
    snap.promotes  = rt->stat_promotes;
    snap.upgrades  = rt->stat_upgrades_r2;
    snap.demotes   = rt->stat_demotes_r1;
    snap.evictions = rt->stat_evictions;
    uint32_t nr2 = 0, nr1 = 0, nunavail = 0, ntp2_4 = 0, ntp2_3 = 0;
    const uint8_t bb = (uint8_t)rt->base_bits;
    for (size_t k = 0; k < (size_t)K31_LAYERS * K31_E; k++) {
        const uint8_t r = (k < rt->exp_resident.size()) ? rt->exp_resident[k] : 0;
        const bool is_tp2 = (k >= K31_E && k < rt->exp_slot.size() && rt->exp_slot[k] == -4 && r > 0);
        if (r == 2) {
            snap.bits[k] = is_tp2 ? (uint8_t)(4u | 0x10u) : 4u;
            nr2++;
            if (is_tp2) ntp2_4++;
        } else if (r == 1) {
            const uint8_t b3 = (uint8_t)(bb + 1);
            snap.bits[k] = is_tp2 ? (uint8_t)(b3 | 0x10u) : b3;
            nr1++;
            if (is_tp2) ntp2_3++;
        } else if (x1_mode && k >= K31_E) {
            const int L = (int)(k / K31_E), e = (int)(k % K31_E);
            if (s8_tier_is_x2_resident(rt->model->s8, L, e)) snap.bits[k] = 2;
            else if (s8_tier_is_x1_unavailable(rt->model->s8, L, e)) { snap.bits[k] = 0; nunavail++; }
            else snap.bits[k] = 1;
        } else {
            snap.bits[k] = bb;
        }
    }
    if (x1_mode) {
        int nx2 = 0, cap2 = 0;
        uint64_t x1_h1 = 0, x2_pr = 0;
        s8_tier_x2_counts(rt->model->s8, &nx2, &cap2, &x1_h1, &x2_pr);
        int ext_r2 = 0, ext_r1 = 0;
        s8_tier_2pass_ext_arq_caps(rt->model->s8, &ext_r2, &ext_r1);
        if (ext_r2 > 0) snap.cap_r2 += (uint32_t)ext_r2;
        if (ext_r1 > 0) snap.cap_r1 += (uint32_t)ext_r1;
        if (nunavail > 0) {
            const uint32_t nv = (rt->n_vram_exp > (int)nunavail) ? (uint32_t)(rt->n_vram_exp - (int)nunavail) : 0u;
            snap._pad = ((uint32_t)(rt->world & 0xFF) << 24) | (nv & 0x00FFFFFFu);
        }
        uint32_t nx2_u = (uint32_t)nx2, cap2_u = (uint32_t)cap2;
        uint64_t h1_tot = rt->stat_hits_1b ? rt->stat_hits_1b : x1_h1;
        memcpy(snap.bits + 16, "X1POOL01", 8);
        memcpy(snap.bits + 24, &nx2_u, 4);
        memcpy(snap.bits + 28, &cap2_u, 4);
        memcpy(snap.bits + 32, &h1_tot, 8);
        memcpy(snap.bits + 40, &x2_pr, 8);
        memcpy(snap.bits + 48, "TP2PRM01", 8);
        memcpy(snap.bits + 56, &ntp2_4, 4);
        memcpy(snap.bits + 60, &ntp2_3, 4);
    }
    if (nr2 > snap.cap_r2) snap.cap_r2 = nr2;
    if (nr1 > snap.cap_r1) snap.cap_r1 = nr1;
    snap.n_r2 = nr2;
    snap.n_r1 = nr1;
    const std::string tmp = rt->live_state_path + ".tmp";
    int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    const uint8_t* p = (const uint8_t*)&snap;
    size_t rem = sizeof(snap);
    while (rem > 0) {
        ssize_t w = write(fd, p, rem);
        if (w <= 0) { close(fd); unlink(tmp.c_str()); return; }
        p += (size_t)w;
        rem -= (size_t)w;
    }
    close(fd);
    if (rename(tmp.c_str(), rt->live_state_path.c_str()) != 0) unlink(tmp.c_str());
}

static void* arq_mode_a_bg_worker(void* arg) {
    arq_runtime* rt = (arq_runtime*)arg;
    cudaSetDevice(rt->cuda_dev);
    pthread_mutex_lock(&rt->bg_mu);
    while (!rt->bg_stop) {
        while (!rt->bg_stop && (!rt->a_bg_busy || rt->a_bg_done)) {
            pthread_cond_wait(&rt->bg_cv, &rt->bg_mu);
        }
        if (rt->bg_stop) break;
        const size_t njobs = rt->a_jobs.size();
        pthread_mutex_unlock(&rt->bg_mu);

        const double t0 = arq_mono_ms();
        arq_upload_a_jobs_parallel(rt);
        cudaEventRecord(rt->a_upload_ev, rt->copy_s);
        const double dt_ms = arq_mono_ms() - t0;

        pthread_mutex_lock(&rt->bg_mu);
        if (njobs >= 2 && dt_ms > 0.05) {
            const double per_exp = std::max(0.15, std::min(12.0, dt_ms / (double)njobs));
            rt->ema_io_exp_ms = 0.80 * rt->ema_io_exp_ms + 0.20 * per_exp;
        }
        rt->a_bg_done = 1;
        pthread_cond_broadcast(&rt->bg_cv);
    }
    pthread_mutex_unlock(&rt->bg_mu);
    return 0;
}

// ---- Mode B background double-buffered streaming worker -----------------------------------------

static int arq_bg_stage_layer(arq_runtime* rt, int target_L) {
    int bank = 0;
    if (arq_stream_ring_begin_layer(&rt->ring, target_L, &bank) != K31_ARQ_OK) return K31_ARQ_E_ARG;
    // Wait until compute_s finishes using this bank before overwriting its device pool slots
    if (cudaStreamWaitEvent(rt->copy_s, rt->bg_done_ev[bank], 0) != cudaSuccess) return K31_ARQ_E_CUDA;

    // Reset host rtab for target_L
    for (int j = 0; j < 3; j++) {
        std::fill(rt->slice.rtab_h[target_L][j].begin(), rt->slice.rtab_h[target_L][j].end(), -1);
        if (rt->n_halves == 2) std::fill(rt->slice_h1.rtab_h[target_L][j].begin(), rt->slice_h1.rtab_h[target_L][j].end(), -1);
    }

    const std::vector<int32_t>& exps = rt->layer_experts[target_L];
    for (size_t ei = 0; ei < exps.size(); ei++) {
        const int e = exps[ei];
        // Need 6 GU slots (3 pairs) and 28 DN slots per full expert
        if (rt->ring.bank_used_gu[bank] + 2 * K31_ARQ_GU_BLOCKS_SLICE > rt->ring.cap_gu_per_bank ||
            rt->ring.bank_used_dn[bank] + K31_ARQ_DN_BLOCKS_SLICE > rt->ring.cap_dn_per_bank) {
            break;
        }
        for (int c = 0; c < K31_ARQ_GU_BLOCKS_SLICE; c++) {
            int32_t s0 = -1, s1 = -1;
            if (arq_stream_ring_alloc(&rt->ring, bank, 0, &s0, &s1) != K31_ARQ_OK) return K31_ARQ_E_CAP;
            arq_unit_key u = {target_L, e, 0, c};
            int rc = arq_upload_unit(rt, u, s0, s1, rt->copy_s);
            if (rc != K31_ARQ_OK) return rc;
            const int idx = e * rt->slice.nbr_gu + c;
            rt->slice.rtab_h[target_L][0][(size_t)idx] = s0;
            rt->slice.rtab_h[target_L][1][(size_t)idx] = s1;
            if (rt->n_halves == 2) {
                rt->slice_h1.rtab_h[target_L][0][(size_t)idx] = s0;
                rt->slice_h1.rtab_h[target_L][1][(size_t)idx] = s1;
            }
        }
        for (int c = 0; c < K31_ARQ_DN_BLOCKS_SLICE; c++) {
            int32_t s0 = -1, s1 = -1;
            if (arq_stream_ring_alloc(&rt->ring, bank, 1, &s0, &s1) != K31_ARQ_OK) return K31_ARQ_E_CAP;
            arq_unit_key u = {target_L, e, 1, c};
            int rc = arq_upload_unit(rt, u, s0, s1, rt->copy_s);
            if (rc != K31_ARQ_OK) return rc;
            const int idx = e * rt->slice.nbr_dn + c;
            rt->slice.rtab_h[target_L][2][(size_t)idx] = s0;
            if (rt->n_halves == 2) rt->slice_h1.rtab_h[target_L][2][(size_t)idx] = s0;
        }
    }
    if (cudaEventRecord(rt->bg_ready_ev[bank], rt->copy_s) != cudaSuccess) return K31_ARQ_E_CUDA;
    return K31_ARQ_OK;
}

static void* arq_bg_worker(void* arg) {
    arq_runtime* rt = (arq_runtime*)arg;
    pthread_mutex_lock(&rt->bg_mu);
    while (!rt->bg_stop) {
        while (!rt->bg_stop && rt->bg_req_layer < 1) {
            pthread_cond_wait(&rt->bg_cv, &rt->bg_mu);
        }
        if (rt->bg_stop) break;
        const int target_L = rt->bg_req_layer;
        rt->bg_req_layer = -1;
        const int bank = target_L & 1;
        rt->bg_bank_ready[bank] = -1;
        rt->bg_bank_err[bank] = 0;
        pthread_mutex_unlock(&rt->bg_mu);

        int rc = arq_bg_stage_layer(rt, target_L);

        pthread_mutex_lock(&rt->bg_mu);
        if (rc == K31_ARQ_OK) rt->bg_bank_ready[bank] = target_L;
        else rt->bg_bank_err[bank] = rc;
        pthread_cond_broadcast(&rt->bg_cv);
    }
    pthread_mutex_unlock(&rt->bg_mu);
    return 0;
}

static int arq_next_enabled_layer(const arq_runtime* rt, int cur_L) {
    for (int L = cur_L + 1; L < K31_LAYERS; L++) if (rt->layer_mask[L]) return L;
    for (int L = 1; L <= cur_L; L++) if (rt->layer_mask[L]) return L;
    return -1;
}

// ---- Engine Lifecycle Hooks ---------------------------------------------------------------------

struct arq_softpin_state {
    int enabled;
    int n_init;
    int n_hard;
    uint64_t init_evicted;
    std::vector<float> w_hit;           // [K31_LAYERS * K31_E]
    std::vector<float> kl_w;            // [K31_LAYERS * K31_E] normalized true KL importance from K31_ARQ_KL_FILE
    std::vector<uint8_t> slot_from_init;// [cap_exp] 1 = initial soft-pinned resident
};

static std::mutex g_arq_sp_mu;
static std::unordered_map<const arq_runtime*, arq_softpin_state*> g_arq_sp;

static arq_softpin_state* arq_sp_get(const arq_runtime* rt) {
    std::lock_guard<std::mutex> lk(g_arq_sp_mu);
    std::unordered_map<const arq_runtime*, arq_softpin_state*>::const_iterator it = g_arq_sp.find(rt);
    return (it != g_arq_sp.end()) ? it->second : 0;
}

static void arq_sp_set(const arq_runtime* rt, arq_softpin_state* sp) {
    std::lock_guard<std::mutex> lk(g_arq_sp_mu);
    std::unordered_map<const arq_runtime*, arq_softpin_state*>::iterator it = g_arq_sp.find(rt);
    if (it != g_arq_sp.end()) {
        delete it->second;
        it->second = sp;
    } else if (sp) {
        g_arq_sp[rt] = sp;
    }
}

static void arq_sp_erase(const arq_runtime* rt) {
    std::lock_guard<std::mutex> lk(g_arq_sp_mu);
    std::unordered_map<const arq_runtime*, arq_softpin_state*>::iterator it = g_arq_sp.find(rt);
    if (it != g_arq_sp.end()) {
        delete it->second;
        g_arq_sp.erase(it);
    }
}

static int arq_load_softpin_file(const char* path, std::vector<float>* out_whit,
                                 std::vector<float>* out_rank, std::vector<float>* out_seed) {
    if (!path || !*path) return -1;
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    struct {
        char magic[8];
        uint32_t nl;
        uint32_t ne;
    } hdr;
    const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
    out_whit->resize(nm);
    out_rank->resize(nm);
    out_seed->resize(nm);
    const bool ok = fread(&hdr, 1, sizeof hdr, f) == sizeof hdr &&
                    memcmp(hdr.magic, "ARQSP001", 8) == 0 &&
                    hdr.nl == (uint32_t)K31_LAYERS &&
                    hdr.ne == (uint32_t)K31_E &&
                    fread(out_whit->data(), sizeof(float), nm, f) == nm &&
                    fread(out_rank->data(), sizeof(float), nm, f) == nm &&
                    fread(out_seed->data(), sizeof(float), nm, f) == nm &&
                    fgetc(f) == EOF;
    fclose(f);
    return ok ? 0 : -1;
}

static int arq_cand_cmp_desc(const arq_cand& a, const arq_cand& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
}

int arq_needs_xlive(const k31_model* m) {
    return (m && m->arq && m->arq->mode == K31_ARQ_MODE_CACHE) ? 1 : 0;
}

int arq_is_stream_mode(const k31_model* m) {
    return (m && m->arq && m->arq->mode == K31_ARQ_MODE_STREAM) ? 1 : 0;
}

int arq_model_init(k31_model* m, int rank) {
    if (!m) return -1;
    m->arq = 0;
    const char* dir = getenv("K31_ARQ_DIR");
    if (!dir || !*dir) return 0; // ARQ disabled: zero overhead

    int mode = K31_ARQ_MODE_STATIC;
    const char* mstr = getenv("K31_ARQ_MODE");
    if (mstr && *mstr) {
        if (!strcmp(mstr, "static")) mode = K31_ARQ_MODE_STATIC;
        else if (!strcmp(mstr, "cache")) mode = K31_ARQ_MODE_CACHE;
        else if (!strcmp(mstr, "stream")) mode = K31_ARQ_MODE_STREAM;
        else { fprintf(stderr, "[rank %d] arq: unknown K31_ARQ_MODE=%s\n", rank, mstr); return -1; }
    }

    int rc = K31_ARQ_RC_TRELLIS;
    const char* cstr = getenv("K31_ARQ_CODEC");
    if (cstr && *cstr) {
        if (!strcmp(cstr, "trellis")) rc = K31_ARQ_RC_TRELLIS;
        else if (!strcmp(cstr, "sign")) rc = K31_ARQ_RC_SIGN;
        else if (!strcmp(cstr, "r2") || !strcmp(cstr, "trellis_r2")) rc = K31_ARQ_RC_TRELLIS_R2;
        else if (!strcmp(cstr, "pair_tcq") || !strcmp(cstr, "ptcq")) rc = K31_ARQ_RC_PAIR_TCQ;
        else { fprintf(stderr, "[rank %d] arq: unknown K31_ARQ_CODEC=%s\n", rank, cstr); return -1; }
    }

    int gn = 128; // P1 optimal default (98.05% iso / 89.11% corr, 0.001 bpw)
    const char* gstr = getenv("K31_ARQ_GN");
    if (gstr && *gstr) {
        gn = atoi(gstr);
        if (gn != 128 && gn != 16 && gn != 1) {
            fprintf(stderr, "[rank %d] arq: invalid K31_ARQ_GN=%s (want 128|16|1)\n", rank, gstr);
            return -1;
        }
    }

    arq_runtime* rt = new arq_runtime();
    rt->model = m;
    rt->mode = mode;
    rt->rank = rank;
    rt->world = (m->world == 4) ? 4 : 8;
    rt->n_halves = (m->world == 4) ? 2 : 1;
    rt->slices[0] = (m->world == 4) ? (2 * rank) : rank;
    rt->slices[1] = (m->world == 4) ? (2 * rank + 1) : -1;
    rt->n_stage_slots = 1;
    rt->n_vram_exp = 0;
    rt->cuda_dev = 0;
    cudaGetDevice(&rt->cuda_dev);
    rt->base_bits = 2;
    rt->is_234 = 0;
    const char* as_s = getenv("K31_ARQ_ASYNC");
    rt->async_mode = (as_s && *as_s) ? (atoi(as_s) != 0) : 1;
    rt->slot_mult = (rc == K31_ARQ_RC_TRELLIS_R2) ? 2 : 1;
    rt->cap_u1 = 0;
    rt->cap_r2 = rt->resident_cap_r2 = rt->n_active_r2 = 0;
    rt->cap_r1 = rt->resident_cap_r1 = rt->n_active_r1 = 0;
    rt->cap_exp = 0;
    rt->resident_cap_exp = 0;
    rt->n_active_exp = 0;
    rt->promote_per_step = getenv("K31_ARQ_PROMOTE_PER_STEP") ? atoi(getenv("K31_ARQ_PROMOTE_PER_STEP")) : 0;
    rt->max_promote_per_step = getenv("K31_ARQ_MAX_PROMOTE_PER_STEP") ? atoi(getenv("K31_ARQ_MAX_PROMOTE_PER_STEP")) : 0;
    rt->cur_dyn_promote = 0;
    const char* dp_s = getenv("K31_ARQ_DYN_PROMOTE");
    rt->dyn_promote_on = (dp_s && *dp_s) ? (atoi(dp_s) != 0) : 1;
    rt->cur_kv_pos = 0;
    rt->last_step_ts_ms = 0.0;
    rt->ema_step_ms = (rt->world == 4) ? 44.0 : 34.0;
    rt->ema_io_exp_ms = (rt->world == 4) ? 1.25 : 0.60;
    rt->admit_min_hits = getenv("K31_ARQ_ADMIT_HITS") ? atoi(getenv("K31_ARQ_ADMIT_HITS")) : 2;
    if (rt->admit_min_hits < 1) rt->admit_min_hits = 1;
    rt->n_total_elig_exp = 0;
    rt->h_stage = 0; rt->h_stage_bytes = 0; rt->exp_stage_bytes = 0;
    rt->h_io_raw = 0; rt->h_io_slot_stride = 0; rt->io_pool = 0;
    rt->h_rtab_patch = 0; rt->patch_ring_pos = 0; rt->copy_s = 0;
    rt->bg_started = 0; rt->bg_stop = 0; rt->bg_req_layer = -1;
    rt->a_bg_busy = 0; rt->a_bg_done = 0; rt->a_upload_ev = 0;
    rt->bg_bank_ready[0] = rt->bg_bank_ready[1] = -1;
    rt->bg_bank_err[0] = rt->bg_bank_err[1] = 0;
    rt->bg_ready_ev[0] = rt->bg_ready_ev[1] = 0;
    rt->bg_done_ev[0] = rt->bg_done_ev[1] = 0;
    rt->stat_steps = rt->stat_hits = rt->stat_hits_r2 = rt->stat_hits_r1 = rt->stat_hits_base = rt->stat_hits_1b = 0;
    rt->stat_pin_hits = rt->stat_dyn_hits = rt->stat_misses = 0;
    rt->stat_promotes = rt->stat_upgrades_r2 = rt->stat_demotes_r1 = rt->stat_evictions = rt->stat_pf_waves = rt->stat_bytes_read = 0;
    rt->stat_ev_0h = rt->stat_ev_1h = rt->stat_ev_2_4h = rt->stat_ev_5ph = 0;
    rt->stat_ev_sum_sh = rt->stat_ev_sum_rh = rt->stat_ev_sum_life = 0;
    rt->stat_ev_in_sc_sum = rt->stat_ev_vic_sc_sum = 0.0;
    rt->log_every = getenv("K31_ARQ_LOG_EVERY") ? atoi(getenv("K31_ARQ_LOG_EVERY")) : 100;
    rt->fkv_on = 0;
    rt->fkv_pool_np = 0;
    rt->fkv_page_bytes = 0;
    rt->fkv_cap_u1_sub = 0;
    rt->fkv_slot_base = rt->fkv_slot_end = 0;
    rt->fkv_tot_slots = 0;
    rt->fkv_usable_r2 = rt->fkv_usable_r1 = 0;
    rt->fkv_res_cap_r2 = rt->fkv_res_cap_r1 = 0;
    rt->fkv_active_r2 = rt->fkv_active_r1 = 0;
    rt->stat_fkv_reclaims = rt->stat_fkv_d2d_migs = 0;
    rt->fkv_d_gu_d1s = rt->fkv_d_dn_d1s = 0;
    memset(rt->fkv_mla_ptrs, 0, sizeof(rt->fkv_mla_ptrs));
    for (int s = 0; s < 16; s++) {
        rt->fkv_sub[s].d_gu_d1 = rt->fkv_sub[s].d_dn_d1 = 0;
        rt->fkv_sub[s].d_gu_d1s = rt->fkv_sub[s].d_dn_d1s = 0;
        rt->fkv_sub[s].cap_r2 = rt->fkv_sub[s].cap_r1 = 0;
        rt->fkv_sub[s].usable_r2 = rt->fkv_sub[s].usable_r1 = 0;
        rt->fkv_sub[s].res_cap_r2 = rt->fkv_sub[s].res_cap_r1 = 0;
        rt->fkv_sub[s].active_r2 = rt->fkv_sub[s].active_r1 = 0;
    }
    if (rank == 0) {
        const char* lf = getenv("K31_ARQ_LIVE_FILE");
        if (lf && *lf) {
            if (strcmp(lf, "0") != 0) rt->live_state_path = lf;
        } else if (access("/log", W_OK) == 0) {
            rt->live_state_path = "/log/arq_bits.bin";
        }
    }
    pthread_mutex_init(&rt->bg_mu, 0);
    pthread_cond_init(&rt->bg_cv, 0);

    if (arq_parse_layer_mask(getenv("K31_ARQ_LAYERS"), rt->layer_mask) != 0) {
        fprintf(stderr, "[rank %d] arq: bad K31_ARQ_LAYERS\n", rank);
        delete rt; return -1;
    }
    int n_elig = 0, n_k2 = 0, n_k3 = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        const int LK = m->L[L].moe ? m->L[L].moe_dev.K : 0;
        const int mfmt = m->L[L].moe ? m->L[L].moe_dev.fmt : -1;
        const int ok_k3 = (LK == 3 && gn == 128 && (rc == K31_ARQ_RC_TRELLIS || rc == K31_ARQ_RC_TRELLIS_R2 || rc == K31_ARQ_RC_PAIR_TCQ));
        if (!m->L[L].moe || (mfmt != 0 && mfmt != K31_MOE_FMT_MIX_1B_EXL3) || !(LK == 2 || ok_k3)) {
            rt->layer_mask[L] = 0; // attach ARQ to eligible K=2/K=3 EXL3 or MIX_1B_EXL3 MoE layers
        } else {
            n_elig++;
            if (LK == 2) n_k2++; else n_k3++;
            rt->n_total_elig_exp += m->L[L].moe_dev.n_experts;
            if (m->s8 && m->s8->layers[L]) {
                const s8_layer_tier* tl = m->s8->layers[L];
                rt->n_vram_exp += (tl->n_mx4 + tl->n_warm + tl->n_ring);
            } else {
                rt->n_vram_exp += m->L[L].moe_dev.n_experts;
            }
        }
    }
    if (n_elig == 0) {
        fprintf(stderr, "[rank %d] arq: no eligible K=2/K=3 EXL3 MoE layers found (K31_ARQ_DIR=%s)\n", rank, dir);
        delete rt; return -1;
    }
    rt->base_bits = (n_k2 > 0) ? 2 : 3;

    if (arq_d1_store_open(&rt->store, dir, rt->slices[0], rc, gn) != K31_ARQ_OK) {
        fprintf(stderr, "[rank %d] arq: failed to open D1 store (slice %d) at %s\n", rank, rt->slices[0], dir);
        delete rt; return -1;
    }
    if (rt->n_halves == 2) {
        if (arq_d1_store_open(&rt->store_h1, dir, rt->slices[1], rc, gn) != K31_ARQ_OK) {
            fprintf(stderr, "[rank %d] arq: failed to open half-1 D1 store (slice %d) at %s\n", rank, rt->slices[1], dir);
            arq_d1_store_close(&rt->store);
            delete rt; return -1;
        }
    }

    auto exp_elig_for_arq = [&](int L, int e) -> int {
        if (m->s8 && m->s8->total_cold_experts > 0 && !s8_tier_is_pool_a(m->s8, L, e)) return 0;
        return 1;
    };
    auto has_r1_both = [&](int L, int e) -> int {
        if (!exp_elig_for_arq(L, e)) return 0;
        if (!arq_d1_store_has_expert(&rt->store, L, e)) return 0;
        if (rt->n_halves == 2 && !arq_d1_store_has_expert(&rt->store_h1, L, e)) return 0;
        return 1;
    };
    auto has_r2_both = [&](int L, int e) -> int {
        if (!exp_elig_for_arq(L, e)) return 0;
        if (!arq_d1_store_has_r2(&rt->store, L, e)) return 0;
        if (rt->n_halves == 2 && !arq_d1_store_has_r2(&rt->store_h1, L, e)) return 0;
        return 1;
    };

    int has_any_r1 = 0, has_any_r2 = 0;
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        const int LK = m->L[L].moe ? m->L[L].moe_dev.K : 3;
        for (int e = 0; e < K31_E; e++) {
            if (has_r1_both(L, e)) has_any_r1 = 1;
            if (rc == K31_ARQ_RC_TRELLIS_R2 && LK == 2 && has_r2_both(L, e)) has_any_r2 = 1;
        }
    }
    rt->is_234 = (rt->base_bits == 2 && has_any_r1 && has_any_r2) ? 1 : 0;
    if (rt->promote_per_step <= 0) {
        if (rt->world == 4 && m->s8 && m->s8->is_x1_mode) rt->promote_per_step = 28;
        else if (rt->world == 8) rt->promote_per_step = rt->is_234 ? 12 : 8;
        else rt->promote_per_step = rt->is_234 ? 8 : 4;
    }
    if (rt->max_promote_per_step <= 0) {
        if (!rt->dyn_promote_on) {
            rt->max_promote_per_step = rt->promote_per_step;
        } else if (rt->world == 4 && m->s8 && m->s8->is_x1_mode) {
            rt->max_promote_per_step = std::max(rt->promote_per_step, 36);
        } else if (rt->world == 8) {
            rt->max_promote_per_step = std::max(rt->promote_per_step, rt->is_234 ? 32 : 20);
        } else {
            rt->max_promote_per_step = std::max(rt->promote_per_step, 2 * rt->promote_per_step);
        }
    }
    if (rt->max_promote_per_step < rt->promote_per_step) rt->max_promote_per_step = rt->promote_per_step;
    if (rt->max_promote_per_step > 64) rt->max_promote_per_step = 64;
    rt->cur_dyn_promote = rt->promote_per_step;

    // Load optional plan file (skipped in Mode A CACHE when K31_ARQ_SOFTPIN_FILE is enabled)
    std::vector<arq_unit_key> plan_units;
    const char* plan_path = getenv("K31_ARQ_PLAN");
    const char* sp_path = getenv("K31_ARQ_SOFTPIN_FILE");
    if (plan_path && *plan_path && !(mode == K31_ARQ_MODE_CACHE && sp_path && *sp_path)) {
        if (arq_load_plan_file(plan_path, &rt->store, &plan_units) != K31_ARQ_OK) {
            arq_d1_store_close(&rt->store);
            if (rt->n_halves == 2) arq_d1_store_close(&rt->store_h1);
            delete rt; return -1;
        }
    }

    // Populate per-layer ordered expert list (plan order first, then remaining indexed experts)
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        std::unordered_set<int> seen;
        for (size_t i = 0; i < plan_units.size(); i++) {
            if (plan_units[i].layer == L && exp_elig_for_arq(L, plan_units[i].expert) && seen.insert(plan_units[i].expert).second)
                rt->layer_experts[L].push_back(plan_units[i].expert);
        }
        for (int e = 0; e < K31_E; e++) {
            if ((has_r1_both(L, e) ||
                 (rc == K31_ARQ_RC_TRELLIS_R2 && has_r2_both(L, e))) && seen.insert(e).second)
                rt->layer_experts[L].push_back(e);
        }
    }

    // Determine GU / DN slot capacities in 1-bit unit-slots (zero internal fragmentation for 2/3/4-bit buddy pairs!)
    const size_t gu_slot_b = (size_t)arq_gu_slot_words(rc) * 4 + (size_t)arq_scale_stride_h(K31_ARQ_GU_KGROUPS, gn) * 2;
    const size_t dn_slot_b = (size_t)arq_dn_slot_words(rc) * 4 + (size_t)arq_scale_stride_h(K31_ARQ_DN_KGROUPS, gn) * 2;
    const size_t unit1_bytes = 6 * gu_slot_b + 28 * dn_slot_b;
    const size_t unit1_rank_bytes = (size_t)rt->n_halves * unit1_bytes;
    const size_t max_exp_bytes = (size_t)rt->slot_mult * unit1_bytes;
    int budget_mb = getenv("K31_ARQ_BUDGET_MB") ? atoi(getenv("K31_ARQ_BUDGET_MB")) : 0;

    int r2_share_pct = rt->is_234 ? 60 : (has_any_r2 ? 100 : 0);
    if (const char* r2p_s = getenv("K31_ARQ_R2_SHARE_PCT")) {
        if (*r2p_s) {
            r2_share_pct = std::max(0, std::min(100, atoi(r2p_s)));
            if (!has_any_r2) r2_share_pct = 0;
            else if (!has_any_r1) r2_share_pct = 100;
        }
    }
    int dedup_arq_bonus_mb = 0;
    if (mode == K31_ARQ_MODE_CACHE && m->s8 && m->s8->is_x1_mode && m->s8->dedup_saved_bytes >= (512ULL << 20)) {
        const int saved_mb = (int)(m->s8->dedup_saved_bytes >> 20);
        const int def_bonus = std::max(0, std::min(780, saved_mb - 580));
        dedup_arq_bonus_mb = getenv("K31_ARQ_DEDUP_BONUS_MB") ? std::max(0, atoi(getenv("K31_ARQ_DEDUP_BONUS_MB"))) : def_bonus;
        if (dedup_arq_bonus_mb > 0 && rt->is_234 && has_any_r1 && has_any_r2) {
            const int dedup_r2_pct = getenv("K31_ARQ_DEDUP_R2_SHARE_PCT")
                ? std::max(0, std::min(100, atoi(getenv("K31_ARQ_DEDUP_R2_SHARE_PCT"))))
                : 48;
            r2_share_pct = dedup_r2_pct;
        }
    }

    int cap_gu = 0, cap_dn = 0;
    if (mode == K31_ARQ_MODE_STREAM) {
        if (budget_mb <= 0) budget_mb = 512 * rt->n_halves;
        int max_e_per_bank = (int)(((size_t)budget_mb * 1024 * 1024) / (2 * (size_t)rt->n_halves * max_exp_bytes));
        if (max_e_per_bank < 1) max_e_per_bank = 1;
        if (max_e_per_bank > K31_E) max_e_per_bank = K31_E;
        rt->cap_u1 = 2 * max_e_per_bank * rt->slot_mult;
        cap_gu = rt->cap_u1 * (2 * K31_ARQ_GU_BLOCKS_SLICE);
        cap_dn = rt->cap_u1 * K31_ARQ_DN_BLOCKS_SLICE;
    } else if (mode == K31_ARQ_MODE_STATIC && budget_mb <= 0) {
        if (!plan_units.empty()) {
            for (size_t i = 0; i < plan_units.size(); i++) {
                if (!rt->layer_mask[plan_units[i].layer]) continue;
                if (plan_units[i].kind == 0) cap_gu += 2 * rt->slot_mult;
                else cap_dn += 1 * rt->slot_mult;
            }
            rt->cap_exp = std::max(1, (int)plan_units.size());
            rt->cap_u1 = rt->cap_exp * rt->slot_mult;
        } else {
            // Fit all indexed R2 (2 units) and R1-only (1 unit) experts
            int tot_r2_e = 0, tot_gu_r1 = 0, tot_dn_r1 = 0;
            for (int L = 1; L < K31_LAYERS; L++) {
                if (!rt->layer_mask[L]) continue;
                const int LK = m->L[L].moe ? m->L[L].moe_dev.K : 3;
                for (int e = 0; e < K31_E; e++) {
                    if (!exp_elig_for_arq(L, e)) continue;
                    const int hr2 = (rc == K31_ARQ_RC_TRELLIS_R2 && LK == 2 && r2_share_pct > 0 && has_r2_both(L, e));
                    if (hr2) {
                        tot_r2_e++;
                    } else {
                        if (arq_d1_store_has_gu(&rt->store, L, e) && (rt->n_halves == 1 || arq_d1_store_has_gu(&rt->store_h1, L, e))) tot_gu_r1++;
                        if (arq_d1_store_has_dn(&rt->store, L, e) && (rt->n_halves == 1 || arq_d1_store_has_dn(&rt->store_h1, L, e))) tot_dn_r1++;
                    }
                }
            }
            const int tot_r1_e = std::max(tot_gu_r1, tot_dn_r1);
            rt->cap_r2 = rt->resident_cap_r2 = tot_r2_e;
            rt->cap_r1 = rt->resident_cap_r1 = tot_r1_e;
            rt->cap_exp = std::max(1, rt->cap_r2 + rt->cap_r1);
            rt->resident_cap_exp = rt->cap_exp;
            rt->cap_u1 = std::max(rt->slot_mult, 2 * rt->cap_r2 + rt->cap_r1);
            cap_gu = (2 * tot_r2_e + tot_gu_r1) * 2 * K31_ARQ_GU_BLOCKS_SLICE;
            cap_dn = (2 * tot_r2_e + tot_dn_r1) * K31_ARQ_DN_BLOCKS_SLICE;
        }
        if (cap_gu < 2) cap_gu = 2;
        if (cap_dn < 1) cap_dn = 1;
    } else {
        const int env_slots = getenv("K31_ARQ_SLOTS") ? std::max(0, atoi(getenv("K31_ARQ_SLOTS"))) : 0;
        const int spare_base = (rt->world == 4 && m->s8 && m->s8->is_x1_mode)
            ? std::min(20, rt->max_promote_per_step) : std::min(24, rt->max_promote_per_step);
        const int q_spare = (mode == K31_ARQ_MODE_CACHE && rt->async_mode) ? (2 * spare_base) : 0;

        if (env_slots > 0) {
            int max_elig = K31_LAYERS * K31_E;
            if (m->s8 && m->s8->is_x1_mode && m->s8->x2_resident_cap > 0) {
                max_elig = m->s8->x2_resident_cap;
            }
            const int target_slots = std::max(1, std::min(env_slots, max_elig));
            int res_r2 = 0, res_r1 = 0;
            if (has_any_r2 && has_any_r1 && r2_share_pct > 0 && r2_share_pct < 100) {
                const double p = (double)r2_share_pct / 100.0;
                const double f_r2 = p / (2.0 - p);
                if (target_slots >= 2) {
                    res_r2 = std::max(1, std::min(target_slots - 1, (int)llround((double)target_slots * f_r2)));
                    res_r1 = target_slots - res_r2;
                } else {
                    res_r2 = 1;
                }
            } else if (has_any_r2 && (!has_any_r1 || r2_share_pct >= 100)) {
                res_r2 = target_slots;
            } else if (has_any_r1) {
                res_r1 = target_slots;
            }
            rt->resident_cap_r2 = res_r2;
            rt->resident_cap_r1 = res_r1;
            rt->cap_r2 = (res_r2 > 0) ? (res_r2 + q_spare) : 0;
            rt->cap_r1 = (res_r1 > 0) ? (res_r1 + q_spare) : 0;
        } else {
            if (budget_mb <= 0) {
                budget_mb = (m->s8 && m->s8->is_x1_mode) ? (rt->world == 4 ? 2240 : 3072) : 4096;
            } else if (dedup_arq_bonus_mb > 0) {
                budget_mb += dedup_arq_bonus_mb;
            }
            int tot_u1 = (int)(((size_t)budget_mb * 1024 * 1024) / unit1_rank_bytes);
            if (tot_u1 < rt->slot_mult) tot_u1 = rt->slot_mult;

            int want_r2_pairs = (has_any_r2 && r2_share_pct > 0) ? ((tot_u1 * r2_share_pct / 100) / 2) : 0;
            if (has_any_r2 && r2_share_pct > 0 && want_r2_pairs < 1) want_r2_pairs = 1;
            if (2 * want_r2_pairs > tot_u1) want_r2_pairs = tot_u1 / 2;
            int want_r1_units = has_any_r1 ? (tot_u1 - 2 * want_r2_pairs) : 0;
            if (has_any_r1 && r2_share_pct < 100 && want_r1_units < 1) {
                if (want_r2_pairs > 1) { want_r2_pairs--; want_r1_units = tot_u1 - 2 * want_r2_pairs; }
                else want_r1_units = 1;
            }

            if (mode == K31_ARQ_MODE_CACHE) {
                if (want_r2_pairs > 0) {
                    if (want_r2_pairs < 32) {
                        rt->resident_cap_r2 = want_r2_pairs;
                        rt->cap_r2 = want_r2_pairs + q_spare;
                    } else {
                        rt->cap_r2 = want_r2_pairs;
                        rt->resident_cap_r2 = (want_r2_pairs > q_spare + 1) ? (want_r2_pairs - q_spare) : 1;
                    }
                }
                if (want_r1_units > 0) {
                    if (want_r1_units < 32) {
                        rt->resident_cap_r1 = want_r1_units;
                        rt->cap_r1 = want_r1_units + q_spare;
                    } else {
                        rt->cap_r1 = want_r1_units;
                        rt->resident_cap_r1 = (want_r1_units > q_spare + 1) ? (want_r1_units - q_spare) : 1;
                    }
                }
            } else {
                rt->cap_r2 = rt->resident_cap_r2 = want_r2_pairs;
                rt->cap_r1 = rt->resident_cap_r1 = want_r1_units;
            }
        }
        rt->cap_exp = rt->cap_r2 + rt->cap_r1;
        rt->resident_cap_exp = rt->resident_cap_r2 + rt->resident_cap_r1;
        rt->cap_u1 = 2 * rt->cap_r2 + rt->cap_r1;
        cap_gu = rt->cap_u1 * 2 * K31_ARQ_GU_BLOCKS_SLICE;
        cap_dn = rt->cap_u1 * K31_ARQ_DN_BLOCKS_SLICE;
    }
    rt->is_234 = (rt->base_bits == 2 && rt->resident_cap_r2 > 0 && rt->resident_cap_r1 > 0) ? 1 : 0;

    if (arq_slice_init_host(&rt->slice, rc, gn, cap_gu, cap_dn, "", "") != K31_ARQ_OK ||
        arq_slice_alloc_device(&rt->slice) != K31_ARQ_OK ||
        (rt->n_halves == 2 && (arq_slice_init_host(&rt->slice_h1, rc, gn, cap_gu, cap_dn, "", "") != K31_ARQ_OK ||
                               arq_slice_alloc_device(&rt->slice_h1) != K31_ARQ_OK))) {
        fprintf(stderr, "[rank %d] arq: failed to alloc device pools (n_halves=%d cap_gu=%d cap_dn=%d)\n", rank, rt->n_halves, cap_gu, cap_dn);
        m->arq = rt; arq_model_free(m); return -1;
    }

    rt->exp_stage_bytes = (max_exp_bytes + 4095u) & ~(size_t)4095u;
    if (rt->exp_stage_bytes < 256 * 1024) rt->exp_stage_bytes = 256 * 1024;
    const int n_stage = (mode == K31_ARQ_MODE_CACHE) ? std::max(16, std::min(64, rt->max_promote_per_step)) : 1;
    rt->n_stage_slots = n_stage;
    rt->h_stage_bytes = (size_t)rt->n_halves * (size_t)n_stage * rt->exp_stage_bytes;
    rt->h_io_slot_stride = (rt->store.is_s8_r2 || (rt->n_halves == 2 && rt->store_h1.is_s8_r2))
                         ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
    {
        void* raw_io = nullptr;
        const size_t io_bytes = (size_t)rt->n_halves * (size_t)n_stage * rt->h_io_slot_stride;
        if (posix_memalign(&raw_io, 4096, io_bytes) == 0) rt->h_io_raw = (uint8_t*)raw_io;
    }
    if (cudaMallocHost((void**)&rt->h_stage, rt->h_stage_bytes) != cudaSuccess ||
        cudaMallocHost((void**)&rt->h_rtab_patch, 256u * 34u * sizeof(int32_t)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&rt->copy_s, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "[rank %d] arq: failed to alloc staging/stream\n", rank);
        m->arq = rt; arq_model_free(m); return -1;
    }
    if (mode == K31_ARQ_MODE_CACHE) {
        arq_io_pool_init(rt);
    }

    // Bind ARQ descriptor onto every eligible K=2/K=3 MoE layer (both half-0 and half-1 in TP4!)
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        k31_arq_layer desc;
        arq_fill_layer_desc(&rt->slice, L, &desc);
        if (k31_moe_layer_set_arq(&m->L[L].moe_dev, &desc) != K31_OK) {
            fprintf(stderr, "[rank %d] arq: k31_moe_layer_set_arq failed on L%d\n", rank, L);
            m->arq = rt; arq_model_free(m); return -1;
        }
        if (m->L[L].moe_dev.plane16 == 2) m->L[L].moe_dev.plane16 = 1;
        if (rt->n_halves == 2 && m->L[L].h1) {
            k31_arq_layer desc_h1;
            arq_fill_layer_desc(&rt->slice_h1, L, &desc_h1);
            if (k31_moe_layer_set_arq(&m->L[L].h1->moe_dev, &desc_h1) != K31_OK) {
                fprintf(stderr, "[rank %d] arq: k31_moe_layer_set_arq failed on L%d h1\n", rank, L);
                m->arq = rt; arq_model_free(m); return -1;
            }
            if (m->L[L].h1->moe_dev.plane16 == 2) m->L[L].h1->moe_dev.plane16 = 1;
        }
    }

    m->arq = rt;

    // Mode-specific initial loading
    if (mode == K31_ARQ_MODE_STATIC) {
        int loaded_u = 0;
        if (plan_units.empty() && (rc == K31_ARQ_RC_TRELLIS_R2 || (sp_path && *sp_path))) {
            // Whole-expert 2/3/4-bit STATIC preload (fills top cap_r2 as 4-bit Direct R2, next cap_r1 as 3-bit R1!)
            rt->eslots.assign((size_t)rt->cap_exp, {0, 0, 0, 0, 0, 0, 0.0f, 0, 0, 0, 0, 0});
            for (int32_t sid = 0; sid < rt->cap_r2; sid++) {
                rt->eslots[(size_t)sid].u1_base = 2 * sid;
                rt->eslots[(size_t)sid].is_k2 = 1;
            }
            for (int32_t sid = rt->cap_r2; sid < rt->cap_exp; sid++) {
                rt->eslots[(size_t)sid].u1_base = 2 * rt->cap_r2 + (sid - rt->cap_r2);
                rt->eslots[(size_t)sid].is_k2 = 0;
            }
            rt->exp_resident.assign((size_t)K31_LAYERS * K31_E, 0);
            std::vector<float> sp_wh, sp_rk, sp_sd;
            const int has_sp = (sp_path && *sp_path && arq_load_softpin_file(sp_path, &sp_wh, &sp_rk, &sp_sd) == 0);
            std::vector<arq_cand> cands;
            for (int L = 1; L < K31_LAYERS; L++) {
                if (!rt->layer_mask[L]) continue;
                for (int e = 0; e < K31_E; e++) {
                    const int hr1 = has_r1_both(L, e);
                    const int hr2 = (rc == K31_ARQ_RC_TRELLIS_R2 && has_r2_both(L, e));
                    if (!hr1 && !hr2) continue;
                    const float sc = has_sp ? sp_rk[(size_t)L * K31_E + (size_t)e] : (float)(K31_LAYERS * K31_E - (L * K31_E + e));
                    cands.push_back({L, e, sc});
                }
            }
            if (has_sp) std::sort(cands.begin(), cands.end(), arq_cand_cmp_desc);
            int n_r2_loaded = 0, n_r1_loaded = 0;
            for (size_t i = 0; i < cands.size() && n_r2_loaded < rt->cap_r2; i++) {
                const int L = cands[i].layer, e = cands[i].expert;
                if (m->s8 && m->s8->is_x1_mode && !s8_tier_is_x2_resident(m->s8, L, e)) continue;
                if (!(rc == K31_ARQ_RC_TRELLIS_R2 && has_r2_both(L, e))) continue;
                const int32_t sid = n_r2_loaded;
                size_t rb = 0;
                if (arq_upload_expert_slot(rt, L, e, sid, 0, 1, rt->copy_s, &rb) != K31_ARQ_OK) {
                    arq_model_free(m); return -1;
                }
                rt->stat_bytes_read += rb;
                arq_patch_rtab_expert(rt, L, e, sid, 1, 0, 0);
                cudaStreamSynchronize(rt->copy_s);
                rt->exp_resident[(size_t)L * K31_E + (size_t)e] = 2;
                rt->eslots[(size_t)sid].layer = L; rt->eslots[(size_t)sid].expert = e; rt->eslots[(size_t)sid].used = 1;
                n_r2_loaded++;
                loaded_u += K31_ARQ_GU_BLOCKS_SLICE + K31_ARQ_DN_BLOCKS_SLICE;
            }
            for (size_t i = 0; i < cands.size() && n_r1_loaded < rt->cap_r1; i++) {
                const int L = cands[i].layer, e = cands[i].expert;
                if (m->s8 && m->s8->is_x1_mode && !s8_tier_is_x2_resident(m->s8, L, e)) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (rt->exp_resident[k] || !has_r1_both(L, e)) continue;
                const int32_t sid = rt->cap_r2 + n_r1_loaded;
                size_t rb = 0;
                if (arq_upload_expert_slot(rt, L, e, sid, 0, 0, rt->copy_s, &rb) != K31_ARQ_OK) {
                    arq_model_free(m); return -1;
                }
                rt->stat_bytes_read += rb;
                arq_patch_rtab_expert(rt, L, e, sid, 0, 0, 0);
                cudaStreamSynchronize(rt->copy_s);
                rt->exp_resident[k] = 1;
                rt->eslots[(size_t)sid].layer = L; rt->eslots[(size_t)sid].expert = e; rt->eslots[(size_t)sid].used = 1;
                n_r1_loaded++;
                loaded_u += K31_ARQ_GU_BLOCKS_SLICE + K31_ARQ_DN_BLOCKS_SLICE;
            }
            rt->n_active_r2 = n_r2_loaded;
            rt->n_active_r1 = n_r1_loaded;
            rt->n_active_exp = n_r2_loaded + n_r1_loaded;
            arq_write_live_snapshot(rt);
        } else {
            std::vector<arq_unit_key> init_units;
            if (!plan_units.empty()) {
                for (size_t i = 0; i < plan_units.size(); i++)
                    if (rt->layer_mask[plan_units[i].layer]) init_units.push_back(plan_units[i]);
            } else {
                for (int L = 1; L < K31_LAYERS; L++) {
                    if (!rt->layer_mask[L]) continue;
                    for (int e = 0; e < K31_E; e++) {
                        if (arq_d1_store_has_gu(&rt->store, L, e)) {
                            for (int c = 0; c < K31_ARQ_GU_BLOCKS_SLICE; c++) { arq_unit_key u = {L, e, 0, c}; init_units.push_back(u); }
                        }
                        if (arq_d1_store_has_dn(&rt->store, L, e)) {
                            for (int c = 0; c < K31_ARQ_DN_BLOCKS_SLICE; c++) { arq_unit_key u = {L, e, 1, c}; init_units.push_back(u); }
                        }
                    }
                }
            }
            for (size_t i = 0; i < init_units.size(); i++) {
                const arq_unit_key& u = init_units[i];
                int32_t s0 = -1, s1 = -1;
                if (u.kind == 0) {
                    if (arq_slot_free_count(&rt->slice.gu_slots) < 2) continue;
                    arq_slot_alloc(&rt->slice.gu_slots, &s0);
                    arq_slot_alloc(&rt->slice.gu_slots, &s1);
                    if (arq_upload_unit(rt, u, s0, s1, rt->copy_s) != K31_ARQ_OK) { arq_model_free(m); return -1; }
                    const int idx = u.expert * rt->slice.nbr_gu + u.block_c;
                    rt->slice.rtab_h[u.layer][0][(size_t)idx] = s0;
                    rt->slice.rtab_h[u.layer][1][(size_t)idx] = s1;
                    if (rt->n_halves == 2) {
                        rt->slice_h1.rtab_h[u.layer][0][(size_t)idx] = s0;
                        rt->slice_h1.rtab_h[u.layer][1][(size_t)idx] = s1;
                    }
                } else {
                    if (arq_slot_free_count(&rt->slice.dn_slots) < 1) continue;
                    arq_slot_alloc(&rt->slice.dn_slots, &s0);
                    if (arq_upload_unit(rt, u, s0, -1, rt->copy_s) != K31_ARQ_OK) { arq_model_free(m); return -1; }
                    const int idx = u.expert * rt->slice.nbr_dn + u.block_c;
                    rt->slice.rtab_h[u.layer][2][(size_t)idx] = s0;
                    if (rt->n_halves == 2) rt->slice_h1.rtab_h[u.layer][2][(size_t)idx] = s0;
                }
                loaded_u++;
            }
        }
        for (int L = 1; L < K31_LAYERS; L++) {
            if (!rt->layer_mask[L]) continue;
            if (arq_sync_rtab_layer(&rt->slice, L, rt->copy_s) != K31_ARQ_OK ||
                (rt->n_halves == 2 && arq_sync_rtab_layer(&rt->slice_h1, L, rt->copy_s) != K31_ARQ_OK)) {
                arq_model_free(m); return -1;
            }
        }
        cudaStreamSynchronize(rt->copy_s);
        const char* rc_name = (rc == K31_ARQ_RC_PAIR_TCQ) ? "pair_tcq" : ((rc == K31_ARQ_RC_TRELLIS_R2) ? (rt->is_234 ? "2-3-4_r1r2" : "r2") : (rc == K31_ARQ_RC_TRELLIS ? "trellis" : "sign"));
        fprintf(stderr, "[rank %d] arq (world=%d, %d slice/rank): STATIC ready (%s gn=%d, %d layers [K2=%d K3=%d], 4b=%d 3b=%d [%d units], %.1f MB VRAM)\n",
                rank, rt->world, rt->n_halves, rc_name, gn, n_elig, n_k2, n_k3, rt->n_active_r2, rt->n_active_r1, loaded_u,
                (double)rt->n_halves * (double)(cap_gu * gu_slot_b + cap_dn * dn_slot_b) / (1024.0 * 1024.0));
    } else if (mode == K31_ARQ_MODE_CACHE) {
        arq_live_cache_init(&rt->cache);
        rt->eslots.assign((size_t)rt->cap_exp, {0, 0, 0, 0, 0, 0, 0.0f, 0, 0, 0, 0, 0});
        for (int32_t sid = 0; sid < rt->cap_r2; sid++) {
            rt->eslots[(size_t)sid].u1_base = 2 * sid;
            rt->eslots[(size_t)sid].is_k2 = 1;
        }
        for (int32_t sid = rt->cap_r2; sid < rt->cap_exp; sid++) {
            rt->eslots[(size_t)sid].u1_base = 2 * rt->cap_r2 + (sid - rt->cap_r2);
            rt->eslots[(size_t)sid].is_k2 = 0;
        }
        rt->free_r2_slots.clear();
        rt->free_r1_slots.clear();
        rt->free_exp_slots.clear();
        rt->dyn_r2_slots.clear();
        rt->dyn_r1_slots.clear();
        rt->dyn_exp_slots.clear();
        rt->quarantine.clear();
        rt->exp_slot.assign((size_t)K31_LAYERS * K31_E, -1);
        rt->exp_avail.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->exp_upg_inflight.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->in_pending.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->in_pending_upg.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->pending_cold.clear();
        rt->pending_upg.clear();
        rt->exp_score.assign((size_t)K31_LAYERS * K31_E, 0.0f);
        rt->exp_hits.assign((size_t)K31_LAYERS * K31_E, 0u);
        rt->exp_resident.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->exp_pinned.assign((size_t)K31_LAYERS * K31_E, 0);
        rt->h_pf_cnt.assign((size_t)K31_LAYERS * K31_E, 0u);

        for (int L = 1; L < K31_LAYERS; L++) {
            if (!rt->layer_mask[L]) continue;
            const int LK = m->L[L].moe ? m->L[L].moe_dev.K : 3;
            for (int e = 0; e < K31_E; e++) {
                const size_t k = (size_t)L * K31_E + (size_t)e;
                uint8_t av = 0;
                if (has_r1_both(L, e)) av |= 1u;
                if (rc == K31_ARQ_RC_TRELLIS_R2 && LK == 2 && has_r2_both(L, e)) av |= 2u;
                rt->exp_avail[k] = av;
            }
        }

        // Startup preload: Soft-Pin fills Tier-2 (4-bit Direct R2) with global top experts first,
        // then fills Tier-1 (3-bit R1) with the next top experts across all 92 layers!
        int loaded_r2 = 0, loaded_r1 = 0, hard_pinned_e = 0, soft_init_e = 0;
        if (sp_path && *sp_path) {
            arq_softpin_state* sp = new arq_softpin_state();
            sp->enabled = 1;
            sp->n_init = 0;
            sp->n_hard = 0;
            sp->init_evicted = 0;
            sp->slot_from_init.assign((size_t)rt->cap_exp, 0);
            arq_sp_set(rt, sp);

            std::vector<float> rank_sc, seed_sc;
            if (arq_load_softpin_file(sp_path, &sp->w_hit, &rank_sc, &seed_sc) != 0) {
                fprintf(stderr, "[rank %d] arq: bad K31_ARQ_SOFTPIN_FILE=%s\n", rank, sp_path);
                arq_model_free(m); return -1;
            }
            sp->kl_w = sp->w_hit;
            std::vector<float> init_kl_pp;
            {
                const char* kp = getenv("K31_ARQ_KL_FILE");
                if (!kp || !*kp) kp = "/log/kl_w2_pp.bin";
                const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
                if (FILE* kfp = fopen(kp, "rb")) {
                    struct { char magic[8]; uint32_t nl; uint32_t ne; } khdr;
                    std::vector<float> w2_tmp(nm), kl_tmp(nm);
                    if (fread(&khdr, sizeof(khdr), 1, kfp) == 1 &&
                        memcmp(khdr.magic, "ARQKL001", 8) == 0 &&
                        khdr.nl == (uint32_t)K31_LAYERS &&
                        khdr.ne == (uint32_t)K31_E &&
                        fread(w2_tmp.data(), sizeof(float), nm, kfp) == nm &&
                        fread(kl_tmp.data(), sizeof(float), nm, kfp) == nm) {
                        const char* gb_ev = getenv("K31_KL_GATE_BETA");
                        const float gate_beta = (gb_ev && *gb_ev) ? std::max(0.0f, std::min(1.0f, (float)atof(gb_ev))) : 0.50f;
                        std::vector<float> deb_kl(nm, 0.0f);
                        double s_kl = 0.0; size_t c_kl = 0;
                        for (size_t idx = K31_E; idx < nm; idx++) {
                            float v = kl_tmp[idx];
                            if (v > 0.0f && gate_beta > 0.0f) {
                                const float w2c = std::max(0.25f, std::min(4.0f, w2_tmp[idx] > 0.0f ? w2_tmp[idx] : 1.0f));
                                v /= (gate_beta == 0.50f) ? sqrtf(w2c) : powf(w2c, gate_beta);
                            }
                            deb_kl[idx] = v;
                            if (v > 0.0f) { s_kl += (double)v; c_kl++; }
                        }
                        const float m_kl = (c_kl > 0 && s_kl > 0.0) ? (float)(s_kl / (double)c_kl) : 1.0f;
                        sp->kl_w.resize(nm, 1.0f);
                        for (size_t idx = 0; idx < nm; idx++) {
                            sp->kl_w[idx] = std::max(0.15f, std::min(12.0f, deb_kl[idx] / std::max(1e-8f, m_kl)));
                        }
                        init_kl_pp.swap(kl_tmp);
                    }
                    fclose(kfp);
                }
            }
            const int kl_direct_on = !(getenv("K31_S8_STATIC_KL_DIRECT") && atoi(getenv("K31_S8_STATIC_KL_DIRECT")) == 0);
            std::vector<arq_cand> cands;
            cands.reserve((size_t)rt->store.n_indexed_experts);
            for (int L = 1; L < K31_LAYERS; L++) {
                if (!rt->layer_mask[L]) continue;
                for (int e = 0; e < K31_E; e++) {
                    const size_t k = (size_t)L * K31_E + (size_t)e;
                    if (!rt->exp_avail[k]) continue;
                    float init_sc = rank_sc[k];
                    if (kl_direct_on && !init_kl_pp.empty() && rank_sc[k] > 0.0f && init_kl_pp[k] > 0.0f) {
                        init_sc = (float)cbrt((double)rank_sc[k] * (double)rank_sc[k] * (double)init_kl_pp[k]);
                    }
                    arq_cand c = {L, e, init_sc};
                    cands.push_back(c);
                }
            }
            std::sort(cands.begin(), cands.end(), arq_cand_cmp_desc);

            const char* hp_s = getenv("K31_ARQ_SOFTPIN_HARD_PCT");
            int hard_pct = (hp_s && *hp_s) ? std::max(0, std::min(100, atoi(hp_s))) : 0;
            const int hard_r2 = (rt->resident_cap_r2 * hard_pct) / 100;
            const int hard_r1 = (rt->resident_cap_r1 * hard_pct) / 100;
            auto flush_preload_wave = [&]() -> int {
                if (rt->a_jobs.empty()) return 0;
                arq_upload_a_jobs_parallel(rt);
                if (cudaStreamSynchronize(rt->copy_s) != cudaSuccess) return -1;
                for (size_t wi = 0; wi < rt->a_jobs.size(); wi++) {
                    if (!rt->a_jobs[wi].ok) return -1;
                    rt->stat_bytes_read += rt->a_jobs[wi].bytes_read;
                }
                rt->a_jobs.clear();
                return 0;
            };
            const int wave_cap = std::max(1, std::min(64, n_stage));
            rt->a_jobs.clear();

            // Pass 1: Preload Tier-2 (4-bit Direct R2) slots [0 .. resident_cap_r2 - 1]
            for (size_t i = 0; i < cands.size() && loaded_r2 < rt->resident_cap_r2; i++) {
                const int L = cands[i].layer, e = cands[i].expert;
                if (m->s8 && m->s8->is_x1_mode && !s8_tier_is_x2_resident(m->s8, L, e)) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (!(rt->exp_avail[k] & 2u)) continue;
                const int32_t sid = loaded_r2;
                arq_async_job jb = {};
                jb.layer = L; jb.expert = e; jb.slot_id = sid; jb.is_k2 = 1; jb.old_r1_slot = -1;
                rt->a_jobs.push_back(jb);
                arq_patch_rtab_expert(rt, L, e, sid, 1, 0, 0);
                const uint8_t is_hard = (loaded_r2 < hard_r2) ? 1 : 0;
                const float init_pr = is_hard ? 1e9f : (seed_sc[k] > 0.01f ? seed_sc[k] : 0.01f);
                rt->exp_pinned[k] = is_hard;
                rt->exp_resident[k] = 2;
                rt->exp_slot[k] = sid;
                if (is_hard) hard_pinned_e++;
                else { rt->exp_score[k] = init_pr; sp->slot_from_init[(size_t)sid] = 1; soft_init_e++; }
                const int32_t u1b = rt->eslots[(size_t)sid].u1_base;
                rt->eslots[(size_t)sid] = {L, e, u1b, 1, is_hard, 1, init_pr, 0, 0, 0, 0, 0};
                loaded_r2++;
                if ((int)rt->a_jobs.size() >= wave_cap && flush_preload_wave() != 0) {
                    arq_model_free(m); return -1;
                }
            }
            if (flush_preload_wave() != 0) { arq_model_free(m); return -1; }

            // Pass 2: Preload Tier-1 (3-bit R1) slots [cap_r2 .. cap_r2 + resident_cap_r1 - 1]
            for (size_t i = 0; i < cands.size() && loaded_r1 < rt->resident_cap_r1; i++) {
                const int L = cands[i].layer, e = cands[i].expert;
                if (m->s8 && m->s8->is_x1_mode && !s8_tier_is_x2_resident(m->s8, L, e)) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (rt->exp_resident[k] || !(rt->exp_avail[k] & 1u)) continue;
                const int32_t sid = rt->cap_r2 + loaded_r1;
                arq_async_job jb = {};
                jb.layer = L; jb.expert = e; jb.slot_id = sid; jb.is_k2 = 0; jb.old_r1_slot = -1;
                rt->a_jobs.push_back(jb);
                arq_patch_rtab_expert(rt, L, e, sid, 0, 0, 0);
                const uint8_t is_hard = (loaded_r1 < hard_r1) ? 1 : 0;
                const float init_pr = is_hard ? 1e9f : (seed_sc[k] > 0.01f ? seed_sc[k] : 0.01f);
                rt->exp_pinned[k] = is_hard;
                rt->exp_resident[k] = 1;
                rt->exp_slot[k] = sid;
                if (is_hard) hard_pinned_e++;
                else { rt->exp_score[k] = init_pr; sp->slot_from_init[(size_t)sid] = 1; soft_init_e++; }
                const int32_t u1b = rt->eslots[(size_t)sid].u1_base;
                rt->eslots[(size_t)sid] = {L, e, u1b, 1, is_hard, 0, init_pr, 0, 0, 0, 0, 0};
                loaded_r1++;
                if ((int)rt->a_jobs.size() >= wave_cap && flush_preload_wave() != 0) {
                    arq_model_free(m); return -1;
                }
            }
            if (flush_preload_wave() != 0) { arq_model_free(m); return -1; }
            sp->n_init = soft_init_e;
            sp->n_hard = hard_pinned_e;
        } else {
            int stg_cnt = 0;
            for (size_t i = 0; i < plan_units.size(); i++) {
                const int L = plan_units[i].layer, e = plan_units[i].expert;
                if (!rt->layer_mask[L]) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (rt->exp_pinned[k] || !rt->exp_avail[k]) continue;
                int want_k2 = 0;
                int32_t sid = -1;
                if ((rt->exp_avail[k] & 2u) && loaded_r2 < rt->resident_cap_r2) {
                    want_k2 = 1; sid = loaded_r2++;
                } else if ((rt->exp_avail[k] & 1u) && loaded_r1 < rt->resident_cap_r1) {
                    want_k2 = 0; sid = rt->cap_r2 + (loaded_r1++);
                } else {
                    continue;
                }
                const int stg = stg_cnt % n_stage;
                size_t rb = 0;
                if (arq_upload_expert_slot(rt, L, e, sid, stg, want_k2, rt->copy_s, &rb) != K31_ARQ_OK) {
                    arq_model_free(m); return -1;
                }
                rt->stat_bytes_read += rb;
                arq_patch_rtab_expert(rt, L, e, sid, want_k2, 0, 0);
                rt->exp_pinned[k] = 1;
                rt->exp_resident[k] = want_k2 ? 2 : 1;
                rt->exp_slot[k] = sid;
                const int32_t u1b = rt->eslots[(size_t)sid].u1_base;
                rt->eslots[(size_t)sid] = {L, e, u1b, 1, 1, (uint8_t)want_k2, 1e9f, 0, 0, 0, 0, 0};
                hard_pinned_e++;
                stg_cnt++;
                if ((stg_cnt % n_stage) == 0) cudaStreamSynchronize(rt->copy_s);
            }
        }
        rt->n_active_r2 = loaded_r2;
        rt->n_active_r1 = loaded_r1;
        rt->n_active_exp = loaded_r2 + loaded_r1;
        for (int32_t sid = rt->cap_r2 - 1; sid >= loaded_r2; sid--) rt->free_r2_slots.push_back(sid);
        for (int32_t sid = rt->cap_exp - 1; sid >= rt->cap_r2 + loaded_r1; sid--) rt->free_r1_slots.push_back(sid);
        for (int32_t sid = 0; sid < rt->cap_r2; sid++) {
            if (!rt->eslots[(size_t)sid].pinned) {
                rt->dyn_r2_slots.push_back(sid);
                rt->dyn_exp_slots.push_back(sid);
            }
        }
        for (int32_t sid = rt->cap_r2; sid < rt->cap_exp; sid++) {
            if (!rt->eslots[(size_t)sid].pinned) {
                rt->dyn_r1_slots.push_back(sid);
                rt->dyn_exp_slots.push_back(sid);
            }
        }

        for (int L = 1; L < K31_LAYERS; L++) {
            if (!rt->layer_mask[L]) continue;
            if (arq_sync_rtab_layer(&rt->slice, L, rt->copy_s) != K31_ARQ_OK ||
                (rt->n_halves == 2 && arq_sync_rtab_layer(&rt->slice_h1, L, rt->copy_s) != K31_ARQ_OK)) {
                arq_model_free(m); return -1;
            }
        }
        cudaStreamSynchronize(rt->copy_s);
        for (size_t fi = 0; fi < rt->store.fds.size(); fi++) {
            if (rt->store.fds[fi] >= 0) posix_fadvise(rt->store.fds[fi], 0, 0, POSIX_FADV_DONTNEED);
        }
        if (rt->n_halves == 2) {
            for (size_t fi = 0; fi < rt->store_h1.fds.size(); fi++) {
                if (rt->store_h1.fds[fi] >= 0) posix_fadvise(rt->store_h1.fds[fi], 0, 0, POSIX_FADV_DONTNEED);
            }
        }

        if (rt->async_mode) {
            if (cudaEventCreateWithFlags(&rt->a_upload_ev, cudaEventDisableTiming) != cudaSuccess ||
                pthread_create(&rt->bg_th, 0, arq_mode_a_bg_worker, rt) != 0) {
                arq_model_free(m); return -1;
            }
            rt->bg_started = 1;
        }
        s8_tier_x1_arena_bind_arq(m);
        arq_write_live_snapshot(rt);
        const char* rc_name = (rc == K31_ARQ_RC_PAIR_TCQ) ? "pair_tcq" : ((rc == K31_ARQ_RC_TRELLIS_R2) ? (rt->is_234 ? "2-3-4_r1r2" : "r2") : (rc == K31_ARQ_RC_TRELLIS ? "trellis" : "sign"));
        const int tot_od_fds = rt->store.n_o_direct_fds + (rt->n_halves == 2 ? rt->store_h1.n_o_direct_fds : 0);
        const int tot_all_fds = (int)rt->store.files.size() + (rt->n_halves == 2 ? (int)rt->store_h1.files.size() : 0);
        const int io_nth = rt->io_pool ? (1 + rt->io_pool->n_helpers) : 1;
        fprintf(stderr, "[rank %d] arq (world=%d, %d slice/rank): Mode A CACHE ready (%s gn=%d, async=%d, O_DIRECT=%d/%d, io_threads=%d, %d layers [K2=%d K3=%d], 4b=%d/%d [cap=%d] 3b=%d/%d [cap=%d] = %.1f MB VRAM, pinned=%d, softpin=%d [init=%d], promote/step=%d..%d [dyn=%d])\n",
                rank, rt->world, rt->n_halves, rc_name, gn, rt->async_mode, tot_od_fds, tot_all_fds, io_nth, n_elig, n_k2, n_k3,
                rt->n_active_r2, rt->resident_cap_r2, rt->cap_r2,
                rt->n_active_r1, rt->resident_cap_r1, rt->cap_r1,
                (double)rt->n_halves * (double)(cap_gu * gu_slot_b + cap_dn * dn_slot_b) / (1024.0 * 1024.0),
                hard_pinned_e, (sp_path && *sp_path) ? 1 : 0, soft_init_e,
                rt->promote_per_step, rt->max_promote_per_step, rt->dyn_promote_on);
    } else if (mode == K31_ARQ_MODE_STREAM) {
        arq_stream_ring_init(&rt->ring, cap_gu / 2, cap_dn / 2);
        for (int b = 0; b < 2; b++) {
            if (cudaEventCreateWithFlags(&rt->bg_ready_ev[b], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&rt->bg_done_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                arq_model_free(m); return -1;
            }
            cudaEventRecord(rt->bg_done_ev[b], rt->copy_s);
        }
        if (pthread_create(&rt->bg_th, 0, arq_bg_worker, rt) != 0) {
            arq_model_free(m); return -1;
        }
        rt->bg_started = 1;
        // Kick prefetch of the first enabled MoE layer immediately
        const int first_L = arq_next_enabled_layer(rt, 0);
        if (first_L >= 1) {
            pthread_mutex_lock(&rt->bg_mu);
            rt->bg_req_layer = first_L;
            pthread_cond_signal(&rt->bg_cv);
            pthread_mutex_unlock(&rt->bg_mu);
        }
        const char* rc_name = (rc == K31_ARQ_RC_PAIR_TCQ) ? "pair_tcq" : ((rc == K31_ARQ_RC_TRELLIS_R2) ? "r2" : (rc == K31_ARQ_RC_TRELLIS ? "trellis" : "sign"));
        fprintf(stderr, "[rank %d] arq: Mode B STREAM ready (%s gn=%d, %d layers [K2=%d K3=%d], 2 banks x %d GU/%d DN = %.1f MB VRAM)\n",
                rank, rc_name, gn, n_elig, n_k2, n_k3, cap_gu / 2, cap_dn / 2,
                (double)(cap_gu * gu_slot_b + cap_dn * dn_slot_b) / (1024.0 * 1024.0));
    }
    return 0;
}

extern int s8_tier_is_x2_evicting(const s8_tier_model* S, int L, int e);
extern int s8_tier_is_x2_promoting(const s8_tier_model* S, int L, int e);

namespace {
struct arq_joint_held_item {
    k31_model* m;
    int        layer;
    int        expert;
    int32_t    slot_id;
    int        is_k2;
    size_t     bytes_read;
};
static std::vector<arq_joint_held_item> g_arq_joint_held;
static uint64_t g_arq_joint_sched = 0;
static uint64_t g_arq_joint_commit = 0;
} // namespace

void arq_model_free(k31_model* m) {
    if (!m || !m->arq) return;
    arq_runtime* rt = m->arq;
    if (rt->bg_started) {
        pthread_mutex_lock(&rt->bg_mu);
        rt->bg_stop = 1;
        pthread_cond_broadcast(&rt->bg_cv);
        pthread_mutex_unlock(&rt->bg_mu);
        pthread_join(rt->bg_th, 0);
        rt->bg_started = 0;
    }
    if (!g_arq_joint_held.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < g_arq_joint_held.size(); i++) {
            if (g_arq_joint_held[i].m != m) g_arq_joint_held[w++] = g_arq_joint_held[i];
        }
        g_arq_joint_held.resize(w);
    }
    arq_print_stats(m, rt->rank);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (rt->layer_mask[L]) {
            if (rt->fkv_on) k31_moe_set_arq_ext_pool(&m->L[L].moe_dev, 0, 0, 0, 0);
            k31_moe_layer_set_arq(&m->L[L].moe_dev, 0);
            if (rt->n_halves == 2 && m->L[L].h1) k31_moe_layer_set_arq(&m->L[L].h1->moe_dev, 0);
        }
    }
    if (rt->fkv_d_gu_d1s) { cudaFree(rt->fkv_d_gu_d1s); rt->fkv_d_gu_d1s = 0; }
    if (rt->fkv_d_dn_d1s) { cudaFree(rt->fkv_d_dn_d1s); rt->fkv_d_dn_d1s = 0; }
    if (rt->a_upload_ev) cudaEventDestroy(rt->a_upload_ev);
    for (int b = 0; b < 2; b++) {
        if (rt->bg_ready_ev[b]) cudaEventDestroy(rt->bg_ready_ev[b]);
        if (rt->bg_done_ev[b]) cudaEventDestroy(rt->bg_done_ev[b]);
    }
    arq_io_pool_free(rt);
    if (rt->copy_s) cudaStreamDestroy(rt->copy_s);
    if (rt->h_rtab_patch) cudaFreeHost(rt->h_rtab_patch);
    if (rt->h_stage) cudaFreeHost(rt->h_stage);
    if (rt->h_io_raw) { free(rt->h_io_raw); rt->h_io_raw = 0; }
    arq_d1_store_close(&rt->store);
    arq_slice_free_device(&rt->slice);
    arq_slice_free_host(&rt->slice);
    if (rt->n_halves == 2) {
        arq_d1_store_close(&rt->store_h1);
        arq_slice_free_device(&rt->slice_h1);
        arq_slice_free_host(&rt->slice_h1);
    }
    pthread_mutex_destroy(&rt->bg_mu);
    pthread_cond_destroy(&rt->bg_cv);
    arq_sp_erase(rt);
    delete rt;
    m->arq = 0;
}

int arq_on_layer_begin(k31_model* m, int layer, cudaStream_t compute_s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_STREAM) return 0;
    arq_runtime* rt = m->arq;
    if (layer < 1 || layer >= K31_LAYERS || !rt->layer_mask[layer]) return 0;
    const int bank = layer & 1;

    pthread_mutex_lock(&rt->bg_mu);
    if (rt->bg_bank_ready[bank] != layer) {
        if (rt->bg_req_layer != layer) {
            rt->bg_req_layer = layer;
            pthread_cond_signal(&rt->bg_cv);
        }
        while (!rt->bg_stop && rt->bg_bank_ready[bank] != layer && !rt->bg_bank_err[bank]) {
            pthread_cond_wait(&rt->bg_cv, &rt->bg_mu);
        }
    }
    const int err = rt->bg_bank_err[bank];
    pthread_mutex_unlock(&rt->bg_mu);
    if (err) {
        fprintf(stderr, "[rank %d] arq: Mode B staging failed on L%d (err=%d)\n", rt->rank, layer, err);
        return -1;
    }

    // Order compute_s after copy_s bank upload and update device rtab[layer]
    if (cudaStreamWaitEvent(compute_s, rt->bg_ready_ev[bank], 0) != cudaSuccess) return -1;
    if (arq_sync_rtab_layer(&rt->slice, layer, compute_s) != K31_ARQ_OK) return -1;
    if (rt->n_halves == 2 && arq_sync_rtab_layer(&rt->slice_h1, layer, compute_s) != K31_ARQ_OK) return -1;

    // Mark the OTHER bank as done on compute_s (previous layer's kernels are already enqueued before us)
    // and kick background prefetch for the next enabled layer into that other bank!
    const int next_L = arq_next_enabled_layer(rt, layer);
    if (next_L >= 1 && (next_L & 1) != bank) {
        const int other = next_L & 1;
        if (cudaEventRecord(rt->bg_done_ev[other], compute_s) != cudaSuccess) return -1;
        pthread_mutex_lock(&rt->bg_mu);
        if (rt->bg_bank_ready[other] != next_L && rt->bg_req_layer != next_L) {
            rt->bg_req_layer = next_L;
            pthread_cond_signal(&rt->bg_cv);
        }
        pthread_mutex_unlock(&rt->bg_mu);
    }
    return 0;
}

static int arq_flush_joint_held(k31_model* m, arq_runtime* rt, cudaStream_t compute_s, int force_drop_unready, int* out_changed) {
    if (g_arq_joint_held.empty()) return 0;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    size_t w = 0;
    for (size_t i = 0; i < g_arq_joint_held.size(); i++) {
        const arq_joint_held_item h = g_arq_joint_held[i];
        if (h.m != m) {
            g_arq_joint_held[w++] = h;
            continue;
        }
        const size_t k = (size_t)h.layer * K31_E + (size_t)h.expert;
        const bool x2_res = !(m->s8 && m->s8->is_x1_mode) || s8_tier_is_x2_resident(m->s8, h.layer, h.expert);
        const bool fkv_ok = !arq_slot_is_fkv(rt, h.slot_id) ||
                            rt->fkv_meta[(size_t)(h.slot_id - rt->fkv_slot_base)].usable != 0;
        if (fkv_ok && x2_res && (!m->s8 || !s8_tier_is_x2_evicting(m->s8, h.layer, h.expert))) {
            if (arq_patch_rtab_expert(rt, h.layer, h.expert, h.slot_id, h.is_k2, 1, compute_s) != K31_ARQ_OK)
                return -1;
            rt->exp_slot[k] = h.slot_id;
            rt->exp_resident[k] = h.is_k2 ? 2 : 1;
            if (sp_on && (size_t)h.slot_id < sp->slot_from_init.size()) sp->slot_from_init[(size_t)h.slot_id] = 0;
            const int32_t u1b = rt->eslots[(size_t)h.slot_id].u1_base;
            rt->eslots[(size_t)h.slot_id] = {h.layer, h.expert, u1b, 1, 0, (uint8_t)h.is_k2, rt->exp_score[k], rt->stat_steps, rt->stat_steps, 0, 0, 0};
            rt->stat_promotes++;
            g_arq_joint_commit++;
            rt->stat_bytes_read += h.bytes_read;
            if (out_changed) *out_changed = 1;
        } else if (fkv_ok && !force_drop_unready && m->s8 && m->s8->is_x1_mode && s8_tier_is_x2_promoting(m->s8, h.layer, h.expert)) {
            g_arq_joint_held[w++] = h;
        } else {
            rt->exp_slot[k] = -1;
            arq_slot_add_active_any(rt, h.slot_id, -1);
            arq_slot_push_free_any(rt, h.slot_id);
        }
    }
    g_arq_joint_held.resize(w);
    return 0;
}

static int arq_harvest_ready_uploads_only(k31_model* m, arq_runtime* rt, cudaStream_t compute_s, int* out_changed) {
    if (arq_flush_joint_held(m, rt, compute_s, 0, out_changed) != 0) return -1;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    auto retire_slot = [&](int32_t sid) {
        if (rt->async_mode) {
            arq_quarantine_item qi = {sid, rt->stat_steps + 1};
            rt->quarantine.push_back(qi);
        } else {
            arq_slot_push_free_any(rt, sid);
        }
    };
    if (rt->async_mode && rt->a_bg_busy) {
        int worker_done = 0;
        if (pthread_mutex_trylock(&rt->bg_mu) == 0) {
            worker_done = rt->a_bg_done;
            pthread_mutex_unlock(&rt->bg_mu);
        }
        if (worker_done && cudaEventQuery(rt->a_upload_ev) == cudaSuccess) {
            for (size_t i = 0; i < rt->a_jobs.size(); i++) {
                const arq_async_job& jb = rt->a_jobs[i];
                const size_t k = (size_t)jb.layer * K31_E + (size_t)jb.expert;
                const bool x2_ok = !(m->s8 && m->s8->is_x1_mode) ||
                                   (s8_tier_is_x2_resident(m->s8, jb.layer, jb.expert) &&
                                    !s8_tier_is_x2_evicting(m->s8, jb.layer, jb.expert));
                const bool fkv_ok = !arq_slot_is_fkv(rt, jb.slot_id) ||
                                    rt->fkv_meta[(size_t)(jb.slot_id - rt->fkv_slot_base)].usable != 0;
                if (jb.ok && x2_ok && fkv_ok) {
                    if (arq_patch_rtab_expert(rt, jb.layer, jb.expert, jb.slot_id, jb.is_k2, 1, compute_s) != K31_ARQ_OK)
                        return -1;
                    if (jb.old_r1_slot >= 0) {
                        if (sp_on && (size_t)jb.old_r1_slot < sp->slot_from_init.size() && sp->slot_from_init[(size_t)jb.old_r1_slot]) {
                            sp->slot_from_init[(size_t)jb.old_r1_slot] = 0;
                        }
                        rt->eslots[(size_t)jb.old_r1_slot].used = 0;
                        arq_slot_add_active_any(rt, jb.old_r1_slot, -1);
                        retire_slot(jb.old_r1_slot);
                        rt->exp_upg_inflight[k] = 0;
                        rt->stat_upgrades_r2++;
                    } else if (jb.is_demote) {
                        rt->stat_demotes_r1++;
                    } else {
                        rt->stat_promotes++;
                    }
                    rt->exp_slot[k] = jb.slot_id;
                    rt->exp_resident[k] = jb.is_k2 ? 2 : 1;
                    if (sp_on && (size_t)jb.slot_id < sp->slot_from_init.size()) sp->slot_from_init[(size_t)jb.slot_id] = 0;
                    const int32_t u1b = rt->eslots[(size_t)jb.slot_id].u1_base;
                    rt->eslots[(size_t)jb.slot_id] = {jb.layer, jb.expert, u1b, 1, 0, (uint8_t)jb.is_k2, rt->exp_score[k], rt->stat_steps, rt->stat_steps, 0, 0, 0};
                    rt->stat_bytes_read += jb.bytes_read;
                    if (out_changed) *out_changed = 1;
                } else if (jb.ok && fkv_ok && jb.old_r1_slot < 0 && m->s8 && m->s8->is_x1_mode &&
                           s8_tier_is_x2_promoting(m->s8, jb.layer, jb.expert)) {
                    g_arq_joint_held.push_back({m, jb.layer, jb.expert, jb.slot_id, jb.is_k2, jb.bytes_read});
                } else {
                    if (jb.old_r1_slot >= 0) {
                        rt->exp_upg_inflight[k] = 0;
                    } else {
                        rt->exp_slot[k] = -1;
                    }
                    arq_slot_add_active_any(rt, jb.slot_id, -1);
                    arq_slot_push_free_any(rt, jb.slot_id);
                }
            }
            rt->a_jobs.clear();
            pthread_mutex_lock(&rt->bg_mu);
            rt->a_bg_busy = 0;
            rt->a_bg_done = 0;
            pthread_mutex_unlock(&rt->bg_mu);
        }
    }
    return 0;
}

static int arq_reap_and_harvest(k31_model* m, arq_runtime* rt, cudaStream_t compute_s, int* out_changed) {
    // 1. Reclaim quarantined slots whose >= 1-step isolation period has elapsed
    if (!rt->quarantine.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < rt->quarantine.size(); i++) {
            if (rt->quarantine[i].release_step <= rt->stat_steps) {
                arq_slot_push_free_any(rt, rt->quarantine[i].slot_id);
            } else {
                rt->quarantine[w++] = rt->quarantine[i];
            }
        }
        rt->quarantine.resize(w);
    }
    return arq_harvest_ready_uploads_only(m, rt, compute_s, out_changed);
}

extern int s8_tier_is_x2_evicting(const s8_tier_model* S, int L, int e);

static int arq_compute_dyn_promote(arq_runtime* rt, int M_rows, int is_pf_wave) {
    const int base_cap = std::max(1, rt->promote_per_step);
    const int max_cap  = std::max(base_cap, std::min(64, std::min(rt->n_stage_slots, rt->max_promote_per_step)));
    if (!rt->dyn_promote_on || max_cap <= base_cap) {
        rt->cur_dyn_promote = base_cap;
        return base_cap;
    }
    double io_ms = 0.60;
    pthread_mutex_lock(&rt->bg_mu);
    io_ms = std::max(0.20, rt->ema_io_exp_ms);
    pthread_mutex_unlock(&rt->bg_mu);

    int want = base_cap;
    if (is_pf_wave || M_rows >= 256) {
        if (M_rows >= 1024) {
            want = max_cap;
        } else {
            const double f = std::max(0.0, std::min(1.0, (double)(M_rows - 128) / 896.0));
            want = base_cap + (int)llround(f * (double)(max_cap - base_cap));
        }
    } else {
        const double ref_step_ms = (rt->world == 4) ? 40.0 : 32.0;
        const double step_ratio = (ref_step_ms > 1.0) ? (rt->ema_step_ms / ref_step_ms) : 1.0;
        int time_bonus = 0;
        if (step_ratio > 1.06) {
            time_bonus = (int)llround((step_ratio - 1.0) * (double)base_cap);
        }
        int pos_bonus = 0;
        if (rt->cur_kv_pos >= 8192) {
            const double pf = std::min(1.0, (double)(rt->cur_kv_pos - 8192) / 122880.0);
            pos_bonus = (int)llround(pf * (double)(max_cap - base_cap));
        }
        const int m_bonus = (M_rows > 1) ? std::min(max_cap - base_cap, (M_rows - 1) * 2) : 0;
        want = base_cap + std::max(time_bonus, pos_bonus) + m_bonus;
        if (want > max_cap) want = max_cap;
        const int io_fit = (int)(0.85 * rt->ema_step_ms / io_ms);
        want = std::min(want, std::max(base_cap, io_fit));
    }
    if (want < base_cap) want = base_cap;
    if (want > max_cap) want = max_cap;
    rt->cur_dyn_promote = want;
    return want;
}

static int arq_schedule_promotions_impl(k31_model* m, arq_runtime* rt, cudaStream_t compute_s, int* out_changed, int allow_in_2pass_pf = 0, int eff_promote_cap = 0) {
    if (eff_promote_cap <= 0) eff_promote_cap = (rt->cur_dyn_promote > 0) ? rt->cur_dyn_promote : rt->promote_per_step;
    eff_promote_cap = std::max(1, std::min(eff_promote_cap, std::min(64, rt->n_stage_slots)));
    rt->cur_dyn_promote = eff_promote_cap;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;

    auto retire_slot = [&](int32_t sid) {
        if (rt->async_mode && !s8_tier_2pass_is_active()) {
            arq_quarantine_item qi = {sid, rt->stat_steps + 1};
            rt->quarantine.push_back(qi);
        } else {
            arq_slot_push_free_any(rt, sid);
        }
    };

    const bool block_tp2 = (s8_tier_2pass_is_active() && !allow_in_2pass_pf);
    if (block_tp2 || (rt->pending_cold.empty() && rt->pending_upg.empty()) || (rt->async_mode && rt->a_bg_busy)) {
        if (block_tp2) {
            for (const auto& cd : rt->pending_cold) rt->in_pending[(size_t)cd.layer * K31_E + (size_t)cd.expert] = 0;
            rt->pending_cold.clear();
            for (const auto& cd : rt->pending_upg) rt->in_pending_upg[(size_t)cd.layer * K31_E + (size_t)cd.expert] = 0;
            rt->pending_upg.clear();
        }
        return 0;
    }

    const int min_age = arq_get_min_age(rt);
    const float evict_ratio = arq_get_evict_ratio(rt);
    const float admit_score = arq_get_admit_score(rt);
    int scheduled = 0;

    auto record_evict_stats = [&](int32_t vi, float incoming_sc) {
        const arq_exp_slot& vent = rt->eslots[(size_t)vi];
        if (sp_on && (size_t)vi < sp->slot_from_init.size() && sp->slot_from_init[(size_t)vi]) {
            sp->slot_from_init[(size_t)vi] = 0;
            sp->init_evicted++;
        } else {
            const uint32_t sh = vent.post_step_hits;
            if (sh == 0) rt->stat_ev_0h++;
            else if (sh == 1) rt->stat_ev_1h++;
            else if (sh <= 4) rt->stat_ev_2_4h++;
            else rt->stat_ev_5ph++;
            rt->stat_ev_sum_sh += sh;
            rt->stat_ev_sum_rh += vent.post_row_hits;
            rt->stat_ev_sum_life += (rt->stat_steps >= vent.promoted_step) ? (rt->stat_steps - vent.promoted_step) : 0;
            rt->stat_ev_in_sc_sum += (double)incoming_sc;
            rt->stat_ev_vic_sc_sum += (double)vent.priority;
        }
    };

    auto pick_weaker_slot = [&](int32_t a, int32_t b) -> int32_t {
        if (a < 0) return b;
        if (b < 0) return a;
        const arq_exp_slot& ea = rt->eslots[(size_t)a];
        const arq_exp_slot& eb = rt->eslots[(size_t)b];
        if (eb.priority < ea.priority || (eb.priority == ea.priority && eb.last_step < ea.last_step)) return b;
        return a;
    };

    auto acquire_r1_slot_for = [&](int L, float incoming_sc, int32_t* out_slot_id) -> int {
        *out_slot_id = -1;
        const int sub_id = (L - 1) & 15;
        if (rt->n_active_r1 < rt->resident_cap_r1 && !rt->free_r1_slots.empty()) {
            const int32_t sid = rt->free_r1_slots.back();
            rt->free_r1_slots.pop_back();
            arq_slot_add_active_any(rt, sid, +1);
            *out_slot_id = sid;
            return 0;
        }
        if (rt->fkv_on && rt->fkv_sub[sub_id].active_r1 < rt->fkv_sub[sub_id].res_cap_r1) {
            const int32_t fsid = arq_fkv_pop_free(rt, sub_id, 0);
            if (fsid >= 0) {
                arq_slot_add_active_any(rt, fsid, +1);
                *out_slot_id = fsid;
                return 0;
            }
        }
        const int32_t vi_p = (!rt->async_mode || !rt->free_r1_slots.empty())
            ? arq_pick_tier_victim(rt, rt->dyn_r1_slots, min_age) : -1;
        const int32_t vi_f = (rt->fkv_on && (!rt->async_mode || arq_fkv_has_clean_free(rt, sub_id, 0)))
            ? arq_pick_tier_victim(rt, rt->fkv_sub[sub_id].all_r1_slots, min_age) : -1;
        const int32_t vi = pick_weaker_slot(vi_p, vi_f);
        if (vi < 0 || incoming_sc < evict_ratio * rt->eslots[(size_t)vi].priority) return 0;
        const bool vi_is_fkv = arq_slot_is_fkv(rt, vi) != 0;
        if (rt->async_mode) {
            if (!vi_is_fkv && rt->free_r1_slots.empty()) return 0;
            if (vi_is_fkv && !arq_fkv_has_clean_free(rt, sub_id, 0)) return 0;
        }
        const int vL = rt->eslots[(size_t)vi].layer, ve = rt->eslots[(size_t)vi].expert;
        const size_t vk = (size_t)vL * K31_E + (size_t)ve;
        record_evict_stats(vi, incoming_sc);
        if (arq_patch_rtab_expert(rt, vL, ve, -1, 0, 1, compute_s) != K31_ARQ_OK) return -1;
        rt->exp_slot[vk] = -1;
        rt->exp_resident[vk] = 0;
        rt->exp_hits[vk] = 0;
        rt->eslots[(size_t)vi].used = 0;
        arq_slot_add_active_any(rt, vi, -1);
        rt->stat_evictions++;
        if (out_changed) *out_changed = 1;
        retire_slot(vi);
        int32_t sid = -1;
        if (!vi_is_fkv) {
            if (!rt->free_r1_slots.empty()) { sid = rt->free_r1_slots.back(); rt->free_r1_slots.pop_back(); }
        } else {
            sid = arq_fkv_pop_free(rt, sub_id, 0);
        }
        if (sid >= 0) {
            arq_slot_add_active_any(rt, sid, +1);
            *out_slot_id = sid;
        }
        return 0;
    };

    static int max_joint_step = -1;
    if (max_joint_step < 0) {
        const char* je = getenv("K31_ARQ_JOINT_PER_STEP");
        max_joint_step = (je && *je) ? std::max(0, atoi(je)) : 6;
    }
    int joint_sched = 0;
    const int tot_res_cap_r2 = rt->resident_cap_r2 + (rt->fkv_on ? rt->fkv_res_cap_r2 : 0);
    const int tot_res_cap_r1 = rt->resident_cap_r1 + (rt->fkv_on ? rt->fkv_res_cap_r1 : 0);

    // 4A. Refresh & schedule Tier-2 (4-bit Direct R2) upgrades (3b -> 4b) and Direct R2 Fast-Track (2b -> 4b / 1b -> 2b+4b Joint)
    if (tot_res_cap_r2 > 0) {
        const int fast_r2_on = !(getenv("K31_ARQ_DIRECT_R2_FASTTRACK") && atoi(getenv("K31_ARQ_DIRECT_R2_FASTTRACK")) == 0);
        const bool perm_r2_can_ev = (!rt->async_mode || !rt->free_r2_slots.empty());
        const int32_t vi_r2_peek = (fast_r2_on && rt->n_active_r2 >= rt->resident_cap_r2 && perm_r2_can_ev)
            ? arq_pick_tier_victim(rt, rt->dyn_r2_slots, min_age) : -1;
        const float perm_r2_thresh = (vi_r2_peek >= 0)
            ? std::max(admit_score, evict_ratio * rt->eslots[(size_t)vi_r2_peek].priority) : 1e30f;
        float sub_r2_thresh[16];
        for (int s = 0; s < 16; s++) {
            sub_r2_thresh[s] = perm_r2_thresh;
            if (fast_r2_on && rt->fkv_on && rt->fkv_sub[s].active_r2 >= rt->fkv_sub[s].res_cap_r2 &&
                (!rt->async_mode || arq_fkv_has_clean_free(rt, s, 1))) {
                const int32_t vf = arq_pick_tier_victim(rt, rt->fkv_sub[s].all_r2_slots, min_age);
                if (vf >= 0) {
                    const float tf = std::max(admit_score, evict_ratio * rt->eslots[(size_t)vf].priority);
                    if (tf < sub_r2_thresh[s]) sub_r2_thresh[s] = tf;
                }
            }
        }

        std::vector<arq_cand> r2_cands;
        for (size_t i = 0; i < rt->pending_upg.size(); i++) {
            const size_t k = (size_t)rt->pending_upg[i].layer * K31_E + (size_t)rt->pending_upg[i].expert;
            rt->in_pending_upg[k] = 0;
            if (rt->exp_resident[k] == 1 && rt->exp_slot[k] >= 0 && !rt->exp_upg_inflight[k] && (rt->exp_avail[k] & 2u)) {
                r2_cands.push_back({rt->pending_upg[i].layer, rt->pending_upg[i].expert, rt->exp_score[k]});
            }
        }
        rt->pending_upg.clear();
        for (size_t i = 0; i < rt->pending_cold.size(); i++) {
            const int cL = rt->pending_cold[i].layer, ce = rt->pending_cold[i].expert;
            const size_t k = (size_t)cL * K31_E + (size_t)ce;
            // Cold 2-bit experts promote directly to 4-bit Direct R2 when free R2 slots exist, R1 is absent, OR score beats lowest R2 victim!
            if (rt->exp_slot[k] == -1 && (rt->exp_avail[k] & 2u)) {
                const int sub_id = (cL - 1) & 15;
                const bool fkv_open = (rt->fkv_on && rt->fkv_sub[sub_id].active_r2 < rt->fkv_sub[sub_id].res_cap_r2 &&
                                       arq_fkv_has_clean_free(rt, sub_id, 1));
                const bool direct_open = (rt->n_active_r2 < rt->resident_cap_r2 || fkv_open || tot_res_cap_r1 == 0 || !(rt->exp_avail[k] & 1u));
                const bool direct_fast = (fast_r2_on && sub_r2_thresh[sub_id] < 1e29f &&
                                          (int)rt->exp_hits[k] >= rt->admit_min_hits && rt->exp_score[k] >= sub_r2_thresh[sub_id]);
                if (direct_open || direct_fast) {
                    r2_cands.push_back({cL, ce, rt->exp_score[k]});
                }
            }
        }
        if (!r2_cands.empty()) {
            std::sort(r2_cands.begin(), r2_cands.end(), arq_cand_cmp_desc);
            const int fkv_r2_spare = rt->fkv_on ? std::max(0, (rt->fkv_usable_r2 - rt->fkv_res_cap_r2) / 2) : 0;
            const int r2_spare_cap = std::max(1, (rt->cap_r2 - rt->resident_cap_r2) / 2 + fkv_r2_spare);
            const int max_r2_raw = (tot_res_cap_r1 > 0 && eff_promote_cap > 2) ? ((eff_promote_cap * 3 + 3) / 4) : eff_promote_cap;
            const int max_r2_step = rt->async_mode ? std::min(max_r2_raw, r2_spare_cap) : max_r2_raw;
            int r2_sched = 0;
            for (size_t ci = 0; ci < r2_cands.size() && scheduled < eff_promote_cap && r2_sched < max_r2_step; ci++) {
                const int L = r2_cands[ci].layer, e = r2_cands[ci].expert;
                const int sub_id = (L - 1) & 15;
                bool is_joint_x2 = false;
                if (m->s8 && m->s8->is_x1_mode) {
                    if (s8_tier_is_x2_evicting(m->s8, L, e)) continue;
                    if (!s8_tier_is_x2_resident(m->s8, L, e)) {
                        if (!rt->async_mode || joint_sched >= max_joint_step || !s8_tier_is_x2_promoting(m->s8, L, e)) continue;
                        is_joint_x2 = true;
                    }
                }
                const float sc = r2_cands[ci].score;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const int is_upg = (!is_joint_x2 && rt->exp_resident[k] == 1 && rt->exp_slot[k] >= 0 &&
                                    (size_t)rt->exp_slot[k] < rt->eslots.size() && !rt->eslots[(size_t)rt->exp_slot[k]].is_k2);
                if (!is_upg && rt->exp_slot[k] != -1) continue;
                if (is_upg && rt->exp_upg_inflight[k]) continue;

                int demote_vL = -1, demote_ve = -1;
                float demote_sc = 0.0f;
                int32_t slot_id = -1;

                if (rt->n_active_r2 < rt->resident_cap_r2 && !rt->free_r2_slots.empty()) {
                    slot_id = rt->free_r2_slots.back();
                    rt->free_r2_slots.pop_back();
                    arq_slot_add_active_any(rt, slot_id, +1);
                } else if (rt->fkv_on && rt->fkv_sub[sub_id].active_r2 < rt->fkv_sub[sub_id].res_cap_r2) {
                    slot_id = arq_fkv_pop_free(rt, sub_id, 1);
                    if (slot_id >= 0) arq_slot_add_active_any(rt, slot_id, +1);
                }

                if (slot_id < 0) {
                    if (sc < admit_score) break;
                    if ((int)rt->exp_hits[k] < rt->admit_min_hits) continue;
                    const int32_t vi_p = (!rt->async_mode || !rt->free_r2_slots.empty())
                        ? arq_pick_tier_victim(rt, rt->dyn_r2_slots, min_age) : -1;
                    const int32_t vi_f = (rt->fkv_on && (!rt->async_mode || arq_fkv_has_clean_free(rt, sub_id, 1)))
                        ? arq_pick_tier_victim(rt, rt->fkv_sub[sub_id].all_r2_slots, min_age) : -1;
                    const int32_t vi = pick_weaker_slot(vi_p, vi_f);
                    if (vi < 0 || sc < evict_ratio * rt->eslots[(size_t)vi].priority) {
                        if (!rt->fkv_on) break;
                        continue;
                    }
                    const bool vi_is_fkv = arq_slot_is_fkv(rt, vi) != 0;
                    if (rt->async_mode) {
                        if (!vi_is_fkv && rt->free_r2_slots.empty()) { if (!rt->fkv_on) break; else continue; }
                        if (vi_is_fkv && !arq_fkv_has_clean_free(rt, sub_id, 1)) continue;
                    }

                    const arq_exp_slot& vent = rt->eslots[(size_t)vi];
                    const int vL = vent.layer, ve = vent.expert;
                    const size_t vk = (size_t)vL * K31_E + (size_t)ve;
                    const float vpr = vent.priority;
                    record_evict_stats(vi, sc);
                    if (arq_patch_rtab_expert(rt, vL, ve, -1, 0, 1, compute_s) != K31_ARQ_OK) return -1;
                    rt->exp_slot[vk] = -1;
                    rt->exp_resident[vk] = 0;
                    rt->eslots[(size_t)vi].used = 0;
                    arq_slot_add_active_any(rt, vi, -1);
                    if (out_changed) *out_changed = 1;
                    retire_slot(vi);
                    if (tot_res_cap_r1 > 0 && (rt->exp_avail[vk] & 1u) && vpr >= 0.5f * admit_score) {
                        demote_vL = vL; demote_ve = ve; demote_sc = vpr;
                    } else {
                        rt->exp_hits[vk] = 0;
                        rt->stat_evictions++;
                    }

                    if (!vi_is_fkv) {
                        if (!rt->free_r2_slots.empty()) { slot_id = rt->free_r2_slots.back(); rt->free_r2_slots.pop_back(); }
                    } else {
                        slot_id = arq_fkv_pop_free(rt, sub_id, 1);
                    }
                    if (slot_id >= 0) arq_slot_add_active_any(rt, slot_id, +1);
                }

                if (slot_id < 0) {
                    if (!rt->fkv_on) break;
                    continue;
                }
                const int32_t old_r1 = is_upg ? rt->exp_slot[k] : -1;

                if (rt->async_mode) {
                    if (is_upg) rt->exp_upg_inflight[k] = 1;
                    else rt->exp_slot[k] = -2;
                    arq_async_job jb = {L, e, slot_id, 1, old_r1, 0, sc, 0, 0};
                    rt->a_jobs.push_back(jb);
                    scheduled++;
                    r2_sched++;
                    if (is_joint_x2) { joint_sched++; g_arq_joint_sched++; }
                } else {
                    size_t rb = 0;
                    if (arq_upload_expert_slot(rt, L, e, slot_id, scheduled, 1, compute_s, &rb) != K31_ARQ_OK ||
                        arq_patch_rtab_expert(rt, L, e, slot_id, 1, 1, compute_s) != K31_ARQ_OK) {
                        arq_slot_add_active_any(rt, slot_id, -1);
                        arq_slot_push_free_any(rt, slot_id);
                        return -1;
                    }
                    if (old_r1 >= 0) {
                        rt->eslots[(size_t)old_r1].used = 0;
                        arq_slot_add_active_any(rt, old_r1, -1);
                        arq_slot_push_free_any(rt, old_r1);
                        rt->stat_upgrades_r2++;
                    } else {
                        rt->stat_promotes++;
                    }
                    rt->exp_slot[k] = slot_id;
                    rt->exp_resident[k] = 2;
                    if (sp_on && (size_t)slot_id < sp->slot_from_init.size()) sp->slot_from_init[(size_t)slot_id] = 0;
                    const int32_t u1b = rt->eslots[(size_t)slot_id].u1_base;
                    rt->eslots[(size_t)slot_id] = {L, e, u1b, 1, 0, 1, sc, rt->stat_steps, rt->stat_steps, 0, 0, 0};
                    rt->stat_bytes_read += rb;
                    if (out_changed) *out_changed = 1;
                    scheduled++;
                    r2_sched++;
                }

                // Queue evicted 4-bit victim into pending_cold so it competes fairly by score against incoming active-turn 2b->3b candidates in 4B!
                if (demote_vL >= 0) {
                    const size_t vk = (size_t)demote_vL * K31_E + (size_t)demote_ve;
                    rt->stat_evictions++;
                    const bool x2_still_ok = !(m->s8 && m->s8->is_x1_mode) ||
                                             (s8_tier_is_x2_resident(m->s8, demote_vL, demote_ve) &&
                                              !s8_tier_is_x2_evicting(m->s8, demote_vL, demote_ve));
                    if (rt->exp_slot[vk] == -1 && (rt->exp_avail[vk] & 1u) && x2_still_ok && demote_sc >= admit_score) {
                        if (rt->exp_hits[vk] < (uint32_t)rt->admit_min_hits) rt->exp_hits[vk] = (uint32_t)rt->admit_min_hits;
                        if (!rt->in_pending[vk]) {
                            rt->in_pending[vk] = 1;
                            rt->pending_cold.push_back({demote_vL, demote_ve, demote_sc});
                        }
                    } else {
                        rt->exp_hits[vk] = 0;
                    }
                }
            }
        }
    } else {
        for (size_t i = 0; i < rt->pending_upg.size(); i++) {
            rt->in_pending_upg[(size_t)rt->pending_upg[i].layer * K31_E + (size_t)rt->pending_upg[i].expert] = 0;
        }
        rt->pending_upg.clear();
    }

    // 4B. Refresh & schedule Tier-1 (3-bit R1) cold promotions (2b -> 3b)
    if (tot_res_cap_r1 > 0 && scheduled < eff_promote_cap && !rt->pending_cold.empty()) {
        size_t wc = 0;
        for (size_t i = 0; i < rt->pending_cold.size(); i++) {
            const size_t k = (size_t)rt->pending_cold[i].layer * K31_E + (size_t)rt->pending_cold[i].expert;
            if (rt->exp_slot[k] != -1 || !(rt->exp_avail[k] & 1u)) {
                rt->in_pending[k] = 0;
                continue;
            }
            rt->pending_cold[i].score = rt->exp_score[k];
            rt->pending_cold[wc++] = rt->pending_cold[i];
        }
        rt->pending_cold.resize(wc);
        if (!rt->pending_cold.empty()) {
            std::sort(rt->pending_cold.begin(), rt->pending_cold.end(), arq_cand_cmp_desc);
            const int fkv_r1_spare = rt->fkv_on ? std::max(0, (rt->fkv_usable_r1 - rt->fkv_res_cap_r1) / 2) : 0;
            const int r1_spare_cap = std::max(1, (rt->cap_r1 - rt->resident_cap_r1) / 2 + fkv_r1_spare);
            int r1_sched = 0;
            for (size_t ci = 0; ci < rt->pending_cold.size() && scheduled < eff_promote_cap && (!rt->async_mode || r1_sched < r1_spare_cap); ci++) {
                const int L = rt->pending_cold[ci].layer, e = rt->pending_cold[ci].expert;
                const int sub_id = (L - 1) & 15;
                bool is_joint_x2 = false;
                if (m->s8 && m->s8->is_x1_mode) {
                    if (s8_tier_is_x2_evicting(m->s8, L, e)) continue;
                    if (!s8_tier_is_x2_resident(m->s8, L, e)) {
                        if (!rt->async_mode || joint_sched >= max_joint_step || !s8_tier_is_x2_promoting(m->s8, L, e)) continue;
                        is_joint_x2 = true;
                    }
                }
                const float sc = rt->pending_cold[ci].score;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                if (rt->exp_slot[k] != -1) continue;

                const bool any_open_r1 = (rt->n_active_r1 < rt->resident_cap_r1 && !rt->free_r1_slots.empty()) ||
                                         (rt->fkv_on && rt->fkv_sub[sub_id].active_r1 < rt->fkv_sub[sub_id].res_cap_r1 &&
                                          arq_fkv_has_clean_free(rt, sub_id, 0));
                if (!any_open_r1) {
                    if (sc < admit_score) break;
                    if ((int)rt->exp_hits[k] < rt->admit_min_hits) continue;
                }
                int32_t slot_id = -1;
                if (acquire_r1_slot_for(L, sc, &slot_id) < 0) return -1;
                if (slot_id < 0) {
                    if (!rt->fkv_on) break;
                    continue;
                }

                if (rt->async_mode) {
                    rt->exp_slot[k] = -2;
                    arq_async_job jb = {L, e, slot_id, 0, -1, 0, sc, 0, 0};
                    rt->a_jobs.push_back(jb);
                    scheduled++;
                    r1_sched++;
                    if (is_joint_x2) { joint_sched++; g_arq_joint_sched++; }
                } else {
                    size_t rb = 0;
                    if (arq_upload_expert_slot(rt, L, e, slot_id, scheduled, 0, compute_s, &rb) != K31_ARQ_OK ||
                        arq_patch_rtab_expert(rt, L, e, slot_id, 0, 1, compute_s) != K31_ARQ_OK) {
                        arq_slot_add_active_any(rt, slot_id, -1);
                        arq_slot_push_free_any(rt, slot_id);
                        return -1;
                    }
                    rt->exp_slot[k] = slot_id;
                    rt->exp_resident[k] = 1;
                    if (sp_on && (size_t)slot_id < sp->slot_from_init.size()) sp->slot_from_init[(size_t)slot_id] = 0;
                    const int32_t u1b = rt->eslots[(size_t)slot_id].u1_base;
                    rt->eslots[(size_t)slot_id] = {L, e, u1b, 1, 0, 0, sc, rt->stat_steps, rt->stat_steps, 0, 0, 0};
                    rt->stat_promotes++;
                    rt->stat_bytes_read += rb;
                    if (out_changed) *out_changed = 1;
                    scheduled++;
                }
            }
        }
    }

    // Keep top unscheduled high-score candidates across steps instead of dropping demand when Step Cap is exceeded!
    {
        size_t keep_n = 0;
        for (size_t i = 0; i < rt->pending_cold.size(); i++) {
            const int cL = rt->pending_cold[i].layer, ce = rt->pending_cold[i].expert;
            const size_t ck = (size_t)cL * K31_E + (size_t)ce;
            const bool x2_ok = !(m->s8 && m->s8->is_x1_mode) ||
                               s8_tier_is_x2_resident(m->s8, cL, ce) ||
                               s8_tier_is_x2_promoting(m->s8, cL, ce);
            if (rt->exp_slot[ck] == -1 && x2_ok && rt->exp_score[ck] >= 0.65f * admit_score && keep_n < 256) {
                rt->pending_cold[keep_n++] = {cL, ce, rt->exp_score[ck]};
            } else {
                rt->in_pending[ck] = 0;
            }
        }
        rt->pending_cold.resize(keep_n);
    }

    if (rt->async_mode) {
        if (!rt->a_jobs.empty()) {
            pthread_mutex_lock(&rt->bg_mu);
            rt->a_bg_busy = 1;
            rt->a_bg_done = 0;
            pthread_cond_signal(&rt->bg_cv);
            pthread_mutex_unlock(&rt->bg_mu);
        }
    } else if (scheduled > 0) {
        if (cudaStreamSynchronize(compute_s) != cudaSuccess) return -1;
    }
    return 0;
}

void arq_on_x2_committed(k31_model* m, int layer, int expert) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return;
    if (layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return;
    if (s8_tier_2pass_in_draft() || s8_tier_2pass_in_verify()) return;
    arq_runtime* rt = m->arq;
    if (!rt->layer_mask[layer]) return;
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (!rt->exp_avail[k] || rt->exp_slot[k] != -1 || rt->in_pending[k]) return;
    if (rt->exp_score[k] > 0.0f) {
        rt->in_pending[k] = 1;
        rt->pending_cold.push_back({layer, expert, rt->exp_score[k]});
    }
}

void arq_on_x2_promoting_joint(k31_model* m, int layer, int expert) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return;
    if (layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return;
    if (s8_tier_2pass_is_active()) return;
    arq_runtime* rt = m->arq;
    if (!rt->async_mode || !rt->layer_mask[layer]) return;
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (!rt->exp_avail[k] || rt->exp_slot[k] != -1 || rt->in_pending[k]) return;
    if (rt->exp_score[k] > 0.0f) {
        rt->in_pending[k] = 1;
        rt->pending_cold.push_back({layer, expert, rt->exp_score[k]});
    }
}

int arq_2pass_drain_bg(k31_model* m, cudaStream_t compute_s);

void arq_set_context_pos(k31_model* m, int kv_pos) {
    if (!m || !m->arq) return;
    if (kv_pos >= 0) m->arq->cur_kv_pos = kv_pos;
}

int arq_schedule_from_prefill(k31_model* m, cudaStream_t compute_s, int M_rows) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return 0;
    if (s8_tier_2pass_in_draft() || s8_tier_2pass_in_verify()) return 0;
    arq_runtime* rt = m->arq;
    const int in_tp2 = s8_tier_2pass_is_active();
    if (in_tp2) {
        if (arq_2pass_drain_bg(m, compute_s) < 0) return -1;
    }
    const int eff_cap = arq_compute_dyn_promote(rt, M_rows > 0 ? M_rows : 2048, 1);
    int changed_residency = 0;
    const int waves = in_tp2 ? 2 : 1;
    for (int w = 0; w < waves; w++) {
        rt->stat_steps++;
        if (arq_reap_and_harvest(m, rt, compute_s, &changed_residency) != 0) return -1;
        if (arq_schedule_promotions_impl(m, rt, compute_s, &changed_residency, in_tp2 ? 1 : 0, eff_cap) != 0) return -1;
        if (in_tp2) {
            if (arq_2pass_drain_bg(m, compute_s) < 0) return -1;
            if (rt->pending_cold.empty() && rt->pending_upg.empty()) break;
        }
    }
    if (changed_residency) arq_write_live_snapshot(rt);
    return 0;
}

void arq_boost_from_prefill_g2(k31_model* m, const float* h_g2_93x896, const uint32_t* h_cnt_93x896, int L_lo, int L_hi);

int arq_on_prefill_wave(k31_model* m, uint32_t* d_lm_cnt, int M_rows, int kv_pos, cudaStream_t compute_s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE || !d_lm_cnt || M_rows <= 0) return 0;
    if (m->s8 && m->s8->is_x1_mode) return 0;
    if (s8_tier_2pass_in_draft() || s8_tier_2pass_in_verify()) return 0;
    arq_runtime* rt = m->arq;
    if (kv_pos >= 0) rt->cur_kv_pos = kv_pos;
    const size_t n = (size_t)K31_LAYERS * (size_t)K31_E;
    if (rt->h_pf_cnt.size() < n) rt->h_pf_cnt.assign(n, 0u);
    if (cudaMemcpy(rt->h_pf_cnt.data(), d_lm_cnt, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemsetAsync(d_lm_cnt, 0, n * sizeof(uint32_t), compute_s) != cudaSuccess) {
        return -1;
    }
    rt->stat_steps++;
    rt->stat_pf_waves++;
    int changed_residency = 0;
    if (arq_reap_and_harvest(m, rt, compute_s, &changed_residency) != 0) return -1;

    const float wave_decay = powf(0.985f, std::min(8.0f, std::max(1.0f, (float)M_rows / 256.0f)));
    for (size_t k = K31_E; k < rt->exp_score.size(); k++) {
        if (k < rt->exp_pinned.size() && rt->exp_pinned[k]) continue;
        rt->exp_score[k] *= wave_decay;
    }
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        if (sl >= 0 && (size_t)sl < rt->eslots.size() && rt->eslots[(size_t)sl].used && !rt->eslots[(size_t)sl].pinned) {
            const size_t k = (size_t)rt->eslots[(size_t)sl].layer * K31_E + (size_t)rt->eslots[(size_t)sl].expert;
            rt->eslots[(size_t)sl].priority = rt->exp_score[k];
        }
    }

    arq_boost_from_prefill_g2(m, nullptr, rt->h_pf_cnt.data(), 1, K31_LAYERS - 1);
    const int eff_cap = arq_compute_dyn_promote(rt, M_rows, 1);
    if (arq_schedule_promotions_impl(m, rt, compute_s, &changed_residency, 0, eff_cap) != 0) return -1;
    if (changed_residency) arq_write_live_snapshot(rt);
    return 0;
}

int arq_on_step_end(k31_model* m, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s,
                    const uint16_t* xl_wlog, uint32_t accepted_row_mask) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE || !xl_log || M_rows <= 0) return 0;
    if (s8_tier_2pass_in_draft()) return 0;
    arq_runtime* rt = m->arq;
    const double now_ts = arq_mono_ms();
    if (rt->last_step_ts_ms > 0.0) {
        const double dt_ms = now_ts - rt->last_step_ts_ms;
        if (dt_ms >= 10.0 && dt_ms <= 350.0) {
            rt->ema_step_ms = 0.85 * rt->ema_step_ms + 0.15 * dt_ms;
        }
    }
    rt->last_step_ts_ms = now_ts;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    if (M_rows > 16) M_rows = 16;
    rt->stat_steps++;
    int changed_residency = 0;

    if (arq_reap_and_harvest(m, rt, compute_s, &changed_residency) != 0) return -1;

    // 3. O(1) score decay & 3-tier hit/miss accounting across committed/accepted rows
    for (size_t i = 0; i < rt->exp_score.size(); i++) rt->exp_score[i] *= 0.98f;
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        if (rt->eslots[(size_t)sl].used) {
            const size_t k = (size_t)rt->eslots[(size_t)sl].layer * K31_E + (size_t)rt->eslots[(size_t)sl].expert;
            rt->eslots[(size_t)sl].priority = rt->exp_score[k];
        }
    }

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        for (int r = 0; r < M_rows; r++) {
            if (((accepted_row_mask >> r) & 1u) == 0u) continue;
            const uint16_t* row = xl_log + ((size_t)L * 16 + (size_t)r) * K31_TOPK;
            const uint16_t* wrow = xl_wlog ? (xl_wlog + ((size_t)L * 16 + (size_t)r) * K31_TOPK) : nullptr;
            for (int kk = 0; kk < K31_TOPK; kk++) {
                const int e = (int)row[kk];
                if (e >= K31_E) continue;
                const size_t k = (size_t)L * K31_E + (size_t)e;
                const uint8_t res_tier = rt->exp_resident[k];
                const bool is_1b_now = (m->s8 && m->s8->is_x1_mode && res_tier == 0 && !s8_tier_is_x2_resident(m->s8, L, e));
                if (res_tier == 2) rt->stat_hits_r2++;
                else if (res_tier == 1) rt->stat_hits_r1++;
                else if (is_1b_now) rt->stat_hits_1b++;
                else rt->stat_hits_base++;

                if (!rt->exp_avail[k]) continue;
                float rw_f = 1.0f / 16.0f;
                float w2_mult = 1.0f;
                uint32_t hit_inc = 1u;
                if (wrow) {
                    rw_f = __half2float(__ushort_as_half(wrow[kk]));
                    w2_mult = std::min(8.0f, std::max(0.08f, rw_f * rw_f * 128.0f));
                    hit_inc = (rw_f >= 0.11f) ? 2u : ((rw_f >= 0.025f) ? 1u : 0u);
                }
                const float kl_m = (sp_on && k < sp->kl_w.size()) ? sp->kl_w[k] : (sp_on ? sp->w_hit[k] : 1.0f);
                rt->exp_score[k] += kl_m * w2_mult;
                rt->exp_hits[k] += hit_inc;
                if (is_1b_now) {
                    if (m->s8 && rt->async_mode && s8_tier_is_x2_promoting(m->s8, L, e) &&
                        rt->exp_slot[k] == -1 && !rt->in_pending[k] && rt->exp_avail[k]) {
                        rt->in_pending[k] = 1;
                        rt->pending_cold.push_back({L, e, rt->exp_score[k]});
                    }
                    continue;
                }
                const int32_t sl = rt->exp_slot[k];
                if (sl >= 0) {
                    rt->stat_hits++;
                    arq_exp_slot& ent = rt->eslots[(size_t)sl];
                    if (ent.pinned) {
                        rt->stat_pin_hits++;
                    } else {
                        if (sp_on && (size_t)sl < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sl])
                            rt->stat_pin_hits++;
                        else
                            rt->stat_dyn_hits++;
                        ent.post_row_hits++;
                        if (ent.last_hit_step != rt->stat_steps) {
                            ent.post_step_hits++;
                            ent.last_hit_step = rt->stat_steps;
                        }
                    }
                    ent.priority = rt->exp_score[k];
                    ent.last_step = rt->stat_steps;
                    // If currently at 3-bit and 4-bit tier exists, consider for 3b->4b upgrade!
                    if (!ent.is_k2 && rt->resident_cap_r2 > 0 && (rt->exp_avail[k] & 2u) &&
                        !rt->exp_upg_inflight[k] && !rt->in_pending_upg[k]) {
                        rt->in_pending_upg[k] = 1;
                        arq_cand cd = {L, e, rt->exp_score[k]};
                        rt->pending_upg.push_back(cd);
                    }
                } else if (sl == -4) {
                    // Resident in 2-pass Zone-2 cold-tail ARQ extension arena!
                    rt->stat_hits++;
                    rt->stat_dyn_hits++;
                } else {
                    rt->stat_misses++;
                    if (sl == -1 && !rt->in_pending[k]) {
                        rt->in_pending[k] = 1;
                        arq_cand cd = {L, e, rt->exp_score[k]};
                        rt->pending_cold.push_back(cd);
                    }
                }
            }
        }
    }

    const int eff_cap = arq_compute_dyn_promote(rt, M_rows, 0);
    if (arq_schedule_promotions_impl(m, rt, compute_s, &changed_residency, 0, eff_cap) != 0) return -1;

    if (changed_residency || (rt->stat_steps & 7u) == 0) arq_write_live_snapshot(rt);
    if (rt->rank == 0 && rt->log_every > 0 && (rt->stat_steps % (uint64_t)rt->log_every) == 0) {
        arq_print_stats(m, rt->rank);
    }
    return 0;
}

int arq_get_tier_stats(const k31_model* m, arq_tier_stats* out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!m || !m->arq) return 0;
    const arq_runtime* rt = m->arq;
    out->enabled     = 1;
    out->base_bits   = rt->base_bits;
    out->is_234      = rt->is_234;
    int nr2 = 0, nr1 = 0;
    for (size_t k = K31_E; k < rt->exp_resident.size(); k++) {
        if (rt->exp_resident[k] == 2) nr2++;
        else if (rt->exp_resident[k] == 1) nr1++;
    }
    out->n_total_exp = rt->n_total_elig_exp;
    out->n_r2_exp    = nr2;
    out->cap_r2_exp  = std::max(nr2, rt->resident_cap_r2 + (rt->fkv_on ? rt->fkv_res_cap_r2 : 0));
    out->n_r1_exp    = nr1;
    out->cap_r1_exp  = std::max(nr1, rt->resident_cap_r1 + (rt->fkv_on ? rt->fkv_res_cap_r1 : 0));
    out->n_base_exp  = std::max(0, rt->n_total_elig_exp - nr2 - nr1);
    out->hits_r2     = rt->stat_hits_r2;
    out->hits_r1     = rt->stat_hits_r1;
    out->hits_base   = rt->stat_hits_base;
    out->promotes    = rt->stat_promotes;
    out->upgrades    = rt->stat_upgrades_r2;
    out->demotes     = rt->stat_demotes_r1;
    out->evictions   = rt->stat_evictions;
    out->bytes_read  = rt->stat_bytes_read;
    out->crc64_ok    = rt->store.s8_crc_checked + (rt->n_halves == 2 ? rt->store_h1.s8_crc_checked : 0);
    return 1;
}

int arq_get_expert_bits(const k31_model* m, int layer, int expert) {
    if (!m || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return 0;
    const bool x1_mode = (m->s8 && m->s8->is_x1_mode);
    const int bb = (m->arq) ? m->arq->base_bits : (m->L[layer].moe ? m->L[layer].moe_dev.K : 0);
    if (!m->arq) {
        if (x1_mode) return s8_tier_is_x2_resident(m->s8, layer, expert) ? 2 : 1;
        return bb;
    }
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (k >= m->arq->exp_resident.size()) return x1_mode ? (s8_tier_is_x2_resident(m->s8, layer, expert) ? 2 : 1) : bb;
    const uint8_t r = m->arq->exp_resident[k];
    if (r == 2) return 4;
    if (r == 1) return bb + 1;
    if (x1_mode) return s8_tier_is_x2_resident(m->s8, layer, expert) ? 2 : 1;
    return bb;
}

int arq_expert_holds_residual(const k31_model* m, int layer, int expert) {
    if (!m || !m->arq || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return 0;
    const arq_runtime* rt = m->arq;
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (k < rt->exp_resident.size() && rt->exp_resident[k] != 0) return 1;
    if (k < rt->exp_slot.size() && rt->exp_slot[k] != -1) return 1; // includes -2 (in-flight async upload!)
    if (k < rt->exp_upg_inflight.size() && rt->exp_upg_inflight[k] != 0) return 1;
    return 0;
}

int arq_expert_has_inflight_bg(const k31_model* m, int layer, int expert) {
    if (!m || !m->arq || layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return 0;
    const arq_runtime* rt = m->arq;
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (k < rt->exp_slot.size() && rt->exp_slot[k] == -2) return 1;
    if (k < rt->exp_upg_inflight.size() && rt->exp_upg_inflight[k] != 0) return 1;
    return 0;
}

int arq_2pass_drain_bg(k31_model* m, cudaStream_t compute_s);
void arq_2pass_unbind_ext_expert(k31_model* m, int L, int e);

int arq_evict_expert(k31_model* m, int layer, int expert, cudaStream_t compute_s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE ||
        layer < 1 || layer >= K31_LAYERS || expert < 0 || expert >= K31_E) return 0;
    arq_runtime* rt = m->arq;
    const size_t k = (size_t)layer * K31_E + (size_t)expert;
    if (k >= rt->exp_slot.size()) return 0;
    if (rt->exp_slot[k] == -2 || (k < rt->exp_upg_inflight.size() && rt->exp_upg_inflight[k] != 0)) {
        if (arq_2pass_drain_bg(m, compute_s) < 0) return -1;
    }
    const int32_t sl = rt->exp_slot[k];
    if (sl == -4) {
        arq_2pass_unbind_ext_expert(m, layer, expert);
        if (arq_sync_rtab_layer(&rt->slice, layer, compute_s) != K31_ARQ_OK ||
            (rt->n_halves == 2 && arq_sync_rtab_layer(&rt->slice_h1, layer, compute_s) != K31_ARQ_OK))
            return -1;
        return 0;
    }
    if (sl < 0 && rt->exp_resident[k] == 0) return 0;
    if (arq_patch_rtab_expert(rt, layer, expert, -1, 0, 1, compute_s) != K31_ARQ_OK) return -1;
    if (sl >= 0 && (size_t)sl < rt->eslots.size()) {
        arq_softpin_state* sp = arq_sp_get(rt);
        if (sp && sp->enabled && (size_t)sl < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sl]) {
            sp->slot_from_init[(size_t)sl] = 0;
            sp->init_evicted++;
        }
        const uint8_t was_pinned = rt->eslots[(size_t)sl].pinned;
        rt->eslots[(size_t)sl].used = 0;
        rt->eslots[(size_t)sl].pinned = 0;
        if (k < rt->exp_pinned.size()) rt->exp_pinned[k] = 0;
        const bool use_quar = (rt->async_mode && !s8_tier_2pass_is_active());
        arq_slot_add_active_any(rt, sl, -1);
        if (use_quar) rt->quarantine.push_back({sl, rt->stat_steps + 1});
        else          arq_slot_push_free_any(rt, sl);
        if (was_pinned && sl < rt->cap_exp) {
            if (sl < rt->cap_r2) rt->dyn_r2_slots.push_back(sl);
            else                 rt->dyn_r1_slots.push_back(sl);
            rt->dyn_exp_slots.push_back(sl);
        }
    }
    rt->exp_slot[k] = -1;
    rt->exp_resident[k] = 0;
    rt->exp_hits[k] = 0;
    rt->stat_evictions++;
    return 0;
}

void arq_boost_from_prefill_g2(k31_model* m, const float* h_g2_93x896, const uint32_t* h_cnt_93x896, int L_lo, int L_hi) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return;
    arq_runtime* rt = m->arq;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    const int l0 = std::max(1, L_lo);
    const int l1 = std::min(K31_LAYERS - 1, L_hi);
    for (int L = l0; L <= l1; L++) {
        if (!rt->layer_mask[L]) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const float g2 = h_g2_93x896 ? h_g2_93x896[k] : 0.0f;
            const uint32_t cnt = h_cnt_93x896 ? h_cnt_93x896[k] : 0u;
            if ((g2 <= 0.0f && !cnt) || !rt->exp_avail[k]) continue;
            const float w = (sp_on && k < sp->kl_w.size()) ? sp->kl_w[k] : (sp_on ? sp->w_hit[k] : 1.0f);
            float add_sc = 0.0f;
            uint32_t hit_add = cnt;
            if (g2 > 0.0f) {
                // Scale per-token g^2 (typical strong expert ~0.015..0.08) onto live step-score scale
                add_sc = w * std::min(14.0f, std::max(0.60f, g2 * 180.0f));
                if (hit_add == 0u) hit_add = (g2 >= 0.012f) ? 2u : 1u;
                else if (g2 >= 0.015f && hit_add < 2u) hit_add = 2u;
            } else {
                add_sc = w * std::min(6.0f, 1.0f + 0.25f * (float)cnt);
            }
            rt->exp_score[k] += add_sc;
            rt->exp_hits[k] += hit_add;
            if (m->s8 && m->s8->is_x1_mode &&
                !s8_tier_is_x2_resident(m->s8, L, e) &&
                !(rt->async_mode && s8_tier_is_x2_promoting(m->s8, L, e))) continue;
            const int32_t sl = rt->exp_slot[k];
            if (sl >= 0) {
                arq_exp_slot& ent = rt->eslots[(size_t)sl];
                if (!ent.pinned && !(sp_on && (size_t)sl < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sl])) {
                    ent.post_row_hits += (cnt > 0u) ? cnt : 1u;
                    if (ent.last_hit_step != rt->stat_steps) {
                        ent.post_step_hits++;
                        ent.last_hit_step = rt->stat_steps;
                    }
                }
                ent.priority = rt->exp_score[k];
                ent.last_step = rt->stat_steps;
                if (!ent.is_k2 && rt->resident_cap_r2 > 0 && (rt->exp_avail[k] & 2u) &&
                    !rt->exp_upg_inflight[k] && !rt->in_pending_upg[k]) {
                    rt->in_pending_upg[k] = 1;
                    rt->pending_upg.push_back({L, e, rt->exp_score[k]});
                }
            } else if (sl == -1 && !rt->in_pending[k]) {
                rt->in_pending[k] = 1;
                rt->pending_cold.push_back({L, e, rt->exp_score[k]});
            }
        }
    }
}

void arq_boost_from_prefill_counts(k31_model* m, const uint32_t* h_cnt_93x896) {
    arq_boost_from_prefill_g2(m, nullptr, h_cnt_93x896, 1, K31_LAYERS - 1);
}

int arq_pre_step_harvest_and_kick(k31_model* m, cudaStream_t compute_s, int* out_changed) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return 0;
    if (s8_tier_2pass_is_active() || s8_tier_2pass_in_draft()) return 0;
    arq_runtime* rt = m->arq;
    int ch = 0;
    if (arq_harvest_ready_uploads_only(m, rt, compute_s, &ch) != 0) return -1;
    if (!rt->a_bg_busy && (!rt->pending_cold.empty() || !rt->pending_upg.empty())) {
        if (arq_schedule_promotions_impl(m, rt, compute_s, &ch) != 0) return -1;
    }
    if (ch) {
        arq_write_live_snapshot(rt);
        if (out_changed) *out_changed = 1;
    }
    return 0;
}

void arq_on_new_turn_decay(k31_model* m) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return;
    if (s8_tier_2pass_is_active()) return;
    arq_runtime* rt = m->arq;
    for (size_t k = K31_E; k < rt->exp_score.size(); k++) {
        if (k < rt->exp_pinned.size() && rt->exp_pinned[k]) continue;
        rt->exp_score[k] *= 0.85f;
    }
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        if (sl >= 0 && (size_t)sl < rt->eslots.size() && rt->eslots[(size_t)sl].used && !rt->eslots[(size_t)sl].pinned) {
            const size_t k = (size_t)rt->eslots[(size_t)sl].layer * K31_E + (size_t)rt->eslots[(size_t)sl].expert;
            if (k < rt->exp_score.size()) rt->eslots[(size_t)sl].priority = rt->exp_score[k];
        }
    }
}

void arq_on_cold_seq_reset(k31_model* m) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return;
    arq_runtime* rt = m->arq;
    std::fill(rt->in_pending.begin(), rt->in_pending.end(), 0);
    rt->pending_cold.clear();
    std::fill(rt->in_pending_upg.begin(), rt->in_pending_upg.end(), 0);
    rt->pending_upg.clear();
    for (size_t k = K31_E; k < rt->exp_score.size(); k++) {
        if (k < rt->exp_pinned.size() && rt->exp_pinned[k]) continue;
        rt->exp_score[k] *= 0.20f;
        if (k < rt->exp_hits.size()) {
            rt->exp_hits[k] = (k < rt->exp_slot.size() && rt->exp_slot[k] >= 0) ? 1u : 0u;
        }
    }
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        if (sl >= 0 && (size_t)sl < rt->eslots.size() && rt->eslots[(size_t)sl].used && !rt->eslots[(size_t)sl].pinned) {
            const size_t k = (size_t)rt->eslots[(size_t)sl].layer * K31_E + (size_t)rt->eslots[(size_t)sl].expert;
            if (k < rt->exp_score.size()) rt->eslots[(size_t)sl].priority = rt->exp_score[k];
        }
    }
}

static int arq_apply_single_tx(arq_runtime* rt, const std::vector<arq_unit_key>& target_units,
                               const std::string& txid, cudaStream_t compute_s) {
    arq_tx tx;
    tx_reset(&tx);
    int rc = arq_tx_prepare(&rt->slice, &tx, txid, rt->slice.base_digest, txid, target_units);
    if (rc != K31_ARQ_OK) return rc;

    // Upload D1/D1S from NVMe into every newly staged slot (patches with new_slot >= 0)
    // Group GU w1/w3 pairs by (layer, idx)
    for (size_t i = 0; i < tx.patches.size(); i++) {
        const arq_tx::rtab_patch& p = tx.patches[i];
        if (p.new_slot < 0) continue;
        if (p.proj == 1) continue; // handled together with proj == 0
        if (p.proj == 0) {
            // Next patch in arq_tx_prepare is always proj == 1 for the same (layer, idx)
            if (i + 1 >= tx.patches.size() || tx.patches[i + 1].proj != 1 || tx.patches[i + 1].idx != p.idx) {
                arq_tx_rollback(&rt->slice, &tx, 0, compute_s);
                return K31_ARQ_E_STATE;
            }
            arq_unit_key u = {p.layer, p.idx / rt->slice.nbr_gu, 0, p.idx % rt->slice.nbr_gu};
            rc = arq_upload_unit(rt, u, p.new_slot, tx.patches[i + 1].new_slot, compute_s);
            if (rc != K31_ARQ_OK) {
                arq_tx_rollback(&rt->slice, &tx, 0, compute_s);
                return rc;
            }
        } else {
            arq_unit_key u = {p.layer, p.idx / rt->slice.nbr_dn, 1, p.idx % rt->slice.nbr_dn};
            rc = arq_upload_unit(rt, u, p.new_slot, -1, compute_s);
            if (rc != K31_ARQ_OK) {
                arq_tx_rollback(&rt->slice, &tx, 0, compute_s);
                return rc;
            }
        }
    }

    rc = arq_tx_apply_rtab(&rt->slice, &tx, 1, compute_s);
    if (rc != K31_ARQ_OK) { arq_tx_rollback(&rt->slice, &tx, 1, compute_s); return rc; }
    rc = arq_tx_on_drop_caches(&rt->slice, &tx, 1);
    if (rc != K31_ARQ_OK) return rc;
    rc = arq_tx_commit_point(&rt->slice, &tx, !rt->slice.state_dir.empty());
    if (rc != K31_ARQ_OK) { arq_tx_rollback(&rt->slice, &tx, 1, compute_s); return rc; }
    return arq_tx_finalize(&rt->slice, &tx);
}

int arq_apply_live_plan(k31_model* m, const std::vector<arq_unit_key>& target_units,
                        const std::string& txid, cudaStream_t compute_s) {
    if (!m || !m->arq) return K31_ARQ_E_ARG;
    arq_runtime* rt = m->arq;
    if (arq_needs_two_phase(&rt->slice, target_units)) {
        std::vector<arq_unit_key> inter = arq_compute_intersection(&rt->slice, target_units);
        int rc1 = arq_apply_single_tx(rt, inter, txid + ".p1", compute_s);
        if (rc1 != K31_ARQ_OK) return rc1;
        return arq_apply_single_tx(rt, target_units, txid + ".p2", compute_s);
    }
    return arq_apply_single_tx(rt, target_units, txid, compute_s);
}

void arq_print_stats(const k31_model* m, int rank) {
    if (!m || !m->arq) return;
    const arq_runtime* rt = m->arq;
    const arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    const uint64_t tot = rt->stat_hits + rt->stat_misses;
    const double hit_pct = tot ? (100.0 * (double)rt->stat_hits / (double)tot) : 0.0;
    const double pin_pct = tot ? (100.0 * (double)rt->stat_pin_hits / (double)tot) : 0.0;
    const double dyn_pct = tot ? (100.0 * (double)rt->stat_dyn_hits / (double)tot) : 0.0;
    const uint64_t ev = rt->stat_evictions;
    const uint64_t dyn_ev = rt->stat_ev_0h + rt->stat_ev_1h + rt->stat_ev_2_4h + rt->stat_ev_5ph;
    const double dead_pct = dyn_ev ? (100.0 * (double)rt->stat_ev_0h / (double)dyn_ev) : 0.0;
    const double ev_sh = dyn_ev ? ((double)rt->stat_ev_sum_sh / (double)dyn_ev) : 0.0;
    const double ev_rh = dyn_ev ? ((double)rt->stat_ev_sum_rh / (double)dyn_ev) : 0.0;
    const double ev_lf = dyn_ev ? ((double)rt->stat_ev_sum_life / (double)dyn_ev) : 0.0;
    const double in_sc = dyn_ev ? (rt->stat_ev_in_sc_sum / (double)dyn_ev) : 0.0;
    const double vc_sc = dyn_ev ? (rt->stat_ev_vic_sc_sum / (double)dyn_ev) : 0.0;
    uint64_t res_n = 0, res_0h = 0, res_1p = 0, res_sh_sum = 0;
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        const arq_exp_slot& ent = rt->eslots[(size_t)sl];
        if (!ent.used || ent.pinned) continue;
        if (sp_on && (size_t)sl < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sl]) continue;
        res_n++;
        if (ent.post_step_hits == 0) res_0h++;
        else res_1p++;
        res_sh_sum += ent.post_step_hits;
    }
    const double res_sh = res_n ? ((double)res_sh_sum / (double)res_n) : 0.0;
    const uint64_t init_ev = sp_on ? sp->init_evicted : 0;
    const int init_n = sp_on ? sp->n_init : 0;
    const double turn_pct = (init_n > 0) ? (100.0 * (double)init_ev / (double)init_n) : 0.0;
    const uint64_t picks_tot = rt->stat_hits_r2 + rt->stat_hits_r1 + rt->stat_hits_base + rt->stat_hits_1b;
    const double b_1b = 1.004;
    const double b0 = (rt->base_bits == 2) ? 2.005 : 3.005;
    const double b1 = (rt->base_bits == 2) ? 3.006 : 4.006;
    const double b2 = 4.007;
    const double eff_bpw = picks_tot
        ? ((b2 * (double)rt->stat_hits_r2 + b1 * (double)rt->stat_hits_r1 +
            b0 * (double)rt->stat_hits_base + b_1b * (double)rt->stat_hits_1b) / (double)picks_tot)
        : ((rt->model && rt->model->s8 && rt->model->s8->is_x1_mode) ? b_1b : b0);
    arq_tier_stats ts;
    arq_get_tier_stats(m, &ts);
    double io_ms_snap = rt->ema_io_exp_ms;
    char fkv_buf[160];
    if (rt->fkv_on) {
        snprintf(fkv_buf, sizeof fkv_buf, " fkv=4b:%d/%d,3b:%d/%d(recl=%llu,d2d=%llu)",
                 rt->fkv_active_r2, rt->fkv_res_cap_r2, rt->fkv_active_r1, rt->fkv_res_cap_r1,
                 (unsigned long long)rt->stat_fkv_reclaims, (unsigned long long)rt->stat_fkv_d2d_migs);
    } else {
        fkv_buf[0] = '\0';
    }
    fprintf(stderr,
            "[rank %d] ARQ_TELEM steps=%llu pf_w=%llu dyn_cap=%d/%d(step=%.1fms io=%.2fms kv=%d) 4b=%d/%d 3b=%d/%d%s eff_bpw=%.3f hit=%.2f%% (pin=%.2f%% dyn=%.2f%% | 4b_h=%llu 3b_h=%llu %db_h=%llu 1b_h=%llu) "
            "prom=%llu upg=%llu dem=%llu ev=%llu init_ev=%llu/%d(%.1f%%) [0h=%llu(%.1f%%) 1h=%llu 2-4h=%llu 5+h=%llu | avg_sh=%.2f avg_rh=%.2f life=%.1f in_sc=%.2f vic_sc=%.2f] "
            "res_dyn=%llu [0h=%llu 1+h=%llu avg_sh=%.2f] joint=%llu/%llu nvme=%.1fMB crc64_ok=%llu\n",
            rank, (unsigned long long)rt->stat_steps, (unsigned long long)rt->stat_pf_waves,
            rt->cur_dyn_promote, rt->max_promote_per_step, rt->ema_step_ms, io_ms_snap, rt->cur_kv_pos,
            ts.n_r2_exp, ts.cap_r2_exp, ts.n_r1_exp, ts.cap_r1_exp, fkv_buf, eff_bpw,
            hit_pct, pin_pct, dyn_pct,
            (unsigned long long)rt->stat_hits_r2, (unsigned long long)rt->stat_hits_r1, rt->base_bits,
            (unsigned long long)rt->stat_hits_base, (unsigned long long)rt->stat_hits_1b,
            (unsigned long long)rt->stat_promotes, (unsigned long long)rt->stat_upgrades_r2, (unsigned long long)rt->stat_demotes_r1, (unsigned long long)ev,
            (unsigned long long)init_ev, init_n, turn_pct,
            (unsigned long long)rt->stat_ev_0h, dead_pct, (unsigned long long)rt->stat_ev_1h,
            (unsigned long long)rt->stat_ev_2_4h, (unsigned long long)rt->stat_ev_5ph,
            ev_sh, ev_rh, ev_lf, in_sc, vc_sc,
            (unsigned long long)res_n, (unsigned long long)res_0h, (unsigned long long)res_1p, res_sh,
            (unsigned long long)g_arq_joint_commit, (unsigned long long)g_arq_joint_sched,
            (double)rt->stat_bytes_read / (1024.0 * 1024.0),
            (unsigned long long)(rt->store.s8_crc_checked + (rt->n_halves == 2 ? rt->store_h1.s8_crc_checked : 0)));
}

// ---- TP4 Two-Pass Self-Speculative Zone-2 Cold-Tail ARQ Extension Helpers -----------------------

int arq_2pass_get_pool_strides(const k31_model* m, int* out_sw_gu, int* out_ss_gu,
                               int* out_sw_dn, int* out_ss_dn, int* out_is_234) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return 0;
    const arq_runtime* rt = m->arq;
    if (out_sw_gu)  *out_sw_gu  = arq_gu_slot_words(rt->slice.rc);
    if (out_ss_gu)  *out_ss_gu  = rt->slice.gu_scale_stride_h;
    if (out_sw_dn)  *out_sw_dn  = arq_dn_slot_words(rt->slice.rc);
    if (out_ss_dn)  *out_ss_dn  = rt->slice.dn_scale_stride_h;
    if (out_is_234) *out_is_234 = rt->is_234;
    return 1;
}

int arq_2pass_drain_bg(k31_model* m, cudaStream_t compute_s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return 0;
    arq_runtime* rt = m->arq;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;

    int dummy_ch = 0;
    (void)arq_flush_joint_held(m, rt, compute_s, 1, &dummy_ch);
    if (rt->async_mode && rt->a_bg_busy) {
        pthread_mutex_lock(&rt->bg_mu);
        while (!rt->a_bg_done && !rt->bg_stop) {
            pthread_cond_wait(&rt->bg_cv, &rt->bg_mu);
        }
        pthread_mutex_unlock(&rt->bg_mu);
        if (rt->a_upload_ev) cudaEventSynchronize(rt->a_upload_ev);
        for (size_t i = 0; i < rt->a_jobs.size(); i++) {
            const arq_async_job& jb = rt->a_jobs[i];
            const size_t k = (size_t)jb.layer * K31_E + (size_t)jb.expert;
            const bool x2_ok = !(m->s8 && m->s8->is_x1_mode) || s8_tier_is_x2_resident(m->s8, jb.layer, jb.expert);
            const bool fkv_ok = !arq_slot_is_fkv(rt, jb.slot_id) ||
                                rt->fkv_meta[(size_t)(jb.slot_id - rt->fkv_slot_base)].usable != 0;
            if (jb.ok && x2_ok && fkv_ok) {
                if (arq_patch_rtab_expert(rt, jb.layer, jb.expert, jb.slot_id, jb.is_k2, 1, compute_s) != K31_ARQ_OK)
                    return -1;
                if (jb.old_r1_slot >= 0) {
                    if (sp_on && (size_t)jb.old_r1_slot < sp->slot_from_init.size()) sp->slot_from_init[(size_t)jb.old_r1_slot] = 0;
                    rt->eslots[(size_t)jb.old_r1_slot].used = 0;
                    arq_slot_add_active_any(rt, jb.old_r1_slot, -1);
                    arq_slot_push_free_any(rt, jb.old_r1_slot);
                    rt->exp_upg_inflight[k] = 0;
                    rt->stat_upgrades_r2++;
                } else if (jb.is_demote) {
                    rt->stat_demotes_r1++;
                } else {
                    rt->stat_promotes++;
                }
                rt->exp_slot[k] = jb.slot_id;
                rt->exp_resident[k] = jb.is_k2 ? 2 : 1;
                if (sp_on && (size_t)jb.slot_id < sp->slot_from_init.size()) sp->slot_from_init[(size_t)jb.slot_id] = 0;
                const int32_t u1b = rt->eslots[(size_t)jb.slot_id].u1_base;
                rt->eslots[(size_t)jb.slot_id] = {jb.layer, jb.expert, u1b, 1, 0, (uint8_t)jb.is_k2, rt->exp_score[k], rt->stat_steps, rt->stat_steps, 0, 0, 0};
                rt->stat_bytes_read += jb.bytes_read;
            } else {
                if (jb.old_r1_slot >= 0) rt->exp_upg_inflight[k] = 0;
                else                     rt->exp_slot[k] = -1;
                arq_slot_add_active_any(rt, jb.slot_id, -1);
                arq_slot_push_free_any(rt, jb.slot_id);
            }
        }
        rt->a_jobs.clear();
        pthread_mutex_lock(&rt->bg_mu);
        rt->a_bg_busy = 0;
        rt->a_bg_done = 0;
        pthread_mutex_unlock(&rt->bg_mu);
    }
    if (!rt->quarantine.empty()) {
        for (size_t i = 0; i < rt->quarantine.size(); i++) arq_slot_push_free_any(rt, rt->quarantine[i].slot_id);
        rt->quarantine.clear();
    }
    for (size_t i = 0; i < rt->pending_cold.size(); i++) {
        rt->in_pending[(size_t)rt->pending_cold[i].layer * K31_E + (size_t)rt->pending_cold[i].expert] = 0;
    }
    rt->pending_cold.clear();
    for (size_t i = 0; i < rt->pending_upg.size(); i++) {
        rt->in_pending_upg[(size_t)rt->pending_upg[i].layer * K31_E + (size_t)rt->pending_upg[i].expert] = 0;
    }
    rt->pending_upg.clear();
    return 0;
}

int arq_2pass_expert_state(const k31_model* m, int L, int e,
                           int* out_avail_mask, int* out_res_tier, int* out_slot) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE ||
        L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E || !m->arq->layer_mask[L]) {
        if (out_avail_mask) *out_avail_mask = 0;
        if (out_res_tier)   *out_res_tier = 0;
        if (out_slot)       *out_slot = -1;
        return 0;
    }
    const arq_runtime* rt = m->arq;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    if (out_avail_mask) *out_avail_mask = (int)rt->exp_avail[k];
    if (out_res_tier)   *out_res_tier   = (int)rt->exp_resident[k];
    if (out_slot)       *out_slot       = (int)rt->exp_slot[k];
    return 1;
}

int arq_2pass_get_s8_rec_info(const k31_model* m, int h, int L, int e, int want_k2,
                              const char** out_path, int64_t* out_off, int* out_slice) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE ||
        L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E || !m->arq->layer_mask[L]) return 0;
    const arq_runtime* rt = m->arq;
    if (h < 0 || h >= rt->n_halves) return 0;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    const arq_d1_store* store = (h == 0) ? &rt->store : &rt->store_h1;
    const arq_proj_loc& loc0 = store->loc[L][(size_t)e * 3 + 0];
    if (want_k2) {
        if (!(rt->exp_avail[k] & 2u) || !store->is_s8_r2 || loc0.r2_file < 0 ||
            (size_t)loc0.r2_file >= store->files.size()) return 0;
        if (out_path)  *out_path  = store->files[(size_t)loc0.r2_file].c_str();
        if (out_off)   *out_off   = loc0.r2_off;
        if (out_slice) *out_slice = rt->slices[h];
        return 1;
    } else {
        if (!(rt->exp_avail[k] & 1u) || !store->is_s8_r1 || loc0.d1_file < 0 ||
            (size_t)loc0.d1_file >= store->files.size()) return 0;
        if (out_path)  *out_path  = store->files[(size_t)loc0.d1_file].c_str();
        if (out_off)   *out_off   = loc0.d1_off;
        if (out_slice) *out_slice = rt->slices[h];
        return 1;
    }
}

int arq_2pass_upload_and_bind_ext(k31_model* m, int L, int e, int ext_u1_base, int want_k2,
                                  uint8_t* rec_h0, uint8_t* rec_h1,
                                  uint32_t* const d_gu_d1[2], __half* const d_gu_d1s[2],
                                  uint32_t* const d_dn_d1[2], __half* const d_dn_d1s[2],
                                  size_t rec_slot_cap_b, cudaStream_t s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE ||
        L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E || ext_u1_base < 0) return -1;
    arq_runtime* rt = m->arq;
    const int mult  = want_k2 ? 2 : 1;
    const int nb_gu = rt->slice.nbr_gu;
    const int nb_dn = rt->slice.nbr_dn;
    const int sw_gu = arq_gu_slot_words(rt->slice.rc);
    const int sw_dn = arq_dn_slot_words(rt->slice.rc);
    const int ss_gu = rt->slice.gu_scale_stride_h;
    const int ss_dn = rt->slice.dn_scale_stride_h;

    const size_t gu_dat_b = (size_t)nb_gu * (size_t)mult * (size_t)sw_gu * 4;
    const size_t dn_dat_b = (size_t)nb_dn * (size_t)mult * (size_t)sw_dn * 4;
    const size_t gu_sc_b  = (size_t)nb_gu * (size_t)mult * (size_t)ss_gu * 2;
    const size_t dn_sc_b  = (size_t)nb_dn * (size_t)mult * (size_t)ss_dn * 2;
    const size_t rec_b    = want_k2 ? K31_S8_R2_RECORD_B : K31_S8_R1_RECORD_B;
    const size_t sc_tot_b = 2 * gu_sc_b + dn_sc_b;
    if (rec_b + sc_tot_b > rec_slot_cap_b) return -1;

    uint8_t* recs[2] = {rec_h0, rec_h1};
    const size_t base_gu = (size_t)ext_u1_base * (size_t)(2 * nb_gu);
    const size_t base_dn = (size_t)ext_u1_base * (size_t)nb_dn;

    for (int h = 0; h < rt->n_halves; h++) {
        uint8_t* rbuf = recs[h];
        if (!rbuf || !d_gu_d1[h] || !d_gu_d1s[h] || !d_dn_d1[h] || !d_dn_d1s[h]) return -1;
        __half* h_s1 = (__half*)(rbuf + rec_b);
        __half* h_s3 = (__half*)((uint8_t*)h_s1 + gu_sc_b);
        __half* h_s2 = (__half*)((uint8_t*)h_s3 + gu_sc_b);
        memset(h_s1, 0, sc_tot_b);

        const uint8_t* p_w1 = rbuf + (want_k2 ? K31_S8_R2_OFF_W1_R2 : K31_S8_R1_OFF_W1_D1);
        const uint8_t* p_w3 = rbuf + (want_k2 ? K31_S8_R2_OFF_W3_R2 : K31_S8_R1_OFF_W3_D1);
        const uint8_t* p_w2 = rbuf + (want_k2 ? K31_S8_R2_OFF_W2_R2 : K31_S8_R1_OFF_W2_D1);
        const uint8_t* p_s1 = rbuf + (want_k2 ? K31_S8_R2_OFF_W1_R2S : K31_S8_R1_OFF_W1_D1S);
        const uint8_t* p_s3 = rbuf + (want_k2 ? K31_S8_R2_OFF_W3_R2S : K31_S8_R1_OFF_W3_D1S);
        const uint8_t* p_s2 = rbuf + (want_k2 ? K31_S8_R2_OFF_W2_R2S : K31_S8_R1_OFF_W2_D1S);

        for (int c = 0; c < nb_gu; c++) {
            memcpy(h_s1 + (size_t)(c * mult) * ss_gu, p_s1 + (size_t)c * 56u, 56u);
            memcpy(h_s3 + (size_t)(c * mult) * ss_gu, p_s3 + (size_t)c * 56u, 56u);
        }
        for (int c = 0; c < nb_dn; c++) {
            memcpy(h_s2 + (size_t)(c * mult) * ss_dn, p_s2 + (size_t)c * 6u, 6u);
        }

        if (cudaMemcpyAsync(d_gu_d1[h]  + base_gu * sw_gu,                  p_w1, gu_dat_b,     cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_gu_d1[h]  + (base_gu + nb_gu * mult) * sw_gu, p_w3, gu_dat_b,     cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_gu_d1s[h] + base_gu * ss_gu,                  h_s1, 2 * gu_sc_b,  cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_dn_d1[h]  + base_dn * sw_dn,                  p_w2, dn_dat_b,     cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(d_dn_d1s[h] + base_dn * ss_dn,                  h_s2, dn_sc_b,      cudaMemcpyHostToDevice, s) != cudaSuccess)
            return -1;

        arq_d1_store* store = (h == 0) ? &rt->store : &rt->store_h1;
        store->s8_crc_checked++;
    }

    const size_t k = (size_t)L * K31_E + (size_t)e;
    // If upgrading from a global 3-bit R1 slot to Zone-2 4-bit R2, release the global R1 slot cleanly!
    if (rt->exp_slot[k] >= 0 && rt->exp_resident[k] == 1) {
        const int32_t old_sl = rt->exp_slot[k];
        arq_softpin_state* sp = arq_sp_get(rt);
        if (sp && sp->enabled && (size_t)old_sl < sp->slot_from_init.size()) sp->slot_from_init[(size_t)old_sl] = 0;
        rt->eslots[(size_t)old_sl].used = 0;
        arq_slot_add_active_any(rt, old_sl, -1);
        if (!rt->eslots[(size_t)old_sl].pinned) arq_slot_push_free_any(rt, old_sl);
        rt->stat_upgrades_r2++;
    } else {
        rt->stat_promotes++;
    }

    const int32_t flag = (int32_t)K31_ARQ_EXT_FLAG | (want_k2 ? (int32_t)K31_ARQ_SLOT_K2_FLAG : 0);
    const int32_t base_gu0 = ext_u1_base * 2 * nb_gu;
    const int32_t base_gu1 = base_gu0 + nb_gu * mult;
    const int32_t base_dn0 = ext_u1_base * nb_dn;
    for (int h = 0; h < rt->n_halves; h++) {
        arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
        for (int c = 0; c < nb_gu; c++) {
            st->rtab_h[L][0][(size_t)(e * nb_gu + c)] = (base_gu0 + c * mult) | flag;
            st->rtab_h[L][1][(size_t)(e * nb_gu + c)] = (base_gu1 + c * mult) | flag;
        }
        for (int c = 0; c < nb_dn; c++) {
            st->rtab_h[L][2][(size_t)(e * nb_dn + c)] = (base_dn0 + c * mult) | flag;
        }
    }
    rt->exp_slot[k] = -4;
    rt->exp_resident[k] = want_k2 ? 2 : 1;
    rt->stat_bytes_read += (size_t)rt->n_halves * rec_b;
    return 0;
}

void arq_2pass_unbind_ext_expert(k31_model* m, int L, int e) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE ||
        L < 1 || L >= K31_LAYERS || e < 0 || e >= K31_E) return;
    arq_runtime* rt = m->arq;
    const size_t k = (size_t)L * K31_E + (size_t)e;
    const int32_t sl = rt->exp_slot[k];
    if (sl != -4 && sl < 0) return;
    if (sl >= 0) {
        arq_softpin_state* sp = arq_sp_get(rt);
        if (sp && sp->enabled && (size_t)sl < sp->slot_from_init.size()) sp->slot_from_init[(size_t)sl] = 0;
        rt->eslots[(size_t)sl].used = 0;
        arq_slot_add_active_any(rt, sl, -1);
        if (!rt->eslots[(size_t)sl].pinned) arq_slot_push_free_any(rt, sl);
    }
    const int nb_gu = rt->slice.nbr_gu;
    const int nb_dn = rt->slice.nbr_dn;
    for (int h = 0; h < rt->n_halves; h++) {
        arq_slice_state* st = (h == 0) ? &rt->slice : &rt->slice_h1;
        for (int c = 0; c < nb_gu; c++) {
            st->rtab_h[L][0][(size_t)(e * nb_gu + c)] = -1;
            st->rtab_h[L][1][(size_t)(e * nb_gu + c)] = -1;
        }
        for (int c = 0; c < nb_dn; c++) {
            st->rtab_h[L][2][(size_t)(e * nb_dn + c)] = -1;
        }
    }
    rt->exp_slot[k] = -1;
    rt->exp_resident[k] = 0;
    rt->stat_evictions++;
}

int arq_2pass_sync_dirty_rtab(k31_model* m, const uint8_t* dirty_layers_93, cudaStream_t s) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE || !dirty_layers_93) return 0;
    arq_runtime* rt = m->arq;
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!dirty_layers_93[L] || !rt->layer_mask[L]) continue;
        if (arq_sync_rtab_layer(&rt->slice, L, s) != K31_ARQ_OK ||
            (rt->n_halves == 2 && arq_sync_rtab_layer(&rt->slice_h1, L, s) != K31_ARQ_OK))
            return -1;
    }
    return 0;
}

void arq_2pass_write_snapshot(const k31_model* m) {
    if (m && m->arq) arq_write_live_snapshot(m->arq);
}

extern int s8_tier_2pass_was_chunk_active(size_t k);

int arq_2pass_collect_panel_deltas(const k31_model* m, int force_reset, uint32_t* out_items, int max_items) {
    static uint8_t s_last[K31_LAYERS * K31_E] = {0};
    static int s_any = 0;
    if (force_reset) {
        const int had = s_any;
        if (s_any) {
            memset(s_last, 0, sizeof(s_last));
            s_any = 0;
        }
        return had ? -1 : 0;
    }
    if (!m || !m->arq || m->arq->rank != 0 || !out_items || max_items <= 0) return 0;
    const arq_runtime* rt = m->arq;
    const bool x1_mode = (rt->model && rt->model->s8 && rt->model->s8->is_x1_mode);
    const uint8_t bb = (uint8_t)rt->base_bits;
    int n_out = 0;
    int any_now = 0;
    for (size_t k = K31_E; k < (size_t)K31_LAYERS * K31_E; k++) {
        const uint8_t r = (k < rt->exp_resident.size()) ? rt->exp_resident[k] : 0;
        const bool is_tp2 = (k < rt->exp_slot.size() && rt->exp_slot[k] == -4 && r > 0);
        const uint8_t cur_tp2 = is_tp2 ? (r == 2 ? 4u : (uint8_t)(bb + 1)) : 0u;
        if (cur_tp2) any_now = 1;
        const bool chg = (cur_tp2 != s_last[k]);
        const bool act = (cur_tp2 >= 3u && s8_tier_2pass_was_chunk_active(k) != 0);
        if (chg || act) {
            s_last[k] = cur_tp2;
            uint8_t eff_b = bb;
            if (r == 2) eff_b = 4u;
            else if (r == 1) eff_b = (uint8_t)(bb + 1);
            else if (x1_mode) {
                const int L = (int)(k / K31_E), e = (int)(k % K31_E);
                if (s8_tier_is_x2_resident(rt->model->s8, L, e)) eff_b = 2u;
                else if (s8_tier_is_x1_unavailable(rt->model->s8, L, e)) eff_b = 0u;
                else eff_b = 1u;
            }
            const uint8_t tag_tp2 = (cur_tp2 & 0x7u) | (act ? 0x8u : 0u);
            if (n_out < max_items) {
                out_items[n_out++] = (uint32_t)(k - K31_E) | ((uint32_t)tag_tp2 << 24) | ((uint32_t)(eff_b & 0xFu) << 28);
            }
        }
    }
    s_any = any_now;
    return n_out;
}

void arq_2pass_account_bypass_hits(k31_model* m, const uint16_t* hit_cnt) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE || !hit_cnt) return;
    arq_runtime* rt = m->arq;
    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    rt->stat_steps++;

    for (size_t i = 0; i < rt->exp_score.size(); i++) rt->exp_score[i] *= 0.98f;
    for (size_t i = 0; i < rt->dyn_exp_slots.size(); i++) {
        const int32_t sl = rt->dyn_exp_slots[i];
        if (rt->eslots[(size_t)sl].used) {
            const size_t k = (size_t)rt->eslots[(size_t)sl].layer * K31_E + (size_t)rt->eslots[(size_t)sl].expert;
            rt->eslots[(size_t)sl].priority = rt->exp_score[k];
        }
    }

    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            const uint16_t hc = hit_cnt[k];
            if (!hc) continue;
            const uint8_t res_tier = rt->exp_resident[k];
            const bool is_1b_now = (m->s8 && m->s8->is_x1_mode && res_tier == 0 && !s8_tier_is_x2_resident(m->s8, L, e));
            if (res_tier == 2)      rt->stat_hits_r2 += hc;
            else if (res_tier == 1) rt->stat_hits_r1 += hc;
            else if (is_1b_now)     rt->stat_hits_1b += hc;
            else                    rt->stat_hits_base += hc;

            if (!rt->exp_avail[k]) continue;
            rt->exp_score[k] += (sp_on ? sp->w_hit[k] : 1.0f) * (float)hc;
            rt->exp_hits[k] += hc;
            if (is_1b_now) continue;
            const int32_t sl = rt->exp_slot[k];
            if (sl >= 0) {
                rt->stat_hits += hc;
                arq_exp_slot& ent = rt->eslots[(size_t)sl];
                if (ent.pinned || (sp_on && (size_t)sl < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sl])) {
                    rt->stat_pin_hits += hc;
                } else {
                    rt->stat_dyn_hits += hc;
                }
                if (!ent.pinned) {
                    ent.post_row_hits += hc;
                    if (ent.last_hit_step != rt->stat_steps) {
                        ent.post_step_hits++;
                        ent.last_hit_step = rt->stat_steps;
                    }
                }
                ent.priority = rt->exp_score[k];
                ent.last_step = rt->stat_steps;
            } else if (sl == -4) {
                rt->stat_hits += hc;
                rt->stat_dyn_hits += hc;
            } else {
                rt->stat_misses += hc;
            }
        }
    }

    if ((rt->stat_steps & 7u) == 0) arq_write_live_snapshot(rt);
    if (rt->rank == 0 && rt->log_every > 0 && (rt->stat_steps % (uint64_t)rt->log_every) == 0) {
        arq_print_stats(m, rt->rank);
    }
}

// ---- TP8 Free-KV ARQ 3/4-bit Overlay (Unused MLA Physical KV Pages -> Extra 3/4-bit ARQ Slots) --

static bool arq_fkv_slot_pages_ok(const arq_runtime* rt, const arq_fkv_slot_meta& fm) {
    if (fm.gu_pg0 < 0 || fm.gu_pg1 >= rt->fkv_pool_np ||
        fm.dn_pg0 < 0 || fm.dn_pg1 >= rt->fkv_pool_np) return false;
    for (int p = fm.gu_pg0; p <= fm.gu_pg1; p++) {
        if (!rt->fkv_page_safe[(size_t)p]) return false;
    }
    for (int p = fm.dn_pg0; p <= fm.dn_pg1; p++) {
        if (!rt->fkv_page_safe[(size_t)p]) return false;
    }
    return true;
}

static void arq_fkv_reconcile_pages(k31_model* m, cudaStream_t stream) {
    if (!m || !m->arq || !m->arq->fkv_on) return;
    arq_runtime* rt = m->arq;
    cudaStream_t eff_s = stream ? stream : rt->copy_s;

    bool need_drain = false;
    for (int idx = 0; idx < rt->fkv_tot_slots; idx++) {
        const arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)idx];
        if (!fm.usable) continue;
        if (!arq_fkv_slot_pages_ok(rt, fm)) {
            const int32_t sid = rt->fkv_slot_base + idx;
            if (rt->eslots[(size_t)sid].used || rt->a_bg_busy) {
                need_drain = true;
                break;
            }
        }
    }
    if (need_drain) {
        (void)arq_2pass_drain_bg(m, eff_s);
    }

    struct losing_item { int32_t sid; float pr; };
    std::vector<losing_item> losing;
    for (int idx = 0; idx < rt->fkv_tot_slots; idx++) {
        arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)idx];
        const bool ok = arq_fkv_slot_pages_ok(rt, fm);
        if (!ok && fm.usable) {
            const int32_t sid = rt->fkv_slot_base + idx;
            if (rt->eslots[(size_t)sid].used) {
                losing.push_back({sid, rt->eslots[(size_t)sid].priority});
            }
        }
    }
    if (!losing.empty()) {
        std::sort(losing.begin(), losing.end(), [](const losing_item& a, const losing_item& b) {
            return (a.pr != b.pr) ? (a.pr > b.pr) : (a.sid > b.sid);
        });
    }

    arq_softpin_state* sp = arq_sp_get(rt);
    const int sp_on = (sp && sp->enabled) ? 1 : 0;
    const int nb_gu = rt->slice.nbr_gu;
    const int nb_dn = rt->slice.nbr_dn;
    const int sw_gu = arq_gu_slot_words(rt->slice.rc);
    const int sw_dn = arq_dn_slot_words(rt->slice.rc);
    const int ss_gu = rt->slice.gu_scale_stride_h;
    const int ss_dn = rt->slice.dn_scale_stride_h;

    int any_gpu_op = 0;
    int changed = 0;

    // Evacuate hottest losing Free-KV experts into any clean open permanent slot via zero-NVMe GPU D2D copy; detach the rest
    for (size_t li = 0; li < losing.size(); li++) {
        const int32_t sid = losing[li].sid;
        if (!rt->eslots[(size_t)sid].used) continue;
        const arq_exp_slot ent = rt->eslots[(size_t)sid];
        const int Lv = ent.layer, ev = ent.expert;
        const size_t kv = (size_t)Lv * K31_E + (size_t)ev;
        const int want_k2 = ent.is_k2 ? 1 : 0;
        const arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)(sid - rt->fkv_slot_base)];

        int32_t dst_perm = -1;
        if (want_k2) {
            if (rt->n_active_r2 < rt->resident_cap_r2 && !rt->free_r2_slots.empty()) {
                dst_perm = rt->free_r2_slots.back();
                rt->free_r2_slots.pop_back();
            }
        } else {
            if (rt->n_active_r1 < rt->resident_cap_r1 && !rt->free_r1_slots.empty()) {
                dst_perm = rt->free_r1_slots.back();
                rt->free_r1_slots.pop_back();
            }
        }

        bool migrated = false;
        if (dst_perm >= 0) {
            const int mult = want_k2 ? 2 : 1;
            const size_t gu_dat_b = (size_t)(2 * nb_gu) * (size_t)mult * (size_t)sw_gu * 4;
            const size_t dn_dat_b = (size_t)nb_dn * (size_t)mult * (size_t)sw_dn * 4;
            const size_t gu_sc_b  = (size_t)(2 * nb_gu) * (size_t)mult * (size_t)ss_gu * 2;
            const size_t dn_sc_b  = (size_t)nb_dn * (size_t)mult * (size_t)ss_dn * 2;
            const arq_fkv_subpool& sb = rt->fkv_sub[fm.sub_id];
            const size_t src_gu = (size_t)ent.u1_base * (size_t)(2 * nb_gu);
            const size_t src_dn = (size_t)ent.u1_base * (size_t)nb_dn;
            const int32_t dst_u1 = rt->eslots[(size_t)dst_perm].u1_base;
            const size_t dst_gu = (size_t)dst_u1 * (size_t)(2 * nb_gu);
            const size_t dst_dn = (size_t)dst_u1 * (size_t)nb_dn;
            if (cudaMemcpyAsync(rt->slice.d_gu_d1  + dst_gu * sw_gu, sb.d_gu_d1  + src_gu * sw_gu, gu_dat_b, cudaMemcpyDeviceToDevice, eff_s) == cudaSuccess &&
                cudaMemcpyAsync(rt->slice.d_gu_d1s + dst_gu * ss_gu, sb.d_gu_d1s + src_gu * ss_gu, gu_sc_b,  cudaMemcpyDeviceToDevice, eff_s) == cudaSuccess &&
                cudaMemcpyAsync(rt->slice.d_dn_d1  + dst_dn * sw_dn, sb.d_dn_d1  + src_dn * sw_dn, dn_dat_b, cudaMemcpyDeviceToDevice, eff_s) == cudaSuccess &&
                cudaMemcpyAsync(rt->slice.d_dn_d1s + dst_dn * ss_dn, sb.d_dn_d1s + src_dn * ss_dn, dn_sc_b,  cudaMemcpyDeviceToDevice, eff_s) == cudaSuccess &&
                arq_patch_rtab_expert(rt, Lv, ev, dst_perm, want_k2, 1, eff_s) == K31_ARQ_OK) {
                arq_slot_add_active_any(rt, dst_perm, +1);
                arq_slot_add_active_any(rt, sid, -1);
                rt->eslots[(size_t)dst_perm] = ent;
                rt->eslots[(size_t)dst_perm].u1_base = dst_u1;
                if (sp_on && (size_t)sid < sp->slot_from_init.size() && (size_t)dst_perm < sp->slot_from_init.size()) {
                    sp->slot_from_init[(size_t)dst_perm] = sp->slot_from_init[(size_t)sid];
                    sp->slot_from_init[(size_t)sid] = 0;
                }
                rt->eslots[(size_t)sid].used = 0;
                rt->exp_slot[kv] = dst_perm;
                rt->stat_fkv_d2d_migs++;
                any_gpu_op = 1;
                changed = 1;
                migrated = true;
            } else {
                arq_slot_push_free_any(rt, dst_perm);
            }
        }

        if (!migrated) {
            (void)arq_patch_rtab_expert(rt, Lv, ev, -1, 0, 1, eff_s);
            if (sp_on && (size_t)sid < sp->slot_from_init.size() && sp->slot_from_init[(size_t)sid]) {
                sp->slot_from_init[(size_t)sid] = 0;
                sp->init_evicted++;
            }
            rt->eslots[(size_t)sid].used = 0;
            arq_slot_add_active_any(rt, sid, -1);
            rt->exp_slot[kv] = -1;
            rt->exp_resident[kv] = 0;
            rt->stat_evictions++;
            rt->stat_fkv_reclaims++;
            any_gpu_op = 1;
            changed = 1;
        }
    }

    int cap_changed = 0;
    for (int s = 0; s < 16; s++) {
        rt->fkv_sub[s].usable_r2 = 0;
        rt->fkv_sub[s].usable_r1 = 0;
    }
    for (int idx = 0; idx < rt->fkv_tot_slots; idx++) {
        arq_fkv_slot_meta& fm = rt->fkv_meta[(size_t)idx];
        const bool ok = arq_fkv_slot_pages_ok(rt, fm);
        const uint8_t u_new = ok ? 1u : 0u;
        if (fm.usable != u_new) cap_changed = 1;
        fm.usable = u_new;
        if (ok) {
            if (fm.is_k2) rt->fkv_sub[fm.sub_id].usable_r2++;
            else          rt->fkv_sub[fm.sub_id].usable_r1++;
            const int32_t sid = rt->fkv_slot_base + idx;
            if (!rt->eslots[(size_t)sid].used && !fm.in_free && !rt->a_bg_busy && rt->quarantine.empty()) {
                arq_fkv_push_free(rt, sid);
            }
        }
    }
    arq_fkv_refresh_caps(rt);
    if (any_gpu_op && eff_s) cudaStreamSynchronize(eff_s);
    if (changed || cap_changed) arq_write_live_snapshot(rt);
}

int arq_free_kv_init(k31_model* m, void* const* mlat_layers, int n_mla, int pool_np, size_t page_bytes, cudaStream_t stream) {
    if (!m || !m->arq || m->arq->mode != K31_ARQ_MODE_CACHE) return 0;
    arq_runtime* rt = m->arq;
    if (rt->fkv_on || rt->world != 8 || rt->n_halves != 1 || (m->s8 && m->s8->is_x1_mode)) return 0;
    if (getenv("K31_ARQ_FREE_KV") && atoi(getenv("K31_ARQ_FREE_KV")) == 0) return 0;
    if (!mlat_layers || n_mla < 24 || pool_np < 64 || page_bytes < 4096) return 0;
    for (int i = 0; i < 24; i++) {
        if (!mlat_layers[i]) return 0;
    }

    const int sw_gu = arq_gu_slot_words(rt->slice.rc);
    const int sw_dn = arq_dn_slot_words(rt->slice.rc);
    const int ss_gu = rt->slice.gu_scale_stride_h;
    const int ss_dn = rt->slice.dn_scale_stride_h;
    const size_t gu_u1_b = (size_t)6 * (size_t)sw_gu * 4;
    const size_t dn_u1_b = (size_t)28 * (size_t)sw_dn * 4;
    const size_t tot_b   = (size_t)pool_np * page_bytes;
    const size_t half_off = ((size_t)(pool_np / 2) * page_bytes) & ~(size_t)255ULL;
    const size_t rem_hi   = (tot_b > half_off) ? (tot_b - half_off) : 0;

    const size_t cap_gu  = tot_b / gu_u1_b;
    const size_t cap_dn0 = rem_hi / dn_u1_b;
    const size_t cap_dn1 = half_off / dn_u1_b;
    const int cap_u1_sub = (int)((std::min(cap_gu, std::min(cap_dn0, cap_dn1)) / 2ULL) * 2ULL);
    if (cap_u1_sub < 8) return 0;

    int has_any_r1 = 0, has_any_r2 = 0;
    for (size_t k = K31_E; k < rt->exp_avail.size(); k++) {
        if (rt->exp_avail[k] & 1u) has_any_r1 = 1;
        if (rt->exp_avail[k] & 2u) has_any_r2 = 1;
    }
    if (!has_any_r1 && !has_any_r2) return 0;

    int r2_share_pct = rt->is_234 ? 60 : (has_any_r2 ? 100 : 0);
    if (const char* r2p_s = getenv("K31_ARQ_FKV_R2_SHARE_PCT")) {
        if (*r2p_s) r2_share_pct = std::max(0, std::min(100, atoi(r2p_s)));
    } else if (const char* r2p_g = getenv("K31_ARQ_R2_SHARE_PCT")) {
        if (*r2p_g) r2_share_pct = std::max(0, std::min(100, atoi(r2p_g)));
    }
    if (!has_any_r2) r2_share_pct = 0;
    else if (!has_any_r1) r2_share_pct = 100;

    const size_t gu_sc_sub_h = (size_t)cap_u1_sub * 6u * (size_t)ss_gu;
    const size_t dn_sc_sub_h = (size_t)cap_u1_sub * 28u * (size_t)ss_dn;
    const size_t gu_sc_tot_b = 16u * gu_sc_sub_h * sizeof(__half);
    const size_t dn_sc_tot_b = 16u * dn_sc_sub_h * sizeof(__half);

    if (cudaMalloc((void**)&rt->fkv_d_gu_d1s, gu_sc_tot_b) != cudaSuccess) {
        rt->fkv_d_gu_d1s = 0;
        return 0;
    }
    if (cudaMalloc((void**)&rt->fkv_d_dn_d1s, dn_sc_tot_b) != cudaSuccess) {
        cudaFree(rt->fkv_d_gu_d1s);
        rt->fkv_d_gu_d1s = 0;
        return 0;
    }
    cudaMemset(rt->fkv_d_gu_d1s, 0, gu_sc_tot_b);
    cudaMemset(rt->fkv_d_dn_d1s, 0, dn_sc_tot_b);

    // Pause Mode A background worker briefly while resizing eslots and preloading Free-KV slots
    cudaStream_t eff_s = stream ? stream : rt->copy_s;
    (void)arq_2pass_drain_bg(m, eff_s);

    for (int i = 0; i < 24; i++) rt->fkv_mla_ptrs[i] = mlat_layers[i];
    rt->fkv_pool_np = pool_np;
    rt->fkv_page_bytes = page_bytes;
    rt->fkv_cap_u1_sub = cap_u1_sub;
    rt->fkv_slot_base = (int32_t)rt->eslots.size();

    const int n_pairs_sub = cap_u1_sub / 2;
    int n_r2_sub = (has_any_r2 && r2_share_pct > 0) ? ((cap_u1_sub * r2_share_pct / 100) / 2) : 0;
    if (n_r2_sub > n_pairs_sub) n_r2_sub = n_pairs_sub;
    const int r2_pair0 = n_pairs_sub - n_r2_sub;
    const int n_r1_sub = has_any_r1 ? (2 * r2_pair0) : 0;

    int guard_pg = std::min(32, pool_np / 16);
    if (const char* gp_s = getenv("K31_ARQ_FKV_GUARD_PAGES")) {
        if (*gp_s) guard_pg = std::max(0, std::min(pool_np - 1, atoi(gp_s)));
    }
    rt->fkv_page_safe.assign((size_t)pool_np, 1u);
    for (int p = 0; p < guard_pg && p < pool_np; p++) rt->fkv_page_safe[(size_t)p] = 0u;

    rt->fkv_meta.clear();
    rt->fkv_meta.reserve((size_t)(16 * (n_r2_sub + n_r1_sub)));

    for (int sub_id = 0; sub_id < 16; sub_id++) {
        const int g = sub_id >> 1;
        const int sub = sub_id & 1;
        arq_fkv_subpool& sb = rt->fkv_sub[sub_id];
        sb.d_gu_d1  = reinterpret_cast<uint32_t*>(sub == 0 ? mlat_layers[3 * g] : mlat_layers[3 * g + 1]);
        sb.d_dn_d1  = reinterpret_cast<uint32_t*>((uint8_t*)mlat_layers[3 * g + 2] + (sub == 0 ? half_off : 0));
        sb.d_gu_d1s = rt->fkv_d_gu_d1s + (size_t)sub_id * gu_sc_sub_h;
        sb.d_dn_d1s = rt->fkv_d_dn_d1s + (size_t)sub_id * dn_sc_sub_h;
        sb.cap_r2 = n_r2_sub;
        sb.cap_r1 = n_r1_sub;
        sb.usable_r2 = sb.usable_r1 = 0;
        sb.res_cap_r2 = sb.res_cap_r1 = 0;
        sb.active_r2 = sb.active_r1 = 0;
        sb.all_r2_slots.clear();
        sb.all_r1_slots.clear();
        sb.free_r2.clear();
        sb.free_r1.clear();

        const size_t dn_base_off = (sub == 0) ? half_off : 0;

        // Upper pair-blocks -> 4-bit Direct R2 slots (highest physical KV pages!)
        for (int p = r2_pair0; p < n_pairs_sub; p++) {
            const int32_t u1b = 2 * p;
            const size_t gu_b0 = (size_t)u1b * gu_u1_b;
            const size_t gu_b1 = (size_t)(u1b + 2) * gu_u1_b;
            const size_t dn_b0 = dn_base_off + (size_t)u1b * dn_u1_b;
            const size_t dn_b1 = dn_base_off + (size_t)(u1b + 2) * dn_u1_b;
            const int32_t sid = (int32_t)rt->eslots.size();
            arq_fkv_slot_meta fm = {};
            fm.sub_id = (uint8_t)sub_id;
            fm.is_k2  = 1u;
            fm.gu_pg0 = (int32_t)(gu_b0 / page_bytes);
            fm.gu_pg1 = (int32_t)((gu_b1 - 1) / page_bytes);
            fm.dn_pg0 = (int32_t)(dn_b0 / page_bytes);
            fm.dn_pg1 = (int32_t)((dn_b1 - 1) / page_bytes);
            fm.min_pg = std::min(fm.gu_pg0, fm.dn_pg0);
            fm.usable = arq_fkv_slot_pages_ok(rt, fm) ? 1u : 0u;
            fm.in_free = 0u;
            rt->eslots.push_back({0, 0, u1b, 0, 0, 1u, 0.0f, 0, 0, 0, 0, 0});
            rt->fkv_meta.push_back(fm);
            sb.all_r2_slots.push_back(sid);
            rt->dyn_exp_slots.push_back(sid);
            if (fm.usable) sb.usable_r2++;
        }

        // Lower singletons -> 3-bit R1 slots
        for (int u = 0; u < n_r1_sub; u++) {
            const int32_t u1b = u;
            const size_t gu_b0 = (size_t)u1b * gu_u1_b;
            const size_t gu_b1 = (size_t)(u1b + 1) * gu_u1_b;
            const size_t dn_b0 = dn_base_off + (size_t)u1b * dn_u1_b;
            const size_t dn_b1 = dn_base_off + (size_t)(u1b + 1) * dn_u1_b;
            const int32_t sid = (int32_t)rt->eslots.size();
            arq_fkv_slot_meta fm = {};
            fm.sub_id = (uint8_t)sub_id;
            fm.is_k2  = 0u;
            fm.gu_pg0 = (int32_t)(gu_b0 / page_bytes);
            fm.gu_pg1 = (int32_t)((gu_b1 - 1) / page_bytes);
            fm.dn_pg0 = (int32_t)(dn_b0 / page_bytes);
            fm.dn_pg1 = (int32_t)((dn_b1 - 1) / page_bytes);
            fm.min_pg = std::min(fm.gu_pg0, fm.dn_pg0);
            fm.usable = arq_fkv_slot_pages_ok(rt, fm) ? 1u : 0u;
            fm.in_free = 0u;
            rt->eslots.push_back({0, 0, u1b, 0, 0, 0u, 0.0f, 0, 0, 0, 0, 0});
            rt->fkv_meta.push_back(fm);
            sb.all_r1_slots.push_back(sid);
            rt->dyn_exp_slots.push_back(sid);
            if (fm.usable) sb.usable_r1++;
        }
    }

    rt->fkv_slot_end  = (int32_t)rt->eslots.size();
    rt->fkv_tot_slots = (int)(rt->fkv_slot_end - rt->fkv_slot_base);
    rt->fkv_on        = 1;

    for (int32_t sid = rt->fkv_slot_base; sid < rt->fkv_slot_end; sid++) {
        arq_fkv_push_free(rt, sid);
    }
    arq_fkv_refresh_caps(rt);

    // Register fixed external ARQ pool pointers on every eligible MoE layer BEFORE any CUDA graph capture
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        const arq_fkv_subpool& sb = rt->fkv_sub[(L - 1) & 15];
        k31_moe_set_arq_ext_pool(&m->L[L].moe_dev, sb.d_gu_d1, sb.d_gu_d1s, sb.d_dn_d1, sb.d_dn_d1s);
    }

    arq_softpin_state* sp = arq_sp_get(rt);
    if (sp && sp->enabled) {
        sp->slot_from_init.resize(rt->eslots.size(), 0);
    }

    // Preload next global top KL / Soft-Pin experts into usable Free-KV 4-bit & 3-bit slots via 8-thread O_DIRECT
    const char* sp_path = getenv("K31_ARQ_SOFTPIN_FILE");
    std::vector<float> sp_wh, rank_sc, seed_sc, init_kl_pp;
    const int has_sp = (sp_path && *sp_path && arq_load_softpin_file(sp_path, &sp_wh, &rank_sc, &seed_sc) == 0);
    if (has_sp) {
        const char* kp = getenv("K31_ARQ_KL_FILE");
        if (!kp || !*kp) kp = "/log/kl_w2_pp.bin";
        const size_t nm = (size_t)K31_LAYERS * (size_t)K31_E;
        if (FILE* kfp = fopen(kp, "rb")) {
            struct { char magic[8]; uint32_t nl; uint32_t ne; } khdr;
            std::vector<float> w2_tmp(nm), kl_tmp(nm);
            if (fread(&khdr, sizeof(khdr), 1, kfp) == 1 &&
                memcmp(khdr.magic, "ARQKL001", 8) == 0 &&
                khdr.nl == (uint32_t)K31_LAYERS &&
                khdr.ne == (uint32_t)K31_E &&
                fread(w2_tmp.data(), sizeof(float), nm, kfp) == nm &&
                fread(kl_tmp.data(), sizeof(float), nm, kfp) == nm) {
                init_kl_pp.swap(kl_tmp);
            }
            fclose(kfp);
        }
    }
    const int kl_direct_on = !(getenv("K31_S8_STATIC_KL_DIRECT") && atoi(getenv("K31_S8_STATIC_KL_DIRECT")) == 0);
    std::vector<arq_cand> cands;
    cands.reserve((size_t)rt->n_total_elig_exp);
    for (int L = 1; L < K31_LAYERS; L++) {
        if (!rt->layer_mask[L]) continue;
        for (int e = 0; e < K31_E; e++) {
            const size_t k = (size_t)L * K31_E + (size_t)e;
            if (!rt->exp_avail[k] || rt->exp_resident[k] != 0 || rt->exp_slot[k] != -1) continue;
            float sc = has_sp ? rank_sc[k] : (float)(K31_LAYERS * K31_E - (L * K31_E + e));
            if (has_sp && kl_direct_on && !init_kl_pp.empty() && rank_sc[k] > 0.0f && init_kl_pp[k] > 0.0f) {
                sc = (float)cbrt((double)rank_sc[k] * (double)rank_sc[k] * (double)init_kl_pp[k]);
            }
            cands.push_back({L, e, sc});
        }
    }
    std::sort(cands.begin(), cands.end(), arq_cand_cmp_desc);

    const int wave_cap = std::max(1, std::min(64, rt->n_stage_slots));
    uint8_t dirty_L[K31_LAYERS] = {};
    int fkv_loaded_r2 = 0, fkv_loaded_r1 = 0;

    auto flush_fkv_wave = [&]() -> int {
        if (rt->a_jobs.empty()) return 0;
        arq_upload_a_jobs_parallel(rt);
        if (cudaStreamSynchronize(rt->copy_s) != cudaSuccess) return -1;
        for (size_t wi = 0; wi < rt->a_jobs.size(); wi++) {
            if (!rt->a_jobs[wi].ok) return -1;
            rt->stat_bytes_read += rt->a_jobs[wi].bytes_read;
        }
        rt->a_jobs.clear();
        return 0;
    };
    rt->a_jobs.clear();

    // Pass 1: Fill usable Free-KV 4-bit Direct R2 slots (highest physical KV pages popped first!)
    for (size_t i = 0; i < cands.size() && fkv_loaded_r2 < rt->fkv_res_cap_r2; i++) {
        const int L = cands[i].layer, e = cands[i].expert;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (rt->exp_resident[k] != 0 || !(rt->exp_avail[k] & 2u)) continue;
        const int sub_id = (L - 1) & 15;
        if (rt->fkv_sub[sub_id].active_r2 >= rt->fkv_sub[sub_id].res_cap_r2) continue;
        const int32_t sid = arq_fkv_pop_free(rt, sub_id, 1);
        if (sid < 0) continue;
        arq_slot_add_active_any(rt, sid, +1);
        arq_async_job jb = {L, e, sid, 1, -1, 0, cands[i].score, 0, 0};
        rt->a_jobs.push_back(jb);
        arq_patch_rtab_expert(rt, L, e, sid, 1, 0, 0);
        dirty_L[L] = 1;
        const float init_pr = (has_sp && seed_sc[k] > 0.01f) ? seed_sc[k] : 0.01f;
        rt->exp_resident[k] = 2;
        rt->exp_slot[k] = sid;
        rt->exp_score[k] = init_pr;
        if (sp && sp->enabled && (size_t)sid < sp->slot_from_init.size()) {
            sp->slot_from_init[(size_t)sid] = 1;
            sp->n_init++;
        }
        const int32_t u1b = rt->eslots[(size_t)sid].u1_base;
        rt->eslots[(size_t)sid] = {L, e, u1b, 1, 0, 1u, init_pr, 0, 0, 0, 0, 0};
        fkv_loaded_r2++;
        if ((int)rt->a_jobs.size() >= wave_cap && flush_fkv_wave() != 0) return -1;
    }
    if (flush_fkv_wave() != 0) return -1;

    // Pass 2: Fill usable Free-KV 3-bit R1 slots
    for (size_t i = 0; i < cands.size() && fkv_loaded_r1 < rt->fkv_res_cap_r1; i++) {
        const int L = cands[i].layer, e = cands[i].expert;
        const size_t k = (size_t)L * K31_E + (size_t)e;
        if (rt->exp_resident[k] != 0 || !(rt->exp_avail[k] & 1u)) continue;
        const int sub_id = (L - 1) & 15;
        if (rt->fkv_sub[sub_id].active_r1 >= rt->fkv_sub[sub_id].res_cap_r1) continue;
        const int32_t sid = arq_fkv_pop_free(rt, sub_id, 0);
        if (sid < 0) continue;
        arq_slot_add_active_any(rt, sid, +1);
        arq_async_job jb = {L, e, sid, 0, -1, 0, cands[i].score, 0, 0};
        rt->a_jobs.push_back(jb);
        arq_patch_rtab_expert(rt, L, e, sid, 0, 0, 0);
        dirty_L[L] = 1;
        const float init_pr = (has_sp && seed_sc[k] > 0.01f) ? seed_sc[k] : 0.01f;
        rt->exp_resident[k] = 1;
        rt->exp_slot[k] = sid;
        rt->exp_score[k] = init_pr;
        if (sp && sp->enabled && (size_t)sid < sp->slot_from_init.size()) {
            sp->slot_from_init[(size_t)sid] = 1;
            sp->n_init++;
        }
        const int32_t u1b = rt->eslots[(size_t)sid].u1_base;
        rt->eslots[(size_t)sid] = {L, e, u1b, 1, 0, 0u, init_pr, 0, 0, 0, 0, 0};
        fkv_loaded_r1++;
        if ((int)rt->a_jobs.size() >= wave_cap && flush_fkv_wave() != 0) return -1;
    }
    if (flush_fkv_wave() != 0) return -1;

    for (int L = 1; L < K31_LAYERS; L++) {
        if (dirty_L[L] && arq_sync_rtab_layer(&rt->slice, L, eff_s) != K31_ARQ_OK) return -1;
    }
    cudaStreamSynchronize(eff_s);
    for (size_t fi = 0; fi < rt->store.fds.size(); fi++) {
        if (rt->store.fds[fi] >= 0) posix_fadvise(rt->store.fds[fi], 0, 0, POSIX_FADV_DONTNEED);
    }
    arq_write_live_snapshot(rt);

    if (rt->rank == 0) {
        const double lent_mb = (double)(2ULL * (size_t)rt->fkv_usable_r2 + (size_t)rt->fkv_usable_r1) *
                               (double)(gu_u1_b + dn_u1_b) / (1024.0 * 1024.0);
        const double sc_mb   = (double)(gu_sc_tot_b + dn_sc_tot_b) / (1024.0 * 1024.0);
        const int tot_4b = rt->n_active_r2 + rt->fkv_active_r2;
        const int tot_3b = rt->n_active_r1 + rt->fkv_active_r1;
        fprintf(stderr,
                "[rank 0] arq_free_kv: Free-KV 3/4-bit overlay ready (24 MLA layers -> 16 subpools, 4b=+%d/%d 3b=+%d/%d "
                "[tot 4b=%d 3b=%d = %d experts], %.1f MB lent KV + %.1f MB scale buf, guard=%d pages)\n",
                fkv_loaded_r2, rt->fkv_res_cap_r2, fkv_loaded_r1, rt->fkv_res_cap_r1,
                tot_4b, tot_3b, tot_4b + tot_3b, lent_mb, sc_mb, guard_pg);
    }
    return 0;
}

void arq_free_kv_cache_update(k31_model* m, void* const* mlat_layers, int n_mla, int pool_np, size_t page_bytes,
                              const uint64_t* free_bmap, int nwords, int reset_seq_pred, cudaStream_t stream) {
    (void)reset_seq_pred;
    if (!m || !m->arq || !m->arq->fkv_on) return;
    arq_runtime* rt = m->arq;
    bool geom_ok = (mlat_layers && n_mla >= 24 && pool_np == rt->fkv_pool_np &&
                    page_bytes == rt->fkv_page_bytes && free_bmap && nwords > 0);
    if (geom_ok) {
        for (int i = 0; i < 24; i++) {
            if (mlat_layers[i] != rt->fkv_mla_ptrs[i]) { geom_ok = false; break; }
        }
    }
    if (!geom_ok) {
        std::fill(rt->fkv_page_safe.begin(), rt->fkv_page_safe.end(), 0u);
    } else {
        for (int p = 0; p < rt->fkv_pool_np; p++) {
            const int w = p >> 6;
            const uint8_t free_bit = (w < nwords && ((free_bmap[w] >> (p & 63)) & 1ULL) != 0ULL) ? 1u : 0u;
            rt->fkv_page_safe[(size_t)p] = free_bit;
        }
    }
    arq_fkv_reconcile_pages(m, stream);
}

void arq_free_kv_touch_pages(k31_model* m, const int* pages, int n_pages, cudaStream_t stream) {
    if (!m || !m->arq || !m->arq->fkv_on || !pages || n_pages <= 0) return;
    arq_runtime* rt = m->arq;
    int any_unsafe = 0;
    for (int i = 0; i < n_pages; i++) {
        const int pg = pages[i];
        if (pg >= 0 && pg < rt->fkv_pool_np && rt->fkv_page_safe[(size_t)pg]) {
            rt->fkv_page_safe[(size_t)pg] = 0u;
            any_unsafe = 1;
        }
    }
    if (any_unsafe) arq_fkv_reconcile_pages(m, stream);
}

#else

int arq_free_kv_init(k31_model*, void* const*, int, int, size_t, cudaStream_t) { return 0; }
void arq_free_kv_cache_update(k31_model*, void* const*, int, int, size_t, const uint64_t*, int, int, cudaStream_t) {}
void arq_free_kv_touch_pages(k31_model*, const int*, int, cudaStream_t) {}

#endif // K31_ARQ_HOST_ONLY
