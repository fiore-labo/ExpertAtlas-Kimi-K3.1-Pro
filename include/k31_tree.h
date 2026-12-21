// k31_tree.h: Device-resident tree topology descriptor for SpecTree (tree-structured speculative verification, M <= 16).
// Every kernel reads topology fields from device memory (never host constants), so a single captured CUDA graph per M
// serves both linear steps (active == 0) and arbitrary topological trees of M nodes (active == 1).
#pragma once
#include <stdint.h>

#define K31_TREE_MAX 16

typedef struct {
    int32_t  active;                 // 0 = linear chain (parent[m] = m - 1), 1 = branching tree topology
    int32_t  M;                      // number of nodes in this step (1 .. 16)
    int32_t  save_mask;              // bit t set iff some t' > t + 1 has parent[t'] == t (KDA saves S_tree[t])
    int32_t  pad;
    int32_t  parent[K31_TREE_MAX];   // parent[0] = -1; for 1 <= m < M: 0 <= parent[m] < m
    int32_t  depth[K31_TREE_MAX];    // depth[0] = 0; depth[m] = depth[parent[m]] + 1
    uint16_t anc_mask[K31_TREE_MAX]; // bit j (0 <= j <= m) set iff j == m or j is an ancestor of m
} k31_tree_dev;

static inline void k31_tree_init_linear(k31_tree_dev* t, int M) {
    if (!t) return;
    if (M < 1) M = 1;
    if (M > K31_TREE_MAX) M = K31_TREE_MAX;
    t->active = 0;
    t->M = M;
    t->save_mask = 0;
    t->pad = 0;
    for (int m = 0; m < K31_TREE_MAX; m++) {
        if (m < M) {
            t->parent[m] = m - 1;
            t->depth[m] = m;
            t->anc_mask[m] = (uint16_t)((1u << (m + 1)) - 1u);
        } else {
            t->parent[m] = -1;
            t->depth[m] = 0;
            t->anc_mask[m] = 0;
        }
    }
}

// Initialize a validated topological tree of M nodes (1 <= M <= 16, parents[0] == -1, 0 <= parents[m] < m for m >= 1).
// Returns 0 on success, -1 if parents[] violates topological ordering. Automatically sets active = 0 when the tree is
// a pure linear chain (parents[m] == m - 1 for all m).
static inline int k31_tree_init_parents(k31_tree_dev* t, int M, const int32_t* parents) {
    if (!t || !parents || M < 1 || M > K31_TREE_MAX) return -1;
    if (parents[0] != -1) return -1;
    for (int m = 1; m < M; m++) {
        if (parents[m] < 0 || parents[m] >= m) return -1;
    }
    int is_tree = 0;
    int32_t smask = 0;
    t->M = M;
    t->pad = 0;
    t->parent[0] = -1;
    t->depth[0] = 0;
    t->anc_mask[0] = 1u;
    for (int m = 1; m < M; m++) {
        const int32_t p = parents[m];
        t->parent[m] = p;
        t->depth[m] = t->depth[p] + 1;
        t->anc_mask[m] = (uint16_t)(t->anc_mask[p] | (1u << m));
        if (p != m - 1) {
            is_tree = 1;
            smask |= (1 << p);
        }
    }
    for (int m = M; m < K31_TREE_MAX; m++) {
        t->parent[m] = -1;
        t->depth[m] = 0;
        t->anc_mask[m] = 0;
    }
    t->active = is_tree;
    t->save_mask = is_tree ? smask : 0;
    return 0;
}
