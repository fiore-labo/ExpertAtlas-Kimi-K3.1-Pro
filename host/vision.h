// vision.h: Native C++/CUDA MoonViT (27-layer) + PatchMergerV2 encoder for Kimi-K3.1-Pro.
// Zero PyTorch dependency, online-softmax Tensor Core FlashAttention-2 (sm_121a), <= 96 MiB static scratch.
#pragma once
#include "k31.h"
#include <cublas_v2.h>
#include <stdint.h>

#define K31_VIS_LAYERS    27
#define K31_VIS_DIM       1024
#define K31_VIS_HEADS     12
#define K31_VIS_HD        128
#define K31_VIS_QKV       1536   // 12 * 128
#define K31_VIS_MLP       4096
#define K31_VIS_PATCH_DIM 588    // 3 * 14 * 14
#define K31_VIS_MERGE_DIM 4096   // 2 * 2 * 1024
#define K31_VIS_OUT_DIM   7168   // K31_H
#define K31_VIS_MAX_IMGS  64
#define K31_VIS_MAX_SPANS 64

typedef struct {
    int32_t t;   // temporal frames (1 for still image)
    int32_t h;   // patch grid height (even, 2 .. 512)
    int32_t w;   // patch grid width  (even, 2 .. 512)
} k31_vis_thw;

typedef struct {
    int32_t tok_pos0;   // starting token index in prompt ids[]
    int32_t n_toks;     // number of merged visual tokens ((h/2)*(w/2))
    int32_t emb_off;    // row offset inside d_vis_emb [total_vis_toks, 7168]
    int32_t rsv;
} k31_vis_span;

struct k31_vision;

// Default encoder rank: rank 1 when world > 1 (saves ~950 MiB on rank 0 where k31_openai.py runs), else 0.
// Override with env K31_VISION_RANK=<0..world-1>.
int k31_vision_pick_rank(int world);

// Validate that vision.safetensors exists and contains all 168 expected BF16 tensors (0 GPU bytes allocated).
// Returns 0 if valid, -1 otherwise.
int k31_vision_validate(const char* safetensors_path, size_t* out_weight_bytes = 0);

// Load all 168 BF16 tensors from vision.safetensors onto the current GPU and allocate static workspace (~94 MiB).
// cb: existing cublasHandle_t (or 0 to create its own). Returns NULL on failure.
k31_vision* k31_vision_load(const char* safetensors_path, cublasHandle_t cb);
void k31_vision_free(k31_vision* V);

// Encode n_imgs images (concatenated BF16 patches [sum(t*h*w), 588] on host or device) into d_out_vis [sum((h/2)*(w/2)), 7168] BF16 on device.
// patches_on_device: 0 if patches_bf16 is a host pointer, 1 if already a device pointer.
// Supports arbitrary total patch counts (batches images into <= static cap groups; dynamically handles single images up to 65,536 patches).
int k31_vision_encode(k31_vision* V, const __nv_bfloat16* patches_bf16, int patches_on_device,
                      const k31_vis_thw* imgs, int n_imgs, __nv_bfloat16* d_out_vis, cudaStream_t stream);
