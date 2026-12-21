// host/livemix.h: Real-time zero-stall asynchronous EXL3-3 <-> MXFP4 live expert swapping
// over K31_MOE_FMT_MIX tables on TP8 ranks (1 slice/expert) and Pendant daemons (8 slices/expert).
//
// Uses spare (MXFP4, EXL3-3) device slot pairs + background NVMe pread (POSIX_FADV_DONTNEED) + copy_s
// cudaMemcpyAsync + 1-step Quarantine + Soft-Pin 100% KL-weighted decaying-seed scorer.
// Table base addresses stay fixed so captured CUDA Graphs remain valid across live swaps.
#pragma once
#include <stdint.h>
#include <cuda_runtime.h>

struct k31_engine;
struct k31_pex_tables;
struct k31_pex_map;
struct k31_livemix;

// Returns 1 when K31_LIVE_MIX=1 and K31_XMIX is set in the environment.
int livemix_want(void);
// Returns 1 when livemix_want() and K31_LIVEMIX_PREFILL!=0 (default 1 = Prefill + Decode swapping).
int livemix_prefill_want(void);

// ---- TP8 engine lifecycle & step-boundary hook (host/fwd.cpp) ----
int  livemix_tp_init(k31_engine* E);
void livemix_tp_free(k31_engine* E);
int  livemix_tp_on_step_end(k31_engine* E, const uint16_t* xl_log, int M_rows, cudaStream_t compute_s, int kv_pos = 0);
int  livemix_tp_on_prefill_wave(k31_engine* E, uint32_t* d_cnt, int M_rows, cudaStream_t compute_s, int kv_pos = 0);
void livemix_tp_print_stats(const k31_engine* E);

// ---- Pendant daemon lifecycle & request hook (host/pex.cu, tests/pex/pexd.cpp) ----
int  livemix_pex_init(k31_pex_tables* T, const char* dir, int pex, const k31_pex_map* map);
void livemix_pex_free(k31_pex_tables* T);
int  livemix_pex_on_req(k31_pex_tables* T, int L, const int32_t* ridx, int M, cudaStream_t s);
void livemix_pex_print_stats(const k31_pex_tables* T);
