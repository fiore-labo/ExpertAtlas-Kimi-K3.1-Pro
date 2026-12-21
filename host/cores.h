// cores.h: which CPU cores the engine's threads use (GB10: Cortex-A725 cpu0-4, 10-14 at 2.8 GHz,
// Cortex-X925 cpu5-9, 15-19 at 3.9 GHz) and how the host waits for the GPU.
//
//   K31_ENGINE_CORES = a725 (default  where the allowed set has >= 4 Cortex-A725 cores, else os) | os (as
//                      before 11-17) | x925 | a list ("0-4,10-14"): the cores every thread of the
//                      process may use, set with sched_setaffinity before the CUDA context and NCCL exist (their
//                      helper threads inherit it); the container's own cpuset (docker --cpuset-cpus) is the outer bound
//   K31_PROXY_CORES  = auto (default: K31_ROCE_CPU / K31_PEX_CPU, or the fastest cores, as before) | a725 | x925:
//                      the kind of core the spinning proxies (RoCE, PEX link) pin to, from the highest index down:
//                      RoCE proxy slot s -> the kind's (s+1)-th highest core, PEX link slot s -> the (s+2)-th
//                      (GB10 a725: RoCE 14, PEX 13). An explicit K31_ROCE_CPU / K31_PEX_CPU number wins.
//                      Default with K31_ENGINE_CORES = a725 / x925: that kind. Under the defaulted a725 a pin of another kind
//                      (older scripts: X925 18 / 17) is ignored with a note; with K31_ENGINE_CORES set it stops the start.
//   K31_PROXY_EXCL   = 1 (default when K31_ENGINE_CORES is not os) / 0: the proxies' cores are taken out of the
//                      other threads' mask, so that no thread shares a core with a spinning proxy
//   K31_CUDA_SYNC    = spin (default: cudaStreamSynchronize, the driver's spin) | hybrid (spin K31_SYNC_SPIN_US,
//                      default 200, on a blocking-sync event, then sleep in it) | block (the whole context
//                      cudaDeviceScheduleBlockingSync, every wait sleeps, also inside launches)
//                      | predict (each call site: sleep until K31_SYNC_MARGIN_US, default 1000, before the end its
//                      last wait had, then spin; block K31_SYNC_SPIN_US past that end)
//   K31_PARK_MS      = 0 (default: off) / K31_PARK_NAP_US = 1000: K31_PARK_MS > 0: after that much idle time the
//                      RoCE / PEX link proxies and the PEX daemons' request wait nap K31_PARK_NAP_US instead of 50 / 20 us
//                      (host/roce.cpp, host/pexlink.cpp: idle CPU ~1 % a node, the first request after it +10-20 ms)
//   K31_CUDA_SYNC_PEX = 1: the prefill's per-layer PEX wait (host/pex.cu) as K31_CUDA_SYNC too (default 0: spins)
//
// A setting that cannot hold (no core of the kind, a proxy core outside the allowed set) stops the start with a
// message instead of running unpinned.
#pragma once
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// Reads the settings, applies the process mask and the CUDA device flags; call first in main, before cudaSetDevice.
// who: a short name for the log line ("rank 3", "pexd 1"). Returns 0, or -1 after printing why the start must stop.
int k31_cores_init(const char* who);

// The core for a proxy: kind 0 = RoCE proxy, 1 = PEX link proxy, slot = its index in this process. Returns a core
// >= 0, or -2 when the choice is left to the caller's own rule (K31_PROXY_CORES = auto). Also used before init
// (tests): then -2.
int k31_cores_proxy(int kind, int slot);

// 1 when a proxy whose pin fails must stop the start (any K31_ENGINE_CORES / K31_PROXY_CORES other than the
// defaults, or K31_PIN_STRICT=1), 0 = the old behaviour (a warning, not pinned)
int k31_cores_strict(void);

// The CPU the calling thread runs on now (sched_getcpu), -1 if unknown
int k31_cores_here(void);

// Waits for the stream's work as K31_CUDA_SYNC says (spin = cudaStreamSynchronize). The return value is that of
// cudaStreamSynchronize.
cudaError_t k31_sync(cudaStream_t s);

// The prefill's per-layer PEX row-count wait (host/pex.cu pex_eng_begin): the GPU's queue is empty behind it, so a
// wake delay shows directly; it spins unless K31_CUDA_SYNC_PEX=1 (then as k31_sync; block mode sleeps everywhere)
cudaError_t k31_sync_pex(cudaStream_t s);

#ifdef __cplusplus
}
#endif
