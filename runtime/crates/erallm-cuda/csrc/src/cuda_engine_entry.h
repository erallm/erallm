// Scope of one public C ABI engine invocation: CUDA device selection AND profiler binding, both restored on every
// exit (normal return and unwind). Every entry that makes a CUDA or profiler call holds one, including engine
// create (entered by `init_from_bundle` right after its 0-GPU validation) and destroy, so nested A -> B -> A calls
// on different GPUs (e.g. a host callback of engine A re-entering engine B) leave A's current device and A's
// profiler binding intact. Entries with no CUDA / profiler call (vocab_size, has_mtp, mtp_max_drafts,
// memory_stats, prefix_snapshot_bytes, prefix_snapshot_destroy) take no scope.
#pragma once

// clang-format off
#include "wave6_entry.h"
#include "wave6_guard.h"
#include "wave6_profile.h"
#include "wave6_teardown.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
// clang-format on

struct ErallmCudaEngine;

namespace erallm {

struct CudaDeviceApi {
  static std::atomic<uint64_t>&
  calls() {  // get + set calls so far (0-GPU tests: create preflight makes none)
    static std::atomic<uint64_t> n{0u};
    return n;
  }
  static int get(int* dev) {
    calls().fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int>(cudaGetDevice(dev));
  }
  static int set(int dev) {
    calls().fetch_add(1u, std::memory_order_relaxed);
    return static_cast<int>(cudaSetDevice(dev));
  }
  static const char* err_str(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
};
using DeviceScope = w6guard::ScopedDevice<CudaDeviceApi>;
using EngineEntry = w6entry::EntryScope<CudaDeviceApi, w6prof::Profiler>;

// Latched public step / full reset of one engine (`w6entry::run_latched` / `w6entry::run_reset`): the corruption latch
// stays armed through the caller's device restore, and reset clears it only after that restore succeeded.
template <class Step>
void run_latched_entry(bool& corrupted, int dev, w6prof::Profiler* prof, const char* what,
                       Step&& step) {
  w6entry::run_latched<CudaDeviceApi, w6prof::Profiler>(corrupted, dev, prof, what,
                                                        static_cast<Step&&>(step));
}
template <class Body>
void run_reset_entry(bool& corrupted, int dev, w6prof::Profiler* prof, const char* what,
                     Body&& body) {
  w6entry::run_reset<CudaDeviceApi, w6prof::Profiler>(corrupted, dev, prof, what,
                                                      static_cast<Body&&>(body));
}

// Create-path retry of every deferred engine teardown (`cuda_engine_cabi.cu`): `init_from_bundle` calls it after its
// whole host-only preflight (`wave6_preflight.h`), right before its first device selection; it throws (the create
// fails) when a teardown could not restore the caller's device. Destroy drains through a non-throwing variant.
void drain_deferred_engines_for_create();
// Unwind disposal of a failed create's engine (`cuda_engine_cabi.cu`, `w6teardown::dispose_on_unwind`): deleted with
// its own device selected (no device call before `cuda_initialized`), or retained in the deferred-teardown queue.
void dispose_engine_on_unwind(ErallmCudaEngine* eng) noexcept;
using EngineUnwindDeleter = w6teardown::UnwindDeleter<ErallmCudaEngine, &dispose_engine_on_unwind>;

}  // namespace erallm
