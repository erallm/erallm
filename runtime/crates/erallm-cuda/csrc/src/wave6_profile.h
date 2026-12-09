// Opt-in CUDA-event bucket profiler (`ERALLM_CUDA_PROFILE=1`, default OFF; strict 0|1 in wave6_env.h).
// Model: a step (`step_begin` .. `step_end`) is cut into consecutive GPU intervals by `W6M(bucket, stream)` marks;
// the interval ending at a mark is charged to that mark's bucket. `step_begin` first enqueues a GPU spin so the host
// can queue the whole step ahead of the GPU: intervals then measure GPU execution, not host launch gaps.
// Profile mode runs eager (CUDA graphs off), so totals are GPU ms per step; host / graph overhead is
// (1 / tok_s of a normal run) - (profiled GPU ms per token). Step logic lives in `wave6_profile_core.h`.
// `W6M` reaches only the profiler bound to the calling thread by the current engine invocation (`StepScope`);
// when no profiler is bound it is one thread-local null test.
#pragma once

// clang-format off
#include "wave6_profile_core.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>
// clang-format on

namespace w6prof {

class CudaEventBackend {
 public:
  using Stream = cudaStream_t;
  CudaEventBackend() = default;
  ~CudaEventBackend();
  CudaEventBackend(const CudaEventBackend&) = delete;
  CudaEventBackend& operator=(const CudaEventBackend&) = delete;
  bool capturing(Stream s);
  void spin(Stream s, uint32_t spin_us);
  void record(size_t i, Stream s);
  void sync(size_t i);
  float elapsed_ms(size_t a, size_t b);

 private:
  std::vector<cudaEvent_t> pool_;
};

class Profiler final : public StepProfiler<CudaEventBackend> {
 public:
  Profiler() = default;
  ~Profiler();  // clears this thread's binding if it still points here
};

using EngineStep = StepScope<Profiler>;
// Bound at every public C ABI engine entry (before host callbacks or graph warmup), INCLUDING a null profiler, and
// restored on exit: a host callback that re-enters another engine never charges that engine's GPU work to this one.
using EngineBind = ScopedBind<Profiler>;
inline Profiler* active() {
  return tl_active_slot<Profiler>();
}

}  // namespace w6prof

#define W6M(bucket, stream)                                                            \
  do {                                                                                 \
    if (::w6prof::Profiler* w6p_ = ::w6prof::active()) w6p_->mark((bucket), (stream)); \
  } while (0)
