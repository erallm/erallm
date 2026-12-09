// CUDA-event backend of the opt-in bucket profiler (see wave6_profile.h / wave6_profile_core.h). Never active unless
// the engine saw `ERALLM_CUDA_PROFILE=1`; every CUDA error here is fatal (thrown), never ignored.
// clang-format off
#include "wave6_profile.h"

#include <stdexcept>
#include <string>
// clang-format on

namespace w6prof {
namespace {

void chk(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw ProfilerError("ERALLM_CUDA_PROFILE: ", what, ": ", cudaGetErrorString(e));
}

__global__ void k_profile_spin(unsigned long long ns) {
  unsigned long long t0 = 0, t = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}

}  // namespace

CudaEventBackend::~CudaEventBackend() {
  for (cudaEvent_t e : pool_) (void)cudaEventDestroy(e);
}

bool CudaEventBackend::capturing(Stream s) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  chk(cudaStreamIsCapturing(s, &cs), "cudaStreamIsCapturing");
  return cs != cudaStreamCaptureStatusNone;
}

void CudaEventBackend::spin(Stream s, uint32_t spin_us) {
  k_profile_spin<<<1, 1, 0, s>>>(static_cast<unsigned long long>(spin_us) * 1000ull);
  chk(cudaGetLastError(), "spin launch");
}

void CudaEventBackend::record(size_t i, Stream s) {
  while (pool_.size() <= i) {
    pool_.reserve(pool_.size() +
                  1u);  // may throw before the event exists, so `push_back` below cannot leak it
    cudaEvent_t e = nullptr;
    chk(cudaEventCreate(&e), "cudaEventCreate");
    pool_.push_back(e);
  }
  chk(cudaEventRecord(pool_[i], s), "cudaEventRecord");
}

void CudaEventBackend::sync(size_t i) {
  chk(cudaEventSynchronize(pool_.at(i)), "cudaEventSynchronize(step)");
}

float CudaEventBackend::elapsed_ms(size_t a, size_t b) {
  float ms = 0.0f;
  chk(cudaEventElapsedTime(&ms, pool_.at(a), pool_.at(b)), "cudaEventElapsedTime");
  return ms;
}

Profiler::~Profiler() {
  if (tl_active_slot<Profiler>() == this) tl_active_slot<Profiler>() = nullptr;
}

}  // namespace w6prof
