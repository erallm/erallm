// CUDA Wave 5B Part A: L2-streaming trellis-w15 M=1 Dense / Fused GDN-Out / Batched GEMV launchers
// (`ERALLM_CUDA_WAVE5_L2_STREAM=1`). Kernels are the shared `trellis_dense_gemv_kern.cuh` templates
// instantiated with `LD = 1`: trellis words stream via `ld.global.cs` (RATE_N == 96: warp-private 3-stage
// cp.async ring with an evict_first L2 policy) so single-use weights do not evict GDN state / partials.
// clang-format off
#include "erallm_internal.h"
#include "trellis_dense_gemv_kern.cuh"
#include "wave5_decode.cuh"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
// clang-format on

namespace w5 {
namespace {

std::atomic<int> g_l2_cap_cache[64];

int query_err(cudaError_t err) {
  if (err != cudaSuccess) (void)cudaGetLastError();
  return static_cast<int>(err);
}

bool dense_shape_ok(uint32_t K, uint32_t N, uint32_t split_k) {
  return N != 0u && (N & 127u) == 0u && split_k_bounds_ok(K, split_k);
}

// Pointers every L2-stream launch dereferences (checked at natural/vector access width).
bool dense_ptrs_ok(int rate_n, const void* x, const void* trellis, const void* suh, const void* svh,
                   const void* workspace, const void* counters, const void* y_out,
                   uint32_t split_k) {
  if (!erallm::is_supported_stq_rate(rate_n) || !ptr_aligned(x, 4u) ||
      !dense_l2_trellis_ok(rate_n, trellis) || !ptr_aligned(suh, 2u) || !ptr_aligned(svh, 2u) ||
      !ptr_aligned(y_out, 4u)) {
    return false;
  }
  return split_k == 1u || (ptr_aligned(workspace, 4u) && ptr_aligned(counters, 4u));
}

}  // namespace

cudaError_t probe_l2_stream(bool* out_supported, const char** out_reason) {
  *out_supported = false;
  *out_reason = kCapQueryFailed;
  int dev = 0;
  const int e_dev = query_err(cudaGetDevice(&dev));
  if (e_dev != 0) return static_cast<cudaError_t>(e_dev);
#define W5_DENSE_PTR(R) reinterpret_cast<const void*>(trellis::k_trellis_dense_gemv<R##u, 1u>),
#define W5_GDN_PTR(R) \
  reinterpret_cast<const void*>(trellis::k_trellis_gdn_out_fused_gemv<R##u, 1u>),
#define W5_BATCH_PTR(R) \
  reinterpret_cast<const void*>(trellis::k_trellis_batched_dense_gemv<R##u, 1u>),
  const void* dense_fns[] = {TRELLIS_FOR_EACH_STQ_RATE(W5_DENSE_PTR) TRELLIS_FOR_EACH_STQ_RATE(
      W5_GDN_PTR) TRELLIS_FOR_EACH_STQ_RATE(W5_BATCH_PTR)};
#undef W5_BATCH_PTR
#undef W5_GDN_PTR
#undef W5_DENSE_PTR
  const void* moe_fns[2] = {nullptr, nullptr};
  moe_w5_kernel_ptrs(moe_fns);
  constexpr int n_dense = static_cast<int>(sizeof(dense_fns) / sizeof(dense_fns[0]));
  return static_cast<cudaError_t>(probe_sm80_impl(
      dev, g_l2_cap_cache, n_dense + 2,
      [](int d, int* major) {
        return query_err(cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, d));
      },
      [&](int k, int* ptx, int* bin) {
        cudaFuncAttributes attr{};
        const void* fn = (k < n_dense) ? dense_fns[k] : moe_fns[k - n_dense];
        const int e = query_err(cudaFuncGetAttributes(&attr, fn));
        *ptx = attr.ptxVersion;
        *bin = attr.binaryVersion;
        return e;
      },
      out_supported, out_reason));
}

cudaError_t require_l2_stream(const char* caller) {
  bool supported = false;
  const char* reason = nullptr;
  const char* log_reason = nullptr;
  const cudaError_t perr = probe_l2_stream(&supported, &reason);
  const int err = require_verdict(static_cast<int>(perr), supported, reason, &log_reason);
  if (log_reason != nullptr) {
    std::fprintf(stderr, "erallm-cuda: %s: %s=1 requires SM80+: %s\n",
                 (caller != nullptr) ? caller : "L2 stream", kEnvL2Stream, log_reason);
  }
  return static_cast<cudaError_t>(err);
}

#define W5_DENSE_CASE(R)                                                              \
  case R:                                                                             \
    trellis::k_trellis_dense_gemv<R##u, 1u><<<grd, blk, 0, stream>>>(                 \
        x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k); \
    break;

cudaError_t launch_trellis_dense_gemv_w5(int rate_n, const float* x, const uint32_t* trellis_u32,
                                         const uint16_t* suh_f16, const uint16_t* svh_f16,
                                         float* workspace, uint32_t* counters, float* y_out,
                                         uint32_t K, uint32_t N, uint32_t split_k,
                                         cudaStream_t stream) {
  if (!dense_shape_ok(K, N, split_k) || !dense_ptrs_ok(rate_n, x, trellis_u32, suh_f16, svh_f16,
                                                       workspace, counters, y_out, split_k)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cap = require_l2_stream("dense GEMV");
  if (cap != cudaSuccess) return cap;
  const dim3 grd(N >> 7u, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    TRELLIS_FOR_EACH_STQ_RATE(W5_DENSE_CASE)
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
#undef W5_DENSE_CASE

#define W5_GDN_CASE(R)                                                                           \
  case R:                                                                                        \
    trellis::k_trellis_gdn_out_fused_gemv<R##u, 1u>                                              \
        <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace, \
                                  counters, y_out, K, N, split_k, eps);                          \
    break;

cudaError_t launch_trellis_gdn_out_fused_gemv_w5(int rate_n, const float* y_raw, const float* z_in,
                                                 const float* norm_w, const uint32_t* trellis_u32,
                                                 const uint16_t* suh_f16, const uint16_t* svh_f16,
                                                 float* workspace, uint32_t* counters, float* y_out,
                                                 uint32_t K, uint32_t N, uint32_t split_k,
                                                 float eps, cudaStream_t stream) {
  if (!dense_shape_ok(K, N, split_k) || !ptr_aligned(z_in, 4u) || !ptr_aligned(norm_w, 4u) ||
      !dense_ptrs_ok(rate_n, y_raw, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out,
                     split_k)) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t cap = require_l2_stream("fused GDN-out GEMV");
  if (cap != cudaSuccess) return cap;
  const dim3 grd(N >> 7u, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    TRELLIS_FOR_EACH_STQ_RATE(W5_GDN_CASE)
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
#undef W5_GDN_CASE

#define W5_BATCHED_CASE(R)                                                   \
  case R:                                                                    \
    trellis::k_trellis_batched_dense_gemv<R##u, 1u>                          \
        <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k); \
    break;

cudaError_t launch_trellis_batched_dense_gemv_w5(int rate_n, const float* x,
                                                 const trellis::BatchedDenseDesc& desc,
                                                 float* workspace, uint32_t* counters, uint32_t K,
                                                 uint32_t split_k, cudaStream_t stream) {
  if (!split_k_bounds_ok(K, split_k) || desc.n_projs == 0u ||
      desc.n_projs > trellis::MAX_BATCH_PROJS || desc.blk_offsets[0] != 0u ||
      !erallm::is_supported_stq_rate(rate_n) || !ptr_aligned(x, 4u) ||
      (split_k > 1u && (!ptr_aligned(workspace, 4u) || !ptr_aligned(counters, 4u)))) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t p = 0u; p < desc.n_projs; ++p) {
    if (desc.n_cols[p] == 0u || (desc.n_cols[p] & 127u) != 0u ||
        static_cast<uint64_t>(desc.blk_offsets[p]) + static_cast<uint64_t>(desc.n_cols[p] >> 7u) !=
            static_cast<uint64_t>(desc.blk_offsets[p + 1u]) ||
        !dense_l2_trellis_ok(rate_n, desc.trellis_p[p]) || !ptr_aligned(desc.suh_p[p], 2u) ||
        !ptr_aligned(desc.svh_p[p], 2u) || !ptr_aligned(desc.y_out_p[p], 4u)) {
      return cudaErrorInvalidValue;
    }
  }
  const uint32_t total_blks = desc.blk_offsets[desc.n_projs];
  if (total_blks == 0u) return cudaErrorInvalidValue;
  const cudaError_t cap = require_l2_stream("batched GEMV");
  if (cap != cudaSuccess) return cap;
  const dim3 grd(total_blks, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    TRELLIS_FOR_EACH_STQ_RATE(W5_BATCHED_CASE)
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}
#undef W5_BATCHED_CASE

cudaError_t dense_gemv_sel(bool on, int rate_n, const float* x, const uint32_t* trellis_u32,
                           const uint16_t* suh_f16, const uint16_t* svh_f16, float* workspace,
                           uint32_t* counters, float* y_out, uint32_t K, uint32_t N,
                           uint32_t split_k, cudaStream_t stream) {
  if (on) {
    return launch_trellis_dense_gemv_w5(rate_n, x, trellis_u32, suh_f16, svh_f16, workspace,
                                        counters, y_out, K, N, split_k, stream);
  }
  return trellis::launch_trellis_dense_gemv(rate_n, x, trellis_u32, suh_f16, svh_f16, workspace,
                                            counters, y_out, K, N, split_k, stream);
}

cudaError_t gdn_out_fused_gemv_sel(bool on, int rate_n, const float* y_raw, const float* z_in,
                                   const float* norm_w, const uint32_t* trellis_u32,
                                   const uint16_t* suh_f16, const uint16_t* svh_f16,
                                   float* workspace, uint32_t* counters, float* y_out, uint32_t K,
                                   uint32_t N, uint32_t split_k, float eps, cudaStream_t stream) {
  if (on) {
    return launch_trellis_gdn_out_fused_gemv_w5(rate_n, y_raw, z_in, norm_w, trellis_u32, suh_f16,
                                                svh_f16, workspace, counters, y_out, K, N, split_k,
                                                eps, stream);
  }
  return trellis::launch_trellis_gdn_out_fused_gemv(rate_n, y_raw, z_in, norm_w, trellis_u32,
                                                    suh_f16, svh_f16, workspace, counters, y_out, K,
                                                    N, split_k, eps, stream);
}

cudaError_t batched_dense_gemv_sel(bool on, int rate_n, const float* x,
                                   const trellis::BatchedDenseDesc& desc, float* workspace,
                                   uint32_t* counters, uint32_t K, uint32_t split_k,
                                   cudaStream_t stream) {
  if (on)
    return launch_trellis_batched_dense_gemv_w5(rate_n, x, desc, workspace, counters, K, split_k,
                                                stream);
  return trellis::launch_trellis_batched_dense_gemv(rate_n, x, desc, workspace, counters, K,
                                                    split_k, stream);
}

}  // namespace w5
