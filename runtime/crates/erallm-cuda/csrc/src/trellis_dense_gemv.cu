// trellis-w15 Dense, Batched-Dense, & Fused GDN-Out RMS-Gated CUDA GEMV Kernels (sm_89, 0 spills).
// clang-format off
#include "erallm_internal.h"
#include "trellis_dense_gemv_kern.cuh"
#include "trellis_gemv_core.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
// clang-format on

namespace trellis {

// =============================================================================
// Plain C++ Launch Helpers
// =============================================================================
cudaError_t launch_trellis_dense_gemv(int rate_n, const float* x, const uint32_t* trellis_u32,
                                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                                      float* workspace, uint32_t* counters, float* y_out,
                                      uint32_t K, uint32_t N, uint32_t split_k,
                                      cudaStream_t stream) {
  if (K == 0u || N == 0u || (K & 127u) != 0u || (N & 127u) != 0u || split_k == 0u ||
      split_k > (K >> 7u) || split_k > 65535u) {
    return cudaErrorInvalidValue;
  }
  const dim3 grd(N >> 7u, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_dense_gemv<32u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 42:
      k_trellis_dense_gemv<42u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 48:
      k_trellis_dense_gemv<48u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 52:
      k_trellis_dense_gemv<52u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 56:
      k_trellis_dense_gemv<56u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 64:
      k_trellis_dense_gemv<64u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 72:
      k_trellis_dense_gemv<72u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 80:
      k_trellis_dense_gemv<80u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    case 96:
      k_trellis_dense_gemv<96u, 0u><<<grd, blk, 0, stream>>>(
          x, trellis_u32, suh_f16, svh_f16, workspace, counters, y_out, K, N, split_k);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_gdn_out_fused_gemv(int rate_n, const float* y_raw, const float* z_in,
                                              const float* norm_w, const uint32_t* trellis_u32,
                                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                                              float* workspace, uint32_t* counters, float* y_out,
                                              uint32_t K, uint32_t N, uint32_t split_k, float eps,
                                              cudaStream_t stream) {
  if (K == 0u || N == 0u || (K & 127u) != 0u || (N & 127u) != 0u || split_k == 0u ||
      split_k > (K >> 7u) || split_k > 65535u) {
    return cudaErrorInvalidValue;
  }
  const dim3 grd(N >> 7u, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_gdn_out_fused_gemv<32u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 42:
      k_trellis_gdn_out_fused_gemv<42u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 48:
      k_trellis_gdn_out_fused_gemv<48u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 52:
      k_trellis_gdn_out_fused_gemv<52u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 56:
      k_trellis_gdn_out_fused_gemv<56u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 64:
      k_trellis_gdn_out_fused_gemv<64u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 72:
      k_trellis_gdn_out_fused_gemv<72u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 80:
      k_trellis_gdn_out_fused_gemv<80u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    case 96:
      k_trellis_gdn_out_fused_gemv<96u, 0u>
          <<<grd, blk, 0, stream>>>(y_raw, z_in, norm_w, trellis_u32, suh_f16, svh_f16, workspace,
                                    counters, y_out, K, N, split_k, eps);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cudaError_t launch_trellis_batched_dense_gemv(int rate_n, const float* x,
                                              const BatchedDenseDesc& desc, float* workspace,
                                              uint32_t* counters, uint32_t K, uint32_t split_k,
                                              cudaStream_t stream) {
  if (K == 0u || (K & 127u) != 0u || desc.n_projs == 0u || desc.n_projs > MAX_BATCH_PROJS ||
      split_k == 0u || split_k > (K >> 7u) || split_k > 65535u || desc.blk_offsets[0] != 0u) {
    return cudaErrorInvalidValue;
  }
  for (uint32_t p = 0u; p < desc.n_projs; ++p) {
    if (desc.n_cols[p] == 0u || (desc.n_cols[p] & 127u) != 0u) return cudaErrorInvalidValue;
    if (desc.blk_offsets[p + 1u] != desc.blk_offsets[p] + (desc.n_cols[p] >> 7u)) {
      return cudaErrorInvalidValue;
    }
  }
  const uint32_t total_blks = desc.blk_offsets[desc.n_projs];
  if (total_blks == 0u) return cudaErrorInvalidValue;
  const dim3 grd(total_blks, split_k, 1u);
  const dim3 blk(256u, 1u, 1u);
  switch (rate_n) {
    case 32:
      k_trellis_batched_dense_gemv<32u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 42:
      k_trellis_batched_dense_gemv<42u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 48:
      k_trellis_batched_dense_gemv<48u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 52:
      k_trellis_batched_dense_gemv<52u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 56:
      k_trellis_batched_dense_gemv<56u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 64:
      k_trellis_batched_dense_gemv<64u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 72:
      k_trellis_batched_dense_gemv<72u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 80:
      k_trellis_batched_dense_gemv<80u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    case 96:
      k_trellis_batched_dense_gemv<96u, 0u>
          <<<grd, blk, 0, stream>>>(x, desc, workspace, counters, K, split_k);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace trellis
