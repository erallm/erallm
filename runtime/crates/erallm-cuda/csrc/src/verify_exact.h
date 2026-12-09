// M=1-exact multi-row (M = 1..6) speculative-verify kernels (sm_89, 0 spills).
// Every row reproduces the serial M = 1 decode arithmetic bit-for-bit: same TRELLIS trellis decode, same per-lane
// `fmaf` chains and tile order, same warp reduction, same split-K partition and ordered split-K sum, same H128
// epilogue. Weights are decoded ONCE per CTA and applied to all M rows, so verify reads each weight once.
#pragma once

// clang-format off
#include "erallm_internal.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
// clang-format on

namespace vx {

static constexpr uint32_t VX_MAX_M = 6u;

// Split-K scratch for the dense launchers: `ws` holds `split_k * VX_MAX_M * total_cols` floats and `ctrs`
// holds one self-resetting counter per 128-column block (zero-initialized once).
struct VxWs {
  float* ws = nullptr;
  size_t ws_floats = 0u;
  uint32_t* ctrs = nullptr;
  size_t ctr_slots = 0u;
};

// Batched shared-input dense GEMV: `desc.y_out_p[p]` is row-major `[M, desc.n_cols[p]]`, `x_m` is `[M, K]`.
// `split_k` MUST equal the M = 1 decode split for the same projection set (bit-exact contract).
cudaError_t launch_vx_batched_gemv(int rate_n, const float* x_m,
                                   const trellis::BatchedDenseDesc& desc, uint32_t M, uint32_t K,
                                   uint32_t split_k, const VxWs& w, cudaStream_t stream);

cudaError_t launch_vx_dense_gemv(int rate_n, const float* x_m, const uint32_t* trellis_u32,
                                 const uint16_t* suh_f16, const uint16_t* svh_f16, float* y_m,
                                 uint32_t M, uint32_t K, uint32_t N, uint32_t split_k,
                                 const VxWs& w, cudaStream_t stream);

// Fused GDN RMS-gated sigmoid + `gdn_out_proj` (dv == 128), bit-identical per row to `k_trellis_gdn_out_fused_gemv`.
cudaError_t launch_vx_gdn_out_fused(int rate_n, const float* y_raw_m, const float* z_m,
                                    const float* norm_w, const uint32_t* trellis_u32,
                                    const uint16_t* suh_f16, const uint16_t* svh_f16, float* y_m,
                                    uint32_t M, uint32_t K, uint32_t N, uint32_t split_k, float eps,
                                    const VxWs& w, cudaStream_t stream);

// Ragged MoE (routed + shared expert as index `num_experts - 1`) over the deduplicated expert set produced by
// `launch_vx_moe_dedup`. Per (token, slot) bit-identical to `launch_trellis_ragged_moe` with the same splits.
struct VxMoeBufs {
  uint32_t* u_count = nullptr;  // [1]
  int32_t* u_eids = nullptr;    // [max_u]
  uint32_t* u_mask = nullptr;   // [max_u]
  float* u_wt = nullptr;        // [max_u, VX_MAX_M]
  int32_t* u_slot = nullptr;    // [max_u, VX_MAX_M]
  float* part_gu = nullptr;     // [max_u, 2, sk_gu, VX_MAX_M, I]
  uint32_t* ctr_gu = nullptr;   // [max_u, I / 128] zero-initialized, self-resetting
  float* down_x = nullptr;      // [max_u, VX_MAX_M, I]
  float* part_dn = nullptr;     // [max_u, sk_dn, VX_MAX_M, D]
  uint32_t* ctr_dn = nullptr;   // [max_u, D / 128] zero-initialized, self-resetting
  float* slot_out = nullptr;    // [VX_MAX_M, topk_total, D]
  uint32_t max_u = 0u;
};

size_t vx_moe_part_gu_floats(uint32_t max_u, uint32_t I, uint32_t sk_gu);
size_t vx_moe_part_dn_floats(uint32_t max_u, uint32_t D, uint32_t sk_dn);

cudaError_t launch_vx_moe(const float* x_m, const int32_t* topk_ids_m, const float* topk_wts_m,
                          const int32_t* gate_rates, const int64_t* gate_trellis_p,
                          const int64_t* gate_suh_p, const int64_t* gate_svh_p,
                          const int32_t* up_rates, const int64_t* up_trellis_p,
                          const int64_t* up_suh_p, const int64_t* up_svh_p,
                          const int32_t* down_rates, const int64_t* down_trellis_p,
                          const int64_t* down_suh_p, const int64_t* down_svh_p, const VxMoeBufs& b,
                          float* y_m, uint32_t M, uint32_t D, uint32_t I, uint32_t num_experts,
                          uint32_t topk_total, uint32_t sk_gu, uint32_t sk_dn, cudaStream_t stream);

}  // namespace vx
