// bit-identical kernel fusions (internal launchers, no C-ABI exports).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "prefill_fusion_plan.h"  // gdn_norm_prep_plan (portable)

namespace pfuse {

// GDN gated RMSNorm (`k_rms_gated_sigmoid_2d`) fused into the out-projection STQ input prep
// (`k_trellis_h128_in_f16_rowscale`): writes the same `out_f16 [T, K]` and `row_scales [T]` bits as the two launches,
// without the FP32 `out [T, K]` round trip. Self-validating: cudaErrorInvalidValue, before any CUDA call, unless
// `gdn_norm_prep_plan` on these arguments returns `launch`.
// Finite-range FP32 contract (mem_2f32b23a): finite y / z / norm_w / suh; the per-element op order of both former
// kernels is the whole numeric contract, with no extreme-value or subnormal special case and no fallback path.
cudaError_t launch_gdn_norm_prep(const float* y_raw, const float* z_in, const float* norm_w,
                                 const uint16_t* suh_f16, uint16_t* out_f16, float* row_scales,
                                 uint32_t T, uint32_t nv, uint32_t dv, uint32_t k_out, float eps,
                                 cudaStream_t stream);

// MoE gate + up STQ-MMA of the FP32-accumulate pv2 mode with m-adaptive multi-N-block CTAs: the same y_gate / y_up
// bits as `k_trellis_moe_mma_gate_up_v2<false>` (grid (I / 128, max_tiles, 2), block 256). Self-validating:
// cudaErrorInvalidValue, before any CUDA call, unless `moe_nb_plan` accepts both projections (K = D, N = I).
// Finite FP32 contract (mem_2f32b23a): finite FP16 A and finite svh / row scales; pv2's per-element MMA chain and
// epilogue are the whole numeric contract (no extreme-value special case, no fallback path).
cudaError_t launch_moe_gu_nb(const uint16_t* a_gate_f16, const uint16_t* a_up_f16,
                             const float* sc_gate, const float* sc_up, const uint32_t* d_num_tiles,
                             const int32_t* tile_e, const uint32_t* tile_start,
                             const uint32_t* tile_len, const int32_t* gate_rates,
                             const int64_t* gate_trellis_p, const int64_t* gate_svh_p,
                             const int32_t* up_rates, const int64_t* up_trellis_p,
                             const int64_t* up_svh_p, float* y_gate_f32, float* y_up_f32,
                             uint32_t max_tiles, uint32_t D, uint32_t I, cudaStream_t stream);

// MoE down STQ-MMA + slot scatter, same contract: the y_moe_slots bits of `k_trellis_moe_mma_down_scatter_v2<false>`
// (grid (D / 128, max_tiles, 1)); `moe_nb_plan` with the scatter operands (K = I, N = D).
cudaError_t launch_moe_dn_nb(const uint16_t* a_dn_f16, const float* sc_dn,
                             const uint32_t* d_num_tiles, const int32_t* tile_e,
                             const uint32_t* tile_start, const uint32_t* tile_len,
                             const int32_t* perm_tok, const int32_t* perm_slot,
                             const float* perm_wt, const int32_t* down_rates,
                             const int64_t* down_trellis_p, const int64_t* down_svh_p,
                             float* y_moe_slots, uint32_t max_tiles, uint32_t I, uint32_t D,
                             uint32_t topk, cudaStream_t stream);

}  // namespace pfuse
