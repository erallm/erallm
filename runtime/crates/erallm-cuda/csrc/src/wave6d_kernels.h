// Wave 6D bit-identical kernel replacements (internal launchers, no C-ABI exports).
#pragma once

// clang-format off
#include "wave6d_plan.h"  // gdn_prefill_plan, gdn_conv_prep_plan, moe_sum_plan (portable)

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace w6d {

// Tokens per cp.async chunk of the warp-only GDN recurrence. 12 -> ~35 KB smem, which leaves room for one
// z-projection GEMM CTA per SM (CH16 at 46 KB serialized the z GEMM behind the recurrence).
constexpr uint32_t kGdnChunk = 12u;

// Warp-only GDN stateful FP32 prefill recurrence (`wave6d_gdn_core.cu`): same Y and final state, bit for bit, as the
// former 4-warp `k_gdn_prefill_stateful_async` (and the scalar `k_gdn_prefill_stateful_fp32`). cudaErrorInvalidValue
// unless `gdn_prefill_plan` returns `launch` (checked before any CUDA call or pointer arithmetic).
// Finite-range FP32 contract (mem_2f32b23a): Q / K / V / G / B / state are finite FP32 engine activations whose
// per-lane fmaf chains and k-group sums stay finite; bit identity is guaranteed inside that range only, with no
// extreme-value or subnormal special case and no fallback path.
cudaError_t launch_gdn_prefill_stateful_warp(const float* Q, const float* K, const float* V,
                                             const float* G, const float* B, float* state, float* Y,
                                             uint32_t T, uint32_t HK, uint32_t HV, uint32_t DK,
                                             uint32_t DV, uint32_t q_stride_t, uint32_t k_stride_t,
                                             uint32_t v_stride_t, cudaStream_t stream);

// Fused GDN prefill conv1d (klen 4) + SiLU + in-place-equivalent Q / K L2 norm (`wave6d_gdn_prep.cu`): same conv_out
// bits as `k_gdn_conv1d_silu_prefill` followed by `k_gdn_norm_qk_inplace`. Kernel only (reads, never writes,
// `conv_state`); the caller then runs the conv-state update and gate / beta. Self-validating: cudaErrorInvalidValue,
// before any CUDA call, unless `gdn_conv_norm_plan` on these arguments returns `fused` (the grid comes from it).
// Finite-range FP32 contract (mem_2f32b23a): finite mixed_qkv / conv state / conv weights; bit identity holds inside
// that range only, with no extreme-value or subnormal special case and no fallback path.
cudaError_t launch_gdn_conv_norm_prefill(const float* mixed_qkv, const float* conv_state,
                                         const float* conv_w, float* conv_out, uint32_t T,
                                         uint32_t conv_dim, uint32_t nk, uint32_t dk,
                                         cudaStream_t stream);

// float4 MoE prefill combine with evict-first slot loads (`wave6d_moe_sum.cu`): same bits as
// `k_moe_prefill_sum_shared`. Self-validating: cudaErrorInvalidValue, before any CUDA call, unless `moe_sum_plan` on
// these arguments returns `vec4` (the grid comes from it). Finite-range FP32 contract (mem_2f32b23a): finite
// slots / sd / sh_g; no special casing.
cudaError_t launch_moe_sum_shared_v4(const float* slots, const float* sh_g, const float* sd,
                                     float* out, uint32_t T, uint32_t topk, uint32_t D,
                                     cudaStream_t stream);

}  // namespace w6d
