// Wave 6C bit-identical kernel replacements (internal launchers, no C-ABI exports).
#pragma once

// clang-format off
#include "wave6c_qsa_score_plan.h"  // qsa_score_pool_par_ok / _plan / _args_ok (portable)

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace w6c {

// Pool-parallel QSA prefill scorer (`wave6c_qsa_score.cu`): same scores, bit for bit, as
// `q4qsa2::k_qsa_prefill_score_tile_q16` for idx_hd == 128 (any idx_nh >= 1). Same argument contract, validated by
// `qsa_score_pool_par_plan` before any CUDA call: cudaErrorInvalidValue unless the verdict is `launch` (kernel
// enqueued) or `no_pools` (cudaSuccess, nothing enqueued).
// Finite-range FP32 contract (mem_2f32b23a): every `idx_q_rot` and `idx_k_pool` value must be a finite FP32 value,
// bounded so that each per-lane 4-term fmaf chain, the 32-lane xor-tree dot product and the `idx_nh`-head positive
// dot accumulation (`total += dot * rsqrt(idx_hd)`) all stay finite in IEEE FP32 (no overflow to +Inf, no NaN from
// Inf - Inf). Inputs outside this bound are outside the contract: bit identity with the reference is guaranteed only
// inside it, and there is no extreme-value or subnormal scalar fallback loop.
cudaError_t launch_qsa_prefill_score_pool_par(const float* idx_q_rot, const float* idx_k_pool,
                                              float* scores, uint32_t bt, uint32_t row_pos0,
                                              uint32_t stride, uint32_t idx_nh, uint32_t idx_hd,
                                              uint32_t kpool, cudaStream_t stream);

}  // namespace w6c
