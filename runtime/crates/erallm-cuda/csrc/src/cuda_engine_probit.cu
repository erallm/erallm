// Router / combine dispatch for opt-in calibrated probit soft-boundary MoE routing.
//   * probit off (`probit_on == false`, the default): the original hard kernels with the original arguments
//     (`launch_router_gemv_topk_shared_m`, `launch_moe_prefill_router_topk`, `launch_moe_prefill_sum_shared`);
//   * probit on: `topk = 8 + 1` routed slots; the probit kernels get this layer's `sigma_l` and the engine `tau` as
//     scalar kernel arguments (baked into CUDA Graphs at capture, constant for the engine lifetime). The MTP layer
//     keeps `sigma_l = 0` (hard top-8 + `-1` sentinel in slot 8) so its buffers share the trunk's `topk` stride.
// Dead-slot consumers: the decode ragged MoE and verify `vx` MoE skip `eid < 0 || eid >= num_experts` (zero partials,
// counters still advanced, slot output 0 / skipped in the reduce); the prefill planner skips the id and the masked
// combine never reads the stale `y_moe_slots` row (aliased over `a_gate` / `a_up`).
// clang-format off
#include "cuda_engine_state.h"

#include <cstdint>
// clang-format on

using erallm::LayerWeightsGpu;

cudaError_t ErallmCudaEngine::launch_router_m(const LayerWeightsGpu& lw, const uint16_t* x_bf16_m,
                                              float* logits_m, float* sh_logit_m, int32_t* ids_m,
                                              float* wts_m, uint32_t M, cudaStream_t stream) const {
  if (!probit_on) {
    return q4dec::launch_router_gemv_topk_shared_m(x_bf16_m, lw.w_rtr.ptr(), lw.w_sg.ptr(),
                                                   logits_m, sh_logit_m, ids_m, wts_m, M, d, ne,
                                                   topk, cfg.norm_topk_prob != 0, stream);
  }
  return q4dec::launch_router_gemv_topk_shared_probit_m(
      x_bf16_m, lw.w_rtr.ptr(), lw.w_sg.ptr(), logits_m, sh_logit_m, ids_m, wts_m, M, d, ne, topk,
      lw.probit_sigma, probit_tau, stream);
}

cudaError_t ErallmCudaEngine::launch_prefill_router(const LayerWeightsGpu& lw,
                                                    const uint16_t* r_logits_bf,
                                                    const uint16_t* sh_logits_bf, int32_t* r_idx,
                                                    float* r_sc, float* sh_g, uint32_t T,
                                                    cudaStream_t stream) const {
  if (!probit_on) {
    return q4pre::launch_moe_prefill_router_topk(r_logits_bf, sh_logits_bf, r_idx, r_sc, sh_g, T,
                                                 ne, topk, cfg.norm_topk_prob != 0, stream);
  }
  return q4pre::launch_moe_prefill_router_topk_probit(r_logits_bf, sh_logits_bf, r_idx, r_sc, sh_g,
                                                      T, ne, topk, lw.probit_sigma, probit_tau,
                                                      stream);
}

cudaError_t ErallmCudaEngine::launch_prefill_moe_sum(const float* y_slots, const int32_t* r_idx,
                                                     const float* sh_g, const float* sd, float* out,
                                                     uint32_t T, cudaStream_t stream) const {
  if (!probit_on) {
    return q4pre::launch_moe_prefill_sum_shared(y_slots, sh_g, sd, out, T, topk, d, stream);
  }
  return q4pre::launch_moe_prefill_sum_shared_masked(y_slots, r_idx, sh_g, sd, out, T, topk, d, ne,
                                                     stream);
}
