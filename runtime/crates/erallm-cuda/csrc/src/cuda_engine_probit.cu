// Router / combine dispatch and exact 9th-expert telemetry for opt-in calibrated probit MoE routing.
//   * probit off (`probit_on == false`, the default): the original hard kernels with the original arguments
//     (`launch_router_gemv_topk_shared_m`, `launch_moe_prefill_router_topk`, `launch_moe_prefill_sum_shared`);
//   * probit on: `topk = 8 + 1` (or `8 + 2` with `FLAG_K10`) routed slots; the probit kernels get this layer's
//     `sigma_l`, `probit_tau`, `probit_flags` (`FLAG_CHEAP | FLAG_TAPER | FLAG_K10`), `probit_taper_lo`, and (for
//     trunk layers) the fixed device `probit_stats_dev` pointer (all constant for the engine lifetime, CUDA Graph
//     safe). The MTP layer keeps `sigma_l = 0` and `probit_is_trunk = false` (hard top-8 + `-1` sentinels in extra
//     slots, excluded from trunk stats).
// Dead-slot consumers: the decode ragged MoE and verify `vx` MoE skip `eid < 0 || eid >= num_experts` (zero partials,
// counters still advanced, slot output 0 / skipped in the reduce); the prefill planner skips the id and the masked
// combine never reads the stale `y_moe_slots` row (aliased over `a_gate` / `a_up`).
// clang-format off
#include "cuda_engine_state.h"

#include <cstdint>
#include <cstdio>
#include <exception>
// clang-format on

using erallm::LayerWeightsGpu;

cudaError_t ErallmCudaEngine::launch_router_m(const LayerWeightsGpu& lw, const uint16_t* x_bf16_m,
                                              float* logits_m, float* sh_logit_m, int32_t* ids_m,
                                              float* wts_m, uint32_t M, cudaStream_t stream) {
  if (!probit_on) {
    return q4dec::launch_router_gemv_topk_shared_m(x_bf16_m, lw.w_rtr.ptr(), lw.w_sg.ptr(),
                                                   logits_m, sh_logit_m, ids_m, wts_m, M, d, ne,
                                                   topk, cfg.norm_topk_prob != 0, stream);
  }
  unsigned long long* stats = lw.probit_is_trunk ? probit_stats_dev.ptr() : nullptr;
  return q4dec::launch_router_gemv_topk_shared_probit_m(
      x_bf16_m, lw.w_rtr.ptr(), lw.w_sg.ptr(), logits_m, sh_logit_m, ids_m, wts_m, M, d, ne, topk,
      lw.probit_sigma, probit_tau, probit_flags, probit_taper_lo, stats, stream);
}

cudaError_t ErallmCudaEngine::launch_prefill_router(const LayerWeightsGpu& lw,
                                                    const uint16_t* r_logits_bf,
                                                    const uint16_t* sh_logits_bf, int32_t* r_idx,
                                                    float* r_sc, float* sh_g, uint32_t T,
                                                    cudaStream_t stream) {
  if (!probit_on) {
    return q4pre::launch_moe_prefill_router_topk(r_logits_bf, sh_logits_bf, r_idx, r_sc, sh_g, T,
                                                 ne, topk, cfg.norm_topk_prob != 0, stream);
  }
  unsigned long long* stats = lw.probit_is_trunk ? probit_stats_dev.ptr() : nullptr;
  return q4pre::launch_moe_prefill_router_topk_probit(r_logits_bf, sh_logits_bf, r_idx, r_sc, sh_g,
                                                      T, ne, topk, lw.probit_sigma, probit_tau,
                                                      probit_flags, probit_taper_lo, stats, stream);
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

ErallmCudaProbitStats ErallmCudaEngine::read_probit_stats(bool zero_after) {
  ErallmCudaProbitStats out{0u, 0u};
  if (!probit_on || probit_stats_dev.ptr() == nullptr || probit_stats_pin.ptr() == nullptr) {
    return out;
  }
  erallm::chk_cuda(
      cudaMemcpyAsync(probit_stats_pin.ptr(), probit_stats_dev.ptr(),
                      2u * sizeof(unsigned long long), cudaMemcpyDeviceToHost, compute_stream),
      "cudaMemcpyAsync(probit_stats)");
  if (zero_after) {
    probit_stats_dev.zero_async(compute_stream);
  }
  erallm::chk_cuda(cudaStreamSynchronize(compute_stream), "cudaStreamSynchronize(probit_stats)");
  out.extra_dispatches = static_cast<uint64_t>(probit_stats_pin.ptr()[0]);
  out.total_token_layers = static_cast<uint64_t>(probit_stats_pin.ptr()[1]);
  return out;
}

void ErallmCudaEngine::print_probit_stats(const char* phase) {
  if (!probit_on || !probit_stats_print) return;
  const ErallmCudaProbitStats st = read_probit_stats(false);
  if (st.total_token_layers == 0u) return;
  const double rate =
      static_cast<double>(st.extra_dispatches) / static_cast<double>(st.total_token_layers);
  const double k_eff = 8.0 + rate;
  std::fprintf(stderr,
               "erallm probit stats (cuda/%s): "
               "{\"extra_dispatches\":%llu,\"total_token_layers\":%llu,\"k_eff\":%.6f}\n",
               phase, static_cast<unsigned long long>(st.extra_dispatches),
               static_cast<unsigned long long>(st.total_token_layers), k_eff);
}

extern "C" int32_t erallm_cuda_probit_stats(ErallmCudaEngine* eng, ErallmCudaProbitStats* out_stats,
                                            int32_t reset, char* err_buf, size_t err_cap) {
  erallm::clear_c_err(err_buf, err_cap);
  try {
    if (eng == nullptr || out_stats == nullptr) {
      erallm::write_c_err(err_buf, err_cap, "erallm_cuda_probit_stats: null pointer argument");
      return -1;
    }
    if (eng->engine_corrupted) {
      erallm::write_c_err(err_buf, err_cap,
                          "erallm_cuda_probit_stats: engine state corrupted; reset() required");
      return -1;
    }
    if (!eng->probit_on) {
      out_stats->extra_dispatches = 0u;
      out_stats->total_token_layers = 0u;
      return 0;
    }
    erallm::EngineEntry entry(eng->device_id, eng->profiler.get(), "erallm_cuda_probit_stats");
    const ErallmCudaProbitStats st = eng->read_probit_stats(reset != 0);
    entry.finish();
    *out_stats = st;
    return 0;
  } catch (const std::exception& e) {
    erallm::write_c_err(err_buf, err_cap, e.what());
    return -1;
  } catch (...) {
    erallm::write_c_err(err_buf, err_cap, "erallm_cuda_probit_stats: unknown C++ exception");
    return -1;
  }
}
