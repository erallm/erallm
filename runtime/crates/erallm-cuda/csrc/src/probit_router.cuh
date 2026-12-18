// Opt-in calibrated probit soft-boundary MoE routing: the one shared device writer (decode, verify, prefill, MTP).
//
// The probit router selects `K + 1` experts (runtime `topk = K + 1`, base hard top-K `K = 8`). Slots `0..K-2` always
// run. Slot `K - 1` / slot `K` blend by `q = Phi(delta / (sqrt(2) * sigma_l)) = 0.5 * (1 + erf(delta / (2 * sigma_l)))`
// (with optional C^1 cubic Hermite cutoff taper over `u = delta / sigma_l in (taper_lo, tau)`) where
// `delta = max(0, z_{K-1} - z_K)` is the router-logit gap of the K-th and (K+1)-th selection. Out of band
// (`sigma_l == 0` or `delta >= tau * sigma_l`) the writer emits the exact CUDA hard top-K weights (same op order as
// `k_router_topk_plus_shared` / `k_moe_prefill_router_topk`) and the dead-slot sentinel in slot `K`. In band, a slot
// `K` weight that rounds to `0.0f` also becomes the sentinel. The sentinel id is `-1` (never `ne`, which is the
// decode shared-expert id) with weight `0.0f`; every consumer treats `eid < 0 || eid >= num_experts` as "no expert".
//
// `erf` is the Abramowitz-Stegun 7.1.26 polynomial, byte-for-byte the Metal `stq_probit_erf_pos` (`probit.rs`), so
// both backends compute the same `q` for the same `(delta, sigma_l)`. Weights are rounded with `bf16_round_f32`
// exactly like the hard CUDA routers, so decode and prefill agree.
#pragma once

// clang-format off
#include "q4_device_math.cuh"

#include <cuda_runtime.h>
#include <cstdint>
// clang-format on

namespace probit {

// Base (hard) top-K supported by the probit router; runtime top-K is `BASE_TOPK + 1`.
constexpr uint32_t BASE_TOPK = 8u;
// Dead-slot expert id.
constexpr int32_t SENTINEL_EID = -1;
// Kernel mode/taper flags matching ERALLM_CUDA_PROBIT_FLAG_{CHEAP,TAPER}.
constexpr uint32_t FLAG_CHEAP = 1u << 0;
constexpr uint32_t FLAG_TAPER = 1u << 1;

__device__ __forceinline__ float stq_probit_erf_pos(float x) {
  const float t = 1.0f / (1.0f + 0.3275911f * x);
  const float poly =
      (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
       0.254829592f) *
      t;
  return 1.0f - poly * expf(-x * x);
}

// q = Phi(delta / (sqrt(2) * sigma_l)); caller guarantees `sigma_l > 0` and `delta >= 0`.
__device__ __forceinline__ float probit_q(float delta, float sigma_l) {
  return 0.5f * (1.0f + stq_probit_erf_pos(delta / (2.0f * sigma_l)));
}

// Optional C^1 cubic Hermite cutoff taper over `u = delta / sigma_l in (taper_lo, tau)`.
// When `FLAG_TAPER` is clear, returns exact `probit_q(delta, sigma_l)`.
__device__ __forceinline__ float probit_q_tapered(float delta, float sigma_l, float tau,
                                                  uint32_t flags, float taper_lo) {
  if (delta >= tau * sigma_l) return 1.0f;
  const float q_raw = probit_q(delta, sigma_l);
  if ((flags & FLAG_TAPER) != 0u) {
    const float u = delta / sigma_l;
    if (u > taper_lo) {
      const float t = fminf(1.0f, (u - taper_lo) / (tau - taper_lo));
      const float h = t * t * (3.0f - 2.0f * t);
      return fminf(1.0f, q_raw + h * (1.0f - q_raw));
    }
  }
  return q_raw;
}

// Writes the `K + 1` routed slots of one token (`K = topk - 1`). `sk` / `pk`: selection order (value-descending
// softmax probability, ties to the lower id) and the selected full-softmax probabilities; `smk` = `pk[0] + ... +
// pk[K-1]` accumulated in selection order (the hard router's `s_wsum`); `delta` = logit gap of selections K-1 / K.
// `stats` (optional 2 x unsigned long long: `[0] = extra_dispatches`, `[1] = total_token_layers`) may be null.
// Requires `norm_topk_prob` (validated at engine create).
__device__ __forceinline__ void probit_write(const uint32_t* sk, const float* pk, uint32_t topk,
                                             float smk, float delta, float sigma_l, float tau,
                                             uint32_t flags, float taper_lo, int32_t* ids,
                                             float* wts, unsigned long long* stats = nullptr) {
  const uint32_t K = topk - 1u;
  bool live9 = false;
  if (sigma_l > 0.0f && delta < tau * sigma_l) {
    const float q = probit_q_tapered(delta, sigma_l, tau, flags, taper_lo);
    float w9 = 0.0f;
    if ((flags & FLAG_CHEAP) != 0u) {
      // Single-denominator mass-preserving split: leaves top-(K-1) weights untouched and splits w_K^(0).
      const float inv_smk = (smk > 0.0f) ? (1.0f / smk) : 0.0f;
      for (uint32_t k = 0u; k + 1u < K; ++k) {
        ids[k] = static_cast<int32_t>(sk[k]);
        wts[k] = q4math::bf16_round_f32(pk[k] * inv_smk);
      }
      const float wk = pk[K - 1u] * inv_smk;
      ids[K - 1u] = static_cast<int32_t>(sk[K - 1u]);
      wts[K - 1u] = q4math::bf16_round_f32(q * wk);
      w9 = q4math::bf16_round_f32((1.0f - q) * wk);
    } else {
      const float sm1 = smk - pk[K - 1u] + pk[K];
      const float c_sh = (smk > 0.0f ? (q / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q) / sm1) : 0.0f);
      for (uint32_t k = 0u; k + 1u < K; ++k) {
        ids[k] = static_cast<int32_t>(sk[k]);
        wts[k] = q4math::bf16_round_f32(pk[k] * c_sh);
      }
      ids[K - 1u] = static_cast<int32_t>(sk[K - 1u]);
      wts[K - 1u] = q4math::bf16_round_f32((smk > 0.0f) ? (q * pk[K - 1u] / smk) : 0.0f);
      w9 = q4math::bf16_round_f32((sm1 > 0.0f) ? ((1.0f - q) * pk[K] / sm1) : 0.0f);
    }
    ids[K] = (w9 > 0.0f) ? static_cast<int32_t>(sk[K]) : SENTINEL_EID;
    wts[K] = (w9 > 0.0f) ? w9 : 0.0f;
    live9 = (w9 > 0.0f);
  } else {
    // Exactly the hard CUDA top-K writer: `inv_w = 1 / s_wsum`, `bf16_round(p * inv_w)`.
    const float inv_w = (smk > 0.0f) ? (1.0f / smk) : 1.0f;
    for (uint32_t k = 0u; k < K; ++k) {
      ids[k] = static_cast<int32_t>(sk[k]);
      wts[k] = q4math::bf16_round_f32(pk[k] * inv_w);
    }
    ids[K] = SENTINEL_EID;
    wts[K] = 0.0f;
  }
  if (stats != nullptr) {
    atomicAdd(stats + 1u, 1ULL);
    if (live9) atomicAdd(stats + 0u, 1ULL);
  }
}

}  // namespace probit
