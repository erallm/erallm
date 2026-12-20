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
// Kernel mode/taper flags matching ERALLM_CUDA_PROBIT_FLAG_{CHEAP,TAPER,K10}.
constexpr uint32_t FLAG_CHEAP = 1u << 0;
constexpr uint32_t FLAG_TAPER = 1u << 1;
constexpr uint32_t FLAG_K10 = 1u << 3;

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

// Strict `>` top-2 selection over 4 boundary logits, mapped to unordered pair 0..5:
// (0,1)->0, (0,2)->1, (0,3)->2, (1,2)->3, (1,3)->4, (2,3)->5.
__device__ __forceinline__ uint32_t probit_k10_pair_idx(float v0, float v1, float v2, float v3) {
  uint32_t i1 = 0u;
  float m1 = v0;
  if (v1 > m1) {
    m1 = v1;
    i1 = 1u;
  }
  if (v2 > m1) {
    m1 = v2;
    i1 = 2u;
  }
  if (v3 > m1) {
    m1 = v3;
    i1 = 3u;
  }
  uint32_t i2 = (i1 == 0u) ? 1u : 0u;
  float m2 = (i1 == 0u) ? v1 : v0;
  if (i1 != 1u && v1 > m2) {
    m2 = v1;
    i2 = 1u;
  }
  if (i1 != 2u && v2 > m2) {
    m2 = v2;
    i2 = 2u;
  }
  if (i1 != 3u && v3 > m2) {
    m2 = v3;
    i2 = 3u;
  }
  const uint32_t a = (i1 < i2) ? i1 : i2;
  const uint32_t b = (i1 < i2) ? i2 : i1;
  return (a == 0u) ? (b - 1u) : ((a == 1u) ? (b + 1u) : 5u);
}

// Warp-cooperative (32 lanes of warp 0) writer for `K + 2 = 10` routed slots under `FLAG_K10`
// (`K = BASE_TOPK = 8`). All 32 lanes of warp 0 MUST call this uniformly; lanes 0..31 each evaluate
// 1 antithetic QMC draw in parallel using explicit `__fmul_rn` + `__fadd_rn`/`__fsub_rn` (no FMA
// contraction, matching the scalar `lg_b[i] +/- (sigma_l * u[i])` rounding bit-for-bit) and reduce
// the 6 unordered pair counts via `__ballot_sync` + `__popc`.
__device__ __forceinline__ void probit_write_k10_warp(const uint32_t* sk, const float* pk,
                                                      float smk, const float lg_b[4],
                                                      const float4* u_half, float sigma_l,
                                                      float tau, uint32_t flags, float taper_lo,
                                                      uint32_t lane, int32_t* ids, float* wts,
                                                      unsigned long long* stats = nullptr) {
  constexpr uint32_t K = BASE_TOPK;
  const float d9 = fmaxf(0.0f, lg_b[1] - lg_b[2]);
  const float d10 = fmaxf(0.0f, lg_b[1] - lg_b[3]);
  unsigned long long extra = 0ULL;
  if (!(sigma_l > 0.0f && d9 < tau * sigma_l)) {
    if (lane != 0u) return;
    const float inv_w = (smk > 0.0f) ? (1.0f / smk) : 1.0f;
    for (uint32_t k = 0u; k < K; ++k) {
      ids[k] = static_cast<int32_t>(sk[k]);
      wts[k] = q4math::bf16_round_f32(pk[k] * inv_w);
    }
    ids[K] = SENTINEL_EID;
    wts[K] = 0.0f;
    ids[K + 1u] = SENTINEL_EID;
    wts[K + 1u] = 0.0f;
  } else if (d10 >= tau * sigma_l) {
    if (lane != 0u) return;
    const float q = probit_q_tapered(d9, sigma_l, tau, flags, taper_lo);
    const float sm1 = smk - pk[K - 1u] + pk[K];
    const float c_sh = (smk > 0.0f ? (q / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q) / sm1) : 0.0f);
    for (uint32_t k = 0u; k + 1u < K; ++k) {
      ids[k] = static_cast<int32_t>(sk[k]);
      wts[k] = q4math::bf16_round_f32(pk[k] * c_sh);
    }
    ids[K - 1u] = static_cast<int32_t>(sk[K - 1u]);
    wts[K - 1u] = q4math::bf16_round_f32((smk > 0.0f) ? (q * pk[K - 1u] / smk) : 0.0f);
    const float w8 = q4math::bf16_round_f32((sm1 > 0.0f) ? ((1.0f - q) * pk[K] / sm1) : 0.0f);
    const bool live9 = (w8 > 0.0f);
    ids[K] = live9 ? static_cast<int32_t>(sk[K]) : SENTINEL_EID;
    wts[K] = live9 ? w8 : 0.0f;
    ids[K + 1u] = SENTINEL_EID;
    wts[K + 1u] = 0.0f;
    extra = live9 ? 1ULL : 0ULL;
  } else {
    const float4 u = u_half[lane & 15u];
    const float du0 = __fmul_rn(sigma_l, u.x);
    const float du1 = __fmul_rn(sigma_l, u.y);
    const float du2 = __fmul_rn(sigma_l, u.z);
    const float du3 = __fmul_rn(sigma_l, u.w);
    const bool pos = (lane < 16u);
    const uint32_t p = probit_k10_pair_idx(pos ? __fadd_rn(lg_b[0], du0) : __fsub_rn(lg_b[0], du0),
                                           pos ? __fadd_rn(lg_b[1], du1) : __fsub_rn(lg_b[1], du1),
                                           pos ? __fadd_rn(lg_b[2], du2) : __fsub_rn(lg_b[2], du2),
                                           pos ? __fadd_rn(lg_b[3], du3) : __fsub_rn(lg_b[3], du3));
    const uint32_t cnt0 = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, p == 0u)));
    const uint32_t cnt1 = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, p == 1u)));
    const uint32_t cnt2 = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, p == 2u)));
    const uint32_t cnt3 = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, p == 3u)));
    const uint32_t cnt4 = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, p == 4u)));
    if (lane != 0u) return;
    const uint32_t cnt5 = 32u - cnt0 - cnt1 - cnt2 - cnt3 - cnt4;
    const float s_safe = pk[0] + pk[1] + pk[2] + pk[3] + pk[4] + pk[5];
    const float p0 = pk[6], p1 = pk[7], p2 = pk[8], p3 = pk[9];
    const float z01 = s_safe + p0 + p1;
    const float z02 = s_safe + p0 + p2;
    const float z03 = s_safe + p0 + p3;
    const float z12 = s_safe + p1 + p2;
    const float z13 = s_safe + p1 + p3;
    const float z23 = s_safe + p2 + p3;
    constexpr float kInv32 = 1.0f / 32.0f;
    const float c01 = (cnt0 > 0u && z01 > 0.0f) ? (static_cast<float>(cnt0) * kInv32 / z01) : 0.0f;
    const float c02 = (cnt1 > 0u && z02 > 0.0f) ? (static_cast<float>(cnt1) * kInv32 / z02) : 0.0f;
    const float c03 = (cnt2 > 0u && z03 > 0.0f) ? (static_cast<float>(cnt2) * kInv32 / z03) : 0.0f;
    const float c12 = (cnt3 > 0u && z12 > 0.0f) ? (static_cast<float>(cnt3) * kInv32 / z12) : 0.0f;
    const float c13 = (cnt4 > 0u && z13 > 0.0f) ? (static_cast<float>(cnt4) * kInv32 / z13) : 0.0f;
    const float c23 = (cnt5 > 0u && z23 > 0.0f) ? (static_cast<float>(cnt5) * kInv32 / z23) : 0.0f;
    const float c_safe = c01 + c02 + c03 + c12 + c13 + c23;
    float w[10];
    for (uint32_t k = 0u; k < 6u; ++k) w[k] = pk[k] * c_safe;
    w[6] = p0 * (c01 + c02 + c03);
    w[7] = p1 * (c01 + c12 + c13);
    w[8] = p2 * (c02 + c12 + c23);
    w[9] = p3 * (c03 + c13 + c23);
    if ((flags & FLAG_TAPER) != 0u) {
      const float u10 = d10 / sigma_l;
      if (u10 > taper_lo) {
        const float t10 = fminf(1.0f, (u10 - taper_lo) / (tau - taper_lo));
        const float h10 = t10 * t10 * (3.0f - 2.0f * t10);
        const float one_m = 1.0f - h10;
        const float q9 = probit_q_tapered(d9, sigma_l, tau, flags, taper_lo);
        const float sm1 = smk - pk[7] + pk[8];
        const float c_sh =
            (smk > 0.0f ? (q9 / smk) : 0.0f) + (sm1 > 0.0f ? ((1.0f - q9) / sm1) : 0.0f);
        for (uint32_t k = 0u; k < 7u; ++k) w[k] = one_m * w[k] + h10 * (pk[k] * c_sh);
        w[7] = one_m * w[7] + h10 * ((smk > 0.0f) ? (q9 * pk[7] / smk) : 0.0f);
        w[8] = one_m * w[8] + h10 * ((sm1 > 0.0f) ? ((1.0f - q9) * pk[8] / sm1) : 0.0f);
        w[9] = one_m * w[9];
      }
    }
    for (uint32_t k = 0u; k < K; ++k) {
      ids[k] = static_cast<int32_t>(sk[k]);
      wts[k] = q4math::bf16_round_f32(w[k]);
    }
    const float w8 = q4math::bf16_round_f32(w[K]);
    const float w9 = q4math::bf16_round_f32(w[K + 1u]);
    const bool live9 = (w8 > 0.0f);
    const bool live10 = (w9 > 0.0f);
    ids[K] = live9 ? static_cast<int32_t>(sk[K]) : SENTINEL_EID;
    wts[K] = live9 ? w8 : 0.0f;
    ids[K + 1u] = live10 ? static_cast<int32_t>(sk[K + 1u]) : SENTINEL_EID;
    wts[K + 1u] = live10 ? w9 : 0.0f;
    extra = (live9 ? 1ULL : 0ULL) + (live10 ? 1ULL : 0ULL);
  }
  if (stats != nullptr) {
    atomicAdd(stats + 1u, 1ULL);
    if (extra > 0ULL) atomicAdd(stats + 0u, extra);
  }
}

}  // namespace probit
