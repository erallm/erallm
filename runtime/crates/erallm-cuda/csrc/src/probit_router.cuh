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
__device__ __forceinline__ void probit_k10_bump_pair(float v0, float v1, float v2, float v3,
                                                     uint32_t& c0, uint32_t& c1, uint32_t& c2,
                                                     uint32_t& c3, uint32_t& c4, uint32_t& c5) {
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
  const uint32_t p = (a == 0u) ? (b - 1u) : ((a == 1u) ? (b + 1u) : 5u);
  if (p == 0u) {
    ++c0;
  } else if (p == 1u) {
    ++c1;
  } else if (p == 2u) {
    ++c2;
  } else if (p == 3u) {
    ++c3;
  } else if (p == 4u) {
    ++c4;
  } else {
    ++c5;
  }
}

// Writes the `K + 2 = 10` routed slots of one token under `FLAG_K10` (`K = BASE_TOPK = 8`).
// `lg_b = {z_6, z_7, z_8, z_9}` are the logits of selections `K-2..K+1`; `smk` = sum of `pk[0..K]`.
// Branch 0: hard top-8 + sentinels in slots 8, 9.
// Branch 1 (`d9 < tau*sigma <= d10`): exact Ref K+1 blend in slots 0..8, sentinel in slot 9.
// Branch 2 (`d10 < tau*sigma`): 6-pair 32-pt antithetic Halton QMC (+ optional C^1 Hermite taper to Branch 1).
__device__ __forceinline__ void probit_write_k10(const uint32_t* sk, const float* pk, float smk,
                                                 const float lg_b[4], float sigma_l, float tau,
                                                 uint32_t flags, float taper_lo, int32_t* ids,
                                                 float* wts, unsigned long long* stats = nullptr) {
  constexpr uint32_t K = BASE_TOPK;
  const float d9 = fmaxf(0.0f, lg_b[1] - lg_b[2]);
  const float d10 = fmaxf(0.0f, lg_b[1] - lg_b[3]);
  unsigned long long extra = 0ULL;
  if (!(sigma_l > 0.0f && d9 < tau * sigma_l)) {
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
    // Canonical ZCA-whitened antithetic 32-pt Halton normal half-table (shared verbatim with Rust & Metal).
    // clang-format off
    constexpr float kU[16][4] = {
        {-0.232906401f, -0.712804854f, -1.100437403f, -1.278355479f},
        {-0.748881221f,  0.386901706f, -0.388793945f, -0.622937977f},
        { 0.581886351f, -1.477847576f,  0.291923821f, -0.287849098f},
        {-1.182724714f, -0.261540025f,  0.883507788f,  0.165167317f},
        { 0.300042003f,  0.986863375f, -1.965705276f,  0.598059714f},
        {-0.476831436f, -0.936134219f, -0.841788888f,  0.982689679f},
        { 1.138751626f,  0.091369152f, -0.193347573f, -2.134204388f},
        {-1.538500905f,  1.271099687f,  0.262566328f, -0.981409311f},
        {-0.009501562f, -2.263042450f,  1.063658714f, -0.692525804f},
        {-0.761382222f, -0.573919296f, -1.750908256f, -0.323454112f},
        { 1.007992029f,  0.791809142f, -0.552478254f,  0.335286796f},
        {-1.099966884f, -1.380220890f, -0.168532684f,  0.481663793f},
        { 0.665305197f,  0.157291681f,  0.687599778f,  1.323871851f},
        {-0.020299850f,  0.992438495f,  1.308547139f, -1.691880226f},
        { 1.403579593f, -0.789222300f, -1.334086299f, -1.048858166f},
        {-2.108914614f, -0.015090885f, -0.773033559f, -0.618417919f},
    };
    // clang-format on
    uint32_t cnt0 = 0u, cnt1 = 0u, cnt2 = 0u, cnt3 = 0u, cnt4 = 0u, cnt5 = 0u;
#pragma unroll 16
    for (uint32_t m = 0u; m < 16u; ++m) {
      const float du0 = sigma_l * kU[m][0];
      const float du1 = sigma_l * kU[m][1];
      const float du2 = sigma_l * kU[m][2];
      const float du3 = sigma_l * kU[m][3];
      probit_k10_bump_pair(lg_b[0] + du0, lg_b[1] + du1, lg_b[2] + du2, lg_b[3] + du3, cnt0, cnt1,
                           cnt2, cnt3, cnt4, cnt5);
      probit_k10_bump_pair(lg_b[0] - du0, lg_b[1] - du1, lg_b[2] - du2, lg_b[3] - du3, cnt0, cnt1,
                           cnt2, cnt3, cnt4, cnt5);
    }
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
