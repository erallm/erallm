// Local CPU reference implementations matching pure-CUDA GDN/QSA/Argmax kernels.
#pragma once

// clang-format off
#include "erallm_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
// clang-format on

namespace erallm_test {

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
  }
  float next_f32(float lo = -1.0f, float hi = 1.0f) {
    const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

// =============================================================================
// Local CPU Reference Implementations Matching Pure-CUDA Prefill/Argmax Kernels
// =============================================================================
inline void cpu_ref_gdn_prefill_stateful_fp32(const float* Q, const float* K, const float* V,
                                              const float* G, const float* B, float* state,
                                              float* Y, uint32_t T, uint32_t HK, uint32_t HV,
                                              uint32_t DK, uint32_t DV) {
  const uint32_t ratio = HV / HK;
  for (uint32_t ti = 0u; ti < T; ++ti) {
    for (uint32_t hv = 0u; hv < HV; ++hv) {
      const uint32_t hk = hv / ratio;
      const float gt = G[static_cast<size_t>(ti) * HV + hv];
      const float bt = B[static_cast<size_t>(ti) * HV + hv];
      const float* qt = Q + (static_cast<size_t>(ti) * HK + hk) * DK;
      const float* kt = K + (static_cast<size_t>(ti) * HK + hk) * DK;
      const float* vt = V + (static_cast<size_t>(ti) * HV + hv) * DV;
      float* yt = Y + (static_cast<size_t>(ti) * HV + hv) * DV;
      float* st = state + static_cast<size_t>(hv) * DK * DV;
      for (uint32_t v = 0u; v < DV; ++v) {
        float kv = 0.0f;
        for (uint32_t k = 0u; k < DK; ++k) {
          const float s = st[static_cast<size_t>(k) * DV + v] * gt;
          st[static_cast<size_t>(k) * DV + v] = s;
          kv = std::fma(s, kt[k], kv);
        }
        const float delta = (vt[v] - kv) * bt;
        float yv = 0.0f;
        for (uint32_t k = 0u; k < DK; ++k) {
          const float s = std::fma(kt[k], delta, st[static_cast<size_t>(k) * DV + v]);
          st[static_cast<size_t>(k) * DV + v] = s;
          yv = std::fma(s, qt[k], yv);
        }
        yt[v] = yv;
      }
    }
  }
}

inline uint32_t cpu_float_to_ordered_u32(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline std::vector<int32_t> cpu_radix_select_topm(const std::vector<float>& scores,
                                                  uint32_t top_m) {
  const uint32_t np = static_cast<uint32_t>(scores.size());
  std::vector<uint32_t> keys(np);
  for (uint32_t i = 0u; i < np; ++i) keys[i] = cpu_float_to_ordered_u32(scores[i]);
  uint32_t pref = 0u, mask = 0u, rem = top_m;
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    uint32_t hist[256] = {};
    for (uint32_t i = 0u; i < np; ++i) {
      if ((keys[i] & mask) == pref) ++hist[(keys[i] >> shift) & 0xFFu];
    }
    uint32_t gt_cnt = 0u;
    for (int b = 255; b >= 0; --b) {
      const uint32_t ge_cnt = gt_cnt + hist[b];
      if (gt_cnt < rem && ge_cnt >= rem) {
        pref |= (static_cast<uint32_t>(b) << shift);
        mask |= (0xFFu << shift);
        rem -= gt_cnt;
        break;
      }
      gt_cnt = ge_cnt;
    }
  }
  std::vector<int32_t> out;
  out.reserve(top_m);
  for (uint32_t i = 0u; i < np; ++i) {
    if (keys[i] > pref) out.push_back(static_cast<int32_t>(i));
  }
  for (uint32_t i = 0u; i < np && out.size() < top_m; ++i) {
    if (keys[i] == pref) out.push_back(static_cast<int32_t>(i));
  }
  return out;
}

inline void cpu_ref_qsa_prefill_select_pools(const float* idx_q, const float* idx_kp,
                                             int32_t* sel_pools, uint32_t T, uint32_t pos0,
                                             uint32_t idx_nh, uint32_t idx_hd, uint32_t kpool,
                                             uint32_t budget) {
  const uint32_t top_m = budget / kpool;
  const float inv_sq = 1.0f / std::sqrt(static_cast<float>(idx_hd));
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t q_len = pos0 + t + 1u;
    int32_t* dst = sel_pools + static_cast<size_t>(t) * top_m;
    if (q_len <= budget) {
      for (uint32_t m = 0u; m < top_m; ++m) dst[m] = -1;
      continue;
    }
    const uint32_t n_valid = q_len / kpool;
    std::vector<float> pscores(n_valid, 0.0f);
    for (uint32_t p = 0u; p < n_valid; ++p) {
      float s = 0.0f;
      for (uint32_t ih = 0u; ih < idx_nh; ++ih) {
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_hd; ++d) {
          dot = std::fma(idx_q[(t * idx_nh + ih) * idx_hd + d], idx_kp[p * idx_hd + d], dot);
        }
        if (dot > 0.0f) s += dot * inv_sq;
      }
      pscores[p] = s;
    }
    const auto top = cpu_radix_select_topm(pscores, top_m);
    for (uint32_t m = 0u; m < top_m; ++m) dst[m] = top[m];
  }
}

// Mirrors `k_qsa_prefill_sdpa_bf16_hd256` / `k_qsa_prefill_sdpa_bf16_gen` exactly,
// including inner BF16 rounding BEFORE multiplying by sigmoid(gate) (Astra MAJOR 1).
inline void cpu_ref_qsa_prefill_sdpa_online_bf16(const uint16_t* q_bf, const uint16_t* k_bf,
                                                 const uint16_t* v_bf, const float* qp_gate,
                                                 const int32_t* sel_pools, float* out_f32,
                                                 uint32_t T, uint32_t pos0, uint32_t nq,
                                                 uint32_t nkv, uint32_t hd, uint32_t kpool,
                                                 uint32_t budget) {
  const uint32_t gqa = nq / nkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const uint32_t top_m = budget / kpool;
  std::vector<float> acc(hd);
  for (uint32_t t = 0u; t < T; ++t) {
    const uint32_t q_pos = pos0 + t;
    const uint32_t q_len = q_pos + 1u;
    const bool sparse = (sel_pools != nullptr && q_len > budget);
    for (uint32_t h = 0u; h < nq; ++h) {
      const uint32_t kh = h / gqa;
      float m_val = -1e30f;
      float l_val = 0.0f;
      std::fill(acc.begin(), acc.end(), 0.0f);

      auto attend_key = [&](uint32_t k) {
        float dot = 0.0f;
        for (uint32_t d = 0u; d < hd; ++d) {
          const float qv = erallm::bf16_u16_to_f32(q_bf[(t * nq + h) * hd + d]);
          const float kv = erallm::bf16_u16_to_f32(k_bf[(k * nkv + kh) * hd + d]);
          dot = std::fma(qv, kv, dot);
        }
        const float s = dot * scale;
        const float new_m = (s > m_val) ? s : m_val;
        const float alpha = (l_val > 0.0f) ? std::exp(m_val - new_m) : 0.0f;
        const float p = std::exp(s - new_m);
        l_val = l_val * alpha + p;
        m_val = new_m;
        for (uint32_t d = 0u; d < hd; ++d) {
          const float vv = erallm::bf16_u16_to_f32(v_bf[(k * nkv + kh) * hd + d]);
          acc[d] = acc[d] * alpha + p * vv;
        }
      };

      if (!sparse) {
        for (uint32_t k = 0u; k <= q_pos; ++k) attend_key(k);
      } else {
        const int32_t* sp = sel_pools + static_cast<size_t>(t) * top_m;
        for (uint32_t m = 0u; m < top_m; ++m) {
          const uint32_t base = static_cast<uint32_t>(sp[m]) * kpool;
          for (uint32_t off = 0u; off < kpool; ++off) attend_key(base + off);
        }
        const uint32_t tail_lo = (q_len / kpool) * kpool;
        for (uint32_t k = tail_lo; k <= q_pos; ++k) attend_key(k);
      }

      const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      for (uint32_t d = 0u; d < hd; ++d) {
        const float g = qp_gate[((t * nq + h) * 2u + 1u) * hd + d];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float attn_bf16 = erallm::bf16_round_f32_host(acc[d] * inv_l);
        out_f32[(t * nq + h) * hd + d] = erallm::bf16_round_f32_host(attn_bf16 * sig);
      }
    }
  }
}

// Mirrors `k_argmax_stage1_f32` + `k_argmax_stage2_f32` (Astra MINOR 1: `isfinite(v)` filter).
inline uint32_t cpu_ref_argmax_f32(const std::vector<float>& logits) {
  constexpr uint32_t NUM_BLOCKS = 4u;
  float block_v[NUM_BLOCKS];
  uint32_t block_i[NUM_BLOCKS];
  for (uint32_t b = 0u; b < NUM_BLOCKS; ++b) {
    float bv = -std::numeric_limits<float>::infinity();
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t idx = b; idx < static_cast<uint32_t>(logits.size()); idx += NUM_BLOCKS) {
      const float v = logits[idx];
      if (std::isfinite(v) && (v > bv || (v == bv && idx < bi))) {
        bv = v;
        bi = idx;
      }
    }
    block_v[b] = bv;
    block_i[b] = bi;
  }
  float best_v = -std::numeric_limits<float>::infinity();
  uint32_t best_i = 0xFFFFFFFFu;
  for (uint32_t b = 0u; b < NUM_BLOCKS; ++b) {
    const float v = block_v[b];
    const uint32_t idx = block_i[b];
    if (std::isfinite(v) && (v > best_v || (v == best_v && idx < best_i))) {
      best_v = v;
      best_i = idx;
    }
  }
  return (best_i == 0xFFFFFFFFu) ? 0u : best_i;
}

}  // namespace erallm_test
