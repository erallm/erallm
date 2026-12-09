// Host-side launch contract of the M=1-exact multi-row verify MoE (`launch_vx_moe`), plain C++ so the CPU tests
// check the exact boundary the launcher enforces. Slots per token = routed top-k (C ABI: 1..16) + 1 shared expert,
// so the verify path must accept up to 17 slots; buffers are sized by the runtime `topk_total`, and the dedup /
// gate-up / down / reduce kernels loop over `topk_total` at runtime (no fixed-size per-slot arrays).
#pragma once

#include <algorithm>
#include <cstdint>

namespace vx {

constexpr uint32_t VX_MAX_ROUTED_TOPK = 16u;  // == C ABI `num_experts_per_tok` upper bound
constexpr uint32_t VX_MAX_TOPK_TOTAL = VX_MAX_ROUTED_TOPK + 1u;  // + shared expert slot

inline bool vx_moe_args_ok(uint32_t M, uint32_t max_m, uint32_t D, uint32_t I, uint32_t num_experts,
                           uint32_t topk_total, uint32_t sk_gu, uint32_t sk_dn, uint32_t max_u) {
  return !(M == 0u || M > max_m || D == 0u || I == 0u || (D & 127u) != 0u || (I & 127u) != 0u ||
           topk_total == 0u || topk_total > VX_MAX_TOPK_TOTAL || num_experts == 0u ||
           num_experts > 512u || sk_gu == 0u || sk_gu > (D >> 7u) || sk_dn == 0u ||
           sk_dn > (I >> 7u) || max_u < std::min(num_experts, M * topk_total) || max_u > 65535u);
}

constexpr uint32_t kMaxVerifyM =
    6u;  // == vx::VX_MAX_M == erallm::SPEC_M_MAX (static_assert in cuda_engine_verify.cu)

// Per-row M = 1 positions of the exact verify QSA (`upload_vx_pos`): writes `out[t] = base + t` for t in [0, M) only,
// computed in int64 so no signed int32 overflow is ever evaluated. Returns false (nothing written) unless
// 1 <= M <= kMaxVerifyM, base >= 0 and base + M - 1 <= INT32_MAX.
inline bool fill_vx_pos(int32_t* out, int32_t base, uint32_t M) {
  if (out == nullptr || M == 0u || M > kMaxVerifyM || base < 0) return false;
  if (static_cast<int64_t>(base) + static_cast<int64_t>(M - 1u) > static_cast<int64_t>(INT32_MAX))
    return false;
  for (uint32_t t = 0u; t < M; ++t) out[t] = static_cast<int32_t>(static_cast<int64_t>(base) + t);
  return true;
}

}  // namespace vx
