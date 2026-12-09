// Wave 6D portable host argument validation for the bit-identical kernel replacements (CPU-tested; no CUDA include).
// Every check runs before any pointer arithmetic or early exit: null pointers, shapes, grid limits and the byte
// extents each kernel indexes (<= PTRDIFF_MAX, computed with overflow-checked 64-bit arithmetic).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define W6D_HD __host__ __device__
#else
#define W6D_HD
#endif

namespace w6d {

static_assert(sizeof(size_t) == 8u, "Wave 6D element offsets need a 64-bit size_t");

// Element offset `ti * stride_t + head * dim + col` with every product in 64 bits. `gdn_prefill_plan` accepts
// head * dim up to 2^32 and beyond (e.g. HK = 2^25 with DK = 128, or HV = 8192 with DV = 2^19), where a uint32_t
// `head * dim` would wrap to 0; each term is two 32-bit factors (< 2^64) and the sum is bounded by the plan's
// PTRDIFF_MAX byte extents, so the result is exact for every accepted shape.
W6D_HD inline size_t gdn_head_elem_offset(uint32_t ti, uint32_t stride_t, uint32_t head,
                                          uint32_t dim, uint32_t col) {
  return static_cast<size_t>(ti) * stride_t + static_cast<size_t>(head) * dim + col;
}

// Checked `a * b + c` elements of `elem_bytes` bytes: true iff the byte extent is <= PTRDIFF_MAX.
inline bool span_ok(uint64_t a, uint64_t b, uint64_t c, uint64_t elem_bytes) {
  constexpr uint64_t kMax = static_cast<uint64_t>(PTRDIFF_MAX);
  if (elem_bytes == 0u || (b != 0u && a > kMax / b)) return false;
  const uint64_t ab = a * b;
  if (c > kMax - ab) return false;
  return ab + c <= kMax / elem_bytes;
}

// ---- GDN stateful FP32 prefill recurrence (`launch_gdn_prefill_stateful_fp32` -> warp-only kernel) ----
enum class GdnVerdict : uint8_t {
  launch,  // valid and Q / K 16-byte aligned with strides % 4 == 0: warp-only cp.async kernel
  misaligned,  // valid, but Q / K alignment or stride rules the cp.async kernel out: exact scalar kernel
  null_ptr,         // Q, K, V, G, B, state or Y is null
  bad_shape,        // T == 0, HK == 0, HV % HK != 0, DV == 0 or DK not in {64, 128}
  grid_overflow,    // HV > 2^31 - 1 or ceil(DV / 16) > 65535
  extent_overflow,  // a Q / K / V / G / B / state / Y byte extent exceeds PTRDIFF_MAX
};

struct GdnPlan {
  GdnVerdict verdict = GdnVerdict::null_ptr;
  uint32_t gx = 0u;  // HV
  uint32_t gy = 0u;  // ceil(DV / 16)
};

inline GdnPlan gdn_prefill_plan(const float* Q, const float* K, const float* V, const float* G,
                                const float* B, const float* state, const float* Y, uint32_t T,
                                uint32_t HK, uint32_t HV, uint32_t DK, uint32_t DV,
                                uint32_t q_stride_t, uint32_t k_stride_t, uint32_t v_stride_t) {
  GdnPlan p{};
  if (Q == nullptr || K == nullptr || V == nullptr || G == nullptr || B == nullptr ||
      state == nullptr || Y == nullptr) {
    return p;
  }
  p.verdict = GdnVerdict::bad_shape;
  if (T == 0u || HK == 0u || HV == 0u || (HV % HK) != 0u || DV == 0u || (DK != 64u && DK != 128u))
    return p;
  const uint64_t gy = (static_cast<uint64_t>(DV) + 15u) / 16u;
  p.verdict = GdnVerdict::grid_overflow;
  if (HV > 0x7FFFFFFFu || gy > 65535u) return p;
  const uint64_t t1 = static_cast<uint64_t>(T) - 1u;
  const uint64_t hv = HV;
  p.verdict = GdnVerdict::extent_overflow;
  if (!span_ok(t1, q_stride_t, static_cast<uint64_t>(HK) * DK, sizeof(float)) ||
      !span_ok(t1, k_stride_t, static_cast<uint64_t>(HK) * DK, sizeof(float)) ||
      !span_ok(t1, v_stride_t, hv * DV, sizeof(float)) || !span_ok(T, hv, 0u, sizeof(float)) ||
      !span_ok(hv * DK, DV, 0u, sizeof(float)) ||
      !span_ok(static_cast<uint64_t>(T) * hv, DV, 0u, sizeof(float))) {
    return p;
  }
  p.gx = HV;
  p.gy = static_cast<uint32_t>(gy);
  const bool aligned = (reinterpret_cast<uintptr_t>(Q) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(K) & 15u) == 0u && (q_stride_t & 3u) == 0u &&
                       (k_stride_t & 3u) == 0u;
  p.verdict = aligned ? GdnVerdict::launch : GdnVerdict::misaligned;
  return p;
}

// ---- GDN prefill conv1d + SiLU + Q / K norm + gate / beta (`launch_gdn_conv_prep`) ----
constexpr uint32_t kConvTT = 8u;  // tokens per CTA of the fused conv + norm kernel

enum class ConvVerdict : uint8_t {
  fused,  // klen == 4, dk <= 128, ceil(T / kConvTT) <= 65535: fused conv + SiLU + Q / K norm (gx, gy)
  generic,  // valid, other klen / dk or T > 65535 * kConvTT: the exact conv kernel then the in-place norm
  null_ptr,  // an input, weight, state or output pointer is null
  bad_shape,  // a zero dim, nk * dk > 2^30 - 1, nv * dv > INT32_MAX or conv_dim != 2 * nk * dk + nv * dv
  grid_overflow,  // conv_dim > INT32_MAX, T * nv > 2^32 - 256, T * conv_dim > 2^32 - 256 or T * 2 * nk > INT32_MAX
  extent_overflow,  // a buffer byte extent exceeds PTRDIFF_MAX
};

struct ConvPlan {
  ConvVerdict verdict = ConvVerdict::null_ptr;
  uint32_t gx = 0u;  // fused: 2 * nk + ceil(nv * dv / 128)
  uint32_t gy = 0u;  // fused: ceil(T / kConvTT)
};

inline ConvPlan gdn_conv_prep_plan(const float* mixed_qkv, const float* conv_state,
                                   const float* conv_w, const float* conv_out,
                                   const uint16_t* a_bf16, const uint16_t* b_bf16,
                                   const float* a_log, const float* dt_bias, const float* g_out,
                                   const float* beta_out, uint32_t T, uint32_t conv_dim,
                                   uint32_t klen, uint32_t nk, uint32_t nv, uint32_t dk,
                                   uint32_t dv) {
  ConvPlan p{};
  if (mixed_qkv == nullptr || conv_state == nullptr || conv_w == nullptr || conv_out == nullptr ||
      a_bf16 == nullptr || b_bf16 == nullptr || a_log == nullptr || dt_bias == nullptr ||
      g_out == nullptr || beta_out == nullptr) {
    return p;
  }
  p.verdict = ConvVerdict::bad_shape;
  if (T == 0u || klen == 0u || nk == 0u || nv == 0u || dk == 0u || dv == 0u) return p;
  // Every product below is two 32-bit factors (< 2^64, exact); qk is formed only after nk * dk <= 2^30 - 1, so
  // qk <= 2^31 - 2 and qk + vd < 2^32: no uint64_t wrap can alias conv_dim.
  const uint64_t nkd = static_cast<uint64_t>(nk) * dk;
  const uint64_t vd = static_cast<uint64_t>(nv) * dv;
  if (nkd > 0x3FFFFFFFull || vd > 0x7FFFFFFFull) return p;
  const uint64_t qk = 2ull * nkd;
  if (qk + vd != conv_dim) return p;
  const uint64_t tv = static_cast<uint64_t>(T) * nv;
  p.verdict = ConvVerdict::grid_overflow;
  // The largest uint32_t sum the generic kernels form is T + klen - 2: the conv tap p = t + j <= (T - 1) + (klen - 1)
  // and the conv-state source T + i <= T + (klen - 2). T, klen >= 1 here, so T + klen - 2 cannot underflow.
  if (conv_dim > 0x7FFFFFFFu || tv > 0xFFFFFFFFull - 255u ||
      static_cast<uint64_t>(T) * conv_dim > 0xFFFFFFFFull - 255u ||
      static_cast<uint64_t>(T) * nk > 0x7FFFFFFFull / 2u ||
      static_cast<uint64_t>(T) + klen - 2ull > 0xFFFFFFFFull) {
    return p;
  }
  p.verdict = ConvVerdict::extent_overflow;
  if (!span_ok(T, conv_dim, 0u, sizeof(float)) || !span_ok(conv_dim, klen, 0u, sizeof(float)) ||
      !span_ok(tv, 1u, 0u, sizeof(float)) || !span_ok(nv, 1u, 0u, sizeof(float))) {
    return p;
  }
  // Every generic-route bound (the conv grid ceil(T * conv_dim / 256), the norm grid T * 2 * nk, the gate grid
  // ceil(T * nv / 256), T + klen - 2 and all byte extents) has passed here, so a shape the fused kernel cannot take
  // (klen != 4, dk > 128, or more than 65535 token tiles in grid y) runs the generic kernels: no valid shape is lost.
  const uint64_t gy = (static_cast<uint64_t>(T) + kConvTT - 1u) / kConvTT;
  if (klen != 4u || dk > 128u || gy > 65535u) {
    p.verdict = ConvVerdict::generic;
    return p;
  }
  // conv_dim <= INT32_MAX bounds 2 * nk and ceil(nv * dv / 128) by conv_dim, so gx <= INT32_MAX.
  p.gx = static_cast<uint32_t>(2ull * nk + (vd + 127u) / 128u);
  p.gy = static_cast<uint32_t>(gy);
  p.verdict = ConvVerdict::fused;
  return p;
}

// ---- Fused conv1d (klen 4) + SiLU + Q / K norm kernel alone (`w6d::launch_gdn_conv_norm_prefill`) ----
// Self-contained validation for the direct launcher (it takes no nv / dv: the V region is conv_dim - 2 * nk * dk
// channels). Verdict `fused` with the kernel grid, else null_ptr (mixed_qkv / conv_state / conv_w / conv_out),
// bad_shape (a zero dim, dk > 128 or 2 * nk * dk > conv_dim), grid_overflow (conv_dim > INT32_MAX or
// ceil(T / kConvTT) > 65535) or extent_overflow ([T, conv_dim] or [conv_dim, 4] floats past PTRDIFF_MAX bytes).
// For every argument set `gdn_conv_prep_plan` routes to `fused`, this returns `fused` with the same gx / gy; a
// T > 65535 * kConvTT that the prep plan routes to `generic` is grid_overflow here (grid y is capped at 65535).
inline ConvPlan gdn_conv_norm_plan(const float* mixed_qkv, const float* conv_state,
                                   const float* conv_w, const float* conv_out, uint32_t T,
                                   uint32_t conv_dim, uint32_t nk, uint32_t dk) {
  ConvPlan p{};
  if (mixed_qkv == nullptr || conv_state == nullptr || conv_w == nullptr || conv_out == nullptr)
    return p;
  p.verdict = ConvVerdict::bad_shape;
  if (T == 0u || conv_dim == 0u || nk == 0u || dk == 0u || dk > 128u) return p;
  const uint64_t qk = 2ull * nk * dk;  // < 2^41: exact
  if (qk > conv_dim) return p;
  const uint64_t gy = (static_cast<uint64_t>(T) + kConvTT - 1u) / kConvTT;
  p.verdict = ConvVerdict::grid_overflow;
  if (conv_dim > 0x7FFFFFFFu || gy > 65535u) return p;
  p.verdict = ConvVerdict::extent_overflow;
  if (!span_ok(T, conv_dim, 0u, sizeof(float)) || !span_ok(conv_dim, 4u, 0u, sizeof(float)))
    return p;
  // 2 * nk <= qk <= conv_dim and ceil((conv_dim - qk) / 128) <= conv_dim - qk, so gx <= conv_dim <= INT32_MAX.
  p.gx = static_cast<uint32_t>(2ull * nk + (conv_dim - qk + 127u) / 128u);
  p.gy = static_cast<uint32_t>(gy);
  p.verdict = ConvVerdict::fused;
  return p;
}

// ---- MoE prefill combine `out = fmaf(sh_g, sd, sum_k slots)` (`launch_moe_prefill_sum_shared`) ----
enum class MoeSumVerdict : uint8_t {
  vec4,    // D % 4 == 0, slots / sd / out 16-byte aligned, T <= 65535: float4 kernel, grid (gx, T)
  scalar,  // valid otherwise: one thread per output element, grid gx = ceil(T * D / 256)
  null_ptr,         // slots, sh_g, sd or out is null
  bad_shape,        // T, topk or D is 0
  grid_overflow,    // scalar route with ceil(T * D / 256) > INT32_MAX
  extent_overflow,  // T * topk * D (slots) or T * D (sd / out) floats exceed PTRDIFF_MAX bytes
};

struct MoeSumPlan {
  MoeSumVerdict verdict = MoeSumVerdict::null_ptr;
  uint32_t gx = 0u;
  uint32_t gy = 0u;
};

inline MoeSumPlan moe_sum_plan(const float* slots, const float* sh_g, const float* sd,
                               const float* out, uint32_t T, uint32_t topk, uint32_t D) {
  MoeSumPlan p{};
  if (slots == nullptr || sh_g == nullptr || sd == nullptr || out == nullptr) return p;
  p.verdict = MoeSumVerdict::bad_shape;
  if (T == 0u || topk == 0u || D == 0u) return p;
  p.verdict = MoeSumVerdict::extent_overflow;
  if (!span_ok(static_cast<uint64_t>(T) * topk, D, 0u, sizeof(float)) ||
      !span_ok(T, D, 0u, sizeof(float)))
    return p;
  const bool aligned = (reinterpret_cast<uintptr_t>(slots) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(sd) & 15u) == 0u &&
                       (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
  if ((D & 3u) == 0u && aligned && T <= 65535u) {
    p.gx = ((D >> 2u) + 255u) / 256u;
    p.gy = T;
    p.verdict = MoeSumVerdict::vec4;
    return p;
  }
  const uint64_t blocks = (static_cast<uint64_t>(T) * D + 255u) / 256u;
  if (blocks > 0x7FFFFFFFull) return MoeSumPlan{MoeSumVerdict::grid_overflow, 0u, 0u};
  p.gx = static_cast<uint32_t>(blocks);
  p.gy = 1u;
  p.verdict = MoeSumVerdict::scalar;
  return p;
}

}  // namespace w6d
