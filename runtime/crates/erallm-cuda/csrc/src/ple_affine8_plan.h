// Native affine-8 PLE projections: weight views and host argument validation (portable, CPU-tested; no CUDA
// include). Layer-1 `ple.key_proj` [H, P] / `ple.value_proj` [D, P] stay affine-8 g64 in VRAM; every consumer
// rebuilds the exact BF16 weight the former load-time copy held (see `affine8_bf16_weight`).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ple_a8 {

// One weight matrix [N, K]: affine-8 g64 (`w_u32` [N, K / 4], `scales` / `biases` BF16 [N, K / 64]) when
// `w_u32 != nullptr`, else BF16 `w_bf16` [N, K].
struct Affine8View {
  const uint32_t* w_u32 = nullptr;
  const uint16_t* scales = nullptr;
  const uint16_t* biases = nullptr;
  const uint16_t* w_bf16 = nullptr;
  bool is_a8() const noexcept { return w_u32 != nullptr; }
};

inline bool aligned_to(const void* p, uintptr_t a) noexcept {
  return (reinterpret_cast<uintptr_t>(p) % a) == 0u;
}

// Row width every PLE projection GEMV needs, for either storage: affine-8 rows load one `uint2` (8 codes) per step,
// BF16 rows one `uint4` (8 values). Shared by the engine-create preflight and `affine8_view_ok`.
constexpr uint32_t kGemvKAlign = 8u;
inline bool gemv_k_ok(uint32_t K) noexcept {
  return K != 0u && (K % kGemvKAlign) == 0u;
}

// Affine-8 rows additionally need one scale / bias per 64 codes.
inline bool affine8_view_ok(const Affine8View& w, uint32_t K) noexcept {
  if (!gemv_k_ok(K)) return false;
  if (w.is_a8()) {
    return (K % 64u) == 0u && w.scales != nullptr && w.biases != nullptr &&
           aligned_to(w.w_u32, 8u) && aligned_to(w.scales, 2u) && aligned_to(w.biases, 2u);
  }
  return w.w_bf16 != nullptr && aligned_to(w.w_bf16, 16u);
}

// Arguments of `launch_affine8_gemv_pair_m` (x [M, K] BF16 -> y1 [M, N1], y2 [M, N2] FP32): one CTA per output
// row (grid.x = N1 + N2 <= INT32_MAX) and token (grid.y = M <= 65535); N2 == 0 ignores w2 / y2.
inline bool gemv_pair_args_ok(const uint16_t* x_bf16, const Affine8View& w1, const Affine8View& w2,
                              const float* y1, const float* y2, uint32_t M, uint32_t N1,
                              uint32_t N2, uint32_t K) noexcept {
  if (x_bf16 == nullptr || y1 == nullptr || !aligned_to(x_bf16, 16u)) return false;
  if (M == 0u || M > 65535u || N1 == 0u) return false;
  if (static_cast<uint64_t>(N1) + N2 > 0x7FFFFFFFull) return false;
  if (!affine8_view_ok(w1, K)) return false;
  if (N2 > 0u && (y2 == nullptr || !affine8_view_ok(w2, K))) return false;
  return true;
}

// Host reference of one dequantized weight, bit for bit what `load_affine_as_bf16` uploaded before: the unfused
// FP32 `q * scale + bias` (RN product, then RN sum; the device uses `__fmul_rn` / `__fadd_rn`, so a finite-input
// product overflow yields inf on both, where `fmaf` would not), then BF16 round-to-nearest-even. Returns the BF16
// value widened to FP32.
inline float bf16_bits_to_f32(uint16_t b) noexcept {
  const uint32_t u = static_cast<uint32_t>(b) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline uint16_t f32_to_bf16_rne_bits(float f) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float affine8_bf16_weight(uint32_t q, uint16_t scale_bf16, uint16_t bias_bf16) noexcept {
  volatile float prod =
      static_cast<float>(q & 0xFFu) * bf16_bits_to_f32(scale_bf16);  // never contracted
  const float v = prod + bf16_bits_to_f32(bias_bf16);
  return bf16_bits_to_f32(f32_to_bf16_rne_bits(v));
}

}  // namespace ple_a8
