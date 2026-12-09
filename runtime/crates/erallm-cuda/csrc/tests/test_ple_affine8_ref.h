// 0-GPU checks of the native affine-8 PLE projections (`ple_affine8_plan.h`, `decode_ple_affine8.cu`):
// (1) the in-register weight `bf16(__fadd_rn(__fmul_rn(q, scale), bias))` equals, bit for bit, the load-time BF16
//     copy (`dequant_affine_rows_f32_checked` + `f32_to_bf16_u16_rne`) for every 8-bit code over edge and random
//     BF16 scales / biases, including a finite-input product overflow (q = 2, scale = 2^127, bias = -2^127: inf,
//     where `fmaf` gives 2^127);
// (2) a CPU emulation of `k_affine8_gemv_pair` (codes 8 vi .. 8 vi + 7 per step, group vi / 8, 128 threads, warp
//     butterfly, 4-warp sum) on affine-8 rows equals the `k_bf16_gemv_pair` emulation on the dequantized BF16
//     rows, bit for bit, raw and BF16-rounded;
// (3) `gemv_pair_args_ok` accepts the engine shapes and rejects each null / misaligned view, K % 64 != 0 on an
//     affine-8 view, M outside [1, 65535], N1 == 0 and N1 + N2 > INT32_MAX; linked, the launcher returns
//     cudaErrorInvalidValue for those before any CUDA call.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "erallm_internal.h"
#include "ple_affine8_plan.h"
#include "test_qsa_v2_ref.h"  // V2_CHECK

namespace ple_a8_test {

inline uint16_t bf16_of(float f) {
  return ple_a8::f32_to_bf16_rne_bits(f);
}

// The load-time FP32 dequant: the production `dequant_affine_rows_f32_checked` when linked, else its expression.
inline void load_dequant_rows(const uint32_t* w, const uint16_t* sc, const uint16_t* bi,
                              size_t rows, size_t k_words, float* out) {
#if defined(ERALLM_TEST_LINK_CABI)
  erallm::dequant_affine_rows_f32_checked(w, sc, bi, rows, k_words, 8, 64, rows * (k_words / 16u),
                                          rows * (k_words / 16u), out);
#else
  for (size_t r = 0u; r < rows; ++r) {
    for (size_t c = 0u; c < k_words * 4u; ++c) {
      const uint32_t q = (w[r * k_words + c / 4u] >> (8u * (c % 4u))) & 0xFFu;
      const size_t g = r * (k_words / 16u) + c / 64u;
      volatile float prod =
          static_cast<float>(q) * erallm::bf16_u16_to_f32(sc[g]);  // as the production loop
      out[r * k_words * 4u + c] = prod + erallm::bf16_u16_to_f32(bi[g]);
    }
  }
#endif
}

// CPU emulation of the device `a8_w`: `__fmul_rn` then `__fadd_rn` (volatile: no host FMA contraction).
inline float dev_weight(uint32_t q, uint16_t sc, uint16_t bi) {
  volatile float prod = static_cast<float>(q) * ple_a8::bf16_bits_to_f32(sc);
  return ple_a8::bf16_bits_to_f32(bf16_of(prod + ple_a8::bf16_bits_to_f32(bi)));
}

inline uint32_t f32_bits(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  return u;
}

inline bool test_weight_matches_load_copy() {
  std::mt19937 rng(0x9a8u);
  std::uniform_real_distribution<float> mag(-6.0f, 2.0f);
  std::vector<uint16_t> scales = {bf16_of(1.0f),           bf16_of(-1.0f), bf16_of(1e-30f),
                                  bf16_of(3e38f / 512.0f), bf16_of(0.0f),  bf16_of(7.8125e-3f),
                                  bf16_of(-2.4e-4f)};
  std::vector<uint16_t> biases = {bf16_of(0.0f),          bf16_of(-1.0f), bf16_of(1e-30f),
                                  bf16_of(-3e38f / 2.0f), bf16_of(0.5f),  bf16_of(-0.99609375f),
                                  bf16_of(1.0e-2f)};
  for (int i = 0; i < 200; ++i) {
    const float s = std::pow(10.0f, mag(rng)) * ((rng() & 1u) ? 1.0f : -1.0f);
    scales.push_back(bf16_of(s));
    biases.push_back(bf16_of(-s * static_cast<float>(rng() % 256u)));
  }
  // One affine row of 64 codes 0..63 plus 192..255 per (scale, bias) group, through the production load path.
  for (size_t gi = 0; gi < scales.size(); ++gi) {
    for (uint32_t half = 0u; half < 4u; ++half) {
      uint32_t words[16];
      for (uint32_t w = 0u; w < 16u; ++w) {
        uint32_t p = 0u;
        for (uint32_t j = 0u; j < 4u; ++j) p |= ((half * 64u + w * 4u + j) & 0xFFu) << (8u * j);
        words[w] = p;
      }
      const uint16_t sc = scales[gi], bi = biases[gi];
      float f32[64];
      load_dequant_rows(words, &sc, &bi, 1u, 16u, f32);
      for (uint32_t c = 0u; c < 64u; ++c) {
        const uint32_t q = half * 64u + c;
        const uint16_t load_bf16 = erallm::f32_to_bf16_u16_rne(f32[c]);
        const uint32_t a = f32_bits(ple_a8::bf16_bits_to_f32(load_bf16));
        V2_CHECK(a == f32_bits(dev_weight(q, sc, bi)) &&
                 a == f32_bits(ple_a8::affine8_bf16_weight(q, sc, bi)));
      }
    }
  }
  // Finite inputs whose product overflows: the unfused load path, reference and device give +inf; fmaf would not.
  const uint16_t sc_hi = 0x7F00u, bi_lo = 0xFF00u;  // 2^127, -2^127
  uint32_t words[16] = {2u};                        // one g64 row: codes 2, 0, ..., 0
  float f32[64];
  load_dequant_rows(words, &sc_hi, &bi_lo, 1u, 16u, f32);
  const uint32_t inf_bits = 0x7F800000u;
  V2_CHECK(f32_bits(ple_a8::bf16_bits_to_f32(erallm::f32_to_bf16_u16_rne(f32[0]))) == inf_bits);
  V2_CHECK(f32_bits(dev_weight(2u, sc_hi, bi_lo)) == inf_bits);
  V2_CHECK(f32_bits(ple_a8::affine8_bf16_weight(2u, sc_hi, bi_lo)) == inf_bits);
  V2_CHECK(std::isfinite(
      std::fmaf(2.0f, ple_a8::bf16_bits_to_f32(sc_hi), ple_a8::bf16_bits_to_f32(bi_lo))));
  return true;
}

// Per-row CPU emulation of the 128-thread pair GEMV; `w_at(vi, j)` returns the FP32 weight of code 8 vi + j.
template <class W>
inline float emu_gemv_row(const std::vector<uint16_t>& x, uint32_t K, W w_at, bool round_bf16) {
  float warp_part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t wp = 0u; wp < 4u; ++wp) {
    float lane_acc[32];
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
      float acc = 0.0f;
      for (uint32_t vi = wp * 32u + lane; vi < K / 8u; vi += 128u) {
        for (uint32_t j = 0u; j < 8u; ++j) {
          acc = std::fmaf(w_at(vi, j), ple_a8::bf16_bits_to_f32(x[vi * 8u + j]), acc);
        }
      }
      lane_acc[lane] = acc;
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
      float nxt[32];
      for (uint32_t l = 0u; l < 32u; ++l) nxt[l] = lane_acc[l] + lane_acc[l ^ off];
      std::memcpy(lane_acc, nxt, sizeof(nxt));
    }
    warp_part[wp] = lane_acc[0];
  }
  const float res = warp_part[0] + warp_part[1] + warp_part[2] + warp_part[3];
  return round_bf16 ? ple_a8::bf16_bits_to_f32(bf16_of(res)) : res;
}

inline bool test_gemv_emulation_bitwise() {
  const uint32_t N = 6u, K = 2048u, KW = K / 4u, G = K / 64u;
  std::mt19937 rng(0x51eu);
  std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
  std::vector<uint32_t> w(N * KW);
  std::vector<uint16_t> sc(N * G), bi(N * G), x(K);
  for (auto& v : w) v = static_cast<uint32_t>(rng());
  for (size_t i = 0; i < sc.size(); ++i) {
    sc[i] = bf16_of(std::ldexp(uni(rng), -6));
    bi[i] = bf16_of(-128.0f * ple_a8::bf16_bits_to_f32(sc[i]) + std::ldexp(uni(rng), -9));
  }
  for (auto& v : x) v = bf16_of(uni(rng) * 4.0f);
  std::vector<float> f32(static_cast<size_t>(N) * K);
  load_dequant_rows(w.data(), sc.data(), bi.data(), N, KW, f32.data());
  for (uint32_t r = 0u; r < N; ++r) {
    const auto bf16_at = [&](uint32_t vi, uint32_t j) {
      return ple_a8::bf16_bits_to_f32(erallm::f32_to_bf16_u16_rne(f32[r * K + vi * 8u + j]));
    };
    const auto a8_at = [&](uint32_t vi, uint32_t j) {
      const uint32_t p = w[r * KW + vi * 2u + (j >> 2u)];  // uint2 load: .x = codes 0..3, .y = 4..7
      const uint32_t q = (p >> (8u * (j & 3u))) & 0xFFu;
      return ple_a8::affine8_bf16_weight(q, sc[r * G + (vi >> 3u)], bi[r * G + (vi >> 3u)]);
    };
    for (const bool rnd : {false, true}) {
      const float a = emu_gemv_row(x, K, a8_at, rnd), b = emu_gemv_row(x, K, bf16_at, rnd);
      uint32_t ua = 0u, ub = 0u;
      std::memcpy(&ua, &a, 4u);
      std::memcpy(&ub, &b, 4u);
      V2_CHECK(ua == ub && std::isfinite(a));
    }
  }
  return true;
}

struct PairBufs {
  alignas(16) uint16_t x[64];
  alignas(16) uint32_t w8[32];
  alignas(16) uint16_t sb[16];
  alignas(16) uint16_t wbf[64];
  alignas(16) float y[16];
  ple_a8::Affine8View a8() const {
    ple_a8::Affine8View v;
    v.w_u32 = w8;
    v.scales = sb;
    v.biases = sb + 8;
    return v;
  }
  ple_a8::Affine8View bf() const {
    ple_a8::Affine8View v;
    v.w_bf16 = wbf;
    return v;
  }
};

inline bool test_args_ok() {
  static PairBufs b;
  using ple_a8::gemv_pair_args_ok;
  const ple_a8::Affine8View a8 = b.a8(), bf = b.bf(), none{};
  V2_CHECK(gemv_pair_args_ok(b.x, a8, a8, b.y, b.y + 8, 1u, 8192u, 2048u, 2048u));  // decode
  V2_CHECK(gemv_pair_args_ok(b.x, a8, a8, b.y, b.y + 8, 8u, 8192u, 2048u, 2048u));  // verify M = 8
  V2_CHECK(gemv_pair_args_ok(b.x, bf, a8, b.y, b.y + 8, 1u, 4u, 4u, 64u));          // mixed
  V2_CHECK(gemv_pair_args_ok(b.x, a8, none, b.y, nullptr, 1u, 4u, 0u, 64u));        // N2 == 0
  V2_CHECK(!gemv_pair_args_ok(nullptr, a8, a8, b.y, b.y, 1u, 4u, 4u, 64u));
  V2_CHECK(
      !gemv_pair_args_ok(b.x + 1, a8, a8, b.y, b.y, 1u, 4u, 4u, 64u));  // x not 16-byte aligned
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, nullptr, b.y, 1u, 4u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, nullptr, 1u, 4u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 0u, 4u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 65536u, 4u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 1u, 0u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 1u, 0x7FFFFFFFu, 1u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 1u, 4u, 4u, 0u));
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, a8, b.y, b.y, 1u, 4u, 4u, 72u));  // a8: K % 64 != 0
  V2_CHECK(gemv_pair_args_ok(b.x, bf, bf, b.y, b.y, 1u, 4u, 4u, 72u));  // BF16: K % 8 == 0 suffices
  V2_CHECK(!gemv_pair_args_ok(b.x, bf, bf, b.y, b.y, 1u, 4u, 4u, 68u));
  ple_a8::Affine8View bad = a8;
  bad.scales = nullptr;
  V2_CHECK(!gemv_pair_args_ok(b.x, bad, a8, b.y, b.y, 1u, 4u, 4u, 64u));
  bad = a8;
  bad.biases = nullptr;
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, bad, b.y, b.y, 1u, 4u, 4u, 64u));
  bad = a8;
  bad.w_u32 = b.w8 + 1;  // 4 mod 8
  V2_CHECK(!gemv_pair_args_ok(b.x, bad, a8, b.y, b.y, 1u, 4u, 4u, 64u));
  V2_CHECK(!gemv_pair_args_ok(b.x, none, a8, b.y, b.y, 1u, 4u, 4u, 64u));  // no weight at all
  bad = bf;
  bad.w_bf16 = b.wbf + 4;  // 8 mod 16
  V2_CHECK(!gemv_pair_args_ok(b.x, a8, bad, b.y, b.y, 1u, 4u, 4u, 64u));
  return true;
}

#if defined(ERALLM_HAS_CUDA)
inline bool test_launcher_rejects() {
  static PairBufs b;
  const ple_a8::Affine8View a8 = b.a8(), bf = b.bf();
  ple_a8::Affine8View bad = a8;
  bad.scales = nullptr;
  const auto run = [&](const uint16_t* x, const ple_a8::Affine8View& w1,
                       const ple_a8::Affine8View& w2, float* y2, uint32_t M, uint32_t K) {
    return ple_a8::launch_affine8_gemv_pair_m(x, w1, w2, b.y, y2, M, 4u, 4u, K, true, true,
                                              nullptr);
  };
  V2_CHECK(run(nullptr, a8, a8, b.y, 1u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x + 1, a8, a8, b.y, 1u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, a8, a8, nullptr, 1u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, a8, a8, b.y, 0u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, a8, a8, b.y, 65536u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, a8, a8, b.y, 1u, 72u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, bad, a8, b.y, 1u, 64u) == cudaErrorInvalidValue);
  V2_CHECK(run(b.x, bf, bf, b.y, 1u, 68u) == cudaErrorInvalidValue);
  // Prefill dequant: affine-8 views only, R > 0, K % 64 == 0, out non-null and 8-byte aligned.
  alignas(16) static uint16_t out[64 * 8];
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(bf, out, 4u, 64u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(bad, out, 4u, 64u, nullptr) ==
           cudaErrorInvalidValue);
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(a8, out, 0u, 64u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(a8, out, 4u, 72u, nullptr) == cudaErrorInvalidValue);
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(a8, nullptr, 4u, 64u, nullptr) ==
           cudaErrorInvalidValue);
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(a8, out + 1, 4u, 64u, nullptr) ==
           cudaErrorInvalidValue);
  // Output bytes R * K * 2 past PTRDIFF_MAX (R = 2^32 - 1, K = 2^32 - 64): rejected before any CUDA call.
  V2_CHECK(ple_a8::launch_affine8_dequant_bf16(a8, out, 0xFFFFFFFFu, 0xFFFFFFC0u, nullptr) ==
           cudaErrorInvalidValue);
  return true;
}
#endif

inline bool run_all_ple_affine8_tests() {
  bool ok = test_weight_matches_load_copy() && test_gemv_emulation_bitwise() && test_args_ok();
#if defined(ERALLM_HAS_CUDA)
  ok = ok && test_launcher_rejects();
#endif
  return ok;
}

}  // namespace ple_a8_test
