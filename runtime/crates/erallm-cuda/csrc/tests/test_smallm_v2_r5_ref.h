// 0-GPU CPU tests for CUDA Wave 3 H128 and operand-exponent checks, included by `test_smallm_v2_mtp_ref.h` after
// `test_smallm_v2_r2_ref.h` (reuses its R2 / R4 fixtures and checks):
//   1. Shared xf H128 (`xf_h128_cpu_sim`, the CPU mirror of `stq_h128_warp_xf`): bit-identical to the
//      FP32 `stq_h128_cpu_sim` on 2000 random normal-range blocks; exact cancellation -> (0, -inf);
//      NaN propagates to all 128 outputs; 2^127 and 2^-149 inputs stay exact (no FP32 over/underflow).
//   2. R5-M1: rate 42, seed 42, K = 2048, suh = svh = 1, x[0:32] = 2^90, x[64] = 2^-100, only K rows
//      [16, 32) active. The legacy pre-H128 block scale (ep_max = 90) flushed 2^-100 to 0; now the xf
//      H128 cancels x[0:32] exactly on outputs [16, 32) and K-tile 1 keeps its own exponent -118.
//   3. R5-M2: same base, x[0] = 2^90, x[512] = 2^-100, K rows [0, 128) duplicate output tile [0, 16)
//      into [16, 32), K rows [512, 640) feed only [32, 48). The legacy row alignment to e_row = max
//      exponent shifted the [32, 48) entries by ~-190 to 0 before the output H128 cancellation.
// Both run modes 1 / 2 at split_k 1 / 2 / 4 and require all 1024 FP64 outputs normal, every modeled
// output nonzero with the oracle's sign, rel_l2 within the mode tolerance, and per-output relative error
// within `R5_ELEM_TOL`.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "trellis_smallm_mma_v2.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
// clang-format on

namespace smv2_test {

// Per-output relative error bound vs FP64 (mode 1 ~21-bit hi/lo, mode 2 single FP16 plane).
inline double r5_elem_tol(int mode) {
  return (mode == smv2::MODE_SINGLE) ? 2e-3 : 1e-4;
}

inline bool test_r5_xf_h128() {
  SplitMix64 rng(0x5E5Eu);
  for (int it = 0; it < 2000; ++it) {
    float in[128], ref[128], v[128], e[128];
    for (uint32_t j = 0u; j < 128u; ++j) {
      const float m = rng.next_f32(1.0f, 2.0f) * ((rng.next_u64() & 1u) ? -1.0f : 1.0f);
      in[j] = (rng.next_u64() % 7u == 0u)
                  ? 0.0f
                  : std::ldexp(m, static_cast<int>(rng.next_u64() % 41u) - 20);
      smv2::xf_mul_f32(in[j], 1.0f, v[j], e[j]);
    }
    trellis::stq_h128_cpu_sim(in, ref);
    smv2::xf_h128_cpu_sim(v, e);
    for (uint32_t j = 0u; j < 128u; ++j) {
      const float got = (v[j] == 0.0f) ? 0.0f : std::ldexp(v[j], static_cast<int>(e[j]));
      SMV2_REQUIRE(got == ref[j]);
      SMV2_REQUIRE(v[j] == 0.0f ? e[j] == smv2::EXP_ZERO
                                : (std::fabs(v[j]) >= 1.0f && std::fabs(v[j]) < 2.0f));
    }
  }
  // x[0:32] = 2^127 (FP32 butterfly sums overflow), x[64] = 2^-149: outputs [16, 32) are exactly
  // +-2^-149 / sqrt(128) (lanes 1..31 cancel to (0, -inf) before the in-lane stages).
  float v[128], e[128];
  for (uint32_t j = 0u; j < 128u; ++j) {
    const float x = (j < 32u) ? std::ldexp(1.0f, 127)
                              : ((j == 64u) ? std::numeric_limits<float>::denorm_min() : 0.0f);
    smv2::xf_mul_f32(x, 1.0f, v[j], e[j]);
  }
  smv2::xf_h128_cpu_sim(v, e);
  SMV2_REQUIRE(e[0] == 127.0f + 5.0f - 4.0f && v[0] == 1.0f * 1.4142135f);
  for (uint32_t j = 16u; j < 32u; ++j)
    SMV2_REQUIRE(e[j] == -153.0f && std::fabs(v[j]) == 1.4142135f);
  // NaN anywhere poisons every output.
  for (uint32_t j = 0u; j < 128u; ++j) smv2::xf_mul_f32(static_cast<float>(j), 1.0f, v[j], e[j]);
  smv2::xf_mul_f32(INFINITY, 0.0f, v[77], e[77]);
  smv2::xf_h128_cpu_sim(v, e);
  for (uint32_t j = 0u; j < 128u; ++j) SMV2_REQUIRE(std::isnan(v[j]) && std::isnan(e[j]));
  return true;
}

struct R5Report {
  R2Report base;
  double elem1 = 0.0, elem2 = 0.0;
  double ref_probe = 0.0;
  float got_probe1 = 0.0f, got_probe2 = 0.0f;
};

// `r4_all_normal` plus: the FP64 oracle output `probe` (row 0) equals `expect`, and every modeled output
// is within `r5_elem_tol` of the oracle (modes 1 / 2, split_k 1 / 2 / 4).
inline bool r5_check(const Problem& p, uint32_t probe, double expect, R5Report& rep) {
  if (!r4_all_normal(p, rep.base)) return false;
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  rep.ref_probe = y_ref[probe];
  SMV2_REQUIRE(std::fabs(y_ref[probe] - expect) <= 1e-7 * std::fabs(expect));
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    for (const uint32_t sk : {1u, 2u, 4u}) {
      const std::vector<float> y = run_kernel_model(p, cd, sk);
      double worst = 0.0;
      for (size_t i = 0u; i < y.size(); ++i) {
        SMV2_REQUIRE(track_finite(
            worst, std::fabs(static_cast<double>(y[i]) - y_ref[i]) / std::fabs(y_ref[i])));
      }
      SMV2_REQUIRE(worst <= r5_elem_tol(mode));
      double& w = (mode == smv2::MODE_HILO) ? rep.elem1 : rep.elem2;
      w = std::max(w, worst);
      ((mode == smv2::MODE_HILO) ? rep.got_probe1 : rep.got_probe2) = y[probe];
    }
  }
  return true;
}

// Zero every decoded weight outside rows [k0, k1) x cols [n0, n1).
inline void r5_keep(Problem& p, uint32_t k0, uint32_t k1, uint32_t n0, uint32_t n1,
                    std::vector<float>& out) {
  for (uint32_t k = k0; k < k1; ++k) {
    for (uint32_t n = n0; n < n1; ++n)
      out[static_cast<size_t>(k) * p.N + n] = p.W[static_cast<size_t>(k) * p.N + n];
  }
}

// R5-M1: x[0:32] = 2^90, x[64] = 2^-100, only K rows [16, 32) active.
inline bool test_r5_input_tile_scale(R5Report& rep) {
  SMV2_REQUIRE(std::ldexp(1.0f, -100 - 90 + 8) == 0.0f);  // legacy block operand (bias 8)
  Problem p = r4_fixture(0u);
  std::vector<float> w(p.W.size(), 0.0f);
  r5_keep(p, 16u, 32u, 0u, p.N, w);
  p.W = w;
  for (uint32_t k = 0u; k < 32u; ++k) r4_set(p, k, std::ldexp(1.0f, 90));
  r4_set(p, 64u, std::ldexp(1.0f, -100));
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    SMV2_REQUIRE(cd.sc[0] == 77.0f && cd.sc[MT] == -118.0f);  // tile 0: 2^91.5, tile 1: 2^-103.5
    for (uint32_t n = 0u; n < NC; ++n)
      SMV2_REQUIRE(cd.cc_at(0u, 0u, n) == 0.0f && cd.cc_at(1u, 0u, n) != 0.0f);
  }
  return r5_check(p, 0u, 7.63992335e-32, rep);
}

// R5-M2: x[0] = 2^90, x[512] = 2^-100; rows [0, 128) feed cols [0, 16) and an exact copy in [16, 32),
// rows [512, 640) feed only cols [32, 48).
inline bool test_r5_output_xf_h128(R5Report& rep) {
  SMV2_REQUIRE(std::ldexp(1.9f, -190) ==
               0.0f);  // legacy row alignment of a 2^-104 entry to e_row ~ 86
  Problem p = r4_fixture(0u);
  std::vector<float> w(p.W.size(), 0.0f);
  r5_keep(p, 0u, 128u, 0u, 16u, w);
  r5_keep(p, 512u, 640u, 32u, 48u, w);
  for (uint32_t k = 0u; k < 128u; ++k) {
    for (uint32_t n = 0u; n < 16u; ++n)
      w[static_cast<size_t>(k) * p.N + 16u + n] = w[static_cast<size_t>(k) * p.N + n];
  }
  p.W = w;
  r4_set(p, 0u, std::ldexp(1.0f, 90));
  r4_set(p, 512u, std::ldexp(1.0f, -100));
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const Acc a = reduce_fixed_order(compute_chunks(p, mode), p.K, 4u);
    for (uint32_t n = 0u; n < 16u; ++n) {
      SMV2_REQUIRE(a.acc[n] == a.acc[16u + n] && a.ex[n] == a.ex[16u + n] && a.ex[n] > 60.0f);
      SMV2_REQUIRE(a.ex[32u + n] < -90.0f && a.acc[32u + n] != 0.0f);
    }
  }
  return r5_check(p, 16u, 5.81007925e-31, rep);
}

inline bool run_all_smallm_v2_r5_tests() {
  if (!test_r5_xf_h128()) return false;
  std::printf(
      "      R5 xf H128: 2000 random blocks bit-identical to FP32 stq_h128; 2^127 / 2^-149 exact; "
      "NaN poisons all\n");
  R5Report m1, m2;
  if (!test_r5_input_tile_scale(m1)) return false;
  std::printf(
      "      R5-M1 x[0:32]=2^90 x[64]=2^-100 W rows [16,32) K=2048 sk 1/2/4: %zu/%zu nonzero + "
      "sign-matched, "
      "max elem rel err mode1 %.2e mode2 %.2e, y[0] FP64 %.8e mode1 %.8e mode2 %.8e\n",
      m1.base.normal_matched, m1.base.normal_ref, m1.elem1, m1.elem2, m1.ref_probe,
      static_cast<double>(m1.got_probe1), static_cast<double>(m1.got_probe2));
  if (!test_r5_output_xf_h128(m2)) return false;
  std::printf(
      "      R5-M2 x[0]=2^90 x[512]=2^-100 cols [16,32)=[0,16), rows [512,640)->[32,48) sk 1/2/4: "
      "%zu/%zu "
      "nonzero + sign-matched, max elem rel err mode1 %.2e mode2 %.2e, y[16] FP64 %.8e mode1 %.8e "
      "mode2 %.8e\n",
      m2.base.normal_matched, m2.base.normal_ref, m2.elem1, m2.elem2, m2.ref_probe,
      static_cast<double>(m2.got_probe1), static_cast<double>(m2.got_probe2));
  return true;
}

}  // namespace smv2_test
