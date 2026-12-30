// 0-GPU CPU tests of the v2 finite-range Tensor-Core contract (`trellis_smallm_mma_v2.cuh` header) and
// cross-token invariance, included by `test_smallm_v2_mtp_ref.h` after `test_smallm_v2_r5_ref.h`:
//   1. Operand contract: 400000 random operands per mode at 0..45 binades below the tile max. Within
//      CONTRACT_BINADES_HILO (17) mode 1 hi is FP16-normal and hi + ftz(lo) * 2^-11 is within 2^-22
//      relative; within CONTRACT_BINADES_SINGLE (28) mode 2 is FP16-normal within 2^-11 relative;
//      deeper entries stay within 2^-25 absolute operand units (subnormals honored) and 2^-14 under
//      flush-to-zero. Every error is required finite (R7-m1: NaN cannot pass a std::max).
//   2. Wide-range accuracy: rate 42, K = 4096, log-uniform |x| over 2^-30 .. 2^30 (random sign), every
//      M in 1..8 run separately, split_k 1 / 2 / 4: rel_l2 vs FP64 within the mode tolerance.
//   3. Deep in-tile entry (former R6-M1, no scalar fallback by design): x = [1, 1, 2^-35, 0, ...], only
//      W[1, 0] = 1; the lone 2^-35 entry sits 36 binades below its tile max, so only the absolute
//      contract applies: |acc - FP64| <= 2^-28 of the tile max (and finite) for modes 1 / 2, sk 1 / 2 / 4.
//   4. Strict cross-token bitwise invariance (Astra R7-M1): token 0 alone (M = 1) vs token 0 batched
//      with arbitrary finite tokens 1..M-1 (M = 2..8: [1, 1, 2^-35, 0, ...] high-spread rows, |x| = 1e37 /
//      1e-30 rows, log-uniform rows, zeros) gives identical output bits, modes 1 / 2, sk 1 / 2 / 4.
//      Evidence scope: the CPU model has no cross-token state, as the device K-loop after the sm.wide
//      removal; this pins the model, hardware MMA column independence is assumed, not tested here.
//   5. sc bank map (R6-m2): stride 9 keeps the inactive-warp column store conflict-free.
#pragma once

// clang-format off
#include "trellis_gemv_core.cuh"
#include "trellis_smallm_mma_v2.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
// clang-format on

namespace smv2_test {

struct R6Report {
  double hilo_in = 0.0, single_in = 0.0, deep_sub = 0.0, deep_ftz = 0.0;
  double wide_m1 = 0.0, wide_m2 = 0.0;
  double deep_m1 = 0.0, deep_m2 = 0.0;
  size_t inv_cases = 0u;
};

// Running max of a finite error (R7-m1: std::max(w, NaN) would silently keep w).
#define SMV2_TRACK(worst, err)       \
  do {                               \
    const double e_ = (err);         \
    SMV2_REQUIRE(std::isfinite(e_)); \
    (worst) = std::max((worst), e_); \
  } while (0)

inline double ftz16(float v) {
  return (std::fabs(v) < std::ldexp(1.0f, -14)) ? 0.0 : static_cast<double>(v);
}

inline bool test_contract_operands(R6Report& rep) {
  SplitMix64 rng(0xF72Fu);
  for (uint32_t i = 0u; i < 400000u; ++i) {
    const int s = static_cast<int>(i % 46u);  // binades below the tile max
    const float m =
        1.0f + static_cast<float>(rng.next_u64() >> 41u) * std::ldexp(1.0f, -23);  // full mantissa
    const float op = ((i & 2u) ? -m : m) * std::ldexp(1.0f, smv2::OPERAND_BIAS - s);
    uint16_t hu = 0u, lu = 0u;
    smv2::split_hilo_lift(op, hu, lu);
    const float hi = trellis::f16_u16_to_f32_host(hu);
    const float lo = trellis::f16_u16_to_f32_host(lu);
    const float sg = f16r(op);
    SMV2_REQUIRE(std::fabs(hi) <= 32768.0f && std::fabs(lo) <= 16384.0f);
    const double d = static_cast<double>(op);
    const double e1_sub = std::fabs(static_cast<double>(hi) + static_cast<double>(lo) / 2048.0 - d);
    const double e1_ftz = std::fabs(ftz16(hi) + ftz16(lo) / 2048.0 - d);
    const double e2_sub = std::fabs(static_cast<double>(sg) - d);
    const double e2_ftz = std::fabs(ftz16(sg) - d);
    if (s <= smv2::CONTRACT_BINADES_HILO) {
      SMV2_REQUIRE(std::fabs(hi) >= std::ldexp(1.0f, -14));
      SMV2_REQUIRE(e1_ftz <= std::ldexp(std::fabs(d), -22));
      SMV2_TRACK(rep.hilo_in, e1_ftz / std::fabs(d));
    }
    if (s <= smv2::CONTRACT_BINADES_SINGLE) {
      SMV2_REQUIRE(std::fabs(sg) >= std::ldexp(1.0f, -14));
      SMV2_REQUIRE(e2_ftz <= std::ldexp(std::fabs(d), -11));
      SMV2_TRACK(rep.single_in, e2_ftz / std::fabs(d));
    }
    // Deeper entries: absolute operand-unit bounds only.
    if (s > smv2::CONTRACT_BINADES_HILO) {
      SMV2_REQUIRE(e1_sub <= std::ldexp(1.0, -25) && e1_ftz <= std::ldexp(1.0, -14));
      SMV2_TRACK(rep.deep_sub, e1_sub);
      SMV2_TRACK(rep.deep_ftz, e1_ftz);
    }
    if (s > smv2::CONTRACT_BINADES_SINGLE) {
      SMV2_REQUIRE(e2_sub <= std::ldexp(1.0, -25) && e2_ftz <= std::ldexp(1.0, -14));
      SMV2_TRACK(rep.deep_sub, e2_sub);
      SMV2_TRACK(rep.deep_ftz, e2_ftz);
    }
  }
  return true;
}

// Log-uniform |x| over 2^-span .. 2^span with random sign for rows [t0, t1).
inline void fill_log_uniform(Problem& p, SplitMix64& rng, uint32_t t0, uint32_t t1, float span) {
  for (uint32_t t = t0; t < t1; ++t) {
    for (uint32_t k = 0u; k < p.K; ++k) {
      const float v = std::exp2(rng.next_f32(-span, span));
      p.x[static_cast<size_t>(t) * p.K + k] = (rng.next_f32() < 0.0f) ? -v : v;
    }
  }
}

inline bool test_contract_wide_range(R6Report& rep) {
  SplitMix64 rng(0x31DEu);
  Problem p;
  p.K = 4096u;
  decode_weights<42u>(p, rng);
  fill_inputs(p, Kind::Normal, rng);
  fill_log_uniform(p, rng, 0u, MT, 30.0f);
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    for (uint32_t m = 1u; m <= MT; ++m) {
      const ChunkData cd = compute_chunks(p, mode, nullptr, m);
      for (const uint32_t sk : {1u, 2u, 4u}) {
        const std::vector<float> y = run_kernel_model(p, cd, sk);
        const double e = rel_l2(y, y_ref, m);
        SMV2_REQUIRE(e < tol_for(mode));
        SMV2_TRACK(mode == smv2::MODE_HILO ? rep.wide_m1 : rep.wide_m2, e);
      }
    }
  }
  return true;
}

inline bool test_contract_deep_entry(R6Report& rep) {
  Problem p = r4_fixture(0u);
  std::fill(p.W.begin(), p.W.end(), 0.0f);
  p.W[static_cast<size_t>(1u) * p.N + 0u] = 1.0f;
  r4_set(p, 0u, 1.0f);
  r4_set(p, 1u, 1.0f);
  r4_set(p, 2u, std::ldexp(1.0f, -35));
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  const double tile_max = 2.0 / std::sqrt(128.0);  // H128 outputs 0 / 64 of [1, 1, 2^-35]
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    for (const uint32_t sk : {1u, 2u, 4u}) {
      const std::vector<double> got = acc_pre_domain(reduce_fixed_order(cd, p.K, sk));
      for (size_t i = 0u; i < got.size(); ++i) {
        const double err = std::fabs(got[i] - pre[i]) / tile_max;
        SMV2_REQUIRE(std::isfinite(err) && err <= std::ldexp(1.0, -28));
        SMV2_TRACK(mode == smv2::MODE_HILO ? rep.deep_m1 : rep.deep_m2, err);
      }
      for (const float v : run_kernel_model(p, cd, sk)) SMV2_REQUIRE(std::isfinite(v));
    }
  }
  return true;
}

// Rows 1..7 of `p` for variant `var` (token 0 untouched).
inline void fill_others(Problem& p, SplitMix64& rng, uint32_t var) {
  for (uint32_t t = 1u; t < MT; ++t) {
    float* xr = p.x.data() + static_cast<size_t>(t) * p.K;
    const uint32_t kind = (var + t) % 4u;
    if (kind == 0u) {  // high-spread R6-M1 row, repeated per 512-col chunk
      std::fill(xr, xr + p.K, 0.0f);
      for (uint32_t c = 0u; c < p.K; c += smv2::CHUNK_K) {
        xr[c] = 1.0f;
        xr[c + 1u] = (t & 1u) ? -1.0f : 1.0f;
        xr[c + 2u] = std::ldexp(1.0f, -35);
      }
    } else if (kind == 1u) {  // extreme finite magnitudes
      for (uint32_t k = 0u; k < p.K; ++k)
        xr[k] = ((k + t) % 3u == 0u) ? 1e37f : rng.next_f32(-1.0f, 1.0f) * 1e-30f;
    } else if (kind == 2u) {
      fill_log_uniform(p, rng, t, t + 1u, 40.0f);
    } else {
      std::fill(xr, xr + p.K, 0.0f);
    }
  }
}

inline bool test_cross_token_invariance(R6Report& rep) {
  SplitMix64 rng(0x1A7Eu);
  Problem p;
  p.K = 2048u;
  decode_weights<42u>(p, rng);
  for (uint32_t trial = 0u; trial < 3u; ++trial) {
    fill_inputs(p, Kind::Normal, rng);
    if (trial == 1u) fill_log_uniform(p, rng, 0u, 1u, 30.0f);
    if (trial == 2u) {  // token 0 itself high-spread
      std::fill(p.x.begin(), p.x.begin() + p.K, 0.0f);
      p.x[0] = 1.0f;
      p.x[1] = 1.0f;
      p.x[2] = std::ldexp(1.0f, -35);
    }
    for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
      const ChunkData solo = compute_chunks(p, mode, nullptr, 1u);
      std::vector<std::vector<float>> y_solo;
      for (const uint32_t sk : {1u, 2u, 4u}) y_solo.push_back(run_kernel_model(p, solo, sk));
      for (uint32_t var = 0u; var < 4u; ++var) {
        Problem q = p;
        fill_others(q, rng, var);
        for (uint32_t m = 2u; m <= MT; ++m) {
          const ChunkData cd = compute_chunks(q, mode, nullptr, m);
          uint32_t si = 0u;
          for (const uint32_t sk : {1u, 2u, 4u}) {
            const std::vector<float> y = run_kernel_model(q, cd, sk);
            SMV2_REQUIRE(std::memcmp(y.data(), y_solo[si].data(), NC * sizeof(float)) == 0);
            ++si;
            ++rep.inv_cases;
          }
        }
      }
    }
  }
  // R6-m2: sc stride 9 -> the inactive-warp column store (8 lanes) and active stores hit distinct banks.
  auto popcnt = [](uint32_t x) noexcept -> uint32_t {
    x -= (x >> 1u) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
  };
  for (uint32_t w = 0u; w < MT; ++w) {
    uint32_t banks = 0u;
    for (uint32_t lane = 0u; lane < smv2::HBLK_TILES; ++lane)
      banks |= 1u << ((lane * smv2::SC_STRIDE + w) % 32u);
    SMV2_REQUIRE(popcnt(banks) == smv2::HBLK_TILES);
  }
  return true;
}

#undef SMV2_TRACK

inline bool run_all_smallm_v2_r6_tests() {
  R6Report r;
  if (!test_contract_operands(r) || !test_contract_wide_range(r) || !test_contract_deep_entry(r) ||
      !test_cross_token_invariance(r)) {
    return false;
  }
  std::printf(
      "      contract operands (400000, 0..45 binades): mode1 <=17 worst rel %.2e (FTZ, bound "
      "2^-22), mode2 <=28 "
      "worst rel %.2e (bound 2^-11); deeper abs %.2e (subnormal) / %.2e (FTZ) units\n",
      r.hilo_in, r.single_in, r.deep_sub, r.deep_ftz);
  std::printf(
      "      wide range |x| 2^+-30 K=4096 M=1..8 sk 1/2/4: worst rel_l2 mode1 %.2e mode2 %.2e\n",
      r.wide_m1, r.wide_m2);
  std::printf(
      "      deep entry x=[1,1,2^-35] W[1,0]=1 (36 binades below tile max): abs err / tile max "
      "mode1 %.2e "
      "mode2 %.2e (bound 2^-28)\n",
      r.deep_m1, r.deep_m2);
  std::printf(
      "      cross-token invariance: %zu (trial, mode, others, M=2..8, sk) cases, token 0 bits == "
      "solo M=1\n",
      r.inv_cases);
  return true;
}

}  // namespace smv2_test
