// 0-GPU CPU tests for CUDA Wave 3 edge-case regressions, included by `test_smallm_v2_mtp_ref.h` after its
// emulation core (Problem / compute_chunks / reduce_fixed_order / finish_output / oracle):
//   1. Every M in 1..8 emulated separately (rows >= M = inactive warps: zero operands, EXP_ZERO), with
//      K tails (K = 640 / 1664: last chunk holds 1 H128 block) and N tails (N = 384 / 640 cols = 3 / 5
//      CTAs); rows < M bit-identical to the 8-row run, rows >= M exact zero, rel_l2 vs FP64.
//   2. R1-M1: rate 42, seed 42, K = 2048, 2 splits, svh = 1/128, |x| = 1e37: every FP64 output fits FP32,
//      the legacy epilogue (x4096 before H128 / svh) overflows, the fixed epilogue is finite + accurate.
//   3. R1-M2: x = 1e-20, suh = 1: all outputs nonzero and accurate (the 1e-6 floor flushed them to 0).
//   4. R1-B1 / R1-M3: SM75 devices, sm_75 SASS and sm_75-PTX-JIT images are rejected for every
//      SMALLM_V2 value (fail fast, no v2 -> v1 or per-row downgrade); native sm80+ images resolve to the
//      env mode; probe errors propagate without poisoning; lm_head mode 2 -> 1.
//   5. R1-M4: graph-capture error policy (only stream-capture errors fall back; faults are fatal).
// Further small-M v2 regressions live in `test_smallm_v2_r2_ref.h` (included next by `test_smallm_v2_mtp_ref.h`).
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "trellis_mma_prefill_v2.cuh"
#include "trellis_smallm_mma_v2.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
// clang-format on

namespace smv2_test {

inline double tol_for(int mode) {
  return (mode == smv2::MODE_SINGLE) ? 5e-4 : 1e-5;
}

template <uint32_t R>
bool verify_m_and_tails(uint64_t seed, uint32_t K, uint32_t N, double& worst_m1, double& worst_m2) {
  SplitMix64 rng(seed ^ (static_cast<uint64_t>(R) << 16u));
  Problem p;
  p.K = K;
  p.N = N;
  decode_weights<R>(p, rng);
  fill_inputs(p, Kind::Normal, rng);
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  std::vector<uint32_t> sks = {1u};
  for (const uint32_t want : {2u, 3u}) {
    const uint32_t sk = smv2::normalize_split_k(K, want);
    if (std::find(sks.begin(), sks.end(), sk) == sks.end()) sks.push_back(sk);
  }
  for (const int mode : {MODE_V1, smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData full = compute_chunks(p, mode);
    for (const uint32_t sk : sks) {
      if (mode == MODE_V1 && sk > 1u) continue;
      const std::vector<float> y_full = run_kernel_model(p, full, sk);
      for (uint32_t m = 1u; m <= MT; ++m) {
        const ChunkData cd = compute_chunks(p, mode, nullptr, m);
        const Acc a = reduce_fixed_order(cd, p.K, sk);
        std::vector<float> y;
        finish_output(p, mode, a, y);
        const size_t live = static_cast<size_t>(m) * N;
        SMV2_REQUIRE(std::memcmp(y.data(), y_full.data(), live * sizeof(float)) == 0);
        for (size_t i = live; i < y.size(); ++i)
          SMV2_REQUIRE(y[i] == 0.0f && a.acc[i] == 0.0f && a.ex[i] == smv2::EXP_ZERO);
        const double e = rel_l2(y, y_ref, m, N);
        SMV2_REQUIRE(e < tol_for(mode));
        if (mode == smv2::MODE_HILO) SMV2_REQUIRE(track_finite(worst_m1, e));
        if (mode == smv2::MODE_SINGLE) SMV2_REQUIRE(track_finite(worst_m2, e));
      }
    }
  }
  return true;
}

inline void count_nonfinite(const std::vector<float>& v, size_t& n) {
  n = 0u;
  for (const float x : v) n += std::isfinite(x) ? 0u : 1u;
}

inline bool test_astra_epilogue_overflow(double& e1, double& e2, size_t& legacy_bad) {
  SplitMix64 rng(42u);
  Problem p;
  p.K = 2048u;
  decode_weights<42u>(p, rng);
  fill_inputs(p, Kind::Extreme, rng);
  for (auto& s : p.svh) s = 1.0f / 128.0f;
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  for (const double v : y_ref)
    SMV2_REQUIRE(std::isfinite(v) && std::fabs(v) <= static_cast<double>(FLT_MAX));
  legacy_bad = 0u;
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    // Legacy order: tot = sum cc * sc, then x4096, output H128, svh.
    std::vector<float> legacy(static_cast<size_t>(MT) * NC);
    for (uint32_t t = 0u; t < MT; ++t) {
      float s_out[NC], o[NC];
      for (uint32_t n = 0u; n < NC; ++n) {
        float tot = 0.0f;
        for (uint32_t u = 0u; u < cd.nu; ++u) {
          tot = std::fma(cd.cc_at(u, t, n), static_cast<float>(pow2_exp(cd.sc[u * MT + t])), tot);
        }
        s_out[n] = tot * 4096.0f;
      }
      trellis::stq_h128_cpu_sim(s_out, o);
      for (uint32_t n = 0u; n < NC; ++n) legacy[t * NC + n] = o[n] * p.svh[n];
    }
    size_t bad = 0u;
    count_nonfinite(legacy, bad);
    legacy_bad = std::max(legacy_bad, bad);
    for (const uint32_t sk : {2u, 1u, 4u}) {
      const std::vector<float> y = run_kernel_model(p, cd, sk);
      count_nonfinite(y, bad);
      SMV2_REQUIRE(bad == 0u);
      const double e = rel_l2(y, y_ref, MT);
      SMV2_REQUIRE(e < tol_for(mode));
      SMV2_REQUIRE(track_finite(mode == smv2::MODE_HILO ? e1 : e2, e));
    }
  }
  SMV2_REQUIRE(legacy_bad > 0u);  // the regression input really exercises the old overflow
  return true;
}

inline bool test_astra_tiny_rows(double& e1, double& e2) {
  // The 1e-6 floor flushed these operands to FP16 zero: 1e-20 * sqrt(128) / 1e-6 < 2^-25.
  SMV2_REQUIRE(f16r(1e-20f * std::sqrt(128.0f) / 1e-6f) == 0.0f);
  for (const bool random_sign : {false, true}) {
    SplitMix64 rng(42u);
    Problem p;
    p.K = 2048u;
    decode_weights<42u>(p, rng);
    fill_inputs(p, Kind::Normal, rng);
    for (auto& s : p.suh) s = 1.0f;
    for (auto& v : p.x) v = random_sign ? 1e-20f * rng.next_f32(-2.0f, 2.0f) : 1e-20f;
    std::vector<double> y_ref, pre;
    oracle(p, y_ref, pre);
    for (const double v : y_ref) SMV2_REQUIRE(v != 0.0);
    for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
      const ChunkData cd = compute_chunks(p, mode);
      for (const uint32_t sk : {1u, 2u, 4u}) {
        const std::vector<float> y = run_kernel_model(p, cd, sk);
        for (const float v : y) SMV2_REQUIRE(v != 0.0f && std::isfinite(v));
        const double e = rel_l2(y, y_ref, MT);
        SMV2_REQUIRE(e < tol_for(mode));
        SMV2_REQUIRE(track_finite(mode == smv2::MODE_HILO ? e1 : e2, e));
      }
    }
  }
  return true;
}

// Probe one image with mocked CUDA queries (fresh cache), as `probe_image_sm80` does on the device.
inline int probe_mock(int major, int ptx, int bin, bool& ok, int& func_calls) {
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  return trellis::pv2::probe_sm80_mma_impl(
      0, cache,
      [major](int, int* m) {
        *m = major;
        return 0;
      },
      [&](int* pv, int* bv) {
        ++func_calls;
        *pv = ptx;
        *bv = bin;
        return 0;
      },
      &ok);
}

inline bool test_smallm_path_dispatch() {
  struct Img {
    int major, ptx, bin;
    bool mma;
  };
  const Img imgs[5] = {
      {7, 75, 75, false},  // native SM75 (T4 / RTX 20xx): device major < 8, image never queried
      {8, 75, 89, false},  // sm_75 PTX JIT-compiled on sm_89: MMA bodies compiled out
      {8, 75, 75, false},  // sm_75 SASS image on an sm_8x device
      {8, 80, 86, true},   // sm_80 PTX JIT on sm_86
      {8, 89, 89, true},   // native sm_89 (RTX 4090)
  };
  for (const Img& im : imgs) {
    for (int env = 0; env <= 2; ++env) {
      bool v1_ok = true, v2_ok = true;
      int calls = 0;
      SMV2_REQUIRE(probe_mock(im.major, im.ptx, im.bin, v1_ok, calls) == 0);
      SMV2_REQUIRE(probe_mock(im.major, im.ptx, im.bin, v2_ok, calls) == 0);
      SMV2_REQUIRE(v1_ok == im.mma && v2_ok == im.mma);
      SMV2_REQUIRE(im.major >= 8 || calls == 0);
      int path = -77;  // sentinel: an unsupported resolve must leave it untouched
      const bool ok = smv2::resolve_smallm_path(env, v1_ok, v2_ok, path);
      SMV2_REQUIRE(ok == im.mma);
      SMV2_REQUIRE(ok ? (path == env) : (path == -77));
      SMV2_REQUIRE(!ok || smv2::ws_floats_for_mode(path) == ((path >= 1) ? smv2::WS_FLOATS : 0u));
    }
  }
  // Independent gates, no downgrade: a v2 image without sm80 MMA is rejected even when v1 is capable;
  // a v1 image without it is rejected for every env value (the MTP draft head always runs v1).
  int path = -77;
  SMV2_REQUIRE(!smv2::resolve_smallm_path(2, true, false, path) && path == -77);
  SMV2_REQUIRE(!smv2::resolve_smallm_path(1, true, false, path) && path == -77);
  SMV2_REQUIRE(!smv2::resolve_smallm_path(1, false, true, path) && path == -77);
  SMV2_REQUIRE(!smv2::resolve_smallm_path(0, false, true, path) && path == -77);
  SMV2_REQUIRE(smv2::resolve_smallm_path(0, true, false, path) &&
               path == smv2::MODE_OFF);  // v2 unused
  SMV2_REQUIRE(smv2::resolve_smallm_path(3, true, false, path) &&
               path == smv2::MODE_OFF);  // invalid env = 0
  SMV2_REQUIRE(smv2::resolve_smallm_path(2, true, true, path) && path == smv2::MODE_SINGLE);
  SMV2_REQUIRE(!smv2::is_v2_mode(-1) && !smv2::is_v2_mode(0) && !smv2::is_v2_mode(3));
  // Query errors propagate, leave the cache clean, and a later success is cached.
  std::atomic<int> cache[64];
  for (auto& c : cache) c.store(0);
  bool ok = true;
  int e = trellis::pv2::probe_sm80_mma_impl(
      0, cache, [](int, int*) { return 999; }, [](int*, int*) { return 0; }, &ok);
  SMV2_REQUIRE(e == 999 && cache[0].load() == 0);
  e = trellis::pv2::probe_sm80_mma_impl(
      0, cache,
      [](int, int* m) {
        *m = 8;
        return 0;
      },
      [](int* pv, int* bv) {
        *pv = 89;
        *bv = 89;
        return 0;
      },
      &ok);
  SMV2_REQUIRE(e == 0 && ok && cache[0].load() == 1);
  // Verification lm_head never runs single-plane FP16 mode 2; other paths are unchanged.
  SMV2_REQUIRE(smv2::head_verify_mode(smv2::MODE_SINGLE) == smv2::MODE_HILO);
  SMV2_REQUIRE(smv2::head_verify_mode(smv2::MODE_HILO) == smv2::MODE_HILO);
  SMV2_REQUIRE(smv2::head_verify_mode(smv2::MODE_OFF) == smv2::MODE_OFF);
  SMV2_REQUIRE(smv2::Ws{}.mode == smv2::MODE_OFF && smv2::Ws{}.ws == nullptr &&
               smv2::Ws{}.ctrs == nullptr);
  return true;
}

inline bool test_capture_error_policy() {
  namespace mc = erallm::mtpc;
  auto cls = [](int b, int body, int end, int inst, int destroy, int last) {
    const int errs[6] = {b, body, end, inst, destroy, last};
    return mc::classify_capture(errs, 6u);
  };
  SMV2_REQUIRE(cls(0, 0, 0, 0, 0, 0) == mc::CaptureAction::Keep);
  SMV2_REQUIRE(cls(0, 900, 901, 0, 0, 0) == mc::CaptureAction::FallbackEager);
  SMV2_REQUIRE(cls(0, 0, 901, 0, 0, 901) == mc::CaptureAction::FallbackEager);
  SMV2_REQUIRE(cls(900, 0, 0, 0, 0, 900) == mc::CaptureAction::FallbackEager);
  // A distinct fault is never masked by the "invalidated" end-capture status.
  SMV2_REQUIRE(cls(0, mc::CUDA_ERR_ILLEGAL_ADDRESS, 901, 0, 0, 0) == mc::CaptureAction::Fatal);
  SMV2_REQUIRE(cls(0, 0, 901, 0, 0, mc::CUDA_ERR_ILLEGAL_ADDRESS) ==
               mc::CaptureAction::Fatal);                               // sticky
  SMV2_REQUIRE(cls(0, 719, 901, 0, 0, 0) == mc::CaptureAction::Fatal);  // launch failure
  SMV2_REQUIRE(cls(0, 0, 0, 2, 0, 0) == mc::CaptureAction::Fatal);  // out of memory at instantiate
  SMV2_REQUIRE(cls(0, 1, 901, 0, 0, 0) == mc::CaptureAction::Fatal);  // invalid value
  SMV2_REQUIRE(cls(0, mc::CAPTURE_ERR_NON_CUDA, 901, 0, 0, 0) == mc::CaptureAction::Fatal);
  SMV2_REQUIRE(cls(0, 900, 901, 0, 709, 0) == mc::CaptureAction::Fatal);  // destroy failure
  for (int e = 899; e <= 909; ++e) {
    const bool rec = (e >= 900 && e <= 908);
    SMV2_REQUIRE(mc::capture_error_recoverable(e) == rec);
    SMV2_REQUIRE(cls(0, e, 0, 0, 0, 0) ==
                 (rec ? mc::CaptureAction::FallbackEager : mc::CaptureAction::Fatal));
  }
  return true;
}

inline bool run_all_smallm_v2_edge_tests() {
  double m_m1 = 0.0, m_m2 = 0.0;
  uint32_t idx = 0u;
#define SMV2_TAIL(R)                                                                             \
  {                                                                                              \
    const bool alt = (idx++ & 1u) != 0u;                                                         \
    if (!verify_m_and_tails<R##u>(0x7A11u, alt ? 1664u : 640u, alt ? 384u : 640u, m_m1, m_m2)) { \
      std::fprintf(stderr, "[smv2] per-M / tail check failed at rate %u\n", R##u);               \
      return false;                                                                              \
    }                                                                                            \
  }
  TRELLIS_FOR_EACH_STQ_RATE(SMV2_TAIL)
#undef SMV2_TAIL
  std::printf(
      "      M = 1..8 separately x 9 rates, (K, N) in {(640, 640), (1664, 384)}: rows >= M exact "
      "0, "
      "worst rel_l2 mode1 %.2e mode2 %.2e\n",
      m_m1, m_m2);
  double o1 = 0.0, o2 = 0.0;
  size_t legacy_bad = 0u;
  if (!test_astra_epilogue_overflow(o1, o2, legacy_bad)) return false;
  std::printf(
      "      R1-M1 |x|=1e37 svh=1/128 K=2048 sk 1/2/4: legacy epilogue %zu/1024 non-finite; fixed "
      "0/1024, "
      "rel_l2 mode1 %.2e mode2 %.2e\n",
      legacy_bad, o1, o2);
  double t1 = 0.0, t2 = 0.0;
  if (!test_astra_tiny_rows(t1, t2)) return false;
  std::printf("      R1-M2 x=1e-20 suh=1: 1024/1024 nonzero, rel_l2 mode1 %.2e mode2 %.2e\n", t1,
              t2);
  if (!test_smallm_path_dispatch()) return false;
  std::printf(
      "      R1-B1 SM75 device / sm_75 SASS / sm_75-PTX-JIT -> unsupported (fail fast) for "
      "SMALLM_V2 = 0/1/2; R1-M3 lm_head mode 2 -> 1\n");
  if (!test_capture_error_policy()) return false;
  std::printf(
      "      R1-M4 capture policy: 900..908 -> eager fallback; fault / host / other codes -> "
      "fatal\n");
  return true;
}

}  // namespace smv2_test
