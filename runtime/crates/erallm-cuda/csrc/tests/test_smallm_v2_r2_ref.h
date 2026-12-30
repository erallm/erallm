// 0-GPU CPU tests for CUDA Wave 3 exponent and scale regressions, included by `test_smallm_v2_mtp_ref.h` after its
// emulation core and `test_smallm_v2_edge_ref.h`:
//   1. R2-M1: mixed images (v1 image without sm80 MMA, v2 image with it) are rejected for every
//      SMALLM_V2 value: the non-FRT1 MTP draft head always runs v1, so no trapping v1 MMA ever launches.
//   2. R2-M2 / R2-M3: exact-exponent (v, e) products at both FP32 range ends (rate 42, seed 42, K = 2048,
//      split_k 1 / 2 / 4): one 2e38 activation per row with suh = 2, svh = 2^-24 (x * suh overflowed),
//      and one 2^-116 activation per row with suh = 2^-24, svh = 65504 (x * suh = 2^-140 underflowed
//      past the 1e-34 floor); exponent-helper unit checks on both counterexamples and the sentinels.
//   3. R2-M4: a graph-replay fault latches `engine_corrupted`, invalidates the graph and propagates
//      through the commit-time MTP isolation; non-corrupting failures stay isolated (0 drafts).
// Scale/exponent invariants (same file): zero-weight lane never sets the chunk scale; exponent gaps applied
// to the value (gap 150 keeps 2^-140); R3-M3 replay faults at readback / completion sync latch
// corruption; R3-m1 epilogue product exact in FP64 with one FP32 rounding.
// Dynamic-range invariant (same file): a 2^32 block never erases a unit block in the same 512-col chunk (now
// per-K-tile exponents); R4-M2 normalized (v, e) accumulators: a zero or exactly canceled partial with a
// huge nominal exponent never erases a live 2^-100 partial, in the tile fold or the split reduction.
#pragma once

// clang-format off
#include "mtp_chain_plan.h"
#include "trellis_smallm_mma_v2.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
// clang-format on

namespace smv2_test {

inline bool test_r2_mixed_image_rejected() {
  for (int env = -1; env <= 4; ++env) {
    for (const bool v1 : {false, true}) {
      for (const bool v2 : {false, true}) {
        int path = -77;
        const bool ok = smv2::resolve_smallm_path(env, v1, v2, path);
        SMV2_REQUIRE(ok == (v1 && (!smv2::is_v2_mode(env) || v2)));  // draft head needs v1 always
        SMV2_REQUIRE(ok ? (path == (smv2::is_v2_mode(env) ? env : smv2::MODE_OFF)) : (path == -77));
      }
    }
  }
  // The R2 counterexample with mocked image probes: sm_75 PTX v1 image JIT-ed on sm_89 (no MMA),
  // native sm_89 v2 image. R2 routed the draft head to per-row GEMVs; now the engine refuses to start.
  int calls = 0;
  bool v1_ok = true, v2_ok = false;
  SMV2_REQUIRE(probe_mock(8, 75, 89, v1_ok, calls) == 0 && !v1_ok);
  SMV2_REQUIRE(probe_mock(8, 89, 89, v2_ok, calls) == 0 && v2_ok);
  for (const int env : {smv2::MODE_OFF, smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    int path = -77;
    SMV2_REQUIRE(!smv2::resolve_smallm_path(env, v1_ok, v2_ok, path) && path == -77);
  }
  return true;
}

inline bool close_rel(float got, double ref, double rel) {
  return std::isfinite(got) && std::fabs(static_cast<double>(got) - ref) <= rel * std::fabs(ref);
}

inline bool test_r2_exponent_helpers() {
  // R2-M2: x = 2e38, suh = 2 -> (v, e) = (mant(2e38), 128): exact, no FP32 overflow.
  SMV2_REQUIRE(std::isinf(2e38f * 2.0f));  // the legacy linear product overflowed
  float v = 0.0f, e = 0.0f;
  smv2::xf_mul_f32(2e38f, 2.0f, v, e);
  SMV2_REQUIRE(e == 128.0f && v >= 1.0f && v < 2.0f &&
               std::ldexp(static_cast<double>(v), 128) == static_cast<double>(2e38f) * 2.0);
  // R2-M3: x = 2^-116, suh = 2^-24 -> (1, -140) exactly.
  const float x3 = std::ldexp(1.0f, -116), s3 = std::ldexp(1.0f, -24);
  SMV2_REQUIRE(f16r(std::ldexp(1.0f, -140) / 1e-34f * trellis::INV_SQRT128) ==
               0.0f);  // legacy floor
  smv2::xf_mul_f32(x3, s3, v, e);
  SMV2_REQUIRE(v == 1.0f && e == -140.0f && smv2::tile_scale_exp(e) == -154.0f &&
               smv2::scale_to(v, e, -154.0f) == 16384.0f);
  // Subnormal x, mantissa product carry (1.5 * 1.5 -> 1.125 * 2) and sentinels.
  const float den = std::numeric_limits<float>::denorm_min();
  smv2::xf_mul_f32(den, 1.0f, v, e);
  SMV2_REQUIRE(v == 1.0f && e == -149.0f);
  smv2::xf_mul_f32(-1.5f, 3.0f, v, e);
  SMV2_REQUIRE(v == -1.125f && e == 2.0f);
  smv2::xf_mul_f32(NAN, 1.0f, v, e);
  SMV2_REQUIRE(std::isnan(v) && std::isnan(e));
  smv2::xf_mul_f32(1.0f, -INFINITY, v, e);
  SMV2_REQUIRE(std::isnan(v) && std::isnan(e));
  smv2::xf_mul_f32(std::ldexp(1.0f, 127), 0.0f, v, e);
  SMV2_REQUIRE(v == 0.0f && e == smv2::EXP_ZERO);
  SMV2_REQUIRE(std::isnan(smv2::tile_scale_exp(NAN)) &&
               smv2::tile_scale_exp(smv2::EXP_ZERO) == smv2::EXP_ZERO);
  SMV2_REQUIRE(std::isnan(smv2::exp_max(NAN, 3.0f)) && smv2::exp_max(smv2::EXP_ZERO, 3.0f) == 3.0f);
  SMV2_REQUIRE(smv2::scale_to(5.0f, smv2::EXP_ZERO, 5.0f) == 0.0f &&
               smv2::scale_to(1.0f, -300.0f, 135.0f) == 0.0f);
  SMV2_REQUIRE(smv2::scale_to(1.0f, -3.0f, 2.0f) == 1.0f / 32.0f &&
               std::isnan(smv2::scale_to(1.0f, NAN, 2.0f)));
  // Epilogue: y = h * svh * 2^(e_ref + 12), exact FP64 product, one FP32 rounding.
  SMV2_REQUIRE(close_rel(smv2::out_value(500.0f, s3, 119.0f), 500.0 * std::ldexp(1.0, 107), 1e-7));
  SMV2_REQUIRE(close_rel(smv2::out_value(500.0f, 65504.0f, -149.0f),
                         500.0 * 65504.0 * std::ldexp(1.0, -137), 1e-7));
  SMV2_REQUIRE(close_rel(smv2::out_value(1e-10f, 65504.0f, 120.0f),
                         1e-10 * 65504.0 * std::ldexp(1.0, 132), 1e-6));
  SMV2_REQUIRE(std::isinf(smv2::out_value(1.0f, 65504.0f, 120.0f)));  // true output > FLT_MAX
  SMV2_REQUIRE(std::isnan(smv2::out_value(1.0f, 1.0f, NAN)));
  SMV2_REQUIRE(smv2::out_value(0.0f, 3.0f, smv2::EXP_ZERO) == 0.0f);
  SMV2_REQUIRE(std::isnan(smv2::out_value(0.0f, INFINITY, smv2::EXP_ZERO)));
  return true;
}

// Rate 42, seed 42, K = 2048 fixture with one `spike` activation per row (at a row-dependent column so
// the spike lands in either split), uniform suh / svh. `others_zero` zeroes every other activation.
inline Problem r2_fixture(float spike, float suh, float svh, bool others_zero) {
  SplitMix64 rng(42u);
  Problem p;
  p.K = 2048u;
  decode_weights<42u>(p, rng);
  fill_inputs(p, Kind::Normal, rng);
  for (auto& s : p.suh) s = suh;
  for (auto& s : p.svh) s = svh;
  for (uint32_t t = 0u; t < MT; ++t) {
    float* xr = p.x.data() + static_cast<size_t>(t) * p.K;
    if (others_zero) std::fill(xr, xr + p.K, 0.0f);
    xr[(t * 263u + 101u) % p.K] = (t & 1u) ? -spike : spike;
  }
  return p;
}

struct R2Report {
  double e1 = 0.0, e2 = 0.0;
  size_t nonfinite = 0u, normal_ref = 0u, normal_matched = 0u;
};

// Runs mode 1 / 2 at split_k 1 / 2 / 4; every output finite, rel_l2 within the mode tolerance, and
// every output whose FP64 value is a normal FP32 number nonzero with the oracle's sign.
inline bool r2_check(const Problem& p, R2Report& rep) {
  std::vector<double> y_ref, pre;
  oracle(p, y_ref, pre);
  rep.normal_ref = 0u;
  for (const double v : y_ref) {
    SMV2_REQUIRE(std::fabs(v) <= static_cast<double>(FLT_MAX));
    rep.normal_ref += (std::fabs(v) >= static_cast<double>(FLT_MIN)) ? 1u : 0u;
  }
  rep.normal_matched = y_ref.size();
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    for (const uint32_t sk : {2u, 1u, 4u}) {
      const std::vector<float> y = run_kernel_model(p, cd, sk);
      size_t bad = 0u, matched = 0u;
      for (size_t i = 0u; i < y.size(); ++i) {
        bad += std::isfinite(y[i]) ? 0u : 1u;
        if (std::fabs(y_ref[i]) >= static_cast<double>(FLT_MIN)) {
          matched += (y[i] != 0.0f && (y[i] > 0.0f) == (y_ref[i] > 0.0)) ? 1u : 0u;
        }
      }
      rep.nonfinite = std::max(rep.nonfinite, bad);
      rep.normal_matched = std::min(rep.normal_matched, matched);
      SMV2_REQUIRE(bad == 0u && matched == rep.normal_ref);
      const double e = rel_l2(y, y_ref, MT);
      SMV2_REQUIRE(e < ((mode == smv2::MODE_SINGLE) ? 5e-4 : 1e-5));
      SMV2_REQUIRE(track_finite((mode == smv2::MODE_HILO) ? rep.e1 : rep.e2, e));
    }
  }
  return true;
}

inline bool test_r2_replay_fault_propagation() {
  namespace mc = erallm::mtpc;
  struct Eng {
    bool corrupted = false, has_last_h = true, graph_live = true, graph_on = true;
  };
  // Mirrors `launch_mtp_chain_graph`: replay error -> invalidate + latch, then `chk_cuda` throws.
  auto replay = [](Eng& e, int err) {
    mc::on_replay_error(err, e.corrupted, [&e] {
      e.graph_live = false;
      e.graph_on = false;
    });
    if (err != 0) throw std::runtime_error("mtp_chain_graph_launch");
  };
  for (const int err :
       {719, mc::CUDA_ERR_ILLEGAL_ADDRESS, 2, 1, mc::CUDA_ERR_STREAM_CAPTURE_INVALIDATED}) {
    Eng e;
    size_t produced = 7u;
    bool threw = false;
    try {
      produced = mc::isolate_mtp_maintenance(e.corrupted, e.has_last_h, [&]() -> size_t {
        replay(e, 0);    // d2 replays fine
        replay(e, err);  // d3 replay faults
        return 3u;
      });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    SMV2_REQUIRE(threw && produced == 7u && e.corrupted && !e.graph_live && !e.graph_on &&
                 !e.has_last_h);
  }
  Eng ok;
  SMV2_REQUIRE(mc::isolate_mtp_maintenance(ok.corrupted, ok.has_last_h, [&]() -> size_t {
                 replay(ok, 0);
                 return 3u;
               }) == 3u);
  SMV2_REQUIRE(!ok.corrupted && ok.graph_live && ok.has_last_h);
  // A failure that does not latch corruption (host embed lookup) stays isolated: 0 drafts, no throw.
  Eng host;
  SMV2_REQUIRE(mc::isolate_mtp_maintenance(host.corrupted, host.has_last_h, []() -> size_t {
                 throw std::runtime_error("embed lookup failed");
               }) == 0u);
  SMV2_REQUIRE(!host.corrupted && !host.has_last_h && host.graph_live);
  return true;
}

// ---- Zero-weight lane and exponent-gap checks ----

// R3-M1: per-lane exponents from nonzero finite products only. Exact Astra chunk (2^127, suh 0) +
// (2^-24, suh 1): the legacy e_x = 127 flushed ldexpf(2^-24, -127) to 0 before the suh multiply.
inline bool test_r3_zero_weight_lane() {
  const float big = std::ldexp(1.0f, 127), tiny = std::ldexp(1.0f, -24);
  SMV2_REQUIRE(std::ldexp(tiny, -127) == 0.0f);  // legacy chunk_u: lane erased before * suh
  float bv = 1.0f, be = 0.0f, tv = 0.0f, te = 0.0f;
  smv2::xf_mul_f32(big, 0.0f, bv, be);
  smv2::xf_mul_f32(tiny, 1.0f, tv, te);
  SMV2_REQUIRE(bv == 0.0f && be == smv2::EXP_ZERO && tv == 1.0f && te == -24.0f);
  SMV2_REQUIRE(smv2::exp_max(be, te) == -24.0f);  // the zero product never sets an exponent
  // v x 2^e equals x * suh up to the one FP32 mantissa-product rounding, over FP32's full range.
  SplitMix64 rng(0x3E3Eu);
  for (int i = 0; i < 20000; ++i) {
    const float x = std::ldexp(1.0f + static_cast<float>(rng.next_u64() % 8388608u) / 8388608.0f,
                               static_cast<int>(rng.next_u64() % 277u) - 149);
    const float suh = f16r(std::ldexp(1.0f + static_cast<float>(rng.next_u64() % 1024u) / 1024.0f,
                                      static_cast<int>(rng.next_u64() % 39u) - 24));
    float pv = 0.0f, pe = 0.0f;
    smv2::xf_mul_f32(x, suh, pv, pe);
    SMV2_REQUIRE(std::fabs(pv) >= 1.0f && std::fabs(pv) < 2.0f);
    const double got = std::ldexp(static_cast<double>(pv), static_cast<int>(pe));
    const double ref = static_cast<double>(x) * static_cast<double>(suh);
    SMV2_REQUIRE(std::fabs(got - ref) <= std::ldexp(std::fabs(ref), -24));
  }
  // End to end (K = 2048, sk 1/2/4): every row holds (2^127, suh 0) and (2^-24, suh 1) in one chunk.
  SplitMix64 r2(42u);
  Problem p;
  p.K = 2048u;
  decode_weights<42u>(p, r2);
  fill_inputs(p, Kind::Normal, r2);
  std::fill(p.x.begin(), p.x.end(), 0.0f);
  for (auto& v : p.suh) v = 1.0f;
  for (auto& v : p.svh) v = 1.0f;
  for (uint32_t t = 0u; t < MT; ++t) {
    const uint32_t c0 = (t & 3u) * smv2::CHUNK_K + 7u * t;
    p.suh[c0] = 0.0f;
    p.x[static_cast<size_t>(t) * p.K + c0] = big;
    p.x[static_cast<size_t>(t) * p.K + c0 + 200u] = (t & 1u) ? -tiny : tiny;
  }
  R2Report rep;
  if (!r2_check(p, rep)) return false;
  SMV2_REQUIRE(rep.normal_ref == static_cast<size_t>(MT) * NC &&
               rep.normal_matched == rep.normal_ref);
  // (inf, suh 0) in row 0 -> IEEE inf * 0 = NaN propagates to the whole row (never a silent 0);
  // row 1 all-zero chunk -> exact zeros; other rows stay finite.
  p.x[3] = INFINITY;
  p.suh[3] = 0.0f;
  std::fill(p.x.begin() + p.K, p.x.begin() + 2 * p.K, 0.0f);
  smv2::xf_mul_f32(INFINITY, 0.0f, bv, be);
  SMV2_REQUIRE(std::isnan(bv) && std::isnan(be) && std::isnan(INFINITY * 0.0f));
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    SMV2_REQUIRE(std::isnan(cd.sc[0]) && cd.sc[1] == smv2::EXP_ZERO);
    for (const uint32_t sk : {1u, 2u, 4u}) {
      const std::vector<float> y = run_kernel_model(p, cd, sk);
      for (uint32_t n = 0u; n < NC; ++n) SMV2_REQUIRE(std::isnan(y[n]) && y[NC + n] == 0.0f);
      for (size_t i = 2u * NC; i < y.size(); ++i) SMV2_REQUIRE(std::isfinite(y[i]));
    }
  }
  return true;
}

// R3-M2: exponent gap 150, partial 1024, larger-scale block contributes 0 to that lane. Legacy formed
// 2^-150 = 0 first; the (v, e) accumulator ignores the zero partial and keeps 1024 * 2^-140 = 2^-130 as
// (1, -130) in the block fold, the fixed-order reduction (sk 2 / 4) and the last-CTA protocol.
inline bool test_r3_gap150() {
  SMV2_REQUIRE(1024.0f * std::ldexp(1.0f, -150) == 0.0f);
  for (const bool small_first : {true, false}) {
    float v = 0.0f, e = smv2::EXP_ZERO;
    if (small_first) smv2::xf_fold(v, e, 1024.0f, -140.0f);
    smv2::xf_fold(v, e, 0.0f, 10.0f);
    if (!small_first) smv2::xf_fold(v, e, 1024.0f, -140.0f);
    SMV2_REQUIRE(v == 1.0f && e == -130.0f);
  }
  // 128 K-tiles (K = 2048), token 0 col 0: tile 0 at e = 10 with cc = 0, tile 64 at e = -140 with cc = 1024.
  ChunkData cd;
  cd.mode = smv2::MODE_HILO;
  cd.nu = 128u;
  cd.upc = smv2::CHUNK_TILES;
  cd.cc.assign(static_cast<size_t>(cd.nu) * MT * NC, 0.0f);
  cd.sc.assign(static_cast<size_t>(cd.nu) * MT, smv2::EXP_ZERO);
  cd.sc[0] = 10.0f;
  cd.sc[64u * MT] = -140.0f;
  cd.cc[static_cast<size_t>(64u * MT) * NC] = 1024.0f;
  for (const uint32_t sk : {1u, 2u, 4u}) {
    const Acc a = reduce_fixed_order(cd, 2048u, sk);
    SMV2_REQUIRE(a.acc[0] == 1.0f && a.ex[0] == -130.0f && a.acc[1] == 0.0f &&
                 a.ex[1] == smv2::EXP_ZERO);
    if (sk > 1u) {
      std::vector<uint32_t> perm(sk);
      for (uint32_t i = 0u; i < sk; ++i) perm[i] = sk - 1u - i;
      uint32_t ctr = 0u;
      Acc out;
      SMV2_REQUIRE(protocol_run(cd, 2048u, sk, perm, ctr, out) && ctr == 0u);
      SMV2_REQUIRE(out.acc[0] == 1.0f && out.ex[0] == -130.0f);
    }
  }
  return true;
}

// R3-M3 mirror of `run_mtp_step_and_sample` after the armed pin fence: launch (`on_replay_error`), draft
// D2H, prob D2H, completion sync (`replay_stage_check` + throw), fence cleanup sync = `cleanup`.
struct R3Eng {
  bool corrupted = false, has_last_h = true, graph_live = true;
  int cleanup_calls = 0;
};

inline void r3_step(R3Eng& e, bool replay, const int (&errs)[4], int cleanup) {
  namespace mc = erallm::mtpc;
  struct Fence {
    R3Eng& e;
    int cleanup;
    bool armed;
    ~Fence() {
      mc::pin_fence_exit(armed, e.corrupted, [this] {
        ++e.cleanup_calls;
        return cleanup;
      });
    }
  } fence{e, cleanup, true};
  auto drop = [&e] { e.graph_live = false; };
  if (replay) mc::on_replay_error(errs[0], e.corrupted, drop);
  if (errs[0] != 0) throw std::runtime_error("mtp_chain_graph_launch");
  for (int i = 1; i < 4; ++i) {
    mc::replay_stage_check(errs[i], replay, e.corrupted, drop);
    if (errs[i] != 0) throw std::runtime_error("mtp readback / sync");
  }
  fence.armed = false;
}

inline bool test_r3_replay_lifecycle() {
  namespace mc = erallm::mtpc;
  static constexpr int ILL = mc::CUDA_ERR_ILLEGAL_ADDRESS;
  const int cases[3][4] = {
      {0, ILL, 0, 0}, {0, 0, ILL, 0}, {0, 0, 0, ILL}};  // tok D2H, prob D2H, sync
  for (const auto& errs : cases) {
    R3Eng e;
    bool threw = false;
    try {
      (void)mc::isolate_mtp_maintenance(e.corrupted, e.has_last_h, [&]() -> size_t {
        r3_step(e, true, {0, 0, 0, 0}, 0);  // d2 replays fine
        r3_step(e, true, errs, 0);          // d3: launch ok, later stage fails, cleanup sync ok
        return 3u;
      });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    SMV2_REQUIRE(threw && e.corrupted && !e.graph_live && !e.has_last_h && e.cleanup_calls == 1);
  }
  // The pre-fix path (unguarded readback == eager step) swallowed it: 0 drafts, engine "intact".
  R3Eng legacy;
  SMV2_REQUIRE(mc::isolate_mtp_maintenance(legacy.corrupted, legacy.has_last_h,
                                           [&]() -> size_t {
                                             r3_step(legacy, false, {0, ILL, 0, 0}, 0);
                                             return 3u;
                                           }) == 0u &&
               !legacy.corrupted);
  // Clean replay: no latch, no cleanup sync. Failed cleanup sync alone latches; success never clears.
  R3Eng ok;
  SMV2_REQUIRE(mc::isolate_mtp_maintenance(ok.corrupted, ok.has_last_h,
                                           [&]() -> size_t {
                                             r3_step(ok, true, {0, 0, 0, 0}, 0);
                                             return 3u;
                                           }) == 3u &&
               !ok.corrupted && ok.graph_live && ok.cleanup_calls == 0);
  bool c = true;
  mc::pin_fence_exit(true, c, [] { return 0; });
  SMV2_REQUIRE(c);
  c = false;
  mc::pin_fence_exit(true, c, [] { return ILL; });
  SMV2_REQUIRE(c);
  return true;
}

// R3-m1: epilogue product exact in FP64 + one rounding. h = 0x1.555556p-1, svh = 1.5: h * svh =
// 1 + 2^-25 rounded to 1 in FP32, then 2^-150 tied to 0; the true value rounds up to 2^-149.
inline bool test_r3_epilogue_rounding() {
  const float h = 0x1.555556p-1f, den = std::numeric_limits<float>::denorm_min();
  SMV2_REQUIRE(h * 1.5f == 1.0f && std::ldexp(h * 1.5f, -150) == 0.0f);  // legacy double rounding
  SMV2_REQUIRE(static_cast<float>(static_cast<double>(h) * 1.5 * smv2::pow2_f64(-150)) == den);
  SMV2_REQUIRE(smv2::out_value(h, 1.5f, -162.0f) == den);  // e_ref + OUT_SCALE_EXP = -150
  SMV2_REQUIRE(smv2::out_value(-h, 1.5f, -162.0f) == -den);
  SMV2_REQUIRE(smv2::out_value(h, 0.0f, -162.0f) == 0.0f &&
               smv2::out_value(0.0f, 1.5f, -162.0f) == 0.0f);
  SMV2_REQUIRE(std::isnan(smv2::out_value(NAN, 1.5f, 3.0f)) &&
               std::isnan(smv2::out_value(h, NAN, 3.0f)));
  SMV2_REQUIRE(std::isinf(smv2::out_value(h, INFINITY, 3.0f)) &&
               std::isinf(smv2::out_value(INFINITY, 1.5f, 3.0f)));
  SMV2_REQUIRE(std::isinf(smv2::out_value(2.0f, 65504.0f, 100.0f)) &&
               smv2::out_value(1.0f, 1.0f, -200.0f) == 0.0f);
  SMV2_REQUIRE(smv2::pow2_f64(-5000) == std::ldexp(1.0, -1022) &&
               smv2::pow2_f64(5000) == std::ldexp(1.0, 1023));
  // Correctly rounded vs the exact FP64 value across normal / subnormal / overflow outputs.
  SplitMix64 rng(0x3E31u);
  size_t sub = 0u;
  for (int i = 0; i < 50000; ++i) {
    const float hh = std::ldexp(1.0f + static_cast<float>(rng.next_u64() % 8388608u) / 8388608.0f,
                                static_cast<int>(rng.next_u64() % 40u) - 20);
    const float sv = f16r(std::ldexp(1.0f + static_cast<float>(rng.next_u64() % 1024u) / 1024.0f,
                                     static_cast<int>(rng.next_u64() % 39u) - 24));
    const int er = static_cast<int>(rng.next_u64() % 360u) - 220;
    const float ref =
        static_cast<float>(std::ldexp(static_cast<double>(hh) * sv, er + smv2::OUT_SCALE_EXP));
    const float got = smv2::out_value(hh, sv, static_cast<float>(er));
    SMV2_REQUIRE(got == ref);
    sub += (got != 0.0f && std::fabs(got) < FLT_MIN) ? 1u : 0u;
  }
  SMV2_REQUIRE(sub > 0u);
  return true;
}

// ---- Dynamic-range chunk preservation checks ----

// Rate 42, seed 42, K = 2048, suh = svh = 1, every x = 0 and the decoded weights of K rows
// [0, zero_rows) = 0 (the zero trellis words of the R4 counterexamples).
inline Problem r4_fixture(uint32_t zero_rows) {
  SplitMix64 rng(42u);
  Problem p;
  p.K = 2048u;
  decode_weights<42u>(p, rng);
  fill_inputs(p, Kind::Normal, rng);
  std::fill(p.x.begin(), p.x.end(), 0.0f);
  for (auto& s : p.suh) s = 1.0f;
  for (auto& s : p.svh) s = 1.0f;
  std::fill(p.W.begin(), p.W.begin() + static_cast<ptrdiff_t>(zero_rows) * p.N, 0.0f);
  return p;
}

// x[t][k] = v for even rows, -v for odd rows.
inline void r4_set(Problem& p, uint32_t k, float v) {
  for (uint32_t t = 0u; t < MT; ++t) p.x[static_cast<size_t>(t) * p.K + k] = (t & 1u) ? -v : v;
}

// Runs `r2_check` (mode 1 / 2, split_k 2 / 1 / 4) and requires all 8 x 128 FP64 outputs normal and every
// one nonzero with the oracle's sign; rel_l2 within the mode tolerance.
inline bool r4_all_normal(const Problem& p, R2Report& rep) {
  if (!r2_check(p, rep)) return false;
  SMV2_REQUIRE(rep.normal_ref == static_cast<size_t>(MT) * NC &&
               rep.normal_matched == rep.normal_ref);
  return true;
}

// xf_fold unit checks plus a randomized bound against the FP64 sum (exponents spread over +-300).
inline bool test_r4_xf_fold() {
  float v = 1.5f, e = 3.0f;
  smv2::xf_fold(v, e, 0.0f, 100.0f);  // zero partial with a huge nominal exponent: no-op
  smv2::xf_fold(v, e, 7.0f, smv2::EXP_ZERO);
  SMV2_REQUIRE(v == 1.5f && e == 3.0f);
  smv2::xf_fold(v, e, -3.0f, 2.0f);  // 1.5 * 2^3 - 3 * 2^2 = 0: exact cancellation resets
  SMV2_REQUIRE(v == 0.0f && e == smv2::EXP_ZERO);
  smv2::xf_fold(v, e, 3.0f, -101.0f);
  SMV2_REQUIRE(v == 1.5f && e == -100.0f);
  smv2::xf_fold(v, e, 1.0f, -131.0f);  // 2^-31 below: dropped (cannot change the FP32 sum)
  SMV2_REQUIRE(v == 1.5f && e == -100.0f);
  smv2::xf_fold(v, e, 1.0f, -123.0f);
  SMV2_REQUIRE(v == 1.5f + std::ldexp(1.0f, -23) && e == -100.0f);
  smv2::xf_fold(v, e, 1.0f, 300.0f);  // the larger addend takes over the exponent
  SMV2_REQUIRE(v == 1.0f && e == 300.0f);
  for (const float bad_p : {NAN, INFINITY}) {
    float a = 1.0f, ae = 0.0f;
    smv2::xf_fold(a, ae, bad_p, 0.0f);
    smv2::xf_fold(a, ae, 0.0f, 5.0f);  // NaN is sticky
    SMV2_REQUIRE(std::isnan(a) && std::isnan(ae));
  }
  float a = 0.0f, ae = smv2::EXP_ZERO;
  smv2::xf_fold(a, ae, 0.0f,
                NAN);  // NaN block scale (non-finite x / suh) poisons even a zero partial
  SMV2_REQUIRE(std::isnan(a) && std::isnan(ae));
  SplitMix64 rng(0x4E4Fu);
  for (int i = 0; i < 20000; ++i) {
    float fv = 0.0f, fe = smv2::EXP_ZERO;
    double ref = 0.0, mag = 0.0;
    for (int j = 0; j < 8; ++j) {
      const float p = (rng.next_u64() % 5u == 0u) ? 0.0f : rng.next_f32(-1024.0f, 1024.0f);
      const int ep = static_cast<int>(rng.next_u64() % 600u) - 300;
      smv2::xf_fold(fv, fe, p, static_cast<float>(ep));
      ref += std::ldexp(static_cast<double>(p), ep);
      mag += std::fabs(std::ldexp(static_cast<double>(p), ep));
      SMV2_REQUIRE(fv == 0.0f ? fe == smv2::EXP_ZERO
                              : (std::fabs(fv) >= 1.0f && std::fabs(fv) < 2.0f));
    }
    const double got =
        static_cast<double>(fv) * ((fv == 0.0f) ? 0.0 : std::ldexp(1.0, static_cast<int>(fe)));
    SMV2_REQUIRE(std::fabs(got - ref) <= 8.0 * std::ldexp(mag, -23));
  }
  return true;
}

// R4-M1: K = 2048, x[0] = 2^32, x[128] = 1, zero weights for K rows 0..127. The shared 512-col exponent
// (ep_max = 32) mapped x = 1 to operand 2^-24, H128 -> 2^-27.5 < 2^-25: zero in both FP16 planes.
// Per-K-tile exponents after the xf H128 keep block 1 at its own exponent (2^-3.5 -> e = -4, sc = -18).
inline bool test_r4_block_scale(R2Report& rep) {
  const float legacy = std::ldexp(1.0f, -32 + 8) * trellis::INV_SQRT128;  // legacy bias 8
  uint16_t hu = 0u, lu = 0u;
  trellis::f32_split_f16_hilo(legacy, hu, lu);
  SMV2_REQUIRE(trellis::f16_u16_to_f32_host(hu) == 0.0f &&
               trellis::f16_u16_to_f32_host(lu) == 0.0f && f16r(legacy) == 0.0f);
  Problem p = r4_fixture(128u);
  r4_set(p, 0u, std::ldexp(1.0f, 32));
  r4_set(p, 128u, 1.0f);
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    SMV2_REQUIRE(cd.nu == 128u && cd.sc[0] == 14.0f && cd.sc[7u * MT] == 14.0f &&
                 cd.sc[8u * MT] == -18.0f);
    SMV2_REQUIRE(cd.sc[15u * MT] == -18.0f && cd.sc[16u * MT] == smv2::EXP_ZERO);
  }
  return r4_all_normal(p, rep);
}

// R4-M2: K = 2048, x[0] = 2^90, x[512] = 2^-100, zero weights for K rows 0..511. Block 0's zero partial
// set the legacy reference exponent 82, 190 above block 4's -108: ldexpf(partial, -190) = 0. Now the
// zero partial is a no-op, so split 0 at split_k = 4 stays (0, -inf). Tile exponents: 2^86.5 -> 72,
// 2^-103.5 -> -118.
inline bool test_r4_zero_partial(R2Report& rep) {
  SMV2_REQUIRE(std::ldexp(1024.0f, -190) == 0.0f);
  Problem p = r4_fixture(512u);
  r4_set(p, 0u, std::ldexp(1.0f, 90));
  r4_set(p, 512u, std::ldexp(1.0f, -100));
  for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
    const ChunkData cd = compute_chunks(p, mode);
    SMV2_REQUIRE(cd.sc[0] == 72.0f && cd.sc[32u * MT] == -118.0f);
    for (uint32_t n = 0u; n < NC; ++n) {
      const Partial s0 = split_partial(cd, p.K, 4u, 0u, 0u, n);
      SMV2_REQUIRE(s0.tot == 0.0f && s0.e == smv2::EXP_ZERO);
    }
  }
  return r4_all_normal(p, rep);
}

// R4-M2 exact cancellation: +2^90 and -2^90 in H128 blocks 0 / 1 (stride 128, same split) or 0 / 4
// (stride 512, split 0 / 1 at split_k = 4) over identical weight rows cancel to exactly 0 in FP64 and
// in the (v, e) fold, then 2^-100 two strides later must survive (a stale +82 exponent erased it).
// The two weight rows are +-0.5, so every product is exact and the FP64 oracle cancels exactly even
// under FMA contraction.
inline bool test_r4_cancellation(R2Report& rep) {
  for (const uint32_t stride : {128u, 512u}) {
    Problem p = r4_fixture(2u * stride);
    for (uint32_t n = 0u; n < p.N; ++n) {
      const float w = std::copysign(0.5f, p.W[static_cast<size_t>(2u * stride + 44u) * p.N + n]);
      p.W[n] = w;
      p.W[static_cast<size_t>(stride) * p.N + n] = w;
    }
    r4_set(p, 0u, std::ldexp(1.0f, 90));
    r4_set(p, stride, -std::ldexp(1.0f, 90));
    r4_set(p, 2u * stride, std::ldexp(1.0f, -100));
    for (const int mode : {smv2::MODE_HILO, smv2::MODE_SINGLE}) {
      const ChunkData cd = compute_chunks(p, mode);
      const uint32_t u1 = stride / smv2::TILE_K;
      for (uint32_t n = 0u; n < NC; ++n)
        SMV2_REQUIRE(cd.cc_at(0u, 0u, n) == -cd.cc_at(u1, 0u, n) && cd.cc_at(0u, 0u, n) != 0.0f);
    }
    if (!r4_all_normal(p, rep)) return false;
  }
  return true;
}

inline bool run_all_smallm_v2_r2_tests() {
  if (!test_r2_mixed_image_rejected()) return false;
  std::printf(
      "      R2-M1 v1 image no-MMA + v2 image MMA, SMALLM_V2 = 0/1/2: rejected (fail fast, draft "
      "head needs v1)\n");
  if (!test_r2_exponent_helpers()) return false;
  R2Report m2, m3;
  if (!r2_check(r2_fixture(2e38f, 2.0f, std::ldexp(1.0f, -24), false), m2)) return false;
  std::printf(
      "      R2-M2 x=2e38 suh=2 svh=2^-24 K=2048 sk 1/2/4: %zu/1024 non-finite, rel_l2 mode1 %.2e "
      "mode2 %.2e\n",
      m2.nonfinite, m2.e1, m2.e2);
  if (!r2_check(r2_fixture(std::ldexp(1.0f, -116), std::ldexp(1.0f, -24), 65504.0f, true), m3))
    return false;
  std::printf(
      "      R2-M3 x=2^-116 suh=2^-24 svh=65504: %zu/%zu normal FP64 outputs nonzero + "
      "sign-matched, "
      "rel_l2 mode1 %.2e mode2 %.2e\n",
      m3.normal_matched, m3.normal_ref, m3.e1, m3.e2);
  SMV2_REQUIRE(m3.normal_ref >= 824u);  // Fixture baseline: 824+ normal FP32 oracle outputs
  if (!test_r2_replay_fault_propagation()) return false;
  std::printf(
      "      R2-M4 graph replay fault: engine_corrupted latched, graph dropped, commit rethrows\n");
  if (!test_r3_zero_weight_lane()) return false;
  std::printf(
      "      R3-M1 (2^127, suh 0) + (2^-24, suh 1) per chunk, K=2048 sk 1/2/4: 1024/1024 nonzero; "
      "(inf, 0) row NaN, zero row 0\n");
  if (!test_r3_gap150()) return false;
  std::printf(
      "      R3-M2 gap 150, partial 1024: fold / reduce sk 1/2/4 / protocol = (1, -130) = 2^-130 "
      "(legacy 0)\n");
  if (!test_r3_replay_lifecycle()) return false;
  std::printf(
      "      R3-M3 replay tok D2H / prob D2H / sync fault + clean cleanup sync: latched, graph "
      "dropped, rethrow\n");
  if (!test_r3_epilogue_rounding()) return false;
  std::printf(
      "      R3-m1 epilogue: h=0x1.555556p-1 svh=1.5 -> 2^-149 (legacy 0); 50000 random cases "
      "correctly rounded\n");
  if (!test_r4_xf_fold()) return false;
  std::printf(
      "      R4 xf_fold: zero / -inf partial no-op, exact cancel -> (0, -inf), NaN sticky; 20000 "
      "random 8-term "
      "folds over 2^+-300 within 8 ulp of sum|p|\n");
  R2Report r1, r2, r3;
  if (!test_r4_block_scale(r1)) return false;
  std::printf(
      "      R4-M1 x[0]=2^32 x[128]=1 W[0:128]=0 K=2048 sk 1/2/4: %zu/%zu normal outputs nonzero + "
      "sign-matched "
      "(legacy 0), rel_l2 mode1 %.2e mode2 %.2e\n",
      r1.normal_matched, r1.normal_ref, r1.e1, r1.e2);
  if (!test_r4_zero_partial(r2)) return false;
  std::printf(
      "      R4-M2 x[0]=2^90 x[512]=2^-100 W[0:512]=0 sk 1/2/4: %zu/%zu normal outputs nonzero + "
      "sign-matched "
      "(legacy 0), rel_l2 mode1 %.2e mode2 %.2e\n",
      r2.normal_matched, r2.normal_ref, r2.e1, r2.e2);
  if (!test_r4_cancellation(r3)) return false;
  std::printf(
      "      R4-M2 cancel +-2^90 (blocks 0/1 and 0/4) then 2^-100 sk 1/2/4: %zu/%zu normal outputs "
      "matched, "
      "rel_l2 mode1 %.2e mode2 %.2e\n",
      r3.normal_matched, r3.normal_ref, r3.e1, r3.e2);
  return true;
}

}  // namespace smv2_test
